//! Where the guest registers are while a trace is translated.
//!
//! A guest integer register has a place (memory, a host register or a known value).
//! Several guest registers may share a host register, and a comparison that is not
//! written back yet keeps its operands. Each half of a floating-point register has up
//! to three equal copies: a double in memory, a double and a single in host registers.
use super::asm::*;

pub const LR: usize = 32;
pub const CTR: usize = 33;
/// Condition fields 0 to 7 and the class of the last comparison in FPSCR.
pub const FPCC: usize = 8;
/// Integer registers that hold guest values. RAX and RCX are scratch, RBP the CPU,
/// RBX the memory, R15 the cycles that are left.
pub const INTS: [u8; 10] = [RSI, RDI, RDX, R8, R9, R10, R11, R12, R13, R14];
/// XMM0 and XMM1 are scratch.
pub const FIRST_XMM: u8 = 2;
pub const NO: u8 = 255;
/// Values further away from a checked address are checked again.
const DRIFT: i32 = 1 << 19;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Loc {
    Mem,
    Reg(u8),
    /// Only known while translating, see `sym`.
    Known,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Opnd {
    Reg(u8),
    Imm(u32),
}
/// A condition field.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cr {
    Mem,
    Int { signed: bool, a: u8, b: Opnd },
    Float { single: bool, a: u8, b: u8 },
}
/// The carry.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ca {
    Mem,
    /// Of an arithmetic shift to the right.
    Shift {
        a: u8,
        n: u8,
    },
}

#[derive(Clone)]
pub struct State {
    pub loc: [Loc; 34],
    /// Registers whose memory is out of date.
    pub dirty: u64,
    /// Value as root plus offset. Root 0 is the constant 0.
    pub sym: [(u32, i32); 34],
    pub refs: [u8; 16],
    /// Host register times two plus half, or NO.
    pub single: [u8; 64],
    pub double: [u8; 64],
    /// Halves whose memory is up to date.
    pub saved: u64,
    pub xrefs: [u8; 16],
    /// Host registers with singles that may be signaling NaNs.
    pub raw: u16,
    /// Host registers without a NaN in the halves in use.
    pub clean: u16,
    pub cr: [Cr; 9],
    pub ca: Ca,
    /// Offsets from a root that are known to be valid addresses, and whether the
    /// application may write there.
    pub checked: [(u32, i32, i32, bool); 24],
    pub next_check: usize,
    /// Quantization registers that were compared with their expected value.
    pub gqr: u8,
    /// Units that were found to be enabled, for the GameCube.
    pub unit: u8,
    /// A value that is the address of the write-gather pipe, as root and offset.
    pub pipe: Option<(u32, i32)>,
}
impl State {
    pub fn new() -> Self {
        Self {
            loc: [Loc::Mem; 34],
            dirty: 0,
            sym: std::array::from_fn(|i| (i as u32 + 1, 0)),
            refs: [0; 16],
            single: [NO; 64],
            double: [NO; 64],
            saved: u64::MAX,
            xrefs: [0; 16],
            raw: 0,
            clean: 0,
            cr: [Cr::Mem; 9],
            ca: Ca::Mem,
            checked: [(0, 0, 0, false); 24],
            next_check: 0,
            gqr: 0,
            unit: 0,
            pipe: None,
        }
    }
    pub fn known(&self, g: usize) -> Option<u32> {
        (self.sym[g].0 == 0).then_some(self.sym[g].1 as u32)
    }
    pub fn offset((root, off): (u32, i32), by: i32) -> Option<(u32, i32)> {
        let sum = off.wrapping_add(by);
        (root == 0 || sum.abs() < DRIFT && sum != i32::MIN).then_some((root, sum))
    }
    pub fn drop_int(&mut self, g: usize) {
        if let Loc::Reg(h) = self.loc[g] {
            self.refs[h as usize] -= 1;
        }
        self.loc[g] = Loc::Mem;
        self.dirty &= !(1 << g);
    }
    fn hold(&mut self, cr: Cr, n: i8) {
        let mut int = |h: u8| {
            let r = &mut self.refs[h as usize];
            *r = r.wrapping_add_signed(n)
        };
        match cr {
            Cr::Mem => {}
            Cr::Int { a, b, .. } => {
                int(a);
                if let Opnd::Reg(b) = b {
                    int(b)
                }
            }
            Cr::Float { a, b, .. } => {
                for x in [a, b] {
                    let r = &mut self.xrefs[x as usize];
                    *r = r.wrapping_add_signed(n)
                }
            }
        }
    }
    pub fn set_cr(&mut self, f: usize, cr: Cr) {
        self.hold(cr, 1);
        self.hold(self.cr[f], -1);
        self.cr[f] = cr;
    }
    pub fn set_ca(&mut self, ca: Ca) {
        if let Ca::Shift { a, .. } = ca {
            self.refs[a as usize] += 1
        }
        if let Ca::Shift { a, .. } = self.ca {
            self.refs[a as usize] -= 1
        }
        self.ca = ca;
    }
    fn unref(&mut self, x: u8) {
        if x != NO {
            self.xrefs[(x >> 1) as usize] -= 1
        }
    }
    fn hold_x(&mut self, x: u8) {
        if x != NO {
            self.xrefs[(x >> 1) as usize] += 1
        }
    }
    pub fn set_single(&mut self, l: usize, x: u8) {
        self.hold_x(x);
        self.unref(self.single[l]);
        self.single[l] = x;
    }
    pub fn set_double(&mut self, l: usize, x: u8) {
        self.hold_x(x);
        self.unref(self.double[l]);
        self.double[l] = x;
    }
    pub fn check(&mut self, root: u32, lo: i32, hi: i32, write: bool) {
        if let Some(c) = self.checked.iter_mut().find(|c| c.0 == root) {
            *c = (root, lo, hi, write);
            return;
        }
        self.checked[self.next_check] = (root, lo, hi, write);
        self.next_check = (self.next_check + 1) % self.checked.len();
    }
    pub fn range(&self, root: u32) -> Option<(i32, i32, bool)> {
        self.checked
            .iter()
            .find(|c| c.0 == root)
            .map(|c| (c.1, c.2, c.3))
    }
}
