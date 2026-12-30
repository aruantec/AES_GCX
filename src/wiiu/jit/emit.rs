//! Translates one trace.
//!
//! Every way out of a trace leaves the exact state of the interpreter in the CPU
//! structure. The code for the ways out is kept apart, so that values
//! which are overwritten before the end cost nothing on the main path.
use super::super::memory::{LIMIT, Memory, READ, SHIFT, TICK, WRITE};
use super::asm::*;
use super::state::*;
use super::trace::*;
use super::{pool, reason};
use crate::Cpu;
use crate::cpu::{Native, RESERVED, mask};
use crate::{RAM, space};
use std::collections::HashMap;
use std::mem::offset_of;

/// The processor that a trace is made for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Wii U.
    Espresso,
    /// GameCube, or Wii with a second bank of this size.
    Gekko(u32),
}
/// First address of the write-gather pipe.
pub const GATHER: u32 = 0xcc00_8000;
impl Kind {
    /// The number of an instruction in the tables.
    pub fn slot(self, pc: u32) -> Option<usize> {
        let at = match self {
            Kind::Espresso => pc,
            Kind::Gekko(second) => {
                // The banks as programs usually see them, then the first one with its
                // physical addresses, as exception handlers do, and without the cache.
                const SIZE: u32 = RAM as u32;
                let bare = pc.wrapping_sub(0xc000_0000);
                match (pc ^ 0x8000_0000, pc.wrapping_sub(0x9000_0000)) {
                    (at, _) if at < SIZE => at,
                    (_, at) if at < second => at + SIZE,
                    _ if pc < SIZE => pc + SIZE + second,
                    _ if bare < SIZE => bare + 2 * SIZE + second,
                    _ => return None,
                }
            }
        };
        Some(at as usize / 4)
    }
    /// How many numbers there are.
    pub fn slots(self) -> usize {
        match self {
            Kind::Espresso => 0,
            Kind::Gekko(second) => (3 * RAM + second as usize) / 4,
        }
    }
}
/// Bits of `Native::unit`: floating-point unit, paired singles with quantized
/// transfers, locked cache.
pub mod unit {
    pub const FLOAT: u8 = 1;
    pub const PAIR: u8 = 2;
    pub const LOCKED: u8 = 4;
}
/// What was learned about an access while it ran.
pub mod hint {
    /// It stores to the write-gather pipe.
    pub const PIPE: u8 = 1;
    /// Its surroundings are not accessible.
    pub const NARROW: u8 = 2;
    /// It stores to a page with code, but not near the code.
    pub const LINE: u8 = 4;
}
pub type Hints = HashMap<u32, (u8, u32)>;

/// RBP points into the CPU so that the general registers have short displacements.
pub const BIAS: usize = 128;
const FIRST: i32 = super::super::memory::FIRST as i32;

pub fn cpu(offset: usize) -> Mem {
    Mem::at(RBP, offset as i32 - BIAS as i32)
}
pub fn native(offset: usize) -> Mem {
    cpu(offset_of!(Cpu, native) + offset)
}
pub fn gpr(g: usize) -> Mem {
    cpu(match g {
        LR => offset_of!(Cpu, lr),
        CTR => offset_of!(Cpu, ctr),
        _ => offset_of!(Cpu, gpr) + 4 * g,
    })
}
fn half(l: usize) -> Mem {
    cpu(offset_of!(Cpu, fpr) + 8 * l)
}
fn field(f: usize) -> Mem {
    native(offset_of!(Native, cr) + f)
}
fn carry() -> Mem {
    native(offset_of!(Native, ca))
}
fn overflow() -> Mem {
    native(offset_of!(Native, so))
}
pub fn pc_slot() -> Mem {
    cpu(offset_of!(Cpu, pc))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Way {
    /// Another trace.
    Link(u32),
    /// To the address in a register.
    Register(usize),
    /// The interpreter has to execute the instruction.
    Step(u32),
    /// Not enough cycles are left for the whole trace.
    Low,
    /// A quantization register has changed since the translation.
    Stale(u32),
    /// Something has to be looked at before this instruction.
    Event(u32),
    /// A burst of the write-gather pipe is complete. The code goes back to this place
    /// unless there is an event before the next instruction.
    Burst(u32, usize),
}
/// Second check of an address that is not in the main area, with the table of blocks. It
/// goes back to the trace if the access is possible.
#[derive(Clone, Copy)]
struct Again {
    from: Place,
    len: i32,
    write: bool,
    back: usize,
}
#[derive(Clone, Copy)]
enum Place {
    /// A host register plus a distance. RAX is free.
    Near(u8, i32),
    /// RAX, which is kept. RCX is free.
    Sum,
    Fixed(u32),
}
struct Stub {
    at: [usize; 2],
    again: Option<Again>,
    state: State,
    way: Way,
    /// Instructions that were executed.
    done: u32,
}
type Patches = [usize; 2];

/// What a loop cannot keep in host registers.
#[derive(Default, Clone, PartialEq)]
struct Spill {
    ints: u64,
    halves: u64,
    fields: u16,
    carry: bool,
}

/// Places in the trace, FAR without one.
#[derive(Clone)]
struct Next {
    ints: [u8; 34],
    floats: [u8; 32],
}
const FAR: u8 = 255;
const _: () = assert!(MAX < FAR as usize);
impl Next {
    fn of(uses: &[Uses]) -> Vec<Self> {
        let mut next = Self {
            ints: [FAR; 34],
            floats: [FAR; 32],
        };
        let mut list = vec![next.clone(); uses.len() + 1];
        for (i, u) in uses.iter().enumerate().rev() {
            let (mut ints, mut floats) = (u.reads, u.floats);
            while ints != 0 {
                next.ints[ints.trailing_zeros() as usize] = i as u8;
                ints &= ints - 1;
            }
            while floats != 0 {
                next.floats[floats.trailing_zeros() as usize] = i as u8;
                floats &= floats - 1;
            }
            list[i] = next.clone();
        }
        list
    }
}

pub struct Output {
    /// Jumps to traces that do not exist yet.
    pub links: Vec<(u32, usize)>,
    pub looped: bool,
    /// End of the code for the ways out.
    pub cold: usize,
}

pub struct Emit<'a> {
    pub asm: &'a mut Asm,
    pub table: &'a [u32],
    /// Values of the quantization registers to specialize for.
    pub gqr: [u32; 8],
    /// Translates quantized transfers.
    pub quantize: bool,
    /// The main area has all of its memory, so two comparisons are enough for it.
    pub whole: bool,
    kind: Kind,
    pub hints: Option<&'a Hints>,
    /// Quantization registers or units change in the trace.
    unsteady: bool,
    first_gqr: [u32; 8],
    trace: &'a Trace,
    st: State,
    uses: Vec<Uses>,
    /// For each instruction the next one from there on that reads a register.
    next: Vec<Next>,
    i: usize,
    pin: u16,
    xpin: u16,
    root: u32,
    stubs: Vec<Stub>,
    /// Places of the number of instructions, with a correction and a factor.
    counts: Vec<(usize, i32, i32)>,
    links: Vec<(u32, usize)>,
    /// Behind this position the host carry is the guest carry, or its inverse.
    cf: (usize, bool),
    used: u64,
    set: u64,
    fused: u64,
    fset: u64,
    cused: u16,
    cset: u16,
    /// The trace neither stores nor depends on time.
    pure: bool,
}

const ADD: u8 = 0x58;
const MUL: u8 = 0x59;
const SUB: u8 = 0x5c;
const DIV: u8 = 0x5e;

impl<'a> Emit<'a> {
    pub fn new(
        asm: &'a mut Asm,
        table: &'a [u32],
        trace: &'a Trace,
        gqr: [u32; 8],
        kind: Kind,
    ) -> Self {
        let uses: Vec<Uses> = trace.ins.iter().map(|i| uses(i.w)).collect();
        Self {
            asm,
            table,
            gqr,
            quantize: true,
            whole: true,
            kind,
            hints: None,
            unsteady: false,
            first_gqr: gqr,
            trace,
            st: State::new(),
            next: Next::of(&uses),
            uses,
            i: 0,
            pin: 0,
            xpin: 0,
            root: 40,
            stubs: Vec::new(),
            counts: Vec::new(),
            links: Vec::new(),
            cf: (0, false),
            used: 0,
            set: 0,
            fused: 0,
            fset: 0,
            cused: 0,
            cset: 0,
            pure: true,
        }
    }

    // Integer registers.

    /// What follows the current instruction.
    fn next(&self) -> &Next {
        &self.next[(self.i + 1).min(self.uses.len())]
    }
    fn save_int(&mut self, g: usize) {
        if self.st.dirty >> g & 1 != 0 {
            match self.st.loc[g] {
                Loc::Reg(h) => self.asm.store(gpr(g), h),
                Loc::Known => self.asm.storei(gpr(g), self.st.sym[g].1 as u32),
                Loc::Mem => unreachable!("a changed register without a place"),
            }
            self.st.dirty &= !(1 << g);
        }
    }
    fn evict(&mut self, h: u8) {
        for f in 0..9 {
            if let Cr::Int { a, b, .. } = self.st.cr[f]
                && (a == h || b == Opnd::Reg(h))
            {
                self.settle(f);
            }
        }
        if let Ca::Shift { a, .. } = self.st.ca
            && a == h
        {
            self.settle_carry();
        }
        for g in 0..34 {
            if self.st.loc[g] == Loc::Reg(h) {
                self.save_int(g);
                self.st.drop_int(g);
            }
        }
        debug_assert_eq!(self.st.refs[h as usize], 0);
    }
    /// A free host register. May write others back, which changes the flags.
    fn alloc(&mut self) -> u8 {
        let free = INTS
            .into_iter()
            .find(|&h| self.st.refs[h as usize] == 0 && self.pin >> h & 1 == 0);
        let h = free.unwrap_or_else(|| {
            // The value that is needed last, preferably one that is written back.
            let mut order = [(FAR, true); 16];
            for (g, &next) in self.next().ints.iter().enumerate() {
                if let Loc::Reg(h) = self.st.loc[g] {
                    let o = &mut order[h as usize];
                    o.0 = o.0.min(next);
                    o.1 &= self.st.dirty >> g & 1 == 0;
                }
            }
            let h = INTS
                .into_iter()
                .filter(|&h| self.pin >> h & 1 == 0)
                .max_by_key(|&h| order[h as usize])
                .expect("a host register");
            self.evict(h);
            h
        });
        self.pin |= 1 << h;
        h
    }
    /// The host register with the value of `g`.
    fn get(&mut self, g: usize) -> u8 {
        if self.set >> g & 1 == 0 {
            self.used |= 1 << g
        }
        match self.st.loc[g] {
            Loc::Reg(h) => {
                self.pin |= 1 << h;
                h
            }
            Loc::Mem => {
                let h = self.alloc();
                self.asm.mov(h, gpr(g));
                self.st.loc[g] = Loc::Reg(h);
                self.st.refs[h as usize] += 1;
                h
            }
            Loc::Known => {
                let h = self.alloc();
                self.asm.movi_keep(h, self.st.sym[g].1 as u32);
                self.st.loc[g] = Loc::Reg(h);
                self.st.refs[h as usize] += 1;
                h
            }
        }
    }
    /// A host register for the new value of `g`. With `alias` it may be that of a
    /// source, whose guest register is `g`.
    fn def(&mut self, g: usize, alias: bool) -> u8 {
        if let Loc::Reg(h) = self.st.loc[g]
            && self.st.refs[h as usize] == 1
            && (alias || self.pin >> h & 1 == 0)
        {
            self.pin |= 1 << h;
            return h;
        }
        self.alloc()
    }
    fn fresh(&mut self) -> (u32, i32) {
        self.root += 1;
        (self.root, 0)
    }
    fn put(&mut self, g: usize, h: u8, sym: Option<(u32, i32)>) {
        let sym = sym.unwrap_or_else(|| self.fresh());
        self.st.refs[h as usize] += 1;
        self.st.drop_int(g);
        self.st.loc[g] = Loc::Reg(h);
        self.st.sym[g] = sym;
        self.st.dirty |= 1 << g;
        self.set |= 1 << g;
    }
    fn put_known(&mut self, g: usize, v: u32) {
        self.st.drop_int(g);
        self.st.loc[g] = Loc::Known;
        self.st.sym[g] = (0, v as i32);
        self.st.dirty |= 1 << g;
        self.set |= 1 << g;
    }
    /// The new value of `g` is in memory only.
    fn lost_int(&mut self, g: usize) {
        self.st.drop_int(g);
        self.st.sym[g] = self.fresh();
        self.set |= 1 << g;
    }
    fn copy(&mut self, d: usize, s: usize) {
        if d == s {
            return;
        }
        if let Some(v) = self.st.known(s) {
            self.put_known(d, v);
            return;
        }
        let h = self.get(s);
        self.put(d, h, Some(self.st.sym[s]));
    }
    fn known(&self, g: usize) -> Option<u32> {
        self.st.known(g)
    }
    /// Frees a certain host register for this instruction.
    fn reserve(&mut self, h: u8) {
        if self.st.refs[h as usize] != 0 {
            let n = self.alloc();
            self.asm.mov(n, h);
            for g in 0..34 {
                if self.st.loc[g] == Loc::Reg(h) {
                    self.st.loc[g] = Loc::Reg(n);
                }
            }
            for f in 0..9 {
                if let Cr::Int { a, b, .. } = &mut self.st.cr[f] {
                    if *a == h {
                        *a = n
                    }
                    if *b == Opnd::Reg(h) {
                        *b = Opnd::Reg(n)
                    }
                }
            }
            if let Ca::Shift { a, .. } = &mut self.st.ca
                && *a == h
            {
                *a = n
            }
            self.st.refs[n as usize] = std::mem::take(&mut self.st.refs[h as usize]);
        }
        self.pin |= 1 << h;
    }

    // Condition fields and carry.

    /// Sets the flags. Returns the conditions for lower and greater.
    fn flags(asm: &mut Asm, cr: Cr) -> (u8, u8) {
        match cr {
            Cr::Int { signed, a, b } => {
                match b {
                    Opnd::Reg(b) => asm.alu(Alu::Cmp, a, b),
                    Opnd::Imm(0) => asm.test(a, a),
                    Opnd::Imm(v) => asm.alui(Alu::Cmp, a, v as i32),
                }
                if signed {
                    (cc::L, cc::G)
                } else {
                    (cc::B, cc::A)
                }
            }
            Cr::Float { single, a, b } => {
                asm.v2(!single as u8, 0x2e, a, b);
                (cc::B, cc::A)
            }
            Cr::Mem => unreachable!("a field in memory"),
        }
    }
    /// Computes a field into CL. RAX may hold an address.
    fn nibble(asm: &mut Asm, cr: Cr) {
        let (lower, _) = Self::flags(asm, cr);
        asm.movi_keep(RCX, 4);
        asm.cmov(lower, RCX, Mem::code(pool::EIGHT));
        asm.cmov(cc::E, RCX, Mem::code(pool::EIGHT + 4));
        if matches!(cr, Cr::Float { .. }) {
            asm.cmov(cc::P, RCX, Mem::code(pool::EIGHT + 8));
        } else {
            asm.or8(RCX, overflow());
        }
    }
    fn settle(&mut self, f: usize) {
        if self.st.cr[f] != Cr::Mem {
            Self::nibble(self.asm, self.st.cr[f]);
            self.asm.store8(field(f), RCX);
            self.st.set_cr(f, Cr::Mem);
        }
    }
    fn write_carry(asm: &mut Asm, ca: Ca) {
        if let Ca::Shift { a, n } = ca {
            asm.mov(RCX, a);
            asm.sar(RCX, 31);
            asm.alu(Alu::And, RCX, a);
            asm.testi(RCX, (1u32 << n) - 1);
            asm.setcc(cc::NE, carry());
        }
    }
    fn settle_carry(&mut self) {
        Self::write_carry(self.asm, self.st.ca);
        self.st.set_ca(Ca::Mem);
    }
    fn use_field(&mut self, f: usize) {
        self.cused |= 1 << f & !self.cset
    }
    fn set_field(&mut self, f: usize, cr: Cr) {
        self.cset |= 1 << f;
        self.st.set_cr(f, cr);
    }
    /// Condition of a signed comparison of `h` with 0.
    fn record(&mut self, h: u8) {
        self.set_field(
            0,
            Cr::Int {
                signed: true,
                a: h,
                b: Opnd::Imm(0),
            },
        );
    }
    /// Jumps if a bit of the condition register has this value.
    fn jump_bit(&mut self, bit: usize, value: bool) -> Patches {
        let (f, n) = (bit / 4, bit % 4);
        self.use_field(f);
        let cr = self.st.cr[f];
        let not = !value as u8;
        match cr {
            Cr::Mem => {
                self.asm.test8(field(f), 8 >> n);
                [self.asm.jcc(cc::NE ^ not), 0]
            }
            Cr::Int { .. } if n == 3 => {
                self.asm.test8(overflow(), 1);
                [self.asm.jcc(cc::NE ^ not), 0]
            }
            Cr::Int { .. } => {
                let (lower, greater) = Self::flags(self.asm, cr);
                let c = [lower, greater, cc::E][n];
                [self.asm.jcc(c ^ not), 0]
            }
            Cr::Float { single, a, b } => {
                // "Above" is false for unordered operands.
                let (a, b) = if n == 0 { (b, a) } else { (a, b) };
                Self::flags(self.asm, Cr::Float { single, a, b });
                match (n, value) {
                    (0 | 1, _) => [self.asm.jcc(cc::A ^ not), 0],
                    (2, true) => {
                        let skip = self.asm.jcc8(cc::P);
                        let at = self.asm.jcc(cc::E);
                        self.asm.bind8(skip);
                        [at, 0]
                    }
                    (2, false) => [self.asm.jcc(cc::NE), self.asm.jcc(cc::P)],
                    _ => [self.asm.jcc(cc::P ^ not), 0],
                }
            }
        }
    }
    /// Sets the host carry to the guest carry, or to its inverse.
    fn load_carry(&mut self, inverse: bool) {
        if self.cset >> 9 & 1 == 0 {
            self.cused |= 1 << 9
        }
        if self.st.ca != Ca::Mem {
            self.settle_carry();
        }
        let have = if self.cf.0 == self.asm.pos {
            self.cf.1
        } else {
            self.asm.alui8(Alu::Cmp, carry(), 1);
            true
        };
        if have != inverse {
            self.asm.cmc()
        }
    }
    /// The guest carry becomes the host carry, or its inverse.
    fn save_carry(&mut self, inverse: bool) {
        self.st.set_ca(Ca::Mem);
        self.asm.setcc(cc::B ^ inverse as u8, carry());
        self.cf = (self.asm.pos, inverse);
        self.cset |= 1 << 9;
    }

    // Floating-point registers. `l` is a register times two plus the half.

    fn save_float(asm: &mut Asm, st: &State, f: usize) {
        let l = f * 2;
        let (d, s) = (
            [st.double[l], st.double[l + 1]],
            [st.single[l], st.single[l + 1]],
        );
        let need = !st.saved >> l & 3;
        if need == 3 {
            let x = if d[0] != NO && d[0] & 1 == 0 && d[1] == d[0] + 1 {
                Some(d[0] >> 1)
            } else if d[0] != NO && d[0] & 1 == 0 && d[1] == d[0] {
                asm.v2(3, 0x12, 0, d[0] >> 1);
                Some(0)
            } else if s[0] != NO && s[0] & 1 == 0 && s[1] == s[0] + 1 {
                asm.v2(0, 0x5a, 0, s[0] >> 1);
                Some(0)
            } else if s[0] != NO && s[0] & 1 == 0 && s[1] == s[0] {
                asm.v3(2, 0x5a, 0, s[0] >> 1, s[0] >> 1);
                asm.v2(3, 0x12, 0, 0);
                Some(0)
            } else {
                None
            };
            if let Some(x) = x {
                asm.v2(1, 0x11, x, half(l));
                return;
            }
        }
        for i in 0..2 {
            if need >> i & 1 == 0 {
                continue;
            }
            let to = half(l + i);
            if d[i] != NO {
                // vmovsd or vmovhpd
                if d[i] & 1 == 0 {
                    asm.v2(3, 0x11, d[i] >> 1, to)
                } else {
                    asm.v2(1, 0x17, d[i] >> 1, to)
                }
            } else {
                let x = s[i] >> 1;
                if s[i] & 1 == 0 {
                    asm.v3(2, 0x5a, 0, x, x);
                } else {
                    asm.v2(2, 0x16, 0, x);
                    asm.v3(2, 0x5a, 0, 0, 0);
                }
                asm.v2(3, 0x11, 0, to);
            }
        }
    }
    fn keep_float(&mut self, f: usize) {
        if !self.st.saved >> (f * 2) & 3 != 0 {
            Self::save_float(self.asm, &self.st, f);
            self.st.saved |= 3 << (f * 2);
        }
    }
    fn evict_x(&mut self, x: u8) {
        for f in 0..9 {
            if let Cr::Float { a, b, .. } = self.st.cr[f]
                && (a == x || b == x)
            {
                self.settle(f);
            }
        }
        for l in 0..64 {
            let mut lost = false;
            if self.st.single[l] >> 1 == x && self.st.single[l] != NO {
                lost = self.st.double[l] == NO || self.st.double[l] >> 1 == x;
            }
            if self.st.double[l] >> 1 == x && self.st.double[l] != NO {
                lost |= self.st.single[l] == NO || self.st.single[l] >> 1 == x;
            }
            if lost {
                self.keep_float(l / 2);
            }
        }
        for l in 0..64 {
            if self.st.single[l] >> 1 == x && self.st.single[l] != NO {
                self.st.set_single(l, NO)
            }
            if self.st.double[l] >> 1 == x && self.st.double[l] != NO {
                self.st.set_double(l, NO)
            }
        }
        debug_assert_eq!(self.st.xrefs[x as usize], 0);
    }
    fn xalloc(&mut self) -> u8 {
        let free =
            (FIRST_XMM..16).find(|&x| self.st.xrefs[x as usize] == 0 && self.xpin >> x & 1 == 0);
        let x = free.unwrap_or_else(|| {
            let mut order = [FAR; 16];
            for (l, r) in self.st.single.iter().chain(&self.st.double).enumerate() {
                if *r != NO {
                    let o = &mut order[*r as usize >> 1];
                    *o = (*o).min(self.next().floats[l % 64 / 2]);
                }
            }
            let x = (FIRST_XMM..16)
                .filter(|&x| self.xpin >> x & 1 == 0)
                .max_by_key(|&x| order[x as usize])
                .expect("a host register");
            self.evict_x(x);
            x
        });
        self.xpin |= 1 << x;
        self.st.raw &= !(1 << x);
        self.st.clean &= !(1 << x);
        x
    }
    fn read_half(&mut self, l: usize) {
        self.fused |= 1 << l & !self.fset;
        for x in [self.st.single[l], self.st.double[l]] {
            if x != NO {
                self.xpin |= 1 << (x >> 1)
            }
        }
    }
    fn is_single(&self, l: usize) -> bool {
        self.st.single[l] != NO
    }
    /// True if all these halves are singles, which then stay so for this instruction.
    fn hold_singles(&mut self, halves: &[usize]) -> bool {
        let all = halves.iter().all(|&l| self.is_single(l));
        if all {
            for &l in halves {
                self.xpin |= 1 << (self.st.single[l] >> 1)
            }
        }
        all
    }
    fn raw(&self, x: u8) -> bool {
        self.st.raw >> x & 1 != 0
    }
    fn mark(&mut self, x: u8, raw: bool) {
        self.st.raw = self.st.raw & !(1 << x) | (raw as u16) << x
    }
    /// The new value of `x` has no NaN if none of these has one.
    fn derive(&mut self, x: u8, from: &[u8]) {
        if from.iter().all(|&s| self.st.clean >> s & 1 != 0) {
            self.st.clean |= 1 << x
        }
    }
    /// Which NaN results from two different ones depends on the compiler of the
    /// interpreter, so it executes such an instruction. `operands` are pairs of any
    /// number for the source and its host register.
    fn mixed(&mut self, operands: &[(usize, u8)], n: u8, pair: bool, wide: bool) {
        let open = |i: usize| self.st.clean >> operands[i].1 & 1 == 0;
        let first = (0..operands.len()).find(|&i| open(i));
        let more = first.is_some_and(|f| {
            (f..operands.len()).any(|i| open(i) && operands[i].0 != operands[f].0)
        });
        if !more {
            return;
        }
        let at = if pair {
            // Only the lower two singles count.
            self.asm.v3i(0, 0xc2, 1, n, n, 3);
            self.asm.v2(0, 0x50, RAX, 1);
            self.asm.testi(RAX, 3);
            self.asm.jcc(cc::NE)
        } else {
            self.asm.v2(wide as u8, 0x2e, n, n);
            self.asm.jcc(cc::P)
        };
        self.fail(at);
        self.st.clean |= 1 << n;
        if pair {
            // Both halves of the operands are numbers, too.
            for o in operands {
                self.st.clean |= 1 << o.1
            }
        }
    }
    /// One half as a double in the low half of a host register.
    fn double(&mut self, l: usize) -> u8 {
        self.read_half(l);
        let d = self.st.double[l];
        if d != NO && d & 1 == 0 {
            return d >> 1;
        }
        let n = self.xalloc();
        if d != NO {
            self.asm.v3(1, 0x15, n, d >> 1, d >> 1);
            self.derive(n, &[d >> 1]);
            return n;
        }
        let s = self.st.single[l];
        if s != NO {
            if s & 1 == 0 {
                self.asm.v3(2, 0x5a, n, s >> 1, s >> 1);
            } else {
                self.asm.v2(2, 0x16, n, s >> 1);
                self.asm.v3(2, 0x5a, n, n, n);
            }
            self.derive(n, &[s >> 1]);
            let other = l ^ 1;
            if self.st.single[other] == s && self.st.double[other] == NO {
                self.st.set_double(other, n * 2);
            }
        } else {
            debug_assert!(self.st.saved >> l & 1 != 0);
            self.asm.v2(3, 0x10, n, half(l));
        }
        self.st.set_double(l, n * 2);
        n
    }
    /// The same as a single. The half has to be one.
    fn single(&mut self, l: usize) -> u8 {
        self.read_half(l);
        let s = self.st.single[l];
        debug_assert!(s != NO);
        if s & 1 == 0 {
            return s >> 1;
        }
        let n = self.xalloc();
        self.asm.v2(2, 0x16, n, s >> 1);
        self.mark(n, self.raw(s >> 1));
        self.derive(n, &[s >> 1]);
        n
    }
    /// Both halves as doubles.
    fn doubles(&mut self, f: usize) -> u8 {
        let l = f * 2;
        self.read_half(l);
        self.read_half(l + 1);
        let d = [self.st.double[l], self.st.double[l + 1]];
        if d[0] != NO && d[0] & 1 == 0 && d[1] == d[0] + 1 {
            return d[0] >> 1;
        }
        let n;
        if d[0] != NO && d[1] != NO {
            n = self.xalloc();
            self.asm
                .v3i(1, 0xc6, n, d[0] >> 1, d[1] >> 1, d[0] & 1 | (d[1] & 1) << 1);
            self.derive(n, &[d[0] >> 1, d[1] >> 1]);
        } else if self.is_single(l) && self.is_single(l + 1) {
            let s = self.singles(f);
            n = self.xalloc();
            self.asm.v2(0, 0x5a, n, s);
            self.derive(n, &[s]);
        } else if self.st.saved >> l & 3 == 3 {
            n = self.xalloc();
            self.asm.v2(1, 0x10, n, half(l));
        } else {
            let (a, b) = (self.double(l), self.double(l + 1));
            n = self.xalloc();
            self.asm.v3(1, 0x14, n, a, b);
            self.derive(n, &[a, b]);
        }
        self.st.set_double(l, n * 2);
        self.st.set_double(l + 1, n * 2 + 1);
        n
    }
    /// Both halves as singles. Both have to be.
    fn singles(&mut self, f: usize) -> u8 {
        let l = f * 2;
        self.read_half(l);
        self.read_half(l + 1);
        let s = [self.st.single[l], self.st.single[l + 1]];
        debug_assert!(s[0] != NO && s[1] != NO);
        if s[0] & 1 == 0 && s[1] == s[0] + 1 {
            return s[0] >> 1;
        }
        let n = self.xalloc();
        let (x, y) = (s[0] >> 1, s[1] >> 1);
        if s[0] == s[1] {
            let code = if s[0] & 1 == 0 { 0x12 } else { 0x16 };
            self.asm.v2(2, code, n, x);
        } else {
            let first = if s[0] & 1 == 0 {
                x
            } else {
                self.asm.v2(2, 0x16, n, x);
                n
            };
            self.asm.v3a(0x21, n, first, y, (s[1] & 1) << 6 | 0x10);
        }
        self.mark(n, self.raw(x) || self.raw(y));
        self.derive(n, &[x, y]);
        self.st.set_single(l, n * 2);
        self.st.set_single(l + 1, n * 2 + 1);
        n
    }
    /// One half in both halves of a host register.
    fn spread(&mut self, l: usize, single: bool) -> u8 {
        self.read_half(l);
        if single {
            let s = self.st.single[l];
            let n = self.xalloc();
            self.asm
                .v2(2, if s & 1 == 0 { 0x12 } else { 0x16 }, n, s >> 1);
            self.derive(n, &[s >> 1]);
            return n;
        }
        let d = self.st.double[l];
        if d != NO && d & 1 != 0 {
            let n = self.xalloc();
            self.asm.v3(1, 0x15, n, d >> 1, d >> 1);
            self.derive(n, &[d >> 1]);
            return n;
        }
        let x = self.double(l);
        let n = self.xalloc();
        self.asm.v2(3, 0x12, n, x);
        self.derive(n, &[x]);
        n
    }
    fn wrote_half(&mut self, l: usize) {
        self.st.saved &= !(1 << l);
        self.fset |= 1 << l;
    }
    fn put_double(&mut self, l: usize, x: u8) {
        self.st.set_single(l, NO);
        self.st.set_double(l, x);
        self.wrote_half(l);
    }
    fn put_single(&mut self, l: usize, x: u8) {
        self.st.set_double(l, NO);
        self.st.set_single(l, x);
        self.wrote_half(l);
    }
    fn put_singles(&mut self, f: usize, x: u8) {
        self.put_single(f * 2, x * 2);
        self.put_single(f * 2 + 1, x * 2 + 1);
    }
    /// One single in both halves.
    fn put_scalar(&mut self, f: usize, x: u8) {
        self.put_single(f * 2, x * 2);
        self.put_single(f * 2 + 1, x * 2);
    }
    /// The copies of a half in host registers, at least one.
    fn copies(&mut self, l: usize) -> (u8, u8) {
        self.read_half(l);
        if self.st.single[l] == NO && self.st.double[l] == NO {
            let other = l ^ 1;
            if self.st.saved >> other & 1 != 0
                && self.st.single[other] == NO
                && self.st.double[other] == NO
            {
                self.doubles(l / 2);
            } else {
                self.double(l);
            }
        }
        (self.st.single[l], self.st.double[l])
    }
    fn put_copies(&mut self, l: usize, (s, d): (u8, u8)) {
        self.st.set_single(l, s);
        self.st.set_double(l, d);
        self.wrote_half(l);
    }
    /// Doubles in the low halves are rounded to singles.
    fn round(&mut self, x: u8, pair: bool) {
        if pair {
            self.asm.v2(1, 0x5a, x, x)
        } else {
            self.asm.v3(3, 0x5a, x, x, x)
        }
    }
    /// Signaling NaNs become quiet as by a conversion.
    fn quiet(&mut self, x: u8) {
        if self.raw(x) {
            self.asm.v3(0, 0x57, 0, 0, 0);
            self.asm.v3(0, SUB, x, x, 0);
            self.mark(x, false);
        }
    }

    // Addresses.

    /// The interpreter executes this instruction if one of the jumps is taken.
    fn fail(&mut self, at: usize) {
        let pc = self.trace.ins[self.i].pc;
        self.leave([at, 0], Way::Step(pc), self.i as u32);
    }
    fn leave(&mut self, at: Patches, way: Way, done: u32) {
        self.stubs.push(Stub {
            at,
            again: None,
            state: self.st.clone(),
            way,
            done,
        });
    }
    /// Leaves the usual path at `at` for the second check, which comes back here.
    fn second(&mut self, at: usize, from: Place, len: i32, write: bool) {
        self.fail(at);
        self.stubs.last_mut().unwrap().again = Some(Again {
            from,
            len,
            write,
            back: self.asm.pos,
        });
    }
    /// The range of offsets from this value that the trace accesses from here on, and
    /// whether it writes there.
    fn hull(&self, root: u32, lo: i32, hi: i32, write: bool) -> (i32, i32, bool) {
        let (mut lo, mut hi, mut write) = (lo, hi, write);
        let longest = if self.kind == Kind::Espresso {
            0x8000
        } else {
            space::PAGE as i32
        };
        let mut held: [Option<i32>; 32] =
            std::array::from_fn(|g| (self.st.sym[g].0 == root).then_some(self.st.sym[g].1));
        for (ins, uses) in self.trace.ins[self.i..].iter().zip(&self.uses[self.i..]) {
            let w = ins.w;
            let op = w >> 26;
            let (d, a, b) = (w >> 21 & 31, (w >> 16 & 31) as usize, w >> 11 & 31);
            let imm = w as i16 as i32;
            let from = if a == 0 { None } else { held[a] };
            let access = match op {
                32..=45 | 48..=55 => {
                    let size = match op & !1 {
                        34 | 38 => 1,
                        40 | 42 | 44 => 2,
                        50 | 54 => 8,
                        _ => 4,
                    };
                    Some((imm, size))
                }
                46 | 47 => Some((imm, (32 - d as i32) * 4)),
                56 | 57 | 60 | 61 => Some(((w << 20) as i32 >> 20, 8)),
                _ => None,
            };
            if let (Some(from), Some((disp, size))) = (from, access) {
                let at = from + disp;
                let (l, h) = (lo.min(at), hi.max(at + size));
                if h - l <= longest {
                    (lo, hi) = (l, h);
                    write |= matches!(op, 36..=39 | 44 | 45 | 47 | 52..=55 | 60 | 61);
                }
            }
            let mut writes = uses.writes as u32;
            while writes != 0 {
                let g = writes.trailing_zeros() as usize;
                writes &= writes - 1;
                held[g] = match op {
                    14 => from.map(|v| v + imm),
                    31 if w >> 1 & 1023 == 444 && d == b => held[d as usize],
                    33..=45 | 49..=55 if g == a && op & 1 != 0 => from.map(|v| v + imm),
                    57 | 61 => from.map(|v| v + ((w << 20) as i32 >> 20)),
                    _ => None,
                }
                .filter(|v| v.abs() < 1 << 18);
            }
        }
        (lo, hi, write)
    }
    /// The operand for an access to a register plus displacement. Leaves RCX alone.
    fn address(&mut self, a: usize, disp: i32, size: i32, write: bool) -> Mem {
        let base = if a == 0 { Some(0) } else { self.known(a) };
        if let Some(v) = base {
            return self.fixed(a, v.wrapping_add_signed(disp), disp, size, write);
        }
        let h = self.get(a);
        let (root, off) = self.st.sym[a];
        let at = off + disp;
        let old = self.st.range(root);
        if !old.is_some_and(|(lo, hi, w)| lo <= at && at + size <= hi && w >= write) {
            if self.kind != Kind::Espresso {
                self.pages(h, off, root, (at, at + size, write), old);
                return Mem::indexed(RBX, h, disp);
            }
            let (mut lo, mut hi, mut write) = self.hull(root, at, at + size, write);
            if let Some((l, h, w)) = old
                && hi.max(h) - lo.min(l) <= 0x20000
            {
                (lo, hi, write) = (lo.min(l), hi.max(h), write | w);
            }
            let out = if self.whole {
                self.asm.lea(RAX, Mem::at(h, lo - off - FIRST));
                self.asm
                    .alui(Alu::Cmp, RAX, LIMIT as i32 - FIRST - (hi - lo));
                self.asm.jcc(cc::A)
            } else {
                self.asm.jmp()
            };
            self.second(out, Place::Near(h, lo - off), hi - lo, write);
            self.st.check(root, lo, hi, write);
        }
        Mem::indexed(RBX, h, disp)
    }
    fn hint(&self) -> u8 {
        let pc = self.trace.ins[self.i].pc;
        self.hints.and_then(|h| h.get(&pc)).map_or(0, |h| h.0)
    }
    /// GameCube and Wii: checks the pages around an access with a base in `h`.
    fn pages(
        &mut self,
        h: u8,
        off: i32,
        root: u32,
        (lo, hi, write): (i32, i32, bool),
        old: Option<(i32, i32, bool)>,
    ) {
        if write && self.hint() & hint::LINE != 0 {
            self.lines(Place::Near(h, lo.wrapping_sub(off)), hi - lo);
            return;
        }
        let (mut lo, mut hi, mut write) = (lo, hi, write);
        if self.hint() & hint::NARROW == 0 {
            (lo, hi, write) = self.hull(root, lo, hi, write);
            if let Some((l, h, w)) = old
                && hi.max(h) - lo.min(l) <= space::PAGE as i32
            {
                (lo, hi, write) = (lo.min(l), hi.max(h), write | w);
            }
        }
        self.asm.lea(RAX, Mem::at(h, lo.wrapping_sub(off)));
        self.asm.shr(RAX, space::SHIFT as u8);
        self.asm.test8(
            Mem::indexed(RBX, RAX, -space::TABLE),
            if write { space::WRITE } else { space::READ },
        );
        let out = self.asm.jcc(cc::E);
        self.second(out, Place::Near(h, lo.wrapping_sub(off)), hi - lo, write);
        self.st.check(root, lo, hi, write);
    }
    /// GameCube and Wii: checks the lines of a store to a page that has code elsewhere.
    fn lines(&mut self, from: Place, len: i32) {
        let mut out = [0; 2];
        for (out, at) in out.iter_mut().zip([0, len - 1]) {
            Self::probe(self.asm, from, at, (space::LINE, -space::LINES, 1));
            *out = self.asm.jcc(cc::E);
        }
        let pc = self.trace.ins[self.i].pc;
        self.leave(out, Way::Step(pc), self.i as u32);
        self.stubs.last_mut().unwrap().again = Some(Again {
            from,
            len,
            write: true,
            back: self.asm.pos,
        });
    }
    /// The same for an address that is known.
    fn page(&mut self, a: usize, at: u32, disp: i32, size: i32, write: bool) -> Mem {
        let Kind::Gekko(second) = self.kind else {
            unreachable!("only for the GameCube and Wii")
        };
        let end = at.wrapping_add(size as u32 - 1);
        if !Self::there(at, second) || !Self::there(end, second) {
            let out = self.asm.jmp();
            self.fail(out);
            return Mem::at(RBX, 0);
        }
        let covered = self
            .st
            .range(0)
            .is_some_and(|(lo, hi, w)| lo <= at as i32 && at as i32 + size <= hi && w >= write);
        if !covered && write && self.hint() & hint::LINE != 0 {
            self.lines(Place::Fixed(at), size);
        } else if !covered {
            let bit = if write { space::WRITE1 } else { space::READ1 };
            let pages = [at, end].map(|p| (p >> space::SHIFT) as i32);
            let mut out = [0; 2];
            for i in 0..1 + usize::from(pages[0] != pages[1]) {
                self.asm.test8(Mem::at(RBX, pages[i] - space::TABLE), bit);
                out[i] = self.asm.jcc(cc::E);
            }
            let pc = self.trace.ins[self.i].pc;
            self.leave(out, Way::Step(pc), self.i as u32);
            if pages[0] == pages[1] {
                let first = pages[0] << space::SHIFT;
                let write = write || self.st.range(0).is_some_and(|(lo, _, w)| lo == first && w);
                self.st
                    .check(0, first, first.wrapping_add(space::PAGE as i32), write);
            }
        }
        if at < 0x8000_0000 {
            return Mem::at(RBX, at as i32);
        }
        // The distance from the base would have the wrong sign.
        let h = self.get(a);
        Mem::indexed(RBX, h, disp)
    }
    /// GameCube and Wii: a known address that is no memory.
    fn device(&self, a: usize, disp: i32) -> bool {
        let Kind::Gekko(second) = self.kind else {
            return false;
        };
        let base = if a == 0 { Some(0) } else { self.known(a) };
        base.is_some_and(|v| !Self::there(v.wrapping_add_signed(disp), second))
    }
    fn there(at: u32, second: u32) -> bool {
        let p = at & 0x3fff_ffff;
        at >> 30 != 1 && (p < RAM as u32 || p.wrapping_sub(0x1000_0000) < second)
            || at >> 14 == 0xe000_0000 >> 14
    }
    /// The place in the write-gather buffer if this store goes there. The end of the
    /// buffer is in RAX.
    fn pipe(&mut self, a: usize, disp: i32) -> Option<Mem> {
        if self.kind == Kind::Espresso {
            return None;
        }
        if let Some(v) = if a == 0 { Some(0) } else { self.known(a) } {
            if v.wrapping_add_signed(disp) & !31 != GATHER {
                return None;
            }
        } else {
            let (root, off) = self.st.sym[a];
            let at = off.wrapping_add(disp);
            let same = self
                .st
                .pipe
                .is_some_and(|(r, o)| r == root && (0..32).contains(&at.wrapping_sub(o)));
            if !same {
                if self.hint() & hint::PIPE == 0 {
                    return None;
                }
                let h = self.get(a);
                self.asm.lea(RAX, Mem::at(h, disp));
                self.asm.alui(Alu::Cmp, RAX, GATHER as i32);
                let out = self.asm.jcc(cc::NE);
                self.fail(out);
                self.st.pipe = Some((root, at));
            }
        }
        self.asm.mov(RAX, Mem::at(RBX, -space::PIPE));
        let bytes = offset_of!(space::Pipe, bytes) as i32;
        const { assert!(offset_of!(space::Pipe, len) == 0) };
        Some(Mem::indexed(RBX, RAX, bytes - space::PIPE))
    }
    /// After a store to the write-gather buffer.
    fn piped(&mut self, size: i32) {
        self.asm.alui(Alu::Add, RAX, size);
        self.asm.store(Mem::at(RBX, -space::PIPE), RAX);
        self.asm.alui(Alu::Cmp, RAX, 32);
        let at = self.asm.jcc(cc::AE);
        let back = self.asm.pos;
        let next = self.trace.ins[self.i].pc.wrapping_add(4);
        self.leave([at, 0], Way::Burst(next, back), self.i as u32 + 1);
    }
    /// Leaves the instruction to the interpreter if a unit is not enabled.
    fn units(&mut self, bits: u8) {
        let need = bits & !self.st.unit;
        if self.kind == Kind::Espresso || need == 0 {
            return;
        }
        let place = native(offset_of!(Native, unit));
        let out = if need.is_power_of_two() {
            self.asm.test8(place, need);
            self.asm.jcc(cc::E)
        } else {
            self.asm.movzx8(RAX, place);
            self.asm.not(RAX);
            self.asm.testi(RAX, u32::from(need));
            self.asm.jcc(cc::NE)
        };
        self.fail(out);
        self.st.unit |= need;
    }
    /// The operand for the address `at`, which is register `a` plus `disp`.
    fn fixed(&mut self, a: usize, at: u32, disp: i32, size: i32, write: bool) -> Mem {
        if self.kind != Kind::Espresso {
            return self.page(a, at, disp, size, write);
        }
        let main = at >= FIRST as u32 && at as usize + size as usize <= LIMIT;
        if self.whole && main {
            return Mem::at(RBX, at as i32);
        }
        if !Memory::range(at, size as usize) || a == 0 && !main {
            let out = self.asm.jmp();
            self.fail(out);
            return Mem::at(RBX, FIRST);
        }
        let blocks = [at, at + size as u32 - 1].map(|p| (p >> SHIFT) as i32);
        let mut out = [0; 2];
        for i in 0..1 + usize::from(blocks[0] != blocks[1]) {
            self.asm.test8(Mem::at(RBX, blocks[i]), Self::bit(write));
            out[i] = self.asm.jcc(cc::E);
        }
        let pc = self.trace.ins[self.i].pc;
        self.leave(out, Way::Step(pc), self.i as u32);
        if main {
            return Mem::at(RBX, at as i32);
        }
        // The distance from the base would have the wrong sign.
        let h = self.get(a);
        Mem::indexed(RBX, h, disp)
    }
    fn bit(write: bool) -> u8 {
        if write { WRITE } else { READ }
    }
    /// Tests the entry of a table for an address: shift, start and bit.
    fn probe(asm: &mut Asm, from: Place, at: i32, (shift, table, bit): (u32, i32, u8)) {
        let r = match from {
            Place::Near(h, off) => {
                asm.lea(RAX, Mem::at(h, off.wrapping_add(at)));
                RAX
            }
            Place::Sum => {
                asm.lea(RCX, Mem::at(RAX, at));
                RCX
            }
            Place::Fixed(p) => {
                let entry = (p.wrapping_add_signed(at) >> shift) as i32;
                asm.test8(Mem::at(RBX, entry + table), bit);
                return;
            }
        };
        asm.shr(r, shift as u8);
        asm.test8(Mem::indexed(RBX, r, table), bit);
    }
    /// Code of the second check. The jump that it returns is taken without success.
    fn check_blocks(asm: &mut Asm, again: Again, kind: Kind) -> usize {
        let Again {
            from,
            len,
            write,
            back,
        } = again;
        let mut out = 0;
        let place = if kind == Kind::Espresso {
            (SHIFT, 0, Self::bit(write))
        } else if write {
            (space::SHIFT, -space::TABLE, space::WRITE1)
        } else {
            (space::SHIFT, -space::TABLE, space::READ1)
        };
        // A range is never longer than a block, so its ends decide. An address that
        // wraps around has an end in the first or last block, which never have a bit.
        for (last, at) in [(false, 0), (true, len - 1)] {
            Self::probe(asm, from, at, place);
            if last {
                let good = asm.jcc(cc::NE);
                asm.link(good, back);
            } else {
                out = asm.jcc8(cc::E);
            }
        }
        out
    }
    /// The operand for the sum of two registers, which is left in RAX.
    fn indexed(&mut self, a: usize, b: usize, size: i32, write: bool) -> Mem {
        let hb = self.get(b);
        if a == 0 {
            self.asm.mov(RAX, hb);
        } else {
            let ha = self.get(a);
            self.asm.lea(RAX, Mem::indexed(ha, hb, 0));
        }
        self.sum(size, write)
    }
    /// The operand for the address in RAX.
    fn sum(&mut self, size: i32, write: bool) -> Mem {
        if write && self.kind != Kind::Espresso && self.hint() & hint::LINE != 0 {
            self.lines(Place::Sum, size);
            return Mem::indexed(RBX, RAX, 0);
        }
        let out = if self.kind != Kind::Espresso {
            self.asm.mov(RCX, RAX);
            self.asm.shr(RCX, space::SHIFT as u8);
            self.asm.test8(
                Mem::indexed(RBX, RCX, -space::TABLE),
                if write { space::WRITE } else { space::READ },
            );
            self.asm.jcc(cc::E)
        } else if self.whole {
            self.asm.lea(RCX, Mem::at(RAX, -FIRST));
            self.asm.alui(Alu::Cmp, RCX, LIMIT as i32 - FIRST - size);
            self.asm.jcc(cc::A)
        } else {
            self.asm.jmp()
        };
        self.second(out, Place::Sum, size, write);
        Mem::indexed(RBX, RAX, 0)
    }

    // Ways out.

    /// Writes everything back that differs from the memory.
    fn spill(asm: &mut Asm, st: &State) {
        for f in 0..9 {
            let cr = st.cr[f];
            if cr == Cr::Mem || st.cr[..f].contains(&cr) {
                continue;
            }
            Self::nibble(asm, cr);
            for g in f..9 {
                if st.cr[g] == cr {
                    asm.store8(field(g), RCX)
                }
            }
        }
        Self::write_carry(asm, st.ca);
        let mut dirty = st.dirty;
        while dirty != 0 {
            let g = dirty.trailing_zeros() as usize;
            dirty &= dirty - 1;
            match st.loc[g] {
                Loc::Reg(h) => asm.store(gpr(g), h),
                _ => asm.storei(gpr(g), st.sym[g].1 as u32),
            }
        }
        for f in 0..32 {
            if !st.saved >> (f * 2) & 3 != 0 {
                Self::save_float(asm, st, f)
            }
        }
    }
    fn goto(&mut self, pc: u32) {
        let slot = self.kind.slot(pc).and_then(|at| self.table.get(at));
        let entry = slot.copied().unwrap_or(0);
        if entry != 0 {
            self.asm.jmp_to(entry as usize);
            return;
        }
        // Later to the trace, until then to the next instruction.
        let at = self.asm.jmp();
        self.asm.bind(at);
        self.links.push((pc, at));
        self.asm.storei(pc_slot(), pc);
        self.asm.jmp_to(pool::MISS);
    }
    fn finish_with(&mut self, pc: u32, why: u32) {
        self.asm.storei(pc_slot(), pc);
        self.asm.movi(RAX, why);
        self.asm.jmp_to(pool::LEAVE);
    }
    /// Jumps to the address in a guest register whose place is known.
    fn dispatch(asm: &mut Asm, from: impl Into<Rm>, limit: usize, kind: Kind) {
        asm.mov(RAX, from);
        asm.alui(Alu::And, RAX, -4);
        if kind != Kind::Espresso {
            asm.lea(RCX, Mem::at(RAX, i32::MIN));
            asm.alui(Alu::Cmp, RCX, RAM as i32);
            let out = asm.jcc(cc::AE);
            asm.link(out, pool::FAR);
            Self::enter_slot(asm);
            return;
        }
        asm.alui(Alu::Cmp, RAX, limit as i32);
        let out = asm.jcc(cc::AE);
        asm.link(out, pool::START);
        asm.mov64(RCX, native(offset_of!(Native, table)));
        asm.mov(RCX, Mem::indexed(RCX, RAX, 0));
        asm.lea64(RDX, Mem::code(0));
        asm.alu64(Alu::Add, RCX, RDX);
        asm.jmpr(RCX);
    }
    /// Jumps to the trace whose place in the table is in RCX, and its address in RAX.
    fn enter_slot(asm: &mut Asm) {
        asm.mov64(RDX, native(offset_of!(Native, table)));
        asm.mov(RCX, Mem::indexed(RDX, RCX, 0));
        asm.lea64(RDX, Mem::code(0));
        asm.alu64(Alu::Add, RCX, RDX);
        asm.jmpr(RCX);
    }
    /// The fixed code for the GameCube and Wii.
    pub fn fixed_code(asm: &mut Asm, second: u32) {
        let end = std::mem::replace(&mut asm.pos, pool::FAR);
        asm.lea(RCX, Mem::at(RAX, 0x9000_0000u32.wrapping_neg() as i32));
        asm.alui(Alu::Cmp, RCX, second as i32);
        let other = asm.jcc8(cc::AE);
        asm.alui(Alu::Add, RCX, RAM as i32);
        let good = asm.jmp8();
        asm.bind8(other);
        asm.lea(RCX, Mem::at(RAX, RAM as i32 + second as i32));
        asm.alui(Alu::Cmp, RAX, RAM as i32);
        let low = asm.jcc8(cc::B);
        asm.lea(RCX, Mem::at(RAX, 0xc000_0000u32.wrapping_neg() as i32));
        asm.alui(Alu::Cmp, RCX, RAM as i32);
        let out = asm.jcc(cc::AE);
        asm.link(out, pool::START);
        asm.alui(Alu::Add, RCX, 2 * RAM as i32 + second as i32);
        asm.bind8(low);
        asm.bind8(good);
        Self::enter_slot(asm);
        assert!(asm.pos <= pool::BURST);
        asm.pos = pool::BURST;
        // All registers that the called function may change, and 16 byte alignment.
        const FRAME: i32 = 14 * 16 + 7 * 8;
        let kept = [RSI, RDI, RDX, R8, R9, R10, R11];
        asm.alui64(Alu::Sub, RSP, FRAME);
        for x in 2..16u8 {
            asm.v2(0, 0x29, x, Mem::at(RSP, (i32::from(x) - 2) * 16));
        }
        for (i, r) in kept.into_iter().enumerate() {
            asm.store64(Mem::at(RSP, 14 * 16 + 8 * i as i32), r);
        }
        asm.mov64(RDI, native(offset_of!(Native, bus)));
        asm.mov64(RAX, native(offset_of!(Native, burst)));
        asm.callr(RAX);
        for x in 2..16u8 {
            asm.v2(0, 0x28, x, Mem::at(RSP, (i32::from(x) - 2) * 16));
        }
        for (i, r) in kept.into_iter().enumerate() {
            asm.mov64(r, Mem::at(RSP, 14 * 16 + 8 * i as i32));
        }
        asm.alui64(Alu::Add, RSP, FRAME);
        asm.ret();
        assert!(asm.pos <= pool::END);
        asm.pos = end;
    }
    fn limit(&self) -> usize {
        self.table.len() * 4
    }
    fn out(&mut self, stub: Stub, total: u32) {
        for at in stub.at {
            if at != 0 {
                self.asm.bind(at)
            }
        }
        if let Some(again) = stub.again {
            let out = Self::check_blocks(self.asm, again, self.kind);
            self.asm.bind8(out);
        }
        if let Way::Burst(_, back) = stub.way {
            self.asm.call_to(pool::BURST);
            self.asm.test(RAX, RAX);
            let good = self.asm.jcc(cc::E);
            self.asm.link(good, back);
        }
        Self::spill(self.asm, &stub.state);
        let back = total - stub.done;
        if back != 0 {
            self.asm.alui64(Alu::Add, R15, back as i32);
        }
        match stub.way {
            Way::Link(pc) => self.goto(pc),
            Way::Register(g) => {
                let limit = self.limit();
                match stub.state.loc[g] {
                    Loc::Reg(h) => Self::dispatch(self.asm, h, limit, self.kind),
                    _ => Self::dispatch(self.asm, gpr(g), limit, self.kind),
                }
            }
            Way::Step(pc) => {
                if self.kind != Kind::Espresso {
                    let head = self.trace.ins[0].pc;
                    self.asm.storei(native(offset_of!(Native, arg)), head);
                }
                self.finish_with(pc, reason::STEP)
            }
            Way::Event(pc) | Way::Burst(pc, _) => self.finish_with(pc, reason::EVENT),
            Way::Low => self.finish_with(self.trace.ins[0].pc, reason::LOW),
            Way::Stale(pc) => {
                let head = self.trace.ins[0].pc;
                self.asm.storei(native(offset_of!(Native, arg)), head);
                self.finish_with(pc, reason::STALE)
            }
        }
    }

    // The trace.

    /// Takes the cycles of the whole trace.
    fn charge(&mut self) {
        let at = self.asm.alui64_long(Alu::Sub, R15, 0);
        self.counts.push((at, 0, 1));
        let low = self.asm.jcc(cc::L);
        self.leave([low, 0], Way::Low, 0);
    }
    /// Returns the instructions that were translated.
    fn pass(&mut self) -> usize {
        for i in 0..self.trace.ins.len() {
            self.i = i;
            self.pin = 0;
            self.xpin = 0;
            if !self.instruction(self.trace.ins[i]) {
                return i;
            }
        }
        self.i = self.trace.ins.len();
        self.pin = 0;
        self.xpin = 0;
        self.i
    }
    /// Places the ways out at `cold`. None if the first instruction is not supported.
    pub fn run(mut self, cold: usize) -> Option<Output> {
        let entry = self.asm.pos;
        self.charge();
        let done = self.pass();
        if done == 0 {
            self.asm.pos = entry;
            return None;
        }
        let mut looped = false;
        if done < self.trace.ins.len() {
            Self::spill(self.asm, &self.st);
            self.finish_with(self.trace.ins[done].pc, reason::STEP);
        } else {
            match self.trace.end {
                End::Loop => {
                    looped = true;
                    let same = self.used & self.set == 0
                        && self.fused & self.fset == 0
                        && self.cused & self.cset == 0;
                    if self.pure && same {
                        // Every further round is the same until the time is over.
                        Self::spill(self.asm, &self.st);
                        self.asm
                            .storei(native(offset_of!(Native, arg)), done as u32);
                        self.finish_with(self.trace.ins[0].pc, reason::IDLE);
                    } else {
                        self.repeat(entry);
                    }
                }
                End::Jump(pc) => {
                    Self::spill(self.asm, &self.st);
                    self.goto(pc);
                }
                End::Step(pc) => {
                    Self::spill(self.asm, &self.st);
                    self.finish_with(pc, reason::STEP);
                }
                End::Lr | End::Ctr => self.indirect(),
            }
        }
        let end = std::mem::replace(&mut self.asm.pos, cold);
        for stub in std::mem::take(&mut self.stubs) {
            self.out(stub, done as u32);
        }
        for (at, add, factor) in std::mem::take(&mut self.counts) {
            self.asm.poke32(at, (add + factor * done as i32) as u32);
        }
        let cold = std::mem::replace(&mut self.asm.pos, end);
        Some(Output {
            links: self.links,
            looped,
            cold,
        })
    }
    fn indirect(&mut self) {
        let last = self.trace.ins[self.trace.ins.len() - 1];
        let g = if self.trace.end == End::Lr { LR } else { CTR };
        if self.set >> g & 1 == 0 {
            self.used |= 1 << g
        }
        let known = self.known(g).map(|v| v & !3);
        let mut from: Rm = match self.st.loc[g] {
            Loc::Reg(h) => h.into(),
            _ => gpr(g).into(),
        };
        if last.w & 1 != 0 {
            if g == LR && known.is_none() {
                // The old value is the target.
                from = self.get(LR).into();
            }
            self.put_known(LR, last.pc.wrapping_add(4));
        }
        Self::spill(self.asm, &self.st);
        match known {
            Some(pc) if self.kind.slot(pc).is_some_and(|at| at < self.table.len()) => self.goto(pc),
            Some(pc) => self.finish_with(pc, reason::STEP),
            None => {
                let limit = self.limit();
                Self::dispatch(self.asm, from, limit, self.kind)
            }
        }
    }

    // Loops.

    /// A second copy of the loop body starts with the registers as the first one left
    /// them and ends in the same way.
    fn repeat(&mut self, entry: usize) {
        let start = (self.asm.pos, self.stubs.len(), self.counts.len());
        let first = self.st.clone();
        let gqr = self.first_gqr;
        let mut spill = Spill::default();
        for _ in 0..4 {
            for f in 0..9 {
                if spill.fields >> f & 1 != 0 {
                    self.settle(f)
                }
            }
            if spill.carry {
                self.settle_carry()
            }
            for g in 0..34 {
                if spill.ints >> g & 1 != 0 {
                    self.save_int(g);
                    self.st.drop_int(g);
                }
            }
            for l in 0..64 {
                if spill.halves >> l & 1 != 0 {
                    self.keep_float(l / 2);
                    self.st.set_single(l, NO);
                    self.st.set_double(l, NO);
                }
            }
            for g in 0..34 {
                if self.set >> g & 1 != 0 && self.st.loc[g] != Loc::Known {
                    self.st.sym[g] = self.fresh();
                }
            }
            self.st.clean = 0;
            if self.unsteady {
                (self.st.gqr, self.st.unit) = (0, 0);
                self.gqr = gqr;
            }
            let top = self.st.clone();
            let label = self.asm.pos;
            self.cf.0 = 0;
            self.charge();
            self.pass();
            let more = self.close(&top);
            if more == Spill::default() {
                self.asm.jmp_to(label);
                return;
            }
            spill.ints |= more.ints;
            spill.halves |= more.halves;
            spill.fields |= more.fields;
            spill.carry |= more.carry;
            self.asm.pos = start.0;
            self.stubs.truncate(start.1);
            self.counts.truncate(start.2);
            self.st = first.clone();
        }
        Self::spill(self.asm, &self.st);
        self.asm.jmp_to(entry);
    }
    /// Brings the registers to the places in `top`. Returns what cannot be there.
    fn close(&mut self, top: &State) -> Spill {
        let mut bad = Spill::default();
        // Sources for the host registers in use at the top.
        let mut ints: [Option<Opnd>; 16] = [None; 16];
        let mut loads: Vec<(u8, usize)> = Vec::new();
        for g in 0..34 {
            match top.loc[g] {
                Loc::Mem => {}
                Loc::Known => {
                    if self.known(g) != top.known(g) {
                        bad.ints |= 1 << g
                    }
                }
                Loc::Reg(h) => {
                    let from = &mut ints[h as usize];
                    match self.st.loc[g] {
                        Loc::Reg(x) => {
                            if !matches!(from, Some(Opnd::Reg(_))) {
                                *from = Some(Opnd::Reg(x))
                            }
                        }
                        Loc::Known => {
                            if from.is_none() {
                                *from = Some(Opnd::Imm(self.st.sym[g].1 as u32))
                            }
                        }
                        Loc::Mem => loads.push((h, g)),
                    }
                }
            }
        }
        let mut floats: [Option<u8>; 16] = [None; 16];
        for f in 0..9 {
            let same = match (top.cr[f], self.st.cr[f]) {
                (Cr::Mem, _) => true,
                (
                    Cr::Int { signed, a, b },
                    Cr::Int {
                        signed: signed2,
                        a: a2,
                        b: b2,
                    },
                ) => {
                    ints[a as usize].get_or_insert(Opnd::Reg(a2));
                    signed == signed2
                        && match (b, b2) {
                            (Opnd::Reg(b), b2) => {
                                ints[b as usize].get_or_insert(b2);
                                true
                            }
                            (b, b2) => b == b2,
                        }
                }
                (
                    Cr::Float { single, a, b },
                    Cr::Float {
                        single: single2,
                        a: a2,
                        b: b2,
                    },
                ) => {
                    let mut ok = single == single2;
                    for (x, x2) in [(a, a2), (b, b2)] {
                        ok &= *floats[x as usize].get_or_insert(x2) == x2;
                    }
                    ok
                }
                _ => false,
            };
            if !same {
                bad.fields |= 1 << f
            }
        }
        match (top.ca, self.st.ca) {
            (Ca::Mem, _) => {}
            (Ca::Shift { a, n }, Ca::Shift { a: a2, n: n2 }) if n == n2 => {
                ints[a as usize].get_or_insert(Opnd::Reg(a2));
            }
            _ => bad.carry = true,
        }
        for l in 0..64 {
            for (to, from) in [
                (top.single[l], self.st.single[l]),
                (top.double[l], self.st.double[l]),
            ] {
                if to == NO {
                    continue;
                }
                let fits = from != NO
                    && from & 1 == to & 1
                    && *floats[to as usize >> 1].get_or_insert(from >> 1) == from >> 1;
                if !fits {
                    bad.halves |= 1 << l
                }
            }
        }
        if bad != Spill::default() {
            return bad;
        }
        // Memory first, while all values are in their old places.
        for f in 0..9 {
            if top.cr[f] == Cr::Mem {
                self.settle(f)
            }
        }
        if top.ca == Ca::Mem {
            self.settle_carry()
        }
        for g in 0..34 {
            if top.dirty >> g & 1 == 0 {
                self.save_int(g)
            }
        }
        for f in 0..32 {
            if top.saved >> (f * 2) & 3 & !(self.st.saved >> (f * 2)) != 0 {
                self.keep_float(f)
            }
        }
        let mut moves: Vec<(u8, u8)> = Vec::new();
        for h in 0..16u8 {
            if let Some(Opnd::Reg(x)) = ints[h as usize]
                && x != h
            {
                moves.push((x, h))
            }
        }
        Self::shuffle(moves, RAX, |from, to| self.asm.mov(to, from));
        for h in 0..16u8 {
            if let Some(Opnd::Imm(v)) = ints[h as usize] {
                self.asm.movi(h, v)
            }
        }
        for (h, g) in loads {
            if ints[h as usize].is_none() {
                ints[h as usize] = Some(Opnd::Reg(h));
                self.asm.mov(h, gpr(g))
            }
        }
        let mut quiet = 0u16;
        let mut moves: Vec<(u8, u8)> = Vec::new();
        for h in 0..16u8 {
            if let Some(x) = floats[h as usize] {
                if self.raw(x) && top.raw >> h & 1 == 0 {
                    quiet |= 1 << h
                }
                if x != h {
                    moves.push((x, h))
                }
            }
        }
        Self::shuffle(moves, 0, |from, to| self.asm.v2(0, 0x28, to, from));
        for h in 0..16u8 {
            if quiet >> h & 1 != 0 {
                self.asm.v3(0, 0x57, 0, 0, 0);
                self.asm.v3(0, SUB, h, h, 0);
            }
        }
        bad
    }
    /// Moves that happen at the same time.
    fn shuffle(mut moves: Vec<(u8, u8)>, scratch: u8, mut mov: impl FnMut(u8, u8)) {
        while !moves.is_empty() {
            let free = moves
                .iter()
                .position(|&(_, to)| moves.iter().all(|&(from, _)| from != to));
            if let Some(i) = free {
                let (from, to) = moves.swap_remove(i);
                mov(from, to);
            } else {
                let (from, _) = moves[0];
                mov(from, scratch);
                for m in &mut moves {
                    if m.0 == from {
                        m.0 = scratch
                    }
                }
            }
        }
    }

    // Instructions.

    /// Returns false, without a change of the state, if it is not supported.
    fn instruction(&mut self, ins: Ins) -> bool {
        let Ins { pc, w, .. } = ins;
        let op = w >> 26;
        let d = (w >> 21 & 31) as usize;
        let a = (w >> 16 & 31) as usize;
        let b = (w >> 11 & 31) as usize;
        let imm = w as i16 as i32;
        let bf = (w >> 23 & 7) as usize;
        if self.kind != Kind::Espresso {
            let mut need = 0;
            if Cpu::uses_fpu(w) {
                need |= unit::FLOAT
            }
            if Cpu::required_hid2(w) & (crate::cpu::PSE | crate::cpu::LSQE) != 0 {
                need |= unit::PAIR
            }
            self.units(need);
        }
        match op {
            7 => {
                let h = self.get(a);
                let n = self.def(d, true);
                self.asm.imuli(n, h, imm);
                self.put(d, n, None);
            }
            8 => {
                let h = self.get(a);
                let n = self.def(d, false);
                self.asm.movi_keep(n, imm as u32);
                self.asm.alu(Alu::Sub, n, h);
                self.save_carry(true);
                self.put(d, n, None);
            }
            10 | 11 => {
                let a = self.get(a);
                self.set_field(
                    bf,
                    Cr::Int {
                        signed: op == 11,
                        a,
                        b: Opnd::Imm(if op == 11 { imm as u32 } else { w & 65535 }),
                    },
                );
            }
            12 | 13 => {
                let sym = State::offset(self.st.sym[a], imm);
                let h = self.get(a);
                let n = self.def(d, true);
                if n != h {
                    self.asm.mov(n, h);
                }
                self.asm.alui(Alu::Add, n, imm);
                self.save_carry(false);
                // Constants stay in a register.
                self.put(d, n, sym.filter(|s| s.0 != 0));
                if op == 13 {
                    self.record(n)
                }
            }
            14 | 15 => {
                let v = if op == 14 { imm } else { imm << 16 };
                if a == 0 {
                    self.put_known(d, v as u32);
                } else {
                    self.add_known(d, a, v);
                }
            }
            16 => return self.conditional(ins),
            18 => {
                if w & 1 != 0 {
                    self.put_known(LR, pc.wrapping_add(4));
                }
            }
            19 => return self.condition_register(ins),
            20 => {
                let m = mask(w);
                let s = self.get(d);
                let h = self.get(a);
                let n = self.def(a, true);
                let by = b as u8;
                if by == 0 {
                    self.asm.mov(RAX, s)
                } else {
                    self.asm.rorx(RAX, s, 32 - by)
                }
                self.asm.alui(Alu::And, RAX, m as i32);
                if n != h {
                    self.asm.mov(n, h)
                }
                self.asm.alui(Alu::And, n, !m as i32);
                self.asm.alu(Alu::Or, n, RAX);
                self.put(a, n, None);
                if w & 1 != 0 {
                    self.record(n)
                }
            }
            21 => {
                let (m, by) = (mask(w), b as u32);
                if let Some(v) = self.known(d) {
                    self.put_known(a, v.rotate_left(by) & m);
                } else if by == 0 && m == u32::MAX {
                    self.copy(a, d);
                } else {
                    let s = self.get(d);
                    let n = self.def(a, true);
                    if by == 0 {
                        self.mask(n, s, m);
                    } else if m == u32::MAX << by {
                        if by <= 3 && n != s && by == 1 {
                            self.asm.lea(n, Mem::indexed(s, s, 0));
                        } else {
                            if n != s {
                                self.asm.mov(n, s)
                            }
                            self.asm.shl(n, by as u8);
                        }
                    } else if m == u32::MAX >> (32 - by) {
                        if n != s {
                            self.asm.mov(n, s)
                        }
                        self.asm.shr(n, 32 - by as u8);
                    } else {
                        self.asm.rorx(n, s, 32 - by as u8);
                        self.mask(n, n, m);
                    }
                    self.put(a, n, None);
                }
                if w & 1 != 0 {
                    let h = self.get(a);
                    self.record(h)
                }
            }
            23 => {
                let (s, by) = (self.get(d), self.get(b));
                let n = self.def(a, true);
                self.asm.mov(RCX, by);
                self.asm.mov(RAX, s);
                self.asm.rolcl(RAX);
                self.mask(n, RAX, mask(w));
                self.put(a, n, None);
                if w & 1 != 0 {
                    self.record(n)
                }
            }
            24..=29 => {
                let k = (w & 65535) << ((op & 1) * 16);
                if let Some(v) = self.known(d) {
                    let v = match op {
                        24 | 25 => v | k,
                        26 | 27 => v ^ k,
                        _ => v & k,
                    };
                    self.put_known(a, v);
                } else if k == 0 && op < 28 {
                    self.copy(a, d);
                } else {
                    let s = self.get(d);
                    let n = self.def(a, true);
                    if op >= 28 {
                        self.mask(n, s, k);
                    } else {
                        if n != s {
                            self.asm.mov(n, s)
                        }
                        let op = if op < 26 { Alu::Or } else { Alu::Xor };
                        self.asm.alui(op, n, k as i32);
                    }
                    self.put(a, n, None);
                }
                if op >= 28 {
                    let h = self.get(a);
                    self.record(h);
                }
            }
            31 => return self.extended(w),
            32..=45 => {
                let update = op & 1 != 0;
                let kind = op & !1;
                let store = matches!(kind, 36 | 38 | 44);
                if update && (a == 0 || !store && a == d) {
                    return false;
                }
                let size = match kind {
                    32 | 36 => 4,
                    34 | 38 => 1,
                    _ => 2,
                };
                if store
                    && !update
                    && let Some(m) = self.pipe(a, imm)
                {
                    self.integer(kind, d, m);
                    self.piped(size);
                    return true;
                }
                if self.device(a, imm) {
                    return false;
                }
                let m = self.address(a, imm, size, store);
                self.integer(kind, d, m);
                if update {
                    self.add_known(a, a, imm);
                }
            }
            46 | 47 => {
                let m = self.address(a, imm, (32 - d as i32) * 4, op == 47);
                for g in d..32 {
                    let m = m.plus((g - d) as i32 * 4);
                    if op == 46 {
                        self.asm.movbe(RAX, m);
                        self.asm.store(gpr(g), RAX);
                        self.lost_int(g);
                        continue;
                    }
                    if self.set >> g & 1 == 0 {
                        self.used |= 1 << g
                    }
                    match self.st.loc[g] {
                        Loc::Reg(h) => self.asm.storebe(m, h),
                        Loc::Known => self.asm.storei(m, (self.st.sym[g].1 as u32).swap_bytes()),
                        Loc::Mem => {
                            self.asm.mov(RAX, gpr(g));
                            self.asm.storebe(m, RAX);
                        }
                    }
                }
                self.pure &= op == 46;
            }
            48..=55 => {
                let update = op & 1 != 0;
                if update && a == 0 {
                    return false;
                }
                let size = if op & 2 != 0 { 8 } else { 4 };
                if op >= 52
                    && !update
                    && let Some(m) = self.pipe(a, imm)
                {
                    self.float_transfer(op, d, m);
                    self.piped(size);
                    return true;
                }
                if self.device(a, imm) {
                    return false;
                }
                let m = self.address(a, imm, size, op >= 52);
                self.float_transfer(op & !1, d, m);
                if update {
                    self.add_known(a, a, imm);
                }
            }
            56 | 57 | 60 | 61 => {
                let update = op & 1 != 0;
                let disp = (w << 20) as i32 >> 20;
                if update && a == 0 {
                    return false;
                }
                let (g, one) = ((w >> 12 & 7) as usize, w >> 15 & 1 != 0);
                if !self.quantizer(g) {
                    return false;
                }
                let size = self.packed_size(g, one, op < 60);
                if op == 60
                    && let Some(m) = self.pipe(a, disp)
                {
                    self.quantized(false, d, g, one, m);
                    self.piped(size);
                    return true;
                }
                let m = self.address(a, disp, size, op >= 60);
                self.quantized(op < 60, d, g, one, m);
                if update {
                    self.add_known(a, a, disp);
                }
            }
            4 if matches!(w >> 1 & 31, 6 | 7) => {
                let update = w >> 6 & 1 != 0;
                if update && a == 0 {
                    return false;
                }
                let load = w & 2 == 0;
                let (g, one) = ((w >> 7 & 7) as usize, w >> 10 & 1 != 0);
                if !self.quantizer(g) {
                    return false;
                }
                let size = self.packed_size(g, one, load);
                let m = self.indexed(a, b, size, !load);
                self.quantized(load, d, g, one, m);
                if update {
                    self.update_indexed(a);
                }
            }
            4 if w >> 1 & 1023 == 1014 && self.kind != Kind::Espresso => {
                self.units(unit::LOCKED);
                self.zero(a, b);
            }
            4 | 59 | 63 => return self.float(w),
            _ => return false,
        }
        true
    }
    /// Clears a block of 32 bytes.
    fn zero(&mut self, a: usize, b: usize) {
        self.pure = false;
        let hb = self.get(b);
        if a == 0 {
            self.asm.mov(RAX, hb);
        } else {
            let ha = self.get(a);
            self.asm.lea(RAX, Mem::indexed(ha, hb, 0));
        }
        self.asm.alui(Alu::And, RAX, -32);
        let m = self.sum(32, true);
        self.asm.v3(0, 0x57, 0, 0, 0);
        self.asm.vex(0, 1, false, true, 0x11, 0, 0, m.into(), 0);
    }
    /// n = s & m
    fn mask(&mut self, n: u8, s: u8, m: u32) {
        match m {
            0xffff => self.asm.movzx16(n, s),
            0xff => self.asm.movzx8(n, s),
            _ => {
                if n != s {
                    self.asm.mov(n, s)
                }
                if m != u32::MAX {
                    self.asm.alui(Alu::And, n, m as i32)
                }
            }
        }
    }
    fn add_known(&mut self, d: usize, a: usize, v: i32) {
        if let Some(k) = self.known(a) {
            self.put_known(d, k.wrapping_add_signed(v));
            return;
        }
        if v == 0 {
            self.copy(d, a);
            return;
        }
        let sym = State::offset(self.st.sym[a], v);
        let h = self.get(a);
        let n = self.def(d, true);
        if n == h {
            self.asm.alui(Alu::Add, n, v);
        } else {
            self.asm.lea(n, Mem::at(h, v));
        }
        self.put(d, n, sym);
    }
    /// The address of the last indexed access, in RAX, becomes a register.
    fn update_indexed(&mut self, a: usize) {
        let n = self.def(a, true);
        self.asm.mov(n, RAX);
        self.put(a, n, None);
    }
    fn conditional(&mut self, ins: Ins) -> bool {
        let Ins { pc, w, taken, .. } = ins;
        let bo = w >> 21 & 31;
        if w & 1 != 0 {
            self.put_known(LR, pc.wrapping_add(4));
        }
        if bo & 0x14 == 0x14 {
            return true;
        }
        let other = if taken {
            pc.wrapping_add(4)
        } else {
            branch_target(pc, w)
        };
        let at = if bo & 4 == 0 {
            let h = self.get(CTR);
            let n = self.def(CTR, true);
            if n == h {
                self.asm.alui(Alu::Sub, n, 1);
            } else {
                self.asm.lea(n, Mem::at(h, -1));
                self.asm.test(n, n);
            }
            self.put(CTR, n, None);
            // Taken if the count being zero equals the bit.
            let zero = bo & 2 != 0;
            let c = if zero != taken { cc::E } else { cc::NE };
            [self.asm.jcc(c), 0]
        } else {
            self.jump_bit((w >> 16 & 31) as usize, (bo & 8 != 0) != taken)
        };
        self.leave(at, Way::Link(other), self.i as u32 + 1);
        true
    }
    fn condition_register(&mut self, ins: Ins) -> bool {
        let Ins { pc, w, taken, next } = ins;
        let d = (w >> 21 & 31) as usize;
        let a = (w >> 16 & 31) as usize;
        let b = (w >> 11 & 31) as usize;
        let x = w >> 1 & 1023;
        match x {
            0 => {
                let (to, from) = ((w >> 23 & 7) as usize, (w >> 18 & 7) as usize);
                self.use_field(from);
                if to == from {
                    return true;
                }
                let cr = self.st.cr[from];
                if cr == Cr::Mem {
                    self.asm.movzx8(RAX, field(from));
                    self.asm.store8(field(to), RAX);
                }
                self.set_field(to, cr);
            }
            16 => {
                let last = self.i + 1 == self.trace.ins.len() && self.trace.end == End::Lr;
                if d & 16 == 0 {
                    let at = self.jump_bit(a, (d & 8 != 0) != taken);
                    let way = if taken {
                        Way::Link(pc.wrapping_add(4))
                    } else {
                        if self.set >> LR & 1 == 0 {
                            self.used |= 1 << LR
                        }
                        Way::Register(LR)
                    };
                    self.leave(at, way, self.i as u32 + 1);
                    if !taken {
                        return true;
                    }
                }
                if last {
                    return true;
                }
                // The return from a call inside of the trace.
                match self.known(LR) {
                    Some(v) if v & !3 == next => {}
                    _ => {
                        let h = self.get(LR);
                        self.asm.alui(Alu::Cmp, h, next as i32);
                        let at = self.asm.jcc(cc::NE);
                        self.leave([at, 0], Way::Register(LR), self.i as u32 + 1);
                    }
                }
            }
            528 => {}
            150 => {}
            33 | 129 | 193 | 225 | 257 | 289 | 417 | 449 => {
                let to = d / 4;
                let bit = 8u8 >> (d % 4);
                if a == b && matches!(x, 193 | 289) {
                    self.use_field(to);
                    self.settle(to);
                    if x == 193 {
                        self.asm.alui8(Alu::And, field(to), !bit)
                    } else {
                        self.asm.alui8(Alu::Or, field(to), bit)
                    }
                    self.cset |= 1 << to;
                    return true;
                }
                for f in [a / 4, b / 4, to] {
                    self.use_field(f);
                    self.settle(f);
                }
                self.asm.movzx8(RAX, field(a / 4));
                self.asm.shr(RAX, 3 - (a % 4) as u8);
                self.asm.movzx8(RCX, field(b / 4));
                self.asm.shr(RCX, 3 - (b % 4) as u8);
                if matches!(x, 129 | 417) {
                    self.asm.not(RCX)
                }
                let op = match x {
                    33 | 417 | 449 => Alu::Or,
                    193 | 289 => Alu::Xor,
                    _ => Alu::And,
                };
                self.asm.alu(op, RAX, RCX);
                if matches!(x, 33 | 225 | 289) {
                    self.asm.not(RAX)
                }
                self.asm.alui(Alu::And, RAX, 1);
                self.asm.shl(RAX, 3 - (d % 4) as u8);
                self.asm.movzx8(RCX, field(to));
                self.asm.alui(Alu::And, RCX, !bit as i32);
                self.asm.alu(Alu::Or, RAX, RCX);
                self.asm.store8(field(to), RAX);
                self.cset |= 1 << to;
            }
            _ => return false,
        }
        true
    }
    /// Integer loads and stores by their primary opcode without update.
    fn integer(&mut self, kind: u32, d: usize, m: Mem) {
        if matches!(kind, 36 | 38 | 44) {
            self.pure = false;
            if self.st.loc[d] == Loc::Known {
                let v = self.st.sym[d].1 as u32;
                match kind {
                    36 => self.asm.storei(m, v.swap_bytes()),
                    38 => self.asm.storei8(m, v as u8),
                    _ => self.asm.storei16(m, (v as u16).swap_bytes()),
                }
                return;
            }
            let h = self.get(d);
            match kind {
                36 => self.asm.storebe(m, h),
                38 => self.asm.store8(m, h),
                _ => self.asm.storebe16(m, h),
            }
            return;
        }
        let n = self.def(d, true);
        match kind {
            32 => self.asm.movbe(n, m),
            34 => self.asm.movzx8(n, m),
            40 => {
                self.asm.movzx16(n, m);
                self.asm.rol16(n, 8);
            }
            _ => {
                self.asm.movzx16(n, m);
                self.asm.rol16(n, 8);
                self.asm.movsx16(n, n);
            }
        }
        self.put(d, n, None);
    }
    fn float_transfer(&mut self, kind: u32, d: usize, m: Mem) {
        let l = d * 2;
        match kind {
            48 => {
                let n = self.xalloc();
                self.asm.v2(1, 0x6e, n, m);
                self.asm.v38(0x00, n, n, Mem::code(pool::SWAP32));
                self.mark(n, true);
                self.put_scalar(d, n);
            }
            50 => {
                let n = self.xalloc();
                self.asm.v2(2, 0x7e, n, m);
                self.asm.v38(0x00, n, n, Mem::code(pool::SWAP64));
                self.put_double(l, n * 2);
            }
            52 => {
                self.pure = false;
                if self.is_single(l) {
                    let x = self.single(l);
                    self.quiet(x);
                    self.asm.v38(0x00, 0, x, Mem::code(pool::SWAP32));
                } else {
                    let x = self.double(l);
                    self.asm.v3(3, 0x5a, 0, x, x);
                    self.asm.v38(0x00, 0, 0, Mem::code(pool::SWAP32));
                }
                self.asm.v2(1, 0x7e, 0, m);
            }
            _ => {
                self.pure = false;
                let x = self.double(l);
                self.asm.v38(0x00, 0, x, Mem::code(pool::SWAP64));
                self.asm.v2(1, 0xd6, 0, m);
            }
        }
    }
    /// Compares a quantization register once with the value of the translation.
    fn quantizer(&mut self, g: usize) -> bool {
        if !self.quantize {
            return false;
        }
        if self.st.gqr >> g & 1 == 0 {
            self.asm.mov64(RAX, native(offset_of!(Native, spr)));
            self.asm.alui(
                Alu::Cmp,
                Mem::at(RAX, (912 + g as i32) * 4),
                self.gqr[g] as i32,
            );
            let at = self.asm.jcc(cc::NE);
            let pc = self.trace.ins[self.i].pc;
            self.leave([at, 0], Way::Stale(pc), self.i as u32);
            self.st.gqr |= 1 << g;
        }
        true
    }
    fn packed_size(&self, g: usize, one: bool, load: bool) -> i32 {
        let size = match self.gqr[g] >> if load { 16 } else { 0 } & 7 {
            4 | 6 => 1,
            5 | 7 => 2,
            _ => 4,
        };
        let size = if one { size } else { size * 2 };
        // Loads of small numbers read four bytes.
        if load { size.max(4) } else { size }
    }
    fn quantized(&mut self, load: bool, d: usize, g: usize, one: bool, m: Mem) {
        let q = self.gqr[g] >> if load { 16 } else { 0 };
        let ty = q & 7;
        let exponent = (q << 18) as i32 >> 26;
        if load {
            let n = self.xalloc();
            match ty {
                0..=3 => {
                    if one {
                        self.asm.v2(1, 0x6e, n, m);
                    } else {
                        self.asm.v2(2, 0x7e, n, m);
                    }
                    self.asm.v38(0x00, n, n, Mem::code(pool::SWAP32));
                    self.mark(n, true);
                }
                _ => {
                    if ty & 1 == 0 {
                        // Bytes. The operand reads two more than needed.
                        self.asm.v38(if ty == 4 { 0x31 } else { 0x21 }, n, 0, m);
                    } else {
                        self.asm.v2(1, 0x6e, n, m);
                        self.asm.v38(0x00, n, n, Mem::code(pool::SWAP16));
                        self.asm.v38(if ty == 5 { 0x33 } else { 0x23 }, n, 0, n);
                    }
                    self.asm.v2(0, 0x5b, n, n);
                    if exponent != 0 {
                        self.asm
                            .v3(0, MUL, n, n, Mem::code(pool::scale(-exponent, true)));
                    }
                }
            }
            if one {
                self.asm.v3(0, 0x14, n, n, Mem::code(pool::ONE_S));
            }
            self.put_singles(d, n);
            return;
        }
        self.pure = false;
        let l = d * 2;
        let fits = self.hold_singles(&[l, l + 1][..if one { 1 } else { 2 }]);
        if ty < 4 {
            let x = if fits {
                let x = if one { self.single(l) } else { self.singles(d) };
                self.quiet(x);
                x
            } else if one {
                let x = self.double(l);
                self.asm.v3(3, 0x5a, 0, x, x);
                0
            } else {
                let x = self.doubles(d);
                self.asm.v2(1, 0x5a, 0, x);
                0
            };
            self.asm.v38(0x00, 0, x, Mem::code(pool::SWAP32));
            self.asm.v2(1, if one { 0x7e } else { 0xd6 }, 0, m);
            return;
        }
        // Numbers outside of the range take its ends, NaN gives 0.
        let x = match (fits, one) {
            (true, true) => self.single(l),
            (true, false) => self.singles(d),
            (false, true) => self.double(l),
            (false, false) => self.doubles(d),
        };
        let pp = !fits as u8;
        self.asm
            .v3(pp, MUL, 0, x, Mem::code(pool::scale(exponent, fits)));
        if ty >= 6 {
            self.asm.v3i(pp, 0xc2, 1, x, x, 7);
            self.asm.v3(pp, 0x54, 0, 0, 1);
        }
        self.asm
            .v3(pp, 0x5f, 0, 0, Mem::code(pool::bound(ty, false, fits)));
        self.asm
            .v3(pp, 0x5d, 0, 0, Mem::code(pool::bound(ty, true, fits)));
        if fits {
            self.asm.v2(2, 0x5b, 0, 0);
        } else {
            self.asm.v2(1, 0xe6, 0, 0);
        }
        // RAX may be part of the address.
        let bytes = ty & 1 == 0;
        self.asm.v38(
            0x00,
            0,
            0,
            Mem::code(if bytes { pool::PACK8 } else { pool::PACK16 }),
        );
        if !bytes && !one {
            self.asm.v2(1, 0x7e, 0, m);
            return;
        }
        self.asm.v2(1, 0x7e, 0, RCX);
        if bytes && one {
            self.asm.store8(m, RCX);
        } else {
            self.asm.store16(m, RCX);
        }
    }
    fn extended(&mut self, w: u32) -> bool {
        let d = (w >> 21 & 31) as usize;
        let a = (w >> 16 & 31) as usize;
        let b = (w >> 11 & 31) as usize;
        let x = w >> 1 & 1023;
        let rc = w & 1 != 0;
        let i = a | (w >> 6 & 992) as usize;
        match x {
            0 | 32 => {
                let ha = self.get(a);
                let b = match self.known(b) {
                    Some(v) => Opnd::Imm(v),
                    None => Opnd::Reg(self.get(b)),
                };
                self.set_field(
                    (w >> 23 & 7) as usize,
                    Cr::Int {
                        signed: x == 0,
                        a: ha,
                        b,
                    },
                );
            }
            19 => {
                for f in 0..8 {
                    self.use_field(f);
                    self.settle(f);
                }
                let n = self.def(d, true);
                self.asm.mov64(RAX, field(0));
                self.asm.movi64(RCX, 0x0f0f_0f0f_0f0f_0f0f);
                // bswap rax, pext eax, rax, rcx
                for byte in [0x48, 0x0f, 0xc8] {
                    self.asm.put(byte)
                }
                self.asm.vex(2, 2, true, false, 0xf5, n, RAX, Rm::R(RCX), 0);
                self.put(d, n, None);
            }
            144 => {
                let h = self.get(d);
                for f in 0..8 {
                    if w & 1 << (19 - f) != 0 {
                        self.asm.mov(RAX, h);
                        self.asm.shr(RAX, 28 - f as u8 * 4);
                        self.asm.alui(Alu::And, RAX, 15);
                        self.asm.store8(field(f), RAX);
                        self.set_field(f, Cr::Mem);
                    }
                }
            }
            339 => match i {
                8 => self.copy(d, LR),
                9 => self.copy(d, CTR),
                1 => {
                    if self.cset >> 9 & 1 == 0 {
                        self.cused |= 1 << 9
                    }
                    self.pure = false;
                    self.settle_carry();
                    let n = self.def(d, true);
                    self.asm.mov(n, cpu(offset_of!(Cpu, xer)));
                    self.asm.alui(Alu::And, n, !(1i32 << 29));
                    self.asm.movzx8(RAX, carry());
                    self.asm.shl(RAX, 29);
                    self.asm.alu(Alu::Or, n, RAX);
                    self.put(d, n, None);
                }
                268 | 269 => self.time(d, i == 269),
                22 | 921 => return false,
                _ => {
                    self.pure = false;
                    let n = self.def(d, true);
                    self.asm.mov64(RAX, native(offset_of!(Native, spr)));
                    self.asm.mov(n, Mem::at(RAX, i as i32 * 4));
                    self.put(d, n, None);
                }
            },
            371 if matches!(i, 268 | 269) => self.time(d, i == 269),
            467 => match i {
                8 => self.copy(LR, d),
                9 => self.copy(CTR, d),
                1 => {
                    self.pure = false;
                    let h = self.get(d);
                    self.st.set_ca(Ca::Mem);
                    self.asm.store(cpu(offset_of!(Cpu, xer)), h);
                    // Fields that are not written back use the old bit.
                    for f in 0..8 {
                        if matches!(self.st.cr[f], Cr::Int { .. }) {
                            self.settle(f)
                        }
                    }
                    self.asm.mov(RAX, h);
                    self.asm.shr(RAX, 31);
                    self.asm.store8(overflow(), RAX);
                    self.asm.mov(RAX, h);
                    self.asm.shr(RAX, 29);
                    self.asm.alui(Alu::And, RAX, 1);
                    self.asm.store8(carry(), RAX);
                    self.cset |= 1 << 9;
                }
                // Exception state, scratch and quantization registers.
                26 | 27 | 272..=275 | 912..=919 if self.kind != Kind::Espresso || i >= 912 => {
                    self.pure = false;
                    let h = self.get(d);
                    self.asm.mov64(RAX, native(offset_of!(Native, spr)));
                    self.asm.store(Mem::at(RAX, i as i32 * 4), h);
                    if i >= 912 {
                        self.unsteady = true;
                        let g = i - 912;
                        self.st.gqr &= !(1 << g);
                        if let Some(v) = self.known(d) {
                            self.gqr[g] = v;
                            self.st.gqr |= 1 << g;
                        }
                    }
                }
                _ => return false,
            },
            54 | 86 | 246 | 278 | 306 | 370 | 470 | 566 | 598 | 854 | 982 => {}
            1014 => self.zero(a, b),
            83 if self.kind != Kind::Espresso => {
                self.pure = false;
                let n = self.def(d, true);
                self.asm.mov(n, cpu(offset_of!(Cpu, msr)));
                self.put(d, n, None);
            }
            146 if self.kind != Kind::Espresso => {
                self.pure = false;
                self.unsteady = true;
                let h = self.get(d);
                self.asm.store(cpu(offset_of!(Cpu, msr)), h);
                self.asm.mov(RAX, h);
                self.asm.shr(RAX, 13);
                self.asm.alui(Alu::And, RAX, i32::from(unit::FLOAT));
                let place = native(offset_of!(Native, unit));
                self.asm.alui8(Alu::And, place, !unit::FLOAT);
                self.asm.movzx8(RCX, place);
                self.asm.alu(Alu::Or, RAX, RCX);
                self.asm.store8(place, RAX);
                self.st.unit &= !unit::FLOAT;
                // Enabled interrupts and something that waits for them.
                self.asm.mov(RAX, h);
                self.asm.shr(RAX, 8);
                self.asm.movzx8(RCX, native(offset_of!(Native, event)));
                self.asm.alu(Alu::And, RAX, RCX);
                let at = self.asm.jcc(cc::NE);
                let next = self.trace.ins[self.i].pc.wrapping_add(4);
                self.leave([at, 0], Way::Event(next), self.i as u32 + 1);
            }
            597 | 725 => {
                // Strings with an immediate length, the first byte on the left.
                let n = if b == 0 { 32 } else { b as i32 };
                // A load reads whole words.
                let load = x == 597;
                let size = if load { (n + 3) & !3 } else { n };
                let m = self.address(a, 0, size, !load);
                for k in 0..(n + 3) / 4 {
                    let g = (d + k as usize) & 31;
                    let (m, rest) = (m.plus(k * 4), n - k * 4);
                    if x == 597 {
                        self.asm.movbe(RAX, m);
                        if rest < 4 {
                            self.asm.alui(Alu::And, RAX, i32::MIN >> (rest * 8 - 1));
                        }
                        self.asm.store(gpr(g), RAX);
                        self.lost_int(g);
                        continue;
                    }
                    self.pure = false;
                    match (self.known(g), self.st.loc[g]) {
                        (Some(v), _) => self.asm.movi(RAX, v),
                        (_, Loc::Reg(h)) => self.asm.mov(RAX, h),
                        _ => self.asm.mov(RAX, gpr(g)),
                    }
                    if self.set >> g & 1 == 0 {
                        self.used |= 1 << g
                    }
                    if rest >= 4 {
                        self.asm.storebe(m, RAX);
                        continue;
                    }
                    for i in 0..rest {
                        self.asm.rol(RAX, 8);
                        self.asm.store8(m.plus(i), RAX);
                    }
                }
            }
            20 => {
                let m = self.indexed(a, b, 4, false);
                let n = self.def(d, true);
                self.asm.movbe(n, m);
                self.asm.store(cpu(RESERVED + 4), RAX);
                self.asm.storei(cpu(RESERVED), 1);
                self.put(d, n, None);
            }
            150 => {
                self.pure = false;
                let h = self.get(d);
                let m = self.indexed(a, b, 4, true);
                self.asm.alu(Alu::Cmp, RAX, cpu(RESERVED + 4));
                let other = self.asm.jcc8(cc::NE);
                self.asm.alui(Alu::Cmp, cpu(RESERVED), 1);
                let none = self.asm.jcc8(cc::NE);
                self.asm.storebe(m, h);
                self.asm.movi(RAX, 2);
                let done = self.asm.jmp8();
                self.asm.bind8(other);
                self.asm.bind8(none);
                self.asm.movi(RAX, 0);
                self.asm.bind8(done);
                self.asm.storei(cpu(RESERVED), 0);
                self.asm.or8(RAX, overflow());
                self.asm.store8(field(0), RAX);
                self.set_field(0, Cr::Mem);
            }
            534 | 790 | 662 | 918 => {
                let size = if x == 534 || x == 662 { 4 } else { 2 };
                if x == 662 || x == 918 {
                    self.pure = false;
                    let h = self.get(d);
                    let m = self.indexed(a, b, size, true);
                    if x == 662 {
                        self.asm.store(m, h)
                    } else {
                        self.asm.store16(m, h)
                    }
                } else {
                    let m = self.indexed(a, b, size, false);
                    let n = self.def(d, true);
                    if x == 534 {
                        self.asm.mov(n, m)
                    } else {
                        self.asm.movzx16(n, m)
                    }
                    self.put(d, n, None);
                }
            }
            983 => {
                self.pure = false;
                let m = self.indexed(a, b, 4, true);
                let v = self.double(d * 2);
                self.asm.v38(0x00, 0, v, Mem::code(pool::SWAP32));
                self.asm.v2(1, 0x7e, 0, m);
            }
            23 | 55 | 87 | 119 | 151 | 183 | 215 | 247 | 279 | 311 | 343 | 375 | 407 | 439
            | 535 | 567 | 599 | 631 | 663 | 695 | 727 | 759 => {
                let op = 32 + x / 32;
                let kind = op & !1;
                let update = op & 1 != 0;
                let store = matches!(kind, 36 | 38 | 44);
                if update && (a == 0 || op < 48 && !store && a == d) {
                    return false;
                }
                let size = match kind {
                    34 | 38 => 1,
                    40 | 42 | 44 => 2,
                    50 | 54 => 8,
                    _ => 4,
                };
                if store && self.st.loc[d] != Loc::Known {
                    self.get(d);
                }
                let write = if op < 48 { store } else { op >= 52 };
                let m = self.indexed(a, b, size, write);
                if op < 48 {
                    self.integer(kind, d, m);
                } else {
                    self.float_transfer(kind, d, m);
                }
                if update {
                    self.update_indexed(a);
                }
            }
            24 | 26 | 28 | 60 | 124 | 284 | 316 | 412 | 444 | 476 | 536 | 792 | 824 | 922 | 954 => {
                if x == 444 && d == b {
                    self.copy(a, d);
                    if rc {
                        let h = self.get(a);
                        self.record(h)
                    }
                    return true;
                }
                let s = self.get(d);
                match x {
                    26 | 922 | 954 => {
                        let n = self.def(a, true);
                        match x {
                            26 => self.asm.lzcnt(n, s),
                            922 => self.asm.movsx16(n, s),
                            _ => self.asm.movsx8(n, s),
                        }
                        self.put(a, n, None);
                    }
                    824 => {
                        // The carry needs the old value.
                        let n = self.def(a, b == 0);
                        if n != s {
                            self.asm.mov(n, s)
                        }
                        if b == 0 {
                            self.st.set_ca(Ca::Mem);
                            self.asm.storei8(carry(), 0);
                        } else {
                            self.asm.sar(n, b as u8);
                            self.st.set_ca(Ca::Shift { a: s, n: b as u8 });
                        }
                        self.cset |= 1 << 9;
                        self.put(a, n, None);
                    }
                    24 | 536 | 792 => {
                        let by = self.get(b);
                        let n = self.def(a, true);
                        match x {
                            24 => {
                                self.asm.shlx64(n, s, by);
                                self.asm.mov(n, n);
                            }
                            536 => self.asm.shrx64(n, s, by),
                            _ => {
                                self.asm.movsxd(RAX, s);
                                self.asm.sarx64(RCX, RAX, by);
                                self.asm.shlx64(n, RCX, by);
                                self.asm.alu64(Alu::Cmp, n, RAX);
                                self.asm.setcc(cc::NE, RAX);
                                self.asm.movzx8(RAX, RAX);
                                self.asm.mov(n, RCX);
                                self.asm.shr(RCX, 31);
                                self.asm.alu(Alu::And, RAX, RCX);
                                self.st.set_ca(Ca::Mem);
                                self.asm.store8(carry(), RAX);
                                self.cset |= 1 << 9;
                            }
                        }
                        self.put(a, n, None);
                    }
                    _ => {
                        let t = self.get(b);
                        if d == b && matches!(x, 124 | 476) {
                            // The usual form of "not".
                            let n = self.def(a, true);
                            if n != s {
                                self.asm.mov(n, s)
                            }
                            self.asm.not(n);
                            self.put(a, n, None);
                        } else if x == 60 {
                            let n = self.def(a, true);
                            self.asm.andn(n, t, s);
                            self.put(a, n, None);
                        } else {
                            let op = match x {
                                28 | 476 => Alu::And,
                                316 | 284 => Alu::Xor,
                                _ => Alu::Or,
                            };
                            let (s, t, n) = if x == 412 {
                                self.asm.mov(RAX, t);
                                self.asm.not(RAX);
                                (s, RAX, self.def(a, true))
                            } else if a == b {
                                (t, s, self.def(a, true))
                            } else {
                                (s, t, self.def(a, true))
                            };
                            if n != s {
                                self.asm.mov(n, s)
                            }
                            self.asm.alu(op, n, t);
                            if matches!(x, 124 | 284 | 476) {
                                self.asm.not(n)
                            }
                            self.put(a, n, None);
                        }
                    }
                }
                if rc {
                    let h = self.get(a);
                    self.record(h)
                }
            }
            11 | 75 => {
                let (ha, hb) = (self.get(a), self.get(b));
                let n = self.def(d, true);
                if x == 11 {
                    self.asm.mov(RAX, ha);
                    self.asm.mov(RCX, hb);
                } else {
                    self.asm.movsxd(RAX, ha);
                    self.asm.movsxd(RCX, hb);
                }
                self.asm.imul64(RAX, RCX);
                self.asm.shr64(RAX, 32);
                self.asm.mov(n, RAX);
                self.put(d, n, None);
                if rc {
                    self.record(n)
                }
            }
            8 | 10 | 40 | 104 | 136 | 138 | 200 | 202 | 232 | 234 | 235 | 266 | 459 | 491 => {
                self.arithmetic(x, d, a, b);
                if rc {
                    let h = self.get(d);
                    self.record(h)
                }
            }
            _ => return false,
        }
        true
    }
    /// d = `first` op `second`, in place if possible.
    fn two(&mut self, op: Alu, d: usize, first: u8, second: u8) -> u8 {
        let n = self.def(d, true);
        if n == second && n != first {
            if op == Alu::Sub {
                self.asm.neg(n);
                self.asm.alu(Alu::Add, n, first);
            } else {
                self.asm.alu(op, n, first);
            }
            return n;
        }
        if n != first {
            self.asm.mov(n, first)
        }
        self.asm.alu(op, n, second);
        n
    }
    fn arithmetic(&mut self, x: u32, d: usize, a: usize, b: usize) {
        match x {
            266 => {
                if let Some(v) = self.known(b) {
                    return self.add_known(d, a, v as i32);
                }
                if let Some(v) = self.known(a) {
                    return self.add_known(d, b, v as i32);
                }
                let (ha, hb) = (self.get(a), self.get(b));
                let n = self.def(d, true);
                if n == ha {
                    self.asm.alu(Alu::Add, n, hb)
                } else if n == hb {
                    self.asm.alu(Alu::Add, n, ha)
                } else {
                    self.asm.lea(n, Mem::indexed(ha, hb, 0))
                }
                self.put(d, n, None);
            }
            40 => {
                if let Some(v) = self.known(a) {
                    return self.add_known(d, b, (v as i32).wrapping_neg());
                }
                let (ha, hb) = (self.get(a), self.get(b));
                let n = self.two(Alu::Sub, d, hb, ha);
                self.put(d, n, None);
            }
            104 => {
                let h = self.get(a);
                let n = self.def(d, true);
                if n != h {
                    self.asm.mov(n, h)
                }
                self.asm.neg(n);
                self.put(d, n, None);
            }
            235 => {
                let (ha, hb) = (self.get(a), self.get(b));
                let n = self.def(d, true);
                if n == hb {
                    self.asm.imul(n, ha)
                } else {
                    if n != ha {
                        self.asm.mov(n, ha)
                    }
                    self.asm.imul(n, hb)
                }
                self.put(d, n, None);
            }
            8 | 10 => {
                let (ha, hb) = (self.get(a), self.get(b));
                let (first, second) = if x == 8 { (hb, ha) } else { (ha, hb) };
                let n = self.def(d, false);
                self.asm.mov(n, first);
                self.asm
                    .alu(if x == 8 { Alu::Sub } else { Alu::Add }, n, second);
                self.save_carry(x == 8);
                self.put(d, n, None);
            }
            136 | 138 => {
                let (ha, hb) = (self.get(a), self.get(b));
                let n = self.def(d, false);
                self.load_carry(x == 136);
                if x == 136 {
                    self.asm.mov(n, hb);
                    self.asm.alu(Alu::Sbb, n, ha);
                } else {
                    self.asm.mov(n, ha);
                    self.asm.alu(Alu::Adc, n, hb);
                }
                self.save_carry(x == 136);
                self.put(d, n, None);
            }
            200 | 202 | 232 | 234 => {
                let h = self.get(a);
                let n = self.def(d, true);
                self.load_carry(false);
                if n != h {
                    self.asm.mov(n, h)
                }
                if x & 2 == 0 {
                    self.asm.not(n)
                }
                self.asm.alui(Alu::Adc, n, if x < 232 { 0 } else { -1 });
                self.save_carry(false);
                self.put(d, n, None);
            }
            _ => {
                self.reserve(RDX);
                let (ha, hb) = (self.get(a), self.get(b));
                let n = self.def(d, false);
                if x == 459 {
                    self.asm.movi(n, 0);
                    self.asm.test(hb, hb);
                    let zero = self.asm.jcc8(cc::E);
                    self.asm.mov(RAX, ha);
                    self.asm.movi(RDX, 0);
                    self.asm.div(hb);
                    self.asm.mov(n, RAX);
                    self.asm.bind8(zero);
                } else {
                    // By 0 the result is 0, by -1 the negative.
                    self.asm.lea(RAX, Mem::at(hb, 1));
                    self.asm.alui(Alu::Cmp, RAX, 1);
                    let normal = self.asm.jcc8(cc::A);
                    self.asm.mov(n, ha);
                    self.asm.imul(n, hb);
                    let done = self.asm.jmp8();
                    self.asm.bind8(normal);
                    self.asm.mov(RAX, ha);
                    self.asm.cdq();
                    self.asm.idiv(hb);
                    self.asm.mov(n, RAX);
                    self.asm.bind8(done);
                }
                self.put(d, n, None);
            }
        }
    }
    /// The time base at the start of this instruction.
    fn time(&mut self, d: usize, upper: bool) {
        self.pure = false;
        self.reserve(RDX);
        let n = self.def(d, false);
        self.asm.mov64(RAX, native(offset_of!(Native, end)));
        self.asm.alu64(Alu::Sub, RAX, R15);
        let at = self.asm.alui64_long(Alu::Add, RAX, 0);
        self.counts.push((at, self.i as i32, -1));
        const { assert!(TICK == 20) };
        // Division by 20 or 12.
        let (factor, shift) = if self.kind == Kind::Espresso {
            (0xcccc_cccc_cccc_cccd, 4)
        } else {
            (0xaaaa_aaaa_aaaa_aaab, 3)
        };
        self.asm.movi64(RCX, factor);
        self.asm.mul64(RCX);
        self.asm.shr64(RDX, shift);
        self.asm.alu64(Alu::Add, RDX, cpu(offset_of!(Cpu, tb_base)));
        if upper {
            self.asm.shr64(RDX, 32);
        }
        self.asm.mov(n, RDX);
        self.put(d, n, None);
    }
    fn float(&mut self, w: u32) -> bool {
        let op = w >> 26;
        let x = w >> 1 & 1023;
        let pair = op == 4;
        let d = (w >> 21 & 31) as usize;
        let a = (w >> 16 & 31) as usize;
        let b = (w >> 11 & 31) as usize;
        let c = (w >> 6 & 31) as usize;
        if w & 1 != 0 || pair && x == 1014 || Cpu::illegal_fp(w) {
            return false;
        }
        match x {
            0 | 32 | 64 | 96 if pair || x < 64 => {
                let i = (x >> 6) as usize;
                let (la, lb) = (a * 2 + i, b * 2 + i);
                let single = self.hold_singles(&[la, lb]);
                let (a, b) = if single {
                    (self.single(la), self.single(lb))
                } else {
                    (self.double(la), self.double(lb))
                };
                let cr = Cr::Float { single, a, b };
                self.set_field((w >> 23 & 7) as usize, cr);
                self.set_field(FPCC, cr);
            }
            14 | 38 | 64 | 70 | 134 | 583 | 711 if !pair => return false,
            15 if !pair => {
                let l = b * 2;
                let single = self.is_single(l);
                let s = if single {
                    self.single(l)
                } else {
                    self.double(l)
                };
                let n = self.xalloc();
                // vcvttss2si or vcvttsd2si
                self.asm.v2(if single { 2 } else { 3 }, 0x2c, RAX, s);
                self.asm.alui(Alu::Cmp, RAX, i32::MIN);
                let normal = self.asm.jcc8(cc::NE);
                // Too large, too small or no number.
                self.asm.v3(0, 0x57, 0, 0, 0);
                self.asm.movi(RAX, 0);
                self.asm.movi_keep(RCX, i32::MAX as u32);
                self.asm.v2(!single as u8, 0x2e, s, 0);
                self.asm.cmov(cc::A, RAX, RCX);
                self.asm.movi_keep(RCX, i32::MIN as u32);
                self.asm.cmov(cc::B, RAX, RCX);
                self.asm.movi_keep(RCX, 0);
                self.asm.cmov(cc::P, RAX, RCX);
                self.asm.bind8(normal);
                self.asm.movi64(RCX, 0xfff8_0000_0000_0000);
                self.asm.alu64(Alu::Or, RAX, RCX);
                self.asm.movq_to(n, RAX);
                self.put_double(d * 2, n * 2);
            }
            528 | 560 | 592 | 624 if pair => {
                let la = a * 2 + (x >> 6 & 1) as usize;
                let lb = b * 2 + (x >> 5 & 1) as usize;
                self.copies(la);
                self.copies(lb);
                let (p, q) = (self.copies(la), self.copies(lb));
                // The first write must not free what the second one needs.
                for r in [p.0, p.1, q.0, q.1] {
                    if r != NO {
                        self.st.xrefs[r as usize >> 1] += 1
                    }
                }
                self.put_copies(d * 2, p);
                self.put_copies(d * 2 + 1, q);
                for r in [p.0, p.1, q.0, q.1] {
                    if r != NO {
                        self.st.xrefs[r as usize >> 1] -= 1
                    }
                }
            }
            12 if !pair => {
                let l = b * 2;
                if self.is_single(l) {
                    self.read_half(l);
                    let s = self.st.single[l];
                    self.st.xrefs[s as usize >> 1] += 1;
                    self.put_single(d * 2, s);
                    self.put_single(d * 2 + 1, s);
                    self.st.xrefs[s as usize >> 1] -= 1;
                } else {
                    let s = self.double(l);
                    let n = self.xalloc();
                    self.asm.v3(3, 0x5a, n, s, s);
                    self.derive(n, &[s]);
                    self.put_scalar(d, n);
                }
            }
            40 | 72 | 136 | 264 => self.sign(x, pair, d, b),
            _ => return self.calculate(op, x & 31, d, a, b, c),
        }
        true
    }
    /// Moves with a change of the sign.
    fn sign(&mut self, x: u32, pair: bool, d: usize, b: usize) {
        let l = b * 2;
        if !pair && x == 72 {
            let copies = self.copies(l);
            self.put_copies(d * 2, copies);
            return;
        }
        let single = self.hold_singles(&[l, l + 1][..if pair { 2 } else { 1 }]);
        let s = match (pair, single) {
            (true, true) => self.singles(b),
            (true, false) => self.doubles(b),
            (false, true) => self.single(l),
            (false, false) => self.double(l),
        };
        let n = self.xalloc();
        let (code, constant) = match (x, single) {
            (40, true) => (0x57, pool::SIGN_S),
            (40, false) => (0x57, pool::SIGN_D),
            (136, true) => (0x56, pool::SIGN_S),
            (136, false) => (0x56, pool::SIGN_D),
            (_, true) => (0x54, pool::ABS_S),
            (_, false) => (0x54, pool::ABS_D),
        };
        if x == 72 {
            self.asm.v2(0, 0x28, n, s);
        } else {
            self.asm.v3(!single as u8, code, n, s, Mem::code(constant));
        }
        self.mark(n, single && self.raw(s));
        self.derive(n, &[s]);
        if pair {
            if !single {
                self.round(n, true)
            }
            self.put_singles(d, n);
        } else if single {
            self.put_single(d * 2, n * 2);
        } else {
            self.put_double(d * 2, n * 2);
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn calculate(&mut self, op: u32, x: u32, d: usize, a: usize, b: usize, c: usize) -> bool {
        let pair = op == 4;
        let wide = op == 63;
        // Results of 63 only change the first half.
        let finish = |e: &mut Self, n: u8| {
            if wide {
                e.put_double(d * 2, n * 2)
            } else if pair {
                e.put_singles(d, n)
            } else {
                e.put_scalar(d, n)
            }
        };
        match x {
            10 | 11 if pair => {
                let (la, lb) = (a * 2, b * 2 + 1);
                let to = (x & 1) as usize;
                let other = c * 2 + 1 - to;
                // Rounds the other half, too.
                let keep = if self.is_single(other) {
                    self.read_half(other);
                    self.st.single[other]
                } else {
                    let s = self.double(other);
                    let n = self.xalloc();
                    self.asm.v3(3, 0x5a, n, s, s);
                    self.derive(n, &[s]);
                    n * 2
                };
                let (n, p, q);
                if self.hold_singles(&[la, lb]) {
                    (p, q) = (self.single(la), self.single(lb));
                    n = self.xalloc();
                    self.asm.v3(2, ADD, n, p, q);
                } else {
                    (p, q) = (self.double(la), self.double(lb));
                    n = self.xalloc();
                    self.asm.v3(3, ADD, n, p, q);
                    self.round(n, false);
                }
                self.mixed(&[(la, p), (lb, q)], n, false, false);
                self.st.xrefs[keep as usize >> 1] += 1;
                self.put_single(d * 2 + to, n * 2);
                self.put_single(d * 2 + 1 - to, keep);
                self.st.xrefs[keep as usize >> 1] -= 1;
            }
            12 | 13 | 18 | 20 | 21 | 24 | 25 => {
                let half = matches!(x, 12 | 13).then_some(c * 2 + (x & 1) as usize);
                if half.is_some() && !pair {
                    return false;
                }
                let code = match x {
                    18 | 24 => DIV,
                    20 => SUB,
                    21 => ADD,
                    _ => MUL,
                };
                let second = if matches!(x, 18 | 20 | 21 | 24) { b } else { c };
                let one = x == 24;
                let mut halves = Vec::with_capacity(4);
                if !one {
                    halves.extend([a * 2, a * 2 + 1]);
                }
                halves.extend(half.map_or([second * 2, second * 2 + 1], |l| [l, l]));
                if !pair {
                    halves.retain(|l| l & 1 == 0);
                }
                let single = !wide && self.hold_singles(&halves);
                let fetch = |e: &mut Self, f: usize| match (pair, single) {
                    (true, true) => e.singles(f),
                    (true, false) => e.doubles(f),
                    (false, true) => e.single(f * 2),
                    (false, false) => e.double(f * 2),
                };
                let p = if one { 1 } else { fetch(self, a) };
                let q = match half {
                    Some(l) => self.spread(l, single),
                    None => fetch(self, second),
                };
                let n = self.xalloc();
                if one {
                    let one = if single { pool::ONE_S } else { pool::ONE_D };
                    self.asm.v2(0, 0x28, 1, Mem::code(one));
                }
                let pp = match (pair, single) {
                    (true, true) => 0,
                    (true, false) => 1,
                    (false, true) => 2,
                    (false, false) => 3,
                };
                self.asm.v3(pp, code, n, p, q);
                if !single && !wide {
                    self.round(n, pair);
                }
                if !one {
                    let second = if half.is_some() { 32 } else { second };
                    self.mixed(&[(a, p), (second, q)], n, pair, wide);
                }
                finish(self, n);
            }
            14 | 15 | 28..=31 => {
                if x < 16 && !pair {
                    return false;
                }
                let (p, q, r);
                if pair {
                    p = self.doubles(a);
                    r = if x < 16 {
                        self.spread(c * 2 + (x & 1) as usize, false)
                    } else {
                        self.doubles(c)
                    };
                    q = self.doubles(b);
                } else {
                    p = self.double(a * 2);
                    r = self.double(c * 2);
                    q = self.double(b * 2);
                }
                let n = self.xalloc();
                self.asm.v2(0, 0x28, n, p);
                let scale = if x < 16 { 32 } else { c };
                let operands = [(a, p), (scale, r), (b, q)];
                // The sign of a NaN changes, too, so this is no fused subtraction.
                let q = if matches!(x, 28 | 30) {
                    self.asm.v3(1, 0x57, 0, q, Mem::code(pool::SIGN_D));
                    0
                } else {
                    q
                };
                self.asm.fma(0xa8 | !pair as u8, n, r, q);
                if !wide {
                    self.round(n, pair);
                }
                if matches!(x, 30 | 31) {
                    let sign = if wide { pool::SIGN_D } else { pool::SIGN_S };
                    self.asm.v3(wide as u8, 0x57, n, n, Mem::code(sign));
                }
                self.mixed(&operands, n, pair, wide);
                finish(self, n);
            }
            26 => {
                if op == 59 {
                    return false;
                }
                let s = if pair {
                    self.doubles(b)
                } else {
                    self.double(b * 2)
                };
                let n = self.xalloc();
                let pp = if pair { 1 } else { 3 };
                self.asm.v3(pp, 0x51, n, if pair { 0 } else { s }, s);
                self.asm.v2(1, 0x28, 1, Mem::code(pool::ONE_D));
                self.asm.v3(pp, DIV, n, 1, n);
                if pair {
                    self.round(n, true);
                }
                finish(self, n);
            }
            23 => {
                if op == 59 {
                    return false;
                }
                let regs = [a, b, c];
                let mut halves = Vec::from(regs.map(|f| f * 2));
                if pair {
                    halves.extend(regs.map(|f| f * 2 + 1));
                }
                let single = self.hold_singles(&halves);
                let [p, q, r] = regs.map(|f| match (pair, single) {
                    (true, true) => self.singles(f),
                    (true, false) => self.doubles(f),
                    (false, true) => self.single(f * 2),
                    (false, false) => self.double(f * 2),
                });
                let n = self.xalloc();
                let pp = !single as u8;
                self.asm.v3(0, 0x57, 0, 0, 0);
                self.asm.v3i(pp, 0xc2, 0, p, 0, 13);
                self.asm.v3a(0x4a | pp, n, q, r, 0);
                self.mark(n, single && (self.raw(q) || self.raw(r)));
                if single && !pair {
                    self.put_single(d * 2, n * 2);
                } else {
                    if pair && !single {
                        self.round(n, true);
                    }
                    finish(self, n);
                }
            }
            _ => return false,
        }
        true
    }
}
