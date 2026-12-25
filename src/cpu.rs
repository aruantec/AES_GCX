use crate::bus::Bus;

// The Wii U user address space has no GameCube device aliases. Keep
// address translation outside the common PowerPC instruction decoder.
pub(crate) trait CpuBus {
    fn cycles(&self) -> u64;
    fn read(&mut self, addr: u32, n: usize) -> u32;
    fn write(&mut self, addr: u32, n: usize, v: u32);
    fn zero(&mut self, addr: u32);
    fn write_pair(&mut self, addr: u32, hi: u32, lo: u32);
    fn locked_dma(&mut self, upper: u32, lower: u32);
}

impl CpuBus for Bus {
    fn cycles(&self) -> u64 {
        self.cycles
    }
    fn read(&mut self, a: u32, n: usize) -> u32 {
        Bus::read(self, a, n)
    }
    fn write(&mut self, a: u32, n: usize, v: u32) {
        Bus::write(self, a, n, v)
    }
    fn zero(&mut self, a: u32) {
        Bus::zero(self, a)
    }
    fn write_pair(&mut self, a: u32, h: u32, l: u32) {
        Bus::write_pair(self, a, h, l)
    }
    fn locked_dma(&mut self, a: u32, b: u32) {
        Bus::locked_dma(self, a, b)
    }
}
use serde::{Deserialize, Serialize};
const CA: u32 = 1 << 29;
const LSQE: u32 = 1 << 31;
const PSE: u32 = 1 << 29;
const LCE: u32 = 1 << 28;
const SRR1_MSR: u32 = 0x87c0_ffff;
const ILLEGAL: u32 = 0x0008_0000;
#[repr(C)]
#[derive(Serialize, Deserialize)]
pub struct Cpu {
    pub gpr: [u32; 32],
    pub pc: u32,
    pub lr: u32,
    pub ctr: u32,
    pub cr: u32,
    pub xer: u32,
    pub msr: u32,
    pub fpr: [[u64; 2]; 32],
    pub fpscr: u32,
    pub(crate) spr: Vec<u32>,
    sr: [u32; 16],
    reserved: Option<u32>,
    pub(crate) tb_base: u64,
    pub(crate) dec_at: u64,
    /// Bus cycles when the dispatcher entered native code; native time
    /// base reads add the instructions retired since then.
    #[serde(skip)]
    pub(crate) native_entry: u64,
    /// MEM2 for native transfers: host address of MEM2 minus that of MEM1,
    /// and the MEM2 size (0 on a GameCube, so the MEM2 path never hits).
    #[serde(skip)]
    pub(crate) mem2_delta: i64,
    #[serde(skip)]
    pub(crate) mem2_size: u32,
    /// Host offset of the 16 KiB locked cache for this native run.
    #[serde(skip)]
    pub(crate) locked_delta: i64,
    /// Native gather-pipe stores: the bus and the cycle limit of the current
    /// native run, and the stores executed there for the profile.
    #[serde(skip)]
    pub(crate) bus_ptr: usize,
    #[serde(skip)]
    pub(crate) native_until: u64,
    #[serde(skip)]
    pub(crate) gather_stores: u64,
    /// Physical start of the native block that called gather_run.
    #[serde(skip)]
    pub(crate) gather_block: u32,
    /// State of native Wii U code.
    #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
    #[serde(skip)]
    pub(crate) native: Native,
}
/// The condition fields and carry of native Wii U code in a form that is cheap to
/// use there, and what this code needs to know.
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[repr(C)]
#[derive(Default)]
pub(crate) struct Native {
    /// Four bits each. The last one is the class of a comparison in FPSCR.
    pub cr: [u8; 9],
    pub ca: u8,
    pub so: u8,
    /// Argument of the way out.
    pub arg: u32,
    /// Cycles that were not used.
    pub left: i64,
    /// Time when none are left.
    pub end: u64,
    /// Entry points by instruction address.
    pub table: usize,
    pub spr: usize,
}
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
pub(crate) const RESERVED: usize = std::mem::offset_of!(Cpu, reserved);
pub(crate) fn mask(w: u32) -> u32 {
    let l = w >> 6 & 31;
    let r = w >> 1 & 31;
    let a = u32::MAX >> l;
    let b = u32::MAX << (31 - r);
    if l <= r { a & b } else { a | b }
}
impl Cpu {
    /// Another thread or core may change what was reserved.
    pub(crate) fn release(&mut self) {
        self.reserved = None;
    }
    pub(crate) fn new() -> Self {
        let mut spr = vec![0; 1024];
        spr[287] = 0x00083214;
        spr[920] = LSQE | PSE;
        Self {
            gpr: [0; 32],
            pc: 0,
            lr: 0,
            ctr: 0,
            cr: 0,
            xer: 0,
            msr: 0x2032,
            fpr: [[0; 2]; 32],
            fpscr: 0,
            spr,
            sr: [0; 16],
            reserved: None,
            tb_base: 0,
            native_entry: 0,
            mem2_delta: 0,
            mem2_size: 0,
            locked_delta: 0,
            bus_ptr: 0,
            native_until: 0,
            gather_stores: 0,
            gather_block: 0,
            #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
            native: Native::default(),
            dec_at: 1 << 32,
        }
    }
    fn field(&mut self, f: u32, v: u32) {
        let s = 28 - f * 4;
        self.cr = (self.cr & !(15 << s)) | ((v & 15) << s);
    }
    fn compare(&mut self, f: u32, a: u32, b: u32, signed: bool) {
        let flip = (signed as u32) << 31;
        self.field(
            f,
            if a == b {
                2
            } else if a ^ flip < b ^ flip {
                8
            } else {
                4
            } | (self.xer >> 31),
        );
    }
    fn test_branch(&mut self, bo: usize, bi: usize) -> bool {
        if bo & 4 == 0 {
            self.ctr = self.ctr.wrapping_sub(1);
        }
        (bo & 4 != 0 || (self.ctr == 0) == (bo & 2 != 0))
            && (bo & 16 != 0 || (self.cr >> (31 - bi) & 1 != 0) == (bo & 8 != 0))
    }
    fn carry(&mut self, v: bool) {
        self.xer = (self.xer & !CA) | if v { CA } else { 0 };
    }
    fn sum(&mut self, a: u32, b: u32, c: bool) -> u32 {
        let v = a as u64 + b as u64 + c as u64;
        self.carry(v >> 32 != 0);
        v as u32
    }
    pub(crate) fn exception(&mut self, vector: u32) {
        self.spr[26] = self.pc;
        self.spr[27] = self.msr & SRR1_MSR;
        self.msr &= !0xef36;
        self.pc = if self.msr & 0x40 != 0 { 0xfff0_0000 } else { 0 } | vector;
    }
    fn spr_read(&self, i: usize, t: u64) -> u32 {
        let tb = self.tb_base.wrapping_add(t / 12);
        match i {
            1 => self.xer,
            8 => self.lr,
            9 => self.ctr,
            22 => self.dec_at.wrapping_sub(t / 12 + 1) as u32,
            268 => tb as u32,
            269 => (tb >> 32) as u32,
            921 => self.spr[i] & !1,
            _ => self.spr[i],
        }
    }
    fn spr_write(&mut self, i: usize, v: u32, t: u64) {
        match i {
            1 => self.xer = v,
            8 => self.lr = v,
            9 => self.ctr = v,
            22 => self.dec_at = t / 12 + v as u64 + 1,
            284 | 285 => {
                let now = t / 12;
                let tb = self.tb_base.wrapping_add(now);
                self.tb_base = if i == 284 {
                    (tb & !0xffffffff) | v as u64
                } else {
                    (tb & 0xffffffff) | ((v as u64) << 32)
                }
                .wrapping_sub(now);
            }
            _ => self.spr[i] = v,
        }
    }
    // The guest may defer saving a thread's FPRs until another thread
    // touches them. Include loads, stores and paired singles, but not dcbz_l.
    pub(crate) fn uses_fpu(w: u32) -> bool {
        match w >> 26 {
            4 => w >> 1 & 1023 != 1014,
            31 => matches!(
                w >> 1 & 1023,
                535 | 567 | 599 | 631 | 663 | 695 | 727 | 759 | 983
            ),
            48..=57 | 59..=61 | 63 => true,
            _ => false,
        }
    }
    // Gekko HID2 (table 2-6). Indexed quantized transfers only require PSE.
    #[inline]
    pub(crate) fn required_hid2(w: u32) -> u32 {
        match w >> 26 {
            4 if w >> 1 & 1023 == 1014 => LCE,
            4 => PSE,
            56 | 57 | 60 | 61 => PSE | LSQE,
            _ => 0,
        }
    }
    #[inline]
    pub(crate) fn facilities_enabled(&self, w: u32) -> bool {
        let required = Self::required_hid2(w);
        required == 0 || self.spr[920] & required == required
    }

    // Separate illegal Gekko encodings from valid operations that the
    // interpreter may not implement. A-form instructions have a 5-bit XO.
    #[inline]
    pub(crate) fn illegal_fp(w: u32) -> bool {
        let x = w >> 1 & 1023;
        match w >> 26 {
            59 => !matches!(x & 31, 18 | 20 | 21 | 24 | 25 | 28..=31),
            63 => {
                !matches!(x & 31, 18 | 20 | 21 | 23 | 25 | 26 | 28..=31)
                    && !matches!(
                        x,
                        0 | 12
                            | 14
                            | 15
                            | 32
                            | 38
                            | 40
                            | 64
                            | 70
                            | 72
                            | 134
                            | 136
                            | 264
                            | 583
                            | 711
                    )
            }
            _ => false,
        }
    }

    // Return false for unsupported instructions. The caller retains the faulting PC.
    pub(crate) fn execute(&mut self, w: u32, bus: &mut impl CpuBus) -> bool {
        // An illegal instruction takes priority over FP unavailable, with
        // SRR0 pointing at the rejected operation and SRR1 recording why.
        if !self.facilities_enabled(w) || Self::illegal_fp(w) {
            self.exception(0x700);
            self.spr[27] |= ILLEGAL;
            return true;
        }
        if self.msr & 0x2000 == 0 && Self::uses_fpu(w) {
            self.exception(0x800);
            return true;
        }
        let op = w >> 26;
        let d = (w >> 21 & 31) as usize;
        let a = (w >> 16 & 31) as usize;
        let b = (w >> 11 & 31) as usize;
        let x = w >> 1 & 1023;
        let rc = w & 1 != 0;
        let bf = w >> 23 & 7;
        let (rs, ra, rb) = (self.gpr[d], self.gpr[a], self.gpr[b]);
        let base = if a == 0 { 0 } else { ra };
        let imm = w as i16 as i32 as u32;
        let ea = base.wrapping_add(imm);
        let indexed = base.wrapping_add(rb);
        let pc = self.pc;
        self.pc = pc.wrapping_add(4);
        match op {
            7 => self.gpr[d] = ra.wrapping_mul(imm),
            8 => self.gpr[d] = self.sum(!ra, imm, true),
            10 | 11 => self.compare(bf, ra, if op == 11 { imm } else { w & 65535 }, op == 11),
            12 | 13 => {
                let v = self.sum(ra, imm, false);
                self.gpr[d] = v;
                if op == 13 {
                    self.compare(0, v, 0, true)
                }
            }
            14 => self.gpr[d] = ea,
            15 => self.gpr[d] = base.wrapping_add(imm << 16),
            16 | 18 => {
                if op == 18 || self.test_branch(d, a) {
                    let disp = if op == 16 {
                        imm & !3
                    } else {
                        ((w << 6) as i32 >> 6) as u32 & !3
                    };
                    self.pc = if w & 2 != 0 {
                        disp
                    } else {
                        pc.wrapping_add(disp)
                    };
                }
                if rc {
                    self.lr = pc.wrapping_add(4)
                }
            }
            17 => self.exception(0xc00),
            19 => match x {
                0 => self.field(bf, self.cr >> (28 - 4 * (w >> 18 & 7))),
                16 | 528 => {
                    let dest = if x == 16 { self.lr } else { self.ctr };
                    if self.test_branch(d, a) {
                        self.pc = dest & !3
                    }
                    if rc {
                        self.lr = pc.wrapping_add(4)
                    }
                }
                50 => {
                    self.pc = self.spr[26] & !3;
                    self.msr = self.spr[27] & SRR1_MSR
                }
                150 => {}
                _ => {
                    let p = self.cr >> (31 - a);
                    let q = self.cr >> (31 - b);
                    let z = match x {
                        33 => !(p | q),
                        129 => p & !q,
                        193 => p ^ q,
                        225 => !(p & q),
                        257 => p & q,
                        289 => !(p ^ q),
                        417 => p | !q,
                        449 => p | q,
                        _ => return false,
                    };
                    self.cr = (self.cr & !(1 << (31 - d))) | ((z & 1) << (31 - d));
                }
            },
            20 | 21 | 23 => {
                let m = mask(w);
                let v = rs.rotate_left(if op == 23 { rb } else { b as u32 }) & m
                    | if op == 20 { ra & !m } else { 0 };
                self.gpr[a] = v;
                if rc {
                    self.compare(0, v, 0, true)
                }
            }
            24..=29 => {
                let k = (w & 65535) << ((op & 1) * 16);
                let v = match op {
                    24 | 25 => rs | k,
                    26 | 27 => rs ^ k,
                    _ => rs & k,
                };
                self.gpr[a] = v;
                if op >= 28 {
                    self.compare(0, v, 0, true)
                }
            }
            31 => {
                let i = ((w >> 16 & 31) | (w >> 6 & 992)) as usize;
                match x {
                    0 | 32 => self.compare(bf, ra, rb, x == 0),
                    19 => self.gpr[d] = self.cr,
                    83 => self.gpr[d] = self.msr,
                    146 => self.msr = rs,
                    144 => {
                        for j in 0..8 {
                            if w & (1 << (19 - j)) != 0 {
                                self.field(j, rs >> (28 - j * 4))
                            }
                        }
                    }
                    512 => {
                        self.field(bf, self.xer >> 28);
                        self.xer &= 0x0fffffff;
                    }
                    339 | 371 => self.gpr[d] = self.spr_read(i, bus.cycles()),
                    467 => {
                        self.spr_write(i, rs, bus.cycles());
                        if i == 923 && rs & 3 == 2 {
                            bus.locked_dma(self.spr[922], rs);
                        }
                    }
                    210 | 242 => {
                        self.sr[if x == 210 {
                            a & 15
                        } else {
                            (rb >> 28) as usize
                        }] = rs
                    }
                    595 | 659 => {
                        self.gpr[d] = self.sr[if x == 595 {
                            a & 15
                        } else {
                            (rb >> 28) as usize
                        }]
                    }
                    54 | 86 | 246 | 278 | 306 | 370 | 470 | 566 | 598 | 854 | 982 => {}
                    1014 => bus.zero(indexed),
                    // PowerPC string transfers (IBM Assembler Language Reference).
                    // The leftmost byte comes first. Immediate NB=0 denotes 32,
                    // while an indexed transfer with a zero XER count does nothing.
                    533 | 597 | 661 | 725 => {
                        let (start, n) = if x == 597 || x == 725 {
                            (base, if b == 0 { 32 } else { b })
                        } else {
                            (indexed, (self.xer & 127) as usize)
                        };
                        for k in 0..n {
                            let address = start.wrapping_add(k as u32);
                            let reg = (d + k / 4) & 31;
                            let shift = 24 - (k % 4) * 8;
                            if x == 533 || x == 597 {
                                if k % 4 == 0 {
                                    self.gpr[reg] = 0;
                                }
                                self.gpr[reg] |= bus.read(address, 1) << shift;
                            } else {
                                bus.write(address, 1, (self.gpr[reg] >> shift) & 255);
                            }
                        }
                    }
                    20 => {
                        self.gpr[d] = bus.read(indexed, 4);
                        self.reserved = Some(indexed)
                    }
                    150 => {
                        let ok = self.reserved.take() == Some(indexed);
                        if ok {
                            bus.write(indexed, 4, rs)
                        }
                        self.field(0, (2 * ok as u32) | (self.xer >> 31));
                    }
                    534 => self.gpr[d] = bus.read(indexed, 4).swap_bytes(),
                    790 => self.gpr[d] = (bus.read(indexed, 2) as u16).swap_bytes() as u32,
                    662 => bus.write(indexed, 4, rs.swap_bytes()),
                    918 => bus.write(indexed, 2, (rs as u16).swap_bytes() as u32),
                    983 => bus.write(indexed, 4, self.fpr[d][0] as u32),
                    23 | 55 | 87 | 119 | 151 | 183 | 215 | 247 | 279 | 311 | 343 | 375 | 407
                    | 439 | 535 | 567 | 599 | 631 | 663 | 695 | 727 | 759 => {
                        self.transfer(32 + x / 32, d, a, indexed, bus)
                    }
                    24 | 26 | 28 | 60 | 124 | 284 | 316 | 412 | 444 | 476 | 536 | 792 | 824
                    | 922 | 954 => {
                        let v = match x {
                            24 => rs.checked_shl(rb & 63).unwrap_or(0),
                            26 => rs.leading_zeros(),
                            28 => rs & rb,
                            60 => rs & !rb,
                            124 => !(rs | rb),
                            284 => !(rs ^ rb),
                            316 => rs ^ rb,
                            412 => rs | !rb,
                            444 => rs | rb,
                            476 => !(rs & rb),
                            536 => rs.checked_shr(rb & 63).unwrap_or(0),
                            792 | 824 => {
                                let n = if x == 824 { b as u32 } else { rb & 63 };
                                self.carry(
                                    rs >> 31 != 0
                                        && rs & !(u32::MAX.checked_shl(n).unwrap_or(0)) != 0,
                                );
                                ((rs as i32) >> n.min(31)) as u32
                            }
                            922 => rs as i16 as u32,
                            _ => rs as i8 as u32,
                        };
                        self.gpr[a] = v;
                        if rc {
                            self.compare(0, v, 0, true)
                        }
                    }
                    11 | 75 => {
                        let v = if x == 11 {
                            ((ra as u64 * rb as u64) >> 32) as u32
                        } else {
                            ((ra as i32 as i64 * rb as i32 as i64) >> 32) as u32
                        };
                        self.gpr[d] = v;
                        if rc {
                            self.compare(0, v, 0, true)
                        }
                    }
                    _ => {
                        let c = self.xer & CA != 0;
                        let (p, q) = (ra as i32 as i64, rb as i32 as i64);
                        let wide = match x & 511 {
                            8 | 40 => q - p,
                            10 | 266 => p + q,
                            104 => -p,
                            136 => q - p - 1 + c as i64,
                            138 => p + q + c as i64,
                            200 => !p + c as i64,
                            202 => p + c as i64,
                            232 => !p - 1 + c as i64,
                            234 => p - 1 + c as i64,
                            235 => p * q,
                            459 => ra.checked_div(rb).unwrap_or(0) as i64,
                            491 => p.checked_div(q).unwrap_or(0),
                            _ => return false,
                        };
                        match x & 511 {
                            8 => self.carry(rb >= ra),
                            10 => self.carry(ra.overflowing_add(rb).1),
                            136 | 138 | 200 | 202 | 232 | 234 => {
                                let r = if x & 2 == 0 { !ra } else { ra };
                                let s = match x & 511 {
                                    136 | 138 => rb,
                                    200 | 202 => 0,
                                    _ => u32::MAX,
                                };
                                self.sum(r, s, c);
                            }
                            _ => {}
                        }
                        if x & 512 != 0 {
                            let ov = if x & 511 == 459 {
                                rb == 0
                            } else {
                                wide != wide as i32 as i64 || (x & 511 == 491 && rb == 0)
                            };
                            self.xer = (self.xer & !(1 << 30)) | if ov { 3 << 30 } else { 0 }
                        }
                        self.gpr[d] = wide as u32;
                        if rc {
                            self.compare(0, wide as u32, 0, true)
                        }
                    }
                }
            }
            32..=45 | 48..=55 => self.transfer(op, d, a, ea, bus),
            46 | 47 => {
                for j in d..32 {
                    let p = ea.wrapping_add((j - d) as u32 * 4);
                    if op == 46 {
                        self.gpr[j] = bus.read(p, 4)
                    } else {
                        bus.write(p, 4, self.gpr[j])
                    }
                }
            }
            56 | 57 | 60 | 61 => {
                let p = base.wrapping_add(((w << 20) as i32 >> 20) as u32);
                self.quantized(w, p, bus);
                if op & 1 != 0 {
                    self.gpr[a] = p
                }
            }
            4 if x == 1014 => bus.zero(indexed),
            4 if matches!(x & 63, 6 | 7 | 38 | 39) => {
                self.quantized(w, indexed, bus);
                if x & 32 != 0 {
                    self.gpr[a] = indexed
                }
            }
            4 | 59 | 63 => return self.float(w),
            _ => return false,
        }
        true
    }
    #[inline]
    pub(crate) fn transfer(&mut self, op: u32, d: usize, a: usize, p: u32, bus: &mut impl CpuBus) {
        let q = p.wrapping_add(4);
        match op & !1 {
            32 => self.gpr[d] = bus.read(p, 4),
            34 => self.gpr[d] = bus.read(p, 1),
            36 => bus.write(p, 4, self.gpr[d]),
            38 => bus.write(p, 1, self.gpr[d]),
            40 => self.gpr[d] = bus.read(p, 2),
            42 => self.gpr[d] = bus.read(p, 2) as i16 as u32,
            44 => bus.write(p, 2, self.gpr[d]),
            48 => self.fpr[d] = [(f32::from_bits(bus.read(p, 4)) as f64).to_bits(); 2],
            50 => self.fpr[d][0] = (bus.read(p, 4) as u64) << 32 | bus.read(q, 4) as u64,
            52 => bus.write(p, 4, (f64::from_bits(self.fpr[d][0]) as f32).to_bits()),
            54 => {
                bus.write(p, 4, (self.fpr[d][0] >> 32) as u32);
                bus.write(q, 4, self.fpr[d][0] as u32)
            }
            _ => unreachable!(),
        }
        if op & 1 != 0 {
            self.gpr[a] = p
        }
    }

    #[inline]
    pub(crate) fn quantized(&mut self, w: u32, mut p: u32, bus: &mut impl CpuBus) {
        let indexed = w >> 26 == 4;
        let flags = w >> if indexed { 7 } else { 12 };
        let load = if indexed { w & 2 == 0 } else { w >> 26 < 60 };
        let d = (w >> 21 & 31) as usize;
        let g = self.spr[912 + (flags & 7) as usize] >> if load { 16 } else { 0 };
        let ty = g & 7;
        if !load && flags & 8 == 0 && ty < 4 {
            let [hi, lo] = self.fpr[d].map(|v| (f64::from_bits(v) as f32).to_bits());
            bus.write_pair(p, hi, lo);
            return;
        }
        let exponent = (g << 18) as i32 >> 26;
        let scale = f64::from_bits(((1023 + exponent) as u64) << 52);
        let size = match ty {
            4 | 6 => 1,
            5 | 7 => 2,
            _ => 4,
        };
        if load {
            self.fpr[d][1] = 1f64.to_bits()
        }
        for lane in 0..if flags & 8 != 0 { 1 } else { 2 } {
            if load {
                let bits = bus.read(p, size);
                let v = match ty {
                    4 | 5 => bits as f64 / scale,
                    6 => bits as i8 as f64 / scale,
                    7 => bits as i16 as f64 / scale,
                    _ => f32::from_bits(bits) as f64,
                };
                self.fpr[d][lane] = (v as f32 as f64).to_bits()
            } else {
                let v = f64::from_bits(self.fpr[d][lane]);
                let n = v * scale;
                bus.write(
                    p,
                    size,
                    match ty {
                        4 => n as u8 as u32,
                        5 => n as u16 as u32,
                        6 => n as i8 as u32,
                        7 => n as i16 as u32,
                        _ => (v as f32).to_bits(),
                    },
                );
            }
            p = p.wrapping_add(size as u32);
        }
    }
    fn float(&mut self, w: u32) -> bool {
        let op = w >> 26;
        let x = w >> 1 & 1023;
        let paired = op == 4;
        let d = (w >> 21 & 31) as usize;
        let a = self.fpr[(w >> 16 & 31) as usize].map(f64::from_bits);
        let b = self.fpr[(w >> 11 & 31) as usize].map(f64::from_bits);
        let c = self.fpr[(w >> 6 & 31) as usize].map(f64::from_bits);
        let f = w >> 23 & 7;
        match x {
            0 | 32 | 64 | 96 if paired || x < 64 => {
                let i = (x >> 6) as usize;
                let v = if a[i] < b[i] {
                    8
                } else if a[i] > b[i] {
                    4
                } else if a[i] == b[i] {
                    2
                } else {
                    1
                };
                self.field(f, v);
                self.fpscr = (self.fpscr & !0xf000) | (v << 12);
                return true;
            }
            64 if !paired => {
                // mcrfs copies the field before clearing its exception bits.
                let shift = 28 - (w >> 18 & 7) * 4;
                self.field(f, self.fpscr >> shift & 15);
                self.fpscr &= !(0x9ff8_0700 & (15 << shift));
                let invalid = self.fpscr & 0x01f8_0700 != 0;
                self.fpscr = (self.fpscr & !0x6000_0000) | (invalid as u32) << 29;
                if self.fpscr >> 22 & self.fpscr & 0xf8 != 0 {
                    self.fpscr |= 0x4000_0000;
                }
            }
            583 if !paired => self.fpr[d][0] = 0xfff8000000000000 | self.fpscr as u64,
            711 if !paired => {
                for i in 0..8 {
                    if w & (1 << (17 + i)) != 0 {
                        let m = 15 << (i * 4);
                        self.fpscr = (self.fpscr & !m) | (b[0].to_bits() as u32 & m)
                    }
                }
            }
            38 | 70 if !paired => {
                let m = 1 << (31 - d);
                if x == 38 {
                    self.fpscr |= m
                } else {
                    self.fpscr &= !m
                }
            }
            134 if !paired => {
                let s = 28 - f * 4;
                self.fpscr = (self.fpscr & !(15 << s)) | ((w >> 12 & 15) << s)
            }
            14 | 15 if !paired => {
                let n = if x == 15 {
                    b[0].trunc()
                } else {
                    match self.fpscr & 3 {
                        0 => b[0].round_ties_even(),
                        1 => b[0].trunc(),
                        2 => b[0].ceil(),
                        _ => b[0].floor(),
                    }
                };
                self.fpr[d][0] = 0xfff8000000000000 | n as i32 as u32 as u64;
            }
            528 | 560 | 592 | 624 if paired => {
                self.fpr[d] = [
                    a[(x >> 6 & 1) as usize].to_bits(),
                    b[(x >> 5 & 1) as usize].to_bits(),
                ]
            }
            _ => {
                for i in 0..if paired { 2 } else { 1 } {
                    let (p, q, r) = (a[i], b[i], c[i]);
                    let v = match x {
                        12 if !paired => q as f32 as f64,
                        40 => -q,
                        72 => q,
                        136 => -q.abs(),
                        264 => q.abs(),
                        _ => match x & 31 {
                            10 | 11 if paired => {
                                if i == (x & 1) as usize {
                                    a[0] + b[1]
                                } else {
                                    r
                                }
                            }
                            12 | 13 if paired => p * c[(x & 1) as usize],
                            14 | 15 if paired => p.mul_add(c[(x & 1) as usize], q),
                            18 => p / q,
                            20 => p - q,
                            21 => p + q,
                            23 => {
                                if p >= 0.0 {
                                    r
                                } else {
                                    q
                                }
                            }
                            24 => 1.0 / q,
                            25 => p * r,
                            26 => 1.0 / q.sqrt(),
                            28 => p.mul_add(r, -q),
                            29 => p.mul_add(r, q),
                            30 => -p.mul_add(r, -q),
                            31 => -p.mul_add(r, q),
                            _ => return false,
                        },
                    };
                    self.fpr[d][i] = if op == 63 { v } else { v as f32 as f64 }.to_bits();
                    if op == 59 || (!paired && x == 12) {
                        self.fpr[d][1] = self.fpr[d][0]
                    }
                }
            }
        }
        if w & 1 != 0 {
            self.field(1, self.fpscr >> 28)
        }
        true
    }
}
