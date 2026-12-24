use crate::bus::Bus;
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
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[serde(skip)]
    pub(crate) trace: Trace,
}
pub(crate) fn mask(w: u32) -> u32 {
    let l = w >> 6 & 31;
    let r = w >> 1 & 31;
    let a = u32::MAX >> l;
    let b = u32::MAX << (31 - r);
    if l <= r { a & b } else { a | b }
}
impl Cpu {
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
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            trace: Trace::default(),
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
    pub(crate) fn execute(&mut self, w: u32, bus: &mut Bus) -> bool {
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
                    339 | 371 => self.gpr[d] = self.spr_read(i, bus.cycles),
                    467 => {
                        self.spr_write(i, rs, bus.cycles);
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
    pub(crate) fn transfer(&mut self, op: u32, d: usize, a: usize, p: u32, bus: &mut Bus) {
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
    pub(crate) fn quantized(&mut self, w: u32, mut p: u32, bus: &mut Bus) {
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

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl Cpu {
    // Keep both lanes together. Round only after the fused operation, as
    // in float(). Uncommon operations and CR updates use the full handler.
    #[inline(always)]
    fn pair_arithmetic(&mut self, w: u32, d: usize, a: usize, b: usize) -> bool {
        let x = (w >> 1) & 1023;
        let p = self.fpr[a].map(f64::from_bits);
        let q = self.fpr[b].map(f64::from_bits);
        let r = self.fpr[(w >> 6 & 31) as usize].map(f64::from_bits);
        if matches!(x, 528 | 560 | 592 | 624) {
            self.fpr[d] = [
                p[(x >> 6 & 1) as usize].to_bits(),
                q[(x >> 5 & 1) as usize].to_bits(),
            ];
            return true;
        }
        let lanes = [0, 1];
        let v = match x & 31 {
            20 => lanes.map(|i| p[i] - q[i]),
            21 => lanes.map(|i| p[i] + q[i]),
            25 => lanes.map(|i| p[i] * r[i]),
            28 => lanes.map(|i| p[i].mul_add(r[i], -q[i])),
            29 => lanes.map(|i| p[i].mul_add(r[i], q[i])),
            30 => lanes.map(|i| -p[i].mul_add(r[i], -q[i])),
            31 => lanes.map(|i| -p[i].mul_add(r[i], q[i])),
            12 | 13 => lanes.map(|i| p[i] * r[(x & 1) as usize]),
            14 | 15 => lanes.map(|i| p[i].mul_add(r[(x & 1) as usize], q[i])),
            _ => return false,
        };
        self.fpr[d] = v.map(|n| (n as f32 as f64).to_bits());
        true
    }
    // Stay in a compact interpreter for common arithmetic and RAM transfers. No device,
    // interrupt, timebase or MSR access is allowed inside this slice.
    // Fetch every instruction from current RAM, including after stores.
    pub(crate) fn fast_slice<const BOOT: bool>(
        &mut self,
        ram: &mut [u8],
        budget: u64,
        stops: [Option<u32>; 2],
    ) -> u64 {
        let mut pc = self.pc;
        let mut n = 0;
        while n < budget {
            if BOOT && stops.contains(&Some(pc)) {
                break;
            }
            let p = (pc & 0x3fff_ffff) as usize;
            if p + 4 > ram.len() || pc >> 30 == 1 || pc & 3 != 0 {
                break;
            }
            let w = u32::from_be_bytes(ram[p..p + 4].try_into().unwrap());
            let op = w >> 26;
            let d = (w >> 21 & 31) as usize;
            let a = (w >> 16 & 31) as usize;
            let b = (w >> 11 & 31) as usize;
            let ra = self.gpr[a];
            let base = if a == 0 { 0 } else { ra };
            let imm = w as i16 as i32 as u32;
            let next = pc.wrapping_add(4);
            let mut dest = next;
            if !BOOT
                && w == 0x810f0018
                && self.trace.enabled
                && self.trace.hits[0] >= 256
                && budget - n >= 14
                && self.tree_root(ram, p)
            {
                n += 14;
                pc = pc.wrapping_add(0x5c);
                continue;
            }
            match op {
                7 => self.gpr[d] = ra.wrapping_mul(imm),
                8 => self.gpr[d] = self.sum(!ra, imm, true),
                12 | 13 => {
                    let v = self.sum(ra, imm, false);
                    self.gpr[d] = v;
                    if op == 13 {
                        self.compare(0, v, 0, true);
                    }
                }
                10 | 11 => self.compare(
                    w >> 23 & 7,
                    ra,
                    if op == 11 { imm } else { w & 65535 },
                    op == 11,
                ),
                14 => self.gpr[d] = base.wrapping_add(imm),
                15 => self.gpr[d] = base.wrapping_add(imm << 16),
                16 | 18 => {
                    // Let the dispatcher recognize short polling loops.
                    if w == 0x48000000
                        || op == 16
                            && (w as u16 == 0xfff8
                                || (!BOOT && w & 0xffff8003 == 0x42008000 && self.ctr >= 16))
                    {
                        break;
                    }
                    if op == 18 || self.test_branch(d, a) {
                        let disp = if op == 16 {
                            imm & !3
                        } else {
                            ((w << 6) as i32 >> 6) as u32 & !3
                        };
                        dest = if w & 2 != 0 {
                            disp
                        } else {
                            pc.wrapping_add(disp)
                        };
                    }
                    if w & 1 != 0 {
                        self.lr = next;
                    }
                }
                19 if matches!(w >> 1 & 1023, 16 | 528) => {
                    let target = if w & 1024 == 0 { self.lr } else { self.ctr };
                    if self.test_branch(d, a) {
                        dest = target & !3;
                    }
                    if w & 1 != 0 {
                        self.lr = next;
                    }
                }
                20 | 21 | 23 => {
                    let m = mask(w);
                    let v = self.gpr[d].rotate_left(if op == 23 { self.gpr[b] } else { b as u32 })
                        & m
                        | if op == 20 { ra & !m } else { 0 };
                    self.gpr[a] = v;
                    if w & 1 != 0 {
                        self.compare(0, v, 0, true);
                    }
                }
                24..=29 => {
                    let k = (w & 65535) << ((op & 1) * 16);
                    let v = match op {
                        24 | 25 => self.gpr[d] | k,
                        26 | 27 => self.gpr[d] ^ k,
                        _ => self.gpr[d] & k,
                    };
                    self.gpr[a] = v;
                    if op >= 28 {
                        self.compare(0, v, 0, true);
                    }
                }
                31 => match w >> 1 & 1023 {
                    0 | 32 => self.compare(w >> 23 & 7, ra, self.gpr[b], w & 64 == 0),
                    8 => {
                        let v = self.sum(!ra, self.gpr[b], true);
                        self.gpr[d] = v;
                        if w & 1 != 0 {
                            self.compare(0, v, 0, true);
                        }
                    }
                    266 if w & 1 == 0 => self.gpr[d] = ra.wrapping_add(self.gpr[b]),

                    40 if w & 1 == 0 => self.gpr[d] = self.gpr[b].wrapping_sub(ra),
                    24 | 26 | 28 | 444 | 536 | 824 | 922 | 954 => {
                        let rs = self.gpr[d];
                        let v = match w >> 1 & 1023 {
                            24 => rs.checked_shl(self.gpr[b] & 63).unwrap_or(0),
                            26 => rs.leading_zeros(),
                            28 => rs & self.gpr[b],
                            444 => rs | self.gpr[b],
                            536 => rs.checked_shr(self.gpr[b] & 63).unwrap_or(0),
                            824 => {
                                self.carry(rs >> 31 != 0 && rs & !(u32::MAX << b) != 0);
                                ((rs as i32) >> b) as u32
                            }
                            922 => rs as i16 as u32,
                            _ => rs as i8 as u32,
                        };
                        self.gpr[a] = v;
                        if w & 1 != 0 {
                            self.compare(0, v, 0, true);
                        }
                    }
                    23 | 87 | 151 | 279 | 343 | 407 | 535 => {
                        let addr = base.wrapping_add(self.gpr[b]);
                        let at = (addr & 0x3fff_ffff) as usize;
                        if at + 4 > ram.len() || addr >> 30 == 1 {
                            break;
                        }
                        match w >> 1 & 1023 {
                            23 => {
                                self.gpr[d] =
                                    u32::from_be_bytes(ram[at..at + 4].try_into().unwrap())
                            }
                            87 => self.gpr[d] = ram[at] as u32,
                            151 => ram[at..at + 4].copy_from_slice(&self.gpr[d].to_be_bytes()),
                            279 => {
                                self.gpr[d] =
                                    u16::from_be_bytes(ram[at..at + 2].try_into().unwrap()) as u32
                            }
                            407 => {
                                ram[at..at + 2].copy_from_slice(&(self.gpr[d] as u16).to_be_bytes())
                            }
                            343 => {
                                self.gpr[d] =
                                    i16::from_be_bytes(ram[at..at + 2].try_into().unwrap()) as u32
                            }
                            _ if self.msr & 0x2000 != 0 => {
                                let v = f32::from_be_bytes(ram[at..at + 4].try_into().unwrap());
                                self.fpr[d] = [(v as f64).to_bits(); 2];
                            }
                            _ => break,
                        }
                    }
                    339 if b == 0 && a == 8 => self.gpr[d] = self.lr,
                    467 if b == 0 && a == 8 => self.lr = self.gpr[d],
                    467 if b == 0 && a == 9 => self.ctr = self.gpr[d],
                    _ => break,
                },
                56 | 57 | 60 | 61
                    if !BOOT && self.msr & 0x2000 != 0 && self.facilities_enabled(w) =>
                {
                    let load = op < 60;
                    let gqr = self.spr[912 + (w >> 12 & 7) as usize] >> if load { 16 } else { 0 };

                    let addr = base.wrapping_add_signed((w << 20) as i32 >> 20);
                    let at = (addr & 0x3fff_ffff) as usize;
                    if at + 8 > ram.len() || addr >> 30 == 1 {
                        break;
                    }
                    let single = w & 0x8000 != 0;
                    if gqr & 7 >= 4 {
                        let ty = gqr & 7;
                        let exponent = (gqr << 18) as i32 >> 26;
                        let scale = f64::from_bits(
                            ((1023 + if load { -exponent } else { exponent }) as u64) << 52,
                        );
                        for lane in 0..if single { 1 } else { 2 } {
                            let i = at + lane * (1 + (ty & 1) as usize);
                            if load {
                                let val = match ty {
                                    4 => ram[i] as f64,
                                    6 => ram[i] as i8 as f64,
                                    5 => u16::from_be_bytes([ram[i], ram[i + 1]]) as f64,
                                    _ => i16::from_be_bytes([ram[i], ram[i + 1]]) as f64,
                                };
                                self.fpr[d][lane] = (val * scale).to_bits();
                            } else {
                                let val = f64::from_bits(self.fpr[d][lane]) * scale;
                                match ty {
                                    4 => ram[i] = val as u8,
                                    6 => ram[i] = val as i8 as u8,
                                    5 => ram[i..i + 2].copy_from_slice(&(val as u16).to_be_bytes()),
                                    _ => ram[i..i + 2].copy_from_slice(&(val as i16).to_be_bytes()),
                                }
                            }
                        }
                        if load && single {
                            self.fpr[d][1] = 1f64.to_bits();
                        }
                    } else if load {
                        let read = |i: usize| {
                            (f32::from_be_bytes(ram[i..i + 4].try_into().unwrap()) as f64).to_bits()
                        };
                        self.fpr[d] =
                            [read(at), if single { 1f64.to_bits() } else { read(at + 4) }];
                    } else {
                        let bytes = self.fpr[d].map(|v| (f64::from_bits(v) as f32).to_be_bytes());
                        ram[at..at + 4].copy_from_slice(&bytes[0]);
                        if !single {
                            ram[at + 4..at + 8].copy_from_slice(&bytes[1]);
                        }
                    }
                    if op & 1 != 0 {
                        self.gpr[a] = addr;
                    }
                }
                48..=55 if !BOOT && self.msr & 0x2000 != 0 => {
                    let addr = base.wrapping_add(imm);
                    let at = (addr & 0x3fff_ffff) as usize;
                    if at + 8 > ram.len() || addr >> 30 == 1 {
                        break;
                    }
                    match op & !1 {
                        48 => {
                            let v = f32::from_be_bytes(ram[at..at + 4].try_into().unwrap());
                            self.fpr[d] = [(v as f64).to_bits(); 2];
                        }
                        50 => {
                            self.fpr[d][0] = u64::from_be_bytes(ram[at..at + 8].try_into().unwrap())
                        }
                        52 => ram[at..at + 4].copy_from_slice(
                            &(f64::from_bits(self.fpr[d][0]) as f32).to_be_bytes(),
                        ),
                        _ => ram[at..at + 8].copy_from_slice(&self.fpr[d][0].to_be_bytes()),
                    }
                    if op & 1 != 0 {
                        self.gpr[a] = addr;
                    }
                }
                59 | 63 if !BOOT && self.msr & 0x2000 != 0 && !Self::illegal_fp(w) => {
                    if !self.float(w) {
                        break;
                    }
                }
                4 if !BOOT
                    && self.msr & 0x2000 != 0
                    && self.facilities_enabled(w)
                    && !Self::illegal_fp(w)
                    && w >> 1 & 1023 != 1014
                    && !matches!(w >> 1 & 63, 6 | 7 | 38 | 39) =>
                {
                    if w & 1 != 0 || !self.pair_arithmetic(w, d, a, b) {
                        if !self.float(w) {
                            break;
                        }
                    }
                }
                32..=45 => {
                    if op == 32 || op == 34 {
                        if p + 12 <= ram.len()
                            && ram[p + 10..p + 12] == [255, 248]
                            && ram[p + 8] >> 2 == 16
                        {
                            break;
                        }
                    }
                    let addr = base.wrapping_add(imm);
                    let at = (addr & 0x3fff_ffff) as usize;
                    if at + 4 > ram.len() || addr >> 30 == 1 {
                        break;
                    }
                    match op & !1 {
                        32 => self.gpr[d] = u32::from_be_bytes(ram[at..at + 4].try_into().unwrap()),
                        34 => self.gpr[d] = ram[at] as u32,
                        36 => ram[at..at + 4].copy_from_slice(&self.gpr[d].to_be_bytes()),
                        38 => ram[at] = self.gpr[d] as u8,
                        40 => {
                            self.gpr[d] =
                                u16::from_be_bytes(ram[at..at + 2].try_into().unwrap()) as u32
                        }
                        42 => {
                            self.gpr[d] =
                                i16::from_be_bytes(ram[at..at + 2].try_into().unwrap()) as u32
                        }
                        _ => ram[at..at + 2].copy_from_slice(&(self.gpr[d] as u16).to_be_bytes()),
                    }
                    if op & 1 != 0 {
                        self.gpr[a] = addr;
                    }
                }
                _ => break,
            }
            n += 1;
            pc = dest;
            if !BOOT && op == 16 && dest < next && budget - n >= 13 && self.trace.enabled {
                let (done, out) = self.trace_branch(ram, dest, budget - n, w);
                n += done;
                pc = out;
            }
        }
        self.pc = pc;
        n
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl Cpu {
    // The built-in IPL polls the time base until the next 60 Hz tick.
    // Only collapse whole iterations whose comparisons stay invariant.
    // Leave the last iteration to update all registers and CR normally.
    pub(crate) fn ipl_wait(&self, ram: &[u8], now: u64, end: u64) -> u64 {
        const LOOP: [u32; 8] = [
            0x7c8c42a6, 0x7c992050, 0x7c04b040, 0x41c100e8, 0x7ca4d816, 0x54be7c7e, 0x7c1e1840,
            0x4182ffe4,
        ];
        if self.pc != 0xc1601824
            || end - now < 16
            || self.gpr[27] != 0x31b5d43b
            || LOOP
                .iter()
                .enumerate()
                .any(|(i, w)| ram[0x1601824 + i * 4..0x1601828 + i * 4] != w.to_be_bytes())
        {
            return 0;
        }
        let elapsed =
            |cycle| (self.tb_base.wrapping_add(cycle / 12) as u32).wrapping_sub(self.gpr[25]);
        let first = elapsed(now);
        let last = elapsed(end - 1);
        let tick = |t: u32| (u64::from(t) * u64::from(self.gpr[27]) >> 49) as u32;
        if last >= first
            && last <= self.gpr[22]
            && tick(first) == self.gpr[3]
            && tick(last) == self.gpr[3]
        {
            ((end - now) / 8 - 1) * 8
        } else {
            0
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[derive(Default)]
pub(crate) struct Trace {
    pub enabled: bool,
    hits: [u16; 2],
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl Cpu {
    // Fuse the index calculation before a hot tree walk. All input
    // addresses must be ordinary RAM before committing any registers.
    #[inline(never)]
    fn tree_root(&mut self, ram: &[u8], p: usize) -> bool {
        const CODE: [u32; 14] = [
            0x810f0018, 0x8068000c, 0x8088002c, 0x7e272430, 0x7e652430, 0x80080034, 0x7ca60030,
            0x7e452430, 0x80080030, 0x7ca00030, 0x7cc00378, 0x7ce00378, 0x5405103a, 0x48000028,
        ];
        if p + 56 > ram.len()
            || !CODE
                .iter()
                .zip(ram[p..].chunks_exact(4))
                .all(|(w, b)| w.to_be_bytes() == b)
        {
            return false;
        }
        let load = |a: u32| -> Option<u32> {
            if a >> 30 == 1 {
                return None;
            }
            let i = (a & 0x3fff_ffff) as usize;
            Some(u32::from_be_bytes(ram.get(i..i + 4)?.try_into().ok()?))
        };
        let g = &mut self.gpr;
        let Some(root) = load(g[15].wrapping_add(24)) else {
            return false;
        };
        let [Some(base), Some(shift), Some(y), Some(z)] =
            [12, 44, 48, 52].map(|off| load(root.wrapping_add(off)))
        else {
            return false;
        };
        let [a, b, c] = [17, 18, 19].map(|i| g[i].checked_shr(shift & 63).unwrap_or(0));
        g[8] = root;
        g[3] = base;
        g[4] = shift;
        g[7] = a;
        g[6] = c.checked_shl(z & 63).unwrap_or(0);
        g[0] = a | g[6] | b.checked_shl(y & 63).unwrap_or(0);
        g[5] = g[0] << 2;
        true
    }

    #[inline(never)]
    fn trace_branch(&mut self, ram: &mut [u8], start: u32, budget: u64, branch: u32) -> (u64, u32) {
        let p = (start & 0x3fffffff) as usize;
        let addr = |a: u32| (a & 0x3fffffff) as usize;
        let valid = |a: u32| a >> 30 != 1 && addr(a) + 4 <= ram.len();
        if !valid(start) || p + 52 > ram.len() {
            return (0, start);
        }
        let word =
            |offset: usize| u32::from_be_bytes(ram[p + offset..p + offset + 4].try_into().unwrap());
        let mut n = 0;
        if branch == 0x4080ffd0 {
            if self.trace.hits[0] < 256 {
                self.trace.hits[0] += 1;
                return (0, start);
            }
            // Three variable shifts interleaved into the index of a child pointer.
            let shifts = [word(8), word(12), word(16)];
            let src = shifts.map(|w| (w >> 21 & 31) as usize);
            if src.iter().any(|&r| r <= 6)
                || word(0) != 0x7c602a14
                || word(4) != 0x3884ffff
                || shifts.map(|w| w & !0x03e00000) != [0x7c062430, 0x7c052430, 0x7c002430]
                || word(20) != 0x54000fbc
                || word(24) != 0x50a0177a
                || word(28) != 0x50c007fe
                || word(32) != 0x5405103a
                || word(36) != 0x7c601b78
                || word(40) != 0x7ca3282e
                || word(44) != 0x2c050000
                || word(48) != branch
            {
                return (0, start);
            }
            while budget - n >= 13 {
                let base = self.gpr[0].wrapping_add(self.gpr[5]);
                let count = self.gpr[4].wrapping_sub(1);
                let [x, z, y] = src.map(|r| self.gpr[r].checked_shr(count & 63).unwrap_or(0));
                let at = base.wrapping_add(((x & 1) << 2) | ((y & 1) << 3) | ((z & 1) << 4));
                if !valid(at) {
                    break;
                }
                let i = addr(at);
                let v = u32::from_be_bytes(ram[i..i + 4].try_into().unwrap());
                self.gpr[0] = base;
                self.gpr[3] = base;
                self.gpr[4] = count;
                self.gpr[5] = v;
                self.gpr[6] = x;
                self.compare(0, v, 0, true);
                n += 13;
                if (v as i32) < 0 {
                    // Compute distances to the leaf boundaries. Bail out
                    // before a store aliasing the instruction stream.
                    const LEAF: [u32; 13] = [
                        0x54a0007e, 0x7e030214, 0x38000001, 0x7c032030, 0x38a3ffff, 0x7e202838,
                        0x7c001850, 0x900108b4, 0x7e402838, 0x7c801850, 0x7e602838, 0x7c001850,
                        0x7c007000,
                    ];
                    let out = self.gpr[1].wrapping_add(0x8b4);
                    let j = addr(out);
                    if budget - n >= 13
                        && p + 104 <= ram.len()
                        && valid(out)
                        && (j + 4 <= p || j >= p + 104)
                        && LEAF
                            .iter()
                            .zip(ram[p + 52..].chunks_exact(4))
                            .all(|(w, b)| w.to_be_bytes() == b)
                    {
                        let size = 1u32.checked_shl(count & 63).unwrap_or(0);
                        let mask = size.wrapping_sub(1);
                        let [a, b, c] = [17, 18, 19].map(|r| size.wrapping_sub(self.gpr[r] & mask));
                        self.gpr[16] = base.wrapping_add(v & 0x7fffffff);
                        self.gpr[3] = size;
                        self.gpr[5] = mask;
                        self.gpr[4] = b;
                        self.gpr[0] = c;
                        ram[j..j + 4].copy_from_slice(&a.to_be_bytes());
                        self.compare(0, c, self.gpr[14], true);
                        return (n + 13, start + 104);
                    }
                    return (n, start + 52);
                }
            }
        } else if branch & 0xffff8003 == 0x40828000 {
            let span = -(branch as i16 as i32) as usize;
            if span < 48 || p + span + 4 > ram.len() {
                return (0, start);
            }
            if self.trace.hits[1] < 256 {
                self.trace.hits[1] += 1;
                return (0, start);
            }
            // A halfword stream with a previously-seen bit test. Only follow
            // the taken path. Yield to normal dispatch for new entries.
            let ptr = (word(4) >> 16 & 31) as usize;
            if ptr < 6
                || word(0) != 0x38600001
                || word(4) & !0x1f0000 != 0xa0800000
                || word(8) != 0x548006fe
                || word(12) != 0x7c650030
                || word(16) != 0x7c802e70
                || word(20) != 0x5404103a
                || word(24) >> 16 != 0x3861
                || word(28) != 0x7c63202e
                || word(32) != 0x7c602839
                || word(36) != 0x40820000 | ((span - 44) as u32)
                || word(span - 8) != 0xa4000002 | (ptr as u32) << 16
                || word(span - 4) != 0x28000000
                || word(span) != branch
            {
                return (0, start);
            }
            let table = self.gpr[1].wrapping_add_signed(word(24) as i16 as i32);
            while budget - n >= 13 {
                let a = self.gpr[ptr];
                if !valid(a) {
                    break;
                }
                let i = addr(a);
                let index = u16::from_be_bytes([ram[i], ram[i + 1]]) as u32;
                let offset = (index >> 5) * 4;
                let at = table.wrapping_add(offset);
                if !valid(at) {
                    break;
                }
                let j = addr(at);
                let bits = u32::from_be_bytes(ram[j..j + 4].try_into().unwrap());
                let mask = 1u32 << (index & 31);
                if mask & bits == 0 {
                    break;
                }
                let next = u16::from_be_bytes([ram[i + 2], ram[i + 3]]) as u32;
                self.gpr[ptr] = a.wrapping_add(2);
                self.gpr[0] = next;
                self.gpr[3] = bits;
                self.gpr[4] = offset;
                self.gpr[5] = mask;
                self.carry(false);
                self.compare(0, next, 0, false);
                n += 13;
                if next == 0 {
                    return (n, start + span as u32 + 4);
                }
            }
        }
        (n, start)
    }
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
#[test]
fn hot_loops_respect_deadlines_and_revalidate_code() {
    let mut ram = vec![0u8; 1024];
    let words: [u32; 13] = [
        0x7c602a14, 0x3884ffff, 0x7e262430, 0x7e652430, 0x7e402430, 0x54000fbc, 0x50a0177a,
        0x50c007fe, 0x5405103a, 0x7c601b78, 0x7ca3282e, 0x2c050000, 0x4080ffd0,
    ];
    for (i, w) in words.iter().enumerate() {
        ram[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
    }
    for budget in 0..55 {
        let mut a = Cpu::new();
        let mut b = Cpu::new();
        for cpu in [&mut a, &mut b] {
            cpu.gpr[0] = 512;
            cpu.gpr[4] = 3;
            cpu.gpr[17] = 3;
            cpu.gpr[18] = 5;
            cpu.gpr[19] = 6;
        }
        b.trace.enabled = true;
        b.trace.hits[0] = 256;
        assert_eq!(
            a.fast_slice::<false>(&mut ram, budget, [None; 2]),
            b.fast_slice::<false>(&mut ram, budget, [None; 2])
        );
        assert_eq!((a.pc, a.gpr, a.cr, a.xer), (b.pc, b.gpr, b.cr, b.xer));
    }
    let mut b = Cpu::new();
    b.trace.hits[0] = 256;
    b.gpr[0] = 512;
    assert_eq!(b.trace_branch(&mut ram, 0, 13, words[12]), (13, 0));
    ram[0] ^= 1;
    assert_eq!(b.trace_branch(&mut ram, 0, 13, words[12]), (0, 0));
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
#[test]
fn bitmap_trace_exits_on_unseen_and_last_entries() {
    let code: [u32; 13] = [
        0x38600001, 0xa0900000, 0x548006fe, 0x7c650030, 0x7c802e70, 0x5404103a, 0x38610000,
        0x7c63202e, 0x7c602839, 0x40820004, 0xa4100002, 0x28000000, 0x4082ffd0,
    ];
    let mut ram = vec![0u8; 1024];
    for (i, w) in code.iter().enumerate() {
        ram[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
    }
    ram[256..262].copy_from_slice(&[0, 1, 0, 33, 0, 0]);
    for bits in [0u8, 2] {
        ram[519] = bits;
        let mut a = Cpu::new();
        let mut b = Cpu::new();
        for cpu in [&mut a, &mut b] {
            cpu.gpr[1] = 512;
            cpu.gpr[16] = 258;
            cpu.xer = CA;
        }
        b.trace.hits[1] = 256;
        let (n, pc) = b.trace_branch(&mut ram, 0, 13, code[12]);
        assert_eq!(n, if bits == 0 { 0 } else { 13 });
        assert_eq!(a.fast_slice::<false>(&mut ram, n, [None; 2]), n);
        assert_eq!((a.pc, a.gpr, a.cr, a.xer), (pc, b.gpr, b.cr, b.xer));
    }
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
#[test]
fn paired_fast_path_matches_full_float() {
    let mut cpu = Cpu::new();
    cpu.fpr[1] = [(-0.25f64).to_bits(), (3.125f64).to_bits()];
    cpu.fpr[2] = [0.0f64.to_bits(), (-23.5f64).to_bits()];
    cpu.fpr[3] = [1.1f64.to_bits(), (-0.0f64).to_bits()];
    for x in 0..1024 {
        let w = 4 << 26 | 1 << 16 | 2 << 11 | x << 1;
        let original = cpu.fpr[0];
        if cpu.pair_arithmetic(w, 0, 1, 2) {
            let v = cpu.fpr[0];
            cpu.fpr[0] = original;
            assert!(cpu.float(w));
            assert_eq!(cpu.fpr[0], v, "{w:08x}");
        }
    }
}
