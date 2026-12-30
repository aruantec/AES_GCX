//! Random synthetic programs executed by translated code and by the interpreter.
use super::super::memory::{BUCKET, MEM1, OVERLAY, SHARED};
use super::*;
use crate::cpu::RESERVED;

const CODE: u32 = 0x0200_0000;
const DATA: u32 = 0x1100_0000;
const FLOATS: u32 = 0x1200_0000;
const WINDOW: u32 = 0x1_0000;
const AROUND: u32 = 0x8000;

pub(crate) struct Rng(pub u64);
impl Rng {
    pub(crate) fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
    }
    pub(crate) fn below(&mut self, n: u32) -> u32 {
        (u64::from(self.next()) * u64::from(n) >> 32) as u32
    }
    pub(crate) fn one(&mut self, list: &[u32]) -> u32 {
        list[self.below(list.len() as u32) as usize]
    }
    pub(crate) fn chance(&mut self, percent: u32) -> bool {
        self.below(100) < percent
    }
    pub(crate) fn int(&mut self) -> u32 {
        match self.below(8) {
            0 => self.one(&[0, 1, 2, u32::MAX, 1 << 31, i32::MAX as u32, 31, 32, 63]),
            1 => self.below(64),
            2 => self.below(65536),
            3 => (self.below(65536) as i32 - 32768) as u32,
            _ => self.next(),
        }
    }
    pub(crate) fn double(&mut self) -> u64 {
        match self.below(12) {
            0 => [
                0,
                1 << 63,
                f64::INFINITY.to_bits(),
                f64::NEG_INFINITY.to_bits(),
                f64::NAN.to_bits(),
                0x7ff0_0000_0000_1000,
                1,
                f64::MAX.to_bits(),
                0x380f_ffff_ffff_ffff,
                0x47ef_ffff_f000_0000,
                0xc1e0_0000_0000_0000,
                0x41df_ffff_ffc0_0000,
            ][self.below(12) as usize],
            1 => u64::from(self.next()) << 32 | u64::from(self.next()),
            2..=5 => ((self.below(4096) as f64 - 2048.) / 16.).to_bits(),
            6 | 7 => {
                ((self.next() as i32 as f64) * 2f64.powi(self.below(40) as i32 - 30)).to_bits()
            }
            _ => (f32::from_bits(self.single()) as f64).to_bits(),
        }
    }
    pub(crate) fn single(&mut self) -> u32 {
        match self.below(10) {
            0 => self.one(&[
                0,
                1 << 31,
                0x7f80_0000,
                0xff80_0000,
                0x7fc0_0000,
                0x7f80_0001,
                0xffa0_0000,
                1,
                0x007f_ffff,
                0x7f7f_ffff,
                0x3f80_0001,
            ]),
            1 => self.next(),
            2..=5 => ((self.below(4096) as f32 - 2048.) / 16.).to_bits(),
            _ => ((self.next() as i32 as f32) * 2f32.powi(self.below(40) as i32 - 30)).to_bits(),
        }
    }
}

fn form(op: u32, d: u32, a: u32, low: u32) -> u32 {
    op << 26 | d << 21 | a << 16 | low & 0xffff
}
fn xform(op: u32, d: u32, a: u32, b: u32, x: u32, rc: u32) -> u32 {
    op << 26 | d << 21 | a << 16 | b << 11 | x << 1 | rc
}

/// Integer registers 20 to 23 are addresses, 24 to 26 small offsets.
pub(crate) struct Maker {
    pub r: Rng,
    pub len: u32,
    pub floats: bool,
    pub wild: bool,
    /// Uses all registers.
    pub wide: bool,
}
impl Maker {
    fn reg(&mut self) -> u32 {
        if self.wide {
            let n = self.r.below(25);
            return if n < 20 { n } else { n + 7 };
        }
        let list = [
            0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 28, 31,
        ];
        let n = if self.r.chance(50) { 7 } else { list.len() };
        self.r.one(&list[..n])
    }
    fn base(&mut self) -> u32 {
        if self.wild && self.r.chance(2) {
            return self.r.below(32);
        }
        20 + self.r.below(3)
    }
    fn index(&mut self) -> u32 {
        24 + self.r.below(3)
    }
    fn fr(&mut self) -> u32 {
        if self.wide {
            return self.r.below(32);
        }
        let n = if self.r.chance(60) { 6 } else { 32 };
        self.r.below(n)
    }
    fn target(&mut self, at: u32) -> u32 {
        let to = if self.r.chance(40) {
            at + 1 + self.r.below(12)
        } else if self.r.chance(50) {
            at.saturating_sub(self.r.below(20))
        } else {
            self.r.below(self.len)
        };
        (to.min(self.len - 1).wrapping_sub(at)).wrapping_mul(4)
    }
    pub(crate) fn instruction(&mut self, at: u32) -> u32 {
        let kind = self.r.below(100);
        match kind {
            0..=8 => self.branch(at),
            9..=11 => {
                // New addresses and offsets.
                let g = 20 + self.r.below(7);
                if g < 24 {
                    form(15, g, 0, if g == 22 { FLOATS >> 16 } else { DATA >> 16 })
                } else {
                    let v = self.r.below(0x4000) as i32 - 0x1000;
                    form(14, g, 0, v as u32)
                }
            }
            12..=13 => {
                let (d, a) = (20 + self.r.below(2), 20 + self.r.below(2));
                let v = self.r.below(0x100) as i32 - 0x40;
                form(14, d, a, v as u32)
            }
            14..=30 => self.memory(),
            31..=60 if self.floats => self.float(),
            31..=40 => self.memory(),
            41..=60 => self.compare(),
            61..=68 => self.compare(),
            _ => self.integer(),
        }
    }
    fn branch(&mut self, at: u32) -> u32 {
        let bit = self.r.one(&[0, 1, 2, 2, 3, 4, 5, 6, 26, 28]);
        let link = u32::from(self.r.chance(10));
        match self.r.below(12) {
            0 => 18 << 26 | self.target(at) & 0x3ff_fffc | u32::from(self.r.chance(70)),
            1..=2 => form(16, 16 | self.r.below(2) << 1, 0, self.target(at) & 0xfffc),
            3 => {
                let bo = self.r.one(&[4, 12, 0, 2, 8, 10]);
                form(16, bo, bit, self.target(at) & 0xfffc | link)
            }
            4 => xform(19, 20, 0, 0, 16, u32::from(self.r.chance(5))),
            5 => xform(19, self.r.one(&[4, 12]), bit, 0, 16, 0),
            6 if self.r.chance(20) => xform(19, 20, 0, 0, 528, link),
            _ => form(16, self.r.one(&[4, 12]), bit, self.target(at) & 0xfffc),
        }
    }
    fn compare(&mut self) -> u32 {
        let f = self.r.one(&[0, 0, 0, 1, 6, 7]) << 2;
        let (a, b) = (self.reg(), self.reg());
        match self.r.below(10) {
            0..=2 => form(11, f, a, self.r.int()),
            3 => form(10, f, a, self.r.int()),
            4 => xform(31, f, a, b, 0, 0),
            5 => xform(31, f, a, b, 32, 0),
            6 => {
                let bits = [0, 1, 2, 3, 4, 5, 6, 26, 30, 31];
                let (d, a, b) = (self.r.one(&bits), self.r.one(&bits), self.r.one(&bits));
                let b = if self.r.chance(30) { a } else { b };
                xform(
                    19,
                    d,
                    a,
                    b,
                    self.r.one(&[33, 129, 193, 225, 257, 289, 417, 449]),
                    0,
                )
            }
            7 => xform(19, f, self.r.one(&[0, 4, 24]), 0, 0, 0),
            8 => xform(31, self.reg(), 0, 0, 19, 0),
            _ => {
                let m = self.r.one(&[255, 128, 1, 0x82, 0x20]);
                31 << 26 | self.reg() << 21 | m << 12 | 144 << 1
            }
        }
    }
    fn integer(&mut self) -> u32 {
        let (d, a, b) = (self.reg(), self.reg(), self.reg());
        let rc = u32::from(self.r.chance(15));
        match self.r.below(20) {
            0..=2 => form(self.r.one(&[14, 14, 15, 7]), d, a, self.r.int()),
            3 => form(self.r.one(&[8, 12, 13]), d, a, self.r.int()),
            4..=5 => form(24 + self.r.below(6), d, a, self.r.int()),
            6..=8 => {
                let (sh, mb, me) = (self.r.below(32), self.r.below(32), self.r.below(32));
                let (sh, mb, me) = match self.r.below(5) {
                    0 => (sh, 0, 31 - sh),
                    1 => (sh, (32 - sh) & 31, 31),
                    2 => (0, 24 - self.r.below(2) * 8, 31),
                    _ => (sh, mb, me),
                };
                let op = self.r.one(&[20, 21, 21, 23]);
                let by = if op == 23 { b } else { sh };
                op << 26 | d << 21 | a << 16 | by << 11 | mb << 6 | me << 1 | rc
            }
            9..=11 => {
                let x = self.r.one(&[
                    24, 26, 28, 60, 124, 284, 316, 412, 444, 476, 536, 792, 922, 954,
                ]);
                let b = if self.r.chance(25) { d } else { b };
                xform(31, d, a, b, x, rc)
            }
            12 => xform(31, d, a, self.r.below(32), 824, rc),
            13..=16 => {
                let x = self.r.one(&[
                    8, 10, 40, 104, 136, 138, 200, 202, 232, 234, 235, 266, 459, 491, 11, 75, 266,
                    40,
                ]);
                let x = if self.r.chance(3) && !matches!(x, 11 | 75) {
                    x | 512
                } else {
                    x
                };
                xform(31, d, a, b, x, rc)
            }
            17 => {
                let spr = self.r.one(&[8, 9, 9, 1, 268, 269, 912, 1008]);
                let x = if spr != 8 && spr < 16 && self.r.chance(50) {
                    467
                } else {
                    339
                };
                xform(31, d, spr & 31, spr >> 5, x, 0)
            }
            18 if self.wild => {
                // Quantization registers and addresses at the ends of the memory.
                let g = 20 + self.r.below(3);
                match self.r.below(3) {
                    0 => xform(31, d, 16 + self.r.below(8), 28, 467, 0),
                    1 => form(15, g, 0, self.r.one(&[0, 1, 0x4fff, 0x5000, 0x8000])),
                    _ => form(14, g, g, self.r.one(&[0x7fff, 0x7ffc, 0x8000, 0xfff8])),
                }
            }
            18 => xform(
                31,
                0,
                20,
                0,
                self.r.one(&[54, 86, 246, 278, 470, 598, 982]),
                0,
            ),
            _ => xform(31, d, a, b, self.r.one(&[266, 444]), rc),
        }
    }
    fn memory(&mut self) -> u32 {
        let d = self.reg();
        let a = self.base();
        let small = self.r.below(0x100) as i32 - 0x40;
        let disp = if self.r.chance(80) {
            small
        } else {
            self.r.below(0x4000) as i32 - 0x1000
        } as u32;
        match self.r.below(20) {
            0..=7 => form(self.r.one(&[32, 34, 36, 38, 40, 42, 44]), d, a, disp),
            8..=9 => form(
                self.r.one(&[33, 35, 37, 39, 41, 43, 45]),
                d,
                a,
                small as u32,
            ),
            10..=12 => {
                let x = self
                    .r
                    .one(&[23, 87, 151, 215, 279, 343, 407, 534, 790, 662, 918, 20, 150]);
                let a = if self.r.chance(5) { 0 } else { a };
                xform(31, d, a, self.index(), x, u32::from(x == 150))
            }
            13 => xform(
                31,
                d,
                a,
                self.index(),
                self.r.one(&[55, 119, 183, 247, 311, 375, 439]),
                0,
            ),
            14 => form(self.r.one(&[46, 47]), 27 + self.r.below(5), a, disp),
            15 => xform(31, 0, a, self.index(), 1014, 0),
            16 => xform(
                31,
                5 + self.r.below(3),
                a,
                1 + self.r.below(12),
                self.r.one(&[597, 725]),
                0,
            ),
            17 => {
                // The same place again.
                xform(31, d, 20, 24, self.r.one(&[20, 150]), 0) | 1
            }
            _ => form(
                self.r.one(&[32, 36]),
                self.reg(),
                20,
                (self.r.below(8) * 4) as u32,
            ),
        }
    }
    fn float(&mut self) -> u32 {
        let (d, a, b, c) = (self.fr(), self.fr(), self.fr(), self.fr());
        let small = self.r.below(0x100) as i32 - 0x40;
        let small = if self.r.chance(80) { small & !3 } else { small };
        let base = self.base();
        let arith = |op: u32, x: u32| op << 26 | d << 21 | a << 16 | b << 11 | c << 6 | x << 1;
        match self.r.below(32) {
            0..=5 => form(self.r.one(&[48, 50, 52, 54, 48, 52]), d, base, small as u32),
            6 => form(self.r.one(&[49, 51, 53, 55]), d, base, small as u32),
            7 => xform(
                31,
                d,
                base,
                self.index(),
                self.r.one(&[535, 599, 663, 727, 567, 631, 695, 759]),
                0,
            ),
            8..=10 => {
                let g = self.r.below(8);
                let one = u32::from(self.r.chance(30));
                let op = self.r.one(&[56, 60, 56, 60, 57, 61]);
                op << 26 | d << 21 | base << 16 | one << 15 | g << 12 | small as u32 & 0xfff
            }
            11 => {
                let x = self.r.one(&[6, 7, 38, 39]);
                let (g, one) = (self.r.below(8), u32::from(self.r.chance(30)));
                4 << 26 | d << 21 | base << 16 | self.index() << 11 | one << 10 | g << 7 | x << 1
            }
            12..=16 => {
                let x = self.r.one(&[18, 20, 21, 24, 25, 28, 29, 30, 31, 21, 25]);
                arith(59, x)
            }
            17..=18 => arith(63, self.r.one(&[18, 20, 21, 23, 25, 26, 28, 29, 30, 31])),
            19..=20 => xform(
                63,
                d,
                a,
                b,
                self.r.one(&[12, 40, 72, 136, 264, 72, 15, 15, 14]),
                0,
            ),
            21..=25 => {
                let x = self.r.one(&[
                    10, 11, 12, 13, 14, 15, 18, 20, 21, 23, 24, 25, 26, 28, 29, 30, 31,
                ]);
                arith(4, x)
            }
            26 => xform(4, d, 0, b, self.r.one(&[40, 72, 136, 264]), 0),
            27..=28 => xform(4, d, a, b, self.r.one(&[528, 560, 592, 624]), 0),
            29 => xform(63, self.r.one(&[0, 4, 24]), a, b, self.r.one(&[0, 32]), 0),
            30 => xform(
                4,
                self.r.one(&[0, 4, 24]),
                a,
                b,
                self.r.one(&[0, 32, 64, 96]),
                0,
            ),
            _ => match self.r.below(5) {
                0 => xform(63, d, 0, 0, 583, 0),
                1 => xform(63, self.r.below(32), 0, 0, self.r.one(&[38, 70]), 0),
                2 => arith(59, 21) | 1,
                3 => xform(63, 0, 4, 0, 64, 0),
                _ => xform(31, d, base, self.index(), 983, 0),
            },
        }
    }
}

struct Machine {
    cpu: Box<Cpu>,
    mem: Memory,
}
fn start(r: &mut Rng) -> Box<Cpu> {
    let mut cpu = Box::new(Cpu::new());
    for g in 0..32 {
        cpu.gpr[g] = r.int();
    }
    for g in 20..24 {
        cpu.gpr[g] = if g == 22 { FLOATS } else { DATA } + 0x4000;
        cpu.gpr[g + 4] = r.below(0x4000) & !3;
    }
    for f in 0..32 {
        for l in 0..2 {
            cpu.fpr[f][l] = r.double();
        }
    }
    cpu.cr = r.next();
    cpu.xer = r.next() & 0x6000_0000 | u32::from(r.chance(5)) << 31;
    cpu.lr = CODE + r.below(16) * 4;
    cpu.ctr = if r.chance(80) {
        r.below(20)
    } else {
        CODE + r.below(16) * 4
    };
    for g in 0..8 {
        let ty = [0, 4, 5, 6, 7];
        let (load, store) = (r.one(&ty), r.one(&ty));
        cpu.spr[912 + g] = if g == 0 {
            0
        } else {
            load << 16 | store | r.below(64) << 24 | r.below(64) << 8
        };
    }
    cpu.pc = CODE;
    cpu
}
fn duplicate(cpu: &Cpu) -> Box<Cpu> {
    let bytes = bincode::serialize(cpu).unwrap();
    Box::new(bincode::deserialize(&bytes).unwrap())
}
/// The reference.
fn interpret(m: &mut Machine, end: u64) {
    while m.mem.cycles < end && m.mem.fault.is_none() {
        let pc = m.cpu.pc;
        if pc & 3 != 0 || !(CODE..CODE + 0x10000).contains(&pc) {
            return;
        }
        let w = crate::wiiu::user_form(m.mem.word(pc));
        if w >> 26 == 0 {
            return;
        }
        if !m.cpu.execute(w, &mut m.mem) {
            m.cpu.pc = pc;
            return;
        }
        m.mem.cycles += 1;
    }
}
fn reserved(cpu: &Cpu) -> [u32; 2] {
    // SAFETY: only reads the field, whose second part counts if the first is 1.
    unsafe {
        let p = (cpu as *const Cpu).cast::<u8>().add(RESERVED).cast::<u32>();
        if p.read() == 1 {
            [1, p.add(1).read()]
        } else {
            [0; 2]
        }
    }
}
/// What differs.
fn compare(a: &mut Machine, b: &mut Machine, places: [u32; 2]) -> Option<String> {
    let (p, q) = (&a.cpu, &b.cpu);
    let list = [
        ("pc", p.pc, q.pc),
        ("lr", p.lr, q.lr),
        ("ctr", p.ctr, q.ctr),
        ("cr", p.cr, q.cr),
        ("xer", p.xer, q.xer),
        ("fpscr", p.fpscr, q.fpscr),
        ("msr", p.msr, q.msr),
        ("reserved", reserved(p)[0], reserved(q)[0]),
        ("reserved address", reserved(p)[1], reserved(q)[1]),
        ("cycles", a.mem.cycles as u32, b.mem.cycles as u32),
        ("fault", a.mem.fault.unwrap_or(1), b.mem.fault.unwrap_or(1)),
    ];
    for (name, x, y) in list {
        if x != y {
            return Some(format!("{name}: {x:08x} is not {y:08x}"));
        }
    }
    for g in 0..32 {
        if p.gpr[g] != q.gpr[g] {
            return Some(format!("r{g}: {:08x} is not {:08x}", p.gpr[g], q.gpr[g]));
        }
    }
    for f in 0..32 {
        for l in 0..2 {
            if p.fpr[f][l] != q.fpr[f][l] {
                return Some(format!(
                    "f{f}.{l}: {:016x} is not {:016x}",
                    p.fpr[f][l], q.fpr[f][l]
                ));
            }
        }
    }
    for base in places {
        let base = base - AROUND;
        let len = (WINDOW + 2 * AROUND) as usize;
        let x = a.mem.view(base, len).unwrap();
        let y = b.mem.view(base, len).unwrap();
        if x == y {
            continue;
        }
        for at in (0..len).step_by(4) {
            let word = |m: &[u8], at: usize| u32::from_be_bytes(m[at..at + 4].try_into().unwrap());
            let (v, w) = (word(x, at), word(y, at));
            if v != w {
                return Some(format!("{:08x}: {v:08x} is not {w:08x}", base + at as u32));
            }
        }
    }
    None
}
struct Bench {
    a: Machine,
    b: Machine,
    jit: Jit,
    /// Contents of the data and quantization registers instead of random ones.
    given: Option<(Vec<u8>, [u32; 8])>,
    /// Where the data and the numbers are.
    places: [u32; 2],
}
impl Bench {
    fn new() -> Option<Self> {
        let machine = || Machine {
            cpu: Box::new(Cpu::new()),
            mem: Memory::new(),
        };
        Some(Self {
            a: machine(),
            b: machine(),
            jit: Jit::new(CODE + 0x10000)?,
            given: None,
            places: [DATA, FLOATS],
        })
    }
    /// With other places. If `whole`, translated code gets the main area at once and
    /// needs no table for it. The interpreter still takes it in parts.
    fn placed(places: [u32; 2], whole: bool) -> Option<Self> {
        let mut bench = Self::new()?;
        bench.places = places;
        for m in [&mut bench.a.mem, &mut bench.b.mem] {
            m.set_overlay(true).unwrap();
        }
        assert!(!whole || bench.b.mem.complete());
        Some(bench)
    }
    /// Executes a program both ways and returns what differs.
    fn check(&mut self, seed: u64, code: &[u32], cycles: u64, slices: bool) -> Option<String> {
        let mut r = Rng(seed ^ 0x1234_5678_9abc);
        r.next();
        let mut data = vec![0u8; WINDOW as usize];
        for w in data.chunks_exact_mut(4) {
            w.copy_from_slice(&r.next().to_be_bytes());
        }
        let mut floats = vec![0u8; WINDOW as usize];
        for w in floats.chunks_exact_mut(8) {
            if r.chance(30) {
                w.copy_from_slice(&r.double().to_be_bytes());
            } else {
                w[..4].copy_from_slice(&r.single().to_be_bytes());
                w[4..].copy_from_slice(&r.single().to_be_bytes());
            }
        }
        let mut cpu = start(&mut r);
        let places = self.places;
        for g in 20..24 {
            cpu.gpr[g] = places[usize::from(g == 22)] + 0x4000;
        }
        if let Some((given, gqr)) = &self.given {
            floats[..given.len()].copy_from_slice(given);
            cpu.spr[912..920].copy_from_slice(gqr);
        }
        let text = code.iter().map(|w| {
            // Programs load the usual places.
            let old = [DATA, FLOATS].iter().position(|p| *w & 0xffff == p >> 16);
            match old {
                Some(i) if w >> 26 == 15 && w >> 16 & 31 == 0 => w & !0xffff | places[i] >> 16,
                _ => *w,
            }
        });
        let text: Vec<u8> = text.flat_map(u32::to_be_bytes).collect();
        for m in [&mut self.a, &mut self.b] {
            m.cpu = duplicate(&cpu);
            m.mem.cycles = 1000;
            m.mem.fault = None;
            for (base, data) in [(places[0], &data), (places[1], &floats)] {
                m.mem.fill(base - AROUND, AROUND as usize, 0).unwrap();
                m.mem.put(base, data).unwrap();
                m.mem.fill(base + WINDOW, AROUND as usize, 0).unwrap();
            }
            m.mem.put(CODE, &text).unwrap();
        }
        self.jit.clear();
        self.jit.heat.fill(0);
        self.jit.bias.fill(0);
        self.jit.warm = r.one(&[0, 0, 1, 5]) as u8;
        let last = 1000 + cycles;
        let mut end = 1000;
        while end < last {
            end = if slices {
                (end + 1 + u64::from(r.below(if r.0 & 4 == 0 { 20 } else { 700 }))).min(last)
            } else {
                last
            };
            interpret(&mut self.a, end);
            self.jit
                .run(&mut self.b.cpu, &mut self.b.mem, end, r.0 & 1 != 0);
            if self.a.mem.cycles != end || self.a.mem.fault.is_some() {
                // A stop before the end.
                return compare(&mut self.b, &mut self.a, places);
            }
            if let Some(s) = compare(&mut self.b, &mut self.a, places) {
                return Some(s);
            }
        }
        None
    }
}
fn program(seed: u64, floats: bool) -> Vec<u32> {
    let mut r = Rng(seed);
    let len = 20 + r.below(100);
    let wild = r.chance(20);
    let mut m = Maker {
        r,
        len,
        floats,
        wild,
        wide: false,
    };
    let mut code: Vec<u32> = (0..len - 1).map(|at| m.instruction(at)).collect();
    code.push(18 << 26 | (len - 1).wrapping_mul(4).wrapping_neg() & 0x3ff_fffc);
    code
}
/// Forms that compilers seldom or never use.
fn odd(m: &mut Maker) -> u32 {
    let (d, a, b) = (m.reg(), m.reg(), m.reg());
    let (base, index) = (m.base(), m.index());
    let small = m.r.below(64) * 4;
    match m.r.below(26) {
        0 => xform(31, m.r.below(8) << 2, 0, 0, 512, 0),
        1 => xform(31, m.r.below(20), base, index, m.r.one(&[533, 661]), 0),
        2 => xform(63, m.r.below(32), 0, 0, 583, m.r.below(2)),
        3 => 63 << 26 | m.r.below(256) << 17 | m.r.below(32) << 11 | 711 << 1 | m.r.below(2),
        4 => xform(
            63,
            m.r.below(8) << 2,
            0,
            m.r.below(16) << 1,
            134,
            m.r.below(2),
        ),
        5 => xform(63, m.r.below(32), 0, 0, m.r.one(&[38, 70]), m.r.below(2)),
        6 => xform(63, m.r.below(32), 0, m.r.below(32), 14, m.r.below(2)),
        7 => 31 << 26 | d << 21 | m.r.below(256) << 12 | 144 << 1,
        8..=10 => {
            let x = m.r.one(&[33, 129, 193, 225, 257, 289, 417, 449]);
            let b = m.r.below(32);
            let a = if m.r.chance(25) { b } else { m.r.below(32) };
            xform(19, m.r.below(32), a, b, x, 0)
        }
        11 => xform(19, m.r.below(8) << 2, m.r.below(8) << 2, 0, 0, 0),
        12 => xform(31, d, 0, 0, 19, 0),
        13 => xform(31, d, m.r.below(8) + 16, 28, 339, 0),
        14 => xform(31, d, 1, 0, 467, 0),
        15 => xform(
            31,
            d,
            a,
            b,
            m.r.one(&[11, 75]) | m.r.below(2) << 9,
            m.r.below(2),
        ),
        // Update forms without a separate address register.
        16 => form(m.r.one(&[33, 35, 41, 43]), base, base, small),
        17 => xform(31, base, base, index, m.r.one(&[55, 119, 311, 375]), 0),
        18 => form(m.r.one(&[37, 39, 45]), base, base, small),
        19 => xform(31, base, base, index, m.r.one(&[183, 247, 439]), 0),
        20 => form(m.r.one(&[46, 47]), m.r.below(32), base, small),
        21 => xform(
            31,
            m.r.below(32),
            base,
            m.r.below(32),
            m.r.one(&[597, 725]),
            0,
        ),
        22 => xform(31, d, m.r.below(8) + 16, 28, 467, 0),
        23 => 20 << 26 | d << 21 | m.r.one(&[a, d]) << 16 | m.r.next() & 0xffff,
        24 => xform(31, d, a, b, m.r.one(&[24, 536, 792, 824]), m.r.below(2)),
        _ => xform(
            31,
            m.r.below(8) << 2 | m.r.below(4),
            a,
            b,
            m.r.one(&[0, 32]),
            m.r.below(2),
        ),
    }
}
/// Counted loops with ways out, calls and more values than the host has registers.
fn shaped(seed: u64, floats: bool) -> Vec<u32> {
    let mut r = Rng(seed);
    let len = 4 + r.below(if r.0 & 8 == 0 { 24 } else { 90 });
    let wide = r.chance(50);
    let (flips, odds) = (r.one(&[0, 0, 1, 4]), r.one(&[0, 5, 15]));
    let mut m = Maker {
        r,
        len,
        floats,
        wild: false,
        wide,
    };
    let count = m.r.below(60);
    let kind = m.r.below(3);
    let mut code = vec![form(14, 27, 0, count), xform(31, 27, 9, 0, 467, 0)];
    let straight = |m: &mut Maker, code: &mut Vec<u32>| {
        let mut w = if m.r.chance(odds) {
            odd(m)
        } else {
            match m.r.below(12) {
                0 => m.compare(),
                1..=3 => m.integer(),
                4..=5 => m.memory(),
                6 => form(m.r.one(&[14, 15]), m.reg(), 0, m.r.int()),
                _ if floats => m.float(),
                _ => m.integer(),
            }
        };
        let special = w >> 26 == 31 && w >> 1 & 1023 == 467 && w >> 11 & 1023 == 9 << 5;
        if special && m.r.chance(90) {
            w = 24 << 26;
        }
        if m.r.chance(flips) {
            w ^= 1 << m.r.below(32);
        }
        code.push(w);
    };
    // Functions first, behind a jump.
    let mut functions = Vec::new();
    if m.r.chance(50) {
        let skip = code.len();
        code.push(0);
        for _ in 0..1 + m.r.below(3) {
            functions.push(code.len() as u32);
            for _ in 0..m.r.below(8) {
                straight(&mut m, &mut code);
                if m.r.chance(10) {
                    let bit = m.r.below(32);
                    code.push(xform(19, m.r.one(&[4, 12]), bit, 0, 16, 0));
                }
            }
            code.push(xform(19, 20, 0, 0, 16, 0));
        }
        code[skip] = 18 << 26 | (code.len() - skip) as u32 * 4;
    }
    let top = code.len() as i32;
    for _ in 0..len {
        straight(&mut m, &mut code);
        let at = code.len() as i32;
        match m.r.below(30) {
            0..=1 => {
                let (bo, bit) = (m.r.one(&[4, 12]), m.r.below(32));
                let to = at + 1 + m.r.below(4) as i32;
                code.push(jump(bo, bit, at, to));
            }
            2 if !functions.is_empty() => {
                let to = m.r.one(&functions) as i32;
                code.push(18 << 26 | ((to - at) * 4) as u32 & 0x3ff_fffc | 1);
            }
            3 if !functions.is_empty() => {
                let to = m.r.one(&functions) as i32;
                let (bo, bit) = (m.r.one(&[4, 12]), m.r.below(32));
                code.push(jump(bo, bit, at, to) | 1);
            }
            _ => {}
        }
    }
    match kind {
        0 | 1 => code.push(jump(16, 0, code.len() as i32, top)),
        _ => {
            code.push(form(13, 27, 27, u32::MAX));
            code.push(jump(4, 2, code.len() as i32, top));
        }
    }
    // Places for jumps over the end.
    code.extend([24 << 26; 4]);
    for g in 20..23 {
        let at = if g == 22 { FLOATS } else { DATA };
        code.push(form(15, g, 0, at >> 16));
        code.push(form(24, g, g, 0x4000));
    }
    for g in 24..27 {
        code.push(form(14, g, 0, m.r.below(0x1000) * 4));
    }
    code.push(18 << 26 | (code.len() as u32 * 4).wrapping_neg() & 0x3ff_fffc);
    code
}
fn campaign(first: u64, count: u64, floats: bool) {
    campaign_of(first, count, floats, program)
}
fn campaign_of(first: u64, count: u64, floats: bool, program: fn(u64, bool) -> Vec<u32>) {
    // The usual places, then others, whose ends are within reach of the programs.
    let places = [
        ([DATA, FLOATS], false),
        ([DATA, FLOATS], true),
        ([MEM1.0 + AROUND, OVERLAY.end() - WINDOW - AROUND], true),
        ([BUCKET.end() - WINDOW - AROUND, MEM1.0 + 0xf_0000], false),
    ];
    for (i, (place, whole)) in (0..).zip(places) {
        let Some(mut bench) = Bench::placed(place, whole) else {
            return;
        };
        let seeds = (first..first + count).filter(|seed| seed % 4 == i);
        campaign_at(&mut bench, seeds, floats, program);
        let Stats {
            executed,
            interpreted,
            ..
        } = bench.jit.stats;
        eprintln!("{executed} cycles, {interpreted} by the interpreter");
        assert!(interpreted * 2 < executed);
    }
}
fn campaign_at(
    bench: &mut Bench,
    seeds: impl Iterator<Item = u64>,
    floats: bool,
    program: fn(u64, bool) -> Vec<u32>,
) {
    for seed in seeds {
        let seed = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut code = program(seed, floats);
        let slices = seed >> 8 & 1 != 0;
        let Some(mut error) = bench.check(seed, &code, 3000, slices) else {
            continue;
        };
        // Leaves out everything that is not needed for the difference.
        loop {
            let mut smaller = false;
            for i in 0..code.len() - 1 {
                let old = std::mem::replace(&mut code[i], 24 << 26);
                if old == 24 << 26 {
                    continue;
                }
                if let Some(e) = bench.check(seed, &code, 3000, slices) {
                    error = e;
                    smaller = true;
                } else {
                    code[i] = old;
                }
            }
            if !smaller {
                break;
            }
        }
        for (i, w) in code.iter().enumerate() {
            if *w != 24 << 26 {
                eprintln!(
                    "{i:3} {:08x}: {w:08x} op {} d {} a {} b {} c {} x {} {}",
                    CODE + i as u32 * 4,
                    w >> 26,
                    w >> 21 & 31,
                    w >> 16 & 31,
                    w >> 11 & 31,
                    w >> 6 & 31,
                    w >> 1 & 1023,
                    w & 1
                );
            }
        }
        // The state a few instructions before the first difference.
        let last = (1..3000)
            .find(|&n| bench.check(seed, &code, n, false).is_some())
            .unwrap_or(3000);
        for n in last.saturating_sub(3)..=last {
            let e = bench.check(seed, &code, n, false);
            let c = &bench.a.cpu;
            eprintln!(
                "{n} cycles, next {:08x}, {e:?}, {:?}",
                c.pc, bench.jit.stats.reasons
            );
            eprintln!("  {:x?}", c.gpr);
            if floats {
                eprintln!("  {:?}", c.fpr.map(|f| f.map(f64::from_bits)));
            }
        }
        if let Some(path) = std::env::var_os("GCX_JIT_DUMP") {
            // The host code, for a disassembler.
            // SAFETY: written before.
            let code =
                unsafe { std::slice::from_raw_parts(bench.jit.asm.base(), bench.jit.asm.pos) };
            std::fs::write(path, code).unwrap();
            for &head in &bench.jit.heads {
                eprintln!("{head:08x} at {:x}", bench.jit.table[head as usize / 4]);
            }
        }
        panic!("seed {seed:x}: {error}");
    }
}

#[test]
fn integer_programs_match_the_interpreter() {
    campaign(1, 1500, false);
}
#[test]
fn float_programs_match_the_interpreter() {
    campaign(100_000, 1500, true);
}
#[test]
fn loops_match_the_interpreter() {
    campaign_of(1, 1500, false, shaped);
    campaign_of(100_000, 1500, true, shaped);
}
#[test]
#[ignore = "takes minutes"]
fn many_loops_match_the_interpreter() {
    let from = std::env::var("GCX_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1 << 33);
    campaign_of(from, 60_000, false, shaped);
    campaign_of(from + (1 << 24), 60_000, true, shaped);
}
#[test]
#[ignore = "takes minutes"]
fn many_programs_match_the_interpreter() {
    let from = std::env::var("GCX_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1 << 32);
    campaign(from, 100_000, false);
    campaign(from + (1 << 24), 100_000, true);
}

fn li(d: u32, v: u32) -> [u32; 2] {
    [form(15, d, 0, v >> 16), form(24, d, d, v)]
}
/// Calculations with every pair of these numbers.
#[test]
fn integer_operations_match_for_all_pairs() {
    let Some(mut bench) = Bench::new() else {
        return;
    };
    let mut values = vec![
        0, 1, 2, 3, 7, 8, 15, 16, 30, 31, 32, 33, 47, 62, 63, 64, 65, 96,
    ];
    values.extend([
        0x7f,
        0x80,
        0xff,
        0x7fff,
        0x8000,
        0xffff,
        0x1_0000,
        0x1234_5678,
    ]);
    values.extend([
        i32::MAX as u32,
        1 << 31,
        (1 << 31) + 1,
        0xffff_8000,
        u32::MAX - 1,
        u32::MAX,
    ]);
    let n = values.len() as u32;
    bench.given = Some((
        values.iter().flat_map(|v| v.to_be_bytes()).collect(),
        [0; 8],
    ));
    let mut tests = Vec::new();
    for rc in 0..2 {
        for x in [
            24, 26, 28, 60, 124, 284, 316, 412, 444, 476, 536, 792, 922, 954, 8, 10, 40, 104, 136,
            138, 200, 202, 232, 234, 235, 266, 459, 491, 11, 75, 520, 522, 1003, 971, 0, 32,
        ] {
            // Results in a new register and in those of the operands.
            let shift = x < 1000 && matches!(x, 24..=28 | 60 | 124 | 284 | 316 | 412 | 444)
                || matches!(x, 476 | 536 | 792 | 922 | 954);
            for to in [3, 4, 5] {
                tests.push(match (x, shift) {
                    (0 | 32, _) => xform(31, (to - 3) << 2, 4, 5, x, rc),
                    (_, true) => xform(31, 4, to, 5, x, rc),
                    _ => xform(31, to, 4, 5, x, rc),
                });
            }
        }
        for by in 0..32 {
            tests.push(xform(31, 4, 3, by, 824, rc));
            tests.push(xform(31, 4, 4, by, 824, rc));
        }
    }
    for v in [0, 1, 31, 0x7fff, 0x8000, 0xffff] {
        for op in [7, 8, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29] {
            tests.push(form(op, if matches!(op, 10 | 11) { 0 } else { 3 }, 4, v));
        }
    }
    for by in [0, 1, 4, 15, 16, 31] {
        for (mb, me) in [
            (0, 31),
            (0, 31 - by),
            (32 - by & 31, 31),
            (5, 3),
            (24, 31),
            (16, 31),
            (8, 8),
        ] {
            for op in [20, 21, 23] {
                for to in [3, 4, 5] {
                    let b = if op == 23 { 5 } else { by };
                    tests.push(op << 26 | 4 << 21 | to << 16 | b << 11 | mb << 6 | me << 1 | 1);
                }
            }
        }
    }
    for test in tests {
        for reload in [false, true] {
            // r24 and r25 are the numbers of the operands, times 4.
            let mut code = Vec::from(li(22, FLOATS));
            code.extend([form(14, 24, 0, 0), form(14, 25, 0, 0), form(14, 3, 0, 0)]);
            let top = code.len() as i32;
            code.extend([xform(31, 4, 22, 24, 23, 0), xform(31, 5, 22, 25, 23, 0)]);
            if reload {
                // From memory instead of host registers.
                code.extend([form(47, 4, 22, 0x4000), form(46, 4, 22, 0x4000)]);
            }
            code.extend([
                test,
                xform(31, 6, 0, 0, 19, 0),
                xform(31, 7, 1, 0, 339, 0),
                // A sum of everything.
                xform(31, 12, 12, 3, 266, 0),
                xform(31, 12, 12, 4, 316, 0),
                21 << 26 | 12 << 21 | 12 << 16 | 5 << 11 | 31 << 1,
                xform(31, 12, 12, 5, 266, 0),
                xform(31, 12, 12, 6, 316, 0),
                21 << 26 | 12 << 21 | 12 << 16 | 7 << 11 | 31 << 1,
                xform(31, 12, 12, 7, 266, 0),
                form(14, 25, 25, 4),
                form(10, 4, 25, n * 4),
            ]);
            code.push(jump(4, 6, code.len() as i32, top));
            code.extend([
                form(14, 25, 0, 0),
                form(14, 24, 24, 4),
                form(10, 4, 24, n * 4),
            ]);
            code.push(jump(4, 6, code.len() as i32, top));
            code.push(0);
            let error = bench.check(u64::from(test) << 1 | 1, &code, 60_000, reload);
            assert_eq!(error, None, "{test:08x}");
            assert_eq!(bench.b.cpu.gpr[24], n * 4);
        }
    }
}
fn odd_doubles() -> Vec<f64> {
    let mut v = vec![
        0.,
        -0.,
        1.,
        -1.,
        f64::INFINITY,
        f64::NEG_INFINITY,
        3.,
        1. / 3.,
        -0.5,
    ];
    v.extend([
        f64::MAX,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        2147483647.,
        2147483648.,
    ]);
    v.extend([-2147483648., -2147483649., 2147483647.5, 0.99999999999]);
    // Around the ends of the singles, and half way between two of them.
    v.extend([
        f32::MAX as f64,
        f32::MIN_POSITIVE as f64,
        f32::from_bits(1) as f64,
    ]);
    v.extend([
        -(f32::from_bits(0x007f_ffff) as f64),
        f32::from_bits(3) as f64 / 2.,
    ]);
    v.extend(
        [
            0x47ef_ffff_f000_0000,
            0x47ef_ffff_efff_ffff,
            0x3ff0_0000_1000_0000,
        ]
        .map(f64::from_bits),
    );
    v.extend(
        [
            0x3ff0_0000_3000_0000,
            0x3ff0_0000_1000_0001,
            0x3810_0000_0000_0001,
        ]
        .map(f64::from_bits),
    );
    v
}
/// Calculations with every three of these numbers and one kind of NaN.
#[test]
fn float_operations_match_for_all_operands() {
    let Some(mut bench) = Bench::new() else {
        return;
    };
    let nans = [
        0x7ff8_0000_0000_0000u64,
        0xfff8_0000_0000_0000,
        0x7ff0_0000_2000_0000,
        0xfff4_5678_9abc_def0,
        0x7ff0_0000_0000_0001,
    ];
    let mut tests: Vec<(u32, bool)> = Vec::new();
    for x in [18, 20, 21, 24, 25] {
        tests.push((fs(x, 4, 1, 2, if x == 25 { 2 } else { 0 }), false));
    }
    for x in 28..32 {
        tests.push((fs(x, 4, 1, 2, 3), true));
        tests.push((fs(x, 4, 1, 2, 3) | 4 << 26, true));
        tests.push((ps(x, 4, 1, 2, 3), true));
    }
    for x in [18, 20, 21, 25, 26] {
        tests.push((fs(x, 4, 1, 2, if x == 25 { 2 } else { 0 }) | 4 << 26, false));
    }
    tests.push((fs(23, 4, 1, 2, 3) | 4 << 26, true));
    for x in [10, 11, 14, 15, 23] {
        tests.push((ps(x, 4, 1, 2, 3), true));
    }
    for x in [12, 13, 18, 20, 21, 24, 25, 26] {
        tests.push((
            ps(x, 4, 1, 2, if matches!(x, 12 | 13 | 25) { 2 } else { 0 }),
            false,
        ));
    }
    for x in [12, 14, 15, 40, 72, 136, 264] {
        tests.push((xform(63, 4, 0, 2, x, 0), false));
    }
    for x in [40, 72, 136, 264, 528, 560, 592, 624] {
        tests.push((xform(4, 4, if x > 500 { 1 } else { 0 }, 2, x, 0), false));
    }
    for (op, x) in [(63, 0), (63, 32), (4, 0), (4, 32), (4, 64), (4, 96)] {
        tests.push((xform(op, 4, 1, 2, x, 0), false));
    }
    for nan in nans {
        let mut doubles = odd_doubles();
        doubles.push(f64::from_bits(nan));
        let n = doubles.len() as u32;
        // The same numbers as singles behind them, with the NaN still signaling.
        let mut data: Vec<u8> = doubles
            .iter()
            .flat_map(|v| v.to_bits().to_be_bytes())
            .collect();
        for v in &doubles {
            let single = if v.is_nan() {
                (nan >> 32 & 0x8000_0000 | 0x7f80_0000 | nan >> 29 & 0x7f_ffff) as u32 | 1
            } else {
                (*v as f32).to_bits()
            };
            data.extend([single.to_be_bytes(); 2].concat());
        }
        bench.given = Some((data, [0; 8]));
        for &(test, three) in &tests {
            for single in [false, true] {
                // The third operand from every seventh place on.
                let thirds: Vec<u32> = if three {
                    (0..n).step_by(3).chain([n - 1]).collect()
                } else {
                    vec![0]
                };
                for third in thirds {
                    let from = FLOATS + if single { n * 8 } else { 0 };
                    let mut code = Vec::from(li(22, from));
                    code.extend(li(21, DATA));
                    code.extend([form(14, 24, 0, 0), form(14, 25, 0, 0)]);
                    let top = code.len() as i32;
                    if single {
                        code.extend([
                            4 << 26 | 1 << 21 | 22 << 16 | 24 << 11 | 6 << 1,
                            4 << 26 | 2 << 21 | 22 << 16 | 25 << 11 | 6 << 1,
                            56 << 26 | 3 << 21 | 22 << 16 | third * 8,
                        ]);
                    } else {
                        code.extend([
                            xform(31, 1, 22, 24, 599, 0),
                            xform(31, 2, 22, 25, 599, 0),
                            form(50, 3, 22, third * 8),
                            xform(4, 1, 1, 1, 528, 0),
                            xform(4, 2, 2, 2, 528, 0),
                            xform(4, 3, 3, 3, 528, 0),
                        ]);
                    }
                    code.extend([
                        test,
                        xform(31, 6, 0, 0, 19, 0),
                        form(54, 4, 21, 0),
                        xform(4, 5, 4, 4, 624, 0),
                        form(54, 5, 21, 8),
                        // As singles, too.
                        form(52, 4, 21, 16),
                        60 << 26 | 4 << 21 | 21 << 16 | 20,
                    ]);
                    code.push(xform(31, 12, 12, 6, 316, 0));
                    for i in 0..7 {
                        code.extend([
                            21 << 26 | 12 << 21 | 12 << 16 | 5 << 11 | 31 << 1,
                            form(32, 7, 21, i * 4),
                            xform(31, 12, 12, 7, 316, 0),
                        ]);
                    }
                    code.extend([form(14, 25, 25, 8), form(10, 4, 25, n * 8)]);
                    code.push(jump(4, 6, code.len() as i32, top));
                    code.extend([
                        form(14, 25, 0, 0),
                        form(14, 24, 24, 8),
                        form(10, 4, 24, n * 8),
                    ]);
                    code.push(jump(4, 6, code.len() as i32, top));
                    code.push(0);
                    let error = bench.check(3, &code, 60_000, false);
                    assert_eq!(error, None, "{test:08x} with {nan:x} and {third}, {single}");
                    assert_eq!(bench.b.cpu.gpr[24], n * 8);
                }
            }
        }
    }
}
/// Two or three different NaNs, in each half and with numbers at the other places.
#[test]
fn different_nans_match_in_all_operations() {
    let Some(mut bench) = Bench::new() else {
        return;
    };
    let nans = [
        0x7fff_e16f_0000_0000u64,
        0xffff_e16f_0000_0000,
        0xfff8_0000_0000_0000,
        0x7ff4_0000_0000_0000,
        1f64.to_bits(),
        f64::INFINITY.to_bits(),
    ];
    let mut r = Rng(77);
    let mut data = Vec::new();
    for _ in 0..0x400 {
        let v = nans[r.below(6) as usize];
        data.extend(v.to_be_bytes());
    }
    for _ in 0..0x800 {
        let v = f64::from_bits(nans[r.below(6) as usize]) as f32;
        data.extend(v.to_bits().to_be_bytes());
    }
    bench.given = Some((data, [0; 8]));
    let mut tests = Vec::new();
    for x in [18, 20, 21, 25, 28, 29, 30, 31] {
        for w in [
            fs(x, 4, 1, 2, 3),
            fs(x, 4, 1, 2, 3) | 4 << 26,
            ps(x, 4, 1, 2, 3),
        ] {
            // Unused fields are 0.
            tests.push(match x {
                18 | 20 | 21 => w & !(31 << 6),
                25 => w & !(31 << 11),
                _ => w,
            });
        }
    }
    for x in 10..16 {
        tests.push(ps(x, 4, 1, 2, 3));
    }
    for test in tests {
        for single in [false, true] {
            let mut code = Vec::from(li(22, FLOATS + if single { 0x2000 } else { 0 }));
            code.extend([form(14, 24, 0, 0)]);
            let top = code.len() as i32;
            for f in 1..4 {
                if single {
                    code.push(56 << 26 | f << 21 | 22 << 16 | f * 8);
                } else {
                    code.push(form(50, 0, 22, f * 16));
                    code.push(form(50, f, 22, f * 16 + 8));
                    code.push(xform(4, f, 0, f, 528, 0));
                }
            }
            code.extend([
                test,
                // The result meets a NaN again.
                ps(21, 5, 4, 3, 0),
                ps(28, 6, 5, 4, 1),
                form(54, 4, 22, 0x4000),
                60 << 26 | 6 << 21 | 22 << 16 | 0x7f8,
                form(14, 22, 22, 8),
                form(14, 24, 24, 1),
                form(10, 4, 24, 0x300),
            ]);
            code.push(jump(4, 6, code.len() as i32, top));
            code.push(18 << 26 | (code.len() as u32 * 4).wrapping_neg() & 0x3ff_fffc);
            let error = bench.check(3, &code, 30_000, false);
            assert_eq!(error, None, "{test:08x}, {single}");
            assert!(bench.jit.stats.traces > 0);
        }
    }
}
/// Quantized transfers of all types with all scales.
#[test]
fn quantized_transfers_match_for_all_scales() {
    let Some(mut bench) = Bench::new() else {
        return;
    };
    let mut doubles = odd_doubles();
    doubles.extend([f64::from_bits(0xfff4_5678_9abc_def0), f64::NAN]);
    for v in [127., 128., 255., 256., 32767., 32768., 65535., 65536.] {
        doubles.extend([v, -v, v + 0.5, v - 0.001, -v - 0.5, -v - 1.]);
    }
    let n = doubles.len() as u32;
    let data: Vec<u8> = doubles
        .iter()
        .flat_map(|v| v.to_bits().to_be_bytes())
        .collect();
    for ty in 0..8 {
        for scale in 0..64 {
            bench.given = Some((data.clone(), [(ty | scale << 8) * 0x1_0001; 8]));
            for one in 0..2 {
                let mut code = Vec::from(li(22, FLOATS));
                code.extend(li(21, DATA));
                code.extend([form(14, 24, 0, 0)]);
                let top = code.len() as i32;
                let psq = |op: u32, d: u32, at: u32| {
                    op << 26 | d << 21 | 21 << 16 | one << 15 | 3 << 12 | at
                };
                code.extend([
                    xform(31, 1, 22, 24, 599, 0),
                    form(14, 24, 24, 8),
                    form(50, 2, 22, 32),
                    xform(4, 3, 1, 2, 528, 0),
                    psq(60, 3, 0),
                    xform(4, 3, 2, 1, 528, 0),
                    psq(60, 3, 8),
                    // The same from singles.
                    xform(4, 4, 0, 3, 72, 0),
                    psq(60, 4, 16),
                    psq(56, 5, 0),
                    psq(56, 6, 17),
                    psq(56, 7, 0xffd),
                    form(54, 5, 21, 32),
                    form(54, 6, 21, 40),
                    form(54, 7, 21, 48),
                    xform(4, 5, 5, 6, 624, 0),
                    form(60, 5, 21, 56),
                ]);
                for i in 0..16 {
                    code.extend([
                        21 << 26 | 12 << 21 | 12 << 16 | 5 << 11 | 31 << 1,
                        form(32, 7, 21, i * 4),
                        xform(31, 12, 12, 7, 316, 0),
                    ]);
                }
                code.push(form(10, 4, 24, n * 8));
                code.push(jump(4, 6, code.len() as i32, top));
                code.push(0);
                let error = bench.check(3, &code, 60_000, false);
                assert_eq!(error, None, "type {ty} scale {scale} one {one}");
                assert_eq!(bench.b.cpu.gpr[24], n * 8);
            }
        }
    }
}

/// Quantization registers that change all the time are left to the interpreter at last.
#[test]
fn quantizers_that_keep_changing_stay_exact() {
    let Some(mut bench) = Bench::new() else {
        return;
    };
    let mut code = Vec::from(li(22, FLOATS));
    code.extend([form(14, 5, 0, 0), form(14, 6, 0, 7)]);
    let top = code.len() as i32;
    code.extend([
        // Other types and scales in every round.
        form(14, 5, 5, 0x123),
        xform(31, 5, 7, 6, 235, 0),
        form(15, 7, 7, 0x305),
        xform(31, 7, 912 & 31, 912 >> 5, 467, 0),
        56 << 26 | 1 << 21 | 22 << 16 | 16,
        ps(21, 2, 1, 2, 0),
        60 << 26 | 2 << 21 | 22 << 16 | 0x800,
        61 << 26 | 1 << 21 | 22 << 16 | 1 << 15 | 4,
    ]);
    code.push(18 << 26 | ((top - code.len() as i32) * 4) as u32 & 0x3ff_fffc);
    for seed in 1..20 {
        assert_eq!(bench.check(seed, &code, 6000, seed & 1 != 0), None);
    }
    assert!(bench.jit.stats.reasons[reason::STALE as usize] >= 32);
}

/// Neither a register for quantization, nor an instruction that is not translated, nor the
/// end of a time slice leaves much of a loop to the interpreter.
#[test]
fn the_interpreter_executes_only_what_it_has_to() {
    let Some(mut bench) = Bench::new() else {
        return;
    };
    let mut code = Vec::from(li(22, FLOATS));
    code.extend(li(7, 0x0004_0004));
    let top = code.len() as i32;
    let more = |code: &mut Vec<u32>| {
        for i in 0..40 {
            code.push(form(14, 8 + i % 4, 8 + i % 4, 3 * i + 1));
        }
    };
    code.push(xform(31, 7, 912 & 31, 912 >> 5, 467, 0));
    code.push(56 << 26 | 1 << 21 | 22 << 16 | 16);
    more(&mut code);
    // SRR0.
    code.push(xform(31, 7, 26, 0, 467, 0));
    more(&mut code);
    code.push(18 << 26 | ((top - code.len() as i32) * 4) as u32 & 0x3ff_fffc);
    let (mut executed, mut interpreted) = (0, 0);
    for seed in 1..20 {
        assert_eq!(bench.check(seed, &code, 60_000, true), None);
        executed += 60_000;
        interpreted += std::mem::take(&mut bench.jit.stats.interpreted);
    }
    assert!(interpreted * 10 < executed, "{interpreted} of {executed}");
}

/// Every kind of access step by step over both ends of the memory.
#[test]
fn accesses_at_the_ends_of_the_memory_fail_like_in_the_interpreter() {
    for whole in [false, true] {
        let Some(bench) = Bench::placed([DATA, FLOATS], whole) else {
            return;
        };
        accesses_at_the_ends(bench);
    }
}
fn accesses_at_the_ends(mut bench: Bench) {
    let mut stops = 0;
    // Address, start and step.
    let mut ends = vec![(0x5000, -400, 8), (0xf600, -400, 8)];
    let main = (1 << 16, 0x5000_0000);
    let others = [MEM1, BUCKET, OVERLAY, SHARED].map(|a| (a.0, a.end()));
    for (start, end) in others.into_iter().chain([main]) {
        ends.extend([(start >> 16, 60, -1i32), (end >> 16, -60, 1)]);
    }
    let d = |op: u32, disp: u32| form(op, 5, 20, disp);
    let x = |x: u32, rc: u32| xform(31, 5, 20, 24, x, rc);
    let accesses = [
        d(32, 4),
        d(34, 1),
        d(36, 0xfffc),
        d(38, 0),
        d(40, 2),
        d(45, 2),
        d(46, 0),
        d(47, 8),
        d(48, 0),
        d(50, 0xfff8),
        d(54, 4),
        d(56, 0x1000),
        d(60, 0),
        d(56, 0x8002),
        x(23, 0),
        x(151, 0),
        x(247, 0),
        x(343, 0),
        x(599, 0),
        x(727, 0),
        x(1014, 0),
        x(597, 0),
        x(20, 0),
        x(150, 1),
    ];
    for access in accesses {
        for &(high, low, step) in &ends {
            let code = [
                form(15, 20, 0, high),
                form(14, 20, 20, low as u32),
                form(14, 24, 0, 8),
                form(14, 6, 0, 90),
                xform(31, 6, 9, 0, 467, 0),
                access,
                form(32, 7, 20, 0),
                form(14, 20, 20, step as u32),
                jump(16, 0, 8, 5),
                18 << 26 | (-36i32) as u32 & 0x3ff_fffc,
            ];
            for seed in 1..4 {
                let error = bench.check(seed, &code, 1500, seed & 1 != 0);
                assert_eq!(error, None, "{access:08x} at {high:x}");
                stops += u32::from(bench.a.mem.fault.is_some());
            }
        }
    }
    assert!(stops > 700, "{stops}");
}
/// Addresses that are known while translating.
#[test]
fn fixed_addresses_of_all_areas_match_the_interpreter() {
    for whole in [false, true] {
        let Some(mut bench) = Bench::placed([DATA, FLOATS], whole) else {
            return;
        };
        for (high, disp) in [
            (0x1300, 0),
            (0x1310, -2i32),
            (0x5000, -4),
            (0x5000, -2),
            (0xf400, 0),
            (0xf400, -4),
            (0xf410, -2),
            (0xf600, -4),
            (0xf600, -3),
            (0xe000, 8),
            (0xe280, -8),
            (0xe280, 0),
            (0xa000, 0x100),
            (0xbc00, -4),
            (0xbc00, -1),
            (0xf800, 0),
            (0x8000, 0),
            (0, -4),
            (0, 0x7ffc),
        ] {
            for op in [32, 34, 36, 40, 48, 50, 52, 54] {
                let code = [
                    form(14, 6, 0, 90),
                    xform(31, 6, 9, 0, 467, 0),
                    form(15, 20, 0, high),
                    form(op, 5, 20, disp as u32),
                    form(36, 6, 21, 0),
                    jump(16, 0, 5, 2),
                    18 << 26 | (-24i32) as u32 & 0x3ff_fffc,
                ];
                let native = bench.jit.stats.interpreted;
                assert_eq!(
                    bench.check(3, &code, 3000, false),
                    None,
                    "{high:x} {disp} {op}"
                );
                let n = bench.jit.stats.interpreted - native;
                assert!(
                    bench.a.mem.fault.is_some() || n < 1500,
                    "{high:x} {disp} {op} {n}"
                );
            }
        }
    }
}
/// Reading shared data is translated, writing it is an error in both ways.
#[test]
fn shared_data_can_only_be_read() {
    for whole in [false, true] {
        let Some(mut bench) = Bench::placed([DATA, FLOATS], whole) else {
            return;
        };
        for m in [&mut bench.a.mem, &mut bench.b.mem] {
            m.set_font(&[0x5a; 0x2000]).unwrap();
        }
        let program = |last: u32| {
            [
                form(15, 20, 0, SHARED.0 >> 16),
                form(14, 6, 0, 200),
                xform(31, 6, 9, 0, 467, 0),
                form(32, 5, 20, 0),
                xform(31, 7, 7, 5, 266, 0),
                last,
                form(14, 20, 20, 4),
                jump(16, 0, 7, 3),
                18 << 26,
            ]
        };
        for (access, fails) in [
            (form(34, 8, 20, 9), false),
            (form(36, 8, 20, 0), true),
            (form(54, 8, 20, 8), true),
            (xform(31, 8, 20, 9, 151, 0), true),
            (xform(31, 0, 0, 20, 1014, 0), true),
        ] {
            let before = bench.jit.stats.interpreted;
            assert_eq!(bench.check(1, &program(access), 1200, false), None);
            assert_eq!(bench.a.mem.fault.is_some(), fails);
            assert!(bench.jit.stats.interpreted - before < 300);
        }
    }
}
/// Traces check the arena again after the application has hidden it.
#[test]
fn translated_code_sees_a_hidden_overlay_arena() {
    let places = [OVERLAY.0 + 0x1_0000, FLOATS];
    let Some(mut bench) = Bench::placed(places, true) else {
        return;
    };
    let code = [
        form(32, 5, 20, 0),
        form(36, 5, 20, 4),
        18 << 26 | -8i32 as u32 & 0x3ff_fffc,
    ];
    assert_eq!(bench.check(1, &code, 3000, false), None);
    assert!(bench.jit.stats.interpreted < 600 && bench.a.mem.fault.is_none());
    for m in [&mut bench.a, &mut bench.b] {
        m.mem.set_overlay(false).unwrap();
        m.cpu.pc = CODE;
        m.mem.cycles = 0;
    }
    interpret(&mut bench.a, 500);
    bench.jit.run(&mut bench.b.cpu, &mut bench.b.mem, 500, true);
    assert_eq!(bench.a.mem.fault, Some(places[0] + 0x4000));
    assert_eq!(bench.b.mem.fault, bench.a.mem.fault);
    assert_eq!(
        (bench.b.mem.cycles, bench.b.cpu.pc),
        (bench.a.mem.cycles, bench.a.cpu.pc)
    );
}
/// Floating point and paired singles that are switched off while a loop runs.
#[test]
fn a_disabled_unit_raises_the_exception() {
    let Some(mut bench) = Bench::new() else {
        return;
    };
    for (off, x, a, b) in [
        (0x32, 146, 0, 0),
        (1 << 31, 467, 920 & 31, 920 >> 5),
        (0, 467, 920 & 31, 920 >> 5),
    ] {
        let mut code = Vec::from(li(4, off));
        code.extend([
            form(14, 6, 0, 0),
            form(14, 6, 6, 1),
            ps(21, 1, 1, 2, 0),
            fs(21, 3, 3, 2, 0),
        ]);
        code.extend([form(11, 0, 6, 40), jump(4, 2, 7, 3)]);
        code.extend([
            xform(31, 4, a, b, x, 0),
            18 << 26 | (-24i32) as u32 & 0x3ff_fffc,
        ]);
        for seed in 1..5 {
            assert_eq!(bench.check(seed, &code, 2000, seed & 1 != 0), None);
            assert!(bench.b.cpu.pc < LOWEST);
            assert!(bench.jit.stats.traces > 0);
        }
    }
}
#[test]
fn jumps_out_of_the_code_stop_at_their_target() {
    let Some(mut bench) = Bench::new() else {
        return;
    };
    // The end of the code, far behind it and in front of it.
    for to in [CODE + 0x10000, 0x03ff_fff0, 0x0100_fffc, 0x0020_0000] {
        for code in [
            vec![
                form(14, 3, 3, 1),
                18 << 26 | to.wrapping_sub(CODE + 4) & 0x3ff_fffc,
            ],
            vec![
                li(4, to)[0],
                li(4, to)[1],
                xform(31, 4, 9, 0, 467, 0),
                xform(19, 20, 0, 0, 528, 1),
            ],
            vec![
                li(4, to)[0],
                li(4, to)[1],
                xform(31, 4, 8, 0, 467, 0),
                xform(19, 20, 0, 0, 16, 0),
            ],
        ] {
            assert_eq!(bench.check(1, &code, 100, false), None);
            assert_eq!(bench.b.cpu.pc, to);
            // Translated.
            bench.jit.warm = 0;
            bench.b.cpu.pc = CODE;
            let end = bench.b.mem.cycles + 100;
            bench.jit.run(&mut bench.b.cpu, &mut bench.b.mem, end, true);
            assert_eq!(bench.b.cpu.pc, to);
            assert!(bench.jit.stats.traces > 0);
        }
    }
}
#[test]
fn changed_code_is_translated_again() {
    let Some(mut bench) = Bench::new() else {
        return;
    };
    let m = &mut bench.a;
    *m.cpu = Cpu::new();
    bench.jit.warm = 0;
    let run = |jit: &mut Jit, m: &mut Machine, value: u32| {
        m.mem.set(CODE, form(14, 3, 3, value));
        m.mem.set(CODE + 4, 18 << 26 | 0x3ff_fffc);
        m.cpu.gpr[3] = 0;
        m.cpu.pc = CODE;
        let end = m.mem.cycles + 2000;
        jit.run(&mut m.cpu, &mut m.mem, end, true);
        m.cpu.gpr[3]
    };
    assert_eq!(run(&mut bench.jit, m, 1), 1000);
    assert!(bench.jit.stats.traces > 0);
    bench.jit.invalidate(CODE + 4096, 4096);
    assert_eq!(bench.jit.stats.clears, 0);
    bench.jit.invalidate(CODE, 8);
    assert_eq!(bench.jit.stats.clears, 1);
    assert_eq!(run(&mut bench.jit, m, 3), 3000);
}
#[test]
fn a_full_code_memory_starts_again() {
    let Some(mut bench) = Bench::new() else {
        return;
    };
    let m = &mut bench.a;
    *m.cpu = Cpu::new();
    for (i, clears) in [(0, 0), (1, 1), (0, 1), (1, 1)] {
        let at = CODE + i * 256;
        m.mem.set(at, form(14, 3, 3, i + 1));
        m.mem.set(at + 4, 18 << 26 | 0x3ff_fffc);
        m.cpu.pc = at;
        m.cpu.gpr[3] = 0;
        let end = m.mem.cycles + 2000;
        bench.jit.run(&mut m.cpu, &mut m.mem, end, true);
        assert_eq!(m.cpu.gpr[3], 1000 * (i + 1));
        assert_eq!(bench.jit.stats.clears, clears);
        if clears == 0 {
            assert!(bench.jit.stats.traces > 0);
            bench.jit.asm.pos = COLD - RESERVE + 1;
        }
    }
}
/// A process with system calls, time, threads that change, a saved state and a change
/// between both ways of execution.
#[test]
fn a_process_does_not_depend_on_the_way_of_execution() {
    use super::super::{WiiU, rpx::tests::*};
    let mut p = Program::new(
        &[
            form(14, 31, 0, 0),
            form(15, 30, 0, DATA >> 16),
            form(14, 4, 0, 50),
            xform(31, 4, 9, 0, 467, 0),
            BL, // the loop starts here
            form(14, 31, 31, 1),
            xform(31, 5, 268 & 31, 268 >> 5, 371, 0),
            xform(31, 6, 6, 5, 316, 0),
            form(37, 6, 30, 4),
            jump(16, 0, 9, 4),
            form(14, 4, 0, 900),
            xform(31, 4, 9, 0, 467, 0),
            form(32, 7, 30, 0xfff8), // 12
            xform(31, 6, 6, 7, 266, 1),
            jump(16, 0, 14, 12),
            form(12, 30, 30, 0xff38),
            18 << 26 | (-14i32 * 4) as u32 & 0x3ff_fffc,
        ],
        &[0; 4],
    );
    p.imports_from("coreinit.rpl", "vpad.rpl");
    let symbol = p.symbol("OSGetCoreId", 0xc000_2008, FUNCTIONS_AT as u16);
    p.text_rela(16, symbol, 10, 0);
    let dir = std::env::temp_dir().join(format!("gcxu-jit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("loop.rpx");
    std::fs::write(&path, p.build()).unwrap();
    let mut apps = [(); 3].map(|_| WiiU::open(&path).unwrap());
    std::fs::remove_dir_all(dir).unwrap();
    assert!(!apps[0].set_dynarec(false));
    if !apps[1].set_dynarec(true) {
        return;
    }
    for round in 0..6 {
        let mut states = Vec::new();
        for (i, app) in apps.iter_mut().enumerate() {
            if i == 2 {
                app.set_dynarec(round % 2 == 0);
                let state = app.save_state().unwrap();
                app.load_state(&state).unwrap();
            }
            app.run_slice(300_000).unwrap();
            states.push((app.pc(), app.cycles(), app.digest()));
        }
        assert_eq!(states[0], states[1], "round {round}");
        assert_eq!(states[0], states[2], "round {round}");
    }
    assert!(apps[1].dynarec_report().contains("M instructions"));
    let jit = apps[1].jit.as_ref().unwrap();
    assert!(jit.stats.interpreted * 10 < jit.stats.executed);
}

/// The call of a program has to reach the translated code by all ways of a system call.
#[test]
fn a_program_can_drop_its_translated_code() {
    use super::super::{rpx::tests::*, tests::open};
    let mut p = Program::new(
        &[
            form(14, 5, 0, 100),
            xform(31, 5, 9, 0, 467, 0),
            form(14, 6, 6, 1),
            jump(16, 0, 3, 2),
            form(15, 3, 0, CODE >> 16),
            form(14, 4, 0, 64),
            BL,
            18 << 26 | (-7i32 * 4) as u32 & 0x3ff_fffc,
        ],
        &[0; 4],
    );
    p.imports_from("coreinit.rpl", "vpad.rpl");
    let symbol = p.symbol("ICInvalidateRange", 0xc000_2008, FUNCTIONS_AT as u16);
    p.text_rela(24, symbol, 10, 0);
    let mut app = open(p);
    if !app.set_dynarec(true) {
        return;
    }
    app.trace = false;
    app.run_slice(300_000).unwrap();
    let jit = app.jit.as_ref().unwrap();
    assert!(jit.stats.traces > 0 && jit.stats.clears > 0);
}

/// Jump from instruction `at` to `to`, 16 bits.
fn jump(bo: u32, bit: u32, at: i32, to: i32) -> u32 {
    form(16, bo, bit, ((to - at) * 4) as u32 & 0xfffc)
}
fn ps(x: u32, d: u32, a: u32, b: u32, c: u32) -> u32 {
    4 << 26 | d << 21 | a << 16 | b << 11 | c << 6 | x << 1
}
fn fs(x: u32, d: u32, a: u32, b: u32, c: u32) -> u32 {
    59 << 26 | d << 21 | a << 16 | b << 11 | c << 6 | x << 1
}
/// Typical inner loops. Each one ends with a jump to its start.
fn kernels() -> Vec<(&'static str, Vec<u32>)> {
    let end = |code: &mut Vec<u32>| {
        code.push(18 << 26 | (code.len() as u32 * 4).wrapping_neg() & 0x3ff_fffc)
    };
    // A checksum with table look-up.
    let mut sum = vec![
        form(15, 3, 0, DATA >> 16),
        form(14, 4, 0, 256),
        24 << 26,
        form(34, 5, 3, 0),
        xform(31, 6, 6, 5, 316, 0),
        21 << 26 | 6 << 21 | 7 << 16 | 2 << 11 | 22 << 6 | 29 << 1,
        xform(31, 8, 20, 7, 23, 0),
        21 << 26 | 6 << 21 | 6 << 16 | 24 << 11 | 8 << 6 | 31 << 1,
        xform(31, 6, 6, 8, 316, 0),
        form(14, 3, 3, 1),
        form(13, 4, 4, (-1i32) as u32),
        jump(4, 2, 11, 3),
    ];
    end(&mut sum);
    // Calls with a stack frame, a search with a branch that is hard to foresee.
    let mut calls = vec![
        18 << 26 | 5 << 2 | 1,             // 0: bl 5
        form(14, 9, 9, 1),                 // 1
        form(10, 0, 9, 1000),              // 2
        jump(12, 0, 3, 0),                 // 3: blt 0
        18 << 26 | 14 << 2,                // 4: b 18
        form(37, 21, 21, (-32i32) as u32), // 5: stwu
        xform(31, 0, 8, 0, 339, 0),        // 6: mflr r0
        form(36, 0, 21, 36),               // 7
        form(36, 9, 21, 8),                // 8
        21 << 26 | 9 << 21 | 10 << 16 | 2 << 11 | 20 << 6 | 29 << 1,
        xform(31, 11, 20, 10, 23, 0),  // 10: lwzx
        xform(28 + 3, 0, 11, 9, 0, 0), // 11: cmpw r11, r9
        jump(12, 0, 12, 14),           // 12: blt 14
        form(14, 12, 12, 3),           // 13
        form(32, 0, 21, 36),           // 14
        xform(31, 0, 8, 0, 467, 0),    // 15: mtlr
        form(14, 21, 21, 32),          // 16
        xform(19, 20, 0, 0, 16, 0),    // 17: blr
        form(14, 9, 0, 0),             // 18
    ];
    end(&mut calls);
    // Products of vectors with a matrix, scalar.
    let mut scalar = vec![
        form(14, 4, 0, 100),
        xform(31, 4, 9, 0, 467, 0),
        form(15, 3, 0, FLOATS >> 16),
    ];
    for i in 0..3 {
        scalar.push(form(48, i + 1, 3, i * 4));
    }
    for i in 0..3 {
        scalar.push(fs(25, 7 + i, 1, 0, 10 + i));
    }
    for i in 0..3 {
        scalar.push(fs(29, 7 + i, 2, 7 + i, 13 + i));
    }
    for i in 0..3 {
        scalar.push(fs(29, 7 + i, 3, 7 + i, 16 + i));
    }
    for i in 0..3 {
        scalar.push(fs(21, 7 + i, 7 + i, 19 + i, 0));
    }
    for i in 0..3 {
        scalar.push(form(52, 7 + i, 3, i * 4));
    }
    scalar.push(form(14, 3, 3, 12));
    scalar.push(jump(16, 0, scalar.len() as i32, 3));
    end(&mut scalar);
    // The same with paired singles.
    let mut pairs = vec![
        form(14, 4, 0, 100),
        xform(31, 4, 9, 0, 467, 0),
        form(15, 3, 0, FLOATS >> 16),
    ];
    let psq = |op: u32, d: u32, disp: u32| op << 26 | d << 21 | 3 << 16 | disp;
    pairs.extend([
        psq(56, 1, 0),
        psq(56, 2, 8),
        ps(12, 7, 10, 0, 1),
        ps(12, 8, 11, 0, 1),
        ps(15, 7, 12, 7, 1),
        ps(15, 8, 13, 8, 1),
        ps(14, 7, 14, 7, 2),
        ps(14, 8, 15, 8, 2),
        ps(15, 7, 16, 7, 2),
        ps(15, 8, 17, 8, 2),
        psq(60, 7, 0),
        psq(60, 8, 8),
        form(14, 3, 3, 16),
        jump(16, 0, 16, 3),
    ]);
    end(&mut pairs);
    // Comparisons, minimum and maximum, differences.
    let mut blend = vec![
        form(14, 4, 0, 200),
        xform(31, 4, 9, 0, 467, 0),
        form(15, 3, 0, FLOATS >> 16),
    ];
    blend.extend([
        form(48, 1, 3, 0),
        form(48, 2, 3, 4),
        fs(20, 3, 1, 2, 0),
        63 << 26 | 4 << 21 | 3 << 16 | 2 << 11 | 1 << 6 | 23 << 1,
        xform(63, 0, 4, 5, 0, 0),
        jump(4, 1, 8, 10),
        xform(63, 5, 0, 4, 72, 0),
        fs(25, 6, 4, 0, 10),
        fs(21, 6, 6, 11, 0),
        form(52, 6, 3, 8),
        form(14, 3, 3, 4),
        jump(16, 0, 14, 3),
    ]);
    end(&mut blend);
    vec![
        ("table look-up", sum),
        ("calls and frames", calls),
        ("scalar vectors", scalar),
        ("paired vectors", pairs),
        ("choices", blend),
    ]
}
#[test]
#[ignore = "measures the speed"]
fn speed_of_typical_loops() {
    for place in [DATA, MEM1.0 + 0x10_0000] {
        eprintln!("data at {place:x}");
        speed(place);
    }
}
fn speed(place: u32) {
    let Some(mut bench) = Bench::placed([place, place + 0x10_0000], true) else {
        return;
    };
    let [data, floats] = bench.places;
    assert!(bench.a.mem.complete());
    for (name, code) in kernels() {
        // The results have to be those of the interpreter.
        assert_eq!(bench.check(5, &code, 100_000, true), None, "{name}");
        let mut rates = [0f64; 2];
        for (i, rate) in rates.iter_mut().enumerate() {
            let m = &mut bench.a;
            let count = if i == 0 { 3_000_000 } else { 600_000_000 };
            for f in 0..32 {
                m.cpu.fpr[f] = [(0.5 + f as f64 / 64.).to_bits(); 2];
            }
            m.cpu.pc = CODE;
            m.cpu.gpr[20] = data;
            m.cpu.gpr[21] = data + 0x8000;
            m.cpu.fpscr = 0;
            m.mem.cycles = 0;
            m.mem.fault = None;
            m.mem
                .put(
                    CODE,
                    &code
                        .iter()
                        .map(|&w| match w {
                            w if w >> 26 != 15 => w,
                            w if w & 0xffff == DATA >> 16 => w & !0xffff | data >> 16,
                            w if w & 0xffff == FLOATS >> 16 => w & !0xffff | floats >> 16,
                            w => w,
                        })
                        .flat_map(u32::to_be_bytes)
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            for at in 0..0x4000 {
                m.mem.set(floats + at * 4, (at as f32 / 1000.).to_bits());
            }
            bench.jit.clear();
            bench.jit.heat.fill(0);
            let start = std::time::Instant::now();
            // The usual time of a core.
            while m.mem.cycles < count {
                let end = m.mem.cycles + 6000;
                if i == 0 {
                    interpret(m, end)
                } else {
                    bench.jit.run(&mut m.cpu, &mut m.mem, end, false)
                }
                assert_eq!(m.mem.cycles, end, "{name}");
            }
            *rate = m.mem.cycles as f64 / start.elapsed().as_secs_f64() / 1e6;
        }
        eprintln!(
            "{name}: {:.0} M/s, interpreter {:.0} M/s",
            rates[1], rates[0]
        );
    }
}
