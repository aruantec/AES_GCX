//! GameCube DSP interpreter for programs that a boot task uploads to IRAM.
//!
//! Instruction set, registers, memory map, mailboxes, DMA and accelerator follow
//! the GameCube DSP User's Manual (Duddie, 2005, GNU FDL), used only as
//! instruction-set documentation. The boot task mails follow YAGCD section 5.6.2.4
//! (https://hitmen.c02.at/files/yagcd/yagcd/chap5.html). A small loader takes
//! the place of the internal boot ROM. IROM and COEF contents are unavailable:
//! reads return zero and execution in IROM halts the DSP.
//!
//! Assumptions not stated in the manual, reported once with GCX_TRACE_DSP when
//! a program depends on them:
//! - Flags: S is bit 39, Z a zero result, AS a result outside signed 32 bits,
//!   TB equal bits 31 and 30. An addition carries when the unsigned 40-bit
//!   result is below the first operand; a subtraction when it is not above it.
//! - With SU set, operands read from $axX.l are unsigned; others stay signed.
//! - Writing a stack register pushes and reading one pops.
//! - Address registers use plain 16-bit arithmetic. Wrap registers other than
//!   0xffff are reported.
//! - External interrupts need EIE, accelerator and stack exceptions need IE.
//! - Accelerator ADPCM matches the AX rule in ax.rs. PCM applies GAIN only when
//!   it is nonzero.
//! - One instruction per DSP cycle and one DSP cycle per six CPU cycles.
use std::sync::Arc;

const C: u16 = 1;
const O: u16 = 2;
const Z: u16 = 4;
const S: u16 = 8;
const AS: u16 = 0x10;
const TB: u16 = 0x20;
const LZ: u16 = 0x40;
const OS: u16 = 0x80;
const IE: u16 = 0x200;
const EIE: u16 = 0x800;
const AM: u16 = 0x2000;
const SXM: u16 = 0x4000;
const SU: u16 = 0x8000;
const RESULT: u16 = C | O | Z | S | AS | TB;
const MIN40: i64 = -(1 << 39);

// One-time diagnostics.
const IROM: u32 = 0;
const COEF: u32 = 1;
const UNMAPPED: u32 = 2;
const WRAP: u32 = 3;
const STACK: u32 = 4;
const OPCODE: u32 = 5;
const BOOT: u32 = 6;
const ACCEL: u32 = 7;
const NOTES: [&str; 8] = [
    "IROM access",
    "COEF read",
    "unmapped data address",
    "wrap register in use",
    "stack overflow or underflow",
    "unknown opcode",
    "unknown boot mail",
    "accelerator write without the write bit",
];

fn trace_dsp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GCX_TRACE_DSP").is_some())
}
fn sext40(v: i64) -> i64 {
    (v << 24) >> 24
}
fn u40(v: i64) -> u64 {
    v as u64 & ((1 << 40) - 1)
}
fn sext16(v: u16) -> i64 {
    v as i16 as i64
}
fn clip(v: i64) -> i16 {
    v.clamp(-32768, 32767) as i16
}
/// Instructions with a second word.
fn long(op: u16) -> bool {
    match op {
        0x0060..=0x009f | 0x00c0..=0x00ff | 0x0290..=0x029f | 0x02b0..=0x02bf => true,
        0x0200..=0x03ff => matches!(op & 0xff, 0x00 | 0x20 | 0x40 | 0x60 | 0x80 | 0xa0 | 0xc0),
        _ => matches!(op >> 8, 0x11 | 0x16),
    }
}

/// Main memory and ARAM for DMA and the accelerator.
pub(crate) struct Mem<'a> {
    pub ram: &'a mut [u8],
    pub aram: &'a mut Arc<Vec<u8>>,
}

#[derive(Clone, Copy, Default)]
struct Stack {
    data: [u16; 8],
    len: usize,
}

/// Parallel load/store work of an extended opcode, read from the state
/// before the main operation and applied after it.
#[derive(Default)]
struct Ext {
    set: [(usize, u16); 2],
    sets: usize,
    store: Option<(u16, u16)>,
    steps: [(usize, u8); 2],
    nsteps: usize,
}
impl Ext {
    fn set(&mut self, r: usize, v: u16) {
        self.set[self.sets] = (r, v);
        self.sets += 1;
    }
    /// Kind 0 increments, 1 decrements, 2 adds the matching index register.
    fn step(&mut self, ar: usize, kind: u8) {
        self.steps[self.nsteps] = (ar, kind);
        self.nsteps += 1;
    }
}

pub(crate) struct Dsp {
    imem: Box<[u16; 0x1000]>,
    dmem: Box<[u16; 0x1000]>,
    pub pc: u16,
    ar: [u16; 4],
    ix: [u16; 4],
    wr: [u16; 4],
    st: [Stack; 4],
    ac: [i64; 2],
    axl: [u16; 2],
    axh: [u16; 2],
    config: u16,
    sr: u16,
    prod: [u16; 4],
    rep: u16,
    rep_pc: u16,
    pending: u8,
    hw: [u16; 256],
    dmb_hi: u16,
    pub running: bool,
    pub halted: bool,
    pub cmb: u32,
    pub cmb_full: bool,
    pub dmb: u32,
    pub dmb_full: bool,
    pub irq_cpu: bool,
    boot: [u32; 4],
    boot_cmd: u32,
    pub time: u64,
    warned: u32,
}

impl Dsp {
    pub fn new(time: u64) -> Self {
        let mut d = Self {
            imem: Box::new([0; 0x1000]),
            dmem: Box::new([0; 0x1000]),
            pc: 0,
            ar: [0; 4],
            ix: [0; 4],
            wr: [0xffff; 4],
            st: [Stack::default(); 4],
            ac: [0; 2],
            axl: [0; 2],
            axh: [0; 2],
            config: 0xff,
            sr: 0,
            prod: [0; 4],
            rep: 0,
            rep_pc: 0,
            pending: 0,
            hw: [0; 256],
            dmb_hi: 0,
            running: false,
            halted: true,
            cmb: 0,
            cmb_full: false,
            dmb: 0,
            dmb_full: false,
            irq_cpu: false,
            boot: [0; 4],
            boot_cmd: 0,
            time,
            warned: 0,
        };
        d.registers_reset();
        d
    }
    fn registers_reset(&mut self) {
        self.ar = [0; 4];
        self.ix = [0; 4];
        self.wr = [0xffff; 4];
        self.st = [Stack::default(); 4];
        self.ac = [0; 2];
        self.axl = [0; 2];
        self.axh = [0; 2];
        self.config = 0xff;
        self.sr = 0;
        self.prod = [0; 4];
        self.rep = 0;
        self.pending = 0;
    }
    fn note(&mut self, what: u32, value: u32) {
        if self.warned & (1 << what) == 0 {
            self.warned |= 1 << what;
            if trace_dsp() {
                eprintln!(
                    "dsp: {} {value:#x} at pc {:04x}",
                    NOTES[what as usize], self.pc
                );
            }
        }
    }
    pub fn active(&self) -> bool {
        self.running && !self.halted
    }
    /// DSPCR reset: back to the boot loader with an empty mailbox.
    pub fn reset(&mut self) {
        self.running = false;
        self.cmb_full = false;
        self.dmb_full = false;
        self.irq_cpu = false;
        self.boot_cmd = 0;
        self.registers_reset();
    }
    /// The CPU sets or clears DSPCR HALT. Without a loaded program the boot
    /// ROM loader announces itself after the unhalt.
    pub fn set_halt(&mut self, halted: bool) {
        if self.halted && !halted && !self.running {
            self.dmb = 0x0071_feed;
            self.dmb_full = true;
        }
        self.halted = halted;
    }
    /// DSPCR PIINT.
    pub fn interrupt(&mut self) {
        self.pending |= 0x80;
    }
    /// A CPU mail. Returns true when the boot loader consumed it at once.
    pub fn cpu_mail(&mut self, mail: u32, ram: &[u8]) -> bool {
        if self.running {
            self.cmb = mail & 0x7fff_ffff;
            self.cmb_full = true;
            return false;
        }
        if self.boot_cmd == 0 {
            if mail >> 16 == 0x80f3 {
                self.boot_cmd = mail;
            } else {
                self.note(BOOT, mail);
            }
            return true;
        }
        match std::mem::take(&mut self.boot_cmd) {
            0x80f3_a001 => self.boot[0] = mail,
            0x80f3_c002 => self.boot[1] = mail,
            0x80f3_a002 => self.boot[2] = mail,
            0x80f3_b002 => self.boot[3] = mail,
            0x80f3_d001 => self.start(mail as u16, ram),
            other => self.note(BOOT, other),
        }
        true
    }
    /// Copy the task's IRAM image and start at its vector.
    fn start(&mut self, vector: u16, ram: &[u8]) {
        let [source, iram, len, dram] = self.boot;
        if dram != 0 {
            self.note(BOOT, dram);
        }
        let source = (source & 0x01ff_ffff) as usize;
        for i in 0..len as usize / 2 {
            let at = source + 2 * i;
            if let Some(b) = ram.get(at..at + 2) {
                self.imem[(iram as usize + i) & 0xfff] = u16::from_be_bytes([b[0], b[1]]);
            }
        }
        self.registers_reset();
        self.pc = vector;
        self.running = true;
    }
    /// Execute up to the CPU cycle `now`.
    pub fn run(&mut self, now: u64, mem: &mut Mem) {
        let steps = now.saturating_sub(self.time) / 6;
        self.time += steps * 6;
        for _ in 0..steps {
            if !self.active() {
                break;
            }
            self.step(mem);
        }
    }

    fn step(&mut self, mem: &mut Mem) {
        if self.rep == 0 && self.pending != 0 {
            self.exception();
        }
        let pc = self.pc;
        if pc >= 0x8000 {
            self.note(IROM, pc as u32);
            self.halted = true;
            return;
        }
        let op = self.imem[pc as usize & 0xfff];
        self.exec(op, mem);
        if self.rep != 0 && pc == self.rep_pc {
            self.rep -= 1;
            if self.rep != 0 {
                self.pc = pc;
                return;
            }
        }
        if self.st[2].len > 0 && pc == self.top(2) {
            let count = self.top(3);
            if count > 1 {
                self.set_top(3, count - 1);
                self.pc = self.top(0);
            } else {
                self.pop(0);
                self.pop(2);
                self.pop(3);
            }
        }
    }
    fn exception(&mut self) {
        for n in [1u8, 3, 4, 5, 7] {
            if self.pending & (1 << n) == 0 {
                continue;
            }
            let enabled = if n == 7 {
                self.sr & EIE != 0
            } else {
                self.sr & IE != 0
            };
            if enabled {
                self.pending &= !(1 << n);
                let (pc, sr) = (self.pc, self.sr);
                self.push(0, pc);
                self.push(1, sr);
                self.pc = n as u16 * 2;
                return;
            }
        }
    }

    // Stacks: call 8 deep, data and loop stacks 4 deep.
    fn push(&mut self, n: usize, v: u16) {
        let cap = if n == 0 { 8 } else { 4 };
        let s = &mut self.st[n];
        if s.len < cap {
            s.data[s.len] = v;
            s.len += 1;
        } else {
            self.pending |= 2;
            self.note(STACK, n as u32);
        }
    }
    fn pop(&mut self, n: usize) -> u16 {
        let s = &mut self.st[n];
        if s.len == 0 {
            self.pending |= 2;
            self.note(STACK, n as u32);
            return 0;
        }
        s.len -= 1;
        s.data[s.len]
    }
    fn top(&self, n: usize) -> u16 {
        let s = &self.st[n];
        if s.len == 0 { 0 } else { s.data[s.len - 1] }
    }
    fn set_top(&mut self, n: usize, v: u16) {
        let s = &mut self.st[n];
        if s.len > 0 {
            s.data[s.len - 1] = v;
        }
    }

    fn mid(&self, d: usize) -> u16 {
        (self.ac[d] >> 16) as u16
    }
    /// Register file view. Stack registers pop. Middle accumulator reads
    /// saturate in 40-bit mode when `saturate` is set.
    fn reg(&mut self, r: usize, saturate: bool) -> u16 {
        match r {
            0..=3 => self.ar[r],
            4..=7 => self.ix[r - 4],
            8..=11 => self.wr[r - 8],
            12..=15 => self.pop(r - 12),
            16 | 17 => (self.ac[r - 16] >> 32) as i8 as i16 as u16,
            18 => self.config & 0xff,
            19 => self.sr,
            20..=23 => self.prod[r - 20],
            24 | 25 => self.axl[r - 24],
            26 | 27 => self.axh[r - 26],
            28 | 29 => self.ac[r - 28] as u16,
            _ => {
                let a = self.ac[r - 30];
                if saturate && self.sr & SXM != 0 && a != a as i32 as i64 {
                    if a < 0 { 0x8000 } else { 0x7fff }
                } else {
                    (a >> 16) as u16
                }
            }
        }
    }
    fn set_reg(&mut self, r: usize, v: u16) {
        match r {
            0..=3 => self.ar[r] = v,
            4..=7 => self.ix[r - 4] = v,
            8..=11 => {
                if v != 0xffff {
                    self.note(WRAP, v as u32);
                }
                self.wr[r - 8] = v
            }
            12..=15 => self.push(r - 12, v),
            16 | 17 => {
                let a = &mut self.ac[r - 16];
                *a = (*a & 0xffff_ffff) | ((v as i8 as i64) << 32)
            }
            18 => self.config = v & 0xff,
            19 => self.sr = v & !0x100,
            20 | 21 | 23 => self.prod[r - 20] = v,
            22 => self.prod[2] = v & 0xff,
            24 | 25 => self.axl[r - 24] = v,
            26 | 27 => self.axh[r - 26] = v,
            28 | 29 => {
                let a = &mut self.ac[r - 28];
                *a = (*a & !0xffff) | v as i64
            }
            _ => {
                let a = &mut self.ac[r - 30];
                *a = if self.sr & SXM != 0 {
                    sext16(v) << 16
                } else {
                    sext40((*a & !0xffff_0000) | ((v as i64) << 16))
                }
            }
        }
    }

    fn ar_add(&mut self, n: usize, delta: u16) {
        if self.wr[n] != 0xffff {
            self.note(WRAP, n as u32);
        }
        self.ar[n] = self.ar[n].wrapping_add(delta);
    }
    fn ar_step(&mut self, n: usize, kind: u8) {
        let delta = match kind {
            0 => 1,
            1 => 0xffff,
            _ => self.ix[n],
        };
        self.ar_add(n, delta);
    }

    fn fetch(&mut self, a: u16) -> u16 {
        if a >= 0x8000 {
            self.note(IROM, a as u32);
            return 0;
        }
        self.imem[a as usize & 0xfff]
    }
    fn imm(&mut self) -> u16 {
        let v = self.fetch(self.pc);
        self.pc = self.pc.wrapping_add(1);
        v
    }
    fn dread(&mut self, a: u16, mem: &mut Mem) -> u16 {
        match a {
            0..=0x0fff => self.dmem[a as usize],
            0x1000..=0x17ff => {
                self.note(COEF, a as u32);
                0
            }
            0xff00..=0xffff => self.hw_read(a as u8, mem),
            _ => {
                self.note(UNMAPPED, a as u32);
                0
            }
        }
    }
    fn dwrite(&mut self, a: u16, v: u16, mem: &mut Mem) {
        match a {
            0..=0x0fff => self.dmem[a as usize] = v,
            0xff00..=0xffff => self.hw_write(a as u8, v, mem),
            _ => self.note(UNMAPPED, a as u32),
        }
    }

    fn hw_read(&mut self, a: u8, mem: &mut Mem) -> u16 {
        match a {
            0xc9 => self.hw[0xc9] & 3,
            0xd3 => self.accel_raw(mem),
            0xdd => self.accel_sample(mem),
            0xfc => (u16::from(self.dmb_full) << 15) | ((self.dmb >> 16) as u16 & 0x7fff),
            0xfd => self.dmb as u16,
            0xfe => (u16::from(self.cmb_full) << 15) | ((self.cmb >> 16) as u16 & 0x7fff),
            0xff => {
                self.cmb_full = false;
                self.cmb as u16
            }
            _ => self.hw[a as usize],
        }
    }
    fn hw_write(&mut self, a: u8, v: u16, mem: &mut Mem) {
        match a {
            0xcb => self.dma(v, mem),
            0xd3 => self.accel_write(v, mem),
            0xfb => {
                if v & 1 != 0 {
                    self.irq_cpu = true
                }
            }
            0xfc => self.dmb_hi = v & 0x7fff,
            0xfd => {
                self.dmb = ((self.dmb_hi as u32) << 16) | v as u32;
                self.dmb_full = true;
            }
            0xfe | 0xff => {}
            _ => self.hw[a as usize] = v,
        }
    }
    /// DSBL starts a transfer that completes at once.
    fn dma(&mut self, bytes: u16, mem: &mut Mem) {
        let ctrl = self.hw[0xc9];
        let dsp = self.hw[0xcd];
        let main = ((self.hw[0xce] as usize) << 16 | self.hw[0xcf] as usize) & 0x01ff_ffff;
        for i in 0..bytes as usize / 2 {
            let at = main + 2 * i;
            let Some(b) = mem.ram.get_mut(at..at + 2) else {
                break;
            };
            let addr = dsp.wrapping_add(i as u16) as usize;
            let local = if ctrl & 2 != 0 {
                &mut self.imem[addr & 0xfff]
            } else if addr < 0x1000 {
                &mut self.dmem[addr]
            } else {
                continue;
            };
            if ctrl & 1 == 0 {
                *local = u16::from_be_bytes([b[0], b[1]]);
            } else {
                b.copy_from_slice(&local.to_be_bytes());
            }
        }
    }

    fn accel_reg(&self, hi: usize) -> u32 {
        (self.hw[hi] as u32) << 16 | self.hw[hi + 1] as u32
    }
    fn set_accel_current(&mut self, v: u32) {
        self.hw[0xd8] = (v >> 16) as u16;
        self.hw[0xd9] = v as u16;
    }
    /// Advance ACCA; past ACEA it restarts at ACSA and raises `exception`.
    fn accel_advance(&mut self, exception: u8) {
        let next = self.accel_reg(0xd8).wrapping_add(1);
        if next & 0x7fff_ffff > self.accel_reg(0xd6) & 0x7fff_ffff {
            self.set_accel_current(self.accel_reg(0xd4));
            self.pending |= 1 << exception;
        } else {
            self.set_accel_current(next);
        }
    }
    fn aram_read(mem: &Mem, size: u16, pos: usize) -> u16 {
        match size {
            0 => mem.aram.get(pos / 2).map_or(0, |&b| {
                u16::from(if pos & 1 == 0 { b >> 4 } else { b & 15 })
            }),
            1 => mem.aram.get(pos).map_or(0, |&b| b as u16),
            _ => mem
                .aram
                .get(2 * pos..2 * pos + 2)
                .map_or(0, |b| u16::from_be_bytes([b[0], b[1]])),
        }
    }
    fn accel_raw(&mut self, mem: &mut Mem) -> u16 {
        let pos = (self.accel_reg(0xd8) & 0x7fff_ffff) as usize;
        let v = Self::aram_read(mem, self.hw[0xd1] & 3, pos);
        self.accel_advance(3);
        v
    }
    fn accel_write(&mut self, v: u16, mem: &mut Mem) {
        let cur = self.accel_reg(0xd8);
        if cur & 0x8000_0000 == 0 {
            self.note(ACCEL, cur);
            return;
        }
        let at = (cur & 0x7fff_ffff) as usize * 2;
        if let Some(b) = Arc::make_mut(mem.aram).get_mut(at..at + 2) {
            b.copy_from_slice(&v.to_be_bytes());
        }
        self.accel_advance(4);
    }
    fn accel_sample(&mut self, mem: &mut Mem) -> u16 {
        let format = self.hw[0xd1];
        let mode = format >> 2 & 3;
        let yn1 = self.hw[0xdb] as i16 as i64;
        let yn2 = self.hw[0xdc] as i16 as i64;
        let y = if mode == 0 {
            let mut pos = (self.accel_reg(0xd8) & 0x7fff_ffff) as usize;
            if pos % 16 < 2 {
                self.hw[0xda] = Self::aram_read(mem, 1, pos / 2);
                pos = (pos & !15) + 2;
                let top = self.accel_reg(0xd8) & 0x8000_0000;
                self.set_accel_current(top | pos as u32);
            }
            let ps = self.hw[0xda];
            let nibble = Self::aram_read(mem, 0, pos) as u8;
            let residual = (((nibble << 4) as i8 >> 4) as i64) << (ps & 15);
            let k = 0xa0 + ((ps >> 4 & 7) * 2) as usize;
            let pred = sext16(self.hw[k]) * yn1 + sext16(self.hw[k + 1]) * yn2;
            clip(residual + ((pred + 1024) >> 11))
        } else {
            let raw = if mode & 1 != 0 {
                sext16(self.hw[0xdf])
            } else {
                let pos = (self.accel_reg(0xd8) & 0x7fff_ffff) as usize;
                match format & 3 {
                    1 => ((Self::aram_read(mem, 1, pos) as u8 as i8) as i64) << 8,
                    2 => Self::aram_read(mem, 2, pos) as i16 as i64,
                    _ => ((((Self::aram_read(mem, 0, pos) as u8) << 4) as i8 >> 4) as i64) << 12,
                }
            };
            let gain = self.hw[0xde] as i64;
            let shift = match format >> 4 & 3 {
                0 => 11,
                1 => 0,
                _ => 16,
            };
            clip(if gain == 0 {
                raw
            } else {
                (raw * gain) >> shift
            })
        };
        self.hw[0xdc] = self.hw[0xdb];
        self.hw[0xdb] = y as u16;
        if mode != 1 {
            self.accel_advance(5);
        }
        y as u16
    }

    // Arithmetic helpers.
    fn result_flags(&mut self, r: i64, carry: bool, overflow: bool) {
        let mut sr = self.sr & !RESULT;
        if r == 0 {
            sr |= Z
        }
        if r < 0 {
            sr |= S
        }
        if r != r as i32 as i64 {
            sr |= AS
        }
        if (r >> 30 & 1) == (r >> 31 & 1) {
            sr |= TB
        }
        if carry {
            sr |= C
        }
        if overflow {
            sr |= O | OS
        }
        self.sr = sr;
    }
    fn logic_flags(&mut self, r: i64) {
        self.result_flags(r, false, false)
    }
    fn add(&mut self, a: i64, b: i64) -> i64 {
        let r = sext40(a.wrapping_add(b));
        let carry = u40(r) < u40(a);
        self.result_flags(r, carry, (a ^ r) & (b ^ r) < 0);
        r
    }
    fn sub(&mut self, a: i64, b: i64) -> i64 {
        let r = sext40(a.wrapping_sub(b));
        let carry = u40(a) >= u40(r);
        self.result_flags(r, carry, (a ^ b) & (a ^ r) < 0);
        r
    }
    fn cond(&self, cc: u16) -> bool {
        let f = |bit| self.sr & bit != 0;
        match cc & 15 {
            0 => f(O) == f(S),
            1 => f(O) != f(S),
            2 => f(O) == f(S) && !f(Z),
            3 => f(O) != f(S) || f(Z),
            4 => !f(Z),
            5 => f(Z),
            6 => !f(C),
            7 => f(C),
            8 => !f(AS),
            9 => f(AS),
            10 => (f(AS) || f(TB)) && !f(Z),
            11 => (!f(AS) && !f(TB)) || f(Z),
            12 => !f(LZ),
            13 => f(LZ),
            14 => f(O),
            _ => true,
        }
    }
    fn mul(&self, a: u16, a_low: bool, b: u16, b_low: bool) -> i64 {
        let unsigned = self.sr & SU != 0;
        let x = if unsigned && a_low {
            a as i64
        } else {
            sext16(a)
        };
        let y = if unsigned && b_low {
            b as i64
        } else {
            sext16(b)
        };
        let p = x * y;
        if self.sr & AM == 0 { p * 2 } else { p }
    }
    fn product(&self) -> i64 {
        let [l, m1, h, m2] = self.prod.map(|v| v as i64);
        sext40(((h & 0xff) << 32) + ((m1 + m2) << 16) + l)
    }
    fn set_product(&mut self, v: i64) {
        self.prod = [v as u16, (v >> 16) as u16, (v >> 32) as u16 & 0xff, 0];
    }
    fn ax(&self, s: usize) -> i64 {
        (sext16(self.axh[s]) << 16) | self.axl[s] as i64
    }
    /// Logical operation on $acD.m with flags from the whole accumulator.
    fn logic_mid(&mut self, d: usize, f: impl Fn(u16) -> u16, flags: bool) {
        let m = f(self.mid(d));
        self.ac[d] = sext40((self.ac[d] & !0xffff_0000) | ((m as i64) << 16));
        if flags {
            self.logic_flags(self.ac[d]);
        }
    }
    /// Shift by a signed amount from a register (bit 6 selects right).
    fn shift_by(&mut self, d: usize, v: u16, arithmetic: bool) {
        let a = self.ac[d];
        let r = if v & 64 != 0 {
            if v & 63 == 0 {
                a
            } else {
                let n = 64 - (v & 63) as u32;
                if arithmetic {
                    a >> n.min(63)
                } else {
                    u40(a).checked_shr(n).unwrap_or(0) as i64
                }
            }
        } else {
            sext40(a.checked_shl((v & 63) as u32).unwrap_or(0))
        };
        self.ac[d] = sext40(r);
        self.logic_flags(self.ac[d]);
    }
    /// Move the old product to $acR in a multiply-and-move.
    fn product_to(&mut self, r: usize, kind: u16, old: i64) {
        self.ac[r] = match kind {
            1 => old & !0xffff,
            2 => {
                let v = sext40(self.ac[r].wrapping_add(old));
                let carry = u40(v) < u40(self.ac[r]);
                self.ac[r] = v;
                self.result_flags(v, carry, false);
                return;
            }
            _ => old,
        };
        self.logic_flags(self.ac[r]);
    }

    fn exec(&mut self, op: u16, mem: &mut Mem) {
        self.pc = self.pc.wrapping_add(1);
        match op >> 12 {
            0 => self.exec0(op, mem),
            1 => self.exec1(op, mem),
            2 => self.exec2(op, mem),
            top => {
                let x = if top == 3 { op & 0x7f } else { op & 0xff };
                let ext = self.ext_prepare(x as u8, mem);
                self.arith(op);
                self.ext_commit(ext, mem);
            }
        }
    }
    fn exec0(&mut self, op: u16, mem: &mut Mem) {
        let d1 = (op >> 8) as usize & 1;
        match op {
            0x0000 => {}
            0x0004..=0x000b => self.ar_step(op as usize & 3, if op < 8 { 1 } else { 0 }),
            0x000c..=0x000f => {
                let d = op as usize & 3;
                self.ar_add(d, self.ix[d].wrapping_neg())
            }
            0x0010..=0x001f => self.ar_add(op as usize & 3, self.ix[(op >> 2) as usize & 3]),
            0x0021 => self.halted = true,
            0x0040..=0x005f => {
                let n = self.reg(op as usize & 31, true);
                self.start_repeat(n)
            }
            0x0060..=0x007f => {
                let n = self.reg(op as usize & 31, true);
                let end = self.imm();
                self.start_block(n, end)
            }
            0x0080..=0x009f => {
                let v = self.imm();
                self.set_reg(op as usize & 31, v)
            }
            0x00c0..=0x00df => {
                let m = self.imm();
                let v = self.dread(m, mem);
                self.set_reg(op as usize & 31, v)
            }
            0x00e0..=0x00ff => {
                let m = self.imm();
                let v = self.reg(op as usize & 31, true);
                self.dwrite(m, v, mem)
            }
            0x0200..=0x03ff => self.exec02(op),
            0x0400..=0x05ff => {
                let a = self.ac[d1];
                self.ac[d1] = self.add(a, (op as i8 as i64) << 16)
            }
            0x0600..=0x07ff => {
                let a = self.ac[d1];
                self.sub(a, (op as i8 as i64) << 16);
            }
            0x0800..=0x0fff => self.set_reg(0x18 + (op >> 8) as usize % 8, op as i8 as i16 as u16),
            _ => self.note(OPCODE, op as u32),
        }
    }
    fn exec02(&mut self, op: u16) {
        let d = (op >> 8) as usize & 1;
        let low = op & 0xff;
        match low {
            0x00 | 0x20 | 0x40 | 0x60 | 0x80 | 0xa0 | 0xc0 => {
                let i = self.imm();
                let a = self.ac[d];
                match low {
                    0x00 => self.ac[d] = self.add(a, sext16(i) << 16),
                    0x20 => self.logic_mid(d, |m| m ^ i, true),
                    0x40 => self.logic_mid(d, |m| m & i, true),
                    0x60 => self.logic_mid(d, |m| m | i, true),
                    0x80 => {
                        self.sub(a, sext16(i) << 16);
                    }
                    _ => {
                        let m = self.mid(d) & i;
                        let set = if low == 0xa0 { m == 0 } else { m == i };
                        self.sr = if set { self.sr | LZ } else { self.sr & !LZ };
                    }
                }
            }
            0x10..=0x1f => {
                let s = op as usize & 3;
                let v = self.fetch(self.ar[s]);
                self.set_reg(0x1e + d, v);
                match op >> 2 & 3 {
                    0 => {}
                    1 => self.ar_step(s, 1),
                    2 => self.ar_step(s, 0),
                    _ => self.ar_step(s, 2),
                }
            }
            _ if d == 0 => match low {
                0x70..=0x7f => {
                    if !self.cond(op) {
                        let next = self.fetch(self.pc);
                        self.pc = self.pc.wrapping_add(if long(next) { 2 } else { 1 });
                    }
                }
                0x90..=0x9f => {
                    let a = self.imm();
                    if self.cond(op) {
                        self.pc = a
                    }
                }
                0xb0..=0xbf => {
                    let a = self.imm();
                    if self.cond(op) {
                        let ret = self.pc;
                        self.push(0, ret);
                        self.pc = a
                    }
                }
                0xca | 0xcb => {
                    let v = self.mid(1);
                    self.shift_by(0, v, low == 0xcb)
                }
                0xd0..=0xdf => {
                    if self.cond(op) {
                        self.pc = self.pop(0)
                    }
                }
                0xf0..=0xff => {
                    if self.cond(op) {
                        self.sr = self.pop(1) & !0x100;
                        self.pc = self.pop(0)
                    }
                }
                _ => self.note(OPCODE, op as u32),
            },
            _ => self.note(OPCODE, op as u32),
        }
    }
    fn start_repeat(&mut self, n: u16) {
        if n == 0 {
            let next = self.fetch(self.pc);
            self.pc = self.pc.wrapping_add(if long(next) { 2 } else { 1 });
        } else {
            self.rep = n;
            self.rep_pc = self.pc;
        }
    }
    fn start_block(&mut self, n: u16, end: u16) {
        if n == 0 {
            self.pc = end.wrapping_add(1);
        } else {
            let start = self.pc;
            self.push(0, start);
            self.push(2, end);
            self.push(3, n);
        }
    }
    fn exec1(&mut self, op: u16, mem: &mut Mem) {
        match op >> 8 & 15 {
            0 => self.start_repeat(op & 0xff),
            1 => {
                let end = self.imm();
                self.start_block(op & 0xff, end)
            }
            2 => self.sr &= !(1 << ((op & 7) + 6)),
            3 => self.sr |= 1 << ((op & 7) + 6),
            4 | 5 => {
                let r = (op >> 8) as usize & 1;
                let i = (op & 63) as u32;
                let a = self.ac[r];
                self.ac[r] = match op >> 6 & 3 {
                    0 | 2 => sext40(a.checked_shl(i).unwrap_or(0)),
                    1 if i != 0 => u40(a) as i64 >> (64 - i),
                    3 if i != 0 => a >> (64 - i),
                    _ => a,
                };
                self.ac[r] = sext40(self.ac[r]);
                self.logic_flags(self.ac[r]);
            }
            6 => {
                let v = self.imm();
                self.dwrite(0xff00 | (op & 0xff), v, mem)
            }
            7 => {
                if self.cond(op) {
                    let target = self.reg((op >> 5) as usize & 7, false);
                    if op & 0x10 != 0 {
                        let ret = self.pc;
                        self.push(0, ret);
                    }
                    self.pc = target;
                }
            }
            8 | 9 => {
                let s = (op >> 5) as usize & 3;
                let v = self.dread(self.ar[s], mem);
                self.set_reg(op as usize & 31, v);
                match op >> 7 & 3 {
                    0 => {}
                    1 => self.ar_step(s, 1),
                    2 => self.ar_step(s, 0),
                    _ => self.ar_step(s, 2),
                }
            }
            10 | 11 => {
                let d = (op >> 5) as usize & 3;
                let v = self.reg(op as usize & 31, true);
                self.dwrite(self.ar[d], v, mem);
                match op >> 7 & 3 {
                    0 => {}
                    1 => self.ar_step(d, 1),
                    2 => self.ar_step(d, 0),
                    _ => self.ar_step(d, 2),
                }
            }
            _ => {
                let v = self.reg(op as usize & 31, true);
                self.set_reg((op >> 5) as usize & 31, v)
            }
        }
    }
    fn exec2(&mut self, op: u16, mem: &mut Mem) {
        let addr = (self.config << 8) | (op & 0xff);
        match op >> 8 & 15 {
            0..=7 => {
                let v = self.dread(addr, mem);
                self.set_reg(0x18 + (op >> 8) as usize % 8, v)
            }
            8 | 9 => {
                let v = self.reg(16 + (op >> 8) as usize % 2, false);
                self.dwrite(addr, v, mem)
            }
            10 | 11 => self.note(OPCODE, op as u32),
            _ => {
                let v = self.reg(0x1c + (op >> 8) as usize % 4, true);
                self.dwrite(addr, v, mem)
            }
        }
    }

    /// Opcodes 0x3000-0xffff. Extended work is handled by the caller.
    fn arith(&mut self, op: u16) {
        let b8 = (op >> 8) as usize & 1;
        let b9 = (op >> 9) as usize & 1;
        let b11 = (op >> 11) as usize & 1;
        let b12 = (op >> 12) as usize & 1;
        match op >> 12 {
            3 => {
                let (d, s) = (b8, b9);
                let other = self.mid(1 - d);
                let axh = self.axh[s];
                let shift = op & 0x80 != 0;
                match (op >> 10 & 3, shift) {
                    (0, false) => self.logic_mid(d, |m| m ^ axh, true),
                    (0, true) if s == 0 => self.logic_mid(d, |m| m ^ other, true),
                    (0, true) => self.logic_mid(d, |m| !m, true),
                    (1, false) => self.logic_mid(d, |m| m & axh, true),
                    (1, true) => self.shift_by(d, axh, false),
                    (2, false) => self.logic_mid(d, |m| m | axh, true),
                    (2, true) => self.shift_by(d, axh, true),
                    (_, false) if s == 0 => self.logic_mid(d, |m| m & other, true),
                    (_, false) => self.logic_mid(d, |m| m | other, false),
                    (_, true) => self.shift_by(d, other, s == 1),
                }
            }
            4..=6 => {
                let d = b8;
                let source = match op >> 10 & 3 {
                    0 | 1 => sext16(self.reg(0x18 + (op >> 9) as usize % 4, false)) << 16,
                    2 => self.ax(b9),
                    _ if b9 == 0 => self.ac[1 - d],
                    _ => self.product(),
                };
                let a = self.ac[d];
                self.ac[d] = match op >> 12 {
                    4 => self.add(a, source),
                    5 => self.sub(a, source),
                    _ => {
                        self.logic_flags(source);
                        if op >> 9 & 7 == 6 {
                            self.sr &= !AS;
                        }
                        source
                    }
                };
            }
            7 => {
                let d = b8;
                let a = self.ac[d];
                self.ac[d] = match op >> 9 & 7 {
                    0 | 1 => self.add(a, self.axl[b9] as i64),
                    2 => self.add(a, 0x10000),
                    3 => self.add(a, 1),
                    4 => self.sub(a, 0x10000),
                    5 => self.sub(a, 1),
                    6 => {
                        let r = sext40(a.wrapping_neg());
                        self.result_flags(r, a == 0, a == MIN40);
                        r
                    }
                    _ => {
                        let r = sext40(self.product().wrapping_neg());
                        self.logic_flags(r);
                        r
                    }
                };
            }
            8 => match op >> 8 & 15 {
                0 | 8 => {}
                1 | 9 => {
                    self.ac[b11] = 0;
                    self.logic_flags(0)
                }
                2 => {
                    let (a, b) = (self.ac[0], self.ac[1]);
                    self.sub(a, b);
                }
                3 => self.set_product(self.mul(self.axh[0], false, self.axh[0], false)),
                4 => self.prod = [0, 0xfff0, 0x00ff, 0x0010],
                5 => {
                    self.logic_flags(self.product());
                    self.sr &= !AS
                }
                6 | 7 => {
                    self.logic_flags(sext16(self.axh[b8]));
                    self.sr &= !AS
                }
                0xa => self.sr &= !AM,
                0xb => self.sr |= AM,
                0xc => self.sr &= !SU,
                0xd => self.sr |= SU,
                0xe => self.sr &= !SXM,
                _ => self.sr |= SXM,
            },
            9 => {
                let s = b11;
                let kind = op >> 9 & 3;
                if op >> 8 & 7 == 1 {
                    self.ac[s] >>= 16;
                    self.logic_flags(self.ac[s]);
                    return;
                }
                let old = self.product();
                self.set_product(self.mul(self.axl[s], true, self.axh[s], false));
                if op >> 8 & 7 != 0 {
                    self.product_to(b8, kind, old);
                }
            }
            0xa | 0xb => {
                if op >> 8 & 7 == 1 {
                    if b12 == 0 {
                        if self.ac[b11] < 0 {
                            self.ac[b11] = sext40(self.ac[b11].wrapping_neg());
                        }
                        self.logic_flags(self.ac[b11]);
                    } else {
                        self.logic_flags(self.ac[b11]);
                    }
                    return;
                }
                let (x, xl) = if b12 == 0 {
                    (self.axl[0], true)
                } else {
                    (self.axh[0], false)
                };
                let (y, yl) = if b11 == 0 {
                    (self.axl[1], true)
                } else {
                    (self.axh[1], false)
                };
                let old = self.product();
                self.set_product(self.mul(x, xl, y, yl));
                if op >> 8 & 7 != 0 {
                    self.product_to(b8, op >> 9 & 3, old);
                }
            }
            0xc | 0xd => {
                if op >> 8 & 7 == 1 {
                    let a = self.ac[b11];
                    self.sub(a, sext16(self.axh[b12]) << 16);
                    return;
                }
                let old = self.product();
                self.set_product(self.mul(self.mid(b12), false, self.axh[b11], false));
                if op >> 8 & 7 != 0 {
                    self.product_to(b8, op >> 9 & 3, old);
                }
            }
            0xe => {
                let (s, t) = (b9, b8);
                let p = if op >> 11 & 1 == 0 {
                    let (x, xl) = if s == 0 {
                        (self.axl[0], true)
                    } else {
                        (self.axh[0], false)
                    };
                    let (y, yl) = if t == 0 {
                        (self.axl[1], true)
                    } else {
                        (self.axh[1], false)
                    };
                    self.mul(x, xl, y, yl)
                } else {
                    self.mul(self.mid(s), false, self.axh[t], false)
                };
                let base = self.product();
                self.set_product(if op >> 10 & 1 == 0 {
                    base + p
                } else {
                    base - p
                });
            }
            _ => match op >> 9 & 7 {
                0 => {
                    self.ac[b8] = sext40(self.ac[b8] << 16);
                    self.logic_flags(self.ac[b8])
                }
                1 | 3 => {
                    let p = self.mul(self.axl[b8], true, self.axh[b8], false);
                    let base = self.product();
                    self.set_product(if op >> 9 & 7 == 1 { base + p } else { base - p });
                }
                2 => {
                    self.ac[b8] = (u40(self.ac[b8]) >> 16) as i64;
                    self.logic_flags(self.ac[b8])
                }
                4 | 5 => {
                    let a = self.product() & !0xffff;
                    let b = sext16(self.axh[b9]) << 16;
                    let r = sext40(a.wrapping_add(b));
                    self.result_flags(r, u40(r) < u40(a), false);
                    self.ac[b8] = r;
                }
                6 => {
                    let a = self.ac[b8];
                    let round = if a & 0x10000 != 0 { 0x8000 } else { 0x7fff };
                    self.ac[b8] = sext40(a.wrapping_add(round) & !0xffff);
                    self.logic_flags(self.ac[b8])
                }
                _ => {
                    self.ac[b8] = self.product() & !0xffff;
                    self.logic_flags(self.ac[b8])
                }
            },
        }
    }

    fn ext_prepare(&mut self, x: u8, mem: &mut Mem) -> Ext {
        let mut e = Ext::default();
        let n = |bit| if x & bit != 0 { 2 } else { 0 };
        match x {
            0x00..=0x03 => {}
            0x04..=0x07 => e.step(x as usize & 3, 1),
            0x08..=0x0b => e.step(x as usize & 3, 0),
            0x0c..=0x0f => e.step(x as usize & 3, 2),
            0x10..=0x1f => {
                let v = self.reg(0x1c + x as usize % 4, true);
                e.set(0x18 + (x >> 2) as usize % 4, v);
            }
            0x20..=0x3f => {
                let d = x as usize & 3;
                let v = self.reg(0x1c + (x >> 3) as usize % 4, true);
                e.store = Some((self.ar[d], v));
                e.step(d, n(4));
            }
            0x40..=0x7f => {
                let s = x as usize & 3;
                let v = self.dread(self.ar[s], mem);
                e.set(0x18 + (x >> 3) as usize % 8, v);
                e.step(s, n(4));
            }
            0x80..=0xbf => {
                let stored = self.reg(0x1e + (x & 1) as usize, true);
                let (from, to) = if x & 2 == 0 { (0, 3) } else { (3, 0) };
                let v = self.dread(self.ar[from], mem);
                e.set(0x18 + (x >> 4) as usize % 4, v);
                e.store = Some((self.ar[to], stored));
                e.step(0, n(4));
                e.step(3, n(8));
            }
            _ => {
                let s = if x & 3 == 3 {
                    (x >> 5) as usize & 1
                } else {
                    x as usize & 3
                };
                let first = self.dread(self.ar[s], mem);
                let second = self.dread(self.ar[3], mem);
                if x & 3 == 3 {
                    let r = (x >> 4) as usize & 1;
                    e.set(26 + r, first);
                    e.set(24 + r, second);
                } else {
                    e.set(0x18 + 2 * ((x >> 5) as usize & 1), first);
                    e.set(0x19 + 2 * ((x >> 4) as usize & 1), second);
                }
                e.step(s, n(4));
                e.step(3, n(8));
            }
        }
        e
    }
    fn ext_commit(&mut self, e: Ext, mem: &mut Mem) {
        if let Some((addr, v)) = e.store {
            self.dwrite(addr, v, mem);
        }
        for &(r, v) in &e.set[..e.sets] {
            self.set_reg(r, v);
        }
        for &(ar, kind) in &e.steps[..e.nsteps] {
            self.ar_step(ar, kind);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rig {
        dsp: Dsp,
        ram: Vec<u8>,
        aram: Arc<Vec<u8>>,
    }
    impl Rig {
        /// Upload `code` through the boot task mails and run `steps`.
        fn new(code: &[u16]) -> Self {
            let mut ram = vec![0u8; 0x10000];
            for (i, w) in code.iter().enumerate() {
                ram[0x1000 + 2 * i..0x1002 + 2 * i].copy_from_slice(&w.to_be_bytes());
            }
            let mut dsp = Dsp::new(0);
            dsp.set_halt(false);
            assert_eq!((dsp.dmb, dsp.dmb_full), (0x0071_feed, true));
            dsp.dmb_full = false;
            for mail in [
                0x80f3_a001,
                0x8000_1000,
                0x80f3_c002,
                0,
                0x80f3_a002,
                2 * code.len() as u32,
                0x80f3_b002,
                0,
                0x80f3_d001,
                0,
            ] {
                assert!(dsp.cpu_mail(mail, &ram));
            }
            assert!(dsp.active());
            Self {
                dsp,
                ram,
                aram: Arc::new(vec![0; 0x1000]),
            }
        }
        fn run(&mut self, steps: u64) {
            let now = self.dsp.time + steps * 6;
            let mut mem = Mem {
                ram: &mut self.ram,
                aram: &mut self.aram,
            };
            self.dsp.run(now, &mut mem);
        }
        fn reg(&mut self, r: usize) -> u16 {
            self.dsp.reg(r, false)
        }
    }

    // LRI $ac0.m, #imm and friends.
    const LRI_AC0M: u16 = 0x009e;
    const LRI_AC1M: u16 = 0x009f;
    const HALT: u16 = 0x0021;

    #[test]
    fn loads_arithmetic_and_flags() {
        let mut r = Rig::new(&[
            LRI_AC0M, 0x7fff, // ac0 = 0x7fff0000
            0x0200, 0x0001, // ADDI $ac0, #1 (mid) -> 0x80000000, AS set
            LRI_AC1M, 0x0003, // ac1 = 0x30000
            0x5d00, // SUB $ac1, $ac0
            HALT,
        ]);
        r.run(20);
        assert!(r.dsp.halted);
        assert_eq!(r.dsp.ac[0], 0x8000_0000);
        assert_eq!(r.dsp.ac[1], 0x3_0000 - 0x8000_0000);
        assert_ne!(r.dsp.sr & S, 0);
        // The ADDI result left signed 32 bits; SUB recomputed flags.
        assert_eq!(r.dsp.sr & Z, 0);
    }

    #[test]
    fn forty_bit_mode_extends_and_saturates_mid_moves() {
        let mut r = Rig::new(&[
            0x8f00, // SET40
            LRI_AC0M, 0x8000, // sign-extends into ac0.h, clears ac0.l
            0x00fe, 0x0010, // SR @0x0010, $ac0.m
            0x0200, 0x8000, // ADDI $ac0, #0x8000 -> -0x1_0000_0000 overflows s32
            0x00fe, 0x0011, // SR @0x0011, $ac0.m saturates
            HALT,
        ]);
        r.run(20);
        assert_eq!(r.dsp.dmem[0x10], 0x8000);
        assert_eq!(r.dsp.dmem[0x11], 0x8000);
        assert_eq!(r.reg(16), 0xffff);
        assert_ne!(r.dsp.sr & AS, 0);
    }

    #[test]
    fn extended_move_runs_in_parallel() {
        // Manual example 0x6113: MOVR $ac1, $ax0.l : 'MV $ax0.l, $ac1.m swaps them.
        let mut r = Rig::new(&[0x0098, 0x1111, LRI_AC1M, 0x2222, 0x6113, HALT]);
        r.run(10);
        assert_eq!(r.dsp.axl[0], 0x2222);
        assert_eq!(r.dsp.ac[1], 0x1111_0000);
    }

    #[test]
    fn repeat_and_block_loops() {
        let mut r = Rig::new(&[
            0x1005, // LOOPI 5
            0x7600, // INC $ac0
            0x1103, 0x0006, // BLOOPI 3, end 0x0006
            0x7700, // INC $ac1
            0x7700, // INC $ac1
            0x7400, // INCM $ac0 (block end, 0x0006)
            HALT,
        ]);
        r.run(40);
        assert!(r.dsp.halted);
        assert_eq!(r.dsp.ac[0], 5 + 3 * 0x10000);
        assert_eq!(r.dsp.ac[1], 6);
        assert_eq!(r.dsp.st.map(|s| s.len), [0; 4]);
    }

    #[test]
    fn multiply_honours_am() {
        let mut r = Rig::new(&[
            0x0098, 3, // LRI $ax0.l, 3
            0x009a, 4,      // LRI $ax0.h, 4
            0x9000, // MUL $ax0.l, $ax0.h (doubled)
            0x6e00, // MOVP $ac0
            0x8b00, // M0
            0x9000, // MUL
            0x6f00, // MOVP $ac1
            HALT,
        ]);
        r.run(20);
        assert_eq!((r.dsp.ac[0], r.dsp.ac[1]), (24, 12));
    }

    #[test]
    fn calls_conditions_and_mail_round_trip() {
        let mut r = Rig::new(&[
            0x00de, 0xfffe, // 0: LR $ac0.m, @CMBH
            0x02c0, 0x8000, // ANDCF $ac0.m, #0x8000
            0x029c, 0x0000, // JLNZ 0 until a mail arrives
            0x00df, 0xffff, // LR $ac1.m, @CMBL
            0x02bf, 0x000b, // CALL 0x000b
            HALT,   // 0x000a
            0x00ff, 0xfffc, // 0x000b: SR @DMBH, $ac1.m
            0x00fe, 0xfffd, // SR @DMBL, $ac0.m
            0x02df, // RET
        ]);
        r.run(50);
        assert!(!r.dsp.halted && !r.dsp.dmb_full);
        assert!(!r.dsp.cpu_mail(0x8123_4567, &r.ram));
        assert!(r.dsp.cmb_full);
        r.run(50);
        assert!(r.dsp.halted && !r.dsp.cmb_full);
        // $ac0.m held CMBH (0x8123), $ac1.m CMBL (0x4567).
        assert_eq!((r.dsp.dmb, r.dsp.dmb_full), (0x4567_8123, true));
    }

    #[test]
    fn dma_and_external_interrupt() {
        let mut r = Rig::new(&[
            0x029f, 0x0020, // JMP 0x0020
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // vectors up to 0x000d
            0x029f, 0x0030, // 0x000e: INT -> 0x0030
        ]);
        let main = [
            0x16c9, 0x0000, // SI @DSCR, CPU to DMEM
            0x16cd, 0x0100, // SI @DSPA, 0x0100
            0x16ce, 0x0000, // SI @DSMAH
            0x16cf, 0x2000, // SI @DSMAL
            0x16cb, 0x0004, // SI @DSBL, 4 bytes
            0x1305, // SBSET #5 (EIE)
            0x029f, 0x002b, // JMP 0x002b (spin)
        ];
        for (i, &w) in main.iter().enumerate() {
            r.dsp.imem[0x20 + i] = w;
        }
        r.dsp.imem[0x30] = 0x0099; // LRI $ac1.l... marks the handler
        r.dsp.imem[0x31] = 0x0042;
        r.dsp.imem[0x32] = 0x16fb; // SI @DIRQ, 1
        r.dsp.imem[0x33] = 0x0001;
        r.dsp.imem[0x34] = 0x02ff; // RTI
        r.ram[0x2000..0x2004].copy_from_slice(&[0xab, 0xcd, 0x12, 0x34]);
        r.run(40);
        assert_eq!(&r.dsp.dmem[0x100..0x102], &[0xabcd, 0x1234]);
        assert!(!r.dsp.irq_cpu);
        r.dsp.interrupt();
        r.run(10);
        assert!(r.dsp.irq_cpu);
        assert_eq!(r.dsp.axl[1], 0x42);
        assert_eq!(r.dsp.st.map(|s| s.len), [0; 4]);
    }

    #[test]
    fn reset_and_unhalt_return_to_the_boot_loader() {
        let mut r = Rig::new(&[HALT]);
        r.run(2);
        r.dsp.reset();
        assert!(!r.dsp.running);
        r.dsp.set_halt(true);
        r.dsp.set_halt(false);
        assert_eq!((r.dsp.dmb, r.dsp.dmb_full), (0x0071_feed, true));
        assert!(r.dsp.cpu_mail(0x80f3_a001, &r.ram));
    }

    #[test]
    fn instruction_lengths() {
        for op in [
            0x0060, 0x009e, 0x00de, 0x00fe, 0x0200, 0x03c0, 0x029f, 0x02bf, 0x1100, 0x16fc,
        ] {
            assert!(long(op), "{op:04x}");
        }
        for op in [
            0x0000, 0x0021, 0x02ca, 0x02df, 0x1005, 0x1800, 0x6113, 0x02d0,
        ] {
            assert!(!long(op), "{op:04x}");
        }
    }
}
