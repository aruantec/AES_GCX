//! Translates the PowerPC user code of an application to x86-64.
//!
//! References: PowerPC Microprocessor Family, The Programming Environments for 32-Bit
//! Microprocessors; IBM PowerPC 750CL RISC Microprocessor User's Manual (paired singles
//! and quantized transfers); the manuals named in asm.rs.
//!
//! Code that ran a few times becomes a trace: up to 128 instructions along the usual
//! way through branches, calls and returns. Traces jump to each other. The state in the
//! CPU structure is exact whenever native code is left, down to the number of cycles,
//! so results do not depend on what was translated. An instruction without a
//! translation is left to the interpreter, and so is any access outside of the memory.
//!
//! Assumptions:
//! - The application does not change its code without a call of ICInvalidateRange.
//! - Numbers are those of the interpreter bit for bit. Which of two different NaNs
//!   results from an operation depends on the compiler of the interpreter, so the
//!   interpreter executes operations that could combine two of them.
//! - FPSCR has the same bits as in the interpreter: the class of the last comparison and
//!   what the application writes, but no exception bits.
pub(crate) mod asm;
pub(crate) mod emit;
pub(crate) mod state;
#[cfg(test)]
pub(crate) mod tests;
pub(crate) mod trace;
use super::memory::Memory;
use crate::{Cpu, cpu::Native};
use asm::*;
use emit::{BIAS, Emit, Kind, native, pc_slot};
use std::collections::HashMap;
use std::mem::offset_of;

/// Addresses below belong to the system.
const LOWEST: u32 = 0x0101_0000;
pub(crate) const SPACE: usize = 192 << 20;
/// Start of the part for ways out of traces, which are seldom used.
pub(crate) const COLD: usize = 64 << 20;
/// The longest translation of a trace is much shorter.
pub(crate) const RESERVE: usize = 1 << 20;
/// Runs of a piece of code before it is translated.
pub(crate) const WARM: u8 = 12;
/// Instructions of a trace for the end of a run.
const BRIEF: usize = 16;
/// Nothing at this address can be translated.
pub(crate) const NEVER: u8 = 255;
const CA: u32 = 1 << 29;

/// Why native code was left.
pub(crate) mod reason {
    pub const MISS: u32 = 0;
    pub const STEP: u32 = 1;
    pub const LOW: u32 = 2;
    pub const IDLE: u32 = 3;
    pub const STALE: u32 = 4;
    /// GameCube and Wii: an interrupt or a deadline has to be looked at.
    pub const EVENT: u32 = 5;
}
/// Fixed code and constants at the start of the code memory.
pub(crate) mod pool {
    pub const START: usize = 0;
    pub const MISS: usize = 16;
    pub const LEAVE: usize = 32;
    pub const ENTER: usize = 80;
    pub const EIGHT: usize = 128;
    pub const SIGN_S: usize = 144;
    pub const ABS_S: usize = 160;
    pub const SIGN_D: usize = 176;
    pub const ABS_D: usize = 192;
    pub const ONE_S: usize = 208;
    pub const ONE_D: usize = 224;
    pub const SWAP32: usize = 240;
    pub const SWAP64: usize = 256;
    pub const SWAP16: usize = 272;
    pub const PACK8: usize = 288;
    pub const PACK16: usize = 304;
    const BOUNDS: usize = 320;
    const SCALES: usize = BOUNDS + 16 * 16;
    /// GameCube and Wii: a jump outside of the first bank, and the call for a burst.
    pub const FAR: usize = SCALES + 65 * 32;
    pub const BURST: usize = FAR + 96;
    pub const END: usize = BURST + 384;
    /// End of the range of a quantized type from 4 to 7.
    pub const fn bound(ty: u32, high: bool, single: bool) -> usize {
        BOUNDS + ((ty as usize - 4) * 4 + (high as usize) * 2 + single as usize) * 16
    }
    /// Two to this power, from -32 to 32.
    pub const fn scale(exponent: i32, single: bool) -> usize {
        SCALES + ((exponent + 32) as usize * 2 + single as usize) * 16
    }
}
type Enter = unsafe extern "sysv64" fn(*mut u8, *mut u8, i64, *const u8) -> u32;

#[derive(Default, Clone, Debug)]
pub struct Stats {
    pub traces: u64,
    pub translated: u64,
    pub bytes: [usize; 2],
    pub interpreted: u64,
    pub entries: u64,
    pub reasons: [u64; 5],
    pub idle: u64,
    pub clears: u64,
    /// Time for translations.
    pub time: std::time::Duration,
    /// Instructions, and the time for them if it is measured.
    pub executed: u64,
    pub running: std::time::Duration,
}

pub struct Jit {
    asm: Asm,
    /// Next free place for ways out.
    cold: usize,
    /// Entry points by instruction, 0 without one.
    table: Vec<u32>,
    bias: Vec<i8>,
    heat: Vec<u8>,
    heads: Vec<u32>,
    /// Entry points of loops by instruction.
    loops: Vec<bool>,
    /// Jumps that wait for a trace.
    links: HashMap<u32, Vec<usize>>,
    /// Former entry points.
    retired: HashMap<u32, Vec<usize>>,
    /// Changes of a quantization register seen by a trace.
    stale: HashMap<u32, u8>,
    /// Entry points of short traces for the end of a run, or how often one was missing.
    brief: HashMap<u32, Result<u32, u8>>,
    pages: Vec<bool>,
    /// The last interpreted instruction.
    pub pc: u32,
    warm: u8,
    /// The main area of the application had all of its memory at the last translation.
    whole: bool,
    /// Measures the time in `run`.
    pub timed: bool,
    pub stats: Stats,
}

pub(crate) fn supported() -> bool {
    use std::is_x86_feature_detected as has;
    // The layout of the reservation.
    let layout = |v: Option<u32>| {
        const { assert!(size_of::<Option<u32>>() == 8) };
        let mut out = [std::mem::MaybeUninit::<u32>::uninit(); 2];
        // SAFETY: both have the same size. The value is read only if it is Some.
        unsafe { (out.as_mut_ptr() as *mut Option<u32>).write(v) };
        out
    };
    let some = layout(Some(0x1234_5678));
    let none = layout(None);
    // SAFETY: the parts of Some are initialized. The first part of None is the tag if
    // the first part of Some is.
    let expected = unsafe {
        some[1].assume_init() == 0x1234_5678
            && some[0].assume_init() == 1
            && none[0].assume_init() == 0
    };
    expected
        && has!("avx2")
        && has!("fma")
        && has!("bmi1")
        && has!("bmi2")
        && has!("movbe")
        && has!("lzcnt")
}

/// Runs native code from `entry` on until it is left, with `left` cycles before `end`.
/// Returns the reason.
pub(crate) fn call(
    asm: &Asm,
    cpu: &mut Cpu,
    memory: *mut u8,
    end: u64,
    left: i64,
    entry: usize,
) -> u32 {
    let n = &mut cpu.native;
    // One byte for each field, the first field first.
    let mut cr = u64::from(cpu.cr);
    cr = (cr | cr << 16) & 0x0000_ffff_0000_ffff;
    cr = (cr | cr << 8) & 0x00ff_00ff_00ff_00ff;
    cr = (cr | cr << 4) & 0x0f0f_0f0f_0f0f_0f0f;
    n.cr[..8].copy_from_slice(&cr.to_be_bytes());
    n.cr[8] = (cpu.fpscr >> 12 & 15) as u8;
    n.ca = (cpu.xer & CA != 0) as u8;
    n.so = (cpu.xer >> 31) as u8;
    n.end = end;
    n.spr = cpu.spr.as_ptr() as usize;
    let cpu: *mut Cpu = cpu;
    // SAFETY: the code was written for this CPU structure and memory. It keeps to
    // both and to the calling convention.
    let why = unsafe {
        let enter: Enter = std::mem::transmute(asm.base().add(pool::ENTER));
        enter(
            cpu.cast::<u8>().add(BIAS),
            memory,
            left,
            asm.base().add(entry),
        )
    };
    // SAFETY: native code has ended.
    let cpu = unsafe { &mut *cpu };
    let n = &cpu.native;
    let mut cr = u64::from_be_bytes(n.cr[..8].try_into().unwrap());
    cr = (cr | cr >> 4) & 0x00ff_00ff_00ff_00ff;
    cr = (cr | cr >> 8) & 0x0000_ffff_0000_ffff;
    cpu.cr = (cr | cr >> 16) as u32;
    cpu.fpscr = cpu.fpscr & !0xf000 | u32::from(n.cr[8]) << 12;
    cpu.xer = cpu.xer & !CA | u32::from(n.ca) << 29;
    why
}

impl Jit {
    /// For code below `limit`. None on processors without the needed instructions.
    pub fn new(limit: u32) -> Option<Self> {
        if !supported() || limit >= 1 << 28 {
            return None;
        }
        let mut asm = Asm::new(SPACE)?;
        if !asm.ready(0, RESERVE) {
            return None;
        }
        Self::fixed(&mut asm);
        let len = (limit as usize).div_ceil(4096) * 1024;
        Some(Self {
            asm,
            cold: COLD,
            table: vec![0; len],
            bias: vec![0; len],
            heat: vec![0; len],
            heads: Vec::new(),
            loops: vec![false; len],
            links: HashMap::new(),
            retired: HashMap::new(),
            stale: HashMap::new(),
            brief: HashMap::new(),
            pages: vec![false; len / 1024],
            pc: 0,
            warm: WARM,
            whole: false,
            timed: false,
            stats: Stats::default(),
        })
    }
    pub(crate) fn fixed(asm: &mut Asm) {
        let left = native(offset_of!(Native, left));
        asm.store(pc_slot(), RAX);
        asm.jmp_to(pool::MISS);
        asm.align(16);
        assert_eq!(asm.pos, pool::MISS);
        asm.movi(RAX, reason::MISS);
        asm.jmp_to(pool::LEAVE);
        asm.align(16);
        assert_eq!(asm.pos, pool::LEAVE);
        asm.store64(left, R15);
        asm.alui64(Alu::Add, RSP, 8);
        for r in [R15, R14, R13, R12, RBP, RBX] {
            asm.pop(r)
        }
        asm.ret();
        while asm.pos < pool::ENTER {
            asm.put(0xcc)
        }
        assert_eq!(asm.pos, pool::ENTER);
        for r in [RBX, RBP, R12, R13, R14, R15] {
            asm.push(r)
        }
        asm.alui64(Alu::Sub, RSP, 8);
        asm.mov64(RBP, RDI);
        asm.mov64(RBX, RSI);
        asm.mov64(R15, RDX);
        asm.jmpr(RCX);
        while asm.pos < pool::EIGHT {
            asm.put(0xcc)
        }
        assert_eq!(asm.pos, pool::EIGHT);
        let two = |asm: &mut Asm, v: u64| {
            asm.put64(v);
            asm.put64(v);
        };
        for v in [8, 2, 1, 0] {
            asm.put32(v)
        }
        two(asm, 0x8000_0000_8000_0000);
        two(asm, 0x7fff_ffff_7fff_ffff);
        two(asm, 1 << 63);
        two(asm, !(1 << 63));
        two(asm, 0x3f80_0000_3f80_0000);
        two(asm, 1f64.to_bits());
        for order in [
            [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12],
            [7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8],
            [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14],
            [
                0, 4, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
            ],
            [
                1, 0, 5, 4, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
            ],
        ] {
            for byte in order {
                asm.put(byte)
            }
        }
        for (low, high) in [(0., 255.), (0., 65535.), (-128., 127.), (-32768., 32767.)] {
            for v in [low, high] {
                Self::constant(asm, v)
            }
        }
        for exponent in -32i32..=32 {
            Self::constant(asm, 2f64.powi(exponent))
        }
        assert_eq!(asm.pos, pool::FAR);
        while asm.pos < pool::END {
            asm.put(0xcc)
        }
    }
    /// As doubles and as singles.
    fn constant(asm: &mut Asm, v: f64) {
        for _ in 0..2 {
            asm.put64(v.to_bits())
        }
        for _ in 0..4 {
            asm.put32((v as f32).to_bits())
        }
    }

    /// Forgets all translations.
    pub fn clear(&mut self) {
        for head in self.heads.drain(..) {
            self.table[head as usize / 4] = 0;
            self.loops[head as usize / 4] = false;
        }
        self.pages.fill(false);
        self.links.clear();
        self.retired.clear();
        self.stale.clear();
        self.brief.clear();
        self.asm.pos = pool::END;
        self.cold = COLD;
        self.stats.clears += 1;
    }
    /// The application has changed its code.
    pub fn invalidate(&mut self, start: u32, len: u32) {
        let first = start as usize >> 12;
        let last = start.saturating_add(len.saturating_sub(1)) as usize >> 12;
        if first < self.pages.len()
            && self.pages[first..=last.min(self.pages.len() - 1)].contains(&true)
        {
            self.clear();
        }
        // What was not supported may be now.
        let first = (start as usize / 4).min(self.heat.len());
        let last = (start.saturating_add(len) as usize).div_ceil(4);
        let last = last.clamp(first, self.heat.len());
        self.heat[first..last].fill(0);
    }

    /// Executes code on the active core until the time `end`, a call of the system or
    /// anything else that needs the caller. `branch` tells that the last instruction
    /// was a jump or call.
    pub(super) fn run(&mut self, cpu: &mut Cpu, mem: &mut Memory, end: u64, branch: bool) {
        let from = mem.cycles;
        let start = self.timed.then(std::time::Instant::now);
        self.execute(cpu, mem, end, branch);
        self.stats.executed += mem.cycles - from;
        if let Some(start) = start {
            self.stats.running += start.elapsed();
        }
    }
    fn execute(&mut self, cpu: &mut Cpu, mem: &mut Memory, end: u64, branch: bool) {
        let mut head = branch;
        // The rest of the cycles is too short for a usual trace.
        let mut tail = false;
        if self.whole != mem.whole() {
            // Shorter checks are possible, or they are no longer allowed.
            self.clear();
            self.whole = mem.whole();
        }
        while mem.cycles < end {
            // Native code needs the floating-point unit with paired singles. An
            // interpreted instruction may switch them off.
            let ready = cpu.msr & 0x2000 != 0 && cpu.spr[920] & 0xa000_0000 == 0xa000_0000;
            let pc = cpu.pc;
            let at = pc as usize / 4;
            if pc & 3 != 0 || pc < LOWEST || at >= self.table.len() {
                return;
            }
            let mut entry = self.table[at] as usize;
            // The instruction is one that only the interpreter knows. Behind it the code
            // can go on.
            let mut single = false;
            // The number of cycles is part of the first instruction.
            let left = end - mem.cycles;
            let fits = |asm: &Asm, entry| left >= u64::from(asm.peek32(entry + 3));
            tail |= entry != 0 && !fits(&self.asm, entry);
            if tail && ready && (entry == 0 || !fits(&self.asm, entry)) {
                entry = self.short(pc, cpu, mem);
            }
            if entry != 0 && ready {
                if fits(&self.asm, entry) {
                    let why = self.enter(cpu, mem, end, entry);
                    self.stats.entries += 1;
                    self.stats.reasons[why as usize] += 1;
                    match why {
                        reason::STEP => {
                            let at = cpu.pc as usize / 4;
                            if mem.cycles >= end || at >= self.table.len() || cpu.pc < LOWEST {
                                return;
                            }
                            single = true;
                        }
                        reason::IDLE => {
                            let left = end - mem.cycles;
                            let rest = left % u64::from(cpu.native.arg);
                            self.stats.idle += left - rest;
                            mem.cycles = end - rest;
                            head = false;
                            continue;
                        }
                        reason::STALE => {
                            self.retire(cpu.native.arg);
                            head = true;
                            continue;
                        }
                        _ => {
                            head = why == reason::MISS;
                            continue;
                        }
                    }
                }
            } else if head && ready && !tail {
                let heat = &mut self.heat[at];
                if *heat < self.warm {
                    *heat += 1;
                } else if *heat != NEVER {
                    let entry = self.translate(pc, trace::MAX, cpu, mem);
                    if entry != 0 {
                        self.enlist(pc, entry);
                    } else {
                        self.heat[at] = NEVER;
                    }
                    continue;
                } else {
                    single = true;
                }
            }
            // One instruction for the interpreter.
            let pc = cpu.pc;
            let w = super::user_form(mem.word(pc));
            if w >> 26 == 0 {
                return;
            }
            self.pc = pc;
            if !cpu.execute(w, mem) {
                cpu.pc = pc;
                return;
            }
            mem.cycles += 1;
            self.stats.interpreted += 1;
            head = single || trace::is_branch(w);
            if trace::is_branch(w) {
                let bias = &mut self.bias[pc as usize / 4];
                *bias = if cpu.pc != pc.wrapping_add(4) {
                    bias.saturating_add(1)
                } else {
                    bias.saturating_sub(1)
                };
            }
            if mem.fault.is_some() {
                return;
            }
        }
    }
    fn enter(&mut self, cpu: &mut Cpu, mem: &mut Memory, end: u64, entry: usize) -> u32 {
        cpu.native.table = self.table.as_ptr() as usize;
        let left = (end - mem.cycles) as i64;
        let why = call(&self.asm, cpu, mem.base(), end, left, entry);
        mem.cycles = end - cpu.native.left as u64;
        why
    }
    /// The trace at this address was made for other quantization registers.
    fn retire(&mut self, head: u32) {
        let entry = std::mem::take(&mut self.table[head as usize / 4]) as usize;
        if entry == 0 {
            return;
        }
        let pos = std::mem::replace(&mut self.asm.pos, entry);
        self.asm.movi_keep(RAX, head);
        self.asm.jmp_to(pool::START);
        self.asm.pos = pos;
        self.loops[head as usize / 4] = false;
        self.retired.entry(head).or_default().push(entry);
        let n = self.stale.entry(head).or_default();
        *n = n.saturating_add(1);
    }
    /// A trace that is much shorter than usual, or 0.
    fn short(&mut self, pc: u32, cpu: &Cpu, mem: &mut Memory) -> usize {
        match self.brief.entry(pc).or_insert(Err(0)) {
            Ok(entry) => return *entry as usize,
            Err(n) if *n < self.warm => {
                *n += 1;
                return 0;
            }
            Err(_) => {}
        }
        let entry = self.translate(pc, BRIEF, cpu, mem);
        self.brief.insert(pc, Ok(entry as u32));
        entry
    }
    /// Translates code and returns its entry point, or 0 if the interpreter has to go on.
    fn translate(&mut self, head: u32, max: usize, cpu: &Cpu, mem: &mut Memory) -> usize {
        let start = std::time::Instant::now();
        if self.asm.pos + RESERVE > COLD || self.cold + RESERVE > SPACE {
            self.clear();
        }
        if !self.asm.ready(self.asm.pos, RESERVE) || !self.asm.ready(self.cold, RESERVE) {
            return 0;
        }
        let len = self.table.len();
        let trace = trace::discover(
            head,
            max,
            |pc| (pc >= LOWEST && (pc as usize) < len * 4).then(|| super::user_form(mem.word(pc))),
            |pc| self.bias[pc as usize / 4],
            // The target of a jump may be outside of the code.
            |pc| self.loops.get(pc as usize / 4) == Some(&true),
        );
        self.asm.align(16);
        let entry = self.asm.pos;
        let gqr = std::array::from_fn(|i| cpu.spr[912 + i]);
        let whole = self.whole;
        let mut emit = Emit::new(&mut self.asm, &self.table, &trace, gqr, Kind::Espresso);
        emit.whole = whole;
        // Too many changes: leave quantized transfers to the interpreter. Short traces are
        // not made again.
        emit.quantize = max == trace::MAX && self.stale.get(&head).is_none_or(|n| *n < 32);
        let Some(out) = emit.run(self.cold) else {
            return 0;
        };
        self.cold = out.cold;
        for (pc, at) in out.links {
            self.links.entry(pc).or_default().push(at);
        }
        if max == trace::MAX {
            self.loops[head as usize / 4] = out.looped;
        }
        for ins in &trace.ins {
            self.pages[ins.pc as usize >> 12] = true;
        }
        self.stats.traces += 1;
        self.stats.translated += trace.ins.len() as u64;
        self.stats.bytes = [self.asm.pos, self.cold - COLD];
        self.stats.time += start.elapsed();
        entry
    }
    /// From now on everything that goes to this address takes the new trace.
    fn enlist(&mut self, head: u32, entry: usize) {
        self.table[head as usize / 4] = entry as u32;
        self.heads.push(head);
        for at in self.links.remove(&head).unwrap_or_default() {
            self.asm.link(at, entry);
        }
        for old in self.retired.remove(&head).unwrap_or_default() {
            let pos = std::mem::replace(&mut self.asm.pos, old);
            self.asm.jmp_to(entry);
            self.asm.pos = pos;
        }
    }
}
