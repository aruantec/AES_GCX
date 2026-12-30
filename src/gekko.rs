//! Runs GameCube and Wii programs with the recompiler of the Wii U side.
//!
//! References: IBM PowerPC 750CL and Gekko RISC Microprocessor User's Manuals; YAGCD,
//! "Memory Map" and "PI" (write-gather pipe).
//!
//! Native code gives the results of the interpreter, instruction for instruction and
//! cycle for cycle. It checks the page of every access, see space.rs. Pages with
//! translated code cannot be written by it, so a program may change its code without
//! telling: the interpreter does the write, and the traces with these bytes go away.
//! Bytes for the write-gather pipe are collected in a buffer and leave as bursts.
use crate::bus::Bus;
use crate::cpu::{Cpu, LCE, LSQE, PSE};
use crate::space::{self, Space};
use crate::wiiu::jit::{
    COLD, Jit, NEVER, RESERVE, SPACE, WARM,
    asm::Asm,
    call,
    emit::{Emit, GATHER, Hints, Kind, hint, unit},
    pool, reason, supported, trace,
};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Default)]
pub(crate) struct Counts {
    pub entries: u64,
    pub native: u64,
    pub interpreted: u64,
    pub idle: u64,
    pub reasons: [u64; 6],
    pub traces: u64,
    pub killed: u64,
    pub clears: u64,
}
struct Trace {
    /// Physical addresses of the instructions, as start and end of each part.
    parts: Vec<(u32, u32)>,
    /// What had been learned when it was made.
    age: u32,
}
pub(crate) struct Cache {
    pub enabled: bool,
    core: Option<Box<Core>>,
}
impl Cache {
    pub fn new() -> Self {
        Self {
            enabled: true,
            core: None,
        }
    }
    /// Makes sure that native code can run. False if the host does not support it.
    pub fn ready(&mut self, bus: &mut Bus) -> bool {
        if !self.enabled {
            return false;
        }
        if bus.space.is_none() {
            self.core = None;
            self.enabled = supported() && bus.join();
        }
        if self.enabled && self.core.is_none() {
            let second = bus.wii.as_ref().map_or(0, |w| w.mem2.len());
            self.core = Core::new(bus.space.clone().unwrap(), second as u32).map(Box::new);
            self.enabled = self.core.is_some();
        }
        self.enabled
    }
    pub fn core(&mut self) -> Option<&mut Core> {
        self.core.as_deref_mut().filter(|_| self.enabled)
    }
}

pub(crate) struct Core {
    asm: Asm,
    cold: usize,
    kind: Kind,
    space: Arc<Space>,
    /// Entry points by instruction, 0 without one.
    table: Vec<u32>,
    bias: Vec<i8>,
    heat: Vec<u8>,
    loops: Vec<bool>,
    traces: HashMap<u32, Trace>,
    /// Traces by the page of their code.
    pages: HashMap<u32, Vec<u32>>,
    links: HashMap<u32, Vec<usize>>,
    retired: HashMap<u32, Vec<usize>>,
    stale: HashMap<u32, u8>,
    hints: Hints,
    /// Counts what is learned.
    age: u32,
    /// The last instruction went somewhere else than to the next one.
    branch: bool,
    /// Addresses where a machine with a boot ROM has to stop.
    stops: [Option<u32>; 3],
    pub counts: Counts,
}

/// Takes a complete burst. Tells whether there is something to look at.
///
/// # Safety
/// `bus` is the bus of the machine that runs native code.
unsafe extern "sysv64" fn burst(bus: *mut Bus) -> u32 {
    // SAFETY: see above. The caller of native code does not use it meanwhile.
    let bus = unsafe { &mut *bus };
    let before = (bus.irq, bus.deadline);
    bus.burst();
    let closed = bus.space.as_ref().is_some_and(|space| space.closed());
    (closed || (bus.irq, bus.deadline) != before) as u32
}

/// Address and size of the memory that an instruction uses, and whether it writes.
fn access(cpu: &Cpu, w: u32) -> Option<(u32, u32, bool)> {
    let (op, x) = (w >> 26, w >> 1 & 1023);
    let a = (w >> 16 & 31) as usize;
    let base = if a == 0 { 0 } else { cpu.gpr[a] };
    let sized = |op: u32| match op & !1 {
        34 | 38 => 1,
        40 | 42 | 44 => 2,
        50 | 54 => 8,
        _ => 4,
    };
    let stores = |op: u32| matches!(op & !1, 36 | 38 | 44 | 52 | 54);
    Some(match op {
        32..=45 | 48..=55 => (base.wrapping_add(w as i16 as u32), sized(op), stores(op)),
        46 | 47 => (
            base.wrapping_add(w as i16 as u32),
            4 * (32 - (w >> 21 & 31)),
            op == 47,
        ),
        56 | 57 | 60 | 61 => (
            base.wrapping_add(((w << 20) as i32 >> 20) as u32),
            8,
            op >= 60,
        ),
        31 if matches!(
            x,
            23 | 55 | 87 | 119 | 151 | 183 | 215 | 247 | 279 | 311 | 343 | 375
        ) || matches!(x, 407 | 439 | 535 | 567 | 599 | 631 | 663 | 695 | 727 | 759) =>
        {
            let op = 32 + x / 32;
            let at = base.wrapping_add(cpu.gpr[(w >> 11 & 31) as usize]);
            (at, sized(op), stores(op))
        }
        _ => return None,
    })
}

impl Core {
    fn new(space: Arc<Space>, second: u32) -> Option<Self> {
        let mut asm = Asm::new(SPACE)?;
        if !asm.ready(0, RESERVE) {
            return None;
        }
        let kind = Kind::Gekko(second);
        Jit::fixed(&mut asm);
        Emit::fixed_code(&mut asm, second);
        let len = kind.slots();
        Some(Self {
            asm,
            cold: COLD,
            kind,
            space,
            table: vec![0; len],
            bias: vec![0; len],
            heat: vec![0; len],
            loops: vec![false; len],
            traces: HashMap::new(),
            pages: HashMap::new(),
            links: HashMap::new(),
            retired: HashMap::new(),
            stale: HashMap::new(),
            hints: HashMap::new(),
            age: 0,
            branch: true,
            stops: [None; 3],
            counts: Counts::default(),
        })
    }
    /// Forgets all translations.
    fn clear(&mut self) {
        for head in std::mem::take(&mut self.traces).into_keys() {
            let at = self.kind.slot(head).unwrap();
            self.table[at] = 0;
            self.loops[at] = false;
        }
        for page in std::mem::take(&mut self.pages).into_keys() {
            self.space.free_code((page as usize) << space::SHIFT);
        }
        self.links.clear();
        self.retired.clear();
        self.stale.clear();
        self.asm.pos = pool::END;
        self.cold = COLD;
        self.counts.clears += 1;
    }
    /// Another way to the trace at this address than its old code: back to the caller,
    /// until there is a new one.
    fn retire(&mut self, head: u32) {
        let at = self.kind.slot(head).unwrap();
        let entry = std::mem::take(&mut self.table[at]) as usize;
        if entry == 0 {
            return;
        }
        let pos = std::mem::replace(&mut self.asm.pos, entry);
        self.asm.movi_keep(crate::wiiu::jit::asm::RAX, head);
        self.asm.jmp_to(pool::START);
        self.asm.pos = pos;
        self.loops[at] = false;
        self.retired.entry(head).or_default().push(entry);
        self.counts.killed += 1;
        let Some(trace) = self.traces.remove(&head) else {
            return;
        };
        for (start, end) in trace.parts {
            for page in start >> space::SHIFT..=(end - 1) >> space::SHIFT {
                if let Some(list) = self.pages.get_mut(&page) {
                    list.retain(|&h| h != head);
                    if list.is_empty() {
                        self.pages.remove(&page);
                        self.space.free_code((page as usize) << space::SHIFT);
                    }
                }
            }
        }
    }
    /// These bytes of code pages were written.
    fn changed(&mut self, list: Vec<(u32, u32)>) {
        for (at, len) in list {
            let end = at + len;
            for page in at >> space::SHIFT..=(end - 1) >> space::SHIFT {
                let heads: Vec<u32> = self.pages.get(&page).map_or(Vec::new(), |list| {
                    let hit = |head: &&u32| {
                        self.traces[*head]
                            .parts
                            .iter()
                            .any(|&(from, to)| from < end && at < to)
                    };
                    list.iter().filter(hit).copied().collect()
                });
                for head in heads {
                    self.retire(head);
                }
            }
            // What was not supported may be now.
            for window in [0x8000_0000u32, 0, 0xc000_0000] {
                let first = self.kind.slot(window | at & !3);
                let last = self.kind.slot(window | (end - 1) & !3);
                if let (Some(first), Some(last)) = (first, last)
                    && first <= last
                {
                    for heat in &mut self.heat[first..=last] {
                        if *heat == NEVER {
                            *heat = 0
                        }
                    }
                }
            }
        }
    }
    /// Learns from an instruction that did not get through the check of its address.
    fn learn(&mut self, cpu: &Cpu, w: u32, head: u32) {
        let pc = cpu.pc;
        let Some((at, size, write)) = access(cpu, w) else {
            return;
        };
        let bit = if write && matches!(w >> 26, 36 | 38 | 44 | 52 | 54 | 60) && at == GATHER {
            hint::PIPE
        } else {
            let entry = |at: u32| {
                // SAFETY: the table has a byte for each page.
                unsafe {
                    *self
                        .space
                        .base()
                        .offset(-(space::TABLE as isize))
                        .add((at >> space::SHIFT) as usize)
                }
            };
            let need = if write { space::WRITE1 } else { space::READ1 };
            let last = at.wrapping_add(size - 1);
            if entry(at) & entry(last) & need != 0 {
                hint::NARROW
            } else if write && size <= 1 << space::LINE && self.space.beside_code(at, size) {
                hint::LINE
            } else {
                return;
            }
        };
        let known = self.hints.entry(pc).or_default();
        if known.0 & bit == 0 {
            self.age += 1;
            *known = (known.0 | bit, self.age);
        }
        // Traces from before do not know it.
        let since = known.1;
        if self.traces.get(&head).is_some_and(|t| t.age < since) {
            self.retire(head);
            self.heat[self.kind.slot(head).unwrap()] = WARM;
        }
    }
    /// Executes code until `until`, the deadline of the bus or a change that the caller
    /// has to look at. False if nothing was done, because the interpreter has to
    /// execute the first instruction. An error is an instruction that does not exist.
    pub fn run(
        &mut self,
        cpu: &mut Cpu,
        bus: &mut Bus,
        until: u64,
        bins: &mut Option<Box<[u64; 1088]>>,
    ) -> Result<bool, (u32, u32)> {
        let mut any = false;
        self.find_stops(bus);
        loop {
            let end = until.min(bus.deadline);
            if bus.cycles >= end {
                return Ok(true);
            }
            let pc = cpu.pc;
            if any && self.stops.contains(&Some(pc)) {
                return Ok(true);
            }
            if let Some(list) = self.space.changes() {
                self.changed(list)
            }
            let Some(mut at) = self.kind.slot(pc).filter(|_| pc & 3 == 0) else {
                return Ok(any);
            };
            let entry = self.table[at] as usize;
            let (mut from, mut single) = (0, false);
            if entry != 0 {
                // The number of cycles is part of the first instruction.
                let need = self.asm.peek32(entry + 3);
                if end - bus.cycles >= u64::from(need) {
                    any = true;
                    let start = bus.cycles;
                    let why = self.enter(cpu, bus, end, entry);
                    self.counts.native += bus.cycles - start;
                    self.counts.entries += 1;
                    self.counts.reasons[why as usize] += 1;
                    self.branch = true;
                    match why {
                        reason::STEP => {
                            if bus.cycles >= end || self.stops.contains(&Some(cpu.pc)) {
                                return Ok(true);
                            }
                            let Some(next) = self.kind.slot(cpu.pc) else {
                                return Ok(true);
                            };
                            at = next;
                            from = cpu.native.arg;
                            single = true;
                        }
                        reason::IDLE => {
                            let left = end - bus.cycles;
                            let rest = left % u64::from(cpu.native.arg);
                            self.counts.idle += left - rest;
                            bus.cycles = end - rest;
                            self.branch = false;
                            continue;
                        }
                        reason::STALE => {
                            let head = cpu.native.arg;
                            self.retire(head);
                            let n = self.stale.entry(head).or_default();
                            *n = n.saturating_add(1);
                            continue;
                        }
                        reason::EVENT => return Ok(true),
                        reason::LOW => {
                            self.branch = false;
                            continue;
                        }
                        _ => continue,
                    }
                }
            } else if self.branch {
                let heat = &mut self.heat[at];
                if *heat < WARM {
                    *heat += 1;
                } else if *heat == NEVER {
                    // The code can go on behind it.
                    single = true;
                } else if !self.stops.contains(&Some(pc)) {
                    self.translate(pc, at, cpu);
                    continue;
                }
            }
            // One instruction for the interpreter.
            let pc = cpu.pc;
            let w = self.word(pc);
            if from != 0 {
                self.learn(cpu, w, from)
            }
            if let Some(bins) = bins {
                let primary = w >> 26;
                let bin = if primary == 31 {
                    64 + (w >> 1 & 1023)
                } else {
                    primary
                };
                bins[bin as usize] += 1;
            }
            let before = (cpu.msr, cpu.dec_at, bus.irq);
            if !cpu.execute(w, bus) {
                cpu.pc = pc;
                return Err((pc, w));
            }
            any = true;
            bus.cycles += 1;
            self.counts.interpreted += 1;
            let away = cpu.pc != pc.wrapping_add(4);
            self.branch = away || single || trace::is_branch(w);
            if trace::is_branch(w) {
                let bias = &mut self.bias[at];
                *bias = if away {
                    bias.saturating_add(1)
                } else {
                    bias.saturating_sub(1)
                };
            }
            if (cpu.msr, cpu.dec_at, bus.irq) != before {
                return Ok(true);
            }
        }
    }
    /// The word at an address with a place in the tables.
    fn word(&self, pc: u32) -> u32 {
        // SAFETY: such an address is in one of the banks.
        u32::from_be(unsafe { self.space.base().add(pc as usize).cast::<u32>().read() })
    }
    /// A trace never goes past these.
    fn find_stops(&mut self, bus: &Bus) {
        if bus.handoff_pc.is_none() && bus.apploader_entry.is_none() && self.stops == [None; 3] {
            return;
        }
        let stops = [bus.handoff_pc, bus.apploader_entry, bus.close_function()];
        if stops != self.stops {
            self.stops = stops;
            self.clear();
        }
    }
    fn enter(&mut self, cpu: &mut Cpu, bus: &mut Bus, end: u64, entry: usize) -> u32 {
        let on = |bits: u32, unit: u8| if cpu.spr[920] & bits == bits { unit } else { 0 };
        let units = on(LSQE | PSE, unit::PAIR) | on(LCE, unit::LOCKED);
        let waits = bus.irq || cpu.dec_at.saturating_mul(12) < bus.deadline;
        let n = &mut cpu.native;
        n.unit = units
            | if cpu.msr & 0x2000 != 0 {
                unit::FLOAT
            } else {
                0
            };
        n.event = if waits { 0x80 } else { 0 };
        n.arg = 0;
        n.table = self.table.as_ptr() as usize;
        n.burst = burst as *const () as usize;
        let start = bus.cycles;
        let bus: *mut Bus = bus;
        n.bus = bus as usize;
        let left = (end - start) as i64;
        let why = call(&self.asm, cpu, self.space.base(), end, left, entry);
        // SAFETY: native code has ended, and with it the use by `burst`.
        unsafe { (*bus).cycles = end - cpu.native.left as u64 };
        why
    }
    fn translate(&mut self, head: u32, at: usize, cpu: &Cpu) {
        if self.asm.pos + RESERVE > COLD || self.cold + RESERVE > SPACE {
            self.clear();
        }
        if !self.asm.ready(self.asm.pos, RESERVE) || !self.asm.ready(self.cold, RESERVE) {
            // The interpreter goes on.
            self.heat[at] = NEVER;
            return;
        }
        let kind = self.kind;
        let trace = trace::discover(
            head,
            trace::MAX,
            |pc| {
                let good = kind.slot(pc).is_some() && !self.stops.contains(&Some(pc));
                good.then(|| self.word(pc))
            },
            |pc| kind.slot(pc).map_or(0, |at| self.bias[at]),
            |pc| kind.slot(pc).is_some_and(|at| self.loops[at]),
        );
        self.asm.align(16);
        let entry = self.asm.pos;
        let gqr = std::array::from_fn(|i| cpu.spr[912 + i]);
        let mut emit = Emit::new(&mut self.asm, &self.table, &trace, gqr, kind);
        emit.hints = Some(&self.hints);
        emit.quantize = self.stale.get(&head).is_none_or(|n| *n < 32);
        let Some(out) = emit.run(self.cold) else {
            self.heat[at] = NEVER;
            return;
        };
        self.cold = out.cold;
        self.table[at] = entry as u32;
        for (pc, from) in out.links {
            self.links.entry(pc).or_default().push(from);
        }
        for from in self.links.remove(&head).unwrap_or_default() {
            self.asm.link(from, entry);
        }
        for old in self.retired.remove(&head).unwrap_or_default() {
            let pos = std::mem::replace(&mut self.asm.pos, old);
            self.asm.jmp_to(entry);
            self.asm.pos = pos;
        }
        self.loops[at] = out.looped;
        let mut parts: Vec<(u32, u32)> = Vec::new();
        for ins in &trace.ins {
            let p = ins.pc & 0x3fff_ffff;
            match parts.last_mut() {
                Some(last) if last.1 == p => last.1 = p + 4,
                _ => parts.push((p, p + 4)),
            }
            let list = self.pages.entry(p >> space::SHIFT).or_default();
            if list.last() != Some(&head) && !list.contains(&head) {
                list.push(head);
            }
            self.space.mark_code(p as usize, p as usize + 4);
        }
        let age = self.age;
        self.traces.insert(head, Trace { parts, age });
        self.counts.traces += 1;
    }
}

#[cfg(test)]
mod tests {
    use crate::GameCube;
    use crate::wiiu::jit::tests::{Maker, Rng};

    const CODE: usize = 0x3100;

    fn duplicate(m: &GameCube) -> Vec<u8> {
        bincode::serialize(&m.state.cpu).unwrap()
    }
    /// A pair of machines with handlers for the exceptions that the programs cause.
    fn pair(wii: bool) -> [GameCube; 2] {
        let mut both = [GameCube::new(), GameCube::new()];
        both[1].set_dynarec(false);
        for m in &mut both {
            let b = &mut m.state.bus;
            if wii {
                b.enable_wii();
            }
            for vector in [0x500, 0x700, 0xc00] {
                b.put(vector, 0x4c00_0064);
            }
            // The next interrupt of the decrementer comes soon.
            for (i, w) in [
                0x7c10_43a6,
                0x3800_0025,
                0x7c16_03a6,
                0x7c10_42a6,
                0x4c00_0064,
            ]
            .into_iter()
            .enumerate()
            {
                b.put(0x900 + 4 * i, w)
            }
            // Enables the floating-point unit.
            for (i, w) in [
                0x7c10_43a6,
                0x7c1b_02a6,
                0x6000_2000,
                0x7c1b_03a6,
                0x7c10_42a6,
                0x4c00_0064,
            ]
            .into_iter()
            .enumerate()
            {
                b.put(0x800 + 4 * i, w)
            }
            // A FIFO that nothing reads.
            b.write(0xcc00_300c, 4, 0x20_0000);
            b.write(0xcc00_3010, 4, 0x20_0fe0);
            b.write(0xcc00_3014, 4, 0x20_0000);
        }
        both
    }
    fn check(both: &mut [GameCube; 2], seed: u64, wii: bool) -> u64 {
        let mut r = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let len = r.one(&[12, 30, 60, 200]);
        let (floats, wild, wide) = (r.chance(60), r.chance(30), r.chance(15));
        let mut maker = Maker {
            r: Rng(r.0 ^ 0x1234_5678_9abc),
            len,
            floats,
            wild,
            wide,
        };
        let places: &[u32] = if wii {
            &[0x8010, 0xc010, 0x9010, 0xd010, 0x9012, 0x8010]
        } else {
            &[0x8010, 0xc010, 0x8010, 0x8012, 0x0010, 0x9010]
        };
        let mut words = Vec::new();
        for at in 0..len {
            let mut w = maker.instruction(at);
            if w >> 26 == 15 && w >> 16 & 31 == 0 && matches!(w & 0xffff, 0x1100 | 0x1200) {
                w = w & !0xffff | r.one(places);
                if r.chance(5) {
                    w = w & !0xffff | 0xe000
                }
            }
            if !wide && r.chance(8) {
                w = match r.below(4) {
                    // mfmsr, mtmsr with and without interrupts and the unit
                    0 => 31 << 26 | 3 << 21 | 83 << 1,
                    1 => 31 << 26 | r.one(&[13, 13, 29, 29, 30]) << 21 | 146 << 1,
                    // stores to the write-gather pipe
                    2 => r.one(&[36, 38, 44]) << 26 | 3 << 21 | 23 << 16,
                    _ => r.one(&[52, 54, 60]) << 26 | 1 << 21 | 23 << 16,
                }
            }
            if wild && r.chance(2) {
                // A store to the program.
                w = 36 << 26 | r.one(&[0, 5]) << 21 | 2 << 16 | r.below(len) * 4;
            }
            words.push(w);
        }
        words.push(0x4800_0000 | (len * 4).wrapping_neg() & 0x03ff_fffc);
        let mut gpr: [u32; 32] = std::array::from_fn(|_| r.int());
        for g in 20..23 {
            gpr[g] = (r.one(places) << 16) + 0x4000;
            gpr[g + 4] = r.below(0x4000) & !3;
        }
        gpr[23] = 0xcc00_8000;
        gpr[2] = 0x8000_0000 | CODE as u32;
        (gpr[13], gpr[29], gpr[30]) = (0x2032, 0xa032, 0x8032);
        let fpr: [[u64; 2]; 32] = std::array::from_fn(|_| [r.double(), r.double()]);
        let gqr: [u32; 8] = std::array::from_fn(|g| {
            let ty = [0, 4, 5, 6, 7];
            let (load, store) = (r.one(&ty), r.one(&ty));
            let v = load << 16 | store | r.below(64) << 24 | r.below(64) << 8;
            if g == 0 { 0 } else { v }
        });
        let (cr, xer, ctr) = (r.next(), r.next() & 0x6000_0000, r.below(20));
        // Programs can run in each window of the memory.
        let code = r.one(&[0x8000_0000, 0x8000_0000, 0xc000_0000, 0]) + CODE as u32;
        for m in both.iter_mut() {
            for (i, &w) in words.iter().enumerate() {
                m.state.bus.write(0x8000_0000 + (CODE + 4 * i) as u32, 4, w)
            }
            let now = m.state.bus.cycles / 12;
            let c = &mut m.state.cpu;
            c.gpr = gpr;
            c.fpr = fpr;
            c.spr[912..920].copy_from_slice(&gqr);
            (c.cr, c.xer, c.ctr, c.msr) = (cr, xer, ctr, 0x2032);
            c.lr = code + 16;
            c.pc = code;
            c.dec_at = now + 100;
        }
        for _ in 0..6 {
            let n = u64::from(r.one(&[1, 7, 100, 1000, 5000, 20000])) + u64::from(r.below(50));
            let results = both.each_mut().map(|m| m.run_cycles(n));
            let [m, reference] = &mut *both;
            assert_eq!(results[0], results[1], "seed {seed}");
            let (p, q) = (&m.state.cpu, &reference.state.cpu);
            assert_eq!(p.pc, q.pc, "seed {seed}");
            assert_eq!(p.gpr, q.gpr, "seed {seed} at {:08x}", p.pc);
            assert_eq!(p.fpr, q.fpr, "seed {seed} at {:08x}", p.pc);
            assert!(duplicate(m) == duplicate(reference), "seed {seed}");
            let (b, c) = (&m.state.bus, &reference.state.bus);
            assert_eq!(b.cycles, c.cycles, "seed {seed}");
            assert!(b.io == c.io, "seed {seed}");
            assert!(b.ram[..0x30_0000] == c.ram[..0x30_0000], "seed {seed}");
            assert!(b.locked[..] == c.locked[..], "seed {seed}");
            if let (Some(x), Some(y)) = (&b.wii, &c.wii) {
                assert!(x.mem2[..0x30_0000] == y.mem2[..0x30_0000], "seed {seed}");
            }
            if results[0].is_err() {
                break;
            }
        }
        both[0].take_profile().native_instructions
    }
    fn many(seeds: std::ops::Range<u64>) {
        std::thread::scope(|scope| {
            for part in 0..4 {
                let seeds = seeds.clone();
                scope.spawn(move || {
                    let wii = part % 2 == 1;
                    let mut native = 0;
                    let mut both = pair(wii);
                    for seed in seeds.filter(|n| n % 4 == part) {
                        if seed / 4 % 100 == 99 {
                            let [m, r] = &mut both;
                            assert!(m.save_state() == r.save_state(), "seed {seed}");
                            both = pair(wii);
                        }
                        native += check(&mut both, seed, wii);
                    }
                    assert!(native > 100_000, "{native}");
                });
            }
        });
    }
    #[test]
    fn programs_are_translated_in_every_window() {
        for window in [0x8000_0000u32, 0xc000_0000, 0] {
            let [mut m, _] = pair(false);
            // A loop that calls a function, beyond the exception vectors.
            let program = [
                0x3863_0001,
                0x4800_0009,
                0x4bff_fff8,
                0x3884_0002,
                0x4e80_0020,
            ];
            for (i, w) in program.into_iter().enumerate() {
                m.state.bus.write(0x8060_0000 + 4 * i as u32, 4, w);
            }
            m.state.cpu.pc = window + 0x60_0000;
            m.run_cycles(500_000).unwrap();
            let gpr = &m.state.cpu.gpr;
            assert!(gpr[3] >= 99_999 && gpr[3] - gpr[4] / 2 <= 1, "{window:x}");
            let p = m.take_profile();
            assert!(p.native_instructions > 490_000, "{window:x}: {p:?}");
            assert!(p.dispatches < 5000, "{window:x}: {p:?}");
        }
    }
    #[test]
    fn random_programs_match_the_interpreter() {
        many(0..1200)
    }
    #[test]
    #[ignore = "takes minutes"]
    fn many_random_programs_match_the_interpreter() {
        many(10_000..60_000)
    }
}
