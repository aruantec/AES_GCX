//! System library calls outside of the scheduler, the files, the graphics and the voices.
//!
//! References: the public WUT headers (coreinit, dmae, nn, nsysnet, nsyskbd, padscore,
//! proc_ui, sndcore2, sysapp, vpad), https://wut.devkitpro.org, the public interfaces of
//! zlib 1.2.5 and libcurl, and WiiUBrew for the memory map and title IDs.
//!
//! `table.rs` lists the calls that only give a fixed answer. Those with a note there are
//! guesses because no public document describes them. The first use of each is reported
//! when GCX_WIIU_TRACE is set. The other files have the calls that do something:
//! heaps, text formatting, zlib, the offline network and the sound effects.
//!
//! Assumptions of this file:
//! - Each core has a locked cache of 16 KiB. It is ordinary memory here and its DMA is a
//!   copy that is complete at once.
//! - A memory transfer by DMAE is complete at once as well.
//! - MPRunTasksFromTaskQ ends when no task is left. A title passes 1 and then waits for
//!   all of its twelve tasks, so the number is the size of the portions.
//! - Exceptions of the application stop the emulation, so exception callbacks are only
//!   stored.
use super::*;
use kernel::{Outcome, Wait};
use std::collections::BTreeSet;

mod dynload;
mod effects;
mod format;
mod heap;
mod keyboard;
mod meta;
mod net;
mod nn;
mod pads;
mod space;
mod table;
#[cfg(test)]
mod tests;
mod zlib;
pub(super) use effects::owns as sound;
pub(super) use keyboard::KEYBOARD;
pub(super) use meta::number;

/// Return address of functions that were called with a `Frame`.
pub(super) const CONTINUE: u32 = 0x0100_0028;
/// Return address of the function that creates the base heaps.
pub(super) const PREPARED: u32 = 0x0100_0030;
/// Handles of the heaps in MEM1, MEM2 and the foreground bucket.
const HANDLES: u32 = 0x0100_7500;
const BASE_HEAPS: [(u32, u32); 3] = [(0, 0x0100_3100), (8, 0x0100_3200), (1, DEFAULT_HEAP)];
/// Functions of the system that applications only know by address.
pub(super) const TRAPS: u32 = 0x0100_7000;
pub(super) const TRAP_NAMES: [&str; 12] = [
    "MEMAllocatorAllocDefault",
    "MEMAllocatorFreeDefault",
    "MEMAllocatorAllocExp",
    "MEMAllocatorFreeExp",
    "MEMAllocatorAllocFrm",
    "MEMAllocatorFreeFrm",
    "MEMAllocatorAllocUnit",
    "MEMAllocatorFreeUnit",
    "MEMAllocatorAllocBlock",
    "MEMAllocatorFreeBlock",
    "MEMAllocFromDefaultHeap",
    "MEMFreeToDefaultHeap",
];
/// Pairs of function pointers for allocators.
const ALLOCATORS: u32 = 0x0100_7100;
/// Fixed texts.
const TEXTS: u32 = 0x0100_7200;
const TEXT: [&str; 4] = [
    "1.2.5",
    "data error",
    "stream error",
    "Couldn't resolve host",
];
const SYSTEM_QUEUE: u32 = 0x0100_7400;
const LOCKED: u32 = memory::LOCKED.0;
const LOCKED_SIZE: u32 = 16 << 10;
const LOCKED_BLOCK: u32 = 32;
/// Memory for objects that belong to the libraries.
const STORE: (u32, u32) = (0x0134_0000, 0x01c0_0000);

/// Puts the data of the libraries into memory.
pub(super) fn prepare(m: &mut Memory) {
    for i in 0..5 {
        for j in 0..2 {
            m.set(ALLOCATORS + i * 8 + j * 4, TRAPS + (i * 2 + j) * 4);
        }
    }
    for (i, text) in TEXT.iter().enumerate() {
        let _ = m.put(text_at(i), text.as_bytes());
    }
    for ((_, heap), at) in BASE_HEAPS.into_iter().zip(base_handles()) {
        m.set(at, heap);
    }
    // The default heap is an expanded one, the others are used with the calls for frames.
    for (kind, heap) in BASE_HEAPS {
        m.set(
            heap,
            if kind == 1 {
                heap::TAG_EXP
            } else {
                heap::TAG_FRAME
            },
        );
    }
    for (offset, value) in [(0, 0x6d53_6751), (0x2c, SYSTEM_QUEUE + 0x40), (0x30, 16)] {
        m.set(SYSTEM_QUEUE + offset, value);
    }
}
/// Where `__preinit_user` stores its heaps: MEM1, foreground bucket and MEM2.
pub(super) fn base_handles() -> [u32; 3] {
    [0, 1, 2].map(|i| HANDLES + i * 4)
}
pub(super) fn base_heap(m: &mut Memory, kind: u32) -> u32 {
    let slot = BASE_HEAPS.iter().position(|(k, _)| *k == kind);
    slot.map_or(0, |i| m.word(HANDLES + i as u32 * 4))
}
fn text_at(i: usize) -> u32 {
    TEXTS + i as u32 * 32
}
fn traced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GCX_WIIU_TRACE").is_some())
}
/// The text of a report call for the trace.
pub(super) fn report(name: &str, m: &Memory, cpu: &Cpu) -> Option<String> {
    let format = match name {
        "OSReport" | "OSReportWarn" | "OSReportInfo" | "OSReportVerbose" => 0,
        "COSWarn" | "COSError" | "COSInfo" | "COSVerbose" => 1,
        "OSPanic" | "COSVReport" => 2,
        "OSFatal" | "OSConsoleWrite" => return m.string(cpu.gpr[3]).ok(),
        _ => return None,
    };
    let mut args = format::Args::registers(cpu, 4 + format);
    let text = format::format(m, cpu.gpr[3 + format], &mut args);
    Some(String::from_utf8_lossy(&text).into_owned())
}

/// What to do when a function of the application returns.
#[derive(Serialize, Deserialize)]
enum Then {
    /// Goes on with the tasks of a queue.
    Task {
        queue: u32,
        task: u32,
        left: u32,
        start: u64,
    },
    /// Visits further blocks of a heap.
    Visit {
        heap: u32,
        function: u32,
        context: u32,
        rest: Vec<u32>,
    },
    /// Calls further functions and returns the value.
    Calls {
        rest: Vec<(u32, [u32; 4])>,
        value: u32,
    },
    /// Returns this value.
    Value(u32),
}
#[derive(Serialize, Deserialize)]
struct Frame {
    lr: u32,
    then: Then,
}
#[derive(Default, Serialize, Deserialize)]
pub(super) struct State {
    frames: BTreeMap<u32, Vec<Frame>>,
    exceptions: BTreeMap<(u32, u32), u32>,
    /// Allocations in the locked caches.
    locked: BTreeMap<u32, u32>,
    dma: [bool; kernel::CORES],
    heaps: heap::Extra,
    streams: BTreeMap<u32, zlib::Stream>,
    net: net::Net,
    effects: effects::Effects,
    dynload: dynload::State,
    nn: nn::State,
    pads: pads::State,
    keyboard: keyboard::State,
    store: Option<services::Heap>,
    /// Dimming and automatic power down.
    saver: [bool; 2],
    transfers: u64,
    #[serde(skip)]
    reported: BTreeSet<&'static str>,
}

impl State {
    /// Whether a loaded state can be used.
    pub(super) fn valid(&self) -> bool {
        self.pads.valid() && self.effects.valid()
    }
}

impl Process {
    /// Calls that no other module knows. None if the name is unknown here too.
    pub(super) fn extra_call(
        &mut self,
        name: &str,
        args: [u32; 8],
        trap: u32,
        title: &content::Title,
    ) -> Result<Option<Outcome>, String> {
        if let Some(outcome) = self.table_call(name, args) {
            return Ok(Some(outcome));
        }
        let mangled = name.contains("__Q");
        // Those without a client. File calls have the others.
        if mangled || name.starts_with("ACP") || name.starts_with("TEMP") {
            return self.nn_call(name, args, title);
        }
        if name.starts_with("MEM") && name != "MEMSetBaseHeapHandle" {
            return self.heap_call(name, args);
        }
        if ["AX", "MIX", "DRCVS"].iter().any(|p| name.starts_with(p)) {
            return self.effect_call(name, args);
        }
        if ["KPAD", "WPAD", "VPAD", "HPAD", "WENC", "WBC"]
            .iter()
            .any(|p| name.starts_with(p))
        {
            return self.pad_call(name, args);
        }
        if name.starts_with("Swkbd") {
            return Ok(self.keyboard_call(name, args[0]));
        }
        if name.contains("flate") || matches!(name, "compress" | "compress2" | "uncompress") {
            return self.zlib_call(name, args);
        }
        if let Some(outcome) = self.net_call(name, args)? {
            return Ok(Some(outcome));
        }
        if let Some(value) = self.space_call(name, args)? {
            return Ok(Some(Outcome::Value(value)));
        }
        self.core_call(name, args, trap)
    }
    /// Memory for an object of a library, 0 if there is none left.
    fn keep(&mut self, size: u32) -> u32 {
        self.keep_aligned(size, 32)
    }
    fn keep_aligned(&mut self, size: u32, align: i32) -> u32 {
        self.system
            .store
            .get_or_insert_with(|| services::Heap::new(STORE.0, STORE.1))
            .alloc(size, align)
    }
    fn drop_kept(&mut self, p: u32) {
        if let Some(store) = &mut self.system.store {
            store.release(p);
        }
    }
    /// Writes to an output that may be missing. False for an invalid address.
    fn give(&mut self, p: u32, data: &[u8]) -> bool {
        p == 0 || self.mem.put(p, data).is_ok()
    }
    /// Calls a function of the application on this thread. `then` runs when it returns.
    fn call_then(&mut self, function: u32, args: &[u32], then: Then) -> Outcome {
        let frame = Frame {
            lr: self.cpu.lr,
            then,
        };
        let thread = self.kernel.current();
        self.system.frames.entry(thread).or_default().push(frame);
        self.cpu.gpr[3..3 + args.len()].copy_from_slice(args);
        self.cpu.lr = CONTINUE;
        self.cpu.pc = function;
        Outcome::Done
    }
    /// A function that was called by `call_then` has returned.
    pub(super) fn resume(&mut self) -> Result<(), String> {
        let thread = self.kernel.current();
        let frames = self.system.frames.get_mut(&thread);
        let Frame { lr, then } = frames
            .and_then(Vec::pop)
            .ok_or("unexpected return from a function")?;
        self.cpu.pc = lr;
        self.cpu.lr = lr;
        let outcome = match then {
            Then::Value(value) => Outcome::Value(value),
            Then::Calls { rest, value } => self.run_calls(rest, value),
            Then::Task {
                queue,
                task,
                left,
                start,
            } => {
                self.finish_task(queue, task, start);
                self.run_tasks(queue, left)
            }
            Then::Visit {
                heap,
                function,
                context,
                rest,
            } => self.visit(heap, function, context, rest),
        };
        if let Outcome::Value(value) = outcome {
            self.cpu.gpr[3] = value;
        }
        Ok(())
    }
    /// The application has created its base heaps. Those it left out keep their default.
    pub(super) fn prepared(&mut self) -> Result<(), String> {
        for ((_, heap), at) in BASE_HEAPS.into_iter().zip(base_handles()) {
            if self.mem.word(at) == 0 {
                self.mem.set(at, heap);
            }
        }
        *self.cpu = self.startup.pop().ok_or("unexpected return")?;
        Ok(())
    }
    pub(super) fn forget_thread(&mut self, thread: u32) {
        self.system.frames.remove(&thread);
    }
    fn visit(&mut self, heap: u32, function: u32, context: u32, mut rest: Vec<u32>) -> Outcome {
        let Some(block) = rest.pop() else {
            return Outcome::Value(0);
        };
        let then = Then::Visit {
            heap,
            function,
            context,
            rest,
        };
        self.call_then(function, &[block, heap, context], then)
    }

    fn long(&mut self, value: u64) -> Outcome {
        self.cpu.gpr[4] = value as u32;
        Outcome::Value((value >> 32) as u32)
    }

    /// Other functions of coreinit, sysapp and dmae.
    fn core_call(
        &mut self,
        name: &str,
        [a, b, c, d, e, f, _, _]: [u32; 8],
        trap: u32,
    ) -> Result<Option<Outcome>, String> {
        let m = &mut self.mem;
        let core = self.kernel.core() as usize;
        let value = match name {
            "ENVGetEnvironmentVariable" => {
                // The environment is empty.
                if c > 0 && Memory::range(b, 1) {
                    m.write(b, 1, 0);
                }
                u32::MAX
            }
            "OSGetSymbolName" => {
                if c > 0 && Memory::range(b, 1) {
                    m.write(b, 1, 0);
                }
                0
            }
            "OSIsMainCore" => u32::from(core == 1),
            "OSGetStackPointer" => self.cpu.gpr[1],
            // The number of the process that runs applications.
            "OSGetUPID" => 15,
            "OSGetSystemMessageQueue" => SYSTEM_QUEUE,
            "OSSetExceptionCallback" => self
                .system
                .exceptions
                .insert((a, core as u32), b)
                .unwrap_or(0),
            "OSSetExceptionCallbackEx" => {
                let cores = if a >= 3 {
                    0..3
                } else {
                    core as u32..core as u32 + 1
                };
                let old = self.system.exceptions.get(&(b, cores.start)).copied();
                for core in cores {
                    self.system.exceptions.insert((b, core), c);
                }
                old.unwrap_or(0)
            }
            "PPCSetFpIEEEMode" => {
                self.cpu.fpscr &= !4;
                0
            }
            "PPCSetFpNonIEEEMode" => {
                self.cpu.fpscr |= 4;
                0
            }
            "__PPCExit" | "PPCHalt" => {
                return Err(format!("application stopped, LR {:08x}", self.cpu.lr));
            }

            "MEMSetBaseHeapHandle" => {
                let old = base_heap(m, a);
                if let Some(i) = BASE_HEAPS.iter().position(|(kind, _)| *kind == a) {
                    m.set(HANDLES + i as u32 * 4, b);
                }
                old
            }
            "CoreInitDefaultHeap" => {
                for (p, (_, heap)) in [a, b, c].into_iter().zip(BASE_HEAPS) {
                    self.give(p, &heap.to_be_bytes());
                }
                0
            }
            "OSAllocFromSystem" => self.keep_aligned(a, b as i32),
            "OSFreeToSystem" => {
                self.drop_kept(a);
                0
            }
            "OSCalendarTimeToTicks" => {
                let ticks = calendar_ticks(m, a);
                return Ok(Some(self.long(ticks)));
            }
            "MCP_GetTitleId" => {
                let id = self.title.to_be_bytes();
                if self.give(b, &id) { 0 } else { u32::MAX }
            }
            "MCP_GetSystemVersion" => {
                // 5.5.x, the last version.
                let region = [b'J', b'U', b'E'][self.region.min(2) as usize];
                let mut data = [0; 16];
                for (i, v) in [5u32, 5, 5].iter().enumerate() {
                    data[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
                }
                data[12] = region;
                if self.give(b, &data) { 0 } else { u32::MAX }
            }

            "LCAlloc" => {
                let lo = LOCKED + core as u32 * LOCKED_SIZE;
                let size = a.max(1).div_ceil(LOCKED_BLOCK).saturating_mul(LOCKED_BLOCK);
                let gap = self.locked_gaps(core).find(|(_, n)| *n >= size);
                match gap {
                    Some((at, _)) => {
                        self.system.locked.insert(lo + at, size);
                        lo + at
                    }
                    None => 0,
                }
            }
            "LCDealloc" => {
                self.system.locked.remove(&a);
                0
            }
            "LCGetMaxSize" => LOCKED_SIZE,
            "LCGetAllocatableSize" => self.locked_gaps(core).map(|(_, n)| n).max().unwrap_or(0),
            "LCGetUnallocated" => self.locked_gaps(core).map(|(_, n)| n).sum(),
            "LCEnableDMA" => {
                self.system.dma[core] = true;
                1
            }
            "LCDisableDMA" => {
                self.system.dma[core] = false;
                0
            }
            "LCIsDMAEnabled" => self.system.dma[core].into(),
            "LCLoadDMABlocks" | "LCStoreDMABlocks" => {
                // Blocks of 32 bytes. A count of 0 means 128 as in the hardware register.
                let blocks = if c == 0 { 128 } else { c };
                m.copy(a, b, blocks.min(1 << 20) as usize * 32)?;
                0
            }
            "LCWaitDMAQueue" | "LCGetDMAQueueLength" => 0,

            "DMAECopyMem" => {
                let bytes = (c as usize).min(memory::LIMIT / 4) * 4;
                if d == 0 {
                    m.copy(a, b, bytes)?;
                } else {
                    let mut data = m.view(b, bytes)?.to_vec();
                    let unit = 1 << d.min(3);
                    data.chunks_mut(unit).for_each(<[u8]>::reverse);
                    m.put(a, &data)?;
                }
                return Ok(Some(self.transfer()));
            }
            "DMAEFillMem" => {
                let bytes = (c as usize).min(memory::LIMIT / 4) * 4;
                for word in m.view_mut(a, bytes)?.chunks_exact_mut(4) {
                    word.copy_from_slice(&b.to_be_bytes());
                }
                return Ok(Some(self.transfer()));
            }
            "DMAEGetLastSubmittedTimeStamp" | "DMAEGetRetiredTimeStamp" => {
                let n = self.system.transfers;
                return Ok(Some(self.long(n)));
            }

            _ if name.contains("Atomic") => return Ok(self.atomic(name, [a, b, c, d, e, f])),
            _ if name.contains("Stopwatch") => return self.stopwatch(name, a, b).map(Some),
            _ if name.contains("Coroutine") || name.ends_with("Context") => {
                return self.context_call(name, a, b);
            }
            _ if name.starts_with("MP") => return self.task_call(name, [a, b, c, d], trap),
            _ if name.starts_with("IM") => return Ok(self.saver_call(name, [a, b, c, d])),
            _ if name.starts_with("SYS") || name.starts_with("_SYS") => {
                return Ok(self.sysapp_call(name, [a, b, c, d]));
            }

            "snprintf" | "__os_snprintf" => {
                let mut args = format::Args::registers(&self.cpu, 6);
                self.print(a, b, c, &mut args)?
            }
            "sprintf" | "OSSprintf" => {
                let mut args = format::Args::registers(&self.cpu, 5);
                self.print(a, u32::MAX, b, &mut args)?
            }
            "vsnprintf" | "OSVSnprintf" => {
                let mut args = format::Args::list(m, d)?;
                self.print(a, b, c, &mut args)?
            }
            "vsprintf" => {
                let mut args = format::Args::list(m, c)?;
                self.print(a, u32::MAX, b, &mut args)?
            }
            "crc32" | "adler32" => {
                if b == 0 {
                    u32::from(name == "adler32")
                } else {
                    let data = m.view(b, c as usize)?;
                    if name == "crc32" {
                        zlib::crc32(a, data)
                    } else {
                        zlib::adler32(a, data)
                    }
                }
            }
            "zlibVersion" => text_at(0),
            "zlibCompileFlags" => 0x55,
            _ => return Ok(None),
        };
        Ok(Some(Outcome::Value(value)))
    }
    fn transfer(&mut self) -> Outcome {
        self.system.transfers += 1;
        self.long(self.system.transfers)
    }
    fn print(
        &mut self,
        to: u32,
        size: u32,
        text: u32,
        args: &mut format::Args,
    ) -> Result<u32, String> {
        let mut out = format::format(&self.mem, text, args);
        let len = out.len();
        if size > 0 {
            out.truncate(size as usize - 1);
            out.push(0);
            self.mem.put(to, &out)?;
        }
        Ok(len as u32)
    }
    /// Free offsets and sizes in the locked cache of a core.
    fn locked_gaps(&self, core: usize) -> impl Iterator<Item = (u32, u32)> {
        let lo = LOCKED + core as u32 * LOCKED_SIZE;
        let mut used: Vec<_> = self
            .system
            .locked
            .range(lo..lo + LOCKED_SIZE)
            .map(|(p, n)| (p - lo, *n))
            .collect();
        used.push((LOCKED_SIZE, 0));
        let mut at = 0;
        used.into_iter().filter_map(move |(p, n)| {
            let gap = (at, p - at);
            at = p + n;
            (gap.1 > 0).then_some(gap)
        })
    }

    /// Atomic operations. All cores take turns, so each call is one step.
    fn atomic(&mut self, name: &str, [a, b, c, d, e, f]: [u32; 6]) -> Option<Outcome> {
        let m = &mut self.mem;
        let wide = name.ends_with("64");
        let name = name.trim_end_matches("64");
        // A 64-bit argument begins in an odd register.
        let pair = |h: u32, l: u32| u64::from(h) << 32 | u64::from(l);
        let old = if wide { m.long(a) } else { m.word(a).into() };
        let (x, y) = if wide {
            (pair(c, d), pair(e, f))
        } else {
            (b.into(), c.into())
        };
        let mut store = |v: u64| {
            if wide {
                m.set_long(a, v)
            } else {
                m.set(a, v as u32)
            }
        };
        let bit = if wide { 1 << (b & 63) } else { 1 << (b & 31) };
        let new = match name {
            "OSGetAtomic" => old,
            "OSSetAtomic" | "OSSwapAtomic" => x,
            "OSAddAtomic" => old.wrapping_add(x),
            "OSAndAtomic" => old & x,
            "OSOrAtomic" => old | x,
            "OSXorAtomic" => old ^ x,
            "OSCompareAndSwapAtomic" | "OSCompareAndSwapAtomicEx" => {
                let same = old == x;
                if same {
                    store(y);
                }
                if name.ends_with("Ex") {
                    if wide {
                        // The pointer is the first argument on the stack.
                        let to = m.word(self.cpu.gpr[1].wrapping_add(8));
                        let to = if self.cpu.gpr[9] != 0 {
                            self.cpu.gpr[9]
                        } else {
                            to
                        };
                        m.set_long(to, old);
                    } else {
                        m.set(d, old as u32);
                    }
                }
                return Some(Outcome::Value(same.into()));
            }
            "OSTestAndClearAtomic" | "OSTestAndSetAtomic" => {
                store(if name.contains("Set") {
                    old | bit
                } else {
                    old & !bit
                });
                return Some(Outcome::Value((old & bit != 0).into()));
            }
            _ => return None,
        };
        if new != old {
            store(new);
        }
        Some(if wide {
            self.long(old)
        } else {
            Outcome::Value(old as u32)
        })
    }
    fn stopwatch(&mut self, name: &str, a: u32, b: u32) -> Result<Outcome, String> {
        const COUNT: u32 = 0x14;
        const TOTAL: u32 = 0x18;
        const MIN: u32 = 0x20;
        const MAX: u32 = 0x28;
        const START: u32 = 0x30;
        const RUNNING: u32 = 0x38;
        let now = self.mem.ticks();
        let m = &mut self.mem;
        if !Memory::range(a, 0x40) {
            return Err("invalid stopwatch".into());
        }
        let running = m.word(a + RUNNING) != 0;
        match name {
            "OSInitStopwatch" | "OSResetStopwatch" => {
                if name == "OSInitStopwatch" {
                    m.fill(a, 0x40, 0)?;
                    m.set(a + 0x10, b);
                }
                m.fill(a + COUNT, 0x40 - COUNT as usize, 0)?;
                m.set_long(a + MIN, i64::MAX as u64);
            }
            "OSStartStopwatch" => {
                m.set(a + RUNNING, 1);
                m.set_long(a + START, now);
            }
            "OSStopStopwatch" if running => {
                let time = now - m.long(a + START).min(now);
                let count = m.word(a + COUNT);
                let (total, min, max) = (m.long(a + TOTAL), m.long(a + MIN), m.long(a + MAX));
                m.set(a + COUNT, count + 1);
                m.set_long(a + TOTAL, total.wrapping_add(time));
                m.set_long(a + MIN, min.min(time));
                m.set_long(a + MAX, max.max(time));
                m.set(a + RUNNING, 0);
            }
            "OSCheckStopwatch" => {
                let mut total = m.long(a + TOTAL);
                if running {
                    total = total.wrapping_add(now - m.long(a + START).min(now));
                }
                return Ok(self.long(total));
            }
            _ => {}
        }
        Ok(Outcome::Value(0))
    }
    /// Coroutines and contexts: registers in memory of the application.
    fn context_call(&mut self, name: &str, a: u32, b: u32) -> Result<Option<Outcome>, String> {
        let valid = |p: u32, n: usize| {
            if Memory::range(p, n) {
                Ok(())
            } else {
                Err(format!("invalid registers at {p:08x}"))
            }
        };
        match name {
            "OSInitCoroutine" => {
                valid(a, 0x180)?;
                let stack = self.cpu.gpr[5];
                let m = &mut self.mem;
                m.fill(a, 0x180, 0)?;
                for (offset, value) in [
                    (0, b),
                    (0xc, stack),
                    (0x10, self.cpu.gpr[2]),
                    (0x14, self.cpu.gpr[13]),
                ] {
                    m.set(a + offset, value);
                }
            }
            "OSSaveCoroutine" => {
                valid(a, 0x180)?;
                self.save_coroutine(a);
            }
            "OSLoadCoroutine" => {
                valid(a, 0x180)?;
                self.load_coroutine(a);
                self.cpu.gpr[3] = b;
                return Ok(Some(Outcome::Done));
            }
            "OSSwitchCoroutine" => {
                valid(a, 0x180)?;
                valid(b, 0x180)?;
                self.save_coroutine(a);
                self.load_coroutine(b);
                return Ok(Some(Outcome::Done));
            }
            "OSInitContext" => {
                valid(a, 0x320)?;
                let stack = self.cpu.gpr[5];
                let m = &mut self.mem;
                m.fill(a, 0x320, 0)?;
                m.set_long(a, 0x4f53_436f_6e74_7874);
                m.set(a + 8 + 4, stack);
                m.set(a + 8 + 2 * 4, self.cpu.gpr[2]);
                m.set(a + 8 + 13 * 4, self.cpu.gpr[13]);
                m.set(a + 0x98, b);
            }
            "OSSaveContext" => {
                valid(a, 0x320)?;
                let (m, cpu) = (&mut self.mem, &self.cpu);
                m.set_long(a, 0x4f53_436f_6e74_7874);
                for (i, v) in cpu.gpr.iter().enumerate() {
                    // A load of this context returns 1 from here.
                    m.set(a + 8 + i as u32 * 4, if i == 3 { 1 } else { *v });
                }
                for (offset, v) in [
                    (0x88, cpu.cr),
                    (0x8c, cpu.lr),
                    (0x90, cpu.ctr),
                    (0x94, cpu.xer),
                    (0x98, cpu.lr),
                    (0x9c, cpu.msr),
                    (0xb4, cpu.fpscr),
                ] {
                    m.set(a + offset, v);
                }
                for (i, v) in cpu.fpr.iter().enumerate() {
                    m.set_long(a + 0xb8 + i as u32 * 8, v[0]);
                    m.set_long(a + 0x1e0 + i as u32 * 8, v[1]);
                }
                for i in 0..8 {
                    m.set(a + 0x1bc + i as u32 * 4, cpu.spr[912 + i]);
                }
            }
            "OSLoadContext" => {
                valid(a, 0x320)?;
                let (m, cpu) = (&mut self.mem, &mut self.cpu);
                for (i, v) in cpu.gpr.iter_mut().enumerate() {
                    *v = m.word(a + 8 + i as u32 * 4);
                }
                cpu.cr = m.word(a + 0x88);
                cpu.lr = m.word(a + 0x8c);
                cpu.ctr = m.word(a + 0x90);
                cpu.xer = m.word(a + 0x94);
                cpu.pc = m.word(a + 0x98);
                cpu.fpscr = m.word(a + 0xb4);
                for (i, v) in cpu.fpr.iter_mut().enumerate() {
                    v[0] = m.long(a + 0xb8 + i as u32 * 8);
                    v[1] = m.long(a + 0x1e0 + i as u32 * 8);
                }
                for i in 0..8 {
                    cpu.spr[912 + i] = m.word(a + 0x1bc + i as u32 * 4);
                }
                return Ok(Some(Outcome::Done));
            }
            _ => return Ok(None),
        }
        Ok(Some(Outcome::Value(0)))
    }
    fn save_coroutine(&mut self, p: u32) {
        let (m, cpu) = (&mut self.mem, &self.cpu);
        for (offset, v) in [
            (0, cpu.lr),
            (4, cpu.cr),
            (8, cpu.spr[913]),
            (0xc, cpu.gpr[1]),
            (0x10, cpu.gpr[2]),
            (0x14, cpu.gpr[13]),
        ] {
            m.set(p + offset, v);
        }
        for i in 0..18 {
            m.set(p + 0x18 + i * 4, cpu.gpr[14 + i as usize]);
            m.set_long(p + 0x60 + i * 8, cpu.fpr[14 + i as usize][0]);
            m.set_long(p + 0xf0 + i * 8, cpu.fpr[14 + i as usize][1]);
        }
    }
    fn load_coroutine(&mut self, p: u32) {
        let (m, cpu) = (&mut self.mem, &mut self.cpu);
        cpu.pc = m.word(p);
        cpu.lr = cpu.pc;
        cpu.cr = m.word(p + 4);
        cpu.spr[913] = m.word(p + 8);
        cpu.gpr[1] = m.word(p + 0xc);
        cpu.gpr[2] = m.word(p + 0x10);
        cpu.gpr[13] = m.word(p + 0x14);
        for i in 0..18 {
            cpu.gpr[14 + i as usize] = m.word(p + 0x18 + i * 4);
            cpu.fpr[14 + i as usize] = [m.long(p + 0x60 + i * 8), m.long(p + 0xf0 + i * 8)];
        }
    }

    /// Task queues of coreinit/taskqueue.h.
    fn task_call(
        &mut self,
        name: &str,
        [a, b, c, d]: [u32; 4],
        trap: u32,
    ) -> Result<Option<Outcome>, String> {
        let m = &mut self.mem;
        let size =
            if name.contains("TaskQ") || name.starts_with("MPEnque") || name.starts_with("MPDeque")
            {
                0x50
            } else {
                0x2c
            };
        if !Memory::range(a, size) {
            return Ok(Some(Outcome::Value(0)));
        }
        let state = m.word(a + 4);
        let value = match name {
            "MPInitTaskQ" => {
                m.fill(a, 0x50, 0)?;
                for (offset, v) in [(0, a), (4, 1), (0x38, b), (0x3c, c)] {
                    m.set(a + offset, v);
                }
                1
            }
            "MPTermTaskQ" => {
                m.set(a + 4, 0);
                1
            }
            "MPGetTaskQInfo" => {
                if !Memory::range(b, 0x14) {
                    return Ok(Some(Outcome::Value(0)));
                }
                for (to, from) in [(0, 4), (4, 8), (8, 0xc), (0xc, 0x10), (0x10, 0x18)] {
                    let v = m.word(a + from);
                    m.set(b + to, v);
                }
                1
            }
            "MPStartTaskQ" => {
                let ok = matches!(state, 1 | 8);
                if ok {
                    m.set(a + 4, 2);
                }
                ok.into()
            }
            "MPStopTaskQ" => {
                let running = m.word(a + 0x10) > 0;
                let ok = state == 2;
                if ok {
                    m.set(a + 4, if running { 4 } else { 8 });
                    self.kernel.wake_all(Wait::Queue(a));
                }
                ok.into()
            }
            "MPResetTaskQ" => {
                let ok = matches!(state, 8 | 16);
                if ok {
                    // All tasks of the queue can run again.
                    let (list, count) = (m.word(a + 0x38), m.word(a + 0x30));
                    for i in 0..count.min(m.word(a + 0x3c)) {
                        let task = m.word(list.wrapping_add(i * 4));
                        if Memory::range(task, 0x2c) {
                            m.set(task + 8, 2);
                        }
                    }
                    for (offset, v) in [
                        (4, 1),
                        (8, count),
                        (0xc, count),
                        (0x10, 0),
                        (0x18, 0),
                        (0x24, 0),
                    ] {
                        m.set(a + offset, v);
                    }
                }
                ok.into()
            }
            "MPEnqueTask" => {
                let count = m.word(a + 0x30);
                let list = m.word(a + 0x38);
                if count >= m.word(a + 0x3c)
                    || !Memory::range(b, 0x2c)
                    || !matches!(state, 1 | 2 | 4 | 8)
                    || !Memory::range(list.wrapping_add(count * 4), 4)
                {
                    0
                } else {
                    m.set(list + count * 4, b);
                    m.set(b + 4, a);
                    m.set(b + 8, 2);
                    for offset in [8, 0xc, 0x30] {
                        let v = m.word(a + offset);
                        m.set(a + offset, v + 1);
                    }
                    1
                }
            }
            "MPDequeTask" => self.next_task(a),
            "MPDequeTasks" => {
                let mut n = 0;
                while n < c {
                    let task = self.next_task(a);
                    if task == 0 {
                        break;
                    }
                    self.mem.set(b.wrapping_add(n * 4), task);
                    n += 1;
                }
                n
            }
            "MPWaitTaskQ" | "MPWaitTaskQWithTimeout" => {
                if state & b != 0 {
                    1
                } else if name == "MPWaitTaskQ" {
                    return Ok(Some(self.kernel_wait(a, trap)));
                } else {
                    // Time in ticks in the next pair of registers.
                    let ticks = (u64::from(c) << 32 | u64::from(d)).min(1 << 50);
                    let end = m.cycles + ticks * memory::TICK;
                    self.cpu.gpr[3] = 1;
                    return Ok(Some(self.block(Wait::Queue(a), None, end)));
                }
            }
            "MPRunTasksFromTaskQ" => return Ok(Some(self.run_tasks(a, b.max(1)))),
            "MPInitTask" => {
                m.fill(a, 0x2c, 0)?;
                for (offset, v) in [(0, a), (8, 1), (0xc, b), (0x10, c), (0x14, d), (0x1c, 3)] {
                    m.set(a + offset, v);
                }
                1
            }
            "MPTermTask" => 1,
            "MPGetTaskInfo" => {
                if !Memory::range(b, 0x14) {
                    return Ok(Some(Outcome::Value(0)));
                }
                for (to, from) in [(0, 8), (4, 0x18), (8, 0x1c), (0xc, 0x20), (0x10, 0x24)] {
                    let v = m.word(a + from);
                    m.set(b + to, v);
                }
                1
            }
            "MPGetTaskUserData" => m.word(a + 0x28),
            "MPSetTaskUserData" => {
                m.set(a + 0x28, b);
                0
            }
            "MPRunTask" => {
                if m.word(a + 8) != 2 && m.word(a + 8) != 1 {
                    0
                } else {
                    return Ok(Some(self.run_task(0, a, 0)));
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(Outcome::Value(value)))
    }
    fn kernel_wait(&mut self, queue: u32, trap: u32) -> Outcome {
        self.block(Wait::Queue(queue), Some(trap), kernel::NEVER)
    }
    /// Takes a task from a queue that was started.
    fn next_task(&mut self, queue: u32) -> u32 {
        let m = &mut self.mem;
        let (index, count) = (m.word(queue + 0x24), m.word(queue + 0x30));
        if m.word(queue + 4) != 2 || index >= count {
            return 0;
        }
        let list = m.word(queue + 0x38);
        let task = m.word(list.wrapping_add(index * 4));
        m.set(queue + 0x24, index + 1);
        let ready = m.word(queue + 0xc);
        m.set(queue + 0xc, ready.saturating_sub(1));
        task
    }
    /// Runs tasks until the queue has none left. `left` is how many of them a core takes at
    /// once, 0 after a single task.
    fn run_tasks(&mut self, queue: u32, left: u32) -> Outcome {
        if left == 0 {
            return Outcome::Value(1);
        }
        let task = self.next_task(queue);
        if !Memory::range(task, 0x2c) {
            return Outcome::Value(1);
        }
        let running = self.mem.word(queue + 0x10);
        self.mem.set(queue + 0x10, running + 1);
        self.run_task(queue, task, left)
    }
    fn run_task(&mut self, queue: u32, task: u32, left: u32) -> Outcome {
        let core = self.kernel.core();
        let m = &mut self.mem;
        m.set(task + 8, 4);
        m.set(task + 0x1c, core);
        let start = m.ticks();
        let (function, args) = (
            m.word(task + 0xc),
            [m.word(task + 0x10), m.word(task + 0x14)],
        );
        let then = Then::Task {
            queue,
            task,
            left,
            start,
        };
        self.call_then(function, &args, then)
    }
    fn finish_task(&mut self, queue: u32, task: u32, start: u64) {
        let result = self.cpu.gpr[3];
        let m = &mut self.mem;
        let time = m.ticks() - start;
        m.set(task + 0x18, result);
        m.set_long(task + 0x20, time);
        m.set(task + 8, 8);
        if queue == 0 {
            return;
        }
        let running = m.word(queue + 0x10).saturating_sub(1);
        let finished = m.word(queue + 0x18) + 1;
        m.set(queue + 0x10, running);
        m.set(queue + 0x18, finished);
        let state = if finished >= m.word(queue + 8) {
            16
        } else if m.word(queue + 4) == 4 && running == 0 {
            8
        } else {
            return;
        };
        m.set(queue + 4, state);
        self.kernel.wake_all(Wait::Queue(queue));
    }

    /// Power saving of coreinit/energysaver.h and im.h. Nothing dims or turns off.
    fn saver_call(&mut self, name: &str, [a, b, c, d]: [u32; 4]) -> Option<Outcome> {
        /// Remaining and full time in seconds.
        const DIM: u32 = 300;
        const DOWN: u32 = 3600;
        // Stored inverted, both are on at the start.
        let [dim, apd] = self.system.saver.map(|off| !off);
        let mut state = None;
        let output = match name {
            "IMDisableDim" => {
                state = Some((0, true));
                None
            }
            "IMEnableDim" => {
                state = Some((0, false));
                None
            }
            "IMDisableAPD" => {
                state = Some((1, true));
                None
            }
            "IMEnableAPD" => {
                state = Some((1, false));
                None
            }
            "IMIsDimEnabled" | "IMGetDimEnableDRC" | "IMGetDimEnableTV" => Some((a, dim.into())),
            "IMIsAPDEnabled" => Some((a, apd.into())),
            "IMIsAPDEnabledBySysSettings" => Some((a, 1)),
            "IMGetTimeBeforeAPD" | "IMGetAPDPeriod" => Some((a, DOWN)),
            "IMGetTimeBeforeDimming" | "IMGetDimPeriod" => Some((a, DIM)),
            "IM_Open" => return Some(Outcome::Value(1)),
            "IM_GetRuntimeParameter" | "IM_GetNvParameterWithoutHandleAndItb" => {
                Some((b, parameter(a, dim, apd)))
            }
            "IM_GetParameter" | "IM_GetNvParameter" => Some((d, parameter(c, dim, apd))),
            _ => return None,
        };
        if let Some((i, off)) = state {
            self.system.saver[i] = off;
        }
        let ok = output.is_none_or(|(p, value): (u32, u32)| self.give(p, &value.to_be_bytes()));
        return Some(if ok {
            self.async_reply(name, 0)
        } else {
            Outcome::Value(u32::MAX)
        });
        fn parameter(id: u32, dim: bool, apd: bool) -> u32 {
            match id {
                1 | 9 | 10 => dim.into(),
                2 => DIM,
                3 => apd.into(),
                4 => DOWN,
                _ => 0,
            }
        }
    }
    /// Calls the callback of an IOS request that takes one: result and context.
    fn async_reply(&mut self, name: &str, result: u32) -> Outcome {
        let (callback, context) = match name {
            "IM_GetParameter" | "IM_GetNvParameter" => (self.cpu.gpr[7], self.cpu.gpr[8]),
            _ => (0, 0),
        };
        if callback == 0 {
            return Outcome::Value(result);
        }
        self.call_then(callback, &[result, context], Then::Value(0))
    }

    /// Arguments of the application and switches to other applications. No other
    /// application exists here.
    fn sysapp_call(&mut self, name: &str, [a, b, _, _]: [u32; 4]) -> Option<Outcome> {
        let value = match name {
            "SYSGetArguments" => {
                let mut caller = [0; 16];
                caller[..4].copy_from_slice(&15u32.to_be_bytes());
                caller[8..].copy_from_slice(&self.title.to_be_bytes());
                // The blocks in r3 ask for arguments by number. There are none in a direct
                // start, so the blocks stay as they are.
                if self.give(b, &caller) { 0 } else { u32::MAX }
            }
            "SYSGetCallerTitleId" => return Some(self.long(self.title)),
            "_SYSGetSystemApplicationTitleId" | "_SYSGetSystemApplicationTitleIdByProdArea" => {
                let area = if name.ends_with("Area") {
                    b.trailing_zeros().min(2)
                } else {
                    self.region.min(2)
                };
                return Some(self.long(system_title(a, area)));
            }
            _ => return None,
        };
        Some(Outcome::Value(value))
    }
}

/// Title IDs of the system applications by SYSTEM_APP_ID (WiiUBrew, Title database).
fn system_title(id: u32, area: u32) -> u64 {
    const MENU: u64 = 0x0005_0010_0000_0000;
    const APPLET: u64 = 0x0005_0030_0000_0000;
    let title = match id {
        0 => MENU | 0x1004_0000,
        1..=8 => MENU | (0x1004_7000 + (u64::from(id) - 1) * 0x1000),
        9 => APPLET | 0x1001_700a,
        10 => MENU | 0x1005_a000,
        11 => MENU | 0x1006_2000,
        _ => return 0,
    };
    title + u64::from(area) * 0x100
}

/// Ticks of a calendar time since 2000. The fields may exceed their ranges.
fn calendar_ticks(m: &mut Memory, p: u32) -> u64 {
    let mut field = |i: u32| i64::from(m.word(p.wrapping_add(i * 4)) as i32);
    let [sec, min, hour, day, month, year] = [0, 1, 2, 3, 4, 5].map(&mut field);
    let (msec, usec) = (field(8), field(9));
    let year = year + month.div_euclid(12);
    let month = month.rem_euclid(12);
    // Days before a year of the Gregorian calendar.
    let before = |y: i64| {
        y * 365 + (y - 1).div_euclid(4) - (y - 1).div_euclid(100) + (y - 1).div_euclid(400)
    };
    let leap = i64::from(year % 4 == 0 && (year % 100 != 0 || year % 400 == 0));
    let months = [31, 28 + leap, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let days = before(year) - before(2000) + months[..month as usize].iter().sum::<i64>() + day - 1;
    let secs = days * 86400 + hour * 3600 + min * 60 + sec;
    let us = i128::from(secs) * 1_000_000 + i128::from(msec) * 1000 + i128::from(usec);
    (us * 62_156_250).div_euclid(1_000_000) as i64 as u64
}
