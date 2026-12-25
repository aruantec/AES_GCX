use super::{ops::Op, *};
use kernel::{Hot, Interrupts, Library, Message, Outcome};

/// Resolves the calls that run most often when a program is loaded.
pub(super) fn hot(name: &str) -> Option<Hot> {
    Some(match name {
        "OSGetCurrentThread" => Hot::CurrentThread,
        "OSGetCoreId" => Hot::Core,
        "OSLockMutex" => Hot::Lock(true),
        "OSFastMutex_Lock" => Hot::Lock(false),
        "OSTryLockMutex" => Hot::TryLock(true),
        "OSFastMutex_TryLock" => Hot::TryLock(false),
        "OSUnlockMutex" => Hot::Unlock(true),
        "OSFastMutex_Unlock" => Hot::Unlock(false),
        "OSAcquireSpinLock" => Hot::SpinLock(true),
        "OSUninterruptibleSpinLock_Acquire" => Hot::SpinLock(false),
        "OSTryAcquireSpinLock" => Hot::SpinTry(true),
        "OSUninterruptibleSpinLock_TryAcquire" => Hot::SpinTry(false),
        "OSReleaseSpinLock" => Hot::SpinRelease(true),
        "OSUninterruptibleSpinLock_Release" => Hot::SpinRelease(false),
        "__ghsLock" => Hot::LibraryLock(Library::Global),
        "__ghsUnlock" => Hot::LibraryUnlock(Library::Global),
        "__ghs_mtx_lock" => Hot::LibraryLock(Library::Mutex),
        "__ghs_mtx_unlock" => Hot::LibraryUnlock(Library::Mutex),
        "__ghs_flock_file" => Hot::LibraryLock(Library::File),
        "__ghs_funlock_file" => Hot::LibraryUnlock(Library::File),
        "OSGetTick" => Hot::Tick,
        "OSGetTime" => Hot::Time,
        "OSGetSystemTick" => Hot::SystemTick,
        "OSGetSystemTime" => Hot::SystemTime,
        "OSBlockMove" | "memmove" | "memcpy" => Hot::Copy,
        "OSBlockSet" | "memset" => Hot::Fill,
        "DCZeroRange" => Hot::Zero,
        // Translated code has to hear of it, see `WiiU::system`.
        "ICInvalidateRange" => return None,
        _ if cache(name) && Op::find(name).is_none() => Hot::Nothing,
        "OSGetThreadSpecific" => Hot::Specific,
        "OSSetThreadSpecific" => Hot::SetSpecific,
        "OSDisableInterrupts" => Hot::Interrupts(Interrupts::Disable),
        "OSEnableInterrupts" => Hot::Interrupts(Interrupts::Enable),
        "OSRestoreInterrupts" => Hot::Interrupts(Interrupts::Restore),
        "OSResetEvent" => Hot::ResetEvent,
        "OSSignalEvent" => Hot::SignalEvent,
        "OSWaitEvent" => Hot::WaitEvent,
        "OSSendMessage" => Hot::Message(Message::Send),
        "OSReceiveMessage" => Hot::Message(Message::Receive),
        "OSPeekMessage" => Hot::Message(Message::Peek),
        "OSSignalSemaphore" => Hot::SignalSemaphore,
        "OSYieldThread" => Hot::Yield,
        _ => return None,
    })
}
/// Stores the OSCalendarTime of a number of microseconds since 2000.
fn calendar(m: &mut Memory, at: u32, us: i128) -> Result<(), String> {
    let secs = us.div_euclid(1_000_000);
    let days = secs.div_euclid(86400);
    // Gregorian cycles, assuming the Cafe epoch 2000-01-01 (Saturday).
    let mut year = 2000 + 400 * days.div_euclid(146097);
    let mut day = days.rem_euclid(146097);
    let leap = |y: i128| i128::from(y % 4 == 0 && (y % 100 != 0 || y % 400 == 0));
    while day >= 365 + leap(year) {
        day -= 365 + leap(year);
        year += 1
    }
    let yday = day;
    let mut month = 0;
    for n in [31, 28 + leap(year), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] {
        if day < n {
            break;
        }
        day -= n;
        month += 1;
    }
    let parts = [
        secs.rem_euclid(60),
        secs.div_euclid(60).rem_euclid(60),
        secs.div_euclid(3600).rem_euclid(24),
        day + 1,
        month,
        year,
        (days + 6).rem_euclid(7),
        yday,
        us.div_euclid(1000).rem_euclid(1000),
        us.rem_euclid(1000),
    ];
    if !Memory::range(at, 40) {
        return Err("invalid calendar destination".into());
    }
    for (i, p) in parts.iter().enumerate() {
        m.set(at + i as u32 * 4, *p as u32)
    }
    Ok(())
}
/// Data in memory is always coherent, so caches and barriers have nothing to do.
fn cache(name: &str) -> bool {
    matches!(
        name,
        "DCFlushRange"
            | "DCStoreRange"
            | "DCFlushRangeNoSync"
            | "DCStoreRangeNoSync"
            | "DCInvalidateRange"
            | "DCTouchRange"
            | "ICInvalidateRange"
            | "OSMemoryBarrier"
            | "OSCoherencyBarrier"
            | "OSEnforceInorderIO"
    )
}

// Calls of the system other than those for threads. Never save a host handle or
// a wall-clock reading.
#[derive(Serialize, Deserialize)]
pub(super) struct Heap {
    // Disjoint half-open free ranges and live allocations. Allocating from
    // either end preserves alignment padding for subsequent requests.
    pub free: BTreeMap<u32, u32>,
    /// End and whether it was allocated from the tail.
    pub live: BTreeMap<u32, (u32, bool)>,
    /// Prefers the smallest range that fits to the first one.
    pub nearest: bool,
}
impl Heap {
    pub fn new(lo: u32, hi: u32) -> Self {
        Self {
            free: BTreeMap::from([(lo, hi)]),
            live: BTreeMap::new(),
            nearest: false,
        }
    }
    /// Lowest and highest address, None without any memory.
    pub fn bounds(&self) -> Option<(u32, u32)> {
        let first = [self.free.keys().next(), self.live.keys().next()];
        let last = [
            self.free.values().next_back().copied(),
            self.live.values().next_back().map(|(end, _)| *end),
        ];
        Some((
            *first.into_iter().flatten().min()?,
            last.into_iter().flatten().max()?,
        ))
    }
    /// Changes the size of an allocation without moving it.
    pub fn resize(&mut self, p: u32, len: u32) -> bool {
        let Some(&(end, tail)) = self.live.get(&p) else {
            return false;
        };
        let len = len.max(1).checked_next_multiple_of(4);
        let Some(new) = len.and_then(|len| p.checked_add(len)) else {
            return false;
        };
        if new > end && self.free.get(&end).is_none_or(|hi| *hi < new) {
            return false;
        }
        // The rest is free up to the end of the range behind.
        let hi = self.free.remove(&end).unwrap_or(end);
        if new < hi {
            self.free.insert(new, hi);
        }
        self.live.insert(p, (new, tail));
        true
    }
    pub fn largest(&self, alignment: i32) -> u32 {
        let align = alignment.unsigned_abs().max(4);
        if !align.is_power_of_two() {
            return 0;
        }
        let mask = align - 1;
        // There may be no aligned address behind a range near the end of the address space.
        let left = |(&lo, &hi): (&u32, &u32)| hi.checked_sub(lo.checked_add(mask)? & !mask);
        self.free.iter().filter_map(left).max().unwrap_or(0)
    }
    pub fn alloc(&mut self, len: u32, alignment: i32) -> u32 {
        let align = alignment.unsigned_abs().max(4);
        if !align.is_power_of_two() {
            return 0;
        }
        let mask = align - 1;
        let size = len.max(1);
        let from_tail = alignment < 0;
        let fit = |(&lo, &hi): (&u32, &u32)| {
            let p = if from_tail {
                hi.checked_sub(size)? & !mask
            } else {
                lo.checked_add(mask)? & !mask
            };
            (p >= lo && p.checked_add(size)? <= hi).then_some((lo, p, hi))
        };
        let block = if self.nearest {
            let fits = self.free.iter().filter_map(fit);
            fits.min_by_key(|(lo, _, hi)| hi - lo)
        } else if from_tail {
            self.free.iter().rev().find_map(fit)
        } else {
            self.free.iter().find_map(fit)
        };
        let Some((lo, p, hi)) = block else { return 0 };
        self.free.remove(&lo);
        if lo < p {
            self.free.insert(lo, p);
        }
        if p + size < hi {
            self.free.insert(p + size, hi);
        }
        self.live.insert(p, (p + size, from_tail));
        p
    }
    pub fn release(&mut self, p: u32) {
        let Some((mut hi, _)) = self.live.remove(&p) else {
            return;
        };
        let mut lo = p;
        if let Some((&start, &end)) = self.free.range(..p).next_back()
            && end == p
        {
            lo = start;
            self.free.remove(&lo);
        }
        if let Some(end) = self.free.remove(&hi) {
            hi = end
        }
        self.free.insert(lo, hi);
    }
}
// Synthetic offline profile. The public WUT nn/ffl/miidata.h declares
// the record size and field offsets. Use the portable store byte order and
// CRC-16/XMODEM described at https://www.3dbrew.org/wiki/Mii. No console ID.
pub(super) fn offline_profile() -> [u8; 96] {
    let mut data = [0u8; 96];
    data[..4].copy_from_slice(&[3, 1, 0, 0x40]);
    data[4..12].copy_from_slice(b"GCXU0001");
    data[12..16].copy_from_slice(&0x90000001u32.to_be_bytes());
    data[16..22].copy_from_slice(&[2, 0, 0, 0, 0, 1]);
    for (i, c) in "Player".encode_utf16().enumerate() {
        data[26 + 2 * i..28 + 2 * i].copy_from_slice(&c.to_le_bytes());
    }
    data[46] = 64;
    data[47] = 64;
    // A face with the default sizes and positions of the WiiBrew page "Mii Data". Zero is
    // outside of the documented range for some of them.
    for (at, fields) in [
        // Type, color, size and thickness, then rotation, distance and height.
        (0x34, [(2, 0), (4, 9), (3, 13), (0, 0)]),
        (0x36, [(4, 0), (2, 5), (12, 9), (0, 0)]),
        (0x38, [(6, 0), (1, 5), (4, 8), (3, 12)]),
        (0x3a, [(6, 0), (2, 5), (10, 9), (0, 0)]),
        // Nose, mouth, beard, glasses and mole.
        (0x3c, [(1, 0), (4, 5), (9, 9), (0, 0)]),
        (0x3e, [(23, 0), (4, 9), (3, 13), (0, 0)]),
        (0x40, [(13, 0), (0, 0), (0, 0), (0, 0)]),
        (0x42, [(4, 6), (10, 10), (0, 0), (0, 0)]),
        (0x44, [(4, 7), (10, 11), (0, 0), (0, 0)]),
        (0x46, [(4, 1), (2, 5), (20, 10), (0, 0)]),
    ] {
        let value = fields.iter().fold(0u16, |v, (n, shift)| v | n << shift);
        data[at..at + 2].copy_from_slice(&value.to_le_bytes());
    }
    let mut crc = 0u16;
    for byte in &data[..94] {
        crc ^= u16::from(*byte) << 8;
        for _ in 0..8 {
            crc = (crc << 1) ^ if crc & 0x8000 != 0 { 0x1021 } else { 0 };
        }
    }
    data[94..].copy_from_slice(&crc.to_be_bytes());
    data
}

/// The function of the graphics library with this name, if it never has to wait.
pub(super) fn direct(name: &str) -> Option<Op> {
    Op::find(name).filter(|op| !matches!(op, Op::GX2WaitForFlip | Op::GX2WaitForFreeScanBuffer))
}

/// The state of proc_ui. The application starts in the foreground and stays there without a
/// network, and its HOME button is allowed. The callbacks are for changes of this, also those
/// for the foreground (type 0), so that none is called.
#[derive(Default, Serialize, Deserialize)]
pub(super) struct Interface {
    running: bool,
    callbacks: Vec<Callback>,
}
#[derive(Serialize, Deserialize, Clone, Copy)]
struct Callback {
    /// ProcUICallbackType
    kind: u32,
    entry: u32,
    param: u32,
    priority: u32,
    /// Another core than the one that polls the messages.
    core: Option<u8>,
}
impl Interface {
    /// True if a state from outside names existing cores only.
    pub fn valid(&self) -> bool {
        let mut cores = self.callbacks.iter().filter_map(|c| c.core);
        cores.all(|core| usize::from(core) < kernel::CORES)
    }
}
/// Memory for one callback in the pool of the application. The pool is not used, so the
/// size is our own choice.
const CALLBACK_SIZE: u32 = 32;
/// Most callbacks that are kept.
const CALLBACKS: usize = 256;

impl Process {
    /// A call of the graphics library or for the data cache.
    #[inline]
    pub(super) fn graphics(&mut self, op: Op) -> Result<(), String> {
        let args = self.cpu.gpr[3..11].try_into().unwrap();
        self.cpu.pc = self.cpu.lr;
        self.mem.cycles += kernel::CALL;
        self.graphics_call(op, args)
    }
    fn graphics_call(&mut self, op: Op, args: [u32; 8]) -> Result<(), String> {
        if op >= Op::GX2RSetAllocator && op <= Op::GX2RIsUserMemory {
            return self
                .resource(op, args)
                .map(|known| debug_assert!(known, "{}", op.name()));
        }
        let thread = self.kernel.current();
        self.cpu.gpr[3] = self
            .video
            .call_op(op, args, &mut self.mem, &self.cpu, thread)?;
        if let Some(low) = self.video.low_result(op) {
            self.cpu.gpr[4] = low;
        }
        for kind in self.video.raised.drain(..) {
            self.kernel.expect_work(self.mem.cycles, kind);
        }
        Ok(())
    }
    pub(super) fn allocate_default(&mut self, size: u32, align: i32) -> u32 {
        self.allocate(DEFAULT_HEAP, size, align)
    }
    pub(super) fn free_default(&mut self, p: u32) {
        if let Some(heap) = self.heaps.get_mut(&DEFAULT_HEAP) {
            heap.release(p)
        }
    }
    pub(super) fn allocate(&mut self, heap: u32, size: u32, align: i32) -> u32 {
        let p = self
            .heaps
            .get_mut(&heap)
            .map_or(0, |h| h.alloc(size, align));
        if p != 0 {
            self.allocated(heap, p, size);
        }
        p
    }
    pub(super) fn call(
        &mut self,
        name: &str,
        title: &content::Title,
        imports: &Imports,
    ) -> Result<(), String> {
        let [a, b, c, d, e, f, g, h] = self.cpu.gpr[3..11].try_into().unwrap();
        let trap = self.cpu.pc;
        self.cpu.pc = self.cpu.lr;
        let time = self.mem.ticks();
        self.mem.cycles += kernel::CALL;
        if let Some(outcome) = self.thread_call(name, [a, b, c, d, e, f, g, h], trap)? {
            if let Outcome::Value(v) = outcome {
                self.cpu.gpr[3] = v;
            }
            return Ok(());
        }
        let m = &mut self.mem;
        let status = match name {
            _ if name.starts_with("UC") => {
                config::call_in_region(name, [a, b, c, d, e, f, g, h], m, self.region)
                    .ok_or("unsupported system configuration call")??
            }
            "OSGetSystemInfo" => INFO,
            "OSGetTick" => self.clock_ticks().wrapping_add(time) as u32,
            "OSGetSystemTick" => time as u32,
            "OSTicksToCalendarTime" => {
                let ticks = ((i64::from(a) << 32) | i64::from(b)) as i128;
                calendar(m, c, (ticks * 1_000_000).div_euclid(62_156_250))?;
                0
            }
            "FSTimeToCalendarTime" => {
                let us = i128::from(u64::from(a) << 32 | u64::from(b));
                calendar(m, c, us - i128::from(fs::DECADES) * 1_000_000)?;
                0
            }
            "OSGetTime" | "OSGetSystemTime" => {
                let time = match name {
                    "OSGetTime" => self.clock_ticks().wrapping_add(time),
                    _ => time,
                };
                self.cpu.gpr[4] = time as u32;
                (time >> 32) as u32
            }
            "OSGetTitleID" => {
                self.cpu.gpr[4] = self.title as u32;
                (self.title >> 32) as u32
            }
            "OSGetThreadSpecific" => self.specific(a),
            "OSSetThreadSpecific" => self.set_specific(a, b),
            "OSIsAddressRangeDCValid" => m.allows(a, b as usize, false) as u32,
            "OSIsDebuggerInitialized" | "OSIsDebuggerPresent" => 0,
            "OSGetConsoleType" => 0x03000050,
            "OSGetSecurityLevel" => 0,
            "OSBlockSet" | "memset" => {
                m.fill(a, c as usize, b as u8)?;
                a
            }
            "OSBlockMove" | "memmove" | "memcpy" => {
                if c > 0 {
                    m.copy(a, b, c as usize)?;
                }
                a
            }
            "DCZeroRange" => {
                m.fill(a, b as usize, 0)?;
                0
            }
            _ if cache(name) && Op::find(name).is_none() => 0,
            "MEMGetBaseHeapHandle" => system::base_heap(m, a),
            "MEMAllocFromDefaultHeap" => {
                let heap = system::base_heap(m, 1);
                self.allocate(heap, a, 16)
            }
            "MEMGetSizeForMBlockExpHeap" => self
                .heaps
                .values()
                .filter_map(|heap| heap.live.get(&a))
                .map(|(end, _)| end.saturating_sub(a))
                .min()
                .unwrap_or(0),
            "MEMAllocFromDefaultHeapEx" => {
                let heap = system::base_heap(m, 1);
                self.allocate(heap, a, b as i32)
            }
            "MEMAllocFromExpHeapEx" | "MEMAllocFromFrmHeapEx" => self.allocate(a, b, c as i32),
            "MEMCreateExpHeapEx" | "MEMCreateFrmHeapEx" => {
                if b < 0x100 || !Memory::range(a, b as usize) {
                    0
                } else {
                    self.heaps.insert(a, Heap::new(a + 0x100, a + b));
                    self.describe_heap(a, name.contains("Exp"), b, c)
                }
            }
            "MEMGetTotalFreeSizeForExpHeap" => self
                .heaps
                .get(&a)
                .map(|h| h.free.iter().map(|(p, end)| end.saturating_sub(*p)).sum())
                .unwrap_or(0),
            "MEMGetAllocatableSizeForExpHeapEx" | "MEMGetAllocatableSizeForFrmHeapEx" => {
                self.heaps.get(&a).map(|h| h.largest(b as i32)).unwrap_or(0)
            }
            "MEMDestroyExpHeap" | "MEMDestroyFrmHeap" => {
                self.heaps.remove(&a);
                self.forget_heap(a);
                a
            }
            "MEMFreeToDefaultHeap" | "MEMFreeToExpHeap" => {
                let (id, ptr) = if name == "MEMFreeToDefaultHeap" {
                    (system::base_heap(m, 1), a)
                } else {
                    (a, b)
                };
                if let Some(h) = self.heaps.get_mut(&id) {
                    h.release(ptr)
                }
                0
            }
            "MEMFreeToFrmHeap" => {
                if let Some(h) = self.heaps.get_mut(&a) {
                    let list: Vec<_> = h
                        .live
                        .iter()
                        .filter_map(|(&p, &(_, tail))| {
                            (b & (1 << u32::from(tail)) != 0).then_some(p)
                        })
                        .collect();
                    for p in list {
                        h.release(p)
                    }
                }
                0
            }
            _ if name.starts_with("OSDynLoad_") && !name.contains("RPL") => {
                match self.dynload_call(name, [a, b, c, d, e, f, g, h], title, imports)? {
                    Some(Outcome::Value(value)) => value,
                    Some(Outcome::Done) => return Ok(()),
                    None => return Err("unimplemented loader call".into()),
                }
            }
            "ErrEulaDrawTV" | "ErrEulaDrawDRC" => {
                if self.viewer.draws(name == "ErrEulaDrawDRC") {
                    self.video.draw_dialog(&self.viewer, m)?;
                }
                0
            }
            _ if name.starts_with("ErrEula") => self.viewer.call(name, a, m),
            "OSReport" | "OSConsoleWrite" | "OSVReport" => 0,
            "OSIsHomeButtonMenuEnabled" => self.home_enabled as u32,
            "OSEnableHomeButtonMenu" => {
                self.home_enabled = a != 0;
                1
            }
            "OSSetThreadDeallocator" => {
                if !Memory::range(a, 0x5d4) {
                    return Err("invalid thread".into());
                }
                let old = m.word(a + 0x5d0);
                m.set(a + 0x5d0, b);
                old
            }
            "OSDetachThread" => {
                if !Memory::range(a, 0x5d4) {
                    return Err("invalid thread".into());
                }
                let attr = m.read(a + 0x325, 1);
                m.write(a + 0x325, 1, attr | 8);
                0
            }
            "__OSReadRegister32Ex" => m.word(0x01012000 + ((a & 15) * 256 + (b & 255)) * 4),
            "__OSWriteRegister32Ex" => {
                m.set(0x01012000 + ((a & 15) * 256 + (b & 255)) * 4, c);
                0
            }
            "OSReadRegister16" => m.read(0x01010000 + (a & 0xfff) * 2, 2),
            "OSWriteRegister16" => {
                m.write(0x01010000 + (a & 0xfff) * 2, 2, b);
                0
            }
            "bspGetHardwareVersion" => {
                m.set(a, BOARD);
                0
            }
            // Foreground-only execution has no release or reacquisition callbacks.
            "OSDriver_Register" => {
                if c == 0 {
                    return Err("missing driver interface".into());
                }
                self.drivers.insert(c, [a, b, d]);
                0
            }
            "LCHardwareIsAvailable" => 1,
            "MCP_Open" => 1,
            "MCP_Close" => 0,
            "MCP_GetSysProdSettings" => {
                m.fill(b, 0x46, 0)?;
                let area = 1 << self.region;
                m.set(b, area);
                m.set(b + 8, area);
                if self.region == 2 {
                    m.put(b + 16, b"PAL\0")?
                } else {
                    m.put(b + 16, b"NTSC\0")?
                }
                0
            }
            "__ghs_flock_ptr" => 0x01004200,
            "__ghs_flock_create" => {
                m.set(a, a);
                0
            }
            "__ghs_flock_destroy" => 0,
            "__gh_set_errno" | "__gh_errno_ptr" | "__gh_get_errno" => {
                let key = (self.kernel.current(), u32::MAX);
                let ptr = if let Some(&p) = self.tls.get(&key) {
                    p
                } else {
                    let p = (0x01020000..0x01030000)
                        .step_by(4)
                        .find(|p| !self.tls.values().any(|v| v == p))
                        .ok_or("no free errno slots")?;
                    self.tls.insert(key, p);
                    m.set(p, 0);
                    p
                };
                match name {
                    "__gh_set_errno" => {
                        m.set(ptr, a);
                        0
                    }
                    "__gh_get_errno" => m.word(ptr),
                    _ => ptr,
                }
            }
            // The only connected input device is the GamePad.
            // No host microphone is opened. Per WUT mic/mic.h report
            // initialization failure and reject operations on invalid handles.
            "MICInit" => {
                if d != 0 {
                    m.set(d, (-5i32) as u32)
                }
                u32::MAX
            }
            "MICClose" | "MICOpen" | "MICGetState" | "MICGetStatus" | "MICSetDataConsumed"
            | "MICSetState" | "MICUninit" => (-2i32) as u32,
            "WPADInit"
            | "WPADGetSpeakerVolume"
            | "WPADControlMotor"
            | "WPADDisconnect"
            | "WPADRegisterAllocator"
            | "WPADEnableURCC"
            | "WPADCanSendStreamData"
            | "WPADIsMplsAttached"
            | "KPADSetMplsWorkarea"
            | "KPADSetConnectCallback"
            | "KPADEnableDPD"
            | "KPADDisableDPD"
            | "KPADDisableMpls"
            | "KPADEnableMpls" => 0,
            "KPADInitEx" => 1,
            "KPADGetMplsWorkSize" => 0x1000,
            "WPADSendStreamData" | "WPADControlSpeaker" => u32::MAX,
            "WPADProbe" => {
                if b != 0 {
                    m.set(b, 0xfd)
                }
                u32::MAX
            }
            "KPADReadEx" => {
                if d != 0 {
                    m.set(d, (-2i32) as u32)
                }
                0
            }
            // One local offline profile. No Nintendo Network services.
            // There is no post applet result in a standalone session.
            // A disconnected console. Never bind a guest socket to the host.
            "Initialize__Q2_2nn2acFv"
            | "Close__Q2_2nn2acFv"
            | "socket_lib_init"
            | "socket_lib_finish"
            | "set_resolver_allocator" => 0,
            "Connect__Q2_2nn2acFv" => 0xa0000000,
            "GetAssignedAddress__Q2_2nn2acFPUl" | "GetAssignedSubnet__Q2_2nn2acFPUl" => {
                m.set(a, 0);
                0xa0000000
            }
            "GetLastErrorCode__Q2_2nn2acFPUi" => {
                m.set(a, 1);
                0
            }
            "IsApplicationConnected__Q2_2nn2acFPb" => {
                m.write(a, 1, 0);
                0
            }
            "socket" | "mw_socket" | "socketclose" => u32::MAX,
            "socketlasterr" => 100,
            "IsInitialized__Q2_2nn4bossFv" => self.boss as u32,
            "Initialize__Q2_2nn4bossFv" => {
                self.boss = true;
                0
            }
            "GetBossState__Q2_2nn4bossFv" | "IsRegistered__Q3_2nn4boss4TaskCFv" => 0,
            "Initialize__Q3_2nn4boss4TaskFPCcUi"
            | "Initialize__Q3_2nn4boss17PlayReportSettingFPvUi"
            | "Set__Q3_2nn4boss17PlayReportSettingFUiT1"
            | "Set__Q3_2nn4boss17PlayReportSettingFPCcUi" => 0,
            "Register__Q3_2nn4boss4TaskFRQ3_2nn4boss11TaskSetting"
            | "StartScheduling__Q3_2nn4boss4TaskFb" => 0xa0000000,
            "IsInitialized__Q2_2nn2fpFv" => self.friends as u32,
            "Initialize__Q2_2nn2fpFv" => {
                self.friends = true;
                0
            }
            "GetMyPrincipalId__Q2_2nn2fpFv"
            | "IsOnline__Q2_2nn2fpFv"
            | "IsFriendRequestAllowed__Q2_2nn2fpFv"
            | "Logout__Q2_2nn2fpFv"
            | "SetNotificationHandler__Q2_2nn2fpFUiPFQ3_2nn2fp16NotificationTypeUiPv_vPv" => 0,
            "LoginAsync__Q2_2nn2fpFPFQ2_2nn6ResultPv_vPv"
            | "RegisterAccountAsync__Q2_2nn2fpFPFQ2_2nn6ResultPv_vPv" => 0xa0000000,
            "GetFriendList__Q2_2nn2fpFPUiT1UiT3" | "GetFriendListAll__Q2_2nn2fpFPUiT1UiT3" => {
                m.set(b, 0);
                0
            }
            "GetResultByPostApp__Q2_2nn3olvFv"
            | "IsInitialized__Q2_2nn3olvFv"
            | "Finalize__Q2_2nn3olvFv" => 0,
            "TestFlags__Q3_2nn3olv18DownloadedDataBaseCFUi" => 0,
            "SetWork__Q3_2nn3olv15InitializeParamFPUcUi"
            | "SetReportTypes__Q3_2nn3olv15InitializeParamFUi" => 0,
            "Initialize__Q2_2nn3olvFPCQ3_2nn3olv15InitializeParam"
            | "GetResultWithUploadedPostDataByPostApp__Q2_2nn3olvFPQ3_2nn3olv16UploadedPostData" => {
                0xa0000000
            }
            "Initialize__Q2_2nn3actFv"
            | "Finalize__Q2_2nn3actFv"
            | "HasNfsAccount__Q2_2nn3actFv"
            | "IsNetworkAccount__Q2_2nn3actFv"
            | "IsNetworkAccountEx__Q2_2nn3actFUc"
            | "GetPrincipalId__Q2_2nn3actFv"
            | "GetSimpleAddressId__Q2_2nn3actFv" => 0,
            "GetPrincipalIdEx__Q2_2nn3actFPUiUc" | "GetSimpleAddressIdEx__Q2_2nn3actFPUiUc" => {
                // Local profiles have neither a network ID nor a location.
                if !matches!(b, 1 | 0xfe) || !Memory::range(a, 4) {
                    self.cpu.gpr[3] = u32::MAX;
                    return Ok(());
                }
                m.set(a, 0);
                0
            }
            // The public nn/act client ABI returns a 64-bit ID. Model one
            // local player per application namespace, unrelated to network IDs.
            "GetTransferableIdEx__Q2_2nn3actFPULUiUc" => {
                // The Mii library asks for the ID of the console itself, slot 0xff, and
                // does not start without one.
                if matches!(c, 1 | 0xfe | 0xff) {
                    let user = if c == 0xff { 0xff } else { 1 };
                    m.put(a, &((u64::from(b) << 32) | user).to_be_bytes())?;
                    0
                } else {
                    u32::MAX
                }
            }
            "GetTransferableId__Q2_2nn3actFUi" => {
                self.cpu.gpr[4] = 1;
                a
            }
            "GetSlotNo__Q2_2nn3actFv" | "GetNumOfAccounts__Q2_2nn3actFv" => 1,
            "GetPersistentIdEx__Q2_2nn3actFUc" => {
                if matches!(a, 1 | 0xfe) {
                    0x80000001
                } else {
                    0
                }
            }
            // The account whose restrictions apply to an account. Titles stop without a
            // slot that exists. The local user has none of another account.
            "GetParentalControlSlotNoEx__Q2_2nn3actFPUcUc" => {
                let own = matches!(b, 1 | 0xfe);
                m.write(a, 1, own.into());
                if own { 0 } else { u32::MAX }
            }
            "GetMiiName__Q2_2nn3actFPw" => {
                m.fill(a, 22, 0)?;
                for (i, c) in "Player".encode_utf16().enumerate() {
                    m.write(a + i as u32 * 2, 2, u32::from(c))
                }
                0
            }
            "GetAccountId__Q2_2nn3actFPc" => {
                // A profile without a network account has none. A title takes an error
                // for a broken account.
                m.write(a, 1, 0);
                0
            }
            "IsSlotOccupied__Q2_2nn3actFUc" => (a == 1) as u32,
            "GetMiiEx__Q2_2nn3actFP12FFLStoreDataUc" | "GetMii__Q2_2nn3actFP12FFLStoreData" => {
                if name.starts_with("GetMiiEx") && !matches!(b, 1 | 0xfe) {
                    u32::MAX
                } else {
                    m.put(a, &offline_profile())?;
                    0
                }
            }
            "GetUuidEx__Q2_2nn3actFP7ACTUuidUc" | "GetUuid__Q2_2nn3actFP7ACTUuid" => {
                m.put(a, b"GCXU-OFFLINE-001")?;
                0
            }
            "GetUtcOffset__Q2_2nn3actFv" => {
                self.cpu.gpr[4] = 0;
                0
            }
            "OSSavesDone_ReadyToRelease"
            | "OSSetScreenCapturePermission"
            | "OSEnableForegroundExit" => 0,
            "SAVEGetSharedDataTitlePath"
            | "SAVEGetSharedSaveDataPath"
            | "SAVEGetNoDeleteSaveDataPath" => {
                // Always initialize the output. Some clients try the returned
                // path even when another title's volume is missing.
                if e > 0 {
                    m.write(d, 1, 0);
                }
                let id = (u64::from(a) << 32) | u64::from(b);
                let path = if c == 0 { String::new() } else { m.string(c)? };
                let dest = match name {
                    "SAVEGetSharedDataTitlePath" if id == mii::TITLE => Some(mii::path(&path)),
                    "SAVEGetSharedDataTitlePath" if id == self.title => {
                        Some(format!("/vol/content/{}", path.trim_start_matches('/')))
                    }
                    "SAVEGetSharedSaveDataPath" if mii::MAKER.contains(&id) => {
                        super::save::mii_path(&mut self.files.saves, &path)
                    }
                    _ => None,
                };
                match dest {
                    Some(dest) if dest.len() < e as usize => {
                        m.put(d, dest.as_bytes())?;
                        m.write(d + dest.len() as u32, 1, 0);
                        0
                    }
                    _ => (-6i32) as u32,
                }
            }
            "ProcUIInShutdown" => 0,
            "ProcUIInitEx" | "ProcUIClearCallbacks" | "ProcUIInit" | "ProcUIShutdown" => {
                self.interface.callbacks.clear();
                if name != "ProcUIClearCallbacks" {
                    self.interface.running = name != "ProcUIShutdown";
                }
                0
            }
            "ProcUIIsRunning" => self.interface.running.into(),
            "ProcUICalcMemorySize" => a.min(1 << 16) * CALLBACK_SIZE,
            "ProcUIRegisterCallback" | "ProcUIRegisterCallbackCore" => {
                if a < 6 && b != 0 && self.interface.callbacks.len() < CALLBACKS {
                    let current = self.kernel.core();
                    let core = name.ends_with("Core").then_some(e);
                    let list = &mut self.interface.callbacks;
                    list.push(Callback {
                        kind: a,
                        entry: b,
                        param: c,
                        priority: d,
                        core: core.filter(|c| *c < 3 && *c != current).map(|c| c as u8),
                    });
                    list.sort_by_key(|u| u.priority);
                    self.anchors = [self.cpu.gpr[2], self.cpu.gpr[13]];
                }
                0
            }
            // The start is no change to the foreground.
            "ProcUIProcessMessages" => 0,
            "OSFatal" | "OSPanic" | "exit" | "_Exit" => {
                return Err(format!("application stopped, LR {:08x}", self.cpu.lr));
            }
            _ if fs::known(name) => {
                let args = [a, b, c, d, e, f, g, h];
                if let Outcome::Value(v) = self.file_call(name, args, title)? {
                    self.cpu.gpr[3] = v;
                }
                return Ok(());
            }
            _ if let Some(op) = Op::find(name) => {
                return self.graphics_call(op, [a, b, c, d, e, f, g, h]);
            }
            _ if (name.starts_with("AX") || name.starts_with("MIX")) && !system::sound(name) => {
                let core = self.kernel.core() as usize;
                if name.contains("Register") {
                    self.anchors = [self.cpu.gpr[2], self.cpu.gpr[13]];
                }
                let value = self
                    .audio
                    .call(name, [a, b, c, d, e, f, g, h], m, &self.cpu, core)?;
                if let Some((f, args)) = self.audio.call.take() {
                    self.call_guest(f, &args, Some(value));
                    return Ok(());
                }
                if name == "AXUserEnd" {
                    self.flush_sound();
                }
                value
            }
            _ if name.starts_with("H264DEC") => {
                let reply = self
                    .movie
                    .call(name, [a, b, c, d, e, f, g, h], m, &self.cpu)?;
                self.cpu.gpr[3] = reply.value;
                let mut list = reply.callbacks;
                list.reverse();
                self.call_all(&list, reply.value);
                if let Some(end) = reply.until {
                    self.block(kernel::Wait::Sleep, None, end);
                }
                return Ok(());
            }
            _ => match self.extra_call(name, [a, b, c, d, e, f, g, h], trap, title)? {
                Some(Outcome::Value(value)) => value,
                Some(Outcome::Done) => return Ok(()),
                None => return Err(format!("unimplemented import from {:08x}", self.cpu.lr)),
            },
        };
        self.cpu.gpr[3] = status;
        Ok(())
    }
}

#[test]
fn states_name_cores_that_exist() {
    let mut app = super::tests::sample();
    for (core, good) in [(Some(2), true), (None, true), (Some(3), false)] {
        app.process.interface.callbacks = vec![Callback {
            kind: 0,
            entry: 0x0200_0000,
            param: 0,
            priority: 0,
            core,
        }];
        let state = app.save_state().unwrap();
        assert_eq!(app.load_state(&state).is_ok(), good, "{core:?}");
    }
}
