//! Threads on three cores, their synchronization, alarms and time.
//!
//! References: WUT headers coreinit/thread.h, mutex.h, fastmutex.h, condition.h,
//! semaphore.h, event.h, messagequeue.h, rendezvous.h and alarm.h for the calls,
//! structures and descriptions, https://wut.devkitpro.org
//!
//! The cores take turns on one host thread. A round gives each core the same span of
//! guest time, so a run depends on nothing but the guest and its input. If no core has
//! a thread to run, time moves to the next timer.
//!
//! Assumptions:
//! - One instruction takes one core cycle, a call of the system CALL cycles. The search
//!   for another thread in OSYieldThread takes YIELD more, a free choice.
//! - Threads of one priority do not preempt each other unless the running one has a run
//!   quantum. The system preempts a thread only for one with a higher priority, and then
//!   it goes behind the others of its own: a title waits in a loop without a call for a
//!   thread of the same priority and core. Priorities are not inherited.
//! - A request to cancel a thread ends it before it gets a lock and after it has released
//!   one, so it does not keep the lock of that call. A request to suspend acts at once.
//! - The owner and count of a fast mutex are kept in its unnamed last words.
//! - The timeout of OSWaitEventWithTimeout is in nanoseconds.
//! - The start of a periodic alarm is a time from now, as WUT describes it. A value of at
//!   least OSGetTime at the start of the process is taken for a time of that clock.
//! - The GPU raises the event of a time stamp WORK cycles after the call, so the caller
//!   goes on first.
//! - Alarm callbacks run on the core that set the alarm, on a stack of the system.
//! - The quantization registers 2 to 5 of a new thread select u8, u16, s8 and s16
//!   without a scale, as the public homebrew runtime of the earlier consoles sets them.
//!   Titles load through them without a write of their own.
use super::*;
use memory::TICK;
use std::collections::{BTreeSet, VecDeque};

pub(super) const CORES: usize = 3;
/// Core cycles of a round, about 5 microseconds.
const ROUND: u64 = 6000;
/// Core cycles charged for a system call.
pub(super) const CALL: u64 = 60;
/// Core cycles charged in addition for OSYieldThread.
const YIELD: u64 = 1000;
/// 60000 / 1001 fields for each second.
pub(super) const FIELD: u64 = 1_243_125_000 * 1001 / 60_000;
/// 3 ms, the period of the sound renderer.
pub(super) const SOUND: u64 = 3_729_375;
/// 50 microseconds from a call to the event of its work.
const WORK: u64 = 62_156;
/// Most events of the GPU that wait at a time.
const EVENTS: usize = 1024;
const SERVICE: u32 = 0x0104_0000;
/// Return address of a function that was called by the system.
pub(super) const RETURN: u32 = 0x0100_0018;
/// Locks a mutex again after a condition variable. Not visible to applications.
pub(super) const RELOCK: u32 = 0x0100_0020;
pub(super) const NEVER: u64 = u64::MAX;
/// Threads of cores 0 and 2 that exist before the application starts. They are idle
/// until OSRunThread gives them a function.
const IDLE_THREADS: [(u32, u32, u32); 2] =
    [(0x0100_1800, 0x4f48_0000, 1), (0x0100_2000, 0x4f50_0000, 4)];
const IDLE_STACK: u32 = 0x8_0000;

#[derive(Serialize, Deserialize, PartialEq, Eq, Clone, Copy, Debug)]
pub(super) enum Wait {
    Mutex(u32),
    Library(u32),
    Condition(u32),
    Semaphore(u32),
    Event(u32),
    Read(u32),
    Write(u32),
    Join(u32),
    Rendezvous(u32),
    /// A queue of the application or a task queue.
    Queue(u32),
    Sleep,
    Vsync,
    Flip,
    /// A thread of the system without work.
    Service,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Return {
    pc: u32,
    value: Option<u32>,
    /// The target is another function called by the system.
    nested: bool,
}
#[derive(Serialize, Deserialize)]
pub(super) struct Thread {
    /// Registers while another thread uses the core.
    cpu: Box<Cpu>,
    pub priority: i32,
    pub affinity: u32,
    suspended: i32,
    wait: Option<Wait>,
    /// End of a timed wait.
    deadline: u64,
    /// Order among threads of one priority.
    turn: u64,
    core: Option<u8>,
    masked: bool,
    /// Longest time on a core while others of its priority wait, 0 without a limit, and
    /// the time since it got the core. In core cycles.
    quantum: u64,
    ran: u64,
    /// Return addresses and results behind calls made by the system.
    pub returns: Vec<Return>,
}
impl Thread {
    fn new(cpu: Cpu, priority: i32, affinity: u32) -> Self {
        Self {
            cpu: Box::new(cpu),
            priority,
            affinity,
            suspended: 0,
            wait: None,
            deadline: NEVER,
            turn: 0,
            core: None,
            masked: false,
            quantum: 0,
            ran: 0,
            returns: Vec::new(),
        }
    }
    fn ready(&self) -> bool {
        self.wait.is_none() && self.suspended <= 0
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Kernel {
    pub threads: BTreeMap<u32, Thread>,
    /// Threads on the cores, 0 without one.
    running: [u32; CORES],
    core: usize,
    /// Start and end of the current round.
    start: u64,
    end: u64,
    /// Cores that have to choose a thread again.
    changed: u8,
    /// Next timer, 0 if unknown.
    next: u64,
    turn: u64,
    pub exits: BTreeMap<u32, u32>,
    alarms: BTreeMap<u32, Alarm>,
    /// Callbacks that wait for a thread of the system.
    calls: [VecDeque<(u32, [u32; 4])>; CORES],
    /// The next completion of a file command.
    files: u64,
    /// End and kind of work of the GPU that raises an event.
    work: VecDeque<(u64, u32)>,
    pub vsync: u64,
    pub sound: u64,
    /// The next callback for a sample of the GamePad.
    pads: u64,
    libraries: BTreeMap<u32, (u32, u32)>,
    /// Threads that were asked to end.
    cancels: BTreeSet<u32>,
    /// A thread has had a run quantum.
    limited: bool,
}
#[derive(Serialize, Deserialize, Clone, Copy)]
struct Alarm {
    /// In ticks of the time base.
    when: u64,
    period: u64,
    callback: u32,
    core: u8,
}

/// What a call leaves in the registers.
pub(super) enum Outcome {
    Value(u32),
    /// The thread waits or its registers are complete.
    Done,
}
use Outcome::*;

/// Registers of a new thread.
pub(super) fn registers() -> Cpu {
    let mut cpu = Cpu::new();
    for i in 2..6 {
        cpu.spr[912 + i] = (i as u32 + 2) * 0x1_0001;
    }
    cpu
}

impl Kernel {
    pub fn new(cpu: Cpu) -> (Self, Box<Cpu>) {
        let mut threads = BTreeMap::new();
        let mut main = Thread::new(registers(), 16, 2);
        main.core = Some(1);
        threads.insert(THREAD, main);
        for i in 0..CORES {
            let mut service = Thread::new(registers(), -1, 1 << i);
            service.wait = Some(Wait::Service);
            threads.insert(SERVICE + i as u32 * 0x800, service);
        }
        let kernel = Self {
            threads,
            running: [0, THREAD, 0],
            core: 1,
            start: 0,
            end: ROUND,
            changed: 7,
            next: 0,
            turn: 0,
            exits: IDLE_THREADS.map(|(id, ..)| (id, 0)).into(),
            alarms: BTreeMap::new(),
            calls: Default::default(),
            files: NEVER,
            work: VecDeque::new(),
            vsync: FIELD,
            sound: SOUND,
            pads: NEVER,
            libraries: BTreeMap::new(),
            cancels: BTreeSet::new(),
            limited: false,
        };
        (kernel, Box::new(cpu))
    }
    pub fn valid(&self) -> bool {
        self.core < CORES
            && self.threads.contains_key(&THREAD)
            && self.threads.values().all(|t| t.cpu.spr.len() == 1024)
            && self
                .running
                .iter()
                .all(|id| *id == 0 || self.threads.contains_key(id))
    }
    pub fn core(&self) -> u32 {
        self.core as u32
    }
    /// The thread on the active core, 0 without one.
    pub fn current(&self) -> u32 {
        self.running[self.core]
    }
    /// End of the span of the active core.
    #[cfg_attr(
        not(all(feature = "dynarec", target_arch = "x86_64")),
        allow(dead_code)
    )]
    pub fn end(&self) -> u64 {
        self.end
    }
    /// The thread on a core.
    #[cfg(test)]
    pub fn running(&self, core: usize) -> Option<u32> {
        Some(self.running[core]).filter(|id| *id != 0)
    }
    /// Whether the thread of the system of a core runs a callback or will get one.
    #[cfg(test)]
    pub fn called(&self, core: usize) -> bool {
        let id = SERVICE + core as u32 * 0x800;
        !self.work.is_empty()
            || !self.calls[core].is_empty()
            || self.threads[&id].wait != Some(Wait::Service)
    }
    #[cfg(test)]
    pub fn expected(&self) -> usize {
        self.work.len()
    }
    #[cfg(test)]
    pub fn waiting(&self) -> usize {
        self.threads.values().filter(|t| t.wait.is_some()).count()
    }
    pub fn describe(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        for (id, t) in &self.threads {
            let _ = write!(
                out,
                "\n{id:08x} priority {} cores {:x} {:?} suspended {} until {}",
                t.priority,
                t.affinity,
                t.wait,
                t.suspended,
                if t.deadline == NEVER { 0 } else { t.deadline }
            );
        }
        out
    }
    fn thread(&mut self) -> &mut Thread {
        let id = self.current();
        self.threads.get_mut(&id).expect("running thread")
    }
    /// Takes the core from its thread if another one of its priority can run there.
    /// The registers of the thread have to be stored.
    fn give_way(&mut self, id: u32) {
        let core = self.core;
        let Some(mine) = self.threads.get(&id).map(|t| t.priority) else {
            return;
        };
        let other = self.threads.iter().any(|(other, t)| {
            *other != id
                && t.ready()
                && t.core.is_none()
                && t.affinity >> core & 1 != 0
                && t.priority <= mine
        });
        self.turn += 1;
        let turn = self.turn;
        if let Some(t) = self.threads.get_mut(&id) {
            t.turn = turn;
            t.ran = 0;
            if other {
                t.core = None;
                self.running[core] = 0;
                self.changed = 7;
            }
        }
    }
    fn wake_one(&mut self, id: u32) {
        self.turn += 1;
        let turn = self.turn;
        if let Some(t) = self.threads.get_mut(&id) {
            t.wait = None;
            t.deadline = NEVER;
            t.turn = turn;
            self.changed = 7;
            self.next = 0;
        }
    }
    /// Waiting threads, the one with the highest priority first.
    fn waiters(&self, reason: Wait) -> Vec<u32> {
        let mut list: Vec<_> = self
            .threads
            .iter()
            .filter(|(_, t)| t.wait == Some(reason))
            .map(|(id, t)| (t.priority, t.turn, *id))
            .collect();
        list.sort_unstable();
        list.into_iter().map(|(_, _, id)| id).collect()
    }
    pub fn wake_all(&mut self, reason: Wait) {
        for id in self.waiters(reason) {
            self.wake_one(id);
        }
    }
    fn wake_first(&mut self, reason: Wait) -> Option<u32> {
        let id = self.waiters(reason).first().copied()?;
        self.wake_one(id);
        Some(id)
    }
    /// Announces the completion of a file command.
    pub fn finish_file_at(&mut self, when: u64) {
        self.files = self.files.min(when);
        self.next = 0;
    }
    pub fn sample_pads_at(&mut self, when: u64) {
        self.pads = when;
        self.next = 0;
    }
    /// The GPU got work at `now` that raises an event of this kind.
    pub fn expect_work(&mut self, now: u64, kind: u32) {
        if self.work.len() < EVENTS {
            self.work.push_back((now + WORK, kind));
            self.next = 0;
        }
    }
    fn next_event(&mut self) -> u64 {
        if self.next != 0 {
            return self.next;
        }
        let alarm = self
            .alarms
            .values()
            .map(|a| a.when.saturating_mul(TICK))
            .min();
        let sleep = self.threads.values().map(|t| t.deadline).min();
        let fixed = [self.vsync, self.sound, self.pads, self.files].map(Some);
        let work = self.work.front().map(|w| w.0);
        self.next = [alarm, sleep, work]
            .into_iter()
            .chain(fixed)
            .flatten()
            .min()
            .unwrap_or(NEVER)
            .max(1);
        self.next
    }
}

/// Writes the thread structures that exist before the application starts.
pub(super) fn prepare(m: &mut Memory) {
    for (id, stack, size, affinity, state) in [(THREAD, 0x4fff_ff00, 0x10_0000, 2, 2)]
        .into_iter()
        .chain(IDLE_THREADS.map(|(id, stack, affinity)| (id, stack, IDLE_STACK, affinity, 8)))
    {
        describe_thread(m, id, 16, stack, size, affinity);
        m.write(id + 0x324, 1, state);
        m.set(id + 0x328, 0);
        let name = DEFAULT_NAMES + (affinity >> 1) * 16;
        let _ = m.put(name, format!("Default Core {}\0", affinity >> 1).as_bytes());
        m.set(id + THREAD_NAME, name);
        m.set(id + CORE, affinity >> 1);
    }
}
/// Fields of an OSThread that the application may read.
fn describe_thread(m: &mut Memory, id: u32, priority: u32, stack: u32, size: u32, attr: u32) {
    for (offset, v) in [
        // "OSContxt"
        (0, 0x4f53_436f),
        (4, 0x6e74_7874),
        (0x320, 0x7448_7244),
        (0x328, 1),
        (0x32c, priority),
        (0x330, priority),
        (0x394, stack),
        (0x398, stack - size),
        // A thread of the application.
        (0x5bc, 2),
        (0x5c8, stack),
        (CANCEL_STATE, 1),
    ] {
        m.set(id + offset, v);
    }
    m.write(id + 0x324, 1, 1);
    m.write(id + 0x325, 1, attr);
    m.write(id + 0x326, 2, 0x8000);
}
/// The core in the context of a thread.
const CORE: u32 = 0x1dc;
/// Values of OSSetThreadSpecific.
const SPECIFIC: u32 = 0x57c;
const SPECIFICS: u32 = 16;
const THREAD_NAME: u32 = 0x5c0;
/// Names of the threads that exist at the start. Their text is our own choice.
const DEFAULT_NAMES: u32 = 0x0100_7600;
const CLEANUP: u32 = 0x5cc;
const CANCEL_STATE: u32 = 0x5d4;
const REQUEST: u32 = 0x5d8;
const QUANTUM: u32 = 0x5f8;
/// Word in the thread queue of a mutex, a spin lock or a semaphore that is set while a
/// thread may wait, so that the usual release does not have to look for one.
const WAITED: u32 = 0xc;
/// The same for a semaphore or an event.
const QUEUE: u32 = 0x10;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Message {
    Send,
    Receive,
    Peek,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Interrupts {
    Disable,
    Enable,
    Restore,
}
/// Locks of the C library.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Library {
    Global,
    Mutex,
    File,
}
impl Library {
    fn key(self, a: u32) -> u32 {
        match self {
            Self::Global => 0,
            Self::File => a | 1 << 31,
            Self::Mutex => a,
        }
    }
}
/// Calls that are resolved when a program is loaded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Hot {
    CurrentThread,
    Core,
    /// Those with `true` test for a request to end the thread.
    Lock(bool),
    TryLock(bool),
    Unlock(bool),
    SpinLock(bool),
    SpinTry(bool),
    SpinRelease(bool),
    LibraryLock(Library),
    LibraryUnlock(Library),
    Tick,
    Time,
    SystemTick,
    SystemTime,
    Copy,
    Fill,
    Zero,
    /// Caches and barriers.
    Nothing,
    Specific,
    SetSpecific,
    Interrupts(Interrupts),
    ResetEvent,
    SignalEvent,
    WaitEvent,
    Message(Message),
    SignalSemaphore,
    Yield,
}

impl Process {
    /// Gives a thread its first registers. It takes part in scheduling from now on.
    fn start_thread(&mut self, id: u32, entry: u32, args: [u32; 2], suspended: i32) {
        let m = &mut self.mem;
        let mut cpu = registers();
        cpu.gpr[1] = (m.word(id + 0x394) & !15).saturating_sub(32);
        cpu.gpr[2] = self.cpu.gpr[2];
        cpu.gpr[13] = self.cpu.gpr[13];
        cpu.gpr[3] = args[0];
        cpu.gpr[4] = args[1];
        cpu.lr = EXIT;
        cpu.pc = entry;
        m.set(id + 0x39c, entry);
        m.set(id + 0x328, suspended as u32);
        m.write(id + 0x324, 1, 1);
        let k = &mut self.kernel;
        // Without a core in the attributes a thread stays on that of its creator.
        let affinity = match m.read(id + 0x325, 1) & 7 {
            0 => 1 << k.core,
            cores => cores,
        };
        k.exits.remove(&id);
        let mut t = Thread::new(cpu, m.word(id + 0x330) as i32, affinity);
        t.suspended = suspended;
        t.quantum = m.long(id + QUANTUM).saturating_mul(TICK);
        k.limited |= t.quantum != 0;
        k.turn += 1;
        t.turn = k.turn;
        k.threads.insert(id, t);
        k.cancels.remove(&id);
        k.changed = 7;
    }
    /// Puts the best thread on the active core.
    fn pick(&mut self) {
        let k = &mut self.kernel;
        let core = k.core;
        let old = k.running[core];
        k.changed &= !(1 << core);
        if let Some(t) = k.threads.get(&old)
            && t.masked
            && t.ready()
        {
            return;
        }
        let best = k
            .threads
            .iter()
            .filter(|(_, t)| {
                t.ready()
                    && t.affinity >> core & 1 != 0
                    && t.core.is_none_or(|c| usize::from(c) == core)
            })
            .min_by_key(|(id, t)| (t.priority, **id != old, t.turn))
            .map_or(0, |(id, _)| *id);
        if best == old {
            return;
        }
        if let Some(t) = k.threads.get_mut(&old) {
            t.core = None;
            if t.ready() {
                // It lost the core and goes behind the others of its priority.
                k.turn += 1;
                t.turn = k.turn;
            }
            // Another core may take it.
            k.changed |= 7 & !(1 << core);
        }
        self.swap_out();
        let k = &mut self.kernel;
        k.running[core] = best;
        if let Some(t) = k.threads.get_mut(&best) {
            t.core = Some(core as u8);
            t.ran = 0;
            self.mem.set(best + CORE, core as u32);
        }
        self.swap_out();
    }
    /// Prefers any other thread of the same priority. A title can wait for its other
    /// threads in a loop with this call.
    fn yield_core(&mut self) {
        self.mem.cycles += YIELD;
        let me = self.kernel.current();
        self.swap_out();
        self.kernel.give_way(me);
        self.swap_out();
    }
    /// Exchanges the registers with those stored for the running thread.
    fn swap_out(&mut self) {
        let id = self.kernel.current();
        if let Some(t) = self.kernel.threads.get_mut(&id) {
            std::mem::swap(&mut t.cpu, &mut self.cpu);
            t.cpu.release();
        }
    }
    /// Selects what the active core executes. Returns false if it has nothing to do in
    /// this round.
    pub(super) fn enter(&mut self) -> bool {
        let k = &self.kernel;
        if k.changed >> k.core & 1 != 0 || !k.threads.get(&k.current()).is_some_and(Thread::ready) {
            self.pick();
        }
        // The application can read the number of the core there.
        self.cpu.spr[1007] = self.kernel.core as u32;
        self.kernel.current() != 0 && self.mem.cycles < self.kernel.end
    }
    /// Goes on with the next core or the next round.
    pub(super) fn advance(&mut self) -> Result<(), String> {
        self.swap_out();
        let k = &mut self.kernel;
        let id = k.current();
        if k.limited
            && let Some(t) = k.threads.get_mut(&id)
            && t.quantum != 0
        {
            t.ran = t
                .ran
                .saturating_add(self.mem.cycles.saturating_sub(k.start));
            if t.ran >= t.quantum && !t.masked && t.ready() {
                k.give_way(id);
            }
        }
        k.core += 1;
        if k.core == CORES {
            k.core = 0;
            k.start = k.end;
            // A change on the last core may concern the first one.
            let idle = k.running.iter().all(|id| *id == 0)
                && !k.threads.values().any(|t| t.ready() && t.affinity & 7 != 0);
            let event = k.next_event();
            if idle {
                k.start = k.start.max(event);
            }
            self.mem.cycles = k.start;
            if event <= k.start {
                self.events()?;
            }
            let k = &mut self.kernel;
            let next = k.next_event().max(k.start + ROUND / 8);
            k.end = next.min(k.start + ROUND);
        }
        self.mem.cycles = self.kernel.start;
        self.swap_out();
        Ok(())
    }
    /// Runs all timers that are due. The registers of all threads are stored.
    fn events(&mut self) -> Result<(), String> {
        let now = self.kernel.start;
        let k = &mut self.kernel;
        k.next = 0;
        let due: Vec<_> = k
            .threads
            .iter()
            .filter(|(_, t)| t.deadline <= now)
            .map(|(id, t)| (t.deadline, *id))
            .collect();
        for (_, id) in due {
            // The result of a wait that ended early was set by whoever ended it.
            k.wake_one(id);
        }
        let ticks = now / TICK;
        let mut due: Vec<_> = k
            .alarms
            .iter()
            .filter(|(_, a)| a.when <= ticks)
            .map(|(p, a)| (a.when, *p))
            .collect();
        due.sort_unstable();
        for (when, ptr) in due {
            let alarm = k.alarms[&ptr];
            if alarm.period == 0 {
                k.alarms.remove(&ptr);
                self.mem.set(ptr + 0x3c, 0);
            } else {
                let next = ticks + alarm.period - (ticks - when) % alarm.period;
                self.mem.set_long(ptr + 0x18, next);
                k.alarms.insert(
                    ptr,
                    Alarm {
                        when: next,
                        ..alarm
                    },
                );
            }
            if alarm.callback != 0 {
                k.calls[usize::from(alarm.core)].push_back((alarm.callback, [ptr, 0, 0, 0]));
            }
        }
        while let Some((_, kind)) = self.kernel.work.pop_front_if(|w| w.0 <= now) {
            let call = self.video.event_call(kind).map(widen);
            self.kernel.calls[1].extend(call);
        }
        if now >= self.kernel.files {
            self.kernel.files = self.finish_files(now)?.unwrap_or(NEVER);
        }
        while now >= self.kernel.sound {
            self.kernel.sound += SOUND;
            self.audio.render(&mut self.mem)?;
            self.sound_due = true;
        }
        self.flush_sound();
        if now >= self.kernel.pads {
            let next = self.pad_sampled(now);
            self.kernel.sample_pads_at(next);
        }
        if now >= self.kernel.vsync {
            self.kernel.vsync += FIELD * ((now - self.kernel.vsync) / FIELD + 1);
            self.fields += 1;
            let flipped = self.video.vsync(now / TICK);
            #[cfg(feature = "host-gpu")]
            self.video.host.seek(&self.mem);
            self.kernel.wake_all(Wait::Vsync);
            if flipped {
                self.kernel.wake_all(Wait::Flip);
            }
            let calls = self.video.event_calls(flipped);
            self.kernel.calls[1].extend(calls.into_iter().map(widen));
            self.presented = true;
            if self.files.saves.waiting() {
                self.files.settle(self.file_time());
            }
        }
        self.serve();
        Ok(())
    }
    /// Requests the callbacks of the last sound frame unless the application is
    /// changing its voices.
    pub(super) fn flush_sound(&mut self) {
        if self.sound_due && !self.audio.protected() {
            self.sound_due = false;
            let calls = self.audio.callbacks();
            let calls = calls.into_iter().map(widen);
            self.kernel.calls[self.audio.core].extend(calls);
            self.serve();
        }
    }
    /// Starts callbacks on the threads of the system that have nothing to do.
    pub(super) fn serve(&mut self) {
        let k = &mut self.kernel;
        for i in 0..CORES {
            let id = SERVICE + i as u32 * 0x800;
            if k.calls[i].is_empty() || k.threads[&id].wait != Some(Wait::Service) {
                continue;
            }
            let (pc, args) = k.calls[i].pop_front().unwrap();
            let t = k.threads.get_mut(&id).unwrap();
            let mut cpu = registers();
            cpu.pc = pc;
            cpu.lr = EXIT;
            cpu.gpr[1] = 0x4f0f_ffe0 + i as u32 * 0x10_0000;
            [cpu.gpr[2], cpu.gpr[13]] = self.anchors;
            cpu.gpr[3..7].copy_from_slice(&args);
            *t.cpu = cpu;
            t.masked = false;
            k.wake_one(id);
        }
    }
    /// Requests a callback on the thread of the system of a core.
    pub(super) fn call_system(&mut self, core: u8, pc: u32, args: [u32; 4]) {
        self.kernel.calls[usize::from(core)].push_back((pc, args));
    }
    /// Sends a message from the system. False if the queue is full.
    pub(super) fn post(&mut self, queue: u32, message: [u32; 4]) -> Result<bool, String> {
        let [base, size, first, count] =
            [0x2c, 0x30, 0x34, 0x38].map(|i| self.mem.word(queue.wrapping_add(i)));
        if size == 0 || count > size || first >= size || !Memory::range(base, size as usize * 16) {
            return Err("invalid queue".into());
        }
        if count == size {
            return Ok(false);
        }
        let slot = base + ((u64::from(first) + u64::from(count)) % u64::from(size)) as u32 * 16;
        for (i, v) in message.into_iter().enumerate() {
            self.mem.set(slot + i as u32 * 4, v);
        }
        self.mem.set(queue + 0x38, count + 1);
        self.kernel.wake_first(Wait::Read(queue));
        Ok(true)
    }
    /// Lets the current thread wait. With `retry` it repeats the call afterwards.
    pub(super) fn block(&mut self, reason: Wait, retry: Option<u32>, deadline: u64) -> Outcome {
        if let Some(trap) = retry {
            self.cpu.pc = trap;
        }
        let k = &mut self.kernel;
        k.turn += 1;
        let turn = k.turn;
        let t = k.thread();
        t.wait = Some(reason);
        t.deadline = deadline;
        t.turn = turn;
        k.next = 0;
        k.changed = 7;
        Done
    }
    /// Registers of any thread.
    fn registers(&mut self, id: u32) -> Option<&mut Cpu> {
        let k = &mut self.kernel;
        if id == k.current() {
            return Some(&mut self.cpu);
        }
        k.threads.get_mut(&id).map(|t| &mut *t.cpu)
    }
    /// Calls a guest function on the current thread. `value` replaces its result.
    pub(super) fn call_guest(&mut self, pc: u32, args: &[u32], value: Option<u32>) {
        let lr = self.cpu.lr;
        self.kernel.thread().returns.push(Return {
            pc: lr,
            value,
            nested: false,
        });
        self.cpu.gpr[3..3 + args.len()].copy_from_slice(args);
        self.cpu.lr = RETURN;
        self.cpu.pc = pc;
    }
    /// Calls guest functions with one argument, the last one of the list first. `value` is
    /// the result after all of them.
    pub(super) fn call_all(&mut self, list: &[(u32, u32)], value: u32) {
        let Some((&(pc, argument), rest)) = list.split_first() else {
            return;
        };
        self.call_guest(pc, &[argument], Some(value));
        for &(pc, argument) in rest {
            let next = Return {
                pc: std::mem::replace(&mut self.cpu.pc, pc),
                value: Some(std::mem::replace(&mut self.cpu.gpr[3], argument)),
                nested: true,
            };
            self.kernel.thread().returns.push(next);
        }
    }
    pub(super) fn returned(&mut self) -> Result<(), String> {
        let Return { pc, value, nested } = self
            .kernel
            .thread()
            .returns
            .pop()
            .ok_or("unexpected return from a callback")?;
        self.cpu.pc = pc;
        self.cpu.lr = if nested { RETURN } else { pc };
        if let Some(v) = value {
            self.cpu.gpr[3] = v;
        }
        Ok(())
    }
    pub(super) fn finish_thread(&mut self, result: u32) -> Result<(), String> {
        let id = self.kernel.current();
        if id >= SERVICE && id < SERVICE + CORES as u32 * 0x800 {
            self.block(Wait::Service, None, NEVER);
            self.serve_later();
            return Ok(());
        }
        let core = self.kernel.core;
        if Memory::range(id, 0x5d4) {
            // The deallocator runs after the thread has given up its stack.
            self.mem.write(id + 0x324, 1, 8);
            self.mem.set(id + 0x334, result);
            let stack = self.mem.word(id + 0x398);
            for field in [CLEANUP, 0x5d0] {
                let callback = self.mem.word(id + field);
                if callback != 0 && id != THREAD {
                    self.kernel.calls[core].push_back((callback, [id, stack, 0, 0]));
                }
            }
        }
        let k = &mut self.kernel;
        k.exits.insert(id, result);
        k.wake_all(Wait::Join(id));
        k.threads.remove(&id);
        k.cancels.remove(&id);
        self.forget_thread(id);
        let k = &mut self.kernel;
        k.running[core] = 0;
        k.changed = 7;
        self.tls.retain(|(owner, _), _| *owner != id);
        self.serve();
        if self
            .kernel
            .threads
            .values()
            .all(|t| t.wait == Some(Wait::Service))
        {
            return Err("the application has no threads left".into());
        }
        Ok(())
    }
    /// Ends the current thread if another one asked for it. True if it has ended.
    fn canceled(&mut self) -> Result<bool, String> {
        let me = self.kernel.current();
        if !self.kernel.cancels.contains(&me)
            || self.mem.word(me + REQUEST) != 2
            || self.mem.word(me + CANCEL_STATE) == 0
        {
            return Ok(false);
        }
        self.mem.set(me + REQUEST, 0);
        // The threads of the system do not end.
        self.kernel.cancels.remove(&me);
        self.finish_thread(u32::MAX)?;
        Ok(true)
    }
    /// The registers of a service that just finished are in use until the core changes.
    fn serve_later(&mut self) {
        self.pick();
        self.serve();
    }

    fn lock(&mut self, owner: u32, count: u32, times: u32, waits: Wait, trap: Option<u32>) -> bool {
        let me = self.kernel.current();
        let holder = self.mem.word(owner);
        if holder == 0 || holder == me {
            let n = if holder == me {
                self.mem.word(count)
            } else {
                0
            };
            self.mem.set(owner, me);
            self.mem.set(count, n + times);
            return true;
        }
        if trap.is_some() {
            if let Wait::Mutex(p) = waits {
                self.mem.set(p.wrapping_add(WAITED), me);
            }
            self.block(waits, trap, NEVER);
        }
        false
    }
    fn unlock(&mut self, owner: u32, count: u32, times: u32, waits: Wait) {
        if self.mem.word(owner) != self.kernel.current() {
            return;
        }
        let n = self.mem.word(count).saturating_sub(times);
        self.mem.set(count, n);
        if n == 0 {
            self.mem.set(owner, 0);
            if let Wait::Mutex(p) = waits {
                self.wake_next(p.wrapping_add(WAITED), waits);
            }
        }
    }
    /// Wakes the first thread that waits. `mark` is a word of the object that is set
    /// while there may be one.
    fn wake_next(&mut self, mark: u32, reason: Wait) {
        if self.mem.word(mark) == 0 {
            return;
        }
        let list = self.kernel.waiters(reason);
        if list.len() < 2 {
            self.mem.set(mark, 0);
        }
        if let Some(&id) = list.first() {
            self.kernel.wake_one(id);
        }
    }
    fn event_signal(&mut self, a: u32, all: bool) {
        let auto = self.mem.word(a.wrapping_add(0x20)) == 1;
        let mark = a.wrapping_add(QUEUE);
        let waiting = if self.mem.word(mark) == 0 {
            Vec::new()
        } else {
            self.kernel.waiters(Wait::Event(a))
        };
        if !auto || waiting.is_empty() {
            self.mem.set(a.wrapping_add(0xc), 1);
        }
        let count = if !auto || all { usize::MAX } else { 1 };
        if waiting.len() <= count {
            self.mem.set(mark, 0);
        }
        for id in waiting.into_iter().take(count) {
            if let Some(cpu) = self.registers(id) {
                cpu.gpr[3] = 1;
            }
            self.kernel.wake_one(id);
        }
    }
    /// `end` is the time to give up. The result of the call is in the registers.
    fn event_wait(&mut self, a: u32, end: u64) {
        let m = &mut self.mem;
        let signaled = m.word(a.wrapping_add(0xc)) != 0;
        self.cpu.gpr[3] = u32::from(signaled);
        if !signaled {
            m.set(a.wrapping_add(QUEUE), 1);
            self.block(Wait::Event(a), None, end);
        } else if m.word(a.wrapping_add(0x20)) == 1 {
            m.set(a.wrapping_add(0xc), 0);
        }
    }
    fn message(
        &mut self,
        what: Message,
        a: u32,
        b: u32,
        flags: u32,
        trap: u32,
    ) -> Result<Outcome, String> {
        let m = &mut self.mem;
        let base = m.word(a.wrapping_add(0x2c));
        let cap = m.word(a.wrapping_add(0x30));
        let first = m.word(a.wrapping_add(0x34));
        let count = m.word(a.wrapping_add(0x38));
        let send = what == Message::Send;
        if cap == 0 || count > cap || first >= cap || !Memory::range(base, cap as usize * 16) {
            return Err("invalid queue".into());
        }
        // Marks for waiting senders and receivers.
        let (senders, receivers) = (a + 0xc, a + 0x1c);
        if (send && count == cap) || (!send && count == 0) {
            if flags & 1 != 0 && what != Message::Peek {
                let (reason, mark) = if send {
                    (Wait::Write(a), senders)
                } else {
                    (Wait::Read(a), receivers)
                };
                m.set(mark, 1);
                return Ok(self.block(reason, Some(trap), NEVER));
            }
            return Ok(Value(0));
        }
        let mut msg = [0; 16];
        if send {
            m.bytes(b, &mut msg)?;
            let slot = if flags & 2 != 0 {
                let slot = (first + cap - 1) % cap;
                m.set(a + 0x34, slot);
                slot
            } else {
                (first + count) % cap
            };
            m.put(base + slot * 16, &msg)?;
            m.set(a + 0x38, count + 1);
            self.wake_next(receivers, Wait::Read(a));
        } else {
            m.bytes(base + first * 16, &mut msg)?;
            if b != 0 {
                m.put(b, &msg)?
            }
            if what == Message::Receive {
                m.set(a + 0x34, (first + 1) % cap);
                m.set(a + 0x38, count - 1);
                self.wake_next(senders, Wait::Write(a));
            }
        }
        Ok(Value(1))
    }
    /// The calls used most, without a comparison of names. The effects are those of
    /// `call` with the name.
    pub(super) fn hot_call(&mut self, call: Hot) -> Result<(), String> {
        let [a, b, c, ..] = self.cpu.gpr[3..11] else {
            unreachable!()
        };
        let trap = self.cpu.pc;
        self.cpu.pc = self.cpu.lr;
        let time = self.mem.ticks();
        self.mem.cycles += CALL;
        let me = self.kernel.current();
        let requests = !self.kernel.cancels.is_empty();
        if requests
            && let Hot::Lock(true) | Hot::TryLock(true) | Hot::SpinLock(true) | Hot::SpinTry(true) =
                call
            && self.canceled()?
        {
            return Ok(());
        }
        let value = match call {
            Hot::CurrentThread => me,
            Hot::Core => self.kernel.core as u32,
            Hot::Lock(_) => {
                let (o, n) = fields(a);
                if !self.lock(o, n, 1, Wait::Mutex(a), Some(trap)) {
                    return Ok(());
                }
                0
            }
            Hot::TryLock(_) => {
                let (o, n) = fields(a);
                self.lock(o, n, 1, Wait::Mutex(a), None) as u32
            }
            Hot::Unlock(tests) => {
                let (o, n) = fields(a);
                self.unlock(o, n, 1, Wait::Mutex(a));
                if tests && requests && self.canceled()? {
                    return Ok(());
                }
                0
            }
            Hot::SpinLock(_) => {
                if !self.lock(a, a.wrapping_add(8), 1, Wait::Mutex(a), Some(trap)) {
                    return Ok(());
                }
                1
            }
            Hot::SpinTry(_) => self.lock(a, a.wrapping_add(8), 1, Wait::Mutex(a), None) as u32,
            Hot::SpinRelease(tests) => {
                self.unlock(a, a.wrapping_add(8), 1, Wait::Mutex(a));
                if tests && requests && self.canceled()? {
                    return Ok(());
                }
                1
            }
            Hot::LibraryLock(kind) => {
                if !self.library_lock(kind.key(a), Some(trap)) {
                    return Ok(());
                }
                0
            }
            Hot::LibraryUnlock(kind) => {
                self.library_unlock(kind.key(a));
                0
            }
            Hot::Tick => self.clock_ticks().wrapping_add(time) as u32,
            Hot::SystemTick => time as u32,
            Hot::Time | Hot::SystemTime => {
                let time = match call {
                    Hot::Time => self.clock_ticks().wrapping_add(time),
                    _ => time,
                };
                self.cpu.gpr[4] = time as u32;
                (time >> 32) as u32
            }
            Hot::Copy => {
                if c > 0 {
                    self.mem.copy(a, b, c as usize)?;
                }
                a
            }
            Hot::Fill => {
                self.mem.fill(a, c as usize, b as u8)?;
                a
            }
            Hot::Zero => {
                self.mem.fill(a, b as usize, 0)?;
                0
            }
            Hot::Nothing => 0,
            Hot::Specific => self.specific(a),
            Hot::SetSpecific => self.set_specific(a, b),
            Hot::Interrupts(change) => self.interrupts(change, a),
            Hot::ResetEvent => {
                self.mem.set(a.wrapping_add(0xc), 0);
                0
            }
            Hot::SignalEvent => {
                self.event_signal(a, false);
                0
            }
            Hot::WaitEvent => {
                self.event_wait(a, NEVER);
                return Ok(());
            }
            Hot::Message(what) => match self.message(what, a, b, c, trap)? {
                Value(v) => v,
                Done => return Ok(()),
            },
            Hot::SignalSemaphore => self.semaphore_signal(a),
            Hot::Yield => {
                self.yield_core();
                return Ok(());
            }
        };
        self.cpu.gpr[3] = value;
        Ok(())
    }
    /// A value that belongs to the current thread.
    pub(super) fn specific(&mut self, slot: u32) -> u32 {
        if slot < SPECIFICS {
            self.mem.word(self.kernel.current() + SPECIFIC + slot * 4)
        } else {
            0
        }
    }
    pub(super) fn set_specific(&mut self, slot: u32, value: u32) -> u32 {
        if slot < SPECIFICS {
            let at = self.kernel.current() + SPECIFIC + slot * 4;
            self.mem.set(at, value);
        }
        0
    }
    fn interrupts(&mut self, change: Interrupts, a: u32) -> u32 {
        let k = &mut self.kernel;
        let off = match change {
            Interrupts::Disable => true,
            Interrupts::Enable => false,
            Interrupts::Restore => a == 0,
        };
        let old = !std::mem::replace(&mut k.thread().masked, off);
        if change != Interrupts::Disable {
            k.changed = 7;
        }
        old as u32
    }
    fn semaphore_signal(&mut self, a: u32) -> u32 {
        let count = self.mem.word(a.wrapping_add(0xc));
        self.mem.set(a.wrapping_add(0xc), count.wrapping_add(1));
        self.wake_next(a.wrapping_add(QUEUE), Wait::Semaphore(a));
        count
    }
    /// Locks of the C library, by any key.
    fn library_lock(&mut self, key: u32, trap: Option<u32>) -> bool {
        let me = self.kernel.current();
        let (owner, count) = self.kernel.libraries.entry(key).or_default();
        if *count == 0 || *owner == me {
            *owner = me;
            *count += 1;
            return true;
        }
        if trap.is_some() {
            self.block(Wait::Library(key), trap, NEVER);
        }
        false
    }
    fn library_unlock(&mut self, key: u32) {
        let me = self.kernel.current();
        let Some((owner, count)) = self.kernel.libraries.get_mut(&key) else {
            return;
        };
        if *owner == me && *count > 0 {
            *count -= 1;
            if *count == 0 {
                self.kernel.libraries.remove(&key);
                self.kernel.wake_first(Wait::Library(key));
            }
        }
    }

    /// Calls that concern threads. None for all other names.
    pub(super) fn thread_call(
        &mut self,
        name: &str,
        [a, b, c, d, e, f, g, h]: [u32; 8],
        trap: u32,
    ) -> Result<Option<Outcome>, String> {
        let me = self.kernel.current();
        let now = self.mem.cycles;
        let requests = !self.kernel.cancels.is_empty();
        if requests
            && matches!(
                name,
                "OSLockMutex"
                    | "OSTryLockMutex"
                    | "OSAcquireSpinLock"
                    | "OSTryAcquireSpinLock"
                    | "OSTryAcquireSpinLockWithTimeout"
            )
            && self.canceled()?
        {
            return Ok(Some(Done));
        }
        let m = &mut self.mem;
        let k = &mut self.kernel;
        let value = match name {
            "OSGetCoreId" => k.core as u32,
            "OSGetMainCoreId" => 1,
            "OSGetCoreCount" => 3,
            "OSGetCurrentThread" => me,
            "OSGetDefaultThread" => match a {
                0 => IDLE_THREADS[0].0,
                1 => THREAD,
                2 => IDLE_THREADS[1].0,
                _ => 0,
            },
            "OSGetThreadPriority" => k.threads.get(&a).map_or(16, |t| t.priority as u32),
            "OSSetThreadPriority" => match k.threads.get_mut(&a) {
                Some(t) if b < 32 => {
                    t.priority = b as i32;
                    k.changed = 7;
                    if a != THREAD {
                        m.set(a + 0x32c, b);
                        m.set(a + 0x330, b);
                    }
                    1
                }
                _ => 0,
            },
            "OSGetThreadAffinity" => k.threads.get(&a).map_or(7, |t| t.affinity),
            "OSSetThreadAffinity" => match k.threads.get_mut(&a) {
                Some(t) if b & 7 != 0 => {
                    t.affinity = b & 7;
                    let moves = t.core.is_some_and(|core| b >> core & 1 == 0);
                    k.changed = 7;
                    if moves && a == me {
                        self.cpu.gpr[3] = 1;
                        self.pick();
                        return Ok(Some(Done));
                    }
                    1
                }
                _ => 0,
            },
            "OSCreateThread" => {
                if !Memory::range(a, 0x6a0)
                    || e < f
                    || !Memory::range(e - f, f as usize)
                    || k.threads.contains_key(&a)
                {
                    return Ok(Some(Value(0)));
                }
                m.fill(a, 0x6a0, 0)?;
                describe_thread(m, a, g, e, f, h);
                if b == 0 {
                    // It gets its function from OSRunThread.
                    k.exits.insert(a, 0);
                    return Ok(Some(Value(1)));
                }
                self.start_thread(a, b, [c, d], 1);
                1
            }
            "OSRunThread" => {
                if !Memory::range(a, 0x6a0) || b == 0 || m.word(a + 0x320) != 0x7448_7244 {
                    return Ok(Some(Value(0)));
                }
                // Only a thread that has not begun or that has ended is idle.
                let idle = k.threads.get(&a).is_none_or(|t| {
                    t.suspended > 0 && t.wait.is_none() && t.cpu.pc == m.word(a + 0x39c)
                });
                if !idle || a == me {
                    return Ok(Some(Value(0)));
                }
                self.start_thread(a, b, [c, d], 0);
                1
            }
            "OSContinueThread" => {
                if let Some(t) = k.threads.get_mut(&a)
                    && t.suspended > 0
                {
                    t.suspended = 0;
                    m.set(a + 0x328, 0);
                    k.changed = 7;
                }
                0
            }
            "OSCheckActiveThreads" => {
                // The threads of the system are not visible.
                (k.threads.len() - CORES) as u32
            }
            "OSSetThreadName" | "OSGetThreadName" => {
                if !Memory::range(a, 0x6a0) {
                    return Ok(Some(Value(0)));
                }
                if name == "OSSetThreadName" {
                    m.set(a + THREAD_NAME, b);
                }
                m.word(a + THREAD_NAME)
            }
            "OSSetThreadCleanupCallback" => {
                if !Memory::range(a, 0x6a0) {
                    return Ok(Some(Value(0)));
                }
                let old = m.word(a + CLEANUP);
                m.set(a + CLEANUP, b);
                old
            }
            "OSSetThreadRunQuantum" => {
                if !Memory::range(a, 0x6a0) {
                    return Ok(Some(Value(0)));
                }
                // In microseconds.
                let ticks = u64::from(b) * memory::SECOND / 1_000_000;
                m.set_long(a + QUANTUM, ticks);
                k.limited |= ticks != 0;
                if let Some(t) = k.threads.get_mut(&a) {
                    t.quantum = ticks * TICK;
                    t.ran = 0;
                }
                1
            }
            "OSSetThreadCancelState" => {
                let old = m.word(me + CANCEL_STATE);
                m.set(me + CANCEL_STATE, u32::from(a != 0));
                old
            }
            "OSCancelThread" => {
                if Memory::range(a, 0x6a0) {
                    m.set(a + REQUEST, 2);
                    if k.threads.contains_key(&a) {
                        k.cancels.insert(a);
                    }
                }
                if self.canceled()? {
                    return Ok(Some(Done));
                }
                0
            }
            "OSTestThreadCancel" => {
                if self.canceled()? {
                    return Ok(Some(Done));
                }
                0
            }
            "OSGetActiveThreadLink" => {
                m.fill(b, 8, 0)?;
                0
            }
            "OSSetThreadStackUsage" => 1,
            "OSClearThreadStackUsage" | "OSCheckThreadStackUsage" => 0,
            "OSSleepThread" => {
                return Ok(Some(self.block(Wait::Queue(a), None, NEVER)));
            }
            "OSWakeupThread" => {
                k.wake_all(Wait::Queue(a));
                0
            }
            "OSWaitMicroseconds" => {
                let end = now + u64::from(a) * 1_243_125 / 1000;
                return Ok(Some(self.block(Wait::Sleep, None, end)));
            }
            "OSIsInterruptEnabled" => !k.thread().masked as u32,

            "OSResumeThread" => match k.threads.get_mut(&a) {
                Some(t) => {
                    let old = t.suspended;
                    t.suspended = (old - 1).max(0);
                    let left = t.suspended;
                    if old == 1 {
                        k.turn += 1;
                        k.threads.get_mut(&a).unwrap().turn = k.turn;
                        k.changed = 7;
                    }
                    if a != THREAD {
                        m.set(a + 0x328, left as u32);
                    }
                    old as u32
                }
                None => 0,
            },
            "OSSuspendThread" => match k.threads.get_mut(&a) {
                Some(t) => {
                    let old = t.suspended;
                    t.suspended += 1;
                    k.changed = 7;
                    if a != THREAD {
                        m.set(a + 0x328, old as u32 + 1);
                    }
                    old as u32
                }
                None => u32::MAX,
            },
            "OSExitThread" => {
                self.finish_thread(a)?;
                return Ok(Some(Done));
            }
            "OSYieldThread" => {
                self.yield_core();
                return Ok(Some(Done));
            }
            "OSSleepTicks" => {
                let ticks = u64::from(a) << 32 | u64::from(b);
                let end = now.saturating_add(ticks.min(1 << 50) * TICK);
                return Ok(Some(self.block(Wait::Sleep, None, end)));
            }
            "OSIsThreadTerminated" => k.exits.contains_key(&a) as u32,
            "OSIsThreadSuspended" => k.threads.get(&a).is_some_and(|t| t.suspended > 0) as u32,
            "OSJoinThread" => {
                // Nobody can wait for a detached thread.
                if Memory::range(a, 0x6a0) && m.read(a + 0x325, 1) & 8 != 0 {
                    0
                } else if let Some(&v) = k.exits.get(&a) {
                    if b != 0 {
                        m.set(b, v)
                    }
                    1
                } else if k.threads.contains_key(&a) {
                    return Ok(Some(self.block(Wait::Join(a), Some(trap), NEVER)));
                } else {
                    0
                }
            }
            "OSDisableInterrupts" => self.interrupts(Interrupts::Disable, a),
            "OSEnableInterrupts" => self.interrupts(Interrupts::Enable, a),
            "OSRestoreInterrupts" => self.interrupts(Interrupts::Restore, a),

            "OSInitSpinLock" => {
                m.fill(a, 16, 0)?;
                0
            }
            "OSAcquireSpinLock" | "OSUninterruptibleSpinLock_Acquire" => {
                if !self.lock(a, a.wrapping_add(8), 1, Wait::Mutex(a), Some(trap)) {
                    return Ok(Some(Done));
                }
                1
            }
            // Waiting here for the time that is given would not let the owner run.
            "OSTryAcquireSpinLock"
            | "OSTryAcquireSpinLockWithTimeout"
            | "OSUninterruptibleSpinLock_TryAcquire"
            | "OSUninterruptibleSpinLock_TryAcquireWithTimeout" => {
                self.lock(a, a.wrapping_add(8), 1, Wait::Mutex(a), None) as u32
            }
            "OSReleaseSpinLock" | "OSUninterruptibleSpinLock_Release" => {
                self.unlock(a, a.wrapping_add(8), 1, Wait::Mutex(a));
                if requests && name == "OSReleaseSpinLock" && self.canceled()? {
                    return Ok(Some(Done));
                }
                1
            }
            "OSInitMutex" | "OSInitMutexEx" => {
                m.fill(a, 0x2c, 0)?;
                m.set(a, 0x6d55_7458);
                if name == "OSInitMutexEx" {
                    m.set(a + 4, b);
                }
                0
            }
            "OSFastMutex_Init" => {
                m.fill(a, 0x2c, 0)?;
                m.set(a, 0x664d_7458);
                m.set(a + 4, b);
                0
            }
            "OSLockMutex" | "OSFastMutex_Lock" => {
                let (o, n) = fields(a);
                if !self.lock(o, n, 1, Wait::Mutex(a), Some(trap)) {
                    return Ok(Some(Done));
                }
                0
            }
            "relock" => {
                let (o, n) = fields(a);
                if !self.lock(o, n, b, Wait::Mutex(a), Some(trap)) {
                    return Ok(Some(Done));
                }
                0
            }
            "OSTryLockMutex" | "OSFastMutex_TryLock" => {
                let (o, n) = fields(a);
                self.lock(o, n, 1, Wait::Mutex(a), None) as u32
            }
            "OSUnlockMutex" | "OSFastMutex_Unlock" => {
                let (o, n) = fields(a);
                self.unlock(o, n, 1, Wait::Mutex(a));
                if requests && name == "OSUnlockMutex" && self.canceled()? {
                    return Ok(Some(Done));
                }
                0
            }
            "OSInitCond" | "OSInitCondEx" => {
                m.fill(a, 0x1c, 0)?;
                m.set(a, 0x634e_6456);
                0
            }
            "OSFastCond_Init" => {
                m.fill(a, 0x1c, 0)?;
                m.set(a, 0x664e_6456);
                m.set(a + 4, b);
                0
            }
            "OSWaitCond" | "OSFastCond_Wait" => {
                let (o, n) = fields(b);
                let count = m.word(n);
                if m.word(o) != me {
                    return Err("wait for a condition without its mutex".into());
                }
                self.unlock(o, n, count, Wait::Mutex(b));
                self.cpu.gpr[3] = b;
                self.cpu.gpr[4] = count;
                return Ok(Some(self.block(Wait::Condition(a), Some(RELOCK), NEVER)));
            }
            "OSSignalCond" | "OSFastCond_Signal" => {
                k.wake_all(Wait::Condition(a));
                0
            }
            "OSInitSemaphore" | "OSInitSemaphoreEx" => {
                m.fill(a, 0x20, 0)?;
                m.set(a, 0x7350_6852);
                m.set(a + 0xc, b);
                0
            }
            "OSWaitSemaphore" | "OSTryWaitSemaphore" => {
                let count = m.word(a + 0xc) as i32;
                if count > 0 {
                    m.set(a + 0xc, count as u32 - 1);
                } else if name == "OSWaitSemaphore" {
                    m.set(a + QUEUE, 1);
                    return Ok(Some(self.block(Wait::Semaphore(a), Some(trap), NEVER)));
                }
                count as u32
            }
            "OSSignalSemaphore" => self.semaphore_signal(a),
            "OSGetSemaphoreCount" => m.word(a + 0xc),
            "OSInitThreadQueue" | "OSInitThreadQueueEx" => {
                m.fill(a, 16, 0)?;
                if name == "OSInitThreadQueueEx" {
                    m.set(a + 8, b);
                }
                0
            }
            "OSInitEvent" | "OSInitEventEx" => {
                m.fill(a, 0x24, 0)?;
                m.set(a, 0x6556_6e54);
                m.set(a + 0xc, (b != 0) as u32);
                m.set(a + 0x20, c);
                0
            }
            "OSResetEvent" => {
                m.set(a + 0xc, 0);
                0
            }
            "OSSignalEvent" | "OSSignalEventAll" => {
                self.event_signal(a, name == "OSSignalEventAll");
                0
            }
            "OSWaitEvent" | "OSWaitEventWithTimeout" => {
                let end = if name == "OSWaitEvent" {
                    NEVER
                } else {
                    // Cycles of 1243.125 MHz for each nanosecond.
                    let ns = u64::from(c) << 32 | u64::from(d);
                    now + (ns.min(1 << 50) as u128 * 1989 / 1600) as u64
                };
                self.event_wait(a, end);
                return Ok(Some(Done));
            }
            "OSInitMessageQueue" | "OSInitMessageQueueEx" => {
                m.fill(a, 0x3c, 0)?;
                m.set(a, 0x6d53_6751);
                m.set(a + 0x2c, b);
                m.set(a + 0x30, c);
                0
            }
            "OSSendMessage" => return self.message(Message::Send, a, b, c, trap).map(Some),
            "OSReceiveMessage" => return self.message(Message::Receive, a, b, c, trap).map(Some),
            "OSPeekMessage" => return self.message(Message::Peek, a, b, c, trap).map(Some),
            "OSInitRendezvous" => {
                m.fill(a, 16, 0)?;
                0
            }
            "OSWaitRendezvous" => {
                if !Memory::range(a, 16) || b & 7 == 0 {
                    return Err("invalid rendezvous".into());
                }
                m.set(a + k.core as u32 * 4, 1);
                if (0..3).all(|i| b & (1 << i) == 0 || m.word(a + i * 4) != 0) {
                    m.fill(a, 12, 0)?;
                    k.wake_all(Wait::Rendezvous(a));
                    1
                } else {
                    // Trying again would enter the next generation of this barrier.
                    self.cpu.gpr[3] = 1;
                    return Ok(Some(self.block(Wait::Rendezvous(a), None, NEVER)));
                }
            }
            "GX2WaitForVsync" => return Ok(Some(self.block(Wait::Vsync, None, NEVER))),
            "GX2WaitForFlip" if self.video.flip_pending() => {
                return Ok(Some(self.block(Wait::Flip, None, NEVER)));
            }
            "GX2WaitForFreeScanBuffer" if self.video.full() => {
                return Ok(Some(self.block(Wait::Flip, None, NEVER)));
            }

            "OSCancelAlarms" => {
                k.next = 0;
                k.alarms.retain(|ptr, _| {
                    if m.word(ptr + 0x10) != a {
                        return true;
                    }
                    m.set(ptr + 0x3c, 0);
                    false
                });
                0
            }
            "OSCreateAlarm" | "OSCreateAlarmEx" | "OSSetAlarmTag" | "OSSetAlarmUserData"
            | "OSGetAlarmUserData" | "OSSetPeriodicAlarm" | "OSSetAlarm" | "OSCancelAlarm" => {
                if !Memory::range(a, 0x58) {
                    return Err("invalid alarm".into());
                }
                k.next = 0;
                self.anchors = [self.cpu.gpr[2], self.cpu.gpr[13]];
                let clock = self.clock.wrapping_mul(memory::SECOND);
                match name {
                    "OSCreateAlarm" | "OSCreateAlarmEx" => {
                        k.alarms.remove(&a);
                        m.fill(a, 0x58, 0)?;
                        if name == "OSCreateAlarmEx" {
                            m.set(a + 4, b)
                        }
                        0
                    }
                    "OSSetAlarmTag" => {
                        m.set(a + 0x10, b);
                        0
                    }
                    "OSSetAlarmUserData" => {
                        m.set(a + 0x38, b);
                        0
                    }
                    "OSGetAlarmUserData" => m.word(a + 0x38),
                    "OSCancelAlarm" => {
                        m.set(a + 0x3c, 0);
                        k.alarms.remove(&a).is_some() as u32
                    }
                    _ => {
                        // Aligned 64-bit time arguments begin in r5 and r7.
                        let start = u64::from(c) << 32 | u64::from(d);
                        let time = now / TICK;
                        let (period, callback) = if name == "OSSetPeriodicAlarm" {
                            (u64::from(e) << 32 | u64::from(f), g)
                        } else {
                            (0, e)
                        };
                        // Titles were seen to give the present time of the clock here. One
                        // in the past keeps its distance to the later ones.
                        let when = match start.checked_sub(clock) {
                            Some(at) if name == "OSSetPeriodicAlarm" => {
                                let missed = time.saturating_sub(at);
                                let past = missed.div_ceil(period.max(1));
                                at.saturating_add(past.saturating_mul(period))
                            }
                            _ => time.saturating_add(start),
                        };
                        m.set(a + 0xc, callback);
                        m.set_long(a + 0x18, when);
                        m.set_long(a + 0x28, period);
                        m.set_long(a + 0x30, when);
                        m.set(a + 0x3c, 1);
                        k.alarms.insert(
                            a,
                            Alarm {
                                when,
                                period,
                                callback,
                                core: k.core as u8,
                            },
                        );
                        1
                    }
                }
            }

            "__ghs_mtx_init" => {
                // The key is what the C library stores for its mutex.
                m.set(a, a);
                k.libraries.remove(&a);
                0
            }
            "__ghs_mtx_dst" => {
                k.libraries.remove(&a);
                0
            }
            "__ghsLock" | "__ghs_mtx_lock" | "__ghs_flock_file" => {
                let key = library_key(name).key(a);
                if !self.library_lock(key, Some(trap)) {
                    return Ok(Some(Done));
                }
                0
            }
            "__ghs_ftrylock_file" => !self.library_lock(library_key(name).key(a), None) as u32,
            "__ghsUnlock" | "__ghs_mtx_unlock" | "__ghs_funlock_file" => {
                self.library_unlock(library_key(name).key(a));
                0
            }
            _ => return Ok(None),
        };
        Ok(Some(Value(value)))
    }
}

fn widen((pc, [a, b, c]): (u32, [u32; 3])) -> (u32, [u32; 4]) {
    (pc, [a, b, c, 0])
}
/// Addresses of owner and count.
fn fields(p: u32) -> (u32, u32) {
    // WUT names only the first word and the queue of a fast mutex.
    (p.wrapping_add(0x1c), p.wrapping_add(0x20))
}
fn library_key(name: &str) -> Library {
    match name {
        "__ghsLock" | "__ghsUnlock" => Library::Global,
        _ if name.contains("file") => Library::File,
        _ => Library::Mutex,
    }
}
