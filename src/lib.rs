//! Standalone GameCube emulation for AES.
#[cfg(all(feature = "dynarec", target_os = "macos", target_arch = "aarch64"))]
mod apple_jit;
mod ax;
mod blank_card;
pub use blank_card::formatted_card;
mod boot;
mod bus;
mod card;
pub use card::Slot;
mod bluetooth;
mod dsp_lle;
mod mem;
mod storage;
mod wii;
mod wii_disc;
pub use wii_disc::{Container as WiiContainer, WiiDisc};
/// Number of Wii common key candidates in `source`: 16 raw bytes, or text
/// where every standalone 32-hex-digit token outside '#' comments counts.
/// Lets a host validate a typed key or key file before loading.
/// GCX_NATIVE_MEM1_ONLY: keep native transfers to MEM1 (A/B diagnostics).
fn native_mem1_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GCX_NATIVE_MEM1_ONLY").is_some())
}
pub fn wii_key_candidates(source: &[u8]) -> usize {
    wii::key_candidates(source).len()
}
mod cpu;
mod font;
#[cfg(feature = "host-gpu")]
mod gpu;
mod gx;
mod material;
#[cfg(all(windows, target_arch = "x86_64"))]
mod placement;
mod present;
pub use present::{Deinterlace, PresentOpts};
mod mixer;
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
mod native;
#[cfg(feature = "host-gpu")]
mod raster;
mod state;
#[cfg(test)]
mod tests;
mod video;
use bus::Bus;
pub use cpu::Cpu;
use serde::{Deserialize, Serialize};
use std::time::Instant;

const RAM: usize = 24 * 1024 * 1024;

/// Active-high bits for Pad::buttons, with digital and analog triggers separate.
pub mod buttons {
    pub const LEFT: u16 = 1;
    pub const RIGHT: u16 = 2;
    pub const DOWN: u16 = 4;
    pub const UP: u16 = 8;
    pub const Z: u16 = 16;
    pub const R: u16 = 32;
    pub const L: u16 = 64;
    pub const A: u16 = 256;
    pub const B: u16 = 512;
    pub const X: u16 = 1024;
    pub const Y: u16 = 2048;
    pub const START: u16 = 4096;
    // Only the Wii Remote sees these. GameCube controller reports have no
    // room for them.
    pub const MINUS: u16 = 0x2000;
    pub const HOME: u16 = 0x4000;
    /// While held, the C stick tilts the remote instead of pointing with it.
    pub const TILT: u16 = 0x8000;
    /// C button of the Nunchuk.
    pub const C: u16 = 128;
}
/// Sticks are centered at 128. Triggers range from 0 to 255.
#[derive(Clone, Copy, Serialize, Deserialize, Debug)]
pub struct Pad {
    pub buttons: u16,
    pub stick: [u8; 2],
    pub c_stick: [u8; 2],
    pub triggers: [u8; 2],
}
impl Default for Pad {
    fn default() -> Self {
        Self {
            buttons: 0,
            stick: [128; 2],
            c_stick: [128; 2],
            triggers: [0; 2],
        }
    }
}
impl Pad {
    fn bytes(self) -> [u8; 8] {
        let [a, b] = self.buttons.to_be_bytes();
        [
            a & 31,
            b | 128,
            self.stick[0],
            self.stick[1],
            self.c_stick[0],
            self.c_stick[1],
            self.triggers[0],
            self.triggers[1],
        ]
    }
}
#[derive(Default, Debug)]
pub struct Profile {
    pub total_ns: u64,
    pub frames: u64,
    pub list_ns: u64,
    pub copy_ns: u64,
    /// Included in raster_ns. Measures host blocking on the native submission.
    pub gpu_wait_ns: u64,
    pub readback_bytes: u64,
    pub upload_bytes: u64,
    pub hardware_triangles: u64,
    pub xf_triangles: u64,
    pub bus_stores: u64,
    pub dispatches: u64,
    #[cfg(all(feature = "dynarec", target_os = "macos", target_arch = "aarch64"))]
    pub tier_cycles: [u64; 3],
    #[cfg(all(feature = "dynarec", target_os = "macos", target_arch = "aarch64"))]
    pub disk_hits: u64,
    pub native_instructions: u64,
    pub interpreted: u64,
    pub idle_cycles: u64,
}
#[derive(Serialize, Deserialize)]
struct State {
    video: video::Scanout,
    cpu: Cpu,
    bus: Bus,
    frames: u64,
    next_line: u64,
}
pub struct GameCube {
    display: video::Presentation,
    state: State,
    identity: u32,
    title: String,
    profile: Profile,
    #[cfg(all(windows, target_arch = "x86_64"))]
    preferred: usize,
    op_counts: Option<Box<[u64; 1088]>>,
    #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
    cache: native::Cache,
    #[cfg(all(feature = "dynarec", target_os = "macos", target_arch = "aarch64"))]
    apple: apple_jit::Cache,
}
impl Default for GameCube {
    fn default() -> Self {
        Self::new()
    }
}
impl GameCube {
    pub fn new() -> Self {
        Self {
            display: Default::default(),
            state: State {
                video: video::Scanout::blank(),
                cpu: Cpu::new(),
                bus: Bus::new(),
                frames: 0,
                next_line: 0,
            },
            identity: 0,
            title: String::new(),
            profile: Profile::default(),
            #[cfg(all(windows, target_arch = "x86_64"))]
            preferred: placement::detect(),
            op_counts: None,
            #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
            cache: native::Cache::new(),
            #[cfg(all(feature = "dynarec", target_os = "macos", target_arch = "aarch64"))]
            apple: apple_jit::Cache::new(),
        }
    }
    pub fn set_dynarec(&mut self, enabled: bool) -> bool {
        #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
        {
            self.cache.enabled = enabled;
            enabled
        }
        #[cfg(all(feature = "dynarec", target_os = "macos", target_arch = "aarch64"))]
        {
            self.apple.enabled = enabled && std::env::var_os("GCX_NO_TIERS").is_none();
            self.apple.enabled
        }
        #[cfg(not(all(
            feature = "dynarec",
            any(
                target_arch = "x86_64",
                all(target_os = "macos", target_arch = "aarch64")
            )
        )))]
        {
            let _ = enabled;
            false
        }
    }
    pub fn title(&self) -> &str {
        &self.title
    }
    pub fn refresh_rate(&self) -> f64 {
        self.state.bus.clock() as f64 / self.state.bus.field_cycles() as f64
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub fn display_copies(&self) -> Option<u64> {
        Some(self.state.bus.gx.copies)
    }
    pub fn frame_count(&self) -> u64 {
        self.state.frames
    }
    pub fn cpu(&self) -> &Cpu {
        &self.state.cpu
    }
    pub fn ram(&self) -> &[u8] {
        &self.state.bus.ram
    }
    pub fn set_pad(&mut self, port: usize, pad: Option<Pad>) {
        if let Some(slot) = self.state.bus.pads.get_mut(port) {
            *slot = pad
        }
    }
    /// Drain interleaved stereo PCM at 48 kHz. Call once per field.
    pub fn take_audio(&mut self) -> Vec<i16> {
        std::mem::take(&mut self.state.bus.audio)
    }
    /// Optional histogram of interpreter entries. Primary opcodes occupy
    /// bins 0..64. Extended integer opcodes use bin 64 + XO.
    pub fn profile_fallbacks(&mut self, enabled: bool) {
        self.op_counts = enabled.then(|| Box::new([0; 1088]));
    }
    pub fn fallback_counts(&self) -> Option<&[u64]> {
        self.op_counts.as_deref().map(|bins| bins.as_slice())
    }
    /// Read live counters without resetting GPU wait times used by auto scaling.
    #[cfg(all(feature = "dynarec", target_os = "macos", target_arch = "aarch64"))]
    pub fn tier_counters(&self) -> Option<(bool, [u64; 3], u64)> {
        Some((
            self.apple.enabled,
            self.profile.tier_cycles,
            self.profile.interpreted,
        ))
    }

    pub fn take_profile(&mut self) -> Profile {
        if let Some(bins) = &mut self.op_counts {
            bins.fill(0);
        }
        #[cfg(feature = "host-gpu")]
        if let Some(engine) = &mut self.state.bus.gx.engine {
            self.profile.gpu_wait_ns = std::mem::take(&mut engine.wait_ns);
            self.profile.readback_bytes = std::mem::take(&mut engine.readback_bytes);
            self.profile.hardware_triangles = std::mem::take(&mut engine.hardware_triangles);
            self.profile.upload_bytes = engine
                .upload_bytes
                .swap(0, std::sync::atomic::Ordering::Relaxed);
            if let Some(xf) = &mut engine.xf {
                self.profile.xf_triangles = std::mem::take(&mut xf.total);
            }
        }
        std::mem::take(&mut self.profile)
    }
    /// Execute to the next field boundary or report an instruction fault.
    pub fn run_frame(&mut self) -> Result<(), String> {
        let n = self.state.bus.field_cycles();
        self.run_cycles(n - self.state.bus.cycles % n)
    }
    pub fn run_cycles(&mut self, n: u64) -> Result<(), String> {
        let result = self.advance(n);
        // Nothing outside observes RAM with queued EFB copies.
        self.state.bus.settle(true);
        result
    }
    fn advance(&mut self, n: u64) -> Result<(), String> {
        let mark = Instant::now();
        #[cfg(all(windows, target_arch = "x86_64"))]
        let _placement = if n >= 1_000_000 {
            placement::enter(self.preferred)
        } else {
            None
        };
        let State {
            video,
            cpu,
            bus,
            frames,
            next_line,
        } = &mut self.state;
        let end = bus
            .cycles
            .checked_add(n)
            .filter(|&t| t < u64::MAX - 15_000_000)
            .ok_or("Cycle counter overflow")?;
        let field = bus.field_cycles();
        let step = field / bus.lines();
        #[cfg(all(feature = "dynarec", target_os = "macos", target_arch = "aarch64"))]
        {
            self.apple.drain(&mut self.profile);
            cpu.trace.enabled = self.apple.enabled && bus.ipl.is_none();
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let aes_ipl = bus
            .ipl
            .as_ref()
            .is_some_and(|rom| rom.starts_with(b"AES GCX\0"));
        while bus.cycles < end {
            if bus.cycles >= *next_line {
                bus.scan(bus.cycles % field / step);
                *next_line = bus.cycles + step;
            }
            let tick = (bus.cycles | 255) + 1;
            bus.deadline = end.min(*next_line).min(tick);
            #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
            let extend = self.cache.enabled;
            #[cfg(all(feature = "dynarec", target_os = "macos", target_arch = "aarch64"))]
            let extend = self.apple.enabled && self.op_counts.is_none() && bus.ipl.is_none();
            #[cfg(all(
                feature = "dynarec",
                any(
                    target_arch = "x86_64",
                    all(target_os = "macos", target_arch = "aarch64")
                )
            ))]
            if extend {
                // Only skip service ticks with no externally visible event.
                // Writes to device registers shorten the current deadline.
                let last_tick = end.min(*next_line) & !255;
                bus.deadline = bus.deadline.max(last_tick.min(bus.poll_limit()));
            }
            'dispatch: while bus.cycles < bus.deadline {
                let stop = bus.deadline;
                if cpu.msr & 0x8000 != 0 {
                    if bus.irq {
                        cpu.exception(0x500)
                    } else if bus.cycles / 12 >= cpu.dec_at {
                        cpu.dec_at += 1 << 32;
                        cpu.exception(0x900)
                    }
                }
                let until = if cpu.msr & 0x8000 != 0 {
                    stop.min(cpu.dec_at.saturating_mul(12))
                } else {
                    stop
                };
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                if self.op_counts.is_none()
                    && (aes_ipl || bus.apploader_entry.is_none() && bus.handoff_pc.is_none())
                    && bus.apploader_close.is_none()
                    && !(cpu.msr & 0x8000 != 0 && bus.irq)
                    && until > bus.cycles
                {
                    let n = if aes_ipl {
                        cpu.fast_slice::<true>(
                            &mut bus.ram,
                            until - bus.cycles,
                            [bus.handoff_pc, bus.apploader_entry],
                        )
                    } else {
                        cpu.fast_slice::<false>(&mut bus.ram, until - bus.cycles, [None; 2])
                    };
                    bus.cycles += n;
                    self.profile.interpreted += n;
                    if aes_ipl
                        && bus.handoff_pc != Some(cpu.pc)
                        && bus.apploader_entry != Some(cpu.pc)
                    {
                        let skip = cpu.ipl_wait(&bus.ram, bus.cycles, until);
                        self.profile.idle_cycles += skip;
                        bus.cycles += skip;
                    }
                    if bus.cycles == until {
                        continue 'dispatch;
                    }
                }
                // Native blocks cannot change interrupt enables, the decrementer
                // or any device. Recheck deadlines only at the first side exit.
                #[allow(clippy::never_loop)]
                let (pc, w) = loop {
                    let pc = cpu.pc;
                    // A boot ROM machine stops when it calls the apploader's
                    // close function or jumps to the game.
                    if bus.apploader_entry == Some(pc) {
                        bus.apploader_close = Some(cpu.gpr[5]);
                    }
                    let close = bus.apploader_close.and_then(|p| {
                        let at = (p & 0x01ff_ffff) as usize;
                        let b = bus.ram.get(at..at + 4)?;
                        Some(u32::from_be_bytes(b.try_into().unwrap()))
                    });
                    if bus.handoff_pc == Some(pc) || close.is_some_and(|c| c != 0 && c == pc) {
                        bus.apploader_requested = true;
                        bus.catch_up();
                        return Ok(());
                    }
                    let p = (pc & 0x3fffffff) as usize;
                    if p + 4 > RAM || pc >> 30 == 1 || pc & 3 != 0 {
                        if pc & 3 == 0
                            && ((pc >= 0xfff0_0000 && bus.ipl.is_some())
                                || bus.mem2_offset(pc, 4).is_some())
                        {
                            break (pc, bus.read(pc, 4));
                        }
                        bus.catch_up();
                        return Err(format!("Invalid instruction address {pc:08x}"));
                    }
                    #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
                    {
                        cpu.native_entry = bus.cycles;
                        cpu.native_until = until;
                        let ram = bus.ram.as_mut_ptr() as i64;
                        cpu.locked_delta = bus.locked.as_mut_ptr() as i64 - ram;
                        (cpu.mem2_delta, cpu.mem2_size) = match bus.wii.as_deref_mut() {
                            Some(w) if !native_mem1_only() => {
                                (w.mem2.as_mut_ptr() as i64 - ram, w.mem2.len() as u32)
                            }
                            _ => (0, 0),
                        };
                        let exit = self.cache.run(cpu, bus, p, (until - bus.cycles) as u32);
                        if exit != 0 {
                            let n = (exit & !native::BUS_EXIT) as u64;
                            self.profile.dispatches += 1;
                            bus.cycles += n;
                            let skipped = std::mem::take(&mut self.cache.skipped);
                            self.profile.idle_cycles += skipped;
                            self.profile.native_instructions += n - skipped;
                            self.profile.bus_stores += std::mem::take(&mut cpu.gather_stores);
                            if exit & native::BUS_EXIT != 0 {
                                let at = (cpu.pc & 0x3fffffff) as usize;
                                let word =
                                    u32::from_be_bytes(bus.ram[at..at + 4].try_into().unwrap());
                                // The entry guard checked MSR[FP] for the first
                                // instruction. Recheck it for any following FP
                                // stores and refetch after each bus side effect.
                                if matches!(word >> 26, 36 | 38 | 44 | 52 | 60) {
                                    let mut store = word;
                                    let mut first = true;
                                    loop {
                                        let op = store >> 26;
                                        let a = (store >> 16 & 31) as usize;
                                        let base = if a == 0 { 0 } else { cpu.gpr[a] };
                                        let displacement = if op == 60 {
                                            (store << 20) as i32 >> 20
                                        } else {
                                            store as i16 as i32
                                        };
                                        let addr = base.wrapping_add_signed(displacement);
                                        if !first && addr & 0x3fffffe0 != 0xc008000 {
                                            break;
                                        }
                                        cpu.pc = cpu.pc.wrapping_add(4);
                                        if op == 60 {
                                            cpu.quantized(store, addr, bus);
                                        } else {
                                            cpu.transfer(
                                                op,
                                                (store >> 21 & 31) as usize,
                                                a,
                                                addr,
                                                bus,
                                            );
                                        }
                                        self.profile.bus_stores += 1;
                                        self.profile.interpreted += 1;
                                        bus.cycles += 1;
                                        if bus.cycles >= until.min(bus.deadline)
                                            || bus.irq && cpu.msr & 0x8000 != 0
                                        {
                                            break;
                                        }
                                        let p = (cpu.pc & 0x3fffffff) as usize;
                                        let Some(bytes) = bus.ram.get(p..p + 4) else {
                                            break;
                                        };
                                        store = u32::from_be_bytes(bytes.try_into().unwrap());
                                        let next = store >> 26;
                                        if !matches!(next, 36 | 38 | 44 | 52 | 60)
                                            || next >= 52 && cpu.msr & 0x2000 == 0
                                            || next == 60 && !cpu.facilities_enabled(store)
                                        {
                                            break;
                                        }
                                        first = false;
                                    }
                                    continue 'dispatch;
                                }
                                break (cpu.pc, word);
                            }
                            if bus.cycles == until {
                                continue 'dispatch;
                            }
                            continue;
                        }
                    }
                    break (
                        pc,
                        u32::from_be_bytes(bus.ram[p..p + 4].try_into().unwrap()),
                    );
                };
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                if matches!(w >> 26, 32 | 34 | 40 | 42)
                    && until - bus.cycles >= 6
                    && self.op_counts.is_none()
                    && poll_iteration(cpu, bus, pc, w)
                {
                    bus.cycles += 3;
                    self.profile.interpreted += 3;
                    if cpu.pc == pc {
                        let idle = (until - bus.cycles) / 3 * 3;
                        bus.cycles += idle;
                        self.profile.idle_cycles += idle;
                    }
                    continue 'dispatch;
                }
                #[cfg(all(feature = "dynarec", target_os = "macos", target_arch = "aarch64"))]
                if w & 0xffff8003 == 0x42008000
                    && self.apple.enabled
                    && self.op_counts.is_none()
                    && bus.ipl.is_none()
                    && cpu.ctr >= 2
                {
                    let n = self.apple.run(
                        cpu,
                        &bus.ram,
                        w,
                        until - bus.cycles,
                        self.identity,
                        &mut self.profile,
                    );
                    if n != 0 {
                        bus.cycles += n;
                        continue 'dispatch;
                    }
                }
                if w == 0x48000000 {
                    self.profile.idle_cycles += until - bus.cycles;
                    bus.cycles = until;
                    continue 'dispatch;
                }
                if let Some(bins) = &mut self.op_counts {
                    let primary = w >> 26;
                    let bin = if primary == 31 {
                        64 + (w >> 1 & 1023)
                    } else {
                        primary
                    };
                    bins[bin as usize] += 1;
                }
                if !cpu.execute(w, bus) {
                    cpu.pc = pc;
                    bus.catch_up();
                    return Err(format!(
                        "Unsupported instruction at {pc:08x} (primary {}, extended {})",
                        w >> 26,
                        w >> 1 & 1023
                    ));
                }
                bus.cycles += 1;

                self.profile.interpreted += 1;
            }
            if bus.cycles & 255 == 0 || bus.cycles == *next_line {
                bus.tick()
            }
            if bus.cycles % field == 0 {
                #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
                self.cache.pack();
                bus.settle(true);
                self.display.prepare(video);
                video.capture(bus);
                *frames += 1;
                self.profile.frames += 1
            }
        }

        #[cfg(feature = "host-gpu")]
        if let Some(fault) = bus.gx.engine.as_ref().and_then(|e| e.fault.as_ref()) {
            return Err(fault.clone());
        }
        self.profile.list_ns += std::mem::take(&mut bus.gx.lists_ns);
        self.profile.copy_ns += std::mem::take(&mut bus.gx.copy_ns);
        if bus.cycles % field == 0 {
            self.submit()
        }
        self.profile.total_ns += mark.elapsed().as_nanos() as u64;
        Ok(())
    }
    pub fn scale_shaders_ready(&self) -> bool {
        #[cfg(feature = "host-gpu")]
        {
            self.state
                .bus
                .gx
                .engine
                .as_ref()
                .is_some_and(|e| e.shaders_ready())
        }
        #[cfg(not(feature = "host-gpu"))]
        {
            false
        }
    }
    pub fn raster_ready(&self) -> bool {
        #[cfg(feature = "host-gpu")]
        {
            self.state.bus.gx.engine.as_ref().is_some_and(|e| !e.failed)
        }
        #[cfg(not(feature = "host-gpu"))]
        {
            false
        }
    }
    /// Host time in synchronous dispatches, including upload and readback.
    pub fn raster_ns(&self) -> u64 {
        #[cfg(feature = "host-gpu")]
        if let Some(renderer) = &self.state.bus.gx.engine {
            return renderer.elapsed_ns;
        }
        0
    }
    /// Host time spent waiting for the GPU since the last `take_profile`. A
    /// host can tell from it whether a lower scale would save any time.
    pub fn gpu_wait_ns(&self) -> u64 {
        #[cfg(feature = "host-gpu")]
        if let Some(renderer) = &self.state.bus.gx.engine {
            return renderer.wait_ns;
        }
        0
    }
    /// Number of submitted raster batches and triangles completed on the GPU.
    pub fn raster_stats(&self) -> (u64, u64) {
        #[cfg(feature = "host-gpu")]
        if let Some(renderer) = &self.state.bus.gx.engine {
            return (renderer.batches, renderer.rendered);
        }
        (0, 0)
    }
    pub fn debug_report(&self) -> String {
        let b = &self.state.bus;
        let c = self.cpu();
        format!(
            "{}  field={} cycles={} PC={:08x} LR={:08x} MSR={:08x} PI={:08x}/{:08x} VI={:08x} DSP={:04x} DI={} SI={} GX={} tris={} copies={} unknown={} mix={} voices={} peak={} last_io={:04x} CP={:08x} BP={:08x} FIFO={:08x} PE={:08x}/{:08x} packet={:?}",
            self.title,
            self.state.frames,
            b.cycles,
            c.pc,
            c.lr,
            c.msr,
            b.reg(0x3000),
            b.reg(0x3004),
            b.reg(0x201c),
            b.half(0x500a),
            b.reads,
            b.transfers,
            b.gx.bytes,
            b.gx.triangles,
            b.gx.copies,
            b.gx.rejected,
            b.mixer.mixed,
            b.mixer.active,
            b.mixer.peak,
            b.last_io,
            b.reg(0),
            b.reg(0x3c).rotate_left(16),
            b.reg(0x3014),
            b.reg(0x1008),
            b.reg(0x100c),
            b.gx.packet_progress()
        )
    }
}

// The Gekko and Broadway SDKs spin on a RAM flag until an interrupt.
// Run one complete load/compare/branch, then only repeat it virtually if
// all inputs are invariant up to the next service or interrupt deadline.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn poll_iteration(cpu: &mut Cpu, bus: &mut Bus, pc: u32, load: u32) -> bool {
    let p = (pc & 0x3fff_ffff) as usize;
    if p + 12 > RAM
        || pc >> 30 == 1
        || bus.apploader_entry.is_some()
        || bus.apploader_close.is_some()
        || bus.handoff_pc.is_some()
    {
        return false;
    }
    let branch = u32::from_be_bytes(bus.ram[p + 8..p + 12].try_into().unwrap());
    // Relative bc -8, without link or a counter update.
    if branch >> 26 != 16 || branch as u16 != 0xfff8 || branch & (4 << 21) == 0 {
        return false;
    }
    let cmp = u32::from_be_bytes(bus.ram[p + 4..p + 8].try_into().unwrap());
    if !matches!(cmp >> 26, 10 | 11) {
        return false;
    }
    let ra = (load >> 16 & 31) as usize;
    if ra != 0 && ra == (load >> 21 & 31) as usize {
        return false;
    }
    let base = if ra == 0 { 0 } else { cpu.gpr[ra] };
    let addr = base.wrapping_add_signed(load as i16 as i32);
    if ((addr & 0x3fff_ffff) as usize + 4 > RAM || addr >> 30 == 1)
        && bus.mem2_offset(addr, 4).is_none()
    {
        return false;
    }
    cpu.execute(load, bus);
    cpu.execute(cmp, bus);
    cpu.execute(branch, bus);
    true
}
