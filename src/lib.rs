//! Standalone GameCube emulation for AES.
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
pub mod wiiu;
pub use wii_disc::{Container as WiiContainer, WiiDisc};
/// Number of Wii common key candidates in `source`: 16 raw bytes, or text
/// where every standalone 32-hex-digit token outside '#' comments counts.
/// Lets a host validate a typed key or key file before loading.
pub fn wii_key_candidates(source: &[u8]) -> usize {
    wii::key_candidates(source).len()
}
mod cpu;
mod font;
#[cfg(feature = "host-gpu")]
mod gpu;
mod gx;
#[cfg(feature = "host-gpu")]
mod library;
mod material;
#[cfg(all(windows, target_arch = "x86_64"))]
mod placement;
mod present;
pub use present::{Deinterlace, PresentOpts};
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
mod gekko;
mod mixer;
mod reader;
#[cfg(all(test, feature = "host-gpu", feature = "dynarec"))]
mod paint_tests;
#[cfg(feature = "host-gpu")]
mod raster;
#[cfg_attr(
    not(all(feature = "dynarec", target_arch = "x86_64")),
    allow(dead_code)
)]
mod space;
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
    /// C button of the Nunchuk. Shakes a Wii Remote without one.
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
    pub dispatches: u64,
    /// Translations that were made and thrown away.
    pub traces: u64,
    pub retired: u64,
    /// Why translated code was left: no translation, the interpreter, the time, idle
    /// loops, quantization registers, events.
    pub exits: [u64; 6],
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
fn unsupported(pc: u32, w: u32) -> String {
    let (primary, extended) = (w >> 26, w >> 1 & 1023);
    format!("Unsupported instruction at {pc:08x} (primary {primary}, extended {extended})")
}
pub struct GameCube {
    display: video::Presentation,
    state: State,
    identity: u32,
    title: String,
    /// The list of the shaders of this game.
    shaders: Option<std::path::PathBuf>,
    profile: Profile,
    #[cfg(all(windows, target_arch = "x86_64"))]
    preferred: usize,
    op_counts: Option<Box<[u64; 1088]>>,
    #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
    cache: gekko::Cache,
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
            shaders: None,
            profile: Profile::default(),
            #[cfg(all(windows, target_arch = "x86_64"))]
            preferred: placement::detect(),
            op_counts: None,
            #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
            cache: gekko::Cache::new(),
        }
    }
    pub fn set_dynarec(&mut self, enabled: bool) -> bool {
        #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
        {
            self.cache.enabled = enabled;
            enabled
        }
        #[cfg(not(all(feature = "dynarec", target_arch = "x86_64")))]
        {
            let _ = enabled;
            false
        }
    }
    /// A folder where the core may list the shaders of each game, settings of the
    /// graphics chip only. They then compile ahead of their first use in later sessions.
    /// Deleting the lists is harmless.
    pub fn set_cache_dir(&mut self, dir: impl AsRef<std::path::Path>) {
        let name = format!("{:08x}.shapes", self.identity);
        self.shaders = Some(dir.as_ref().join(name));
        self.prepare_shaders()
    }
    fn prepare_shaders(&mut self) {
        #[cfg(feature = "host-gpu")]
        if let (Some(list), Some(painter)) = (&self.shaders, &mut self.state.bus.gx.painter) {
            painter.precompile(list)
        }
    }
    pub fn title(&self) -> &str {
        &self.title
    }
    pub fn refresh_rate(&self) -> f64 {
        self.state.bus.clock() as f64 / self.state.bus.field_cycles() as f64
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
        #[cfg(feature = "host-gpu")]
        if let Some(p) = &mut self.state.bus.gx.painter {
            self.profile.gpu_wait_ns = std::mem::take(&mut p.wait_ns);
            self.profile.readback_bytes = std::mem::take(&mut p.readback_bytes);
            self.profile.upload_bytes = std::mem::take(&mut p.upload_bytes);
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
        self.state.bus.catch_up();
        // Nothing outside observes RAM with queued EFB copies or commands.
        self.state.bus.drain();
        self.state.bus.settle(true);
        result
    }
    fn advance(&mut self, n: u64) -> Result<(), String> {
        let result = self.dispatch(n);
        // Lines without any effect may have passed since the last stop.
        let State { bus, next_line, .. } = &mut self.state;
        bus.catch_up();
        let step = bus.field_cycles() / bus.lines();
        *next_line += bus.cycles.saturating_sub(*next_line).div_ceil(step) * step;
        result
    }
    fn dispatch(&mut self, n: u64) -> Result<(), String> {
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
        #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
        let native = self.cache.ready(bus);
        let _watch = space::Watch::new(bus.space.as_ref());
        #[cfg(feature = "host-gpu")]
        if let Some(p) = &mut bus.gx.painter {
            p.attach(bus.space.as_ref())
        }
        let end = bus
            .cycles
            .checked_add(n)
            .filter(|&t| t < u64::MAX - 15_000_000)
            .ok_or("Cycle counter overflow")?;
        let field = bus.field_cycles();
        let step = field / bus.lines();
        while bus.cycles < end {
            if bus.cycles >= *next_line {
                // Lines without any effect may have passed.
                *next_line += (bus.cycles - *next_line) / step * step;
                if bus.cycles == *next_line {
                    bus.scan(bus.cycles % field / step);
                }
                *next_line += step;
            }
            let tick = (bus.cycles | 255) + 1;
            bus.deadline = end.min(*next_line).min(tick);
            #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
            if native {
                // Only skip service ticks with no externally visible event.
                // Writes to device registers shorten the current deadline.
                let line = *next_line % field / step;
                let skip = if line == 0 {
                    0
                } else {
                    bus.next_scan(line) - line
                };
                let last = end.min(*next_line + skip * step);
                // The end of a run is no tick, and neither is a line.
                let limit = bus.poll_limit();
                bus.deadline = bus.deadline.max(if last <= limit { last } else { limit });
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
                let pc = cpu.pc;
                // A boot ROM machine stops when it calls the apploader's
                // close function or jumps to the game.
                if bus.apploader_entry == Some(pc) {
                    bus.apploader_close = Some(cpu.gpr[5]);
                }
                if bus.handoff_pc == Some(pc) || bus.close_function() == Some(pc) {
                    bus.apploader_requested = true;
                    return Ok(());
                }
                #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
                if native && let Some(core) = self.cache.core() {
                    match core.run(cpu, bus, until, &mut self.op_counts) {
                        Ok(true) => continue 'dispatch,
                        Ok(false) => {}
                        Err((pc, w)) => return Err(unsupported(pc, w)),
                    }
                }
                let p = (pc & 0x3fffffff) as usize;
                let readable = pc & 3 == 0
                    && (p + 4 <= RAM && pc >> 30 != 1
                        || pc >= 0xfff0_0000 && bus.ipl.is_some()
                        || bus.mem2_offset(pc, 4).is_some());
                if !readable {
                    return Err(format!("Invalid instruction address {pc:08x}"));
                }
                let w = bus.read(pc, 4);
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
                    return Err(unsupported(pc, w));
                }
                bus.cycles += 1;

                self.profile.interpreted += 1;
            }
            if bus.cycles & 255 == 0 || bus.cycles.is_multiple_of(step) {
                bus.tick()
            }
            if bus.cycles % field == 0 {
                bus.drain();
                bus.settle(true);
                let whole = self.display.prepare(video);
                bus.field();
                video.capture(bus, !whole);
                *frames += 1;
                self.profile.frames += 1
            }
        }

        #[cfg(feature = "host-gpu")]
        {
            let exact = bus.gx.engine.as_ref().and_then(|e| e.fault.as_ref());
            let painter = bus.gx.painter.as_ref().and_then(|p| p.fault.as_ref());
            if let Some(fault) = exact.or(painter) {
                return Err(fault.clone());
            }
        }
        #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
        if let Some(core) = self.cache.core() {
            let counts = std::mem::take(&mut core.counts);
            self.profile.dispatches += counts.entries;
            self.profile.native_instructions += counts.native;
            self.profile.interpreted += counts.interpreted;
            self.profile.idle_cycles += counts.idle;
            self.profile.traces += counts.traces;
            self.profile.retired += counts.killed;
            for (sum, n) in self.profile.exits.iter_mut().zip(counts.reasons) {
                *sum += n
            }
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
            let gx = &self.state.bus.gx;
            gx.engine.as_ref().is_some_and(|e| e.shaders_ready())
                || gx.painter.as_ref().is_some_and(|p| p.shaders_ready())
        }
        #[cfg(not(feature = "host-gpu"))]
        {
            false
        }
    }
    pub fn raster_ready(&self) -> bool {
        #[cfg(feature = "host-gpu")]
        {
            let gx = &self.state.bus.gx;
            gx.engine.as_ref().is_some_and(|e| !e.failed) || gx.painter.is_some()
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
        #[cfg(feature = "host-gpu")]
        if let Some(painter) = &self.state.bus.gx.painter {
            return painter.elapsed_ns;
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
        #[cfg(feature = "host-gpu")]
        if let Some(painter) = &self.state.bus.gx.painter {
            return painter.wait_ns;
        }
        0
    }
    /// Number of submitted raster batches and triangles completed on the GPU.
    pub fn raster_stats(&self) -> (u64, u64) {
        #[cfg(feature = "host-gpu")]
        if let Some(renderer) = &self.state.bus.gx.engine {
            return (renderer.batches, renderer.rendered);
        }
        #[cfg(feature = "host-gpu")]
        if let Some(painter) = &self.state.bus.gx.painter {
            return (painter.batches, painter.triangles);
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
