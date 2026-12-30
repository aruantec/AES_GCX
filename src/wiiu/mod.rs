//! Experimental Cafe user process. No boot ROM or kernel is executed.
//! Applications come from an extracted folder or, with keys of the owner, from an
//! encrypted disc image or package. User instructions are translated for x86-64
//! hosts or executed by the shared interpreter, against a separate address space.
mod ahead;
mod card;
mod config;
mod content;
mod disc;
#[cfg(feature = "host-gpu")]
mod draw;
mod fs;
mod gx2;
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
pub(crate) mod jit;
mod kernel;
mod latte;
mod marks;
mod memory;
mod mii;
mod movie;
mod ops;
mod renderer;
mod resources;
mod rpl;
mod rpx;
mod save;
mod services;
mod state;
mod surface;
mod system;
mod texture;
mod tiles;
#[cfg(feature = "host-gpu")]
mod translate;
#[cfg(feature = "host-gpu")]
mod vertex;
mod video;
pub use content::{TitleInfo, title_info};
pub use mii::mii_files;
#[cfg(feature = "host-gpu")]
pub use video::gpu::Scanout;
mod adpcm;
mod audio;
pub mod screens;
#[cfg(test)]
mod tests;
mod viewer;
mod vpad;
use crate::{Cpu, Pad, cpu::CpuBus};
use bincode::Options;
use memory::{BUCKET, MEM1, Memory};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

// Synthetic retail board (WUT bsp.h). The GPU revision is a separate query.
const BOARD: u32 = 0x26100028;
const EXIT: u32 = 0x01000010;
const INFO: u32 = 0x01000100;
const THREAD: u32 = 0x01001000;
const DEFAULT_HEAP: u32 = 0x01003000;
/// Stacks of the system and of the threads that it starts, up to the end of the area.
const STACKS: u32 = 0x4f00_0000;
/// All memory, 48 MiB for a font and some more for the rest.
const STATE_LIMIT: u64 = 2000 << 20;
/// Noon of 2016-01-01 in seconds since 2000.
const CLOCK: u64 = 504_964_800;
const HEADER: &[u8; 8] = b"GCXU\x0b\0\0\0";
/// The same contents in one piece, which only one thread can unpack.
const OLD_HEADER: &[u8; 8] = b"GCXU\x0a\0\0\0";
const STARVED: &str = "Not enough host memory for the Wii U application";
#[cfg(feature = "host-gpu")]
const LOST: &str = "The graphics device of the host was lost";
type Imports = BTreeMap<u32, (String, String)>;

#[derive(Serialize, Deserialize)]
struct Process {
    kernel: kernel::Kernel,
    movie: movie::Movie,
    system: system::State,
    friends: bool,
    boss: bool,
    /// Registers of the thread on the active core.
    cpu: Box<Cpu>,
    /// Bases of small data for callbacks.
    anchors: [u32; 2],
    mem: Memory,
    heaps: BTreeMap<u32, services::Heap>,
    /// Start and end of the memory for the default heap.
    mem2: (u32, u32),
    /// Where the title has the pointers to the functions of the default heap that allocate
    /// with an alignment and free, if it uses them.
    #[serde(skip)]
    heap_pointers: [u32; 2],
    video: video::Video,
    audio: audio::Audio,
    files: fs::Files,
    gamepad: vpad::GamePad,
    title: u64,
    region: u32,
    startup: Vec<Cpu>,
    home_enabled: bool,
    interface: services::Interface,
    viewer: viewer::Viewer,
    drivers: BTreeMap<u32, [u32; 3]>,
    tls: BTreeMap<(u32, u32), u32>,
    /// The callbacks of a sound frame wait for the application.
    sound_due: bool,
    /// Vertical blanks.
    fields: u64,
    /// The end of a field that the host has not seen yet.
    presented: bool,
    /// Seconds from 2000 to the start of the process.
    clock: u64,
    /// What the title brings along. It does not change.
    #[serde(skip)]
    libraries: rpl::Libraries,
}
impl Process {
    /// Ticks from 2000 to the start of the process.
    fn clock_ticks(&self) -> u64 {
        self.clock.wrapping_mul(memory::SECOND)
    }
}
pub struct WiiU {
    process: Process,
    imports: Imports,
    /// Imports by number.
    names: Vec<(String, String)>,
    /// Those of them that go to the graphics library without a look at the name.
    graphics: Vec<Option<ops::Op>>,
    /// The same for the calls that need no comparison of names.
    hot: Vec<Option<kernel::Hot>>,
    content: content::Title,
    identity: u32,
    #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
    jit: Option<Box<jit::Jit>>,
    /// End of the code.
    code: u32,
    trace: bool,
    trace_from: u64,
    /// The field of the last invalid access and how many it had.
    invalid: (u64, u32),
}
/// Most invalid accesses in one field. A title with more than that is lost.
const INVALID: u32 = 20_000;

/// Applications use the registers 912 to 923 (quantization, HID2, write gather pipe and
/// DMA of the locked cache) by the numbers 896 to 907, see WiiUBrew, "Hardware/Espresso".
/// This gives the instruction with the other number (mfspr and mtspr).
#[inline]
pub(super) fn user_form(w: u32) -> u32 {
    // The halves of a register number are swapped: 896 is 0 and 28, 912 is 16 and 28.
    let alias =
        w & 0xfc00_f800 == 0x7c00_e000 && w >> 16 & 31 < 12 && matches!(w >> 1 & 1023, 339 | 467);
    if alias { w | 1 << 20 } else { w }
}
/// The condition of tw and twi, None for other instructions. PowerPC UISA.
fn trap(cpu: &Cpu, w: u32) -> Option<bool> {
    let a = cpu.gpr[(w >> 16 & 31) as usize];
    let b = match w >> 26 {
        3 => w as i16 as u32,
        31 if w >> 1 & 1023 == 4 => cpu.gpr[(w >> 11 & 31) as usize],
        _ => return None,
    };
    let on = |bit: u32| w >> (21 + bit) & 1 != 0;
    Some(
        on(4) && (a as i32) < b as i32
            || on(3) && a as i32 > b as i32
            || on(2) && a == b
            || on(1) && a < b
            || on(0) && a > b,
    )
}
/// Number of different keys in the text or raw key `source`, for a settings page.
pub fn key_count(source: &[u8]) -> usize {
    crate::wii::key_candidates(source).len()
}

/// End of the data of an application. It owns `max_size` bytes from 0x10000000 on, less
/// what its settings in cos.xml reserve for code and, as we assume, for generated code.
/// `code` is the end of the loaded code. Above are the stacks of the system.
fn memory_end(settings: &str, code: u32) -> u32 {
    const DATA: u32 = 0x1000_0000;
    let value = |name| u32::from_str_radix(content::element(settings, name)?.trim(), 16).ok();
    let size = value("max_size").filter(|v| *v != 0).unwrap_or(1 << 30);
    let loaded = code.saturating_sub(0x0200_0000).next_multiple_of(1 << 20);
    let reserved = value("max_codesize").unwrap_or(0).max(loaded);
    let generated = value("codegen_size").unwrap_or(0);
    let left = size.saturating_sub(reserved).saturating_sub(generated);
    DATA.saturating_add(left).min(STACKS) & !0xffff
}

impl WiiU {
    /// Opens an extracted title: its folder, its code folder or its RPX file.
    pub fn open(path: &Path) -> Result<Self, String> {
        Self::open_with_keys(path, &[])
    }
    /// Opens a title in any form, also a disc image (.wud, .wux, game_part1.wud) or a
    /// folder with title.tmd, title.tik and the encrypted contents. `keys` is a key file
    /// of the owner: text with one key in each line and comments behind `#`, or the 16
    /// bytes of a disc key. A file with the extension `key` next to an image counts too.
    pub fn open_with_keys(path: &Path, keys: &[u8]) -> Result<Self, String> {
        let content = content::Title::open(path, keys)?;
        let exe = content.executable()?;
        let bytes = content
            .read_all(&format!("code/{exe}"), 256 << 20)
            .map_err(|e| format!("{exe}: {e}"))?;
        let metadata = content.text("meta/meta.xml");
        let title = content::title_id(&content, &metadata);
        let mut image = rpx::load(&bytes)?;
        rpl::link(&mut image, &content)?;
        let mut identity = crc32fast::Hasher::new();
        let region = config::region(&metadata);
        identity.update(&region.to_le_bytes());
        identity.update(&bytes);
        let mut mem = Memory::open()?;
        let mut heap = 0x11000000u32;
        let mut code = 0;
        for (addr, section) in image.sections {
            identity.update(&addr.to_le_bytes());
            identity.update(&section);
            mem.put(addr, &section)?;
            if addr >= 0x10000000 {
                heap = heap.max((addr + section.len() as u32 + 0xffff) & !0xffff)
            } else {
                code = code.max(addr + section.len() as u32)
            }
        }
        if code > 0x0240_0000 {
            // A large title will need it soon, and translated code is faster with it.
            mem.complete();
        }
        let end = memory_end(&content.text("code/cos.xml"), code);
        identity.update(&end.to_le_bytes());
        if heap >= end {
            return Err("RPX exceeds application heap".into());
        }
        let mut heap_pointers = [0; 2];
        let mut imports = Imports::new();
        for (pc, module, name) in image.imports {
            imports.insert(pc, (module, name));
        }
        for (addr, module, name) in image.data_imports.iter().cloned() {
            match name.as_str() {
                "MEMAllocFromDefaultHeap"
                | "MEMAllocFromDefaultHeapEx"
                | "MEMFreeToDefaultHeap" => {
                    let pc = 0x01008000 + imports.len() as u32 * 4;
                    mem.set(addr, pc);
                    match name.as_str() {
                        "MEMAllocFromDefaultHeapEx" => heap_pointers[0] = addr,
                        "MEMFreeToDefaultHeap" => heap_pointers[1] = addr,
                        _ => {}
                    }
                    imports.insert(pc, (module, name));
                }
                "__gh_FOPEN_MAX" => mem.set(addr, 32),
                _ if std::env::var_os("GCX_WIIU_TRACE").is_some() => {
                    eprintln!("unresolved data import {module} {name} at {addr:08x}")
                }
                _ => {}
            }
        }
        if let Some(bad) = mem.fault {
            return Err(format!("Unmapped RPX import at {bad:08x}"));
        }
        // Include system bindings as well as relocated code in state compatibility.
        // Dynamically linked system exports. Match the unmangled public
        // entry points in WUT erreula/rpl_interface.h.
        for (i, symbol) in [
            "ErrEulaCreate",
            "ErrEulaDestroy",
            "ErrEulaCalc",
            "ErrEulaDrawDRC",
            "ErrEulaDrawTV",
            "ErrEulaChangeLang",
            "ErrEulaGetStateErrorViewer",
            "ErrEulaGetResultType",
            "ErrEulaGetResultCode",
            "ErrEulaGetSelectButtonNumError",
            "ErrEulaIsDecideSelectButtonError",
            "ErrEulaIsDecideSelectLeftButtonError",
            "ErrEulaIsDecideSelectRightButtonError",
            "ErrEulaSetControllerRemo",
            "ErrEulaAppearHomeNixSign",
            "ErrEulaIsAppearHomeNixSign",
            "ErrEulaDisappearHomeNixSign",
            "ErrEulaIsSelectCursorActive",
            "ErrEulaAppearError",
            "ErrEulaDisappearError",
            "ErrEulaSetVersion",
            "ErrEulaPlayAppearSE",
        ]
        .into_iter()
        .enumerate()
        {
            imports.insert(
                0x01006000 + i as u32 * 4,
                ("erreula".to_owned(), symbol.to_owned()),
            );
        }
        for (i, symbol) in system::TRAP_NAMES.into_iter().enumerate() {
            let entry = ("coreinit".to_owned(), symbol.to_owned());
            imports.insert(system::TRAPS + i as u32 * 4, entry);
        }
        for (i, symbol) in system::KEYBOARD.into_iter().enumerate() {
            let entry = ("swkbd".to_owned(), symbol.to_owned());
            imports.insert(0x01006400 + i as u32 * 4, entry);
        }
        for (addr, (module, name)) in &imports {
            identity.update(&addr.to_le_bytes());
            identity.update(module.as_bytes());
            identity.update(&[0]);
            identity.update(name.as_bytes());
            identity.update(&[0]);
        }
        let mut cpu = kernel::registers();
        cpu.pc = image.entry;
        cpu.lr = EXIT;
        cpu.gpr[1] = 0x4fffff00;
        cpu.gpr[3] = 1;
        cpu.gpr[4] = 0x01000400;
        mem.set(cpu.gpr[4], 0x01000500);
        mem.put(0x01000500, b"/vol/code/application.rpx\0")?;
        mem.set(INFO, 248625000);
        mem.set(INFO + 4, 1243125000);
        // Second level caches of the cores and the ratio of the two clocks.
        for (i, value) in [512 << 10, 2 << 20, 512 << 10, 5].into_iter().enumerate() {
            mem.set(INFO + 0x10 + i as u32 * 4, value);
        }
        let mut startup = Vec::new();
        for (i, (_, entry)) in image.libraries.into_iter().enumerate().rev() {
            if entry == 0 {
                continue;
            }
            startup.push(cpu);
            cpu = kernel::registers();
            cpu.pc = entry;
            cpu.lr = EXIT;
            cpu.gpr[1] = 0x4fffff00;
            cpu.gpr[3] = i as u32 + 1;
            cpu.gpr[4] = 1;
        }
        if let Some(entry) = image.prepare {
            startup.push(cpu);
            cpu = kernel::registers();
            cpu.pc = entry;
            cpu.lr = system::PREPARED;
            cpu.gpr[1] = 0x4fffff00;
            for (i, handle) in system::base_handles().into_iter().enumerate() {
                cpu.gpr[3 + i] = handle;
            }
        }
        for (i, (pc, _)) in imports.iter().enumerate() {
            // An illegal instruction with the number of the import.
            mem.set(*pc, i as u32 + 1);
        }
        let names: Vec<_> = imports.values().cloned().collect();
        let graphics = names
            .iter()
            .map(|(_, name)| services::direct(name))
            .collect();
        let hot = names.iter().map(|(_, name)| services::hot(name)).collect();
        kernel::prepare(&mut mem);
        system::prepare(&mut mem);
        let (kernel, cpu) = kernel::Kernel::new(cpu);
        let mut process = Process {
            heap_pointers,
            kernel,
            movie: Default::default(),
            system: Default::default(),
            anchors: [0; 2],
            friends: false,
            boss: false,
            home_enabled: true,
            interface: Default::default(),
            viewer: Default::default(),
            drivers: Default::default(),
            tls: Default::default(),
            startup,
            cpu,
            mem,
            heaps: BTreeMap::from([
                (DEFAULT_HEAP, services::Heap::new(heap, end)),
                (0x01003100, services::Heap::new(MEM1.0, MEM1.end())),
                (0x01003200, services::Heap::new(BUCKET.0, BUCKET.end())),
            ]),
            mem2: (heap, end),
            video: Default::default(),
            audio: Default::default(),
            files: Default::default(),
            gamepad: Default::default(),
            title,
            region,
            sound_due: false,
            fields: 0,
            presented: false,
            clock: CLOCK,
            libraries: rpl::Libraries {
                modules: image.modules,
                variables: image.data_imports,
            },
        };
        let sizes = ["common_save_size", "account_save_size"];
        let sizes = sizes.map(|name| system::number(&metadata, name));
        process.files.saves.limit(sizes);
        let mut app = Self {
            process,
            imports,
            names,
            graphics,
            hot,
            content,
            identity: identity.finalize(),
            #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
            jit: None,
            code,
            trace: std::env::var_os("GCX_WIIU_TRACE").is_some(),
            trace_from: std::env::var("GCX_WIIU_TRACE_FROM")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or_default(),
            invalid: (0, 0),
        };
        app.set_dynarec(true);
        Ok(app)
    }
    /// Sets the clock of the console to the local time in seconds since 2000-01-01. Call it
    /// before the title runs. Without it the clock starts at a fixed date, and it never
    /// follows the host by itself. A restored state brings its own clock.
    pub fn set_clock(&mut self, seconds: u64) {
        let running = self.process.mem.cycles / 1_243_125_000;
        // Far more than any calendar needs, and safe in 64 bits of ticks.
        self.process.clock = seconds.min(1 << 36).saturating_sub(running);
    }
    /// Selects translated code instead of the interpreter. The results are the same.
    /// Returns false if the host or the build has no translation.
    pub fn set_dynarec(&mut self, on: bool) -> bool {
        #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
        {
            if !on {
                self.jit = None;
            } else if self.jit.is_none() {
                self.jit = jit::Jit::new(self.code).map(Box::new);
            }
            self.jit.is_some()
        }
        #[cfg(not(all(feature = "dynarec", target_arch = "x86_64")))]
        {
            let _ = (on, self.code);
            false
        }
    }
    /// Measures the time in translated code for the report.
    pub fn time_dynarec(&mut self) {
        #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
        if let Some(jit) = &mut self.jit {
            jit.stats = Default::default();
            jit.timed = true;
        }
    }
    /// Numbers about translated code for diagnostics.
    pub fn dynarec_report(&self) -> String {
        #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
        if let Some(jit) = &self.jit {
            let s = &jit.stats;
            let seconds = s.running.as_secs_f64();
            return format!(
                "{:.0} M instructions in {seconds:.2} s, {:.0} M/s without {:.0} M in idle loops, {s:?}",
                s.executed as f64 / 1e6,
                (s.executed - s.idle) as f64 / seconds / 1e6,
                s.idle as f64 / 1e6,
            );
        }
        "interpreter".into()
    }
    /// Instructions so far and the seconds that their translation took, for diagnostics.
    pub fn code_times(&self) -> (u64, f64) {
        #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
        if let Some(jit) = &self.jit {
            return (jit.stats.executed, jit.stats.time.as_secs_f64());
        }
        (self.process.mem.cycles, 0.)
    }
    /// A checksum of the whole state of the process.
    pub fn digest(&self) -> u32 {
        struct Sum(crc32fast::Hasher);
        impl std::io::Write for Sum {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                self.0.update(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut out = std::io::BufWriter::new(Sum(crc32fast::Hasher::new()));
        if bincode::serialize_into(&mut out, &self.process).is_err() {
            return 0;
        }
        out.into_inner().map_or(0, |s| s.0.finalize())
    }
    /// Loads the save volume from a folder and keeps it up to date there. Call it before
    /// the title runs, with a folder of its own for each title. It is created with the
    /// first save. A restored state brings its own saves, which reach the folder when the
    /// title changes its saves the next time.
    pub fn set_save_dir(&mut self, dir: PathBuf) -> Result<(), String> {
        let dir = std::path::absolute(dir).map_err(|e| e.to_string())?;
        // The folder may not exist yet.
        if dir.ancestors().any(|d| self.content.contains(d)) {
            return Err("The save folder is inside the Wii U title".into());
        }
        self.process.files.saves.load(&dir)
    }
    /// Puts an SD card into the console: a folder of the host for titles that use one. It
    /// is created when it does not exist. Titles write to it directly, and save states do
    /// not contain it.
    pub fn set_sd_dir(&mut self, dir: PathBuf) -> Result<(), String> {
        let dir = std::path::absolute(dir).map_err(|e| e.to_string())?;
        if dir.ancestors().any(|d| self.content.contains(d)) {
            return Err("The SD card folder is inside the Wii U title".into());
        }
        self.process.files.card.set(dir)
    }
    /// Writes changed saves now, for the end of the session. Files that the title is still
    /// writing are left out, so that half a file never replaces a complete one.
    pub fn flush_saves(&mut self) -> Result<(), String> {
        self.process.files.finish();
        self.save_error().map_or(Ok(()), |e| Err(e.to_owned()))
    }
    /// Why the last saves did not reach their folder. They are tried again later.
    pub fn save_error(&self) -> Option<&str> {
        self.process.files.saves.error.as_deref()
    }
    /// Supplies the font that applications get as shared data, a complete TrueType or
    /// OpenType file for all languages. Call it before the title runs. Without a font the
    /// title learns that there is none. A state contains the font that its title has seen.
    pub fn set_shared_font(&mut self, font: Vec<u8>) -> Result<(), String> {
        if self.process.mem.cycles != 0 {
            return Err("The shared font has to be set before the Wii U title runs".into());
        }
        self.process.mem.set_font(&font)
    }
    /// Supplies the Mii data of a console, a folder with the files FFLRes*.dat. Call it before
    /// the title runs. Returns the number of files that are used, see [`mii_files`]. Without
    /// them titles run, but Miis have no shapes.
    pub fn set_mii_dir(&mut self, dir: &Path) -> Result<usize, String> {
        if self.process.mem.cycles != 0 {
            return Err("The Mii data has to be set before the Wii U title runs".into());
        }
        self.content.set_mii(dir);
        Ok(mii_files(dir))
    }
    pub fn input(&mut self, pad: Pad, touch: Option<(u16, u16)>) {
        let clicks = self.process.gamepad.input.clicks;
        self.set_input(vpad::Input { pad, clicks, touch });
    }
    /// Clicks of the left and the right stick, which `Pad` has no buttons for. They stay
    /// until the next call, also when a state is loaded.
    pub fn set_stick_clicks(&mut self, left: bool, right: bool) {
        let input = self.process.gamepad.input;
        let clicks = [left, right];
        self.set_input(vpad::Input { clicks, ..input });
    }
    fn set_input(&mut self, input: vpad::Input) {
        let now = self.process.mem.cycles;
        self.process.gamepad.set(input, now);
    }
    pub fn pc(&self) -> u32 {
        self.process.cpu.pc
    }
    pub fn cycles(&self) -> u64 {
        self.process.mem.cycles
    }
    pub fn frame_count(&self) -> u64 {
        self.process.video.flips()
    }
    /// Threads with what they wait for.
    pub fn describe(&self) -> String {
        self.process.kernel.describe()
    }
    pub fn import_names(&self) -> impl Iterator<Item = (&str, &str)> {
        self.imports.values().map(|(m, n)| (m.as_str(), n.as_str()))
    }
    pub fn import_count(&self) -> usize {
        self.imports.len()
    }
    /// The last picture in the memory of the host. Without `set_gpu` and a look at
    /// `texture` this is the only way to get it.
    pub fn frame(&self) -> (&[u32], usize, usize) {
        self.process.video.frame()
    }
    /// Renders with this device. Without a call the core opens its own one for the
    /// first draw. `gpu_features` and `gpu_limits` tell what the device should have.
    /// If the device gets lost, `run_slice` returns an error until there is another one.
    /// Pictures that only the old one had are gone then.
    #[cfg(feature = "host-gpu")]
    pub fn set_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.process.video.host.set_device(device, queue)
    }
    /// The last picture as Rgba8Unorm on the device of `set_gpu`, with the values as the
    /// title wrote them. `None` if there is only the one from `frame`. It stays
    /// unchanged until the next call of `run_slice`.
    #[cfg(feature = "host-gpu")]
    pub fn texture(&self) -> Option<&wgpu::Texture> {
        self.process.video.host.texture(0)
    }
    /// Width and height of the TV picture as the title draws it, without the scale. `None`
    /// like [`Self::texture`].
    #[cfg(feature = "host-gpu")]
    pub fn picture_size(&self) -> Option<[u32; 2]> {
        self.process.video.host.size(0)
    }
    /// Whether to keep the pictures of the GamePad, which is off at first. It has no
    /// influence on the title.
    #[cfg(feature = "host-gpu")]
    pub fn show_gamepad(&mut self, on: bool) {
        self.process.video.host.show_gamepad(on)
    }
    /// The last picture of the GamePad like [`Self::texture`]. `None` until the title has
    /// drawn one after `show_gamepad`.
    #[cfg(feature = "host-gpu")]
    pub fn gamepad_texture(&self) -> Option<&wgpu::Texture> {
        self.process.video.host.texture(1)
    }
    /// The same picture in the memory of the host, like [`Self::frame`].
    #[cfg(feature = "host-gpu")]
    pub fn gamepad_frame(&self) -> Option<(&[u32], usize, usize)> {
        self.process.video.host.frame(1)
    }
    /// Whether the title cannot be played without the GamePad. The others show the picture
    /// of the TV there, or something that is only useful, like a map.
    pub fn needs_gamepad(&self) -> bool {
        content::needs_gamepad(&self.content.text("meta/meta.xml"))
    }
    /// Internal resolution, 1 to 6 times that of the console. Render targets that exist
    /// change with their next use.
    #[cfg(feature = "host-gpu")]
    pub fn set_scale(&mut self, scale: u32) {
        self.process.video.host.set_scale(scale)
    }
    /// Whether to go on without objects whose pipeline is still being built, which is off at
    /// first. They appear a few pictures later, and the title does not stutter where it
    /// draws something for the first time. New scenes, effects for the whole picture and
    /// surfaces that are not drawn again for each picture wait in any case. What a title
    /// reads back from its pictures can then depend on the speed of the host.
    #[cfg(feature = "host-gpu")]
    pub fn set_smooth(&mut self, on: bool) {
        self.process.video.host.set_smooth(on)
    }
    /// Remembers in files of this folder which pipelines the title needs and in which order
    /// it reads its files, and prepares both in later sessions before they are needed. Call
    /// it before the title runs. The files have checksums, states of the renderer and names
    /// of files, but no code or data of the title. They are written now and then and at the
    /// end, and damaged ones are replaced.
    pub fn set_cache_dir(&mut self, dir: PathBuf) -> Result<(), String> {
        let dir = std::path::absolute(dir).map_err(|e| e.to_string())?;
        if dir.ancestors().any(|d| self.content.contains(d)) {
            return Err("The cache folder is inside the Wii U title".into());
        }
        let name = format!("{:016x}-{:08x}", self.process.title, self.identity);
        let files = dir.join(format!("{name}.files"));
        self.process.files.ahead.start(files, &self.content);
        #[cfg(feature = "host-gpu")]
        self.process
            .video
            .host
            .set_library(dir.join(format!("{name}.pipelines")));
        Ok(())
    }
    pub fn take_audio(&mut self) -> Vec<i16> {
        std::mem::take(&mut self.process.audio.samples)
    }
    /// The sound of the GamePad alone, stereo at 48 kHz like [`Self::take_audio`], which
    /// already has the voices that only the GamePad plays.
    pub fn take_gamepad_audio(&mut self) -> Vec<i16> {
        std::mem::take(&mut self.process.audio.gamepad)
    }
    /// Runs until the end of a field or for about `budget` cycles of each core. The
    /// bound lets the host stop during a long initialization. Returns true at the
    /// end of a field when there is a picture.
    pub fn run_slice(&mut self, budget: u32) -> Result<bool, String> {
        #[cfg(feature = "host-gpu")]
        if self.process.video.host.lost() {
            return Err(LOST.into());
        }
        let result = self.run_cores(budget);
        // Calls that need the device fail in many ways without it.
        #[cfg(feature = "host-gpu")]
        if result.is_err() && self.process.video.host.check() {
            return Err(LOST.into());
        }
        result
    }
    fn run_cores(&mut self, budget: u32) -> Result<bool, String> {
        let stop = self.process.mem.cycles.saturating_add(u64::from(budget));
        loop {
            // A call of the system or a jump came before.
            let mut _branch = false;
            while self.process.enter() {
                #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
                if let Some(jit) = &mut self.jit {
                    let s = &mut self.process;
                    let end = s.kernel.end();
                    jit.run(&mut s.cpu, &mut s.mem, end, _branch);
                    if let Some(bad) = s.mem.fault {
                        self.faulted(bad, self.jit.as_ref().map_or(0, |j| j.pc))?;
                        continue;
                    }
                    if s.mem.cycles >= end {
                        break;
                    }
                }
                self.step()?;
                _branch = true;
            }
            if self.process.mem.starved() {
                // A call may have taken this for an invalid address and gone on.
                return Err(STARVED.into());
            }
            if std::mem::take(&mut self.process.presented) && self.process.video.shown() {
                self.process.advance()?;
                return Ok(true);
            }
            self.process.advance()?;
            if self.process.kernel.core() == 0 && self.process.mem.cycles >= stop {
                return Ok(false);
            }
        }
    }
    /// Executes one instruction or one call of the system.
    fn step(&mut self) -> Result<(), String> {
        let s = &mut self.process;
        let pc = s.cpu.pc;
        if pc & 3 != 0 || !Memory::range(pc, 4) {
            if self.trace {
                eprintln!(
                    "invalid target on {:08x}, registers {:x?}",
                    s.kernel.current(),
                    s.cpu.gpr
                )
            }
            return Err(format!(
                "Invalid Wii U instruction address {pc:08x} (LR {:08x})",
                s.cpu.lr
            ));
        }
        let op = user_form(s.mem.word(pc));
        if op >> 26 != 0 && trap(&s.cpu, op) == Some(false) {
            s.cpu.pc = pc.wrapping_add(4);
            s.mem.cycles += 1;
        } else if op >> 26 != 0 {
            if trap(&s.cpu, op) == Some(true) {
                if self.trace {
                    eprintln!("trap registers {:x?}", s.cpu.gpr);
                }
                return Err(format!("Trap at {pc:08x} (LR {:08x})", s.cpu.lr));
            }
            if !s.cpu.execute(op, &mut s.mem) {
                s.cpu.pc = pc;
                return Err(format!(
                    "Unsupported Wii U instruction at {pc:08x} (primary {}, extended {:?})",
                    op >> 26,
                    (op >> 26 == 31).then_some((op >> 1) & 1023)
                ));
            }
            s.mem.cycles += 1;
        } else {
            self.system(pc, op)?;
        }
        match self.process.mem.fault {
            Some(bad) => self.faulted(bad, pc),
            None => Ok(()),
        }
    }
    /// An access outside the memory. A console would stop the title. That is not useful
    /// here, since some titles only get there without files of the console, such as those
    /// for a Mii. Our own choice: reads give 0, writes do nothing, and the title goes on
    /// until it does so all the time.
    fn faulted(&mut self, bad: u32, pc: u32) -> Result<(), String> {
        let s = &mut self.process;
        if self.trace {
            eprintln!(
                "fault on thread {:08x}, lr {:08x}, registers {:x?}",
                s.kernel.current(),
                s.cpu.lr,
                s.cpu.gpr
            );
        }
        if s.mem.starved() {
            return Err(STARVED.into());
        }
        let text = format!("Wii U memory access at {bad:08x} from {pc:08x}");
        let field = s.mem.cycles / kernel::FIELD;
        let first = self.invalid == (0, 0);
        if self.invalid.0 != field {
            self.invalid = (field, 0);
        }
        self.invalid.1 += 1;
        if self.invalid.1 > INVALID {
            return Err(text);
        }
        if first {
            eprintln!("{text}, going on");
        }
        s.mem.fault = None;
        Ok(())
    }
    /// Calls of the system and returns to it. Kept out of the loop of the interpreter.
    #[inline(never)]
    fn system(&mut self, pc: u32, op: u32) -> Result<(), String> {
        let s = &mut self.process;
        let direct = self.graphics.get((op as usize).wrapping_sub(1));
        if let Some(&Some(op)) = direct
            && !self.trace
        {
            return s
                .graphics(op)
                .map_err(|e| format!("Wii U gx2.{}: {e}", op.name()));
        }
        match pc {
            resources::ALLOCATED => return s.resource_ready(),
            kernel::RETURN => return s.returned(),
            system::CONTINUE => return s.resume(),
            system::PREPARED => return s.prepared(),
            kernel::RELOCK => {
                return s.call("relock", &self.content, &self.imports);
            }
            EXIT => {
                if s.kernel.current() == THREAD
                    && let Some(next) = s.startup.pop()
                {
                    if s.cpu.gpr[3] != 0 {
                        return Err(format!(
                            "Wii U library initialization returned {}",
                            s.cpu.gpr[3]
                        ));
                    }
                    *s.cpu = next;
                    return Ok(());
                }
                let result = s.cpu.gpr[3];
                if s.kernel.current() == THREAD {
                    // The other threads do not outlive the function that started the program.
                    return Err(format!("The application has ended with {}", result as i32));
                }
                return s.finish_thread(result);
            }
            _ => {}
        }
        let index = (op as usize).wrapping_sub(1);
        if !self.trace
            && let Some(Some(hot)) = self.hot.get(index)
        {
            return s.hot_call(*hot).map_err(|e| {
                let (module, name) = &self.names[index];
                format!("Wii U {module}.{name}: {e}")
            });
        }
        // Functions that were looked up at run time come behind the imports.
        let dynamic = index
            .checked_sub(self.names.len())
            .and_then(|i| s.dynamic_import(i))
            .cloned();
        let Some((module, name)) = self.names.get(index).or(dynamic.as_ref()) else {
            return Err(format!(
                "Unsupported Wii U instruction at {pc:08x} (primary 0, LR {:08x})",
                s.cpu.lr
            ));
        };
        if self.trace && s.mem.cycles >= self.trace_from {
            if let Some(text) = system::report(name, &s.mem, &s.cpu) {
                eprintln!("guest report {text:?}");
            }
            eprintln!(
                "{} {:08x} core {} {module}.{name} from {:08x} {:x?}",
                s.mem.cycles,
                s.kernel.current(),
                s.kernel.core(),
                s.cpu.lr,
                &s.cpu.gpr[3..11]
            );
            let text = match name.as_str() {
                "OSDynLoad_Acquire" => Some(3),
                "OSDynLoad_FindExport" | "FSOpenFile" | "FSGetStat" => Some(5),
                n if n.starts_with("FS") && (n.contains("Open") || n.contains("Stat")) => Some(5),
                n if n.starts_with("SAVE") => Some(6),
                _ => None,
            };
            if let Some(r) = text {
                eprintln!("  name {:?}", s.mem.string(s.cpu.gpr[r]));
            }
        }
        #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
        if name == "ICInvalidateRange"
            && let Some(jit) = &mut self.jit
        {
            jit.invalidate(s.cpu.gpr[3], s.cpu.gpr[4]);
        }
        s.call(name, &self.content, &self.imports)
            .map_err(|e| format!("Wii U {module}.{name}: {e}"))
    }
    pub fn save_state(&mut self) -> Result<Vec<u8>, String> {
        let s = &mut self.process;
        s.files.arrive(&mut s.mem)?;
        s.video.collect(&mut s.mem)?;
        let mut data = HEADER.to_vec();
        data.extend(self.identity.to_le_bytes());
        state::pack(&mut data, |out| {
            bincode::DefaultOptions::new()
                .with_limit(STATE_LIMIT)
                .serialize_into(out, &self.process)
                .map_err(|e| e.to_string())
        })?;
        data.extend(crc32fast::hash(&data).to_le_bytes());
        Ok(data)
    }
    pub fn load_state(&mut self, data: &[u8]) -> Result<(), String> {
        let known = |d: &[u8]| d.starts_with(HEADER) || d.starts_with(OLD_HEADER);
        if data.len() < 16 || !known(data) || data[8..12] != self.identity.to_le_bytes() {
            return Err("Wrong Wii U state version or executable".into());
        }
        let (body, check) = data.split_at(data.len() - 4);
        if crc32fast::hash(body).to_le_bytes() != check {
            return Err("Damaged Wii U state".into());
        }
        let read = |from: &mut dyn std::io::Read| {
            bincode::DefaultOptions::new()
                .with_limit(STATE_LIMIT)
                .deserialize_from::<_, Process>(from)
                .map_err(|e| e.to_string())
        };
        let mut s = if data.starts_with(HEADER) {
            state::unpack(&body[12..], read)?
        } else {
            read(&mut flate2::read::ZlibDecoder::new(&body[12..]))?
        };
        if s.cpu.spr.len() != 1024
            || s.startup.iter().any(|c| c.spr.len() != 1024)
            || !s.kernel.valid()
            || !s.video.valid()
            || !s.files.valid()
            || !s.interface.valid()
            || !s.audio.valid()
            || !s.system.valid()
            || !s.gamepad.valid()
            || s.title != self.process.title
            || s.region != self.process.region
            || s.mem2 != self.process.mem2
        {
            return Err("Invalid Wii U process state".into());
        }
        s.video.reopen(&mut s.mem)?;
        s.video.succeed(&mut self.process.video);
        if self.process.mem.whole() {
            // Translated code is faster with it, also when the state uses little of it.
            s.mem.complete();
        }
        s.files.saves.resume(&mut self.process.files.saves);
        s.files.ahead = std::mem::take(&mut self.process.files.ahead);
        s.files.card = std::mem::take(&mut self.process.files.card).closed();
        s.libraries = std::mem::take(&mut self.process.libraries);
        s.heap_pointers = self.process.heap_pointers;
        let [left, right] = self.process.gamepad.input.clicks;
        self.process = s;
        if self.process.gamepad.input.clicks != [left, right] {
            // The sticks of the host are where they were before.
            self.set_stick_clicks(left, right);
        }
        #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
        if let Some(jit) = &mut self.jit {
            jit.clear();
        }
        Ok(())
    }
}
#[cfg(feature = "host-gpu")]
pub use draw::{gpu_features, gpu_limits, times as graphics_times};
