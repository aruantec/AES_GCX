use crate::{Bus, GameCube, State};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
pub const W: usize = 640;
pub const H: usize = 576;
/// Highest presentation scale. Guests only ever read the native 1x target.
pub(crate) const MAX_SCALE: u32 = 8;
#[derive(Serialize, Deserialize)]
pub(crate) struct Scanout {
    #[serde(skip)]
    pub address: usize,
    pub pairs: Vec<u32>,
    /// The GPU has this picture. `pairs` still are the last one that came to the CPU.
    #[serde(skip)]
    pub skipped: bool,
    pub width: usize,
    pub height: usize,
    #[serde(skip)]
    rgb: OnceLock<Vec<u32>>,
}
impl Scanout {
    pub fn blank() -> Self {
        Self {
            address: 0,
            pairs: vec![0x10801080; W * 240],
            skipped: false,
            width: W,
            height: 480,
            rgb: OnceLock::new(),
        }
    }
    /// Reads the picture of this field. With `lazy` the GPU may keep it.
    pub fn capture(&mut self, bus: &mut Bus, lazy: bool) {
        // Field base registers TFBL and BFBL (YAGCD 5.x), POFF in bit 28.
        let field = |reg| {
            let base = bus.reg(reg);
            ((base & 0xffffff) as usize) << if base & 0x10000000 != 0 { 5 } else { 0 }
        };
        let (top, bottom) = (field(0x201c), field(0x2024));
        let stride = bus.half(0x2048) as usize;
        let width = match (stride >> 8) * 16 {
            w @ 16..=W => w,
            _ => W,
        };
        let pitch = match (stride & 255) * 32 {
            p if p >= 2 * width && p < 4 * width => p,
            _ => width * 2,
        };
        let lines = (bus.half(0x2000) >> 4 & 1023) as usize;
        let h = match lines {
            1..=288 => lines * 2,
            289..=H => lines,
            _ if bus.pal => H,
            _ => 480,
        };
        // An interlaced frame starts at the lower field base. With the
        // bottom field base one line above the top one, the bottom field
        // holds the first XFB line (the IPL sets its bases this way).
        let at = if (1..=288).contains(&lines) && bottom != 0 && bottom + pitch == top {
            bottom
        } else {
            top
        };
        self.address = at;
        let same = (self.width, self.height) == (width, h);
        self.width = width;
        self.height = h;
        // The shifted VI address can select Wii MEM2. Only the visible
        // bytes of the last row need to fit, not its trailing padding.
        let len = (h - 1) * pitch + width * 2;
        // Zero active lines (VTR ACV, YAGCD 5.x) in a programmed VTR blank the
        // picture. Boot code uses it until the first frame is ready, before
        // the XFB is written. A never-written VTR (direct boot) keeps the
        // default height.
        let blank = lines == 0 && bus.half(0x2000) != 0;
        let hidden = at == 0 || bus.half(0x2002) & 1 == 0 || blank;
        // Until something is visible the host looks at each picture.
        let seen = || self.pairs.iter().step_by(97).any(|p| p >> 24 > 0x20);
        self.skipped = lazy
            && !hidden
            && same
            && pitch == 2 * width
            && (self.skipped || seen())
            && bus.shows(at, width, h);
        if self.skipped {
            return;
        }
        if !hidden && (bus.mem2_offset(at as u32, len).is_some() || at + len <= bus.ram.len()) {
            bus.expect(at, len)
        }
        self.rgb.take();
        self.pairs.resize(width * h / 2, 0);
        let pixels = if hidden {
            None
        } else if let Some(q) = bus.mem2_offset(at as u32, len) {
            bus.wii.as_ref().and_then(|w| w.mem2.get(q..q + len))
        } else {
            bus.ram.get(at..at + len)
        };
        let Some(pixels) = pixels else {
            self.address = 0;
            self.pairs.fill(0x10801080);
            return;
        };
        for (row, dst) in self.pairs.chunks_exact_mut(width / 2).enumerate() {
            let src = &pixels[row * pitch..][..width * 2];
            for (pair, bytes) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                *pair = u32::from_be_bytes(*bytes)
            }
        }
    }
    fn native(&self) -> (&[u32], usize, usize) {
        let rgb = self
            .rgb
            .get_or_init(|| self.pairs.iter().flat_map(|&p| convert(p)).collect());
        (rgb, self.width, self.height)
    }
}
pub(crate) fn convert(p: u32) -> [u32; 2] {
    let [y, u, z, v] = p.to_be_bytes();
    let (u, v) = (u as i32 - 128, v as i32 - 128);
    [y, z].map(|l| {
        let y = 298 * (l as i32 - 16) + 128;
        let clamp = |c: i32| ((c >> 8).clamp(0, 255)) as u32;
        clamp(y + 409 * v) << 16 | clamp(y - 100 * u - 208 * v) << 8 | clamp(y + 516 * u)
    })
}
#[derive(Default)]
pub(crate) struct Presentation {
    scale: u32,
    options: crate::PresentOpts,
    previous: Vec<u32>,
    previous_size: (usize, usize),
    filtered: OnceLock<Vec<u32>>,
    #[cfg(feature = "host-gpu")]
    gpu: Option<crate::gpu::Worker>,
    #[cfg(feature = "host-gpu")]
    direct: Option<crate::gpu::Direct>,
    #[cfg(feature = "host-gpu")]
    last: Option<crate::gpu::Frame>,
    note: String,
    /// Enhanced and native scaled scanouts since the last trace line.
    traced: (u32, u32),
}
/// GCX_TRACE_SCANOUT: report how often a scaled scanout finds its enhanced
/// copy and, on a miss, which copies were recorded.
pub(crate) fn trace_scanout() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GCX_TRACE_SCANOUT").is_some())
}
impl Presentation {
    /// Before the next picture. Returns whether the filter needs its pixels here.
    pub(crate) fn prepare(&mut self, video: &mut Scanout) -> bool {
        self.filtered.take();
        let whole = matches!(
            self.options.deinterlace,
            crate::Deinterlace::Weave | crate::Deinterlace::Adaptive
        );
        if whole {
            self.previous_size = (video.width, video.height);
            std::mem::swap(&mut self.previous, &mut video.pairs)
        }
        whole
    }
}
impl GameCube {
    pub fn present_opts(&self) -> crate::PresentOpts {
        self.display.options
    }
    pub fn set_present_opts(&mut self, mut options: crate::PresentOpts) {
        options.sharpness = options.sharpness.min(3);
        if options != self.display.options {
            self.display.options = options;
            self.refresh_picture()
        }
    }
    /// Brings everything that only the GPU has to the CPU.
    pub(crate) fn collect(&mut self) {
        let State { video, bus, .. } = &mut self.state;
        bus.suspend();
        if video.skipped {
            video.capture(bus, false)
        }
    }
    fn flags(&self) -> u32 {
        let video = &self.state.video;
        self.display.options.flags(
            self.state.bus.half(0x2002) & 4 == 0,
            self.state.frames & 1 != 0,
            self.display.previous_size == (video.width, video.height),
        )
    }
    pub fn native_preview(&self) -> (&[u32], usize, usize) {
        self.state.video.native()
    }
    pub fn framebuffer(&self) -> (&[u32], usize, usize) {
        #[cfg(feature = "host-gpu")]
        if let Some(frame) = &self.display.last {
            return (&frame.pixels, frame.width, frame.height);
        }
        let flags = self.flags();
        if flags & 254 != 0 {
            let v = &self.state.video;
            let filtered = self.display.filtered.get_or_init(|| {
                crate::present::filter(&v.pairs, &self.display.previous, v.width, v.height, flags)
            });
            return (filtered, v.width, v.height);
        }
        self.native_preview()
    }
    pub fn scale(&self) -> u32 {
        self.display.scale.max(1)
    }
    pub fn set_scale(&mut self, k: u32) {
        let k = k.clamp(1, MAX_SCALE);
        #[cfg(feature = "host-gpu")]
        if self.scale() != k {
            self.collect();
            self.state.bus.gx.resume();
            self.state.bus.gx.set_scale(k);
        }
        self.display.scale = k;
        self.refresh_picture()
    }
    /// Highest scale this machine can render enhanced: the device limit
    /// once the GPU rasterizer is attached, otherwise the API maximum.
    /// Automatic scale choices should stay at or below it.
    pub fn max_scale(&self) -> u32 {
        #[cfg(feature = "host-gpu")]
        if let Some(engine) = &self.state.bus.gx.engine {
            return engine.max_scale().clamp(1, MAX_SCALE);
        }
        #[cfg(feature = "host-gpu")]
        if let Some(painter) = &self.state.bus.gx.painter {
            return painter.max_scale().clamp(1, MAX_SCALE);
        }
        MAX_SCALE
    }
    pub fn gpu_note(&self) -> &str {
        #[cfg(feature = "host-gpu")]
        {
            let gx = &self.state.bus.gx;
            let exact = gx.engine.as_ref().and_then(|e| e.scale_note());
            let painter = gx.painter.as_ref().and_then(|p| p.scale_note());
            if let Some(note) = exact.or(painter) {
                return note;
            }
        }
        &self.display.note
    }
    pub fn gpu_active(&self) -> bool {
        #[cfg(feature = "host-gpu")]
        {
            self.display.gpu.is_some() || self.display.direct.is_some()
        }
        #[cfg(not(feature = "host-gpu"))]
        {
            false
        }
    }
    /// Use the host's wgpu device and matching queue. The host can sample
    /// gpu_texture() after run_frame(). CPU framebuffer() remains native.
    #[cfg(feature = "host-gpu")]
    pub fn set_gpu_device(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.set_renderer_gpu(false);
        let renderer = crate::raster::Renderer::create(device, queue, self.is_wii());
        let scale = self.scale();
        self.state.bus.gx.attach(renderer, scale);
        self.prepare_shaders();
        self.display.direct = Some(crate::gpu::Direct::new(device, queue));
        self.display.note = "Shared GPU texture".into();
        self.submit();
    }
    /// RGBA8 unorm texture owned by this machine. Reacquire on each frame
    /// as changes to scale or video mode can replace the allocation.
    #[cfg(feature = "host-gpu")]
    pub fn gpu_texture(&self) -> Option<&wgpu::Texture> {
        self.display.direct.as_ref()?.texture.as_ref()
    }
    /// Generation of the current direct texture. Repeated fields with
    /// unchanged enhanced scanout need no new cross-device copy. Compare
    /// only within the lifetime of the attached device.
    #[cfg(feature = "host-gpu")]
    pub fn gpu_picture_id(&self) -> Option<u64> {
        self.display.direct.as_ref().map(|d| d.generation)
    }
    /// Pixels of the current shared GPU texture, for synthetic tests.
    #[cfg(all(test, feature = "host-gpu"))]
    pub(crate) fn direct_snapshot(&self) -> Option<Result<(Vec<u32>, usize, usize), String>> {
        self.display.direct.as_ref().map(|direct| direct.snapshot())
    }
    pub fn set_renderer_gpu(&mut self, on: bool) {
        #[cfg(feature = "host-gpu")]
        {
            self.display.last = None;
            self.collect();
            self.state.bus.gx.engine = None;
            self.state.bus.gx.painter = None;
            self.display.direct = None;
            self.display.gpu = on.then(|| crate::gpu::Worker::start(self.is_wii()));
            self.display.note = if on { "Initializing GPU" } else { "Software" }.into();
            self.submit();
        }
        #[cfg(not(feature = "host-gpu"))]
        {
            self.display.note = if on {
                "GPU feature disabled"
            } else {
                "Software"
            }
            .into()
        }
    }
    pub fn refresh_picture(&mut self) {
        self.display.filtered.take();
        self.display.previous_size = (0, 0);
        #[cfg(feature = "host-gpu")]
        if self.display.direct.is_some() {
            self.submit();
        }
        #[cfg(feature = "host-gpu")]
        if let Some(worker) = &mut self.display.gpu {
            worker.invalidate();
            self.display.last = None;
            self.submit()
        }
    }
    /// Request the current field again and wait only for an explicit screenshot.
    pub fn write_preview(&mut self, path: impl AsRef<std::path::Path>) -> Result<(), String> {
        #[cfg(feature = "host-gpu")]
        if let Some(output) = &self.display.direct {
            let (rgb, w, h) = output.snapshot()?;
            return crate::state::image(path.as_ref(), &rgb, w, h);
        }
        #[cfg(feature = "host-gpu")]
        if let Some(worker) = &mut self.display.gpu {
            worker.invalidate();
            self.display.last = None;
            self.submit();
            let start = std::time::Instant::now();
            while self.gpu_active() && self.display.last.is_none() {
                if start.elapsed().as_secs() >= 15 {
                    return Err("Timed out waiting for scanout".into());
                }
                self.poll_picture();
                std::thread::sleep(std::time::Duration::from_millis(1))
            }
        }
        let (rgb, w, h) = self.framebuffer();
        crate::state::image(path.as_ref(), rgb, w, h)
    }
    pub fn poll_picture(&mut self) {
        #[cfg(feature = "host-gpu")]
        if let Some(worker) = &mut self.display.gpu {
            if let Ok(renderer) = worker.raster.try_recv() {
                let scale = self.display.scale.max(1);
                self.state.bus.gx.attach(renderer, scale);
                if let (Some(list), Some(p)) = (&self.shaders, &mut self.state.bus.gx.painter) {
                    p.precompile(list)
                }
            }
            match worker.poll() {
                Ok(Some(f)) => {
                    self.display.note = f.adapter.clone();
                    self.display.last = Some(f)
                }
                Ok(None) => {}
                Err(e) => {
                    self.display.note = e;
                    self.display.gpu = None;
                    self.display.last = None;
                }
            }
        }
    }
    pub(crate) fn submit(&mut self) {
        self.poll_picture();
        #[cfg(feature = "host-gpu")]
        {
            let k = self.scale();
            let flags = self.flags();
            let mode = (
                self.state.video.width as u32,
                self.state.video.height as u32,
            );
            // A shared texture cannot exceed the attached device's dimension
            // limit. Report the ceiling instead of failing validation.
            let direct = self
                .display
                .direct
                .as_ref()
                .map(|output| k.min(output.max_scale(mode.0, mode.1)));
            if let Some(scale) = direct
                && scale < k
            {
                self.display.note =
                    format!("Requested {k}x; this GPU supports up to {scale}x scanout");
            }
            if let Some(output) = &mut self.display.direct {
                let enhanced = self.state.bus.gx.scanout(&self.state.video);
                if trace_scanout() && k > 1 {
                    let t = &mut self.display.traced;
                    if enhanced.is_some() {
                        t.0 += 1
                    } else {
                        t.1 += 1
                    }
                    if t.0 + t.1 == 120 {
                        let detail = self.state.bus.gx.scanout_trace(&self.state.video);
                        eprintln!("scanout {k}x: {} enhanced, {} native; {detail}", t.0, t.1);
                        *t = (0, 0);
                    }
                }
                output.draw(
                    &self.state.video,
                    direct.unwrap_or(k),
                    flags,
                    &self.display.previous,
                    enhanced,
                );
            }
            if let Some(worker) = &mut self.display.gpu {
                let enhanced = self.state.bus.gx.scanout(&self.state.video);
                worker.send(
                    &self.state.video,
                    k,
                    flags,
                    &self.display.previous,
                    enhanced,
                )
            }
        }
    }
}

#[test]
fn wii_scanout_accepts_mem2_and_blanks_out_of_bank_reads() {
    let mut m = GameCube::new();
    let b = &mut m.state.bus;
    let mut v = Scanout::blank();
    let base = 0x10000000 + crate::wii::MEM2 as u32 - 64;
    b.write(0xcc002002, 2, 1);
    b.write(0xcc002000, 2, 1 << 4);
    b.write(0xcc002048, 2, 0x101);
    b.write(0xcc00201c, 4, 0x10000000 | (base >> 5));
    v.capture(b, true);
    assert_eq!(v.address, 0);
    b.enable_wii();
    b.write(base | 0x80000000, 4, 0x20803080);
    b.write(base + 32, 4, 0x40805080);
    v.capture(b, true);
    assert_eq!(v.address, base as usize);
    assert_eq!((v.width, v.height), (16, 2));
    assert_eq!(v.pairs[0], 0x20803080);
    assert_eq!(v.pairs[8], 0x40805080);
    b.write(0xcc00201c, 4, 0x10000000 | ((base + 32) >> 5));
    v.capture(b, true);
    assert_eq!(v.address, 0);
    assert!(v.pairs.iter().all(|&p| p == 0x10801080));
}
#[test]
fn zero_active_lines_blank_the_picture() {
    let mut m = GameCube::new();
    let b = &mut m.state.bus;
    let mut v = Scanout::blank();
    let base = 0x2000u32;
    b.write(0xcc002002, 2, 1);
    b.write(0xcc002048, 2, 0x101);
    b.write(0xcc00201c, 4, 0x10000000 | (base >> 5));
    b.write(0x80000000 | base, 4, 0x20803080);
    // Boot code blanks with ACV 0 while the XFB is still uninitialized.
    b.write(0xcc002000, 2, 5);
    v.capture(b, true);
    assert_eq!(v.address, 0);
    assert!(v.pairs.iter().all(|&p| p == 0x10801080));
    b.write(0xcc002000, 2, 1 << 4 | 5);
    v.capture(b, true);
    assert_eq!(v.address, base as usize);
    assert_eq!(v.pairs[0], 0x20803080);
}
#[test]
fn interlaced_frame_starts_at_the_lower_field_base() {
    let mut m = GameCube::new();
    let b = &mut m.state.bus;
    let mut v = Scanout::blank();
    let base = 0x2000u32;
    b.write(0xcc002002, 2, 1);
    // One line per field, 16 pixels in 32-byte lines.
    b.write(0xcc002000, 2, 1 << 4 | 5);
    b.write(0xcc002048, 2, 0x101);
    b.write(0x80000000 | base, 4, 0x20803080);
    b.write(0x80000000 | (base + 32), 4, 0x40805080);
    // Bottom field base one line above the top field base, as the IPL sets.
    b.write(0xcc00201c, 4, 0x10000000 | ((base + 32) >> 5));
    b.write(0xcc002024, 4, 0x10000000 | (base >> 5));
    v.capture(b, true);
    assert_eq!(v.address, base as usize);
    assert_eq!((v.pairs[0], v.pairs[8]), (0x20803080, 0x40805080));
    // Top field first: the frame starts at the top field base.
    b.write(0xcc00201c, 4, 0x10000000 | (base >> 5));
    b.write(0xcc002024, 4, 0x10000000 | ((base + 32) >> 5));
    v.capture(b, true);
    assert_eq!(v.address, base as usize);
}
