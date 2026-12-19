use crate::{Bus, GameCube, RAM};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
pub const W: usize = 640;
pub const H: usize = 576;
#[derive(Serialize, Deserialize)]
pub(crate) struct Scanout {
    #[serde(skip)]
    pub address: usize,
    pub pairs: Vec<u32>,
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
            width: W,
            height: 480,
            rgb: OnceLock::new(),
        }
    }
    pub fn capture(&mut self, bus: &Bus) {
        let frame = bus.reg(0x201c);
        let at = ((frame & 0xffffff) as usize) << if frame & 0x10000000 != 0 { 5 } else { 0 };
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
        self.address = at;
        self.width = width;
        self.height = h;
        self.rgb.take();
        self.pairs.resize(width * h / 2, 0);
        if at == 0 || at + h * pitch > RAM || bus.half(0x2002) & 1 == 0 {
            self.address = 0;
            self.pairs.fill(0x10801080);
            return;
        }
        for (row, dst) in self.pairs.chunks_exact_mut(width / 2).enumerate() {
            let src = &bus.ram[at + row * pitch..][..width * 2];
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
}
impl Presentation {
    pub(crate) fn prepare(&mut self, video: &mut Scanout) {
        self.filtered.take();
        if matches!(
            self.options.deinterlace,
            crate::Deinterlace::Weave | crate::Deinterlace::Adaptive
        ) {
            self.previous_size = (video.width, video.height);
            std::mem::swap(&mut self.previous, &mut video.pairs)
        }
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
        if self.scale() != k.clamp(1, 4) {
            self.state.bus.gx.flush();
        }
        self.display.scale = k.clamp(1, 4);
        #[cfg(feature = "host-gpu")]
        if let Some(engine) = &mut self.state.bus.gx.engine {
            engine.set_scale(self.display.scale)
        }
        self.refresh_picture()
    }
    pub fn gpu_note(&self) -> &str {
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
        let mut engine = crate::raster::Engine::create(device, queue);
        engine.set_scale(self.scale());
        self.state.bus.gx.engine = Some(engine);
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
    pub fn set_renderer_gpu(&mut self, on: bool) {
        #[cfg(feature = "host-gpu")]
        {
            self.display.last = None;
            self.state.bus.gx.flush();
            self.state.bus.gx.engine = None;
            self.display.direct = None;
            self.display.gpu = on.then(crate::gpu::Worker::start);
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
            if let Ok(mut engine) = worker.raster.try_recv() {
                engine.set_scale(self.display.scale.max(1));
                self.state.bus.gx.engine = Some(engine)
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
            if let Some(direct) = &mut self.display.direct {
                let enhanced = self
                    .state
                    .bus
                    .gx
                    .engine
                    .as_ref()
                    .and_then(|e| e.scanout(&self.state.video));
                direct.draw(
                    &self.state.video,
                    k,
                    flags,
                    &self.display.previous,
                    enhanced,
                );
            }
            if let Some(worker) = &mut self.display.gpu {
                let enhanced = self
                    .state
                    .bus
                    .gx
                    .engine
                    .as_ref()
                    .and_then(|e| e.scanout(&self.state.video));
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
