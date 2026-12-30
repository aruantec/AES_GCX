//! Renderer for GX2 on the GPU of the host.
//!
//! The thread of the guest resolves the state of each draw into textures, buffers and a
//! pipeline and adds it to a batch. `worker` hands batches to the host. Results return
//! to the guest only where it reads them, and then it waits, so nothing the guest sees
//! depends on the speed of the host. No object of the host goes into a saved state.
//!
//! References: the public WUT headers `include/gx2/*.h`, https://github.com/devkitPro/wut
//! (v1.9.2), and for registers the AMD Radeon R6xx/R7xx 3D Register Reference Guide, 2009,
//! https://www.x.org/docs/AMD/old/R6xx_3D_Registers.pdf. Rules for the host:
//! https://www.w3.org/TR/webgpu/
//!
//! Assumptions:
//! - The clip space has depths from -w to w, with half depth from 0 to w.
//! - Offsets of loop constants in shader structures are their numbers.
//! - All multisample modes become four samples.
//! - Stencil masks, the reference and the polygon offset are those of the front face, or of
//!   the back face if only that one is drawn.
//! - The fourth corner of a rectangle continues the plane of the other three. With indices
//!   or instances only the triangle of the three vertices is drawn.
//! - The library itself copies to surfaces with the tile mode LINEAR_SPECIAL, 16, as the
//!   four bits of a mode in the registers cannot hold it. A title reads such a copy at once.
//!
//! - While GX2SetSpecialState(0, 1) is on, positions are pixels of the target and depths. A
//!   title clears its depth buffer with a rectangle of that kind, whose corners are the size
//!   of the target. This is how the bits of PA_CL_VTE_CNTL turn the viewport off. No public
//!   header has the function.
//! - A draw with a geometry program runs all stages again for each vertex that comes out,
//!   see `translate_geometry`. The most vertices of a primitive are the size of a ring item
//!   divided by the size of a vertex.
//!
//! Not supported: logic operations, stream output of geometry programs.
mod blit;
mod cache;
mod images;
mod queries;
mod shaders;
mod stream;
#[cfg(test)]
mod tests;
mod times;
mod worker;

use super::{
    Memory,
    gx2::{State, Surf, UNITS, dirty},
    marks::digest,
    memory,
    texture::{Description, Dimension, Kind, Number},
    translate as tr,
    vertex::{self, Shape},
    video::Drawing,
};
use images::{Clear, Images, SMALL, Use, ViewKey, encoded};
use shaders::{Bound, Inputs, Options, PipelineKey, Program, Shaders, Stage};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    hash::{BuildHasherDefault, Hasher},
    sync::{Arc, OnceLock},
};
pub use times::times;
use times::{Kind as Time, timed};
use wgpu as w;
use worker::*;

/// A fast hash for keys that no title chooses.
#[derive(Default)]
struct Quick(u64);
impl Quick {
    fn add(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}
impl Hasher for Quick {
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..c.len()].copy_from_slice(c);
            self.add(u64::from_le_bytes(word));
        }
    }
    fn write_u8(&mut self, v: u8) {
        self.add(v.into());
    }
    fn write_u32(&mut self, v: u32) {
        self.add(v.into());
    }
    fn write_u64(&mut self, v: u64) {
        self.add(v);
    }
    fn write_usize(&mut self, v: usize) {
        self.add(v as u64);
    }
    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 32
    }
}
type HashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<Quick>>;

/// An object of the host and its place in the list of the last batch that uses it.
struct Listed<T> {
    object: T,
    batch: u64,
    at: u32,
}
impl<T: Clone> Listed<T> {
    fn new(object: T) -> Self {
        Self {
            object,
            batch: 0,
            at: 0,
        }
    }
    fn place(&mut self, batch: u64, list: &mut Vec<T>) -> u32 {
        if self.batch != batch {
            self.batch = batch;
            self.at = list.len() as u32;
            list.push(self.object.clone());
        }
        self.at
    }
}

/// Draws in a batch before the host gets it.
const DRAWS: usize = 1000;
const CONSTANTS: usize = 32 << 20;
/// Most constants of one draw.
const CONSTANTS_DRAW: usize = 34 << 16;
const VERTICES: u64 = 256 << 20;
/// Pictures after which unused vertices go away.
const AGE: u64 = 120;

/// Features the renderer can use, as far as the adapter has them.
pub fn gpu_features(adapter: &w::Adapter) -> w::Features {
    use w::Features as F;
    adapter.features()
        & (F::TEXTURE_COMPRESSION_BC
            | F::DEPTH32FLOAT_STENCIL8
            | F::FLOAT32_FILTERABLE
            | F::FLOAT32_BLENDABLE
            | F::RG11B10UFLOAT_RENDERABLE
            | F::TEXTURE_FORMAT_16BIT_NORM
            | F::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
            | F::ADDRESS_MODE_CLAMP_TO_BORDER
            | F::POLYGON_MODE_LINE
            | F::DEPTH_CLIP_CONTROL
            | F::CLIP_DISTANCES)
}
/// Limits of the adapter for sizes and numbers of bindings.
pub fn gpu_limits(adapter: &w::Adapter) -> w::Limits {
    let most = adapter.limits();
    w::Limits {
        max_texture_dimension_2d: most.max_texture_dimension_2d,
        max_texture_dimension_3d: most.max_texture_dimension_3d,
        max_texture_array_layers: most.max_texture_array_layers,
        max_sampled_textures_per_shader_stage: most.max_sampled_textures_per_shader_stage,
        max_samplers_per_shader_stage: most.max_samplers_per_shader_stage,
        max_vertex_buffers: most.max_vertex_buffers,
        max_vertex_attributes: most.max_vertex_attributes,
        max_vertex_buffer_array_stride: most.max_vertex_buffer_array_stride,
        max_inter_stage_shader_variables: most.max_inter_stage_shader_variables,
        max_color_attachment_bytes_per_sample: most.max_color_attachment_bytes_per_sample,
        // Buffers for uploads of the largest surfaces.
        max_buffer_size: most.max_buffer_size.min(1 << 30),
        ..Default::default()
    }
}

/// What the device can do.
struct Caps {
    features: w::Features,
    limits: w::Limits,
    bc: bool,
    norm16: bool,
    line: bool,
    clip: bool,
    distances: bool,
    /// Counts samples and does not only tell that there are any.
    counts: bool,
}
impl Caps {
    fn new(device: &w::Device) -> Self {
        use w::Features as F;
        let features = device.features();
        Self {
            bc: features.contains(F::TEXTURE_COMPRESSION_BC),
            norm16: features.contains(F::TEXTURE_FORMAT_16BIT_NORM),
            line: features.contains(F::POLYGON_MODE_LINE),
            clip: features.contains(F::DEPTH_CLIP_CONTROL),
            distances: features.contains(F::CLIP_DISTANCES),
            // The library asks others for one bit only.
            counts: matches!(
                device.adapter_info().backend,
                w::Backend::Vulkan | w::Backend::Metal
            ),
            limits: device.limits(),
            features,
        }
    }
    fn usages(&self, format: w::TextureFormat) -> w::TextureFormatFeatures {
        format.guaranteed_format_features(self.features)
    }
    fn texture(&self, format: w::TextureFormat) -> bool {
        self.features.contains(format.required_features())
    }
    /// Whether something can be drawn to the format.
    fn target(&self, format: w::TextureFormat) -> bool {
        use w::TextureFormat as T;
        let own = self
            .features
            .contains(w::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
            && matches!(
                format,
                T::R8Snorm
                    | T::Rg8Snorm
                    | T::Rgba8Snorm
                    | T::R16Unorm
                    | T::Rg16Unorm
                    | T::Rgba16Unorm
                    | T::R16Snorm
                    | T::Rg16Snorm
                    | T::Rgba16Snorm
            );
        let usages = self.usages(format).allowed_usages;
        own || usages.contains(w::TextureUsages::RENDER_ATTACHMENT)
    }
    fn multisample(&self, format: w::TextureFormat) -> bool {
        let flags = self.usages(format).flags;
        flags.contains(w::TextureFormatFeatureFlags::MULTISAMPLE_X4)
    }
    fn filterable(&self, format: w::TextureFormat) -> bool {
        matches!(
            format.sample_type(None, Some(self.features)),
            Some(w::TextureSampleType::Float { filterable: true })
        )
    }
    fn blendable(&self, format: w::TextureFormat) -> bool {
        use w::TextureFormat as T;
        if matches!(format, T::R32Float | T::Rg32Float | T::Rgba32Float) {
            return self.features.contains(w::Features::FLOAT32_BLENDABLE);
        }
        self.filterable(format)
    }
    /// The format for a surface and whether its data is that of the description.
    fn format(&self, d: &Description, target: bool) -> (w::TextureFormat, bool) {
        let format = d.format.wgpu();
        if !self.texture(format) {
            return match format {
                w::TextureFormat::Depth32FloatStencil8 => {
                    (w::TextureFormat::Depth24PlusStencil8, false)
                }
                _ => (w::TextureFormat::Rgba16Float, false),
            };
        }
        if target && !self.target(format) && d.number == Number::Float && d.format.block() == 1 {
            return (w::TextureFormat::Rgba16Float, false);
        }
        (format, true)
    }
}

/// Places in the buffer for vertices. Sizes are rounded so that freed places fit again.
#[derive(Default)]
struct Space {
    end: u64,
    limit: u64,
    free: HashMap<u32, Vec<u32>>,
    /// Freed, but the current batch may still read them.
    retired: Vec<(u32, u32)>,
}
impl Space {
    fn round(len: usize) -> u32 {
        let len = len.max(256) as u32;
        // Four steps from one power of two to the next.
        let step = (len.next_power_of_two() / 8).max(64);
        len.next_multiple_of(step)
    }
    fn take(&mut self, len: usize) -> Option<(u32, u32)> {
        let size = Self::round(len);
        if let Some(at) = self.free.get_mut(&size).and_then(Vec::pop) {
            return Some((at, size));
        }
        let at = self.end;
        if at + u64::from(size) > self.limit {
            return None;
        }
        self.end += u64::from(size);
        Some((at as u32, size))
    }
    fn release(&mut self) {
        for (at, size) in self.retired.drain(..) {
            self.free.entry(size).or_default().push(at);
        }
    }
    fn reset(&mut self) {
        self.end = 0;
        self.free.clear();
        self.retired.clear();
    }
}

/// Converted vertices or indices.
#[derive(Clone, Copy)]
struct Mesh {
    /// Number of the first element and the elements behind it.
    first: u32,
    count: u32,
    place: (u32, u32),
    source: (u32, u32),
    digest: u64,
    seen: u32,
    picture: u64,
    /// Smallest and largest index.
    range: (u32, u32),
}

/// What an address with a format and a view leads to.
#[derive(Clone, Copy)]
struct Binding {
    image: u32,
    number: u64,
    /// The count of textures at the time of the search.
    created: u64,
    bound: Bound,
    key: ViewKey,
    parts: [[u32; 2]; 2],
}

/// The surfaces that draws go to.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct Targets {
    color: [Surf; 8],
    depth: Surf,
}
/// The size of the level that a draw goes to.
fn level(s: &Surf) -> [u32; 2] {
    [s.width(), s.height()].map(|v| (v >> s.first_mip()).max(1))
}
#[derive(Clone, Copy)]
struct Target {
    image: u32,
    part: usize,
    mip: u32,
    slice: u32,
    format: w::TextureFormat,
}
struct Open {
    targets: Targets,
    colors: [Option<Target>; 8],
    depth: Option<Target>,
    read_only: bool,
    size: [u32; 2],
    scale: u32,
    samples: u32,
    /// Every picture draws all of the targets again.
    steady: bool,
    /// The attachments, taken when the pass ends.
    pass: Pass,
}

/// A picture for the screen.
struct Picture {
    texture: w::Texture,
    /// The batch that draws it.
    batch: u64,
    /// Texels for each one of the console.
    scale: u32,
}

struct Front {
    device: w::Device,
    caps: Caps,
    worker: Worker,
    /// For vertices and indices.
    buffer: w::Buffer,
    batch: Box<Batch>,
    scale: u32,
    images: Images,
    blits: HashMap<blit::Key, (w::BindGroupLayout, Pipe)>,
    shaders: Shaders,
    scratch: Vec<u64>,
    bindings: HashMap<(Surf, bool), Binding>,
    samplers: HashMap<([u32; 3], [u32; 4], bool), (u64, w::Sampler)>,
    sets: HashMap<Vec<u64>, Listed<w::BindGroup>>,
    /// The batch at the last look for unused ones.
    aged: u64,
    group: Listed<w::BindGroup>,
    dummies: HashMap<(tr::Dimension, tr::TextureKind), (u64, w::TextureView)>,
    space: Space,
    streams: stream::Streams,
    queries: queries::Queries,
    host_queue: w::Queue,
    vertices: HashMap<(u32, u32, u64), Mesh>,
    indices: HashMap<(u32, u32, u32, u32), Mesh>,
    /// Blocks of constants in this batch: place in vectors and mark.
    blocks: HashMap<[u32; 2], (u32, u32)>,
    registers: [Option<[u32; 2]>; 2],
    pass: Option<Open>,
    /// Of the TV and the GamePad, from the copy over the wait for the display to the screen.
    scan: [Option<Picture>; 2],
    queue: VecDeque<[Option<Picture>; 2]>,
    shown: [Option<Picture>; 2],
    spare: [Vec<w::Texture>; 2],
    notes: BTreeSet<&'static str>,
    draws: u64,
    time: std::time::Duration,
    /// What the pass that is being opened draws.
    usage: Use,
    /// Leaves out objects instead of waiting for their pipelines.
    smooth: bool,
    /// Draws of this picture that could be left out.
    unready: u32,
}
/// More draws than this without a pipeline are a new scene, which should be complete.
const MANY: u32 = 64;

/// The renderer or nothing until the first draw.
#[derive(Default)]
pub(super) struct Host {
    smooth: bool,
    front: Option<Box<Front>>,
    failed: bool,
    scale: u32,
    frames: [OnceLock<(Vec<u32>, usize, usize)>; 2],
    /// The host wants the picture of the GamePad, too.
    gamepad: bool,
    /// The file for the pipelines of the title.
    library: Option<std::path::PathBuf>,
}

impl Host {
    pub fn ready(&self) -> bool {
        self.front.is_some()
    }
    pub fn set_device(&mut self, device: &w::Device, queue: &w::Queue) {
        self.frames = Default::default();
        // The old one writes its list of pipelines first.
        self.front = None;
        let mut front = Box::new(Front::new(device, queue, self.scale.max(1)));
        front.smooth = self.smooth;
        if let Some(path) = &self.library {
            front.open_library(path);
        }
        self.front = Some(front);
    }
    pub fn set_library(&mut self, path: std::path::PathBuf) {
        if let Some(front) = &mut self.front {
            front.open_library(&path);
        }
        self.library = Some(path);
    }
    /// The device does not work any more. Another one from `set_device` goes on.
    pub fn lost(&self) -> bool {
        self.front.as_ref().is_some_and(|f| f.worker.lost())
    }
    /// The same after an error, which may come before the next picture.
    pub fn check(&self) -> bool {
        self.front
            .as_ref()
            .is_some_and(|f| f.worker.check(&f.device))
    }
    /// Looks for programs that the title has loaded. The end of a field is a good time.
    pub fn seek(&mut self, m: &Memory) {
        if let Some(front) = &mut self.front {
            timed(Time::Seek, || front.shaders.seek(m));
        }
    }
    pub fn set_scale(&mut self, scale: u32) {
        self.scale = scale.clamp(1, 6);
        if let Some(front) = &mut self.front {
            front.scale = self.scale;
        }
    }
    pub fn set_smooth(&mut self, on: bool) {
        self.smooth = on;
        if let Some(front) = &mut self.front {
            front.smooth = on;
        }
    }
    /// Opens an own device.
    fn open(&mut self) -> Result<(), String> {
        if self.failed {
            return Err("no GPU".into());
        }
        self.failed = true;
        let instance =
            w::Instance::new(w::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
            power_preference: w::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| e.to_string())?;
        if std::env::var_os("GCX_WIIU_STATS").is_some() {
            let info = adapter.get_info();
            eprintln!("graphics: {} with {:?}", info.name, info.backend);
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&w::DeviceDescriptor {
            label: Some("Wii U"),
            required_features: gpu_features(&adapter),
            required_limits: gpu_limits(&adapter),
            ..Default::default()
        }))
        .map_err(|e| e.to_string())?;
        device.on_uncaptured_error(Arc::new(|e: w::Error| {
            let e = shaders::brief(&e.to_string());
            eprintln!("Wii U graphics, host error: {e}");
        }));
        self.set_device(&device, &queue);
        self.failed = false;
        Ok(())
    }
    pub fn draw(&mut self, s: &mut State, d: &Drawing, m: &mut Memory) -> Result<(), String> {
        if self.front.is_none() {
            self.open()?;
        }
        let Some(front) = &mut self.front else {
            return Ok(());
        };
        front.draw(s, d, m)
    }
    pub fn clear_color(&mut self, to: Surf, c: [f32; 4], m: &mut Memory) -> Result<(), String> {
        let clear = Clear {
            color: Some(c),
            ..Default::default()
        };
        self.clear(to, Kind::Color, clear, m)
    }
    pub fn clear_depth(
        &mut self,
        to: Surf,
        depth: f32,
        stencil: u32,
        flags: u32,
        m: &mut Memory,
    ) -> Result<(), String> {
        let depth = if depth.is_nan() {
            0.
        } else {
            depth.clamp(0., 1.)
        };
        let clear = Clear {
            color: None,
            depth: (flags & 1 != 0).then_some(depth),
            stencil: (flags & 2 != 0).then_some(stencil),
        };
        self.clear(to, Kind::Depth, clear, m)
    }
    fn clear(&mut self, to: Surf, kind: Kind, c: Clear, m: &mut Memory) -> Result<(), String> {
        if to.none() || !c.any() {
            return Ok(());
        }
        match &mut self.front {
            Some(front) => front.clear(to, kind, c, m),
            None => Ok(()),
        }
    }
    /// False if memory has the newest contents and the copy can be made there.
    pub fn copy(&mut self, from: Surf, to: Surf, m: &mut Memory) -> Result<bool, String> {
        match &mut self.front {
            Some(front) => front.copy(from, to, m),
            None => Ok(false),
        }
    }
    /// Copies an area, see `Video::copy_part`. False if the memory of the guest has all
    /// that was drawn and the copy has to be done there.
    pub fn copy_part(
        &mut self,
        from: Surf,
        to: Surf,
        place: [[u32; 2]; 3],
        m: &mut Memory,
    ) -> Result<bool, String> {
        self.open()?;
        let front = self.front.as_mut().ok_or("no renderer")?;
        front.copy_part(from, to, place, m)
    }
    pub fn resolve(&mut self, from: Surf, to: Surf, m: &mut Memory) -> Result<(), String> {
        match &mut self.front {
            Some(front) => front.resolve(from, to, m),
            None => Ok(()),
        }
    }
    /// Screen 0 is the TV and 1 the GamePad. `to` is the format of the scan buffer.
    pub fn scan(
        &mut self,
        from: Surf,
        screen: usize,
        to: u32,
        m: &mut Memory,
    ) -> Result<(), String> {
        match &mut self.front {
            Some(front) if screen == 0 || self.gamepad => front.present(from, screen, to, m),
            _ => Ok(()),
        }
    }
    pub fn show_gamepad(&mut self, on: bool) {
        self.gamepad = on;
        if !on && let Some(front) = &mut self.front {
            front.shown[1] = None;
            front.spare[1].clear();
            self.frames[1] = OnceLock::new();
        }
    }
    pub fn swap(&mut self, m: &mut Memory) {
        if let Some(front) = &mut self.front {
            front.swap(m);
        }
    }
    pub fn flip(&mut self) {
        if let Some(front) = &mut self.front
            && let Some(next) = front.queue.pop_front()
        {
            // A screen without a new picture keeps the one it has.
            for (screen, next) in next.into_iter().enumerate() {
                if let Some(next) = next {
                    let old = front.shown[screen].replace(next);
                    front.spare[screen].extend(old.map(|p| p.texture));
                    self.frames[screen] = OnceLock::new();
                }
            }
        }
    }
    pub fn flush(&mut self) {
        if let Some(front) = &mut self.front {
            front.read_due();
            front.submit(false);
        }
    }
    /// Starts to count samples. False without a renderer.
    pub fn begin_query(&mut self, at: u32) -> bool {
        if let Some(front) = &mut self.front {
            front.begin_query(at);
        }
        self.ready()
    }
    /// False without a renderer.
    pub fn end_query(&mut self, at: u32, m: &mut Memory) -> bool {
        if let Some(front) = &mut self.front {
            front.end_query(at, m);
        }
        self.ready()
    }
    pub fn ask_query(&mut self, at: u32, m: &mut Memory) -> Result<(), String> {
        match &mut self.front {
            Some(front) => front.ask_query(at, m),
            None => Ok(()),
        }
    }
    /// The program waits until the GPU has finished.
    pub fn finish(&mut self, m: &mut Memory) -> Result<(), String> {
        match &mut self.front {
            Some(front) => {
                front.queries_due();
                front.settle_streams(m, u64::MAX)?;
                front.store_wanted(m)
            }
            None => Ok(()),
        }
    }
    pub fn write_back(
        &mut self,
        m: &mut Memory,
        at: u32,
        len: u32,
        all: bool,
    ) -> Result<(), String> {
        match &mut self.front {
            Some(front) => {
                front.settle_range(m, at, len)?;
                if all {
                    front.settle_queries(m, u64::MAX)?;
                }
                front.store_range(m, at, len, all)
            }
            None => Ok(()),
        }
    }
    /// Forgets everything about the guest.
    pub fn reset(&mut self) {
        if let Some(front) = &mut self.front {
            front.reset();
        }
        self.frames = Default::default();
    }
    /// Something else is shown now.
    pub fn forget_picture(&mut self) {
        if let Some(front) = &mut self.front {
            front.spare[0].extend(front.shown[0].take().map(|p| p.texture));
        }
        self.frames[0] = OnceLock::new();
    }
    pub fn texture(&self, screen: usize) -> Option<&w::Texture> {
        let front = self.front.as_ref()?;
        let shown = front.shown[screen].as_ref()?;
        timed(Time::Wait, || front.worker.wait(shown.batch));
        Some(&shown.texture)
    }
    /// Size of the picture without the scale.
    pub fn size(&self, screen: usize) -> Option<[u32; 2]> {
        let Picture { texture, scale, .. } = self.front.as_ref()?.shown[screen].as_ref()?;
        Some([texture.width(), texture.height()].map(|v| v / scale))
    }
    pub fn frame(&self, screen: usize) -> Option<(&[u32], usize, usize)> {
        let front = self.front.as_ref()?;
        let Picture { texture, scale, .. } = front.shown[screen].as_ref()?;
        let (pixels, width, height) = self.frames[screen].get_or_init(|| {
            let data = front.worker.read(texture);
            let row = texture.width() as usize;
            let n = *scale as usize;
            let (width, height) = (row / n, texture.height() as usize / n);
            let mut out = Vec::with_capacity(width * height);
            for y in 0..height {
                for x in 0..width {
                    let mut sum = [0; 3];
                    for line in 0..n {
                        let at = ((y * n + line) * row + x * n) * 4;
                        for c in data.get(at..at + 4 * n).unwrap_or(&[]).chunks_exact(4) {
                            for (s, &v) in sum.iter_mut().zip(c) {
                                *s += u32::from(v);
                            }
                        }
                    }
                    let [r, g, b] = sum.map(|v| v / (n * n) as u32);
                    out.push(r << 16 | g << 8 | b);
                }
            }
            (out, width, height)
        });
        Some((pixels, *width, *height))
    }
}

impl Front {
    fn new(device: &w::Device, queue: &w::Queue, scale: u32) -> Self {
        let caps = Caps::new(device);
        let limit = VERTICES.min(caps.limits.max_buffer_size);
        let buffer = |size: u64, usage| {
            device.create_buffer(&w::BufferDescriptor {
                label: Some("Wii U data"),
                size,
                usage: usage | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let buffers = Buffers {
            uniforms: buffer(UNIFORM_SPACE as u64, w::BufferUsages::UNIFORM),
            constants: buffer(CONSTANTS as u64, w::BufferUsages::STORAGE),
            vertices: buffer(limit, w::BufferUsages::VERTEX | w::BufferUsages::INDEX),
        };
        let shaders = Shaders::new(device, caps.line, caps.clip);
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("Wii U uniforms"),
            layout: shaders.uniform_layout(),
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::Buffer(w::BufferBinding {
                        buffer: &buffers.uniforms,
                        offset: 0,
                        size: std::num::NonZeroU64::new(tr::Draw::SIZE as u64),
                    }),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: buffers.constants.as_entire_binding(),
                },
            ],
        });
        let batch = Batch {
            number: 1,
            ..Default::default()
        };
        Self {
            worker: Worker::new(device, queue, &buffers),
            buffer: buffers.vertices,
            device: device.clone(),
            host_queue: queue.clone(),
            streams: Default::default(),
            queries: Default::default(),
            caps,
            batch: Box::new(batch),
            scale,
            images: Images::default(),
            blits: HashMap::default(),
            shaders,
            scratch: Vec::new(),
            bindings: HashMap::default(),
            samplers: HashMap::default(),
            sets: HashMap::default(),
            aged: 0,
            group: Listed::new(group),
            dummies: HashMap::default(),
            space: Space {
                limit,
                ..Default::default()
            },
            vertices: HashMap::default(),
            indices: HashMap::default(),
            blocks: HashMap::default(),
            registers: [None; 2],
            pass: None,
            scan: Default::default(),
            queue: VecDeque::new(),
            shown: Default::default(),
            spare: Default::default(),
            notes: BTreeSet::new(),
            draws: 0,
            time: Default::default(),
            usage: Use::Open,
            smooth: false,
            unready: 0,
        }
    }
    fn reset(&mut self) {
        self.submit(false);
        self.images.reset();
        self.streams.reset();
        self.queries = Default::default();
        self.shaders.reset();
        self.bindings.clear();
        self.sets.clear();
        self.vertices.clear();
        self.indices.clear();
        self.space.reset();
        self.scan = Default::default();
        self.queue.clear();
        self.shown = Default::default();
    }
    /// Prepares what the title needed in earlier sessions.
    fn open_library(&mut self, path: &std::path::Path) {
        for key in self.shaders.open_library(path.into()) {
            blit::prepare(self, key);
        }
    }
    /// Mentions something that is not done exactly, once.
    fn note(&mut self, text: &'static str) {
        if self.notes.insert(text) {
            eprintln!("Wii U graphics, not supported: {text}");
        }
    }

    fn end_pass(&mut self) {
        self.queries.part = None;
        if let Some(open) = self.pass.take() {
            let mut pass = open.pass;
            pass.draws.end = self.batch.draws.len();
            self.batch.commands.push(Command::Pass(pass));
        }
    }
    /// Gives the work so far to the host.
    fn submit(&mut self, swap: bool) {
        self.end_pass();
        self.batch.swap = swap;
        if self.batch.empty() {
            return;
        }
        let number = self.batch.number + 1;
        let batch = std::mem::take(&mut self.batch);
        self.batch = timed(Time::Wait, || self.worker.submit(batch));
        self.batch.number = number;
        self.space.release();
        self.blocks.clear();
        self.registers = [None; 2];
    }

    /// Another thread makes commands that come in front of the batch.
    fn ahead(&self, work: impl FnOnce(&w::Device) -> Option<w::CommandBuffer> + Send + 'static) {
        let device = self.device.clone();
        let (send, ready) = std::sync::mpsc::channel();
        self.shaders.pool.urgent(move || {
            let _ = send.send(work(&device));
        });
        self.worker.upload(ready);
    }
    /// Does that for vertices when there are many, as at the start of a scene.
    fn hand_over(&mut self) {
        if self.batch.data.len() < GROUP_BYTES {
            return;
        }
        let data = std::mem::take(&mut self.batch.data);
        let writes = std::mem::take(&mut self.batch.writes);
        let to = self.buffer.clone();
        self.ahead(move |device| {
            commands(device, |encoder| {
                vertices(device, encoder, &to, &data, &writes)
            })
        });
    }

    fn clear(&mut self, to: Surf, kind: Kind, c: Clear, m: &mut Memory) -> Result<(), String> {
        let id = self.image(to, kind, m, true)?;
        let mip = to.first_mip();
        // Kept as the values that are stored.
        let c = Clear {
            color: c.color.map(|c| {
                if to.format() >> 8 & 7 == 4 {
                    encoded(c)
                } else {
                    c
                }
            }),
            ..c
        };
        // Draws that the open pass gets later must not count as older than this.
        if self.shares_pass(id) {
            self.end_pass();
        }
        let whole = c.color.is_some()
            || c.depth.is_some()
                && (c.stencil.is_some() || !self.images[id].format.has_stencil_aspect());
        for slice in to.first_slice()..to.first_slice() + to.view_slices() {
            let part = self.images[id].part(mip, slice);
            if part >= self.images[id].parts.len() {
                break;
            }
            if self.uses(id, part) {
                self.end_pass();
            }
            if !whole {
                self.sync(id, [mip, 1], [slice, 1], m, true)?;
            }
            self.images[id].parts[part].clear = if whole {
                c
            } else {
                let old = self.images[id].parts[part].clear;
                Clear {
                    color: None,
                    depth: c.depth.or(old.depth),
                    stencil: c.stencil.or(old.stencil),
                }
            };
            self.cover(id, part, m);
            self.drawn(id, part, m);
        }
        // Whoever reads it next without a draw in between has to clear it first.
        self.images[id].checked.1 = u64::MAX;
        Ok(())
    }
    /// Whether the open pass draws to a part.
    fn uses(&self, id: u32, part: usize) -> bool {
        self.pass.as_ref().is_some_and(|open| {
            let all = open.colors.iter().chain([&open.depth]).flatten();
            all.into_iter().any(|t| t.image == id && t.part == part)
        })
    }

    /// Whether the open pass draws to another texture for the same memory.
    fn shares_pass(&self, id: u32) -> bool {
        self.pass.as_ref().is_some_and(|open| {
            let all = open.colors.iter().chain([&open.depth]).flatten();
            all.into_iter().any(|t| self.images[id].shares(t.image))
        })
    }

    /// Whether the open pass draws to any of these parts of a texture.
    fn uses_any(&self, id: u32, [mips, slices]: [[u32; 2]; 2]) -> bool {
        // Most textures are no targets.
        let targets = self.pass.as_ref().is_some_and(|open| {
            open.colors
                .iter()
                .chain([&open.depth])
                .flatten()
                .any(|t| t.image == id)
        });
        targets
            && (mips[0]..mips[0] + mips[1]).any(|mip| {
                (slices[0]..slices[0] + slices[1])
                    .any(|slice| self.uses(id, self.images[id].part(mip, slice)))
            })
    }

    fn copy(&mut self, from: Surf, to: Surf, m: &mut Memory) -> Result<bool, String> {
        let kind = |s: &Self, surf: Surf| {
            if s.images.known(surf, true) {
                Kind::Depth
            } else {
                Kind::Color
            }
        };
        let kinds = [kind(self, from), kind(self, to)];
        let source = self.image(from, kinds[0], m, false)?;
        self.sync(
            source,
            [from.first_mip(), 1],
            [from.first_slice(), 1],
            m,
            false,
        )?;
        let part = self.images[source].part(from.first_mip(), from.first_slice());
        if !self.images[source].parts[part].drawn {
            return Ok(false);
        }
        let target = self.image(to, kinds[1], m, false)?;
        if self.images[source].scale > 1
            && self.images[target].scale == 1
            && to.tile() > 1
            && to.tile() != 16
        {
            self.image(to, kinds[1], m, true)?;
        }
        let (mip, slice) = (to.first_mip(), to.first_slice());
        self.sync(target, [mip, 1], [slice, 1], m, true)?;
        let to_part = self.images[target].part(mip, slice);
        if !self.transfer(source, part, target, to_part) {
            self.store(source, part, false, m)?;
            return Ok(false);
        }
        self.drawn(target, to_part, m);
        if to.tile() == 16 {
            self.store(target, to_part, false, m)?;
        } else {
            self.want(target, to_part);
        }
        Ok(true)
    }

    fn copy_part(
        &mut self,
        from: Surf,
        to: Surf,
        [start, to_start, size]: [[u32; 2]; 3],
        m: &mut Memory,
    ) -> Result<bool, String> {
        let mut ids = [(0, 0); 2];
        for (id, surf) in ids.iter_mut().zip([from, to]) {
            let kind = if self.images.known(surf, true) {
                Kind::Depth
            } else {
                Kind::Color
            };
            let image = self.image(surf, kind, m, false)?;
            let (mip, slice) = (surf.first_mip(), surf.first_slice());
            self.sync(image, [mip, 1], [slice, 1], m, false)?;
            *id = (image, self.images[image].part(mip, slice));
        }
        let [(source, part), (target, to_part)] = ids;
        let (a, b) = (&self.images[source], &self.images[target]);
        let [width, height] = [0, 1].map(|i| {
            let room = [(a, from, start), (b, to, to_start)]
                .map(|(i_, s, at)| (i_.size(s.first_mip())[i] / i_.scale).saturating_sub(at[i]));
            size[i].min(room[0]).min(room[1])
        });
        if width == 0 || height == 0 {
            return Ok(true);
        }
        let direct = a.parts[part].drawn
            && source != target
            && a.format.remove_srgb_suffix() == b.format.remove_srgb_suffix()
            && (a.scale, a.samples) == (b.scale, 1)
            && !a.format.is_depth_stencil_format()
            && a.desc.format.block() == 1;
        if !direct {
            self.store(source, part, false, m)?;
            self.store(target, to_part, false, m)?;
            return Ok(false);
        }
        self.settle(source, part);
        self.settle(target, to_part);
        self.end_pass();
        self.use_image(source);
        self.use_image(target);
        let (a, b) = (&self.images[source], &self.images[target]);
        let scale = a.scale;
        self.batch.commands.push(Command::Part {
            from: info(&a.texture, from.first_mip(), from.first_slice()),
            to: info(&b.texture, to.first_mip(), to.first_slice()),
            start: start.map(|v| v * scale),
            to_start: to_start.map(|v| v * scale),
            size: [width * scale, height * scale],
        });
        self.drawn(target, to_part, m);
        self.want(target, to_part);
        Ok(true)
    }

    fn resolve(&mut self, from: Surf, to: Surf, m: &mut Memory) -> Result<(), String> {
        if from.none() || to.none() {
            return Ok(());
        }
        let source = self.image(from, Kind::Color, m, true)?;
        let target = self.image(to, Kind::Color, m, true)?;
        let (mip, slice) = (to.first_mip(), to.first_slice());
        self.sync(
            source,
            [from.first_mip(), 1],
            [from.first_slice(), 1],
            m,
            false,
        )?;
        self.sync(target, [mip, 1], [slice, 1], m, true)?;
        self.end_pass();
        let part = self.images[target].part(mip, slice);
        self.images[target].parts[part].clear = Clear::default();
        self.use_image(source);
        self.use_image(target);
        let (a, b) = (&self.images[source], &self.images[target]);
        let from = info(&a.texture, from.first_mip(), from.first_slice());
        let spot = info(&b.texture, mip, slice);
        let ratio = b.scale as f32 / a.scale as f32;
        let size = a.size(from.mip).map(|v| v as f32 * ratio);
        let limit = b.size(mip);
        let area = [0, 1].map(|i| limit[i].min(size[i] as u32));
        blit::blit(self, &from, &spot, size, area);
        self.drawn(target, part, m);
        self.want(target, part);
        Ok(())
    }

    fn present(
        &mut self,
        from: Surf,
        screen: usize,
        to: u32,
        m: &mut Memory,
    ) -> Result<(), String> {
        if from.none() {
            return Ok(());
        }
        let curve = super::video::curve(from.format(), to);
        let id = self.image(from, Kind::Color, m, false)?;
        let (mip, slice) = (from.first_mip(), from.first_slice());
        self.sync(id, [mip, 1], [slice, 1], m, false)?;
        self.end_pass();
        self.use_image(id);
        let image = &self.images[id];
        if !blit::possible(image.format, w::TextureFormat::Rgba8Unorm) {
            return Err(format!("scan of format {:?}", image.format));
        }
        let ([width, height], scale) = (image.size(mip), image.scale);
        let fits = |t: &w::Texture| t.width() == width && t.height() == height;
        let last = self.scan[screen].take().map(|p| p.texture);
        let spare = &mut self.spare[screen];
        let texture = last.filter(fits).or_else(|| {
            let at = spare.iter().position(fits)?;
            Some(spare.swap_remove(at))
        });
        spare.retain(fits);
        let texture = texture.unwrap_or_else(|| {
            self.device.create_texture(&w::TextureDescriptor {
                label: Some("Wii U picture"),
                size: w::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: w::TextureDimension::D2,
                format: w::TextureFormat::Rgba8Unorm,
                usage: w::TextureUsages::RENDER_ATTACHMENT
                    | w::TextureUsages::TEXTURE_BINDING
                    | w::TextureUsages::COPY_SRC,
                view_formats: &[w::TextureFormat::Rgba8UnormSrgb],
            })
        });
        let (from, to) = (info(&image.texture, mip, slice), info(&texture, 0, 0));
        let srgb = [curve == Some(false), curve == Some(true)];
        blit::picture(self, &from, &to, srgb, [width, height]);
        self.scan[screen] = Some(Picture {
            texture,
            batch: self.batch.number,
            scale,
        });
        Ok(())
    }
    fn swap(&mut self, m: &mut Memory) {
        self.images.picture += 1;
        self.unready = 0;
        self.submit(true);
        let until = self.images.picture.saturating_sub(2);
        if let Err(e) = self
            .settle_streams(m, until)
            .and_then(|()| self.settle_queries(m, until))
        {
            eprintln!("Wii U graphics: {e}");
        }
        if self.scan.iter().any(Option::is_some) {
            self.queue.push_back(std::mem::take(&mut self.scan));
            if self.queue.len() > 2 {
                let old = self.queue.pop_front().unwrap_or_default();
                for (spare, picture) in self.spare.iter_mut().zip(old) {
                    spare.extend(picture.map(|p| p.texture));
                }
            }
        }
        self.age(Some(m));
        let picture = self.images.picture;
        if picture % 600 == 0 {
            self.shaders.save_library();
        }
        if picture % 32 == 0 {
            let retired = &mut self.space.retired;
            for list in [&mut self.vertices as &mut dyn Aging, &mut self.indices] {
                list.age(picture, retired);
            }
        }
        if picture % 64 == 0 && std::env::var_os("GCX_WIIU_STATS").is_some() {
            eprintln!(
                "graphics: {} draws, {:.2} ms for each of 64 pictures, {} textures, {} MB of vertices",
                self.draws / 64,
                self.time.as_secs_f64() * 1e3 / 64.,
                self.images.list.iter().flatten().count(),
                self.space.end >> 20,
            );
            self.draws = 0;
            self.time = Default::default();
        }
        if picture % AGE == 0 {
            // Groups keep their textures alive.
            let old = std::mem::replace(&mut self.aged, self.batch.number);
            self.sets.retain(|_, set| set.batch >= old);
        }
    }
}

trait Aging {
    fn age(&mut self, picture: u64, retired: &mut Vec<(u32, u32)>);
}
impl<K: std::hash::Hash + Eq> Aging for HashMap<K, Mesh> {
    fn age(&mut self, picture: u64, retired: &mut Vec<(u32, u32)>) {
        self.retain(|_, mesh| {
            let keep = picture - mesh.picture < AGE;
            if !keep && mesh.place.1 != 0 {
                retired.push(mesh.place);
            }
            keep
        });
    }
}

/// The buffer for vertices is full.
struct Full;

impl Front {
    fn draw(&mut self, s: &mut State, d: &Drawing, m: &mut Memory) -> Result<(), String> {
        static TIMING: OnceLock<bool> = OnceLock::new();
        if !TIMING.get_or_init(|| std::env::var_os("GCX_WIIU_STATS").is_some()) {
            return self.draw_now(s, d, m);
        }
        let start = std::time::Instant::now();
        let result = self.draw_now(s, d, m);
        self.time += start.elapsed();
        self.draws += 1;
        result
    }

    fn draw_now(&mut self, s: &mut State, d: &Drawing, m: &mut Memory) -> Result<(), String> {
        if !self.images.due.is_empty() {
            self.read_due();
        }
        let geometry = match s.mode {
            2 => Some(self.shaders.geometry(m, s.geometry_shader)?),
            _ => None,
        };
        if s.stream_out != 0 && geometry.is_none() {
            self.stream(s, d, m)?;
        }
        if s.clip & 1 == 0 {
            return Ok(());
        }
        if d.count > 1 << 22 || d.instances > 1 << 16 {
            return Err("oversized draw".into());
        }
        let shape = vertex::shape(d.mode).ok_or_else(|| format!("primitive mode {}", d.mode))?;
        // The vertices of the primitives that a geometry program reads, and what it makes.
        let corners = match shape {
            Shape::Points => 1,
            Shape::Lines => 2,
            Shape::Triangles => 3,
        };
        let shape = geometry.as_ref().map_or(Ok(shape), |g| g.shape())?;
        // Both faces are culled. Points and lines have none.
        if shape == Shape::Triangles && s.polygon & 3 == 3 {
            return Ok(());
        }
        if self.batch.draws.len() >= DRAWS
            || self.batch.queries >= queries::PARTS
            || self.batch.uniforms.len() + UNIFORM_STRIDE > UNIFORM_SPACE
            || self.batch.constants.len() + CONSTANTS_DRAW > CONSTANTS
        {
            self.submit(false);
        }
        let vertex = self.shaders.stage(m, s.vertex_shader, false)?;
        let fragment = self.shaders.stage(m, s.pixel_shader, true)?;
        let targets = self.targets(s, s.target_mask & written(s, &fragment));
        let stages = [vertex, fragment];
        let mut found: [Vec<Binding>; 2] = Default::default();
        for (i, stage) in stages.iter().enumerate() {
            for u in &stage.uses {
                if found[i].iter().any(|b| b.bound.texture.unit == u.unit) {
                    continue;
                }
                let compare = stage.uses.iter().any(|o| o.unit == u.unit && o.compared);
                found[i].push(self.find(s, i, u.unit, compare, m)?);
            }
        }
        let bound = [0, 1].map(|i| found[i].iter().map(|b| b.bound).collect::<Vec<_>>());
        let inputs = self.shaders.inputs(m, s.fetch, &stages[0])?;
        let mut kinds = [tr::Number::Float; 8];
        for (kind, surf) in kinds.iter_mut().zip(&targets.color) {
            // Bits 8 and 9 of a format have the kind of number, 1 and 3 are integers.
            *kind = match surf.format() >> 8 {
                _ if surf.none() => tr::Number::Float,
                1 => tr::Number::Uint,
                3 => tr::Number::Sint,
                _ => tr::Number::Float,
            };
        }
        // Rectangles stand for points.
        let points = shape == Shape::Points && geometry.is_none();
        let multiwrite = if s.color_control & 2 != 0 {
            (1..8)
                .filter(|&i| !targets.color[i].none())
                .fold(0, |m, i| m | 1 << i)
        } else {
            0
        };
        // Also for rectangles, which have all three vertices in the instance.
        let limits = &self.caps.limits;
        let fits = 3 * inputs.locations() <= limits.max_vertex_attributes
            && 3 * inputs.groups.iter().map(|g| g.size).max().unwrap_or(0)
                <= limits.max_vertex_buffer_array_stride;
        let alone = d.instances == 1 && d.first_instance == 0;
        let whole = d.mode == 17 && geometry.is_none();
        let rectangles = whole && d.indices.is_none() && alone && fits;
        if whole && !rectangles {
            self.note("the second half of rectangles with indices or instances");
        }
        let options = Options {
            multiwrite,
            points,
            rectangles,
            geometry: geometry.clone().map(|g| (g, corners)),
        };
        let program = self.program(s, stages, inputs, [&bound[0], &bound[1]], kinds, options)?;
        // A geometry program gets its vertices as constants.
        let buffers = match &geometry {
            Some(_) => 0,
            None => program.inputs.groups.len(),
        };
        if buffers > self.caps.limits.max_vertex_buffers as usize {
            return Err("too many vertex buffers".into());
        }

        if !self.streams.idle() {
            let range = match d.indices {
                None => (d.first, d.first.saturating_add(d.count - 1)),
                Some(_) => (0, u32::MAX),
            };
            self.settle_inputs(s, d, &program.inputs, range, m)?;
            for stage in 0..2 {
                self.settle_blocks(s, stage, program.info.blocks[stage], m)?;
            }
            self.settle_blocks(s, 2, program.info.geometry_blocks, m)?;
        }

        // Vertices come first, since a full buffer ends the batch.
        let mut offsets = [0; 32];
        let mesh = match &geometry {
            Some(_) => Ok(self.primitives(s, d, &program, corners, m)?),
            None => self.mesh(s, d, &program, m, &mut offsets)?,
        };
        let (indices, count, first) = match mesh {
            Ok(mesh) => mesh,
            Err(Full) => {
                self.submit(false);
                self.vertices.clear();
                self.indices.clear();
                self.space.reset();
                self.mesh(s, d, &program, m, &mut offsets)?
                    .map_err(|Full| "too many vertices for the buffer")?
            }
        };
        if count == 0 {
            return Ok(());
        }

        // Then everything that reads, so that copies are in front of the pass.
        let effect = self.scale > 1 && self.usage(&targets) == Use::Effect;
        for b in found.iter_mut().flatten().filter(|b| b.number != 0) {
            let [mips, slices] = b.parts;
            if self.uses_any(b.image, b.parts)
                && self.pass.as_ref().is_some_and(|p| p.targets != targets)
            {
                self.end_pass();
            }
            self.sync(b.image, mips, slices, m, false)?;
            if effect && self.averaged(b.image, mips) {
                b.key.other = SMALL;
                self.single(b.image, true);
            } else if self.images[b.image].samples > 1 {
                self.single(b.image, false);
            }
            self.use_image(b.image);
        }
        // Depth that is only tested can be read at the same time.
        let writes =
            s.depth_control & 6 == 6 || s.depth_control & 1 != 0 && stencil(s) >> 16 & 255 != 0;
        let depth = (!targets.depth.none()).then(|| targets.depth.storage());
        let read_only = !writes
            && depth.is_some_and(|depth| {
                let mut all = found.iter().flatten().filter(|b| b.number != 0);
                all.any(|b| {
                    self.images[b.image].desc.is_depth()
                        && self.images.named(depth, true) == Some(b.image)
                })
            });
        if self.pass.as_ref().is_none_or(|open| {
            !covers(&open.targets, &targets)
                || extent(&open.targets) != extent(&targets)
                || open.read_only && writes
                || read_only && !open.read_only
        }) {
            self.end_pass();
            if !self.open(&targets, read_only, m)? {
                return Ok(());
            }
        }
        // Reading a target needs a copy.
        for b in found.iter_mut().flatten().filter(|b| b.number != 0) {
            let hit = self.uses_any(b.image, b.parts);
            let open = self.pass.as_ref().ok_or("no pass")?;
            let depth = open.depth.is_some_and(|t| t.image == b.image);
            if hit && !(depth && open.read_only) && self.images[b.image].samples == 1 {
                if !self.images.shadowed(b.image) {
                    self.shadow(b.image);
                    self.images.set_shadowed(b.image);
                    self.open(&targets, read_only, m)?;
                }
                b.key.other = 2;
            }
        }

        let Some(open) = &self.pass else {
            return Err("no pass".into());
        };
        let (size, scale) = (open.size, open.scale);
        let Some((viewport, near, far, flip)) = viewport(s, size, scale) else {
            return Ok(());
        };
        let Some(scissor) = scissor(s, size, scale) else {
            return Ok(());
        };
        let mut key = self.key(s, &program, shape, s.target_mask);
        key.points = points;
        key.rectangles = rectangles;
        let pipeline = self.pipeline(key, &program);
        // Objects of a scene may come a few pictures later. Effects for the whole picture
        // have no depth test, and without them all of it would flash.
        let steady = self.smooth && self.pass.as_ref().is_some_and(|p| p.steady);
        let mut optional = steady && key.depth_control & 2 != 0 && !self.queries.active();
        if optional && self.batch.pipelines[pipeline as usize].get().is_none() {
            self.unready += 1;
            optional = self.unready <= MANY;
        }

        let main = self.group.place(self.batch.number, &mut self.batch.groups);
        let mut groups = [main, NONE, NONE];
        for i in 0..2 {
            // Group 1 belongs to the fragments.
            groups[i + 1] = self.group(s, &program, i, &found[1 - i], &bound[1 - i]);
        }
        let mut draw = tr::Draw {
            alpha_reference: f32::from_bits(s.alpha_test[1]),
            pixel: 1. / scale as f32,
            first_vertex: first,
            point: point(s),
            loops: [program.vertex.loops, program.fragment.loops],
            geometry_loops: geometry.as_ref().map_or([0; 32], |g| g.loops),
            ..Default::default()
        };
        self.constants(s, &program, &mut draw, m)?;
        let (z, w) = if s.clip & 4 != 0 {
            (1., 0.)
        } else {
            (0.5, 0.5)
        };
        let (z, w) = if near > far { (-z, 1. - w) } else { (z, w) };
        draw.scale = [flip[0], flip[1], z, 1.];
        draw.offset = [0., 0., w, 0.];
        if s.plain_positions() {
            let [w, h] = size.map(|v| v as f32 / scale as f32);
            draw.scale = [2. / w, -2. / h, 1., 1.];
            draw.offset = [-1., 1., 0., 0.];
        }
        let uniforms = &mut self.batch.uniforms;
        let start = uniforms.len();
        uniforms.resize(start + UNIFORM_STRIDE, 0);
        write_uniforms(&draw, &mut uniforms[start..]);
        // Often the same as for the last draw.
        let (old, new) = uniforms.split_at(start);
        if old.ends_with(new) {
            uniforms.truncate(start);
        }
        let uniform = (self.batch.uniforms.len() / UNIFORM_STRIDE - 1) as u32;

        let at = self.batch.offsets.len();
        self.batch.offsets.extend_from_slice(&offsets[..buffers]);
        let mut blend = s.blend_color.map(f32::from_bits);
        if constant_alpha(s) {
            blend = [blend[3]; 4];
        }
        let query = if self.queries.active() {
            let surf = targets.color.iter().chain([&targets.depth]);
            let samples = surf.filter(|s| !s.none()).map(|s| 1 << s.aa()).max();
            let host = self.pass.as_ref().map_or(1, |p| p.samples);
            self.query_part(scissor, samples.unwrap_or(1), [scale, host])
        } else {
            NONE
        };
        self.batch.draws.push(Draw {
            query,
            pipeline,
            groups,
            uniform: Some(uniform),
            vertices: at..at + buffers,
            indices,
            count: if rectangles { 4 } else { count },
            instances: if rectangles {
                0..count / 3
            } else if geometry.is_some() {
                0..1
            } else {
                0..d.instances
            },
            viewport: [
                viewport[0],
                viewport[1],
                viewport[2],
                viewport[3],
                near.min(far),
                near.max(far),
            ],
            scissor,
            blend,
            stencil: stencil(s) & 255,
            optional,
        });
        s.dirty = 0;
        Ok(())
    }

    /// The surfaces that the state draws to.
    fn targets(&self, s: &State, mask: u32) -> Targets {
        let mut out = Targets::default();
        // The special operation 1 of the color control turns colors off.
        if s.color_control >> 4 & 7 != 1 {
            let place = |s: &Surf| (s.image(), s.first_mip(), s.first_slice());
            for (i, surf) in s.color.iter().enumerate() {
                // The host cannot have the same target twice. The first one stays.
                let mut others = out.color[..i].iter().filter(|o| !o.none());
                if mask >> (4 * i) & 15 != 0 && others.all(|o| place(o) != place(surf)) {
                    out.color[i] = *surf;
                }
            }
        }
        // Assumption: a depth buffer with another number of samples than the colors is of an
        // earlier pass, and a test against it hides nothing.
        let mut colors = out.color.iter().filter(|c| !c.none());
        if s.depth_control & 3 != 0 && colors.all(|c| c.aa() == s.depth.aa()) {
            out.depth = s.depth;
        }
        out
    }

    /// Opens a pass. False if there is nothing to draw to.
    fn open(&mut self, t: &Targets, read_only: bool, m: &mut Memory) -> Result<bool, String> {
        let Some(size) = extent(t) else {
            return Ok(false);
        };
        let mut found = [None; 9];
        let usage = self.usage(t);
        for (i, surf) in t.color.iter().chain([&t.depth]).enumerate() {
            if surf.none() {
                continue;
            }
            // All targets of a pass have one size. The larger ones get a smaller texture
            // for the same memory.
            let mut surf = *surf;
            if level(&surf) != size {
                if surf.first_mip() != 0 {
                    return Err("levels of several sizes as targets".into());
                }
                surf = surf.resized(size[0], size[1]);
            }
            let kind = if i == 8 { Kind::Depth } else { Kind::Color };
            self.usage = usage;
            let image = self.image(surf, kind, m, true);
            self.usage = Use::Open;
            let image = image?;
            let (mip, slice) = (surf.first_mip(), surf.first_slice());
            let part = self.images[image].part(mip, slice);
            if part >= self.images[image].parts.len() {
                return Err("target slice outside the surface".into());
            }
            self.sync(image, [mip, 1], [slice, 1], m, true)?;
            found[i] = Some((
                surf,
                Target {
                    image,
                    part,
                    mip,
                    slice,
                    format: self.images[image].format,
                },
            ));
        }
        let all = || found.iter().flatten().map(|f| f.1);
        let first = all().next().ok_or("no target")?;
        let (scale, samples) = (
            self.images[first.image].scale,
            self.images[first.image].samples,
        );
        if all()
            .any(|t| (self.images[t.image].scale, self.images[t.image].samples) != (scale, samples))
        {
            return Err("targets with different numbers of samples".into());
        }
        let mut colors = Vec::new();
        let mut depth = None;
        let mut steady = true;
        for (i, f) in found.iter().enumerate() {
            let Some((surf, t)) = f else {
                if i < 8 {
                    colors.push(None);
                }
                continue;
            };
            self.use_image(t.image);
            let clear = std::mem::take(&mut self.images[t.image].parts[t.part].clear);
            let srgb = surf.format() >> 8 & 7 == 4;
            // A pass that only reads cannot clear.
            if i == 8 && read_only && clear.any() {
                self.images[t.image].parts[t.part].clear = clear;
                self.settle(t.image, t.part);
            }
            let (color, d) = self.attachments(
                t.image,
                t.mip,
                t.slice,
                srgb,
                i == 8 && read_only,
                if i == 8 && read_only {
                    Clear::default()
                } else {
                    clear
                },
            );
            if i < 8 {
                colors.push(color);
            } else {
                depth = d;
            }
            // The depth counts if there is nothing else.
            if i < 8 || colors.iter().all(Option::is_none) {
                steady &= self.images.steady(t.image, t.part);
            }
            if !(i == 8 && read_only) {
                self.drawn(t.image, t.part, m);
            }
        }
        while colors.last().is_some_and(|c| c.is_none()) {
            colors.pop();
        }
        let at = self.batch.draws.len();
        self.pass = Some(Open {
            targets: *t,
            colors: std::array::from_fn(|i| found[i].map(|f| f.1)),
            depth: found[8].map(|f| f.1),
            read_only,
            size: size.map(|v| v * scale),
            scale,
            samples,
            steady,
            pass: Pass {
                colors,
                depth,
                draws: at..at,
            },
        });
        Ok(true)
    }

    fn key(&self, s: &State, program: &Program, shape: Shape, mask: u32) -> PipelineKey {
        let open = self.pass.as_ref();
        let open = open.expect("a pass");
        let mut key = PipelineKey {
            program: program.id,
            colors: [None; 8],
            depth: open.depth.map(|d| d.format),
            samples: open.samples,
            shape,
            blend: [0; 8],
            mask: 0,
            depth_control: 0,
            stencil: 0,
            polygon: 0,
            offset: [0; 3],
            clip: s.clip & 2 != 0,
            coverage: open.samples > 1 && s.alpha_to_mask & 1 != 0,
            sample_mask: u32::MAX,
            points: false,
            rectangles: false,
        };
        if open.samples > 1 {
            // The samples of the first pixel.
            key.sample_mask = s.sample_mask & 15;
        }
        for (i, target) in open.colors.iter().enumerate() {
            let Some(target) = target else { continue };
            let surf = open.targets.color[i];
            key.colors[i] = Some(if surf.format() >> 8 & 7 == 4 {
                target.format.add_srgb_suffix()
            } else {
                target.format.remove_srgb_suffix()
            });
            let mask = mask >> (4 * i) & 15;
            if program.info.colors >> i & 1 == 0 || s.color_control >> 4 & 7 == 1 {
                continue;
            }
            key.mask |= mask << (4 * i);
            if s.color_control >> (8 + i) & 1 != 0 && self.caps.blendable(target.format) {
                key.blend[i] = s.blend[i] | shaders::BLENDS;
            }
        }
        key.coverage &= key.colors[0].is_some() && program.info.colors & 1 != 0;
        if key.depth.is_some() {
            key.depth_control = s.depth_control;
            if s.depth_control & 1 != 0 {
                key.stencil = stencil(s) & 0x00ff_ff00;
            } else {
                key.depth_control &= 0x7e;
            }
            if key.depth_control & 2 == 0 {
                key.depth_control &= !0x76;
            }
        }
        if shape == Shape::Triangles {
            key.polygon = s.polygon & 0xff;
            let [slope, constant, back_slope, back_constant, clamp] = s.polygon_offset;
            // Hosts have one offset for both faces.
            let (on, slope, constant) = if only_back(s) {
                (s.polygon & 0x1000, back_slope, back_constant)
            } else {
                (s.polygon & 0x800, slope, constant)
            };
            if on != 0 && key.depth.is_some() {
                key.offset = [slope, constant, clamp];
            }
        }
        key
    }

    /// The texture for a unit, or a replacement if nothing is bound.
    fn find(
        &mut self,
        s: &State,
        stage: usize,
        unit: u32,
        compare: bool,
        m: &mut Memory,
    ) -> Result<Binding, String> {
        let surf = match s.textures[stage].get(unit as usize) {
            Some(surf) if (unit as usize) < UNITS => *surf,
            _ => Surf::default(),
        };
        if surf.none() {
            let kind = if compare {
                tr::TextureKind::Depth
            } else {
                tr::TextureKind::Float
            };
            return Ok(Binding {
                image: 0,
                number: 0,
                created: 0,
                bound: Bound {
                    texture: tr::Texture {
                        unit,
                        dimension: tr::Dimension::D2,
                        kind,
                        swizzle: [4, 4, 4, 5],
                    },
                    filterable: kind == tr::TextureKind::Float,
                },
                key: ViewKey {
                    dimension: None,
                    srgb: false,
                    mips: [0, 1],
                    slices: [0, 1],
                    other: 0,
                },
                parts: [[0; 2]; 2],
            });
        }
        let created = self.images.created();
        if let Some(b) = self.bindings.get_mut(&(surf, compare)) {
            let same = b.created == created
                || self.images.number(b.image) == Some(b.number)
                    && self.images[b.image].desc.is_depth()
                        == (compare || self.images.known(surf, true));
            if same {
                b.created = created;
                let mut b = *b;
                b.bound.texture.unit = unit;
                return Ok(b);
            }
        }
        // A depth buffer stays one when a program samples it.
        let depth = compare || self.images.known(surf, true);
        let kind = if depth { Kind::Depth } else { Kind::Texture };
        let image = self.image(surf, kind, m, false)?;
        let i = &self.images[image];
        let dimension = match i.desc.dimension {
            Dimension::D1 => tr::Dimension::D1,
            Dimension::D2 | Dimension::Multisample => tr::Dimension::D2,
            Dimension::D3 => tr::Dimension::D3,
            Dimension::Cube => tr::Dimension::Cube,
            Dimension::D1Array | Dimension::D2Array | Dimension::MultisampleArray => {
                tr::Dimension::D2Array
            }
        };
        // The storage has no dimension that tells how it is used.
        let dimension = match (surf.dim(), dimension) {
            (0, _) => tr::Dimension::D1,
            (3, _) => tr::Dimension::Cube,
            (4, _) => tr::Dimension::D1Array,
            (5 | 7, _) => tr::Dimension::D2Array,
            (2, d) => d,
            _ => tr::Dimension::D2,
        };
        let dimension = match (dimension, surf.view_slices()) {
            (tr::Dimension::Cube, 6) => dimension,
            (tr::Dimension::Cube, n) if n % 6 == 0 => tr::Dimension::CubeArray,
            (tr::Dimension::Cube, n) => return Err(format!("cube with {n} slices")),
            _ => dimension,
        };
        let number = if depth { Number::Depth } else { i.desc.number };
        let mips = if i.samples > 1 {
            [0, 1]
        } else {
            let first = surf.first_mip().min(i.desc.mips - 1);
            [first, surf.view_mips().min(i.desc.mips - first)]
        };
        let slices = match dimension {
            tr::Dimension::D3 => [0, i.desc.depth],
            tr::Dimension::D1 | tr::Dimension::D2 => [surf.first_slice(), 1],
            _ => [surf.first_slice(), surf.view_slices()],
        };
        let new = Binding {
            image,
            number: self.images.number(image).unwrap_or(0),
            created: self.images.created(),
            bound: Bound {
                texture: tr::Texture {
                    unit,
                    dimension,
                    kind: match number {
                        Number::Float => tr::TextureKind::Float,
                        Number::Uint => tr::TextureKind::Uint,
                        Number::Sint => tr::TextureKind::Sint,
                        Number::Depth => tr::TextureKind::Depth,
                    },
                    swizzle: surf.map(),
                },
                filterable: number == Number::Float && self.caps.filterable(i.format),
            },
            key: ViewKey {
                dimension: Some(shaders::view_dimension(dimension)),
                srgb: surf.format() >> 8 & 7 == 4,
                mips,
                slices: if dimension == tr::Dimension::D3 {
                    [0, 1]
                } else {
                    slices
                },
                other: u8::from(i.samples > 1),
            },
            parts: [mips, slices],
        };
        self.bindings.insert((surf, compare), new);
        Ok(new)
    }

    /// Textures and samplers of a stage as group 1 or 2.
    fn group(
        &mut self,
        s: &State,
        program: &Program,
        group: usize,
        found: &[Binding],
        bound: &[Bound],
    ) -> u32 {
        let Some((layout, objects)) = program.layouts[group].as_ref() else {
            return NONE;
        };
        let stage = 1 - group;
        let uses = if stage == 0 {
            &program.vertex.uses
        } else {
            &program.fragment.uses
        };
        let mut key = std::mem::take(&mut self.scratch);
        key.clear();
        key.push(*layout);
        let bindings = || {
            program
                .info
                .bindings
                .iter()
                .filter(|b| b.group() == group as u32 + 1)
        };
        let texture = |unit: u32| found.iter().find(|t| t.bound.texture.unit == unit);
        let state = |b: &tr::Binding| {
            let compare = b.kind == tr::BindingKind::Comparison;
            let unit = b.unit as usize % UNITS;
            let plain = !compare && !shaders::filters(uses, b.unit, bound);
            (
                s.samplers[stage][unit],
                s.borders[stage][unit],
                compare,
                plain,
            )
        };
        for b in bindings() {
            let id = match b.kind {
                tr::BindingKind::Texture => match texture(b.unit) {
                    Some(t) => self.view(t).0,
                    None => continue,
                },
                _ => self.sampler(state(b)).0 | 1 << 63,
            };
            key.push(id);
        }
        if let Some(old) = self.sets.get_mut(&key[..]) {
            let place = old.place(self.batch.number, &mut self.batch.groups);
            self.scratch = key;
            return place;
        }
        let mut made: Vec<(u32, Object)> = Vec::new();
        for b in bindings() {
            let object = match b.kind {
                tr::BindingKind::Texture => match texture(b.unit) {
                    Some(t) => Object::View(self.view(t).1.clone()),
                    None => continue,
                },
                _ => Object::Sampler(self.sampler(state(b)).1.clone()),
            };
            made.push((b.binding(), object));
        }
        let entries: Vec<_> = made
            .iter()
            .map(|(binding, object)| w::BindGroupEntry {
                binding: *binding,
                resource: match object {
                    Object::View(v) => w::BindingResource::TextureView(v),
                    Object::Sampler(s) => w::BindingResource::Sampler(s),
                },
            })
            .collect();
        let mut new = Listed::new(self.device.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: objects,
            entries: &entries,
        }));
        let place = new.place(self.batch.number, &mut self.batch.groups);
        self.sets.insert(key.clone(), new);
        self.scratch = key;
        place
    }

    /// The view of a bound texture with its number.
    fn view(&mut self, t: &Binding) -> &(u64, w::TextureView) {
        if t.number == 0 {
            return self.dummy(t.bound.texture.dimension, t.bound.texture.kind);
        }
        let Images { list, views, .. } = &mut self.images;
        let image = list[t.image as usize].as_mut().expect("a bound texture");
        image.view(views, t.key)
    }

    fn dummy(&mut self, d: tr::Dimension, kind: tr::TextureKind) -> &(u64, w::TextureView) {
        if self.dummies.contains_key(&(d, kind)) {
            return &self.dummies[&(d, kind)];
        }
        let layers = match d {
            tr::Dimension::Cube | tr::Dimension::CubeArray => 6,
            _ => 1,
        };
        let texture = self.device.create_texture(&w::TextureDescriptor {
            label: Some("Wii U nothing"),
            size: w::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: if d == tr::Dimension::D3 {
                w::TextureDimension::D3
            } else {
                w::TextureDimension::D2
            },
            format: match kind {
                tr::TextureKind::Float => w::TextureFormat::Rgba8Unorm,
                tr::TextureKind::Depth => w::TextureFormat::Depth32Float,
                tr::TextureKind::Uint => w::TextureFormat::Rgba8Uint,
                tr::TextureKind::Sint => w::TextureFormat::Rgba8Sint,
            },
            usage: w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&w::TextureViewDescriptor {
            dimension: Some(shaders::view_dimension(d)),
            ..Default::default()
        });
        self.images.views += 1;
        let new = (self.images.views, view);
        self.dummies.entry((d, kind)).or_insert(new)
    }

    /// SQ_TEX_SAMPLER_WORD0 to 2.
    fn sampler(
        &mut self,
        (words, border, compare, plain): ([u32; 3], [u32; 4], bool, bool),
    ) -> &(u64, w::Sampler) {
        let mut words = words;
        let [a, b, _] = words;
        let kind = a >> 22 & 3;
        let border = if kind == 3 { border } else { [0; 4] };
        // The program contains the bias.
        words[1] &= 0x000f_ffff;
        words[2] = u32::from(compare) | u32::from(plain) << 1;
        let key = (words, border, compare);
        if self.samplers.contains_key(&key) {
            return &self.samplers[&key];
        }
        let has_border = self
            .caps
            .features
            .contains(w::Features::ADDRESS_MODE_CLAMP_TO_BORDER);
        let address = |v: u32| match v & 7 {
            0 => w::AddressMode::Repeat,
            1 | 3 | 5 | 7 => w::AddressMode::MirrorRepeat,
            4 | 6 if has_border => w::AddressMode::ClampToBorder,
            _ => w::AddressMode::ClampToEdge,
        };
        let filter = |v: u32| {
            if v & 7 == 0 || plain {
                w::FilterMode::Nearest
            } else {
                w::FilterMode::Linear
            }
        };
        let (mag, min) = (filter(a >> 9), filter(a >> 12));
        let mip = a >> 17 & 3;
        let linear = mag == w::FilterMode::Linear && min == w::FilterMode::Linear;
        // The ratio is a power of two. Such a sampler filters between levels, too.
        let ratio = if linear && mip == 2 {
            1 << (a >> 19 & 7).min(4)
        } else {
            1
        };
        let lod = |v: u32| (v & 1023) as f32 / 64.;
        let (low, high) = if mip == 0 {
            (0., 0.)
        } else {
            (lod(b), lod(b >> 10))
        };
        let color = match kind {
            1 => w::SamplerBorderColor::OpaqueBlack,
            2 => w::SamplerBorderColor::OpaqueWhite,
            3 => {
                let [r, g, b, a] = border.map(f32::from_bits);
                match (r + g + b > 1.5, a > 0.5) {
                    (true, _) => w::SamplerBorderColor::OpaqueWhite,
                    (_, true) => w::SamplerBorderColor::OpaqueBlack,
                    _ => w::SamplerBorderColor::TransparentBlack,
                }
            }
            _ => w::SamplerBorderColor::TransparentBlack,
        };
        let modes = [a, a >> 3, a >> 6].map(address);
        let sampler = self.device.create_sampler(&w::SamplerDescriptor {
            label: None,
            address_mode_u: modes[0],
            address_mode_v: modes[1],
            address_mode_w: modes[2],
            mag_filter: mag,
            min_filter: min,
            mipmap_filter: if mip == 2 && !plain {
                w::MipmapFilterMode::Linear
            } else {
                w::MipmapFilterMode::Nearest
            },
            lod_min_clamp: low.min(high),
            lod_max_clamp: high.max(low),
            compare: compare.then(|| shaders::compare(a >> 26)),
            anisotropy_clamp: ratio,
            border_color: modes
                .contains(&w::AddressMode::ClampToBorder)
                .then_some(color),
        });
        let new = (self.samplers.len() as u64 + 1, sampler);
        self.samplers.entry(key).or_insert(new)
    }

    /// Uniform blocks and registers. Fills in where the draw finds them.
    fn constants(
        &mut self,
        s: &State,
        program: &Program,
        draw: &mut tr::Draw,
        m: &Memory,
    ) -> Result<(), String> {
        let out = &mut self.batch.constants;
        if out.is_empty() {
            out.extend([0; 16]);
        }
        if s.dirty & dirty::REGISTERS != 0 {
            self.registers = [None; 2];
        }
        for stage in 0..3 {
            let (mut used, ranges) = match stage {
                2 => (program.info.geometry_blocks, &mut draw.geometry_ranges),
                _ => (program.info.blocks[stage], &mut draw.ranges[stage]),
            };
            while used != 0 {
                let block = used.trailing_zeros() as usize;
                used &= used - 1;
                // Titles with geometry programs use blocks for all stages.
                if block == tr::UNIFORM_REGISTERS && stage == 2 {
                    continue;
                }
                let start = out.len() as u32 / 16;
                if block == tr::UNIFORM_REGISTERS {
                    let range = *self.registers[stage].get_or_insert_with(|| {
                        let count = (s.extent[stage] as usize).next_multiple_of(4).min(1024);
                        let words = &s.registers[stage][..count];
                        out.extend_from_slice(bytemuck::cast_slice(words));
                        [start, count as u32 / 4]
                    });
                    ranges[block] = range;
                    continue;
                }
                let [size, at] = s.blocks[stage][block];
                if size == 0 || at == 0 {
                    continue;
                }
                let size = size.min(1 << 16);
                let vectors = size.div_ceil(16);
                let key = [at, size];
                if let Some((place, seen)) = self.blocks.get_mut(&key)
                    && !m.marks.since(at, size as usize, *seen)
                {
                    *seen = m.marks.now();
                    ranges[block] = [*place, vectors];
                    continue;
                }
                out.extend_from_slice(m.view(at, size as usize)?);
                out.resize(out.len().next_multiple_of(16), 0);
                self.blocks.insert(key, (start, m.marks.now()));
                ranges[block] = [start, vectors];
            }
        }
        Ok(())
    }

    /// The vertices of all primitives in order for a geometry program, among the constants.
    /// Returns the same as `mesh`, with the place in vectors as the first vertex.
    fn primitives(
        &mut self,
        s: &State,
        d: &Drawing,
        program: &Program,
        corners: u32,
        m: &Memory,
    ) -> Result<(Option<u32>, u32, u32), String> {
        let ids = self.stream_vertices(s, d, m)?;
        let count = ids.len() * d.instances as usize;
        let vectors = program.info.inputs as usize;
        let bytes = count * vectors * 16;
        let drawn = count as u64 / u64::from(corners) * u64::from(program.info.geometry_vertices);
        if bytes > CONSTANTS / 2 || drawn > 1 << 24 {
            return Err("oversized draw with a geometry program".into());
        }
        let words = stream::pull(s, d, &program.inputs, &ids, count, vectors, m)?;
        if self.batch.constants.len() + CONSTANTS_DRAW + bytes > CONSTANTS {
            self.submit(false);
        }
        let out = &mut self.batch.constants;
        if out.is_empty() {
            out.extend([0; 16]);
        }
        let first = out.len() as u32 / 16;
        out.extend_from_slice(bytemuck::cast_slice(&words));
        Ok((None, drawn as u32, first))
    }

    /// Converted vertices and indices. Returns the place of the indices, the count and the
    /// number of the first vertex.
    #[allow(clippy::type_complexity)]
    fn mesh(
        &mut self,
        s: &State,
        d: &Drawing,
        program: &Program,
        m: &Memory,
        offsets: &mut [u32; 32],
    ) -> Result<Result<(Option<u32>, u32, u32), Full>, String> {
        // Each point becomes a rectangle with four copies of its vertex.
        let points = vertex::shape(d.mode) == Some(Shape::Points);
        let list = match d.indices {
            None if vertex::plain(d.mode) && !points => None,
            _ => match self.index(s, d, m)? {
                Some(mesh) => Some(mesh),
                None => return Ok(Err(Full)),
            },
        };
        let (range, count) = match &list {
            Some(mesh) if mesh.count == 0 => return Ok(Ok((None, 0, 0))),
            // The offset wraps around like in the hardware.
            Some(mesh) => (
                (
                    mesh.range.0.wrapping_add(d.first),
                    mesh.range.1.wrapping_add(d.first),
                ),
                mesh.count,
            ),
            None => ((d.first, d.first.wrapping_add(d.count - 1)), d.count),
        };
        if range.1 < range.0 || range.1 - range.0 > 1 << 22 {
            return Err(format!("vertices {} to {}", range.0, range.1));
        }
        for (g, offset) in program.inputs.groups.iter().zip(offsets) {
            let [size, stride, at] = s.attributes[g.slot];
            let (first, last) = if g.divisor == 0 {
                range
            } else {
                // The divisor counts from the first instance of the draw.
                let first = d.first_instance;
                (first, first.saturating_add((d.instances - 1) / g.divisor))
            };
            let count = last - first + 1;
            let (repeat, key) = if points && g.divisor == 0 {
                (4, (at, stride, !g.key))
            } else {
                (g.divisor.max(1), (at, stride, g.key))
            };
            let picture = self.images.picture;
            let old = self.vertices.get(&key).copied();
            let mut want = (first, count);
            if let Some(mut mesh) = old {
                let inside = first >= mesh.first && last < mesh.first + mesh.count;
                let (source, len) = mesh.source;
                let mut same = true;
                if m.marks.since(source, len as usize, mesh.seen) {
                    same = inside && digest(m.view(source, len as usize)?, 0) == mesh.digest;
                }
                if inside && same {
                    mesh.seen = m.marks.now();
                    mesh.picture = picture;
                    *offset = mesh.place.0 + (first - mesh.first) * repeat * g.size;
                    self.vertices.insert(key, mesh);
                    continue;
                }
                self.space.retired.push(mesh.place);
                self.vertices.remove(&key);
                if same {
                    // Draws use other parts of one buffer.
                    let begin = first.min(mesh.first);
                    let end = (last + 1).max(mesh.first + mesh.count);
                    if end - begin <= 4 * (count + mesh.count) {
                        want = (begin, end - begin);
                    }
                }
            }
            // Vertices behind the end of the buffer are zero.
            let (begin, count) = want;
            let part = vertex::window(size, stride, g.extent, begin, count);
            let valid = if at == 0 { 0 } else { part.count };
            let source = at.wrapping_add(begin.wrapping_mul(stride));
            let len = if valid == 0 { 0 } else { part.have };
            let data = if len == 0 {
                &[][..]
            } else {
                m.view(source, len as usize)?
            };
            let bytes = count as usize * repeat as usize * g.size as usize;
            let Some(place) = self.space.take(bytes.max(4)) else {
                return Ok(Err(Full));
            };
            let start = self.batch.data.len();
            self.batch.data.resize(start + bytes, 0);
            vertex::convert(
                &g.elements,
                &vertex::padded(data, if valid == 0 { 0 } else { part.need }),
                stride as usize,
                valid as usize,
                repeat as usize,
                &mut self.batch.data[start..],
            );
            self.batch.writes.push((place.0, start..start + bytes));
            self.hand_over();
            let mesh = Mesh {
                first: begin,
                count,
                place,
                source: (source, len),
                digest: digest(data, 0),
                seen: m.marks.now(),
                picture,
                range: (0, 0),
            };
            self.vertices.insert(key, mesh);
            *offset = place.0 + (first - begin) * repeat * g.size;
        }
        Ok(Ok(match list {
            Some(mesh) => (Some(mesh.place.0), count, range.0),
            None => (None, count, range.0),
        }))
    }

    /// Indices as a list, or none if there is no space.
    fn index(&mut self, s: &State, d: &Drawing, m: &Memory) -> Result<Option<Mesh>, String> {
        let (kind, at) = d.indices.unwrap_or((7, 0));
        let bytes = if kind == 7 {
            0
        } else {
            vertex::index_bytes(kind)
        };
        let len = d.count * bytes as u32;
        let restart = match bytes {
            0 => 0,
            2 => s.restart & 0xffff,
            _ => s.restart,
        };
        let key = (at, d.count, d.mode | kind << 8, restart);
        let picture = self.images.picture;
        if let Some(mesh) = self.indices.get_mut(&key) {
            let same = !m.marks.since(at, len as usize, mesh.seen)
                || digest(m.view(at, len as usize)?, 0) == mesh.digest;
            if same {
                mesh.seen = m.marks.now();
                mesh.picture = picture;
                return Ok(Some(*mesh));
            }
            if mesh.place.1 != 0 {
                self.space.retired.push(mesh.place);
            }
            self.indices.remove(&key);
        }
        let data = if len == 0 {
            &[][..]
        } else {
            m.view(at, len as usize)?
        };
        let ids = if len == 0 {
            (0..d.count).collect()
        } else {
            vertex::read_indices(kind, data)
        };
        let (mut list, range) = vertex::expand(d.mode, &ids, (len != 0).then_some(restart));
        // Kept relative to the smallest one, which the vertex buffers start with.
        let low = range.start;
        if low != u32::MAX {
            list.iter_mut().for_each(|i| *i -= low);
        }
        if vertex::shape(d.mode) == Some(Shape::Points) {
            // Numbers that are too large end the draw later.
            let corners = |i: u32| [0, 1, 2, 2, 1, 3].map(|c| i.wrapping_mul(4).wrapping_add(c));
            list = list.into_iter().flat_map(corners).collect();
        }
        let place = if list.is_empty() {
            (0, 0)
        } else {
            match self.space.take(list.len() * 4) {
                Some(place) => place,
                None => return Ok(None),
            }
        };
        let start = self.batch.data.len();
        self.batch
            .data
            .extend_from_slice(bytemuck::cast_slice(&list));
        if !list.is_empty() {
            let end = self.batch.data.len();
            self.batch.writes.push((place.0, start..end));
            self.hand_over();
        }
        let mesh = Mesh {
            first: 0,
            count: list.len() as u32,
            place,
            source: (at, len),
            digest: digest(data, 0),
            seen: m.marks.now(),
            picture,
            range: (range.start, range.end),
        };
        self.indices.insert(key, mesh);
        Ok(Some(mesh))
    }
}

enum Object {
    View(w::TextureView),
    Sampler(w::Sampler),
}

/// The channels of all targets that a pixel program writes (CB_SHADER_MASK). Targets that
/// no draw writes to stay out of a pass, since they can be smaller than the others.
fn written(s: &State, fragment: &Stage) -> u32 {
    let mask = fragment.words.get(0x94 / 4).copied().unwrap_or(0);
    // With the bit for multiple writes color 0 goes to all targets.
    if mask == 0 || s.color_control & 2 != 0 {
        u32::MAX
    } else {
        mask
    }
}
/// The part that all targets have.
fn extent(t: &Targets) -> Option<[u32; 2]> {
    let all = t.color.iter().chain([&t.depth]).filter(|s| !s.none());
    all.map(level)
        .reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1])])
}
/// Whether draws to `new` can go to a pass for `open`.
fn covers(open: &Targets, new: &Targets) -> bool {
    let fits = |a: &Surf, b: &Surf| b.none() || a == b;
    fits(&open.depth, &new.depth) && open.color.iter().zip(&new.color).all(|(a, b)| fits(a, b))
}

/// The same as `tr::Draw::bytes`, but fast. Every draw needs it.
fn write_uniforms(draw: &tr::Draw, out: &mut [u8]) {
    let mut at = 0;
    let mut put = |part: &[u8]| {
        out[at..at + part.len()].copy_from_slice(part);
        at += part.len();
    };
    put(bytemuck::cast_slice(draw.ranges.as_flattened()));
    put(bytemuck::cast_slice(&draw.loops));
    put(bytemuck::cast_slice(&draw.scale));
    put(bytemuck::cast_slice(&draw.offset));
    put(bytemuck::cast_slice(&draw.booleans));
    put(bytemuck::cast_slice(&[draw.alpha_reference, draw.pixel]));
    put(bytemuck::cast_slice(&draw.point));
    put(bytemuck::cast_slice(&draw.geometry_ranges));
    put(bytemuck::cast_slice(&[
        draw.geometry_booleans,
        draw.first_vertex,
    ]));
    put(bytemuck::cast_slice(&draw.geometry_loops));
}

/// Whether front faces are culled and back faces are not.
fn only_back(s: &State) -> bool {
    s.polygon & 3 == 1
}
/// DB_STENCILREFMASK of the faces that are drawn.
fn stencil(s: &State) -> u32 {
    s.stencil[usize::from(only_back(s) && s.depth_control & 0x80 != 0)]
}

/// Whether a factor is the constant alpha while none is the constant color.
fn constant_alpha(s: &State) -> bool {
    let mut found = [false; 2];
    for (i, &v) in s.blend.iter().enumerate() {
        if s.color_control >> (8 + i) & 1 != 0 {
            for f in [v & 31, v >> 8 & 31] {
                found[0] |= matches!(f, 13 | 14);
                found[1] |= matches!(f, 19 | 20);
            }
        }
    }
    found == [false, true]
}

/// The viewport in pixels of the target, its depths and the signs of both axes.
#[allow(clippy::type_complexity)]
fn viewport(s: &State, size: [u32; 2], scale: u32) -> Option<([f32; 4], f32, f32, [f32; 2])> {
    let [x, y, w, h, near, far] = if s.plain_positions() {
        let [w, h] = size.map(|v| (v / scale) as f32);
        [0., 0., w, h, 0., 1.]
    } else {
        s.viewport
    };
    if ![x, y, w, h, near, far].iter().all(|v| v.is_finite()) {
        return None;
    }
    let scale = scale as f32;
    let axis = |at: f32, len: f32| {
        let (at, len, sign) = if len < 0. {
            (at + len, -len, -1.)
        } else {
            (at, len, 1.)
        };
        (at * scale, len * scale, sign)
    };
    let (x, w, sx) = axis(x, w);
    let (y, h, sy) = axis(y, h);
    let limit = size[0].max(size[1]).max(8192) as f32;
    if w <= 0. || h <= 0. || w > limit || h > limit || x.abs() > limit || y.abs() > limit {
        return None;
    }
    let depth = |v: f32| v.clamp(0., 1.);
    Some(([x, y, w, h], depth(near), depth(far), [sx, sy]))
}

/// Size of a pixel in the clip space, usual and largest size of points. The registers have
/// half of the size with four fraction bits.
fn point(s: &State) -> [f32; 4] {
    let [_, _, w, h, ..] = s.viewport;
    let size = |v: u32| (v & 0xffff) as f32 / 8.;
    [
        2. / w.abs().max(1.),
        2. / h.abs().max(1.),
        size(s.point_size),
        size(s.point_limits >> 16),
    ]
}

/// The scissor inside the target, or none if it is empty.
fn scissor(s: &State, size: [u32; 2], scale: u32) -> Option<[u32; 4]> {
    let [x, y, w, h] = s.scissor.map(|v| v * scale);
    let (x, y) = (x.min(size[0]), y.min(size[1]));
    let (w, h) = (w.min(size[0] - x), h.min(size[1] - y));
    (w != 0 && h != 0).then_some([x, y, w, h])
}
