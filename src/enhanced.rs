//! The enhanced picture. Triangles of a batch run through the hardware
//! rasterizer in FIFO order, with fixed function depth and blending where
//! they express the PE state. Nothing here is visible to the guest.
use super::shape::{self, Known};
use crate::material::{ALPHA_OVER_RGB, RGB_OVER_ALPHA};
use std::{
    collections::{HashMap, VecDeque},
    ops::Range,
    sync::{Arc, Condvar, Mutex, OnceLock},
};
use wgpu::*;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[path = "metal_cache.rs"]
mod metal_cache;
const COLOR: TextureFormat = TextureFormat::Bgra8Unorm;
const DEPTH: TextureFormat = TextureFormat::Depth32Float;

/// Pipeline state of a run of triangles. Depth: bit 0 test, bits 1..3
/// function, bit 4 write. Bits 5..7 and 8..10 hold the source and destination
/// blend factors, bit 11 subtracts and bit 12 enables blending. Then the
/// color and alpha write masks and the shader variant.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct Key(u32);
const TEST: u32 = 1;
const WRITE: u32 = 16;
const SUBTRACT: u32 = 1 << 11;
const BLEND: u32 = 1 << 12;
const RGB: u32 = 1 << 13;
const ALPHA: u32 = 1 << 14;
/// The shader reads the destination from a copy of the target.
const COMPOSE: u32 = 1 << 15;
/// A Z texture provides the depth.
const TEXTURED: u32 = 1 << 16;
/// Constant alpha follows in its own pass because blending needs the source.
const ALPHA_PASS: u32 = 1 << 17;
const WIPE: u32 = 1 << 18;
const EXPAND: u32 = 1 << 19;
/// A stage samples an enlarged EFB copy.
const ENLARGED: u32 = 1 << 20;
const DEPTH_BITS: u32 = 31;
const LEQUAL: u32 = TEST | 3 << 1;
const ALWAYS: u32 = TEST | 7 << 1;
const fn factors(src: u32, dst: u32) -> u32 {
    BLEND | src << 5 | dst << 8
}

impl Key {
    /// Classify the PE state of a packed material.
    pub fn of(m: &[u32]) -> Self {
        let (mode, z) = (m[4], m[5]);
        let mut k = 0;
        if z & 1 != 0 {
            k |= z & (DEPTH_BITS & !WRITE);
            k |= z & WRITE;
        }
        if z & 15 == 15 && z & WRITE == 0 {
            // An ALWAYS test without writes is no test.
            k = 0;
        }
        if k & TEST != 0 && z & 0xc00 != 0 && m[7] != 0 {
            k |= TEXTURED;
        }
        let rgb = mode & 65535 == 0 || mode & 8 != 0;
        let has_alpha = mode & 0x2000000 != 0;
        let alpha = has_alpha && mode & 16 != 0;
        if rgb {
            k |= RGB;
        }
        if alpha {
            k |= ALPHA;
        }
        let compose = Self(k & (DEPTH_BITS | TEXTURED) | RGB | ALPHA | COMPOSE);
        if z & (RGB_OVER_ALPHA | ALPHA_OVER_RGB) != 0 {
            return compose;
        }
        if mode & 1 != 0 {
            let (mut src, mut dst) = (mode >> 8 & 7, mode >> 5 & 7);
            if !has_alpha {
                // Without stored alpha the destination reads as opaque.
                let opaque = |f| match f {
                    6 => 1,
                    7 => 0,
                    f => f,
                };
                (src, dst) = (opaque(src), opaque(dst));
            }
            if mode & 0x800 != 0 {
                k |= BLEND | SUBTRACT;
            } else if (src, dst) != (1, 0) {
                k |= factors(src, dst);
            }
            if k & BLEND != 0 && alpha && mode & 0x1000000 != 0 {
                if k & SUBTRACT == 0 && (src > 5 || dst > 5) {
                    return compose;
                }
                k |= ALPHA_PASS;
            }
        } else if mode & 2 != 0 {
            match mode >> 12 & 15 {
                3 => {}
                5 => k &= !RGB,
                _ => return compose,
            }
        }
        Self(k)
    }
    pub fn sampling(self, enlarged: bool) -> Self {
        Self(self.0 | if enlarged { ENLARGED } else { 0 })
    }
    /// Whether draws can use a shader for their own program. Blending in the
    /// shader is rare and always takes the general one.
    pub fn specializes(self) -> bool {
        self.0 & COMPOSE == 0
    }
    /// The same draw with the PE stage in the shader.
    fn composed(self) -> Self {
        Self(self.0 & (DEPTH_BITS | TEXTURED) | RGB | ALPHA | COMPOSE)
    }
    /// An essential pipeline with the closest depth test.
    fn nearest(self) -> Self {
        let write = self.0 & WRITE;
        let test = match self.0 >> 1 & 7 {
            _ if self.0 & TEST == 0 => 0,
            0..=3 => self.0 & TEXTURED | LEQUAL | write,
            _ if write == 0 => 0,
            _ => self.0 & TEXTURED | ALWAYS | write,
        };
        Self(test | RGB | ALPHA | COMPOSE)
    }
    fn wipe(flags: u32) -> Self {
        let keep = |bit: u32, on: u32| if flags >> bit & 1 == 0 { on } else { 0 };
        Self(WIPE | keep(24, RGB) | keep(25, ALPHA) | keep(26, ALWAYS | WRITE))
    }
    fn descriptor(
        self,
    ) -> (
        &'static str,
        &'static str,
        DepthStencilState,
        ColorTargetState,
    ) {
        let k = self.0;
        let vertex = if k & (WIPE | EXPAND) != 0 {
            "wholeTarget"
        } else {
            "project"
        };
        let fragment = match k & (WIPE | EXPAND | COMPOSE | TEXTURED) {
            WIPE => "wipe",
            EXPAND => "expand",
            COMPOSE => "compose",
            TEXTURED => "paintDepth",
            0 => "paint",
            _ => "composeDepth",
        };
        let compare = if k & TEST == 0 {
            CompareFunction::Always
        } else {
            [
                CompareFunction::Never,
                CompareFunction::Less,
                CompareFunction::Equal,
                CompareFunction::LessEqual,
                CompareFunction::Greater,
                CompareFunction::NotEqual,
                CompareFunction::GreaterEqual,
                CompareFunction::Always,
            ][(k >> 1 & 7) as usize]
        };
        let depth = DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(k & WRITE != 0),
            depth_compare: Some(compare),
            stencil: Default::default(),
            bias: Default::default(),
        };
        // Factors 2 and 3 read the color of the other operand.
        let factor = |code: u32, source: bool, alpha: bool| match code {
            0 => BlendFactor::Zero,
            1 => BlendFactor::One,
            2 if alpha && source => BlendFactor::DstAlpha,
            3 if alpha && source => BlendFactor::OneMinusDstAlpha,
            2 if alpha => BlendFactor::SrcAlpha,
            3 if alpha => BlendFactor::OneMinusSrcAlpha,
            2 if source => BlendFactor::Dst,
            3 if source => BlendFactor::OneMinusDst,
            2 => BlendFactor::Src,
            3 => BlendFactor::OneMinusSrc,
            4 => BlendFactor::SrcAlpha,
            5 => BlendFactor::OneMinusSrcAlpha,
            6 => BlendFactor::DstAlpha,
            _ => BlendFactor::OneMinusDstAlpha,
        };
        let component = |alpha| {
            if k & SUBTRACT != 0 {
                BlendComponent {
                    src_factor: BlendFactor::One,
                    dst_factor: BlendFactor::One,
                    operation: BlendOperation::ReverseSubtract,
                }
            } else {
                BlendComponent {
                    src_factor: factor(k >> 5 & 7, true, alpha),
                    dst_factor: factor(k >> 8 & 7, false, alpha),
                    operation: BlendOperation::Add,
                }
            }
        };
        let mut write_mask = ColorWrites::empty();
        if k & RGB != 0 {
            write_mask |= ColorWrites::COLOR;
        }
        if k & ALPHA != 0 {
            write_mask |= ColorWrites::ALPHA;
        }
        let target = ColorTargetState {
            format: COLOR,
            blend: (k & BLEND != 0).then(|| BlendState {
                color: component(false),
                alpha: component(true),
            }),
            write_mask,
        };
        (vertex, fragment, depth, target)
    }
}

/// How to draw a triangle: the pipeline state and the number of the program's
/// shape, or zero for the general shader.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct Draw {
    pub key: Key,
    pub shape: u32,
}
impl From<Key> for Draw {
    fn from(key: Key) -> Self {
        Self { key, shape: 0 }
    }
}

const SHADER: &str = concat!(include_str!("raster.wgsl"), include_str!("enhanced.wgsl"));

/// Pipelines compile on worker threads and appear when they are ready.
/// Their number and state do not depend on the scale.
struct Shared {
    device: Device,
    module: ShaderModule,
    layout: PipelineLayout,
    /// Packs an enlarged EFB copy. Empty until a worker finishes.
    pack: OnceLock<Option<ComputePipeline>>,
    pack_layout: BindGroupLayout,
    shapes: Known,
    state: Mutex<State>,
    wake: Condvar,
}
/// A specialized shader somebody waits for.
struct Wanted {
    draw: Draw,
    long: bool,
    /// Native pixels drawn without it.
    pixels: u64,
}
#[derive(Default)]
struct State {
    queue: VecDeque<Draw>,
    /// Specialized shaders come after the queue, those with the most use
    /// first. Compiling slows a game down a little, so one worker takes them
    /// in turn. The others only help with those that fill the picture often.
    wanted: Vec<Wanted>,
    busy: usize,
    /// Requested pipelines. The value is empty until a worker finishes.
    all: HashMap<Draw, Option<Option<RenderPipeline>>>,
    closed: bool,
}
impl State {
    const URGENT: u64 = 24 * 640 * 528;
    fn next(&mut self) -> Option<(Draw, bool)> {
        if let Some(draw) = self.queue.pop_front() {
            return Some((draw, false));
        }
        let (i, _) = self
            .wanted
            .iter()
            .enumerate()
            .filter(|(_, w)| self.busy == 0 || !w.long && w.pixels >= Self::URGENT)
            .max_by_key(|(_, w)| w.pixels)?;
        self.busy += 1;
        Some((self.wanted.swap_remove(i).draw, true))
    }
}
impl Shared {
    fn compile(&self, Draw { key, shape }: Draw) -> RenderPipeline {
        let special = (shape != 0).then(|| {
            let shape = self.shapes.lock().unwrap()[shape as usize - 1].clone();
            let source = shape::source(SHADER, &shape);
            self.device.create_shader_module(ShaderModuleDescriptor {
                label: Some("GX specialized draw"),
                source: ShaderSource::Wgsl(source.into()),
            })
        });
        let (vertex, fragment, depth, target) = key.descriptor();
        let constants = [("ENLARGED", f64::from(key.0 >> 20 & 1))];
        self.device
            .create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("GX enhanced draw"),
                layout: Some(&self.layout),
                vertex: VertexState {
                    module: &self.module,
                    entry_point: Some(vertex),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(FragmentState {
                    module: special.as_ref().unwrap_or(&self.module),
                    entry_point: Some(fragment),
                    targets: &[Some(target)],
                    compilation_options: PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                }),
                primitive: Default::default(),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
                depth_stencil: Some(depth),
            })
    }
    fn compile_pack(&self) -> ComputePipeline {
        let device = &self.device;
        let source = concat!(
            include_str!("efb_copy.wgsl"),
            "@group(0) @binding(1) var picture:texture_2d<f32>;
            fn stored(at:vec2u)->u32 {
                let c=vec4u(textureLoad(picture,at,0)*255.+vec4f(0.5));
                return c.w<<24u|c.x<<16u|c.y<<8u|c.z;
            }
            fn deep(at:vec2u)->u32 {return 0u;}"
        );
        device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("GX enlarged copy"),
            layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&self.pack_layout)],
                immediate_size: 0,
            })),
            module: &device.create_shader_module(ShaderModuleDescriptor {
                label: Some("GX enlarged copy"),
                source: ShaderSource::Wgsl(source.into()),
            }),
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    }
    fn work(&self) {
        self.pack.get_or_init(|| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.compile_pack())).ok()
        });
        let mut behind = false;
        let mut state = self.state.lock().unwrap();
        loop {
            if state.closed {
                return;
            }
            let Some((draw, special)) = state.next() else {
                state = self.wake.wait(state).unwrap();
                continue;
            };
            drop(state);
            if special && !behind {
                // From now on a game runs next to this thread.
                #[cfg(all(windows, target_arch = "x86_64"))]
                crate::placement::stay_behind();
                behind = true;
            }
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                {
                    metal_cache::compile(self, draw)
                }
                #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
                {
                    self.compile(draw)
                }
            }))
            .ok();
            state = self.state.lock().unwrap();
            state.busy -= usize::from(special);
            state.all.insert(draw, Some(result));
        }
    }
}
pub(super) struct Pipelines {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    game_id: u32,
    shared: Arc<Shared>,
    bindings: BindGroupLayout,
    ready: HashMap<Draw, RenderPipeline>,
    /// Always or never use specialized shaders, without waiting for them.
    #[cfg(test)]
    pub force: Option<bool>,
    /// Native pixels drawn so far by programs without their own shader.
    wanted: HashMap<Draw, u64>,
}
impl Drop for Pipelines {
    fn drop(&mut self) {
        // Workers leave after their current pipeline. Nobody waits for them.
        if let Ok(mut state) = self.shared.state.lock() {
            state.closed = true;
        }
        self.shared.wake.notify_all();
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let _ = metal_cache::save(self);
    }
}
impl Pipelines {
    /// Keys every picture needs before the enhanced target can start: the
    /// native planes, clears and shader blending for the usual depth modes.
    fn essential() -> impl Iterator<Item = Key> {
        let depth = [LEQUAL | WRITE, LEQUAL, ALWAYS | WRITE];
        let compose = [0]
            .into_iter()
            .chain(depth)
            .chain(depth.map(|z| z | TEXTURED));
        [
            EXPAND | RGB | ALPHA | ALWAYS | WRITE,
            WIPE | RGB | ALPHA | ALWAYS | WRITE,
            LEQUAL | WRITE | RGB,
        ]
        .into_iter()
        .chain(compose.map(|z| z | COMPOSE | RGB | ALPHA))
        .map(Key)
        .chain((1..7).map(|keep| Key::wipe(keep << 24)))
    }
    /// Combinations most scenes draw with. Others compile on first use.
    fn common() -> impl Iterator<Item = Key> {
        let blends = [0, factors(4, 5), factors(4, 1), factors(1, 1)];
        [LEQUAL | WRITE, LEQUAL, 0].into_iter().flat_map(move |z| {
            blends
                .into_iter()
                .flat_map(move |b| [RGB, RGB | ALPHA].map(|mask| Key(z | b | mask)))
        })
    }
    /// Shader blending for every other depth mode. The picture doesn't wait
    /// for these, they compile behind the common ones.
    fn rare() -> impl Iterator<Item = Key> {
        [0, TEXTURED].into_iter().flat_map(|t| {
            (0..8).flat_map(move |f| {
                [WRITE, 0].map(|w| Key(t | TEST | f << 1 | w | COMPOSE | RGB | ALPHA))
            })
        })
    }
    pub fn new(
        device: &Device,
        shapes: Known,
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))] cache: (u32, &mut shape::Shapes),
    ) -> Self {
        let source = format!("{SHADER}{}", include_str!("general.wgsl"));
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("GX enhanced draw"),
            source: ShaderSource::Wgsl(source.into()),
        });
        let buffer = |binding| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::VERTEX_FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bindings = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("GX enhanced draw"),
            entries: &[
                buffer(0),
                buffer(1),
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: false },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                buffer(4),
            ],
        });
        let pack_entry = |binding, ty| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let pack_buffer = |ty| BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let pack_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("GX enlarged copy"),
            entries: &[
                pack_entry(0, pack_buffer(BufferBindingType::Uniform)),
                pack_entry(
                    1,
                    BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: false },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                pack_entry(
                    2,
                    pack_buffer(BufferBindingType::Storage { read_only: false }),
                ),
            ],
        });
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bindings)],
            immediate_size: 0,
        });
        let mut state = State::default();
        for key in Self::essential() {
            if state.all.insert(key.into(), None).is_none() {
                state.queue.push_back(key.into());
            }
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let _ = metal_cache::restore(cache.0, cache.1, &mut state);
        for key in Self::common().chain(Self::rare()) {
            if state.all.insert(key.into(), None).is_none() {
                state.queue.push_back(key.into());
            }
        }
        let shared = Arc::new(Shared {
            device: device.clone(),
            module,
            layout,
            pack: OnceLock::new(),
            pack_layout,
            shapes,
            state: Mutex::new(state),
            wake: Condvar::new(),
        });
        let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
        for i in 0..(cores / 4).clamp(1, 4) {
            let shared = Arc::clone(&shared);
            // Without any worker the picture stays native.
            let _ = std::thread::Builder::new()
                .name(format!("GX shaders {i}"))
                .spawn(move || shared.work());
        }
        Self {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            game_id: cache.0,
            shared,
            bindings,
            ready: HashMap::new(),
            #[cfg(test)]
            force: None,
            wanted: HashMap::new(),
        }
    }
    pub fn progress(&self) -> Progress {
        Progress(self.shared.clone())
    }
    /// A finished pipeline. An unknown one moves to the front of the queue.
    fn get(&mut self, key: Key) -> Option<&RenderPipeline> {
        let key = Draw::from(key);
        if !self.ready.contains_key(&key) {
            let mut state = self.shared.state.lock().unwrap();
            match state.all.get(&key) {
                Some(Some(result)) => {
                    let pipeline = result.clone()?;
                    drop(state);
                    self.ready.insert(key, pipeline);
                }
                known => {
                    let known = known.is_some();
                    if known {
                        // A worker may already be busy with it.
                        let Some(i) = state.queue.iter().position(|&k| k == key) else {
                            return None;
                        };
                        if i == 0 {
                            return None;
                        }
                        state.queue.remove(i);
                    } else {
                        state.all.insert(key, None);
                    }
                    state.queue.push_front(key);
                    self.shared.wake.notify_one();
                    return None;
                }
            }
        }
        self.ready.get(&key)
    }
    /// The shader made for a program, once it exists. Programs which fill a
    /// noticeable part of the picture get one behind all other pipelines.
    fn special(&mut self, draw: Draw, pixels: u64) -> Option<RenderPipeline> {
        if draw.shape == 0 {
            return None;
        }
        #[cfg(test)]
        if let Some(on) = self.force {
            return on.then(|| {
                let make = || self.shared.compile(draw);
                self.ready.entry(draw).or_insert_with(make).clone()
            });
        }
        if let Some(p) = self.ready.get(&draw) {
            return Some(p.clone());
        }
        let drawn = self.wanted.entry(draw).or_default();
        let before = *drawn;
        *drawn += pixels;
        if *drawn < Self::NOTICEABLE {
            return None;
        }
        let drawn = *drawn;
        let mut state = self.shared.state.lock().unwrap();
        if before < Self::NOTICEABLE
            && state.all.len() < Self::MOST
            && !state.all.contains_key(&draw)
        {
            let long = shape::is_long(&self.shared.shapes.lock().unwrap()[draw.shape as usize - 1]);
            state.all.insert(draw, None);
            state.wanted.push(Wanted {
                draw,
                long,
                pixels: drawn,
            });
            self.shared.wake.notify_one();
            return None;
        }
        let Some(pipeline) = state.all.get(&draw)?.clone() else {
            if let Some(w) = state.wanted.iter_mut().find(|w| w.draw == draw) {
                w.pixels = drawn;
                if before < State::URGENT && drawn >= State::URGENT {
                    self.shared.wake.notify_one();
                }
            }
            return None;
        };
        let pipeline = pipeline?;
        drop(state);
        self.wanted.remove(&draw);
        self.ready.insert(draw, pipeline.clone());
        Some(pipeline)
    }
    /// One full picture.
    const NOTICEABLE: u64 = 640 * 528;
    const MOST: usize = 2048;
    fn plain(key: Key) -> Key {
        Key(key.0 & !ENLARGED)
    }
    /// The pipeline to draw with now. While a blended one compiles, blend in
    /// the shader instead of waiting.
    fn usable(&mut self, key: Key) -> (Key, RenderPipeline) {
        // The native texture stands in for an enlarged one as well.
        let plain = Self::plain(key);
        for k in [key, plain, key.composed(), key.nearest()] {
            if let Some(p) = self.get(k) {
                return (k, p.clone());
            }
        }
        unreachable!("the essential pipelines are ready")
    }
}

/// Lets the emulator watch the compilation while a submission owns the
/// pipelines.
pub(super) struct Progress(Arc<Shared>);
impl Progress {
    /// Whether the enhanced target can start, or that a shader failed. The
    /// common pipelines come first so that the picture starts complete.
    pub fn start(&self) -> Option<bool> {
        let state = self.0.state.lock().unwrap();
        if Pipelines::essential().any(|key| matches!(state.all[&key.into()], Some(None))) {
            return Some(false);
        }
        Pipelines::essential()
            .chain(Pipelines::common())
            .all(|key| state.all[&key.into()].is_some())
            .then_some(true)
    }
    /// Whether EFB copies can have enlarged versions.
    pub fn can_pack(&self) -> bool {
        matches!(self.0.pack.get(), Some(Some(_)))
    }
}

/// Consecutive triangles with one pipeline state.
struct Run {
    draw: Draw,
    range: Range<u32>,
    /// Native pixels, for the destination copy of a composed run.
    bounds: [u32; 4],
    /// Roughly the native pixels drawn.
    pixels: u64,
}
#[derive(Default)]
pub(super) struct Runs {
    list: Vec<Run>,
    composed: usize,
}
impl Runs {
    /// Most copies of the target one batch may need for exact overlap.
    const COPIES: usize = 32;
    pub fn clear(&mut self) {
        self.list.clear();
        self.composed = 0;
    }
    pub fn push(&mut self, index: u32, draw: Draw, lo: u32, hi: u32) {
        let key = draw.key;
        let [x, y] = [lo & 65535, lo >> 16];
        let [right, bottom] = [hi & 65535, hi >> 16];
        let pixels = u64::from(right.saturating_sub(x) * bottom.saturating_sub(y)) / 2;
        if let Some(run) = self.list.last_mut()
            && run.draw == draw
        {
            let [a, b, c, d] = run.bounds;
            // Each composed run reads the target once. Overlapping triangles
            // must see each other.
            let overlap = x < c && a < right && y < d && b < bottom;
            if key.0 & COMPOSE == 0 || !overlap || self.composed >= Self::COPIES {
                run.range.end = index + 1;
                run.pixels += pixels;
                run.bounds = [a.min(x), b.min(y), c.max(right), d.max(bottom)];
                return;
            }
        }
        self.composed += usize::from(key.0 & COMPOSE != 0);
        self.list.push(Run {
            draw,
            range: index..index + 1,
            bounds: [x, y, right, bottom],
            pixels,
        });
    }
}

pub(super) struct Target {
    pub k: u32,
    pub color: Texture,
    copy: Texture,
    view: TextureView,
    depth: TextureView,
    group: BindGroup,
    params: Buffer,
    pack: BindGroup,
}
/// An enlarged copy for the shader in efb_copy.wgsl.
pub(super) struct Enlarge {
    pub params: [u32; 12],
    pub groups: [u32; 2],
}
impl Target {
    pub fn new(
        device: &Device,
        pipelines: &mut Pipelines,
        k: u32,
        [scene, bin, native, details]: [&Buffer; 4],
        encoder: &mut CommandEncoder,
    ) -> Self {
        let texture = |format, usage| {
            device.create_texture(&TextureDescriptor {
                label: Some("Enhanced EFB"),
                size: Extent3d {
                    width: 640 * k,
                    height: 528 * k,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let color = texture(
            COLOR,
            TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::COPY_SRC
                | TextureUsages::TEXTURE_BINDING,
        );
        let copy = texture(
            COLOR,
            TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        );
        let depth =
            texture(DEPTH, TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default());
        let previous = copy.create_view(&Default::default());
        let group = |source: &Buffer| {
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("GX enhanced draw"),
                layout: &pipelines.bindings,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: source.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: bin.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::TextureView(&previous),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: details.as_entire_binding(),
                    },
                ],
            })
        };
        let seed = group(native);
        let view = color.create_view(&Default::default());
        let params = device.create_buffer(&BufferDescriptor {
            label: Some("GX enlarged copy"),
            size: 48,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pack = device.create_bind_group(&BindGroupDescriptor {
            label: Some("GX enlarged copy"),
            layout: &pipelines.shared.pack_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: details.as_entire_binding(),
                },
            ],
        });
        let target = Self {
            k,
            params,
            pack,
            view,
            group: group(scene),
            color,
            copy,
            depth,
        };
        let (_, expand) = pipelines.usable(Key(EXPAND | RGB | ALPHA | ALWAYS | WRITE));
        let mut pass = target.pass(encoder);
        pass.set_pipeline(&expand);
        pass.set_bind_group(0, &seed, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        target
    }
    fn pass<'a>(&self, encoder: &'a mut CommandEncoder) -> RenderPass<'a> {
        encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("GX enhanced draw"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &self.view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &self.depth,
                depth_ops: Some(Operations {
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        })
    }
    /// Pack part of the picture as a texture. At most one per submission.
    pub fn enlarge(
        &self,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        pipelines: &Pipelines,
        copy: &Enlarge,
    ) {
        let Some(Some(pipeline)) = pipelines.shared.pack.get() else {
            return;
        };
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&copy.params));
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.pack, &[]);
        pass.dispatch_workgroups(copy.groups[0], copy.groups[1], 1);
    }
    /// Copy native rows of the color plane into a display buffer.
    pub fn snapshot(&self, encoder: &mut CommandEncoder, to: &Buffer, y: u32, at: u32, rows: u32) {
        // One row of samples is a multiple of the 256-byte copy alignment.
        let pitch = 640 * 4 * self.k;
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture: &self.color,
                mip_level: 0,
                origin: Origin3d {
                    x: 0,
                    y: y * self.k,
                    z: 0,
                },
                aspect: TextureAspect::All,
            },
            TexelCopyBufferInfo {
                buffer: to,
                layout: TexelCopyBufferLayout {
                    offset: u64::from(at * self.k) * u64::from(pitch),
                    bytes_per_row: Some(pitch),
                    rows_per_image: None,
                },
            },
            Extent3d {
                width: 640 * self.k,
                height: rows * self.k,
                depth_or_array_layers: 1,
            },
        );
    }
    #[cfg(test)]
    pub fn read(&self, encoder: &mut CommandEncoder, to: &Buffer, [x, y]: [u32; 2]) {
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture: &self.color,
                mip_level: 0,
                origin: Origin3d { x, y, z: 0 },
                aspect: TextureAspect::All,
            },
            TexelCopyBufferInfo {
                buffer: to,
                layout: Default::default(),
            },
            Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
    }
    /// Draw a batch behind an optional clear.
    pub fn encode(
        &self,
        encoder: &mut CommandEncoder,
        pipelines: &mut Pipelines,
        clear: Option<[u32; 4]>,
        runs: &Runs,
    ) {
        let k = self.k;
        let mut pass = self.pass(encoder);
        pass.set_bind_group(0, &self.group, &[]);
        if let Some([lo, hi, _, flags]) = clear {
            let key = Key::wipe(flags);
            let [x, y] = [lo & 65535, lo >> 16];
            let [w, h] = [(hi & 65535) - x, (hi >> 16) - y];
            if let Some(pipeline) = pipelines.get(key) {
                pass.set_pipeline(pipeline);
                pass.set_scissor_rect(x * k, y * k, w * k, h * k);
                pass.draw(0..3, 0..1);
                pass.set_scissor_rect(0, 0, 640 * k, 528 * k);
            }
        }
        for run in &runs.list {
            let shape = run.draw.shape;
            if run.draw.key.0 & (TEST | 7 << 1) == TEST {
                // The depth test never passes.
                continue;
            }
            let vertices = run.range.start * 3..run.range.end * 3;
            let (mut key, mut alpha) = (run.draw.key, None);
            if key.0 & ALPHA_PASS != 0 {
                let only = Key(key.0 & (DEPTH_BITS & !WRITE | TEXTURED | ENLARGED) | ALPHA);
                alpha = pipelines
                    .special(Draw { key: only, shape }, run.pixels)
                    .or_else(|| pipelines.get(only).cloned());
                key = if alpha.is_some() {
                    Key(key.0 & !(ALPHA_PASS | ALPHA))
                } else {
                    key.composed()
                };
            }
            let special = match key.specializes() {
                true => pipelines.special(Draw { key, shape }, run.pixels),
                false => None,
            };
            let (key, pipeline) = match special {
                Some(pipeline) => (key, pipeline),
                None => pipelines.usable(key),
            };
            if key.0 & COMPOSE != 0 {
                drop(pass);
                let [x, y, right, bottom] = run.bounds.map(|v| v * k);
                let at = |texture| TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: Origin3d { x, y, z: 0 },
                    aspect: TextureAspect::All,
                };
                encoder.copy_texture_to_texture(
                    at(&self.color),
                    at(&self.copy),
                    Extent3d {
                        width: right - x,
                        height: bottom - y,
                        depth_or_array_layers: 1,
                    },
                );
                pass = self.pass(encoder);
                pass.set_bind_group(0, &self.group, &[]);
            } else if let Some(alpha) = alpha {
                // A sample changes if any triangle passes its depth test. The
                // first one to do so still sees the depth before the run, so
                // the constant can go ahead without depth writes.
                pass.set_pipeline(&alpha);
                pass.draw(vertices.clone(), 1..2);
            }
            pass.set_pipeline(&pipeline);
            pass.draw(vertices, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_depth_mode_falls_back_to_an_essential_pipeline() {
        let essential: Vec<_> = Pipelines::essential().collect();
        for k in 0..1 << 17 {
            if k & TEST == 0 && k & (DEPTH_BITS | TEXTURED) != 0 {
                continue;
            }
            let near = Key(k).nearest();
            assert!(essential.contains(&near), "{k:x}");
            // A draw without a test must not meet one.
            if k & ALWAYS == ALWAYS || k & TEST == 0 {
                assert!(near.0 & TEST == 0 || near.0 & ALWAYS == ALWAYS, "{k:x}");
            }
        }
    }
    #[test]
    fn depth_textures_matter_only_with_a_depth_test() {
        let mut m = [0u32; 8];
        m[7] = 1;
        m[5] = 0x400;
        assert_eq!(Key::of(&m).0 & TEXTURED, 0);
        m[5] = 0x400 | ALWAYS | WRITE;
        assert_eq!(
            Key::of(&m).0 & (TEXTURED | DEPTH_BITS),
            TEXTURED | ALWAYS | WRITE
        );
    }
}
