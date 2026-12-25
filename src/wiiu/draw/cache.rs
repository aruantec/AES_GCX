//! Pipelines ahead of their first draw.
//!
//! Each pair of programs with the state that changes its text is a `Recipe`. The file of
//! a title lists the recipes of earlier sessions and the states of their pipelines. It
//! has no code of the title and nothing else from its memory: a program is known by its
//! size and two checksums. When the title has loaded a program again, it is found in
//! memory, and other threads translate it and build all of its pipelines, so that the
//! first draw finds them. Nothing here changes what is drawn or what the title sees.
//!
//! References: https://www.w3.org/TR/webgpu/ for the rules of the host, and
//! `include/gx2/shaders.h` of https://github.com/devkitPro/wut (v1.9.2), which places
//! programs at multiples of 256 bytes.
use super::{
    HashMap, Time, blit,
    shaders::{Bound, PipelineKey, brief, build, filters, layout_code, shader, texture_layout},
    stream::Unit,
    timed,
    worker::Pipe,
};
use crate::wiiu::{
    Memory, latte,
    marks::digest,
    translate as tr,
    vertex::{Host, Shape},
};
use bincode::Options;
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    },
};
use wgpu as w;

/// Changes with the layout of the file.
const MAGIC: &[u8; 8] = b"GCXUPC\x03\0";
const FILE_LIMIT: u64 = 16 << 20;
const RECIPES: usize = 8192;
const STATES: usize = 256;
/// Sessions after which something unused is left out.
const SESSIONS: u32 = 40;
/// Alignment of programs, and their first bytes that a search compares.
const ALIGN: usize = 256;
const HEAD: usize = 16;
/// Pages that a call of `seek` looks at if everything may have changed.
const STEP: usize = 2048;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

type Job = Box<dyn FnOnce() + Send>;

#[derive(Default)]
struct Queues {
    urgent: VecDeque<Job>,
    ahead: VecDeque<Job>,
    /// Threads with work from the second list.
    busy: usize,
    closed: bool,
}

/// Threads that build modules and pipelines. What a draw waits for goes first.
pub(super) struct Pool {
    queues: Mutex<Queues>,
    signal: Condvar,
}
impl Pool {
    pub fn new() -> Arc<Self> {
        let pool = Arc::new(Self {
            queues: Default::default(),
            signal: Condvar::new(),
        });
        // The title, the graphics and the host have work at the same time.
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        let threads = cores.saturating_sub(3).clamp(2, 12);
        let most = (cores / 2).clamp(1, threads - 1);
        for i in 0..threads {
            let pool = pool.clone();
            let _ = std::thread::Builder::new()
                .name(format!("Wii U shaders {i}"))
                .spawn(move || pool.run(most));
        }
        pool
    }
    fn run(&self, most: usize) {
        let mut queues = lock(&self.queues);
        loop {
            if queues.closed {
                return;
            }
            let urgent = queues.urgent.pop_front();
            let ahead = urgent.is_none() && queues.busy < most;
            let job = match ahead {
                true => queues.ahead.pop_front(),
                false => urgent,
            };
            let Some(job) = job else {
                queues = self.signal.wait(queues).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            queues.busy += usize::from(ahead);
            drop(queues);
            // Whoever waits for the result learns of a failure when the job goes away.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
            queues = lock(&self.queues);
            queues.busy -= usize::from(ahead);
        }
    }
    pub fn urgent(&self, job: impl FnOnce() + Send + 'static) {
        self.add(Box::new(job), |q| &mut q.urgent);
    }
    pub fn ahead(&self, job: impl FnOnce() + Send + 'static) {
        self.add(Box::new(job), |q| &mut q.ahead);
    }
    fn add(&self, job: Job, list: impl Fn(&mut Queues) -> &mut VecDeque<Job>) {
        let mut queues = lock(&self.queues);
        if !queues.closed {
            list(&mut queues).push_back(job);
            self.signal.notify_one();
        }
    }
    pub fn close(&self) {
        let mut queues = lock(&self.queues);
        queues.closed = true;
        let old = (
            std::mem::take(&mut queues.urgent),
            std::mem::take(&mut queues.ahead),
        );
        drop(queues);
        drop(old);
        self.signal.notify_all();
    }
}

/// The identity of a program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) struct Code {
    size: u32,
    head: u64,
    sum: u64,
}
impl Code {
    pub fn new(program: &[u8]) -> Self {
        Self {
            size: program.len() as u32,
            head: program.get(..HEAD).map_or(0, Self::head),
            sum: digest(program, 0x5e1f),
        }
    }
    fn head(start: &[u8]) -> u64 {
        let v = u128::from_le_bytes(start[..HEAD].try_into().unwrap());
        (v as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (v >> 64) as u64
    }
}

/// Vertex buffers with the same rate: instances for each element or 0, bytes of an
/// element and for each attribute its format, offset and location.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) struct Rate {
    pub divisor: u32,
    pub size: u32,
    pub attributes: Vec<(Host, u32, u32)>,
}

/// Everything that changes the program of the host.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) struct Recipe {
    /// Of both stages. The size is 0 for no fragment program.
    pub codes: [Code; 2],
    pub setup: tr::Setup,
    /// Textures that can be filtered, by stage and place in the setup.
    pub filterable: [u32; 2],
    pub rates: Vec<Rate>,
    /// A vertex program for its stream output alone.
    pub stream: bool,
}
impl Recipe {
    /// Whether the numbers are in the ranges that the renderer produces.
    fn valid(&self) -> bool {
        let s = &self.setup;
        let units = |list: &[(u32, i32)]| list.len() <= 32 && list.iter().all(|l| l.0 < 32);
        let registers = [
            s.position,
            s.front_face.map(|f| f.gpr | f.component >> 2 << 8),
        ];
        self.codes[0].size != 0
            && self.codes.iter().all(|c| c.size <= 1 << 20)
            && s.attributes.len() <= 32
            && s.attributes.iter().all(|a| a.location < 32 && a.gpr < 128)
            && s.inputs.len() <= 32
            && s.inputs
                .iter()
                .all(|i| i.gpr < 128 && i.default < 4 && i.parameter.is_none_or(|p| p < 64))
            && registers.iter().flatten().all(|gpr| *gpr < 128)
            && s.registers.iter().all(|n| *n <= 255)
            && s.textures.iter().all(|list| {
                let fits = |t: &tr::Texture| t.unit < 32 && t.swizzle.iter().all(|c| *c < 6);
                list.len() <= 32 && list.iter().all(fits)
            })
            && s.comparisons.iter().all(|l| l.is_empty())
            && s.lod_bias.iter().all(|l| units(l))
            && self.rates.len() <= 32
            && self.rates.iter().all(|r| {
                r.size <= 2048
                    && r.attributes.len() <= 32
                    && r.attributes.iter().all(|a| a.1 < 2048 && a.2 < 32)
            })
    }
    fn bound(&self, stage: usize) -> Vec<Bound> {
        let list = self.setup.textures[stage].iter().enumerate();
        list.map(|(i, &texture)| Bound {
            texture,
            filterable: self.filterable[stage] >> (i & 31) & 1 != 0,
        })
        .collect()
    }
}

type Layouts = std::collections::HashMap<Vec<(u32, u32)>, (u64, w::BindGroupLayout)>;

/// What the threads need to make something.
pub(super) struct Maker {
    pub device: w::Device,
    pub uniforms: w::BindGroupLayout,
    pub line: bool,
    pub clip: bool,
    layouts: Mutex<Layouts>,
    ids: AtomicU64,
}
impl Maker {
    pub fn new(device: &w::Device, uniforms: w::BindGroupLayout, line: bool, clip: bool) -> Self {
        Self {
            device: device.clone(),
            uniforms,
            line,
            clip,
            layouts: Default::default(),
            ids: AtomicU64::new(1),
        }
    }
    fn id(&self) -> u64 {
        self.ids.fetch_add(1, Relaxed)
    }
}

/// A translated recipe.
pub(super) struct Made {
    pub id: u64,
    pub info: Arc<tr::Program>,
    /// Layouts of the groups 1 and 2 with their numbers.
    pub layouts: [Option<(u64, w::BindGroupLayout)>; 2],
    pub layout: w::PipelineLayout,
    text: Mutex<String>,
    module: OnceLock<w::ShaderModule>,
}
impl Made {
    pub fn module(&self, device: &w::Device) -> &w::ShaderModule {
        self.module.get_or_init(|| {
            let text = std::mem::take(&mut *lock(&self.text));
            timed(Time::Module, || shader(device, text))
        })
    }
}

fn make(maker: &Maker, recipe: &Recipe, shaders: [&latte::Shader; 2]) -> Result<Arc<Made>, String> {
    let info = tr::translate(shaders[0], shaders[1], &recipe.setup)?;
    complete(maker, recipe, info, shaders)
}

/// The layouts for a program.
fn complete(
    maker: &Maker,
    recipe: &Recipe,
    mut info: tr::Program,
    [vertex, fragment]: [&latte::Shader; 2],
) -> Result<Arc<Made>, String> {
    let mut layouts = [None, None];
    for (i, layout) in layouts.iter_mut().enumerate() {
        let group = i as u32 + 1;
        // Group 1 is that of the fragments.
        let stage = 1 - i;
        let uses = tr::texture_uses([vertex, fragment][stage]);
        let textures = recipe.bound(stage);
        let entries: Vec<_> = info
            .bindings
            .iter()
            .filter(|b| b.group() == group)
            .map(|b| {
                let ty = match b.kind {
                    tr::BindingKind::Texture => {
                        let bound = textures.iter().find(|t| t.texture.unit == b.unit);
                        texture_layout(bound.ok_or("binding without a texture")?)
                    }
                    tr::BindingKind::Comparison => {
                        w::BindingType::Sampler(w::SamplerBindingType::Comparison)
                    }
                    tr::BindingKind::Sampler => {
                        let plain = !filters(&uses, b.unit, &textures);
                        w::BindingType::Sampler(if plain {
                            w::SamplerBindingType::NonFiltering
                        } else {
                            w::SamplerBindingType::Filtering
                        })
                    }
                };
                Ok(w::BindGroupLayoutEntry {
                    binding: b.binding(),
                    visibility: if b.fragment {
                        w::ShaderStages::FRAGMENT
                    } else {
                        w::ShaderStages::VERTEX
                    },
                    ty,
                    count: None,
                })
            })
            .collect::<Result<_, &str>>()?;
        if entries.is_empty() {
            continue;
        }
        let key: Vec<_> = entries
            .iter()
            .map(|e| (e.binding << 1 | group & 1, layout_code(&e.ty)))
            .collect();
        let mut known = lock(&maker.layouts);
        let new = || {
            let new = maker
                .device
                .create_bind_group_layout(&w::BindGroupLayoutDescriptor {
                    label: Some("Wii U textures"),
                    entries: &entries,
                });
            (maker.id(), new)
        };
        *layout = Some(known.entry(key).or_insert_with(new).clone());
    }
    let groups = [
        Some(&maker.uniforms),
        layouts[0].as_ref().map(|l| &l.1),
        layouts[1].as_ref().map(|l| &l.1),
    ];
    let layout = maker
        .device
        .create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("Wii U program"),
            bind_group_layouts: &groups,
            immediate_size: 0,
        });
    // The text is only needed for the module.
    let text = std::mem::take(&mut info.wgsl);
    Ok(Arc::new(Made {
        id: maker.id(),
        info: Arc::new(info),
        layouts,
        layout,
        text: Mutex::new(text),
        module: OnceLock::new(),
    }))
}

/// A pipeline and whether a thread works on it.
#[derive(Default)]
struct Build {
    pipe: Pipe,
    taken: AtomicBool,
}
/// Nobody waits forever for a pipeline whose thread failed.
pub(super) struct Promise(pub Pipe);
impl Drop for Promise {
    fn drop(&mut self) {
        let _ = self.0.set(None);
    }
}

pub(super) struct Entry {
    pub recipe: Recipe,
    made: OnceLock<Result<Arc<Made>, String>>,
    unit: OnceLock<Result<Arc<Unit>, String>>,
    /// By key without the number of the program.
    pipes: Mutex<std::collections::HashMap<PipelineKey, Arc<Build>>>,
    /// Sessions without use.
    age: Mutex<u32>,
}
impl Entry {
    fn new(recipe: Recipe) -> Arc<Self> {
        Arc::new(Self {
            recipe,
            made: OnceLock::new(),
            unit: OnceLock::new(),
            pipes: Default::default(),
            age: Default::default(),
        })
    }
    /// An entry for a program that the file does not have, as a recipe cannot describe it.
    pub fn lone(
        maker: &Maker,
        recipe: Recipe,
        info: tr::Program,
        shaders: [&latte::Shader; 2],
    ) -> Result<(Arc<Self>, Arc<Made>), String> {
        let made = complete(maker, &recipe, info, shaders)?;
        let entry = Self::new(recipe);
        let _ = entry.made.set(Ok(made.clone()));
        Ok((entry, made))
    }
    fn works(&self) -> bool {
        !matches!(self.made.get(), Some(Err(_))) && !matches!(self.unit.get(), Some(Err(_)))
    }
    /// The translated programs, which another thread may have by now.
    pub fn made<'a>(
        &self,
        maker: &Maker,
        shaders: impl FnOnce() -> Result<[&'a latte::Shader; 2], String>,
    ) -> Result<Arc<Made>, String> {
        let new = || make(maker, &self.recipe, shaders()?);
        self.made
            .get_or_init(|| timed(Time::Translate, new))
            .clone()
    }
    /// The same for a recipe with stream output.
    pub fn unit(&self, maker: &Maker, shader: &latte::Shader) -> Result<Arc<Unit>, String> {
        let new = || Unit::new(&maker.device, shader, &self.recipe.setup).map(Arc::new);
        self.unit
            .get_or_init(|| timed(Time::Translate, new))
            .clone()
    }
    /// Builds a pipeline unless that happened before. Runs on any thread.
    fn finish(&self, maker: &Maker, made: &Made, key: &PipelineKey, state: &Build) {
        if state.taken.swap(true, Relaxed) {
            return;
        }
        let promise = Promise(state.pipe.clone());
        let device = &maker.device;
        let module = made.module(device);
        // The compiler of the host may fail, too.
        let scopes = [w::ErrorFilter::Internal, w::ErrorFilter::Validation]
            .map(|filter| device.push_error_scope(filter));
        let new = timed(Time::Pipeline, || {
            build(
                device,
                key,
                &self.recipe.rates,
                &made.layout,
                module,
                maker.line,
                maker.clip,
            )
        });
        let [internal, validation] = scopes;
        let errors = [validation, internal].map(|scope| pollster::block_on(scope.pop()));
        let error = errors.into_iter().flatten().next();
        if let Some(e) = &error {
            eprintln!("Wii U graphics, pipeline: {}", brief(&e.to_string()));
        }
        let _ = promise.0.set(error.is_none().then_some(new));
    }
}

/// The formats of targets and their numbers in the file.
fn formats() -> impl Iterator<Item = w::TextureFormat> {
    use w::TextureFormat as T;
    [
        T::R8Unorm,
        T::R8Snorm,
        T::R8Uint,
        T::R8Sint,
        T::Rg8Unorm,
        T::Rg8Snorm,
        T::Rg8Uint,
        T::Rg8Sint,
        T::Rgba8Unorm,
        T::Rgba8UnormSrgb,
        T::Rgba8Snorm,
        T::Rgba8Uint,
        T::Rgba8Sint,
        T::R16Unorm,
        T::R16Snorm,
        T::R16Uint,
        T::R16Sint,
        T::R16Float,
        T::Rg16Unorm,
        T::Rg16Snorm,
        T::Rg16Uint,
        T::Rg16Sint,
        T::Rg16Float,
        T::Rgba16Unorm,
        T::Rgba16Snorm,
        T::Rgba16Uint,
        T::Rgba16Sint,
        T::Rgba16Float,
        T::R32Uint,
        T::R32Sint,
        T::R32Float,
        T::Rg32Uint,
        T::Rg32Sint,
        T::Rg32Float,
        T::Rgba32Uint,
        T::Rgba32Sint,
        T::Rgba32Float,
        T::Rgb10a2Unorm,
        T::Rgb10a2Uint,
        T::Rg11b10Ufloat,
        T::Depth16Unorm,
        T::Depth24PlusStencil8,
        T::Depth32Float,
        T::Depth32FloatStencil8,
    ]
    .into_iter()
}
fn number(format: Option<w::TextureFormat>) -> Option<u8> {
    let Some(format) = format else { return Some(0) };
    formats().position(|f| f == format).map(|i| i as u8 + 1)
}
fn format(number: u8) -> Option<Option<w::TextureFormat>> {
    match number {
        0 => Some(None),
        n => formats().nth(usize::from(n) - 1).map(Some),
    }
}

/// `PipelineKey` in the file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Pipeline {
    colors: [u8; 8],
    depth: u8,
    samples: u32,
    shape: Shape,
    blend: [u32; 8],
    mask: u32,
    depth_control: u32,
    stencil: u32,
    polygon: u32,
    offset: [u32; 3],
    clip: bool,
    coverage: bool,
    sample_mask: u32,
    points: bool,
    rectangles: bool,
}
impl Pipeline {
    fn new(k: &PipelineKey) -> Option<Self> {
        let mut colors = [0; 8];
        for (to, from) in colors.iter_mut().zip(k.colors) {
            *to = number(from)?;
        }
        Some(Self {
            colors,
            depth: number(k.depth)?,
            samples: k.samples,
            shape: k.shape,
            blend: k.blend,
            mask: k.mask,
            depth_control: k.depth_control,
            stencil: k.stencil,
            polygon: k.polygon,
            offset: k.offset,
            clip: k.clip,
            coverage: k.coverage,
            sample_mask: k.sample_mask,
            points: k.points,
            rectangles: k.rectangles,
        })
    }
    fn key(&self) -> Option<PipelineKey> {
        let mut colors = [None; 8];
        for (to, from) in colors.iter_mut().zip(self.colors) {
            *to = format(from)?;
        }
        matches!(self.samples, 1 | 4).then_some(PipelineKey {
            program: 0,
            colors,
            depth: format(self.depth)?,
            samples: self.samples,
            shape: self.shape,
            blend: self.blend,
            mask: self.mask,
            depth_control: self.depth_control,
            stencil: self.stencil,
            polygon: self.polygon,
            offset: self.offset,
            clip: self.clip,
            coverage: self.coverage,
            sample_mask: self.sample_mask,
            points: self.points,
            rectangles: self.rectangles,
        })
    }
}

#[derive(Default, Serialize, Deserialize)]
struct File {
    /// Programs and where they were last.
    places: Vec<(Code, u32)>,
    recipes: Vec<(Recipe, u32, Vec<Pipeline>)>,
    /// Formats and samples of source and target of copies.
    copies: Vec<([u8; 2], [u32; 2])>,
}

/// Tells apart devices, versions of the core and layouts of the structures.
fn stamp(device: &w::Device) -> u64 {
    let text = format!(
        "{} {:?} {:?} {:?}",
        env!("CARGO_PKG_VERSION"),
        device.features(),
        device.limits().max_vertex_attributes,
        tr::Setup::default(),
    );
    digest(text.as_bytes(), 0)
}

fn read(path: &Path, stamp: u64) -> Option<File> {
    use std::io::Read;
    let file = std::fs::File::open(path).ok()?;
    let mut data = Vec::new();
    file.take(FILE_LIMIT + 1).read_to_end(&mut data).ok()?;
    let (body, check) = data
        .split_last_chunk::<4>()
        .filter(|(b, _)| b.len() >= 16)?;
    if data.len() as u64 > FILE_LIMIT
        || &body[..8] != MAGIC
        || body[8..16] != stamp.to_le_bytes()
        || crc32fast::hash(body).to_le_bytes() != *check
    {
        return None;
    }
    let mut file: File = bincode::DefaultOptions::new()
        .with_limit(FILE_LIMIT)
        .deserialize(&body[16..])
        .ok()?;
    file.recipes.truncate(RECIPES);
    file.recipes.retain(|r| r.0.valid());
    Some(file)
}

fn write(path: &Path, stamp: u64, file: &File) -> Result<(), String> {
    let mut data = MAGIC.to_vec();
    data.extend(stamp.to_le_bytes());
    bincode::DefaultOptions::new()
        .with_limit(FILE_LIMIT)
        .serialize_into(&mut data, file)
        .map_err(|e| e.to_string())?;
    data.extend(crc32fast::hash(&data).to_le_bytes());
    // Another process or a crash never sees half a file.
    let part = path.with_extension(format!("{}.part", std::process::id()));
    let done = std::fs::create_dir_all(path.parent().unwrap_or(Path::new(".")))
        .and_then(|_| std::fs::write(&part, &data))
        .and_then(|_| std::fs::rename(&part, path));
    if done.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    done.map_err(|e| e.to_string())
}

/// A program of an earlier session.
#[derive(Default)]
struct Known {
    /// Its last place in memory.
    at: u32,
    data: Option<Arc<[u8]>>,
    /// The file has recipes for it, and it was not found yet.
    wanted: bool,
    entries: Vec<Arc<Entry>>,
}

/// All recipes of the title.
#[derive(Default)]
pub(super) struct Library {
    entries: std::collections::HashMap<Recipe, Arc<Entry>>,
    known: HashMap<Code, Known>,
    /// Programs that were not found yet, by their start.
    missing: HashMap<u64, Vec<Code>>,
    waiting: usize,
    /// The mark up to which memory was searched, and a place in it.
    seen: u32,
    next: Option<usize>,
    file: Option<(PathBuf, u64)>,
    copies: Vec<blit::Key>,
    changed: bool,
    /// Numbers of the last list and of the last one that a thread has written.
    lists: u64,
    written: Arc<Mutex<u64>>,
}

impl Library {
    /// Starts with what the file of a title has. Returns the copies that it lists.
    pub fn open(&mut self, maker: &Maker, path: PathBuf) -> Vec<blit::Key> {
        let stamp = stamp(&maker.device);
        let old = read(&path, stamp).unwrap_or_default();
        self.file = Some((path, stamp));
        for (recipe, age, pipelines) in old.recipes {
            let entry = self.entry(recipe);
            *lock(&entry.age) = age.saturating_add(1);
            let keys = pipelines.iter().take(STATES).filter_map(Pipeline::key);
            let mut pipes = lock(&entry.pipes);
            for key in keys {
                pipes.entry(key).or_default();
            }
            drop(pipes);
            for code in entry.recipe.codes.iter().filter(|c| c.size != 0) {
                let known = self.known.entry(*code).or_default();
                if !known.wanted && known.data.is_none() {
                    known.wanted = true;
                    self.waiting += 1;
                    if code.size as usize >= HEAD {
                        self.missing.entry(code.head).or_default().push(*code);
                    }
                }
                if !known.entries.iter().any(|e| Arc::ptr_eq(e, &entry)) {
                    known.entries.push(entry.clone());
                }
            }
        }
        for (code, at) in old.places {
            if let Some(known) = self.known.get_mut(&code) {
                known.at = at;
            }
        }
        self.changed = false;
        let copies = old.copies.iter().take(STATES);
        copies
            .filter_map(|&([from, to], [samples, target_samples])| {
                let key = blit::Key {
                    from: format(from)??,
                    to: format(to)??,
                    samples,
                    target_samples,
                    average: 1,
                    opaque: false,
                };
                let valid = [samples, target_samples].iter().all(|n| matches!(n, 1 | 4));
                (valid && blit::possible(key.from, key.to)).then_some(key)
            })
            .collect()
    }
    /// Notes a copy that the renderer makes.
    pub fn copied(&mut self, key: blit::Key) {
        self.copies.push(key);
        self.changed = true;
    }
    pub fn entry(&mut self, recipe: Recipe) -> Arc<Entry> {
        if let Some(old) = self.entries.get(&recipe) {
            return old.clone();
        }
        let new = Entry::new(recipe.clone());
        self.entries.insert(recipe, new.clone());
        self.changed = true;
        new
    }
    /// Notes that the title uses an entry.
    pub fn used(&mut self, entry: &Entry) {
        let old = std::mem::take(&mut *lock(&entry.age));
        self.changed |= old > SESSIONS / 2;
    }
    /// Notes the place of a program that the title uses.
    pub fn placed(
        &mut self,
        code: Code,
        at: u32,
        m: &Memory,
        pool: &Arc<Pool>,
        maker: &Arc<Maker>,
    ) {
        if self.file.is_some() {
            self.known.entry(code).or_default().at = at;
            self.found(code, at, m, pool, maker);
        }
    }
    /// The pipeline for a state. It may not be ready yet.
    pub fn pipe(
        &mut self,
        pool: &Pool,
        maker: &Arc<Maker>,
        entry: &Arc<Entry>,
        made: &Arc<Made>,
        key: PipelineKey,
    ) -> Pipe {
        let key = PipelineKey { program: 0, ..key };
        let build = match lock(&entry.pipes).entry(key) {
            std::collections::hash_map::Entry::Occupied(old) => old.get().clone(),
            std::collections::hash_map::Entry::Vacant(new) => {
                self.changed = true;
                new.insert(Default::default()).clone()
            }
        };
        if !build.taken.load(Relaxed) {
            let (maker, entry, made) = (maker.clone(), entry.clone(), made.clone());
            let build = build.clone();
            pool.urgent(move || entry.finish(&maker, &made, &key, &build));
        }
        build.pipe.clone()
    }
    /// The memory has other contents.
    pub fn restart(&mut self) {
        self.seen = 0;
        self.next = None;
    }

    /// Looks for known programs in the memory that has changed since the last call and
    /// prepares what they are needed for.
    pub fn seek(&mut self, m: &Memory, pool: &Arc<Pool>, maker: &Arc<Maker>) {
        if self.waiting == 0 {
            return;
        }
        let seen = std::mem::replace(&mut self.seen, m.marks.now());
        let mut found = Vec::new();
        // Most programs come back to the same place.
        for (code, known) in &self.known {
            if known.wanted
                && known.at != 0
                && let Some(start) = m.peek(known.at, HEAD)
                && Code::head(start) == code.head
                && let Some(data) = m.peek(known.at, code.size as usize)
                && Code::new(data) == *code
            {
                found.push((*code, known.at));
            }
        }
        let missing = &self.missing;
        let mut look = |page: usize| {
            let at = (page << 12) as u32;
            let Some(data) = m.peek(at, 1 << 12) else {
                return;
            };
            for (i, block) in data.chunks_exact(ALIGN).enumerate() {
                let Some(codes) = missing.get(&Code::head(block)) else {
                    continue;
                };
                let at = at + (i * ALIGN) as u32;
                for code in codes {
                    let data = m.peek(at, code.size as usize);
                    if data.is_some_and(|d| Code::new(d) == *code) {
                        found.push((*code, at));
                    }
                }
            }
        };
        let everything = m.marks.pages(seen, &mut look);
        if everything {
            self.next.get_or_insert(0);
        }
        if let Some(mut page) = self.next {
            let mut left = STEP;
            while page < 1 << 20 && left != 0 {
                if m.peek((page << 12) as u32, 1).is_none() {
                    page = (page + 1).next_multiple_of(256);
                    continue;
                }
                look(page);
                page += 1;
                left -= 1;
            }
            self.next = (page < 1 << 20).then_some(page);
        }
        for (code, at) in found {
            self.found(code, at, m, pool, maker);
        }
    }
    fn found(&mut self, code: Code, at: u32, m: &Memory, pool: &Arc<Pool>, maker: &Arc<Maker>) {
        let Some(known) = self.known.get_mut(&code).filter(|k| k.wanted) else {
            return;
        };
        let Some(data) = m.peek(at, code.size as usize) else {
            return;
        };
        known.at = at;
        known.data = Some(data.into());
        known.wanted = false;
        self.waiting -= 1;
        if let Some(list) = self.missing.get_mut(&code.head) {
            list.retain(|c| *c != code);
            if list.is_empty() {
                self.missing.remove(&code.head);
            }
        }
        for entry in &self.known[&code].entries {
            let program = |code: &Code| match code.size {
                0 => Some(Arc::from([])),
                _ => self.known.get(code)?.data.clone(),
            };
            let [Some(vertex), Some(fragment)] = entry.recipe.codes.each_ref().map(program) else {
                continue;
            };
            let (entry, maker, next) = (entry.clone(), maker.clone(), pool.clone());
            pool.ahead(move || entry.prepare(&maker, [&vertex, &fragment], &next));
        }
    }
    #[cfg(test)]
    pub fn prepared(&self) -> [usize; 2] {
        let ready = |e: &Arc<Entry>| {
            let pipes = lock(&e.pipes);
            let pipes = pipes
                .values()
                .filter(|b| matches!(b.pipe.get(), Some(Some(_))));
            let unit = matches!(e.unit.get(), Some(Ok(u)) if u.ready());
            pipes.count() + usize::from(unit)
        };
        [self.waiting, self.entries.values().map(ready).sum()]
    }
    pub fn changed(&self) -> bool {
        self.changed && self.file.is_some()
    }
    /// The work to bring the file up to date. At the end of the session that includes
    /// what other threads have not done yet.
    pub fn save(&mut self, end: bool) -> Option<impl FnOnce() + Send + 'static> {
        if !self.changed() && !(end && *lock(&self.written) != self.lists) {
            return None;
        }
        let (path, stamp) = self.file.clone()?;
        self.changed = false;
        self.lists += 1;
        let (turn, written) = (self.lists, self.written.clone());
        let mut recipes: Vec<_> = self
            .entries
            .values()
            // Those that cannot be translated are not worth a place.
            .filter(|e| e.recipe.valid() && e.works())
            .map(|e| (*lock(&e.age), e.clone()))
            .filter(|(age, _)| *age <= SESSIONS)
            .collect();
        recipes.sort_by_key(|e| e.0);
        recipes.truncate(RECIPES);
        // A title waits for the few of its screens with its first picture.
        let copies = self.copies.iter().filter(|k| !k.opaque).filter_map(|k| {
            let formats = [number(Some(k.from))?, number(Some(k.to))?];
            Some((formats, [k.samples, k.target_samples]))
        });
        let copies = copies.collect();
        let places = self.known.iter().map(|(code, k)| (*code, k.at)).collect();
        Some(move || {
            // One at a time, and never an old list over a new one.
            let mut written = lock(&written);
            if *written > turn {
                return;
            }
            *written = turn;
            let recipes = recipes.into_iter().map(|(age, e)| {
                let pipes = lock(&e.pipes);
                let states = pipes.keys().filter_map(Pipeline::new).take(STATES);
                (e.recipe.clone(), age, states.collect())
            });
            let recipes = recipes.collect();
            let file = File {
                places,
                recipes,
                copies,
            };
            if let Err(e) = write(&path, stamp, &file) {
                eprintln!("Wii U graphics, list of pipelines: {e}");
            }
        })
    }
}

impl Entry {
    /// Makes everything the title needed with these programs before.
    fn prepare(self: &Arc<Self>, maker: &Arc<Maker>, programs: [&[u8]; 2], pool: &Pool) {
        let shaders = programs.map(|p| match p {
            [] => Ok(super::shaders::nothing()),
            _ => latte::decode(p, true),
        });
        let [Ok(vertex), Ok(fragment)] = &shaders else {
            return;
        };
        if self.recipe.stream {
            if let Ok(unit) = self.unit(maker, vertex) {
                unit.finish(&maker.device);
            }
            return;
        }
        let Ok(made) = self.made(maker, || Ok([vertex, fragment])) else {
            return;
        };
        let all: Vec<_> = lock(&self.pipes)
            .iter()
            .map(|(key, build)| (*key, build.clone()))
            .collect();
        for (key, build) in all {
            let (entry, maker, made) = (self.clone(), maker.clone(), made.clone());
            pool.ahead(move || entry.finish(&maker, &made, &key, &build));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(colors: w::TextureFormat) -> PipelineKey {
        let mut key = PipelineKey {
            program: 0,
            colors: [None; 8],
            depth: Some(w::TextureFormat::Depth32Float),
            samples: 4,
            shape: Shape::Triangles,
            blend: [1, 2, 3, 4, 5, 6, 7, 8],
            mask: 0xf0f,
            depth_control: 7,
            stencil: 8,
            polygon: 9,
            offset: [10, 11, 12],
            clip: true,
            coverage: false,
            sample_mask: 0xffff,
            points: true,
            rectangles: false,
        };
        key.colors[2] = Some(colors);
        key
    }
    fn recipe(program: &[u8]) -> Recipe {
        let texture = tr::Texture {
            unit: 3,
            dimension: tr::Dimension::Cube,
            kind: tr::TextureKind::Depth,
            swizzle: [0, 1, 2, 5],
        };
        Recipe {
            codes: [Code::new(program), Code::default()],
            setup: tr::Setup {
                position: Some(4),
                textures: [vec![texture], vec![]],
                lod_bias: [vec![(2, -5)], vec![]],
                ..Default::default()
            },
            filterable: [1, 0],
            rates: vec![Rate {
                divisor: 0,
                size: 16,
                attributes: vec![(Host::Float(4), 0, 1)],
            }],
            stream: false,
        }
    }

    #[test]
    fn states_survive_the_file() {
        for f in formats() {
            let key = state(f);
            assert_eq!(Pipeline::new(&key).and_then(|p| p.key()), Some(key));
        }
        assert!(Pipeline::new(&state(w::TextureFormat::Stencil8)).is_none());
        let good = Pipeline::new(&state(w::TextureFormat::R8Unorm)).unwrap();
        let bad = [
            Pipeline {
                samples: 3,
                ..good.clone()
            },
            Pipeline { depth: 99, ..good },
        ];
        assert!(bad.iter().all(|p| p.key().is_none()));
    }

    #[test]
    fn damaged_files_count_as_empty() {
        let dir = std::env::temp_dir().join(format!("gcxu-cache-{}", std::process::id()));
        let path = dir.join("new/list");
        let program = [5; 300];
        let mut wrong = recipe(&program);
        wrong.rates[0].attributes[0].2 = 40;
        let key = Pipeline::new(&state(w::TextureFormat::Rgba8Unorm)).unwrap();
        let file = File {
            places: vec![(Code::new(&program), 0x1000)],
            recipes: vec![(recipe(&program), 3, vec![key.clone()]), (wrong, 0, vec![])],
            copies: vec![([1, 2], [1, 4])],
        };
        write(&path, 77, &file).unwrap();
        assert_eq!(std::fs::read_dir(dir.join("new")).unwrap().count(), 1);
        let back = read(&path, 77).unwrap();
        assert_eq!(back.places, file.places);
        // The impossible one is gone.
        assert_eq!(back.recipes, [(recipe(&program), 3, vec![key])]);
        assert_eq!(back.copies, file.copies);

        assert!(read(&path, 78).is_none());
        assert!(read(&dir, 77).is_none() && read(&dir.join("none"), 77).is_none());
        let good = std::fs::read(&path).unwrap();
        for at in (0..good.len()).step_by(7) {
            let mut bad = good.clone();
            bad[at] ^= 0x10;
            std::fs::write(&path, bad).unwrap();
            assert!(read(&path, 77).is_none(), "{at}");
        }
        for len in [0, 3, 15, 20, good.len() - 1] {
            std::fs::write(&path, &good[..len]).unwrap();
            assert!(read(&path, 77).is_none(), "{len}");
        }
        // Lengths that lie do not take memory.
        let mut bad = good[..16].to_vec();
        bad.extend([0xff; 64]);
        bad.extend(crc32fast::hash(&bad).to_le_bytes());
        std::fs::write(&path, bad).unwrap();
        assert!(read(&path, 77).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn errors_do_not_quote_the_program() {
        let text = "Validation Error\n\nCaused by:\n  In Device::create_shader_module\n\
            error: Function 'vertex' is invalid\n  \u{250c}\u{2500} wgsl:3:5\n  \u{2502}\n\
            3 \u{2502} let secret = 1;\n  \u{2502}     ^^^^^^ naga::Expression\n  = note: a type\n";
        assert_eq!(
            brief(text),
            "Validation Error\n\nCaused by:\n  In Device::create_shader_module\n\
            error: Function 'vertex' is invalid\n  = note: a type"
        );
        let text = "Internal Error\na.hlsl:7:3: error: unknown type\n  secret x = 1;\n  ^\n  more;\n\
            a.hlsl:9:3: warning: unused\n  secret y;";
        assert_eq!(
            brief(text),
            "Internal Error\na.hlsl:7:3: error: unknown type\na.hlsl:9:3: warning: unused"
        );
    }

    #[test]
    fn the_last_list_stays() {
        let dir = std::env::temp_dir().join(format!("gcxu-lists-{}", std::process::id()));
        let path = dir.join("list");
        let mut library = Library {
            file: Some((path.clone(), 7)),
            ..Default::default()
        };
        assert!(library.save(true).is_none());
        library.entry(recipe(&[1; 20]));
        // A thread that never got to it.
        drop(library.save(false).unwrap());
        assert!(library.save(false).is_none() && !path.exists());
        library.save(true).unwrap()();
        assert_eq!(read(&path, 7).unwrap().recipes.len(), 1);
        assert!(library.save(true).is_none());
        // One that is late.
        library.entry(recipe(&[2; 20]));
        let late = library.save(false).unwrap();
        library.entry(recipe(&[3; 20]));
        library.save(true).unwrap()();
        late();
        assert_eq!(read(&path, 7).unwrap().recipes.len(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn programs_are_known_by_their_contents() {
        let program: Vec<u8> = (0..200).collect();
        let name = Code::new(&program);
        for i in 0..program.len() {
            let mut other = program.clone();
            other[i] ^= 1;
            assert_ne!(Code::new(&other), name, "{i}");
        }
        assert_ne!(Code::new(&program[..199]), name);
        assert_eq!(Code::head(&program[..HEAD]), name.head);
        assert_eq!(Code::new(&[1; 4]).head, 0);
    }

    #[test]
    fn work_ends_with_the_pool() {
        let pool = Pool::new();
        let (send, done) = std::sync::mpsc::channel();
        for i in 0..100 {
            let send = send.clone();
            let job = move || {
                if i == 7 {
                    std::panic::resume_unwind(Box::new(()));
                }
                let _ = send.send(i);
            };
            if i % 2 == 0 {
                pool.ahead(job)
            } else {
                pool.urgent(job)
            }
        }
        drop(send);
        assert_eq!(done.iter().count(), 99);
        // Nobody waits for work that never starts.
        let pipe = Pipe::default();
        let promise = Promise(pipe.clone());
        pool.close();
        pool.urgent(move || drop(promise));
        assert!(pipe.wait().is_none());
    }
}
