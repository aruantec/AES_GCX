//! Whole draws on the GPU. Behind the words of a batch, the scene buffer holds a mirror
//! of the guest's memory. A draw only needs the addresses of its vertices there, and the
//! vertex shader does the work of the transform unit. Pages of memory are tracked, see
//! space.rs, so what stays the same is looked at once. Copies of the EFB go to the
//! mirror, and reach the memory when somebody else reads there.
use super::{
    EFB_ROWS, Image, PIXELS, SCENE,
    detail::Details,
    enhanced::{self, COLOR, DEPTH, Draw, Key, Pipelines, Progress},
    mark_video_planes, scaled_bytes, shape,
    submit::Submitter,
    supported_scale, texture_offset,
};
use crate::{
    gx::{Attr, Gx, seam::Seams},
    material::{self, HEADER, Program, STAGE, layout},
    mem::{MEM2_BASE, Mem, MemMut},
    space::{PAGE, SHIFT, Space},
    video::{MAX_SCALE, Scanout},
};
use std::{
    collections::{HashMap, VecDeque},
    ops::Range,
    sync::{
        Arc, Mutex,
        mpsc::{Receiver, SyncSender, sync_channel},
    },
    time::{Duration, Instant},
};
use wgpu::*;

/// Vertices that come through the FIFO start at this word.
const LOOSE: usize = SCENE / 4 * 3;
const INDICES: usize = 1 << 22;
/// Words that the parameters of one draw can take, with all palettes.
const ROOM: usize = 1 << 18;
/// Copies of the EFB in one batch, and bytes between their parameters.
const COPIES: usize = 256;
const PARAMS: usize = 256;
/// Draws that are worth a submission while the guest prepares others.
const PREFIX: usize = 256;
/// Reads next to a copy until it is worth to have that in the memory.
const PATIENCE: u32 = 1000;
/// Copies to one place that come early after somebody had to look for them.
const EAGER: u32 = 100;
/// Triangles of a draw that can belong to a menu, whose shapes have to meet.
const FLAT: usize = 256;
/// Draws in one batch that read the target before them.
const COMPOSED: usize = 32;

// What a draw has to describe again after a change.
pub(crate) const POSITIONS: u32 = 1;
pub(crate) const NORMALS: u32 = 2;
pub(crate) const POST: u32 = 4;
pub(crate) const LIGHTS: u32 = 8;
pub(crate) const REGISTERS: u32 = 16;
pub(crate) const FORMAT: u32 = 32;
pub(crate) const PROGRAM: u32 = 64;
pub(crate) const PLACE: u32 = 128;
const ALL: u32 = 255;
/// Parts of the transform unit's memory in front of the draws that read them.
const CHUNKS: [(u32, Range<usize>); 5] = [
    (POSITIONS, 0..0x100),
    (NORMALS, 0x400..0x460),
    (POST, 0x500..0x600),
    (LIGHTS, 0x600..0x680),
    (REGISTERS, 0x1000..0x1058),
];

struct Run {
    draw: Draw,
    params: u32,
    /// Left, top, right and bottom in native pixels.
    scissor: [u32; 4],
    first: u32,
    count: u32,
    /// Roughly the native pixels that it covers.
    pixels: u64,
}
#[derive(Clone, Copy)]
enum To {
    Mirror,
    Details,
    Planes,
}
enum Op {
    Draw(Run),
    Clear {
        key: Key,
        rect: [u32; 4],
        params: u32,
    },
    /// Read the stored colors in the other format.
    Review(Key),
    Copy {
        params: u32,
        groups: [u32; 2],
        to: To,
    },
    /// Copy rows of the target for the display, behind an earlier part.
    Picture {
        to: Arc<Buffer>,
        old: Option<Arc<Buffer>>,
        y: u32,
        at: u32,
        rows: u32,
    },
    /// Start with these native planes.
    Seed(Vec<u32>, Vec<u32>),
    /// Copy parts of a buffer to one that the CPU can read.
    Read {
        planes: bool,
        parts: Vec<(u64, u64)>,
        to: Buffer,
        done: Done,
    },
}
#[derive(Default)]
struct Batch {
    /// Changed memory: place in the mirror and size of each part of `fresh`.
    parts: Vec<(usize, usize)>,
    fresh: Vec<u8>,
    words: Vec<u32>,
    loose: Vec<u8>,
    indices: Vec<u32>,
    copies: Vec<[u32; PARAMS / 4]>,
    ops: Vec<Op>,
}
impl Batch {
    fn clear(&mut self) {
        self.parts.clear();
        self.fresh.clear();
        self.words.clear();
        self.loose.clear();
        self.indices.clear();
        self.copies.clear();
        self.ops.clear();
    }
}

/// What the submission thread works with.
struct Gpu {
    device: Device,
    queue: Queue,
    scene: Buffer,
    indices: Buffer,
    copies: Buffer,
    /// Both native planes, for states.
    planes: Buffer,
    pack: ComputePipeline,
    pack_layout: BindGroupLayout,
    pipelines: Mutex<Pipelines>,
    bindings: BindGroupLayout,
    progress: Progress,
    spare: Mutex<Vec<Batch>>,
    last: Mutex<Option<SubmissionIndex>>,
    fault: Mutex<Option<String>>,
}
struct Target {
    k: u32,
    color: Texture,
    copy: Texture,
    view: TextureView,
    depth: TextureView,
    group: BindGroup,
    seed: BindGroup,
    pack: [BindGroup; 3],
}
/// How a page takes part in the current batch.
#[derive(Clone, Copy, Default)]
struct Page {
    batch: u32,
    from: u16,
    to: u16,
}
#[derive(Clone, Copy, Default)]
struct Places {
    chunks: [u32; 5],
    format: u32,
}
/// A draw whose vertices still arrive.
#[derive(Clone, Copy)]
struct Open {
    kind: u8,
    odd: bool,
    start: usize,
    count: usize,
    size: usize,
}
/// Where the vertices of a draw are.
#[derive(Clone, Copy)]
enum Source {
    Loose,
    Guest(usize),
}
/// A display copy that the video interface may show.
struct Picture {
    dest: usize,
    width: usize,
    rows: usize,
    image: Image,
    /// Closed or signalled once its commands are in the queue.
    ready: Receiver<()>,
    /// The bytes that reached the memory. Until then nobody has seen or changed them.
    pairs: Option<Vec<u32>>,
}
impl Picture {
    fn range(&self) -> Range<usize> {
        self.dest..self.dest + self.rows * self.width * 2
    }
}
/// A copy that comes to the memory before somebody asks.
struct Early {
    range: Range<usize>,
    buffer: Buffer,
    batch: u32,
    result: Receiver<Mapping>,
    mapped: Option<Mapping>,
}
/// A copy of the EFB to memory.
pub(crate) struct Transfer {
    pub rect: [usize; 4],
    pub step: usize,
    pub format: u32,
    pub pixel_format: u32,
    pub dest: usize,
    /// Bytes from one row of tiles to the next, and those that the copy writes.
    pub stride: usize,
    pub row: usize,
    pub rows: usize,
}

pub(crate) struct Painter {
    // Dropped first, so that no batch outlives the rest.
    submit: Submitter,
    gpu: Arc<Gpu>,
    shapes: shape::Shapes,
    target: Option<Arc<Target>>,
    details: Details,
    scale: u32,
    max_scale: u32,
    note: Option<String>,
    space: Option<Arc<Space>>,
    /// The mirror's contents, except where the GPU is ahead.
    shadow: Vec<u8>,
    pages: Vec<Page>,
    /// Memory that only the mirror has.
    pending: Vec<Range<usize>>,
    /// Reads next to such memory in this field.
    misses: u32,
    eager: HashMap<usize, u32>,
    early: Vec<Early>,
    readers: Vec<Buffer>,
    batch: Batch,
    number: u32,
    composed: usize,
    pub dirty: u32,
    at: Places,
    params: u32,
    draw: Draw,
    scissor: [u32; 4],
    flat: bool,
    cull: u32,
    vat: u8,
    last: Option<(Program, u32, Draw)>,
    palettes: HashMap<(usize, usize), u32>,
    open: Option<Open>,
    /// Triangles and draws without vertices since the front end asked.
    pub made: (u64, u64),
    seams: Seams,
    pictures: VecDeque<Picture>,
    fields: VecDeque<Receiver<Option<SubmissionIndex>>>,
    pub elapsed_ns: u64,
    pub wait_ns: u64,
    pub readback_bytes: u64,
    pub upload_bytes: u64,
    pub triangles: u64,
    pub batches: u64,
    pub fault: Option<String>,
}

/// Takes the common part out of a list of ranges and returns it.
fn cut(list: &mut Vec<Range<usize>>, range: &Range<usize>) -> Vec<Range<usize>> {
    let mut found = Vec::new();
    let mut i = 0;
    while i < list.len() {
        let r = list[i].clone();
        if r.start >= range.end || range.start >= r.end {
            i += 1;
            continue;
        }
        list.swap_remove(i);
        found.push(r.start.max(range.start)..r.end.min(range.end));
        // Neither part touches the range again.
        list.extend((r.start < range.start).then_some(r.start..range.start));
        list.extend((range.end < r.end).then_some(range.end..r.end));
    }
    found
}
/// The guest's address of a place in the mirror.
fn guest(at: usize) -> usize {
    if at < crate::RAM {
        at
    } else {
        at - crate::RAM + MEM2_BASE
    }
}
/// First and last index of each attribute that is stored in an array.
fn spans(attrs: &[Attr; 13], bytes: &[u8], size: usize) -> [Option<(usize, usize)>; 12] {
    let mut at = attrs[0].bytes();
    std::array::from_fn(|i| {
        let a = &attrs[i + 1];
        let off = at;
        at += a.bytes();
        let count = bytes.len() / size;
        if a.mode < 2 || count == 0 {
            return None;
        }
        assert!(off + a.bytes() <= size);
        let (mut low, mut high) = (u32::MAX, 0);
        for i in 0..count {
            // SAFETY: the index is a part of vertex i, which ends in `bytes`.
            let k = unsafe {
                let at = bytes.as_ptr().add(i * size + off);
                match a.mode {
                    2 => u32::from(*at),
                    _ => u32::from(u16::from_be(at.cast::<u16>().read_unaligned())),
                }
            };
            low = low.min(k);
            high = high.max(k);
        }
        Some((low as usize, high as usize))
    })
}
/// The corners of the triangles of a primitive, as numbers of its vertices.
fn corners(kind: u8, n: u32, odd: bool, mut to: impl FnMut([u32; 3])) {
    match kind & 0xf8 {
        0x80 | 0x88 => (0..n / 4).for_each(|i| {
            let a = 4 * i;
            to([a, a + 1, a + 2]);
            to([a, a + 2, a + 3]);
        }),
        0x90 => (0..n / 3).for_each(|i| to([3 * i, 3 * i + 1, 3 * i + 2])),
        0x98 => (2..n).for_each(|i| {
            if (i & 1 != 0) != odd {
                to([i - 1, i - 2, i])
            } else {
                to([i - 2, i - 1, i])
            }
        }),
        0xa0 => (2..n).for_each(|i| to([0, i - 1, i])),
        _ => {}
    }
}
fn triangles(kind: u8, n: usize) -> usize {
    match kind & 0xf8 {
        0x80 | 0x88 => n / 4 * 2,
        0x90 => n / 3,
        0x98 | 0xa0 => n.saturating_sub(2),
        _ => 0,
    }
}
fn places(g: &Gx, count: usize, bytes: &[u8], ram: Mem<'_>) -> Option<Vec<[f32; 3]>> {
    let packets = bytes.chunks_exact(g.attribute_bytes).take(count);
    let at: Option<Vec<_>> = packets.map(|v| g.corner(v, ram)).collect();
    at.filter(|at| at.len() == count)
}
/// The part of `scissor` that a shape can touch.
fn bounds(scissor: [u32; 4], corners: impl Iterator<Item = [f32; 3]>) -> [u32; 4] {
    let (mut low, mut high) = ([f32::MAX; 2], [f32::MIN; 2]);
    for [x, y, w] in corners {
        // Behind the eye a shape can reach any place.
        if !(x + y).is_finite() || w <= 0. {
            return scissor;
        }
        low = [low[0].min(x), low[1].min(y)];
        high = [high[0].max(x), high[1].max(y)];
    }
    let [left, top, right, bottom] = scissor;
    let from = |v: f32, a: u32, b: u32| (v.floor() as u32).clamp(a, b);
    let to = |v: f32, a: u32, b: u32| (v.ceil() as u32 + 1).clamp(a, b);
    [
        from(low[0], left, right),
        from(low[1], top, bottom),
        to(high[0], left, right),
        to(high[1], top, bottom),
    ]
}
/// Moves corners of flat triangles to those of a neighbour, see seam.rs. Returns the way
/// of each vertex, if there is any.
fn close(
    seams: &mut Seams,
    g: &Gx,
    (kind, count, odd): (u8, usize, bool),
    bytes: &[u8],
    ram: Mem<'_>,
) -> Option<Vec<[f32; 2]>> {
    let at = places(g, count, bytes, ram)?;
    let mut ways = Vec::new();
    corners(kind, count as u32, odd, |v| {
        let v = v.map(|i| i as usize);
        let from = v.map(|i| [at[i][0], at[i][1]]);
        let to = seams.close(from);
        if to != from {
            ways.resize(count, [0.; 2]);
            for ((i, from), to) in v.into_iter().zip(from).zip(to) {
                ways[i] = [to[0] - from[0], to[1] - from[1]];
            }
        }
    });
    (!ways.is_empty()).then_some(ways)
}

impl Gpu {
    fn new(device: &Device, queue: &Queue, mirror: usize, shapes: shape::Known) -> Self {
        let buffer = |size: usize, usage| {
            device.create_buffer(&BufferDescriptor {
                label: Some("GX draws"),
                size: size as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let entry = |binding, ty| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let texture = |sample_type| BindingType::Texture {
            sample_type,
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        };
        let pack_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("GX copy"),
            entries: &[
                entry(
                    0,
                    BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: BufferSize::new(48),
                    },
                ),
                entry(1, texture(TextureSampleType::Float { filterable: false })),
                entry(
                    2,
                    BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(3, texture(TextureSampleType::Depth)),
            ],
        });
        let source = concat!(
            include_str!("efb_copy.wgsl"),
            "@group(0) @binding(1) var picture:texture_2d<f32>;
            @group(0) @binding(3) var depths:texture_depth_2d;
            // The sample at the centre of a native pixel.
            fn place(at:vec2u)->vec2u {return at*params.out.y+vec2u(params.out.y/2u);}
            fn stored(at:vec2u)->u32 {
                let c=vec4u(textureLoad(picture,place(at),0)*255.+vec4f(0.5));
                return c.w<<24u|c.x<<16u|c.y<<8u|c.z;
            }
            fn deep(at:vec2u)->u32 {return u32(textureLoad(depths,place(at),0)*16777216.+0.5);}"
        );
        let pack = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("GX copy"),
            layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&pack_layout)],
                immediate_size: 0,
            })),
            module: &device.create_shader_module(ShaderModuleDescriptor {
                label: Some("GX copy"),
                source: ShaderSource::Wgsl(source.into()),
            }),
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pipelines = Pipelines::new(device, shapes, true);
        let to = BufferUsages::COPY_DST;
        let storage = BufferUsages::STORAGE | BufferUsages::COPY_SRC | to;
        Self {
            scene: buffer(SCENE * 4 + mirror, storage),
            indices: buffer(INDICES * 4, BufferUsages::INDEX | to),
            copies: buffer(COPIES * PARAMS, BufferUsages::UNIFORM | to),
            planes: buffer(2 * PIXELS * 4, storage),
            pack,
            pack_layout,
            progress: pipelines.progress(),
            bindings: pipelines.bindings.clone(),
            pipelines: Mutex::new(pipelines),
            spare: Default::default(),
            last: Default::default(),
            fault: Default::default(),
            device: device.clone(),
            queue: queue.clone(),
        }
    }
    /// The shaders that everything can be drawn with compile at the start.
    fn ready(&self) -> bool {
        let start = Instant::now();
        loop {
            match self.progress.start() {
                Some(ok) => return ok,
                None if start.elapsed() > Duration::from_secs(120) => return false,
                None => std::thread::sleep(Duration::from_millis(1)),
            }
        }
    }
    fn target(&self, k: u32) -> Target {
        let texture = |format, usage| {
            self.device.create_texture(&TextureDescriptor {
                label: Some("EFB"),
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
        let drawn = TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING;
        let color = texture(COLOR, drawn | TextureUsages::COPY_SRC);
        let copy = texture(
            COLOR,
            TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        );
        let depth = texture(DEPTH, drawn).create_view(&Default::default());
        let view = color.create_view(&Default::default());
        let previous = copy.create_view(&Default::default());
        let details = self.device.create_buffer(&BufferDescriptor {
            label: Some("Enlarged EFB copies"),
            size: details_bytes(&self.device.limits(), k),
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let frame = self.device.create_buffer(&BufferDescriptor {
            label: Some("Scale of the EFB"),
            size: 16,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: true,
        });
        if let Ok(mut words) = frame.slice(..).get_mapped_range_mut() {
            words.copy_from_slice(bytemuck::cast_slice(&[k; 4]));
        }
        frame.unmap();
        fn entry(binding: u32, resource: BindingResource<'_>) -> BindGroupEntry<'_> {
            BindGroupEntry { binding, resource }
        }
        let group = |scene: &Buffer| {
            self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("GX draws"),
                layout: &self.bindings,
                entries: &[
                    entry(0, scene.as_entire_binding()),
                    entry(1, frame.as_entire_binding()),
                    entry(3, BindingResource::TextureView(&previous)),
                    entry(4, details.as_entire_binding()),
                ],
            })
        };
        let pack = |to: &Buffer| {
            let params = BindingResource::Buffer(BufferBinding {
                buffer: &self.copies,
                offset: 0,
                size: BufferSize::new(48),
            });
            self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("GX copy"),
                layout: &self.pack_layout,
                entries: &[
                    entry(0, params),
                    entry(1, BindingResource::TextureView(&view)),
                    entry(2, to.as_entire_binding()),
                    entry(3, BindingResource::TextureView(&depth)),
                ],
            })
        };
        Target {
            k,
            group: group(&self.scene),
            seed: group(&self.planes),
            pack: [pack(&self.scene), pack(&details), pack(&self.planes)],
            color,
            copy,
            view,
            depth,
        }
    }
    fn submit(&self, target: &Target, batch: &mut Batch) {
        let queue = &self.queue;
        let mut from = 0;
        for &(at, len) in &batch.parts {
            let to = (SCENE * 4 + at) as u64;
            queue.write_buffer(&self.scene, to, &batch.fresh[from..from + len]);
            from += len;
        }
        batch.loose.resize(batch.loose.len().next_multiple_of(4), 0);
        for (buffer, at, bytes) in [
            (&self.scene, 0, bytemuck::cast_slice(&batch.words)),
            (&self.scene, LOOSE as u64 * 4, &batch.loose[..]),
            (&self.indices, 0, bytemuck::cast_slice(&batch.indices)),
            (&self.copies, 0, bytemuck::cast_slice(&batch.copies)),
        ] {
            if !bytes.is_empty() {
                queue.write_buffer(buffer, at, bytes)
            }
        }
        let mut pipelines = self.pipelines.lock().unwrap();
        let mut encoder = Encoder {
            gpu: self,
            target,
            pipelines: &mut pipelines,
            encoder: self.device.create_command_encoder(&Default::default()),
            pass: None,
            draw: None,
            scissor: [0; 4],
        };
        let mut reads = Vec::new();
        for op in batch.ops.drain(..) {
            if let Some(read) = encoder.op(op) {
                reads.push(read)
            }
        }
        encoder.pass = None;
        let commands = encoder.encoder.finish();
        drop(pipelines);
        let id = queue.submit([commands]);
        for (buffer, done) in reads {
            let (mapped, result) = sync_channel(1);
            buffer
                .slice(..)
                .map_async(MapMode::Read, move |r| drop(mapped.send(r)));
            let _ = done.send((id.clone(), result));
        }
        *self.last.lock().unwrap() = Some(id);
    }
}
/// Room for the textures of a field, about four whole pictures.
fn details_bytes(limits: &Limits, k: u32) -> u64 {
    (4 * scaled_bytes(k))
        .min(limits.max_buffer_size)
        .min(limits.max_storage_buffer_binding_size as u64)
        & !255
}

/// A submission, and the result of mapping a buffer after it.
type Mapping = (SubmissionIndex, Receiver<Result<(), BufferAsyncError>>);
type Done = SyncSender<Mapping>;
struct Encoder<'a> {
    gpu: &'a Gpu,
    target: &'a Target,
    pipelines: &'a mut Pipelines,
    encoder: CommandEncoder,
    pass: Option<RenderPass<'static>>,
    /// What is set in the pass.
    draw: Option<Draw>,
    scissor: [u32; 4],
}
impl Encoder<'_> {
    fn op(&mut self, op: Op) -> Option<(Buffer, Done)> {
        let k = self.target.k;
        let whole = [0, 0, 640, EFB_ROWS as u32];
        match op {
            Op::Draw(run) => self.run(run),
            Op::Clear { key, rect, params } => {
                let pipeline = self.pipelines.get(key)?.clone();
                self.set(key.into(), &pipeline, rect);
                self.pass().draw(0..3, params..params + 1);
            }
            Op::Review(key) => {
                self.previous(whole);
                let (key, pipeline) = self.pipelines.usable(key);
                self.set(key.into(), &pipeline, whole);
                self.pass().draw(0..3, 0..1);
            }
            Op::Seed(color, depth) => {
                let planes = &self.gpu.planes;
                for (at, plane) in [(0, &color), (PIXELS * 4, &depth)] {
                    let bytes = bytemuck::cast_slice(plane);
                    self.gpu.queue.write_buffer(planes, at as u64, bytes);
                }
                let (key, pipeline) = self.pipelines.usable(Key::seed());
                let seed = &self.target.seed;
                self.pass().set_bind_group(0, seed, &[]);
                self.set(key.into(), &pipeline, whole);
                self.pass().draw(0..3, 0..1);
                self.pass = None;
            }
            Op::Copy { params, groups, to } => {
                self.pass = None;
                let mut pass = self.encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.gpu.pack);
                let group = &self.target.pack[to as usize];
                pass.set_bind_group(0, group, &[params * PARAMS as u32]);
                pass.dispatch_workgroups(groups[0], groups[1], 1);
            }
            Op::Picture {
                to,
                old,
                y,
                at,
                rows,
            } => {
                self.pass = None;
                if let Some(old) = old {
                    self.encoder
                        .copy_buffer_to_buffer(&old, 0, &to, 0, to.size());
                }
                // One row of samples is a multiple of the 256-byte copy alignment.
                let pitch = 640 * 4 * k;
                self.encoder.copy_texture_to_buffer(
                    TexelCopyTextureInfo {
                        texture: &self.target.color,
                        mip_level: 0,
                        origin: Origin3d {
                            x: 0,
                            y: y * k,
                            z: 0,
                        },
                        aspect: TextureAspect::All,
                    },
                    TexelCopyBufferInfo {
                        buffer: &to,
                        layout: TexelCopyBufferLayout {
                            offset: u64::from(at * k) * u64::from(pitch),
                            bytes_per_row: Some(pitch),
                            rows_per_image: None,
                        },
                    },
                    Extent3d {
                        width: 640 * k,
                        height: rows * k,
                        depth_or_array_layers: 1,
                    },
                );
            }
            Op::Read {
                planes,
                parts,
                to,
                done,
            } => {
                self.pass = None;
                let from = if planes {
                    &self.gpu.planes
                } else {
                    &self.gpu.scene
                };
                let mut end = 0;
                for (at, len) in parts {
                    self.encoder.copy_buffer_to_buffer(from, at, &to, end, len);
                    end += len;
                }
                return Some((to, done));
            }
        }
        None
    }
    fn pass(&mut self) -> &mut RenderPass<'static> {
        if self.pass.is_none() {
            let target = self.target;
            let load = Operations {
                load: LoadOp::Load,
                store: StoreOp::Store,
            };
            let mut pass = self
                .encoder
                .begin_render_pass(&RenderPassDescriptor {
                    label: Some("GX draws"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &target.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: load,
                    })],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &target.depth,
                        depth_ops: Some(Operations {
                            load: LoadOp::Load,
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                })
                .forget_lifetime();
            pass.set_bind_group(0, &target.group, &[]);
            pass.set_index_buffer(self.gpu.indices.slice(..), IndexFormat::Uint32);
            self.draw = None;
            self.scissor = [0, 0, 640, EFB_ROWS as u32];
            self.pass = Some(pass);
        }
        self.pass.as_mut().unwrap()
    }
    fn set(&mut self, draw: Draw, pipeline: &RenderPipeline, rect: [u32; 4]) {
        self.pass();
        let (k, pass) = (self.target.k, self.pass.as_mut().unwrap());
        if self.draw != Some(draw) {
            pass.set_pipeline(pipeline);
            self.draw = Some(draw);
        }
        if self.scissor != rect {
            let [x, y, right, bottom] = rect.map(|v| v * k);
            pass.set_scissor_rect(x, y, right - x, bottom - y);
            self.scissor = rect;
        }
    }
    /// Copies this part of the target to where a shader can read it.
    fn previous(&mut self, rect: [u32; 4]) {
        self.pass = None;
        let [x, y, right, bottom] = rect.map(|v| v * self.target.k);
        let at = |texture| TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: Origin3d { x, y, z: 0 },
            aspect: TextureAspect::All,
        };
        self.encoder.copy_texture_to_texture(
            at(&self.target.color),
            at(&self.target.copy),
            Extent3d {
                width: right - x,
                height: bottom - y,
                depth_or_array_layers: 1,
            },
        );
    }
    fn run(&mut self, run: Run) {
        use enhanced::*;
        let shape = run.draw.shape;
        let indices = run.first..run.first + run.count;
        let (mut key, mut alpha) = (run.draw.key, None);
        if key.0 & ALPHA_PASS != 0 {
            let kept = DEPTH_BITS & !WRITE | TEXTURED | ENLARGED | CULL;
            let only = Draw {
                key: Key(key.0 & kept | ALPHA),
                shape,
            };
            alpha = match self.pipelines.special(only, run.pixels) {
                Some(p) => Some((only, p)),
                None => self
                    .pipelines
                    .get(only.key)
                    .map(|p| (only.key.into(), p.clone())),
            };
            key = if alpha.is_some() {
                Key(key.0 & !(ALPHA_PASS | ALPHA))
            } else {
                key.composed()
            };
        }
        let special = self.pipelines.special(Draw { key, shape }, run.pixels);
        let (draw, pipeline) = match special {
            Some(pipeline) => (Draw { key, shape }, pipeline),
            None => {
                let (key, pipeline) = self.pipelines.usable(key);
                (key.into(), pipeline)
            }
        };
        if draw.key.0 & COMPOSE != 0 {
            self.previous(run.scissor);
        } else if let Some((draw, pipeline)) = alpha {
            // A sample changes if any triangle passes its depth test. The first one to
            // do so still sees the depth before the run, so the constant can go ahead
            // without depth writes.
            self.set(draw, &pipeline, run.scissor);
            let id = run.params | 1 << 31;
            self.pass().draw_indexed(indices.clone(), 0, id..id + 1);
        }
        self.set(draw, &pipeline, run.scissor);
        let id = run.params;
        self.pass().draw_indexed(indices, 0, id..id + 1);
    }
}

impl Painter {
    pub fn create(device: &Device, queue: &Queue, wii: bool) -> Self {
        let limits = device.limits();
        let all = crate::RAM + crate::wii::MEM2;
        let most = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        let mirror = if wii && (SCENE * 4 + all) as u64 <= most {
            all
        } else {
            crate::RAM
        };
        let shapes = shape::Shapes::default();
        Self {
            submit: Submitter::new(),
            gpu: Arc::new(Gpu::new(device, queue, mirror, shapes.known.clone())),
            shapes,
            target: None,
            details: Details::new(1, 0),
            scale: 1,
            max_scale: supported_scale(&limits),
            note: None,
            space: None,
            shadow: vec![0; mirror],
            pages: vec![Page::default(); mirror >> SHIFT],
            pending: Vec::new(),
            misses: 0,
            eager: HashMap::new(),
            early: Vec::new(),
            readers: Vec::new(),
            batch: Batch::default(),
            number: 1,
            composed: 0,
            dirty: ALL,
            at: Places::default(),
            params: 0,
            draw: Key(0).into(),
            scissor: [0; 4],
            flat: false,
            cull: 0,
            vat: 0,
            last: None,
            palettes: HashMap::new(),
            open: None,
            made: (0, 0),
            seams: Seams::default(),
            pictures: VecDeque::new(),
            fields: VecDeque::new(),
            elapsed_ns: 0,
            wait_ns: 0,
            readback_bytes: 0,
            upload_bytes: 0,
            triangles: 0,
            batches: 0,
            fault: None,
        }
    }
    /// Compiles the shaders that earlier sessions of the game needed.
    pub fn precompile(&mut self, list: &std::path::Path) {
        let mut pipelines = self.gpu.pipelines.lock().unwrap();
        pipelines.open(list, &mut self.shapes);
    }
    /// The memory of the machine that runs now.
    pub fn attach(&mut self, space: Option<&Arc<Space>>) {
        if self.space.as_ref().map(Arc::as_ptr) == space.map(Arc::as_ptr) {
            return;
        }
        self.space = space.cloned();
        self.tell();
    }
    /// Tells the memory where the GPU is ahead.
    fn tell(&self) {
        if let Some(space) = &self.space {
            for r in &self.pending {
                for page in Self::pages(r) {
                    space.set_ahead(page, true)
                }
            }
        }
    }
    /// The numbers of the pages with these bytes of the guest.
    fn pages(range: &Range<usize>) -> Range<usize> {
        let at = texture_offset(range.start, range.len()).unwrap_or(0);
        at >> SHIFT..(at + range.len()).div_ceil(PAGE)
    }
    pub fn set_scale(&mut self, k: u32) {
        let k = k.clamp(1, MAX_SCALE);
        self.note = (k > self.max_scale).then(|| {
            format!(
                "Requested {k}x; this GPU supports up to {}x enhanced scaling",
                self.max_scale
            )
        });
        let k = k.min(self.max_scale);
        if self.scale != k {
            self.flush();
            self.scale = k;
            self.target = None;
            self.pictures.clear();
        }
    }
    pub fn max_scale(&self) -> u32 {
        self.max_scale
    }
    pub fn scale_note(&self) -> Option<&str> {
        self.note.as_deref()
    }
    /// Whether draws get the shader made for their program at once, or never.
    #[cfg(test)]
    pub fn specialize(&self, on: bool) {
        self.gpu.pipelines.lock().unwrap().force = Some(on);
    }
    /// A color of the target at its own scale.
    #[cfg(test)]
    pub fn sample(&mut self, x: usize, y: usize) -> u32 {
        let k = self.scale as usize;
        let params = [x, y, 1, 1, 17, 1, 640 * k].map(|v| v as u32);
        self.pack(&params, 1, [1, 1], To::Planes);
        let bytes = self.read(true, vec![(0, 4)]).unwrap();
        u32::from_ne_bytes(bytes[..4].try_into().unwrap())
    }
    pub fn shaders_ready(&self) -> bool {
        self.gpu.progress.start().is_some()
    }
    /// Forgets the picture for another machine. The mirror stays.
    pub fn reset(&mut self) {
        let mut batch = std::mem::take(&mut self.batch);
        batch.ops.clear();
        batch.loose.clear();
        self.batch = batch;
        self.open = None;
        self.flush();
        for r in std::mem::take(&mut self.pending) {
            // The mirror has these from the GPU. Put back what the shadow has.
            if let Some(at) = texture_offset(r.start, r.len()) {
                self.batch.parts.push((at, r.len()));
                let bytes = &self.shadow[at..at + r.len()];
                self.batch.fresh.extend_from_slice(bytes);
            }
        }
        self.early.clear();
        self.eager.clear();
        self.pictures.clear();
        self.target = None;
        self.space = None;
    }

    // Memory.

    /// The place of these bytes in the scene, with the contents that they have now. A
    /// batch may end here.
    fn ensure(&mut self, addr: usize, len: usize, ram: Mem<'_>) -> Option<u32> {
        let at = texture_offset(addr, len)?;
        if len == 0 || at + len > self.shadow.len() || !ram.holds(addr, len) {
            return None;
        }
        for page in at >> SHIFT..=(at + len - 1) >> SHIFT {
            let start = page << SHIFT;
            let (from, to) = (at.max(start), (at + len).min(start + PAGE));
            match &self.space {
                Some(space) if space.mirrored(page) => {}
                Some(_) => self.refresh(start..start + PAGE, ram),
                None => self.refresh(from & !3..to.next_multiple_of(4), ram),
            }
            self.used(page, from - start, to - start);
        }
        Some((SCENE * 4 + at) as u32)
    }
    /// The batch reads or writes these bytes of a page.
    fn used(&mut self, page: usize, from: usize, to: usize) {
        let p = &mut self.pages[page];
        if p.batch != self.number {
            *p = Page {
                batch: self.number,
                from: PAGE as u16,
                to: 0,
            };
        }
        p.from = p.from.min(from as u16);
        p.to = p.to.max(to as u16);
    }
    /// Looks for changes in a page or a part of it.
    #[inline(never)]
    fn refresh(&mut self, range: Range<usize>, ram: Mem<'_>) {
        self.settle_writes(ram);
        let addr = guest(range.start);
        let whole = range.len() == PAGE;
        if let Some(bytes) = ram.get(addr..addr + range.len()) {
            if bytes != &self.shadow[range.clone()] {
                let mut from = addr;
                let end = addr + range.len();
                while from < end {
                    // Where the GPU is ahead, the memory has nothing new.
                    let mut to = end;
                    let mut skip = from;
                    for r in &self.pending {
                        if r.contains(&from) {
                            skip = skip.max(r.end.min(end));
                        } else if r.start > from {
                            to = to.min(r.start);
                        }
                    }
                    if skip != from {
                        from = skip;
                        continue;
                    }
                    self.compare(from..to, ram);
                    from = to;
                }
            }
        }
        if let Some(space) = &self.space
            && whole
        {
            space.set_mirrored(range.start >> SHIFT)
        }
    }
    fn compare(&mut self, range: Range<usize>, ram: Mem<'_>) {
        const UNIT: usize = 32;
        let at = texture_offset(range.start, range.len()).unwrap();
        let (new, old) = (&ram[range.clone()], &self.shadow[at..at + range.len()]);
        let differs = |(a, b): (&[u8], &[u8])| a != b;
        let mut pairs = new.chunks(UNIT).zip(old.chunks(UNIT));
        let Some(first) = pairs.position(differs) else {
            return;
        };
        let count = new.len().div_ceil(UNIT);
        let last = (first..count)
            .rev()
            .find(|&i| {
                let part = i * UNIT..((i + 1) * UNIT).min(new.len());
                new[part.clone()] != old[part]
            })
            .unwrap_or(first);
        let end = ((last + 1) * UNIT).min(new.len());
        self.upload(range.start + first * UNIT..range.start + end, ram);
    }
    /// Brings bytes of the guest to the mirror, before the batch.
    fn upload(&mut self, range: Range<usize>, ram: Mem<'_>) {
        let at = texture_offset(range.start, range.len()).unwrap();
        let end = at + range.len();
        let late = (at >> SHIFT..=(end - 1) >> SHIFT).any(|page| {
            let (p, start) = (&self.pages[page], page << SHIFT);
            p.batch == self.number && at < start + p.to as usize && start + (p.from as usize) < end
        });
        if late {
            // Something before still needs the old contents.
            self.flush();
        }
        let bytes = &ram[range.clone()];
        self.shadow[at..end].copy_from_slice(bytes);
        self.batch.fresh.extend_from_slice(bytes);
        self.upload_bytes += bytes.len() as u64;
        match self.batch.parts.last_mut() {
            Some((from, len)) if *from + *len == at => *len += bytes.len(),
            _ => self.batch.parts.push((at, bytes.len())),
        }
        self.details.touch(&range);
    }
    /// Memory that was written since the GPU wrote there is the newer version.
    fn settle_writes(&mut self, ram: Mem<'_>) {
        let list = match &self.space {
            Some(space) if !self.pending.is_empty() => space.overwritten(),
            _ => return,
        };
        for (at, len) in list {
            // Uploads are made of whole words.
            let range = at as usize & !3..(at as usize + len as usize).next_multiple_of(4);
            self.drop_early(&range);
            for part in cut(&mut self.pending, &range) {
                self.upload(part.clone(), ram);
                self.release(&part);
            }
        }
    }
    /// The GPU is not ahead any more here. Other parts of the pages may still be.
    fn release(&self, range: &Range<usize>) {
        let Some(space) = &self.space else { return };
        for page in Self::pages(range) {
            let start = guest(page << SHIFT);
            let left = self
                .pending
                .iter()
                .any(|r| r.start < start + PAGE && start < r.end);
            if !left {
                space.set_ahead(page, false);
            }
        }
    }
    /// Somebody else is about to read these bytes.
    pub fn fetch(&mut self, range: Range<usize>, ram: &mut MemMut<'_>) {
        let ahead = |s: &Arc<Space>| s.ahead(range.start, range.len());
        if self.pending.is_empty() || self.space.as_ref().is_some_and(|s| !ahead(s)) {
            return;
        }
        let near = |r: &Range<usize>, slack: usize| {
            r.start < range.end + slack && range.start < r.end + slack
        };
        if !self.pending.iter().any(|r| near(r, 0)) {
            // Something else in the first or last page of a copy. It has to look every
            // time, so when that happens often the copy comes without a wait.
            self.misses += 1;
            if self.misses.is_multiple_of(256) {
                self.arrive(ram);
            }
            if self.misses == PATIENCE {
                let list: Vec<_> = self
                    .pending
                    .iter()
                    .filter(|r| near(r, PAGE))
                    .cloned()
                    .collect();
                for r in list {
                    self.eager.insert(r.start, EAGER);
                    if self.request(r) {
                        self.flush()
                    }
                }
            }
            return;
        }
        self.settle_writes(ram.view());
        let wanted: Vec<_> = self
            .pending
            .iter()
            .filter(|r| near(r, 0))
            .cloned()
            .collect();
        for r in &wanted {
            self.eager.insert(r.start, EAGER);
        }
        // What is on its way needs no other submission.
        let covers = |e: &Early, r: &Range<usize>| e.range.start <= r.start && r.end <= e.range.end;
        if wanted
            .iter()
            .all(|r| self.early.iter().any(|e| covers(e, r)))
        {
            for r in &wanted {
                if let Some(i) = self.early.iter().position(|e| covers(e, r)) {
                    let early = self.early.swap_remove(i);
                    self.finish_early(early, ram)
                }
            }
            return;
        }
        self.land(wanted, ram);
    }
    /// Reads a copy back while the guest goes on. False if that has already begun.
    fn request(&mut self, range: Range<usize>) -> bool {
        if self.early.iter().any(|e| e.range == range) {
            return false;
        }
        let at = (SCENE * 4 + texture_offset(range.start, range.len()).unwrap()) as u64;
        let (buffer, result) = self.order(false, vec![(at, range.len() as u64)]);
        self.early.push(Early {
            range,
            buffer,
            batch: self.number,
            result,
            mapped: None,
        });
        true
    }
    /// Takes the copies that have arrived.
    fn arrive(&mut self, ram: &mut MemMut<'_>) {
        if self.early.is_empty() {
            return;
        }
        // What was written since is newer.
        self.settle_writes(ram.view());
        let _ = self.gpu.device.poll(PollType::Poll);
        let mut i = 0;
        while i < self.early.len() {
            let e = &mut self.early[i];
            if e.mapped.is_none() {
                e.mapped = e.result.try_recv().ok();
            }
            let ready = |(_, mapped): &(SubmissionIndex, Receiver<_>)| mapped.try_recv().ok();
            match e.mapped.as_ref().and_then(ready) {
                Some(result) => {
                    let e = self.early.swap_remove(i);
                    self.take(e, result, ram)
                }
                None => i += 1,
            }
        }
    }
    fn finish_early(&mut self, mut early: Early, ram: &mut MemMut<'_>) {
        if early.batch == self.number {
            self.flush()
        }
        let start = Instant::now();
        let ready = match early.mapped.take() {
            Some(ready) => Some(ready),
            None => early.result.recv().ok(),
        };
        let result = ready.and_then(|(id, mapped)| {
            let _ = self.wait(id);
            mapped.recv().ok()
        });
        self.wait_ns += start.elapsed().as_nanos() as u64;
        self.take(early, result.unwrap_or(Err(BufferAsyncError)), ram)
    }
    fn take(&mut self, early: Early, result: Result<(), BufferAsyncError>, ram: &mut MemMut<'_>) {
        match self.contents(early.buffer, result) {
            Ok(bytes) => self.store(vec![early.range], &bytes, ram),
            Err(e) => self.fail(&e),
        }
    }
    /// All memory is as the guest should see it.
    pub fn settle(&mut self, ram: &mut MemMut<'_>) {
        self.settle_writes(ram.view());
        let all = self.pending.clone();
        self.land(all, ram);
    }
    /// Whether RAM can wait for the results of copies.
    pub fn is_lazy(&self) -> bool {
        self.space.is_some()
    }
    /// Waits for these copies.
    fn land(&mut self, list: Vec<Range<usize>>, ram: &mut MemMut<'_>) {
        if list.is_empty() {
            return;
        }
        let parts: Vec<_> = list
            .iter()
            .map(|r| {
                let at = SCENE * 4 + texture_offset(r.start, r.len()).unwrap();
                (at as u64, r.len() as u64)
            })
            .collect();
        let bytes = match self.read(false, parts) {
            Ok(bytes) => bytes,
            Err(e) => {
                self.fail(&e);
                vec![0; list.iter().map(|r| r.len()).sum()]
            }
        };
        self.store(list, &bytes, ram)
    }
    /// Puts what the GPU has made into the memory.
    fn store(&mut self, list: Vec<Range<usize>>, bytes: &[u8], ram: &mut MemMut<'_>) {
        let mut from = 0;
        for r in list {
            let data = &bytes[from..from + r.len()];
            from += r.len();
            let at = texture_offset(r.start, r.len()).unwrap();
            self.shadow[at..at + r.len()].copy_from_slice(data);
            self.drop_early(&r);
            cut(&mut self.pending, &r);
            self.release(&r);
            let space = self.space.clone();
            let known: Vec<_> = Self::pages(&r)
                .filter(|&page| space.as_ref().is_some_and(|s| s.mirrored(page)))
                .collect();
            if let Some(to) = ram.get_mut(r) {
                to.copy_from_slice(data);
            }
            // The mirror has the same bytes.
            for page in known {
                space.as_ref().unwrap().set_mirrored(page);
            }
        }
        for p in &mut self.pictures {
            let range = p.range();
            let waits = self
                .pending
                .iter()
                .any(|r| r.start < range.end && range.start < r.end);
            if p.pairs.is_none() && !waits {
                let bytes = ram[range].as_chunks::<4>().0;
                p.pairs = Some(bytes.iter().map(|&b| u32::from_be_bytes(b)).collect());
            }
        }
    }
    /// Something newer than what is on its way.
    fn drop_early(&mut self, range: &Range<usize>) {
        self.early
            .retain(|e| e.range.start >= range.end || range.start >= e.range.end);
    }
    fn fail(&mut self, e: &str) {
        self.fault.get_or_insert_with(|| {
            format!("GPU readback failed ({e}). Reload a known good state before resuming.")
        });
    }
    /// Copies parts of a buffer to one that the CPU can read.
    fn order(&mut self, planes: bool, parts: Vec<(u64, u64)>) -> (Buffer, Receiver<Mapping>) {
        let size = parts.iter().map(|p| p.1).sum();
        let known = self.readers.iter().position(|b| b.size() == size);
        let to = match known {
            Some(i) => self.readers.swap_remove(i),
            None => self.gpu.device.create_buffer(&BufferDescriptor {
                label: Some("GX readback"),
                size,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
        };
        let (done, result) = sync_channel(1);
        self.batch.ops.push(Op::Read {
            planes,
            parts,
            to: to.clone(),
            done,
        });
        (to, result)
    }
    fn contents(
        &mut self,
        buffer: Buffer,
        result: Result<(), BufferAsyncError>,
    ) -> Result<Vec<u8>, String> {
        result.map_err(|e| e.to_string())?;
        self.readback_bytes += buffer.size();
        let bytes = buffer
            .slice(..)
            .get_mapped_range()
            .map_err(|e| e.to_string())?
            .to_vec();
        buffer.unmap();
        if self.readers.len() < 16 {
            self.readers.push(buffer)
        }
        Ok(bytes)
    }
    /// Submits everything and waits for parts of a buffer.
    fn read(&mut self, planes: bool, parts: Vec<(u64, u64)>) -> Result<Vec<u8>, String> {
        let (buffer, result) = self.order(planes, parts);
        self.flush();
        let start = Instant::now();
        let (id, mapped) = result.recv().map_err(|_| "the submission failed")?;
        self.wait(id)?;
        self.wait_ns += start.elapsed().as_nanos() as u64;
        let result = mapped.recv().map_err(|e| e.to_string())?;
        self.contents(buffer, result)
    }
    fn wait(&self, id: SubmissionIndex) -> Result<(), String> {
        self.gpu
            .device
            .poll(PollType::Wait {
                submission_index: Some(id),
                timeout: None,
            })
            .map(drop)
            .map_err(|e| e.to_string())
    }

    // Batches.

    /// Hands the batch to the submission thread. Vertices of an unfinished draw move to
    /// the next one.
    pub fn flush(&mut self) {
        let start = Instant::now();
        self.number = self.number.wrapping_add(1).max(1);
        self.dirty = ALL;
        self.last = None;
        self.palettes.clear();
        self.composed = 0;
        let tail = match &mut self.open {
            Some(open) => std::mem::take(&mut open.start),
            None => self.batch.loose.len(),
        };
        if self.batch.ops.is_empty() {
            self.batch.loose.drain(..tail);
            self.batch.words.clear();
            self.batch.indices.clear();
            self.batch.copies.clear();
            return;
        }
        let mut next = self.gpu.spare.lock().unwrap().pop().unwrap_or_default();
        next.loose.extend_from_slice(&self.batch.loose[tail..]);
        self.batch.loose.truncate(tail);
        let mut batch = std::mem::replace(&mut self.batch, next);
        let (gpu, target) = (self.gpu.clone(), self.target.clone());
        self.batches += 1;
        self.submit.run(move || {
            if gpu.fault.lock().unwrap().is_some() {
                return;
            }
            if !gpu.ready() {
                let text = "Failed to prepare the shaders of the GPU".to_string();
                *gpu.fault.lock().unwrap() = Some(text);
                return;
            }
            if let Some(target) = target {
                gpu.submit(&target, &mut batch);
            }
            batch.clear();
            gpu.spare.lock().unwrap().push(batch);
        });
        self.elapsed_ns += start.elapsed().as_nanos() as u64;
    }
    /// A field is complete. The GPU may be two fields behind.
    pub fn field(&mut self, ram: &mut MemMut<'_>) {
        self.arrive(ram);
        self.flush();
        self.misses = 0;
        let (tx, rx) = sync_channel(1);
        let gpu = self.gpu.clone();
        self.submit.run(move || {
            let _ = tx.send(gpu.last.lock().unwrap().clone());
            gpu.pipelines.lock().unwrap().field();
        });
        self.fields.push_back(rx);
        while self.fields.len() > 2 {
            let start = Instant::now();
            if let Ok(Some(id)) = self.fields.pop_front().unwrap().recv()
                && let Err(e) = self.wait(id)
            {
                self.fail(&e)
            }
            self.wait_ns += start.elapsed().as_nanos() as u64;
        }
        if let Some(fault) = self.gpu.fault.lock().unwrap().clone() {
            self.fault.get_or_insert(fault);
        }
    }
    /// Makes a target, which starts with the native planes.
    fn start(&mut self, efb: &[u32], depth: &[u32]) {
        if self.target.is_none() {
            let target = Arc::new(self.gpu.target(self.scale));
            let limits = self.gpu.device.limits();
            self.details = Details::new(self.scale, details_bytes(&limits, self.scale));
            self.batch.ops.push(Op::Seed(efb.to_vec(), depth.to_vec()));
            self.target = Some(target);
        }
    }
    /// Reads the native planes back for a state.
    pub fn planes(&mut self, efb: &mut [u32], depth: &mut [u32]) {
        if self.target.is_none() {
            return;
        }
        for (i, format) in [17, 18].into_iter().enumerate() {
            let params = [0, 0, 640, 528, format, 1, 640, 0, (i * PIXELS) as u32];
            self.pack(&params, self.scale, [10, 528], To::Planes);
        }
        match self.read(true, vec![(0, 2 * PIXELS as u64 * 4)]) {
            Ok(bytes) => {
                let (a, b) = bytes.split_at(PIXELS * 4);
                bytemuck::cast_slice_mut::<u32, u8>(efb).copy_from_slice(a);
                bytemuck::cast_slice_mut::<u32, u8>(depth).copy_from_slice(b);
            }
            Err(e) => self.fail(&e),
        }
    }
    fn pack(&mut self, params: &[u32], density: u32, groups: [u32; 2], to: To) {
        if self.batch.copies.len() == COPIES {
            self.flush()
        }
        let mut words = [0; PARAMS / 4];
        words[..params.len()].copy_from_slice(params);
        words[9] = density;
        let params = self.batch.copies.len() as u32;
        self.batch.copies.push(words);
        self.batch.ops.push(Op::Copy { params, groups, to });
    }

    // Draws.

    /// The program of a draw, with the places of its textures and palettes.
    fn material(&mut self, s: &Program, ram: Mem<'_>, tlut: &[u8], cull: u32) -> (u32, Draw) {
        let mut m = s.0;
        if self.scale > 1 {
            mark_video_planes(&mut m);
        }
        let batch = self.number;
        let tail = material::direct_words(&m);
        let words = material::program_words(&m);
        for d in (HEADER..HEADER + STAGE * m[7] as usize)
            .step_by(STAGE)
            .chain((tail..words).step_by(STAGE))
        {
            let (desc, base) = (m[d + 3], m[d + 5]);
            if base == u32::MAX {
                continue;
            }
            if matches!(desc >> 20 & 15, 8..=10) {
                let at = (m[d + 4] >> 6) as usize;
                let size = match desc >> 20 & 15 {
                    8 => 32,
                    9 => 512,
                    _ => 32768,
                };
                let data = &mut self.batch.words;
                let place = *self.palettes.entry((at, size)).or_insert_with(|| {
                    let place = data.len() * 4;
                    let bytes = &tlut[at..tlut.len().min(at + size)];
                    let colors = bytes.as_chunks().0.iter().map(|&v| u32::from_le_bytes(v));
                    data.extend(colors);
                    data.resize(place / 4 + size / 4, 0);
                    place as u32
                });
                m[d + 4] = m[d + 4] & 63 | place << 6;
            }
            let (w, h, size) = layout(desc);
            // All levels a sample can select follow the base image.
            let levels = if d < tail { m[d + 7] >> 24 } else { 0 };
            let (mut width, mut height) =
                ((desc as usize & 1023) + 1, (desc as usize >> 10 & 1023) + 1);
            let mut len = 0;
            for _ in 0..=levels {
                len += width.div_ceil(w) * height.div_ceil(h) * size;
                width = (width / 2).max(1);
                height = (height / 2).max(1);
            }
            m[d + 5] = match self.ensure(base as usize, len, ram) {
                Some(place) => place,
                // Outside of the memory there is nothing. No format shows what the
                // console would.
                None => {
                    let place = self.batch.words.len();
                    let len = (len / 4).min(1 << 14);
                    self.batch.words.resize(place + len, 0);
                    place as u32 * 4
                }
            };
            if self.number != batch {
                return (0, self.draw);
            }
        }
        // The host drops the triangles, or a shader that blends.
        m[4] |= cull << 26;
        if let Some(mode) = enhanced::logic(s) {
            m[4] = m[4] & !0xffff | mode & 0xffff
        }
        if enhanced::constant(m[4]) {
            m[4] |= enhanced::CONSTANT_MODE
        }
        let enlarged = self.enlarge(&s.0, &mut m);
        let key = Key::of(&m).sampling(enlarged);
        let key = if key.specializes() {
            Key(key.0 | cull << 23)
        } else {
            key
        };
        let shape = self.shapes.number(&m[..words]);
        let place = self.batch.words.len() as u32;
        self.batch.words.extend_from_slice(&m[..words]);
        (place, Draw { key, shape })
    }
    /// Point the stages which sample an unchanged EFB copy at its enlarged version. The
    /// addresses go in front of the program in reverse order.
    fn enlarge(&mut self, guest: &[u32], m: &mut [u32]) -> bool {
        if self.scale == 1 || self.details.is_empty() {
            return false;
        }
        let count = m[7] as usize;
        let mut fine = [[0; 2]; 16];
        let mut any = false;
        for (i, fine) in fine[..count].iter_mut().enumerate() {
            let d = HEADER + i * STAGE;
            let base = guest[d + 5];
            if base == u32::MAX || (m[d + 5] as usize) < SCENE * 4 {
                continue;
            }
            if let Some(at) = self.details.find(base as usize, guest[d + 3]) {
                *fine = at;
                m[d] |= material::ENLARGED;
                any = true;
            }
        }
        if any {
            let fine = fine[..count].iter().rev();
            self.batch
                .words
                .extend(fine.flat_map(|&[at, part]| [part, at]));
        }
        any
    }
    /// Three words for each attribute, as paint.wgsl reads them.
    fn format(&mut self, g: &Gx, attrs: &[Attr; 13]) -> u32 {
        let fmt = (g.kind & 7) as usize;
        let [a, b, c] = [0x70, 0x80, 0x90].map(|r| g.cp[r + fmt]);
        let mut off = attrs[0].bytes();
        let mut words = [0; 37];
        for (i, w) in words[..36].as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let attr = &attrs[i + 1];
            let shift = match i {
                0 => a >> 4,
                4 => a >> 25,
                5..=7 => b >> (4 + 9 * (i - 5)),
                8 => c,
                9.. => c >> (9 + 9 * (i - 9)),
                _ => 0,
            } & 31;
            let more = attr.size > attr.unit * if i == 0 { 2 } else { 1 };
            w[0] =
                attr.mode | attr.ty << 2 | u32::from(more) << 5 | shift << 8 | (off as u32) << 16;
            let base = (g.cp[0xa0 + i] & 0x3fff_ffff) as usize;
            w[1] = texture_offset(base, 1).map_or(0, |at| (SCENE * 4 + at) as u32);
            w[2] = g.cp[0xb0 + i] & 255;
            off += attr.bytes();
        }
        words[36] = g.cp[0x50] & 0x1ff;
        let place = self.batch.words.len() as u32;
        self.batch.words.extend_from_slice(&words);
        place
    }
    /// Describes what has changed since the last draw. False if nothing can be seen.
    fn prepare(&mut self, g: &Gx, attrs: &[Attr; 13], ram: Mem<'_>) -> bool {
        if self.batch.words.len() + ROOM * 2 > LOOSE {
            self.flush()
        }
        while self.dirty != 0 {
            let batch = self.number;
            for (i, (bit, part)) in CHUNKS.into_iter().enumerate() {
                if self.dirty & bit != 0 {
                    self.at.chunks[i] = self.batch.words.len() as u32;
                    self.batch.words.extend_from_slice(&g.xf[part]);
                }
            }
            if self.dirty & FORMAT != 0 {
                self.at.format = self.format(g, attrs);
            }
            if self.dirty & PROGRAM != 0 {
                let program = Program::build(g);
                let cull = g.bp[0] >> 14 & 3;
                let known = self.last.as_ref().filter(|l| l.0 == program);
                let known = known.filter(|_| self.cull == cull);
                let (place, draw) = match known {
                    Some(&(_, place, draw)) => (place, draw),
                    None => self.material(&program, ram, &g.tlut, cull),
                };
                if self.number != batch {
                    // A new batch started, and knows nothing yet.
                    continue;
                }
                self.last = Some((program, place, draw));
                self.cull = cull;
                self.draw = draw;
            }
            let shift = g.bp[0x59];
            if self.dirty & PLACE != 0 {
                let (a, b) = (g.bp[0x20], g.bp[0x21]);
                let clip = |bits: u32, offset: u32, limit: i32| {
                    if b == 0 {
                        return [0, limit as u32];
                    }
                    let s = |v: u32| ((v >> bits & 2047) as i32 - offset as i32).clamp(0, limit);
                    [s(a) as u32, (s(b) + 1).min(limit) as u32]
                };
                let [left, right] = clip(12, 2 * (shift & 1023), 640);
                let [top, bottom] = clip(0, 2 * (shift >> 10 & 1023), 528);
                self.scissor = [left, top, right, bottom];
            }
            let [x, y] = if shift == 0 {
                [342.; 2]
            } else {
                [shift & 1023, shift >> 10 & 1023].map(|v| (2 * v) as f32)
            };
            self.flat = g.xf[0x101a] == 0 || g.xf[0x1026] != 0;
            let place = self.last.as_ref().map_or(0, |l| l.1);
            let [a, b, c, d, e] = self.at.chunks;
            let params = [
                place,
                a,
                b,
                c,
                d,
                e,
                self.at.format,
                x.to_bits(),
                y.to_bits(),
                0,
                0,
                0,
            ];
            self.params = self.batch.words.len() as u32;
            self.batch.words.extend_from_slice(&params);
            self.dirty = 0;
        }
        let [left, top, right, bottom] = self.scissor;
        let key = self.draw.key.0;
        let never = key & (enhanced::TEST | 7 << 1) == enhanced::TEST;
        let writes = enhanced::RGB | enhanced::ALPHA | enhanced::WRITE | enhanced::COMPOSE;
        left < right && top < bottom && self.cull != 3 && !never && key & writes != 0
    }
    /// Draws vertices that are complete in one place.
    fn primitive(
        &mut self,
        g: &Gx,
        (kind, count, odd): (u8, usize, bool),
        spans: &[Option<(usize, usize)>; 12],
        source: Source,
        ram: Mem<'_>,
    ) {
        let made = triangles(kind, count);
        self.made.0 += made as u64;
        let Some(attrs) = &g.attributes else { return };
        let size = g.attribute_bytes;
        if made == 0 {
            return;
        }
        self.start(&g.efb, &g.depth);
        if self.batch.indices.len() + 3 * made > INDICES {
            self.flush()
        }
        let first = loop {
            let batch = self.number;
            if !self.prepare(g, attrs, ram) {
                return;
            }
            for (i, span) in spans.iter().enumerate() {
                let Some((low, high)) = *span else { continue };
                let stride = (g.cp[0xb0 + i] & 255) as usize;
                let at = (g.cp[0xa0 + i] & 0x3fff_ffff) as usize;
                let (from, mut to) = (at + low * stride, at + high * stride + attrs[i + 1].size);
                if !ram.holds(from, to - from) {
                    // An index without a vertex reaches far behind an array.
                    let end = if at < MEM2_BASE {
                        crate::RAM
                    } else {
                        MEM2_BASE + crate::wii::MEM2
                    };
                    to = to.min(end);
                }
                if from >= to || self.ensure(from, to - from, ram).is_none() {
                    self.made.1 += 1;
                    return;
                }
            }
            let first = match source {
                Source::Loose => LOOSE * 4 + self.open.map_or(0, |open| open.start),
                Source::Guest(at) => match self.ensure(at, count * size, ram) {
                    Some(place) => place as usize,
                    None => return,
                },
            };
            if self.number == batch {
                break first as u32;
            }
        };
        self.triangles += made as u64;
        let mut params = self.params;
        let bytes = match source {
            Source::Loose => &self.batch.loose[first as usize - LOOSE * 4..],
            Source::Guest(at) => &ram[at..],
        };
        let alone = self.draw.key.composes() && self.composed < COMPOSED;
        let places = match alone && made <= FLAT {
            true => places(g, count, bytes, ram),
            false => None,
        };
        if self.scale > 1 && g.xf[0x1026] != 0 && made <= FLAT {
            let moved = close(&mut self.seams, g, (kind, count, odd), bytes, ram);
            if let Some(moved) = moved {
                let words = &mut self.batch.words;
                let table = words.len() as u32;
                words.extend(moved.as_flattened().iter().map(|v| v.to_bits()));
                let own = words.len() as u32;
                words.extend_from_within(params as usize..params as usize + 9);
                words.extend([table, first, size as u32]);
                params = own;
            }
        }
        let start = self.batch.indices.len() as u32;
        let list = &mut self.batch.indices;
        list.reserve(3 * made);
        corners(kind, count as u32, odd, |v| {
            list.extend_from_slice(&v.map(|i| first + i * size as u32))
        });
        let [left, top, right, bottom] = self.scissor;
        let area = u64::from(right - left) * u64::from(bottom - top);
        let pixels = if self.flat && made <= 4 {
            area / 4
        } else {
            (100 * made as u64).min(area)
        };
        if alone {
            // Draws that read the target have to see what the shape before did.
            let each = if kind & 0xf0 == 0x80 { 6 } else { 3 };
            let split = places.is_some() && self.composed + 3 * made / each <= COMPOSED;
            let each = if split { each } else { 3 * made };
            for at in (0..3 * made).step_by(each) {
                let shape = &self.batch.indices[start as usize + at..][..each];
                let scissor = places.as_ref().map_or(self.scissor, |places| {
                    let place = |&i: &u32| places[(i - first) as usize / size];
                    bounds(self.scissor, shape.iter().map(place))
                });
                if scissor[0] >= scissor[2] || scissor[1] >= scissor[3] {
                    continue;
                }
                self.composed += 1;
                self.batch.ops.push(Op::Draw(Run {
                    draw: self.draw,
                    params,
                    scissor,
                    first: start + at as u32,
                    count: each as u32,
                    pixels,
                }));
            }
            return;
        }
        match self.batch.ops.last_mut() {
            Some(Op::Draw(run)) if run.params == params => {
                run.count += 3 * made as u32;
                run.pixels += pixels;
            }
            _ => self.batch.ops.push(Op::Draw(Run {
                draw: self.draw,
                params,
                scissor: self.scissor,
                first: start,
                count: 3 * made as u32,
                pixels,
            })),
        }
    }
    /// Textures and palettes may have changed.
    pub fn recheck(&mut self) {
        self.palettes.clear();
        self.last = None;
        self.dirty |= PROGRAM;
    }
    /// Draws use this vertex format from now on.
    pub fn kind(&mut self, format: u8) {
        if self.vat != format {
            self.vat = format;
            self.dirty |= FORMAT;
        }
    }
    /// The next vertices come through the FIFO.
    pub fn begin(&mut self, kind: u8, count: usize, size: usize, odd: bool) {
        // The host can start with what there is.
        if self.batch.ops.len() >= PREFIX {
            self.flush()
        }
        if self.batch.loose.len() + count * size > (SCENE - LOOSE) * 4 {
            self.flush()
        }
        self.open = Some(Open {
            kind,
            odd,
            start: self.batch.loose.len(),
            count,
            size,
        });
    }
    /// Takes bytes of the unfinished draw. Returns those that follow it, and the number
    /// of vertices that are missing.
    pub fn vertices<'a>(&mut self, g: &Gx, bytes: &'a [u8], ram: Mem<'_>) -> (&'a [u8], usize) {
        let Some(open) = self.open else {
            return (bytes, 0);
        };
        let total = open.count * open.size;
        let have = self.batch.loose.len() - open.start;
        let (now, rest) = bytes.split_at(bytes.len().min(total - have));
        self.batch.loose.extend_from_slice(now);
        let have = have + now.len();
        if have < total {
            return (rest, open.count - have / open.size);
        }
        self.finish(g, open, open.count, ram);
        self.open = None;
        (rest, 0)
    }
    fn finish(&mut self, g: &Gx, open: Open, count: usize, ram: Mem<'_>) {
        let Some(attrs) = &g.attributes else { return };
        let bytes = &self.batch.loose[open.start..][..count * open.size];
        let spans = spans(attrs, bytes, open.size);
        self.primitive(g, (open.kind, count, open.odd), &spans, Source::Loose, ram);
    }
    /// Vertices in the memory of the guest.
    pub fn listed(&mut self, g: &Gx, kind: u8, at: usize, count: usize, ram: Mem<'_>) {
        if self.batch.ops.len() >= PREFIX {
            self.flush()
        }
        let size = g.attribute_bytes;
        let (Some(attrs), Some(bytes)) = (&g.attributes, ram.get(at..at + count * size)) else {
            return;
        };
        let spans = spans(attrs, bytes, size);
        self.primitive(g, (kind, count, false), &spans, Source::Guest(at), ram);
    }
    /// Whether vertices of a draw are missing.
    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }
    /// Draws the vertices that are there and starts again behind them. Returns the
    /// bytes of the vertices that the rest still needs, those of an incomplete one, and
    /// whether the next triangle of a strip is an odd one.
    pub fn split(&mut self, g: &Gx, ram: Mem<'_>) -> Option<(Vec<u8>, Vec<u8>, bool)> {
        let open = self.open?;
        let bytes = self.batch.loose[open.start..].to_vec();
        let have = bytes.len() / open.size;
        self.finish(g, open, have, ram);
        let vertex = |i: usize| i * open.size..(i + 1) * open.size;
        let kept: Vec<usize> = match open.kind & 0xf8 {
            0x80 | 0x88 => (have / 4 * 4..have).collect(),
            0x90 => (have / 3 * 3..have).collect(),
            0xa0 if have > 1 => vec![0, have - 1],
            _ => (have.saturating_sub(2)..have).collect(),
        };
        let odd = open.odd ^ (have > 2 && have % 2 != 0);
        let whole: Vec<u8> = kept
            .iter()
            .flat_map(|&i| &bytes[vertex(i)])
            .copied()
            .collect();
        let part = bytes[have * open.size..].to_vec();
        let count = open.count - have + kept.len();
        self.open = None;
        self.begin(open.kind, count, open.size, odd);
        self.batch.loose.extend_from_slice(&whole);
        self.batch.loose.extend_from_slice(&part);
        Some((whole, part, odd))
    }
    /// The stored colors have to be read in the other format from now on.
    pub fn review(&mut self, efb: &[u32], depth: &[u32], eight: bool) {
        self.start(efb, depth);
        self.batch.ops.push(Op::Review(Key::review(eight)));
    }
    pub fn clear(
        &mut self,
        (efb, depth): (&[u32], &[u32]),
        [x, y, w, h]: [usize; 4],
        color: u32,
        z: u32,
        keep: u32,
    ) {
        self.start(efb, depth);
        let params = self.batch.words.len() as u32;
        self.batch.words.extend([color, z]);
        self.batch.ops.push(Op::Clear {
            key: Key::wipe(keep),
            rect: [x, y, x + w, y + h].map(|v| v as u32),
            params,
        });
    }

    // Copies.

    pub fn copy(&mut self, (efb, depth): (&[u32], &[u32]), t: &Transfer, ram: Mem<'_>) {
        let there = |rows: usize| {
            let len = (rows - 1) * t.stride + t.row;
            ram.holds(t.dest, len)
                && texture_offset(t.dest, len).is_some_and(|at| at + len <= self.shadow.len())
        };
        let rows = (1..=t.rows).rev().find(|&n| there(n)).unwrap_or(0);
        if rows == 0 || t.row == 0 {
            return;
        }
        self.settle_writes(ram);
        self.start(efb, depth);
        // The next draw may sample it.
        self.last = None;
        self.dirty |= PROGRAM;
        let k = self.scale;
        let [x, y, w, h] = t.rect.map(|v| v as u32);
        let words = (t.row / 4) as u32;
        let at = SCENE + texture_offset(t.dest, t.row).unwrap() / 4;
        let native = [
            x,
            y,
            w,
            h,
            t.format,
            t.step as u32,
            words,
            t.pixel_format,
            at as u32,
            0,
            (t.stride / 4) as u32,
        ];
        self.pack(&native, k, [words.div_ceil(64), rows as u32], To::Mirror);
        let parts: Vec<_> = if t.stride == t.row {
            vec![t.dest..t.dest + rows * t.row]
        } else {
            (0..rows)
                .map(|i| t.dest + i * t.stride..t.dest + i * t.stride + t.row)
                .collect()
        };
        for r in &parts {
            self.drop_early(r);
            cut(&mut self.pending, r);
            self.pending.push(r.clone());
            if let Some(space) = &self.space {
                space.redrawn(r.start, r.len());
            }
            let start = texture_offset(r.start, r.len()).unwrap();
            for page in Self::pages(r) {
                let first = page << SHIFT;
                let (from, to) = (start.max(first), (start + r.len()).min(first + PAGE));
                self.used(page, from - first, to - first);
                if let Some(space) = &self.space {
                    space.set_ahead(page, true);
                    if to - from == PAGE {
                        space.set_mirrored(page)
                    }
                }
            }
        }
        // The same at the scale of the picture, for draws that sample it.
        let range = parts[0].start..parts.last().unwrap().end;
        if k > 1 && t.stride >= t.row {
            let able = t.format != 16;
            if let Some(place) = self.details.store(t.dest, [t.row, rows, t.stride], able) {
                let [x, y, w, h] = [x, y, w, h].map(|v| v * k);
                let words = words * k;
                let place = place as u32 / 4;
                let params = [
                    x,
                    y,
                    w,
                    h,
                    t.format,
                    t.step as u32,
                    words,
                    t.pixel_format,
                    place,
                    0,
                    (t.stride / 4) as u32 * k,
                ];
                let groups = [words.div_ceil(64), rows as u32 * k];
                self.pack(&params, 1, groups, To::Details);
            }
        } else {
            self.details.touch(&range);
        }
        if parts.len() == 1
            && let Some(left) = self.eager.get_mut(&t.dest)
        {
            *left -= 1;
            if *left == 0 {
                self.eager.remove(&t.dest);
            }
            self.request(parts[0].clone());
            self.flush();
        }
    }
    /// Keeps the picture of a display copy that was just made.
    pub fn capture(
        &mut self,
        dest: usize,
        stride: usize,
        [x, y, width, rows, step]: [usize; 5],
        alias: u32,
    ) {
        let old = self
            .pictures
            .iter()
            .position(|p| p.dest == dest)
            .and_then(|i| self.pictures.remove(i));
        if !width.is_multiple_of(2) || stride != width * 2 || rows > crate::video::H {
            return;
        }
        // EFB rows a display copy reads for `n` XFB rows (n >= 1).
        let read = |n: usize| (((n - 1) * step) >> 8) + 1;
        // Boot code can build one XFB from several EFB copies, each band continuing the
        // rows of the one before (the IPL uses two). Put this band's scaled rows under
        // the earlier band so that one image covers the whole picture. The bands must fit
        // one EFB together: adjacent XFBs of successive frames do not, and stay separate.
        let band = self.pictures.iter().rposition(|p| {
            let [px, py, pstep, view] = p.image.rect;
            let r = dest.wrapping_sub(p.dest) / stride;
            dest > p.dest
                && (dest - p.dest).is_multiple_of(stride)
                && p.pairs.is_none()
                && p.width == width
                && px as usize == x
                && pstep as usize == step
                && view == alias
                && r <= p.rows
                && (r * step).is_multiple_of(256)
                && py as usize + ((r * step) >> 8) + read(rows) <= EFB_ROWS
                && y + read(rows) <= EFB_ROWS
        });
        // A few rows cannot be a picture by themselves. Keeping them would push out the
        // copy the VI is still showing.
        if band.is_none() && rows < 16 {
            return;
        }
        let first = band.and_then(|i| self.pictures.remove(i));
        let start = first.as_ref().map_or(dest, |p| p.dest);
        let total = (dest - start) / stride + rows;
        let size = scaled_bytes(self.scale);
        let create = || {
            Arc::new(self.gpu.device.create_buffer(&BufferDescriptor {
                label: Some("Enhanced scanout"),
                size,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }))
        };
        // Whoever shows a picture keeps it until its commands are in the queue. Reuse an
        // old buffer only without such a user.
        let (buffer, old, rect, [y, at, count]) = if let Some(first) = first {
            let shared = Arc::strong_count(&first.image.buffer) != 1;
            let buffer = if shared {
                create()
            } else {
                first.image.buffer.clone()
            };
            let at = first.image.rect[1] as usize + (((dest - start) / stride * step) >> 8);
            let old = shared.then_some(first.image.buffer);
            (buffer, old, first.image.rect, [y, at, read(rows)])
        } else {
            let buffer = old
                .map(|p| p.image.buffer)
                .filter(|b| Arc::strong_count(b) == 1)
                .unwrap_or_else(create);
            let rect = [x as u32, y as u32, step as u32, alias];
            (buffer, None, rect, [0, 0, EFB_ROWS])
        };
        self.batch.ops.push(Op::Picture {
            to: buffer.clone(),
            old,
            y: y as u32,
            at: at as u32,
            rows: count as u32,
        });
        self.flush();
        let (submitted, ready) = sync_channel(1);
        self.submit.run(move || {
            let _ = submitted.send(());
        });
        if self.pictures.len() == 3 {
            self.pictures.pop_front();
        }
        self.pictures.push_back(Picture {
            dest: start,
            width,
            rows: total,
            image: Image {
                buffer,
                capture: Arc::new(()),
                rect,
            },
            ready,
            pairs: None,
        });
    }
    /// Whether the GPU has these rows of a picture and nobody else has touched them.
    pub fn shows(&mut self, at: usize, width: usize, rows: usize, ram: Mem<'_>) -> bool {
        self.settle_writes(ram);
        let range = at..at + rows * width * 2;
        self.pictures
            .iter()
            .any(|p| p.dest == at && p.width == width && p.rows >= rows && p.pairs.is_none())
            && {
                let mut rest = vec![range];
                for r in &self.pending {
                    cut(&mut rest, r);
                }
                rest.is_empty()
            }
    }
    pub fn scanout(&self, v: &Scanout) -> Option<Image> {
        let same = |p: &&Picture| {
            p.dest == v.address
                && p.width == v.width
                && match &p.pairs {
                    Some(pairs) => !v.skipped && pairs.starts_with(&v.pairs),
                    None => v.skipped && p.rows >= v.height,
                }
        };
        self.pictures.iter().rev().find(same).map(|p| {
            // The presenter submits on its own.
            let _ = p.ready.recv();
            p.image.clone()
        })
    }
    /// The recorded copies next to a scanout, for GCX_TRACE_SCANOUT.
    pub fn scanout_trace(&self, v: &Scanout) -> String {
        let mut line = format!("vi {:08x} {}x{}", v.address, v.width, v.height);
        for p in &self.pictures {
            let state = if p.pairs.is_some() { "landed" } else { "live" };
            line += &format!(" | {state} {:08x} w{} rows {}", p.dest, p.width, p.rows);
        }
        line
    }
}
