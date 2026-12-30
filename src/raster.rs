//! Ordered 8x8 compute rasterizer. The CPU bins projected triangles. Each lane
//! owns one EFB pixel and applies every covering primitive in FIFO order.
use crate::{
    gx::software,
    material::{self, HEADER, Material, Program, RECORD, STAGE, layout},
    mem::{Mem, MemMut},
    video::MAX_SCALE,
};
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering::Relaxed},
        mpsc::{Receiver, sync_channel},
    },
};
use submit::{Pool, Submitter};
use wgpu::*;
#[path = "detail.rs"]
mod detail;
#[path = "enhanced.rs"]
mod enhanced;
#[path = "paint.rs"]
pub(crate) mod paint;
#[path = "shape.rs"]
mod shape;
#[path = "submit.rs"]
mod submit;
#[path = "tiles.rs"]
mod tiles;
#[path = "xf.rs"]
mod xf;
const EFB_ROWS: usize = 528;
const PIXELS: usize = 640 * EFB_ROWS;
const TILES: usize = PIXELS / 64;
const SCENE: usize = 8 * 1024 * 1024;
const REFS: usize = 2 * 1024 * 1024;
// Words in front of the tile lists: their offsets, the clear rectangle,
// color and depth and the enhanced scale.
const HEAD: usize = TILES + 1 + 4 + 1;

// Bytes of the enhanced color plane at scale `k`.
fn scaled_bytes(k: u32) -> u64 {
    (PIXELS * 4) as u64 * u64::from(k) * u64::from(k)
}

// The enhanced target has a texture per plane, and display copies keep the
// color plane in a storage buffer. Return the largest scale whose allocations
// fit the device limits.
fn supported_scale(limits: &Limits) -> u32 {
    let dimension = limits.max_texture_dimension_2d;
    let binding = u64::from(limits.max_storage_buffer_binding_size);
    (2..=MAX_SCALE)
        .rev()
        .find(|&k| {
            let bytes = scaled_bytes(k);
            640 * k <= dimension
                && 528 * k <= dimension
                && bytes <= limits.max_buffer_size
                && bytes <= binding
        })
        .unwrap_or(1)
}

struct Rows {
    lo: u32,
    hi: u32,
}
impl Rows {
    fn empty() -> Self {
        Self { lo: 528, hi: 0 }
    }
    fn include(&mut self, a: u32, b: u32) {
        self.lo = self.lo.min(a >> 16);
        self.hi = self.hi.max(b >> 16)
    }
    // A copy in the middle may leave two dirty bands. Retaining the
    // enclosing range is conservative and never loses unobserved writes.
    fn consume(&mut self, request: &std::ops::Range<u32>) -> std::ops::Range<usize> {
        let start = self.lo.max(request.start);
        let end = self.hi.min(request.end);
        if start >= end {
            return 0..0;
        }
        if start == self.lo {
            self.lo = end;
        }
        if end == self.hi {
            self.hi = start;
        }
        if self.lo >= self.hi {
            *self = Self::empty();
        }
        start as usize * 640..end as usize * 640
    }
    fn overlaps(&self, request: &std::ops::Range<u32>) -> bool {
        self.lo.max(request.start) < self.hi.min(request.end)
    }
}
/// An EFB copy the shader can encode.
pub struct Transfer {
    pub rect: [usize; 4],
    pub step: usize,
    pub format: u32,
    pub pixel_format: u32,
    pub stride: usize,
    pub dest: usize,
    pub len: usize,
}
/// A copy the GPU has queued but guest RAM does not hold yet. The matching
/// texture memory on the GPU is already current for later draws.
struct Landing {
    range: std::ops::Range<usize>,
    buffer: Buffer,
    submission: Receiver<SubmissionIndex>,
    /// For display copies, RAM at the time of the copy.
    before: Option<Vec<u8>>,
}

/// What the submission thread needs to encode a batch.
struct Gpu {
    device: Device,
    queue: Queue,
    pipeline: ComputePipeline,
    group: BindGroup,
    pack: ComputePipeline,
    pack_group: BindGroup,
    params: Buffer,
    packed: Buffer,
    scene: Buffer,
    bin: Buffer,
    fb: Buffer,
    staging: Buffer,
}
struct Draw {
    /// Tiles to shade.
    groups: [u32; 2],
    clear: Option<[u32; 4]>,
    index: tiles::Packed,
    /// Words from `from` on go to byte `at` of the scene buffer.
    scene: Arc<Vec<u32>>,
    from: usize,
    at: u64,
    xf: Option<xf::Batch>,
    enhanced: Option<(
        Arc<enhanced::Target>,
        Arc<Mutex<enhanced::Pipelines>>,
        enhanced::Runs,
        Vec<u32>,
    )>,
}

pub struct Engine {
    // Dropped first, so that no batch outlives the engine.
    submit: Submitter,
    gpu: Arc<Gpu>,
    scene_pool: Pool,
    index_pool: Pool,
    /// The scene of a batch whose readback is pending.
    sent: Option<Arc<Vec<u32>>>,
    pub(crate) xf: Option<xf::Transform>,
    landings: Vec<Landing>,
    idle: Vec<Buffer>,
    /// Reused lists for `Landing::before`.
    below: Vec<Vec<u8>>,
    device: Device,
    enhanced: Option<(Arc<Mutex<enhanced::Pipelines>>, enhanced::Progress)>,
    runs: enhanced::Runs,
    /// Structures of draw programs with a shader of their own.
    shapes: Option<shape::Shapes>,
    scale: u32,
    max_scale: u32,
    denied_scale: Option<u32>,
    scale_note: Option<String>,
    scaled: Option<Scaled>,
    resident: bool,
    clear: Option<[u32; 4]>,
    pub(crate) overwritten: [u32; 2],
    data: Vec<u32>,
    uploaded: usize,
    tiles: tiles::Tiles,
    prims: Vec<usize>,
    refs: usize,
    pub hardware_triangles: u64,
    batch_tiles: [u32; 2],
    color_rows: Rows,
    depth_rows: Rows,
    textures: HashMap<(u32, usize), u32>,
    // Large textures keep a fixed byte address above the transient scene.
    // The host shadow mirrors queued writes and is never guest state.
    texture_ram: Vec<u8>,
    sampled: Vec<std::ops::Range<usize>>,
    last: Option<(Program, u32, enhanced::Draw)>,
    pub elapsed_ns: u64,
    pub wait_ns: u64,
    pub readback_bytes: u64,
    pub upload_bytes: Arc<AtomicU64>,
    pub batches: u64,
    pub rendered: u64,
    pub failed: bool,
    pub fault: Option<String>,
}
fn mark_video_planes(m: &mut [u32]) {
    let count = m[7] as usize;
    if count < 3 {
        return;
    }
    let mut planes = [(0usize, 0u32, 0u32); 3];
    let mut n = 0;
    for i in 0..count {
        let j = HEADER + STAGE * i;
        if m[j + 5] == u32::MAX {
            continue;
        }
        let desc = m[j + 3];
        // Behind an indirect lookup, texels that are neighbours in the picture may lie
        // anywhere in the plane.
        if n == 3 || m[j + 1] >> 24 != 0 || (desc >> 20) & 15 != 1 || m[j + 4] & 15 != 0 {
            return;
        }
        planes[n] = (j, (desc & 1023) + 1, ((desc >> 10) & 1023) + 1);
        n += 1;
    }
    if n != 3 {
        return;
    }
    planes.sort_unstable_by_key(|v| v.1);
    let [(_, a, b), (_, c, d), (_, w, h)] = planes;
    if w >= 160 && h >= 120 && a == c && b == d && w == 2 * a && h == 2 * b {
        for (j, _, _) in planes {
            m[j] |= 1 << 25;
        }
    }
}

#[test]
fn planar_filter_requires_matched_chroma_planes() {
    let mut m = [0; HEADER + 3 * STAGE];
    let [a, b, c] = [0, 1, 2].map(|i| HEADER + i * STAGE);
    m[7] = 3;
    m[a + 3] = (1 << 20) | (239 << 10) | 319;
    m[b + 3] = (1 << 20) | (119 << 10) | 159;
    m[c + 3] = m[b + 3] + 1;
    mark_video_planes(&mut m);
    assert_eq!(m[a] | m[b] | m[c], 0);
    m[c + 3] = m[b + 3];
    m[b + 1] = 8 << 24;
    mark_video_planes(&mut m);
    assert_eq!(m[a] | m[b] | m[c], 0);
    m[b + 1] = 0;
    mark_video_planes(&mut m);
    assert_eq!(m[a] & m[b] & m[c], 1 << 25);
}

fn texture_offset(addr: usize, len: usize) -> Option<usize> {
    if addr >= crate::mem::MEM2_BASE {
        let at = addr - crate::mem::MEM2_BASE;
        (at.checked_add(len)? <= crate::wii::MEM2).then_some(crate::RAM + at)
    } else {
        (addr.checked_add(len)? <= crate::RAM).then_some(addr)
    }
}
#[test]
fn texture_cache_banks_are_disjoint() {
    use crate::{RAM, mem::MEM2_BASE, wii::MEM2};
    assert_eq!(texture_offset(RAM - 4, 4), Some(RAM - 4));
    assert_eq!(texture_offset(RAM - 4, 8), None);
    assert_eq!(texture_offset(MEM2_BASE, 4), Some(RAM));
    assert_eq!(
        texture_offset(MEM2_BASE + MEM2 - 4, 4),
        Some(RAM + MEM2 - 4)
    );
    assert_eq!(texture_offset(MEM2_BASE + MEM2 - 4, 8), None);
}
impl Engine {
    pub fn create(device: &Device, queue: &Queue, wii: bool) -> Self {
        let module = |source: &'static str| {
            device.create_shader_module(ShaderModuleDescriptor {
                label: None,
                source: ShaderSource::Wgsl(source.into()),
            })
        };
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("GX ordered tiles"),
            layout: None,
            module: &module(concat!(
                include_str!("raster.wgsl"),
                include_str!("general.wgsl"),
                "fn word(i:u32)->u32 {return scene[i];}
                fn enlarged()->bool {return false;}"
            )),
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |words, usage| {
            device.create_buffer(&BufferDescriptor {
                label: None,
                size: (words * 4) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = BufferUsages::STORAGE | BufferUsages::COPY_DST;
        // Keep an exact shadow for both Wii memory banks without allocating
        // the physical address gap. Fall back to inline uploads on small devices.
        let size = crate::RAM + crate::wii::MEM2;
        let limits = device.limits();
        let texture_bytes = if wii
            && (SCENE * 4 + size) as u64
                <= limits
                    .max_buffer_size
                    .min(limits.max_storage_buffer_binding_size as u64)
        {
            size
        } else {
            crate::RAM
        };
        let scene = buffer(SCENE + texture_bytes / 4, storage);
        let bin = buffer(REFS + HEAD, storage | BufferUsages::COPY_SRC);
        let fb = buffer(2 * PIXELS, storage | BufferUsages::COPY_SRC);
        let staging = buffer(2 * PIXELS, BufferUsages::COPY_DST | BufferUsages::MAP_READ);
        let group = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: scene.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: bin.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: fb.as_entire_binding(),
                },
            ],
        });
        let pack = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("GX copy encoder"),
            layout: None,
            module: &module(concat!(
                include_str!("efb_copy.wgsl"),
                "@group(0) @binding(1) var<storage,read> native:array<u32>;
                fn stored(at:vec2u)->u32 {return native[at.y*640u+at.x];}
                fn deep(at:vec2u)->u32 {return native[337920u+at.y*640u+at.x];}"
            )),
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let params = buffer(12, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let packed = buffer(PIXELS, BufferUsages::STORAGE | BufferUsages::COPY_SRC);
        let pack_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Native EFB copy"),
            layout: &pack.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: fb.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: packed.as_entire_binding(),
                },
            ],
        });
        Self {
            xf: if std::env::var_os("GCX_GPU_XF").as_deref() == Some(std::ffi::OsStr::new("1")) {
                Some(xf::Transform::new(device, &scene, false))
            } else {
                (std::env::var_os("GCX_GPU_LIGHT").as_deref() != Some(std::ffi::OsStr::new("0")))
                    .then(|| xf::Transform::new(device, &scene, true))
            },
            landings: Vec::new(),
            idle: Vec::new(),
            below: Vec::new(),
            texture_ram: vec![0; texture_bytes],
            sampled: Vec::new(),
            device: device.clone(),
            enhanced: None,
            runs: Default::default(),
            shapes: None,
            submit: Submitter::new(),
            gpu: Arc::new(Gpu {
                device: device.clone(),
                queue: queue.clone(),
                pipeline,
                group,
                pack,
                pack_group,
                params,
                packed,
                scene,
                bin,
                fb,
                staging,
            }),
            scene_pool: Default::default(),
            index_pool: Default::default(),
            sent: None,
            scale: 1,
            max_scale: supported_scale(&device.limits()),
            denied_scale: None,
            scale_note: None,
            scaled: None,
            resident: false,
            clear: None,
            overwritten: [0; 2],
            data: Vec::new(),
            uploaded: 0,
            tiles: tiles::Tiles::new(),
            prims: Vec::new(),
            refs: 0,
            hardware_triangles: 0,
            batch_tiles: [0; 2],
            color_rows: Rows::empty(),
            depth_rows: Rows::empty(),
            textures: HashMap::new(),
            last: None,
            elapsed_ns: 0,
            wait_ns: 0,
            readback_bytes: 0,
            upload_bytes: Default::default(),
            batches: 0,
            rendered: 0,
            failed: false,
            fault: None,
        }
    }
    // Freeze texture contents while guest RAM is still at the draw's version.
    // A cache invalidation retires bindings without discarding earlier draws.
    pub fn reset_program(&mut self) {
        self.last = None
    }
    pub fn invalidate(&mut self) {
        self.textures.clear();
        self.last = None
    }
    fn material(
        &mut self,
        s: &Program,
        ram: Mem<'_>,
        tlut: &[u8],
    ) -> Option<(u32, enhanced::Draw)> {
        if let Some((last, offset, draw)) = &self.last
            && last == s
        {
            return Some((*offset, *draw));
        }
        let mut m = s.0;
        if let Some((keep, flip)) = s.logic_masks() {
            // The texture scale and Z bias are unused for this program.
            m[5] |= material::LOGIC;
            m[HEADER + 6] = keep;
            m[12] = flip;
        }
        // Only enhance the display pass for planar 4:2:0 video. Detect
        // two half-size chroma textures and a full-size intensity plane
        // independent of TEV stage order, addresses or disc identity.
        if self.scale > 1 {
            mark_video_planes(&mut m);
        }
        let tail = crate::material::direct_words(&m);
        let words = crate::material::program_words(&m);
        for d in (HEADER..HEADER + STAGE * m[7] as usize)
            .step_by(STAGE)
            .chain((tail..words).step_by(8))
        {
            let desc = m[d + 3];
            let base = m[d + 5];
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
                let key = (0x80000000 | at as u32, size);
                let ptr = if let Some(&v) = self.textures.get(&key) {
                    v
                } else {
                    if self.data.len() + size / 4 + m.len() + RECORD > SCENE {
                        return None;
                    }
                    let ptr = (self.data.len() * 4) as u32;
                    let len = size.min(tlut.len() - at);
                    self.data.extend(
                        tlut[at..at + len]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&v| u32::from_le_bytes(v)),
                    );
                    self.data.resize(self.data.len() + (size - len) / 4, 0);
                    self.textures.insert(key, ptr);
                    ptr
                };
                m[d + 4] = m[d + 4] & 63 | ptr << 6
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
            if let Some(idx) = self.textures.get(&(base, len)) {
                m[d + 5] = *idx;
                continue;
            }
            if self.data.len() + len / 4 + m.len() + RECORD > SCENE {
                return None;
            }
            let addr = base as usize;
            let queued = self.awaits(&(addr..addr + len));
            if (len >= 256 || queued)
                && addr.is_multiple_of(4)
                && let Some(bytes) = ram.get(addr..addr + len)
            {
                if let Some(ptr) = self.cached_texture(addr, bytes) {
                    self.textures.insert((base, len), ptr);
                    m[d + 5] = ptr;
                    continue;
                }
                if queued {
                    // Only the GPU has these bytes. The caller submits the
                    // earlier draws, which retires their texture versions.
                    return None;
                }
            }
            let ptr = self.data.len() as u32 * 4;
            if let Some(bytes) = ram.get(addr..addr + len) {
                self.data.extend(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| u32::from_le_bytes(b)),
                );
            } else {
                self.data.resize(self.data.len() + len / 4, 0);
            }
            m[d + 5] = ptr;
            self.textures.insert((base, len), ptr);
        }
        if self.data.len() + m.len() + 16 + RECORD > SCENE {
            return None;
        }
        let enlarged = self.enlarge(&s.0, &mut m);
        let offset = self.data.len() as u32;
        let key = enhanced::Key::of(&m).sampling(enlarged);
        let shape = match &mut self.shapes {
            Some(shapes) if self.scale > 1 && key.specializes() => shapes.number(&m[..words]),
            _ => 0,
        };
        let draw = enhanced::Draw { key, shape };
        self.data.extend_from_slice(&m[..words]);
        self.last = Some((*s, offset, draw));
        Some((offset, draw))
    }
    /// Point the stages which sample an unchanged EFB copy at its enlarged
    /// version. The addresses go in front of the program in reverse order.
    fn enlarge(&mut self, guest: &[u32], m: &mut [u32]) -> bool {
        let Some(s) = self.scaled.as_mut().filter(|s| !s.details.is_empty()) else {
            return false;
        };
        let count = m[7] as usize;
        let mut fine = [[0; 2]; 16];
        let mut any = false;
        for (i, fine) in fine[..count].iter_mut().enumerate() {
            let d = HEADER + i * STAGE;
            let (base, desc) = (guest[d + 5] as usize, guest[d + 3]);
            // Only textures in the shadow are known to match guest RAM.
            if guest[d + 5] == u32::MAX
                || texture_offset(base, 4).is_none_or(|at| m[d + 5] as usize != SCENE * 4 + at)
            {
                continue;
            }
            if let Some(at) = s.details.find(base, desc) {
                *fine = at;
                m[d] |= material::ENLARGED;
                any = true;
            }
        }
        if any {
            self.data.extend(
                fine[..count]
                    .iter()
                    .rev()
                    .flat_map(|&[at, part]| [part, at]),
            );
        }
        any
    }
    fn cached_texture(&mut self, addr: usize, bytes: &[u8]) -> Option<u32> {
        let at = texture_offset(addr, bytes.len())?;
        let shadow = self.texture_ram.get(at..at + bytes.len())?;
        // Exact comparison covers DMA, JIT stores, texture copies and
        // restored states, even if a game reuses part of a larger image.
        // Ranges of queued copies are already current on the GPU only.
        let mut stale = [(0, 0); 8];
        let mut n = 0;
        let mut i = 0;
        while i < bytes.len() {
            let here = addr + i;
            let mut end = bytes.len();
            let mut queued = false;
            for l in &self.landings {
                if l.range.contains(&here) {
                    queued = true;
                    end = end.min(l.range.end - addr);
                    break;
                }
                if l.range.start > here {
                    end = end.min(l.range.start.saturating_sub(addr));
                }
            }
            if !queued && shadow[i..end] != bytes[i..end] {
                *stale.get_mut(n)? = (i, end);
                n += 1;
            }
            i = end;
        }
        for &(i, end) in &stale[..n] {
            let range = at + i..at + end;
            if self
                .sampled
                .iter()
                .any(|r| r.start < range.end && range.start < r.end)
            {
                // An earlier primitive still needs the old version.
                return None;
            }
        }
        for &(i, end) in &stale[..n] {
            self.texture_ram[at + i..at + end].copy_from_slice(&bytes[i..end]);
            if let Some(s) = &mut self.scaled {
                s.details.touch(&(addr + i..addr + end));
            }
            let (gpu, new) = (self.gpu.clone(), bytes[i..end].to_vec());
            self.submit.run(move || {
                let at = (SCENE * 4 + at + i) as u64;
                gpu.queue.write_buffer(&gpu.scene, at, &new)
            });
            self.upload_bytes.fetch_add((end - i) as u64, Relaxed);
        }
        self.sampled.push(at..at + bytes.len());
        Some((SCENE * 4 + at) as u32)
    }
    /// Whether RAM in this range waits for a queued copy.
    pub fn awaits(&self, range: &std::ops::Range<usize>) -> bool {
        self.landings
            .iter()
            .any(|l| l.range.start < range.end && range.start < l.range.end)
    }
    #[cfg(test)]
    pub(crate) fn enable_transform(&mut self, lighting_only: bool) {
        self.xf = Some(xf::Transform::new(
            &self.device,
            &self.gpu.scene,
            lighting_only,
        ));
    }
    pub fn can_transform(&self) -> bool {
        self.last.is_some() && self.xf.as_ref().is_some_and(|x| x.has_room())
    }
    pub fn triangle_offset(&self) -> u32 {
        *self.prims.last().unwrap() as u32
    }
    /// Queue another triangle of the current draw with the same material.
    pub fn repeat(&mut self, tri: &[u32]) -> bool {
        let Some((_, offset, draw)) = self.last else {
            return false;
        };
        self.has_room() && self.bin_triangle(tri, offset, draw)
    }
    fn has_room(&self) -> bool {
        !self.failed
            && self.refs + self.prims.len() + TILES < REFS
            && self.data.len() + RECORD <= SCENE
    }
    pub fn enqueue(&mut self, tri: &[u32], mat: &Program, ram: Mem<'_>, tlut: &[u8]) -> bool {
        if !self.has_room() {
            return false;
        }
        let Some((offset, draw)) = self.material(mat, ram, tlut) else {
            return false;
        };
        self.bin_triangle(tri, offset, draw)
    }
    fn bin_triangle(&mut self, tri: &[u32], offset: u32, draw: enhanced::Draw) -> bool {
        let pos = self.data.len();
        if self.scale > 1 {
            self.runs
                .push(self.prims.len() as u32, draw, tri[21], tri[22]);
        }
        self.prims.push(pos);
        let flags = self.data[offset as usize + 5];
        let words = if flags & material::PROJECTIVE != 0 {
            RECORD
        } else if flags & material::UPPER_COORDS != 0 {
            69
        } else if flags & material::SECONDARY != 0 {
            45
        } else {
            24
        };
        self.data.extend_from_slice(&tri[..words]);
        self.data[pos + 23] = offset;
        let (a, b) = (tri[21], tri[22]);
        self.color_rows.include(a, b);
        if flags & 17 == 17 {
            self.depth_rows.include(a, b)
        }
        let x0 = (a & 65535) / 8;
        let x1 = (b & 65535).div_ceil(8);
        let y0 = (a >> 16) / 8;
        let y1 = (b >> 16).div_ceil(8);
        self.batch_tiles[0] = self.batch_tiles[0].max(x1);
        self.batch_tiles[1] = self.batch_tiles[1].max(y1);
        self.refs += ((x1 - x0) * (y1 - y0)) as usize;
        self.tiles.push(tri, pos);
        true
    }
    pub fn invalidate_frame(&mut self) {
        // Copies of an abandoned timeline still define the GPU's textures.
        self.land(None, true);
        self.color_rows = Rows::empty();
        self.depth_rows = Rows::empty();
        self.resident = false;
        self.clear = None;
        self.scaled = None
    }
    pub fn clear_rect(&mut self, [x, y, w, h]: [usize; 4], color: u32, z: u32) {
        // Multiple clears between submissions are rare. In that case the
        // next batch starts with the already-cleared host planes.
        if self.clear.is_some() {
            self.invalidate_frame()
        }
        if self.resident {
            self.clear = Some([
                (x | y << 16) as u32,
                ((x + w) | (y + h) << 16) as u32,
                color,
                z,
            ])
        }
    }
    /// Hand the pending batch to the submission thread. The last batch before
    /// a barrier gives its scene away, earlier ones keep it for later draws.
    fn dispatch(
        &mut self,
        efb: &mut [u32],
        depth: &mut [u32],
        color: &std::ops::Range<u32>,
        z_rows: &std::ops::Range<u32>,
        transfer: Option<(Transfer, Mem<'_>)>,
        last: bool,
    ) -> Result<(), String> {
        if self.scale > 1 && self.scaled.is_none() && self.denied_scale != Some(self.scale) {
            self.init_scaled(efb, depth)
        }
        // A copy into a texture also gets a version from the enhanced picture.
        let enlarged = transfer.as_ref().and_then(|(t, _)| {
            let s = self.scaled.as_mut()?;
            let depth = t.pixel_format & 7 == 3;
            let able = t.format != 16
                && !depth
                && self.enhanced.as_ref().is_some_and(|(_, p)| p.can_pack());
            let rows = t.len.div_ceil(t.stride);
            let at = s.details.store(t.dest, [t.stride, rows, t.stride], able)?;
            let k = s.target.k;
            let [x, y, w, h] = t.rect.map(|v| v as u32 * k);
            let words = t.stride as u32 / 4 * k;
            Some(enhanced::Enlarge {
                params: [
                    x,
                    y,
                    w,
                    h,
                    t.format,
                    t.step as u32,
                    words,
                    t.pixel_format,
                    at as u32 / 4,
                    0,
                    0,
                    0,
                ],
                groups: [words.div_ceil(64), (t.len / t.stride) as u32 * k],
            })
        });
        let planes = (!self.resident).then(|| (efb.to_vec(), depth.to_vec()));
        let clear = self.clear.take();
        let draw = (!self.prims.is_empty() || clear.is_some()).then(|| {
            // Dirty rows also track previous batches awaiting CPU reads.
            // Only primitives and clears in this submission need shading.
            let [mut cols, mut rows] = self.batch_tiles;
            if let Some([_, end, ..]) = clear {
                cols = cols.max((end & 65535).div_ceil(8));
                rows = rows.max((end >> 16).div_ceil(8));
            }
            let mut index = self.index_pool.take();
            index.resize(TILES + 1, 0);
            index.extend(clear.unwrap_or_default());
            index.push(self.scale);
            let index = self.tiles.pack(index);
            let from = self.uploaded;
            let scene = if last {
                std::mem::replace(&mut self.data, self.scene_pool.take())
            } else {
                let mut words = self.scene_pool.take();
                words.extend_from_slice(&self.data[from..]);
                words
            };
            let scaled = self.scaled.as_ref().zip(self.enhanced.as_ref());
            let enhanced = scaled.map(|(s, (pipelines, _))| {
                // A copy which clears its whole rectangle hides draws inside it.
                let [first, end] = self.overwritten;
                if enlarged.is_none()
                    && end != 0
                    && first == 0
                    && self.batch_tiles[0] * 8 <= end & 65535
                    && self.batch_tiles[1] * 8 <= end >> 16
                {
                    self.runs.clear();
                }
                self.hardware_triangles += self.prims.len() as u64;
                let mut prims = self.index_pool.take();
                prims.extend(self.prims.iter().map(|&p| p as u32));
                let runs = std::mem::take(&mut self.runs);
                (s.target.clone(), pipelines.clone(), runs, prims)
            });
            Draw {
                groups: [cols, rows],
                clear,
                index,
                scene: Arc::new(scene),
                from: if last { from } else { 0 },
                at: (from * 4) as u64,
                xf: self
                    .xf
                    .as_mut()
                    .and_then(|xf| xf.batch(self.scene_pool.take())),
                enhanced,
            }
        });
        let colors = self.color_rows.consume(color);
        let z = self.depth_rows.consume(z_rows);
        let color_bytes = (colors.len() * 4) as u64;
        let z_bytes = (z.len() * 4) as u64;
        let bytes = color_bytes + z_bytes;
        // Only a readback can fail in a way which still needs the scene.
        self.sent = draw
            .as_ref()
            .filter(|_| bytes != 0)
            .map(|d| d.scene.clone());
        let transfer = transfer.map(|(t, ram)| {
            let [x, y, w, h] = t.rect;
            let words = t.stride / 4;
            let size = (t.len as u64).next_power_of_two().max(4096);
            let buffer = self
                .idle
                .iter()
                .position(|b| b.size() == size)
                .map(|i| self.idle.swap_remove(i))
                .unwrap_or_else(|| {
                    self.device.create_buffer(&BufferDescriptor {
                        label: Some("EFB copy"),
                        size,
                        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    })
                });
            let (submitted, submission) = sync_channel(1);
            let range = t.dest..t.dest + t.len;
            self.landings.push(Landing {
                before: (t.format == 16).then(|| {
                    let mut old = self.below.pop().unwrap_or_default();
                    old.clear();
                    old.extend_from_slice(&ram[range.clone()]);
                    old
                }),
                range,
                buffer: buffer.clone(),
                submission,
            });
            let params = [
                x as u32,
                y as u32,
                w as u32,
                h as u32,
                t.format,
                t.step as u32,
                words as u32,
                t.pixel_format,
                0,
                0,
                0,
                0,
            ];
            let groups = [words.div_ceil(64) as u32, (t.len / t.stride) as u32];
            let at = (SCENE * 4 + texture_offset(t.dest, t.len).unwrap()) as u64;
            (params, groups, at, t.len as u64, buffer, submitted)
        });
        let enlarged = enlarged
            .zip(self.scaled.as_ref().zip(self.enhanced.as_ref()))
            .map(|(copy, (s, (pipelines, _)))| (copy, s.target.clone(), pipelines.clone()));
        self.resident = true;
        let gpu = self.gpu.clone();
        let (scene_pool, index_pool) = (self.scene_pool.clone(), self.index_pool.clone());
        let upload_bytes = self.upload_bytes.clone();
        let (z_start, color_start) = ((z.start * 4) as u64, (colors.start * 4) as u64);
        let (done, result) = sync_channel(1);
        self.submit.run(move || {
            let queue = &gpu.queue;
            let plane = (PIXELS * 4) as u64;
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            if let Some((color, depth)) = planes {
                queue.write_buffer(&gpu.fb, 0, bytemuck::cast_slice(&color));
                queue.write_buffer(&gpu.fb, plane, bytemuck::cast_slice(&depth));
            }
            if let Some(d) = draw {
                let scene = &d.scene[d.from..];
                let mut words = scene.len();
                queue.write_buffer(&gpu.scene, d.at, bytemuck::cast_slice(scene));
                scene_pool.release(d.scene);
                if let Some(xf) = d.xf {
                    xf.encode(queue, &mut encoder);
                    words += xf.data.len();
                    scene_pool.give(xf.data);
                }
                let mut index = d.index.wait();
                if let Some((.., prims)) = &d.enhanced {
                    index.extend_from_slice(prims);
                }
                queue.write_buffer(&gpu.bin, 0, bytemuck::cast_slice(&index));
                words += index.len();
                index_pool.give(index);
                upload_bytes.fetch_add(words as u64 * 4, Relaxed);
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&gpu.pipeline);
                    pass.set_bind_group(0, &gpu.group, &[]);
                    pass.dispatch_workgroups(d.groups[0], d.groups[1], 1);
                }
                // The picture shares the scene and tile buffers, so it has to
                // go ahead of the next queue write.
                if let Some((target, pipelines, runs, prims)) = d.enhanced {
                    let mut pipelines = pipelines.lock().unwrap();
                    target.encode(&mut encoder, &mut pipelines, d.clear, &runs);
                    index_pool.give(prims);
                }
            }
            if color_bytes != 0 {
                encoder.copy_buffer_to_buffer(&gpu.fb, color_start, &gpu.staging, 0, color_bytes);
            }
            if z_bytes != 0 {
                encoder.copy_buffer_to_buffer(
                    &gpu.fb,
                    plane + z_start,
                    &gpu.staging,
                    color_bytes,
                    z_bytes,
                )
            }
            if let Some((params, groups, at, bytes, buffer, _)) = &transfer {
                queue.write_buffer(&gpu.params, 0, bytemuck::cast_slice(params));
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&gpu.pack);
                    pass.set_bind_group(0, &gpu.pack_group, &[]);
                    pass.dispatch_workgroups(groups[0], groups[1], 1);
                }
                // Every draw of this batch has sampled its textures. Later
                // ones see the copy without a round trip through guest RAM.
                encoder.copy_buffer_to_buffer(&gpu.packed, 0, &gpu.scene, *at, *bytes);
                encoder.copy_buffer_to_buffer(&gpu.packed, 0, buffer, 0, *bytes);
            }
            if let Some((copy, target, pipelines)) = enlarged {
                let pipelines = pipelines.lock().unwrap();
                target.enlarge(queue, &mut encoder, &pipelines, &copy);
            }
            let id = queue.submit([encoder.finish()]);
            if let Some((.., bytes, buffer, submitted)) = transfer {
                buffer.slice(..bytes).map_async(MapMode::Read, |_| {});
                let _ = submitted.send(id.clone());
            }
            if bytes != 0 {
                let (mapped, map) = sync_channel(1);
                gpu.staging
                    .slice(..bytes)
                    .map_async(MapMode::Read, move |r| drop(mapped.send(r)));
                let _ = done.send((id, map));
            }
        });
        if bytes == 0 {
            return Ok(());
        }
        let wait = std::time::Instant::now();
        let (id, map) = result.recv().map_err(|_| "GPU submission failed")?;
        self.wait_ns += wait.elapsed().as_nanos() as u64;
        self.wait(id)?;
        map.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        self.readback_bytes += bytes;
        {
            let slice = self.gpu.staging.slice(..bytes);
            let mapped = slice.get_mapped_range().map_err(|e| e.to_string())?;
            let (rgb, values) = bytemuck::cast_slice(&mapped).split_at(colors.len());
            efb[colors].copy_from_slice(rgb);
            depth[z].copy_from_slice(values);
        }
        self.gpu.staging.unmap();
        if let Some(scene) = self.sent.take() {
            self.scene_pool.release(scene);
        }
        Ok(())
    }
    fn wait(&mut self, submission: SubmissionIndex) -> Result<(), String> {
        let wait = std::time::Instant::now();
        self.device
            .poll(PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|e| e.to_string())?;
        self.wait_ns += wait.elapsed().as_nanos() as u64;
        Ok(())
    }
    /// Store finished copies in guest RAM. The hardware promises them to the
    /// CPU from the next draw done or token on. Display copies can take until
    /// the end of the field, as only the video interface reads those. Without
    /// RAM the copies only reach the shadow of the GPU's texture memory.
    pub fn land(&mut self, mut ram: Option<&mut MemMut<'_>>, mut display: bool) {
        if self.landings.is_empty() || !display && self.landings.iter().all(|l| l.before.is_some())
        {
            return;
        }
        // Overlapping copies have to land in order.
        display |= self.landings.iter().enumerate().any(|(i, a)| {
            self.landings[..i].iter().any(|b| {
                a.before.is_some() != b.before.is_some()
                    && a.range.start < b.range.end
                    && b.range.start < a.range.end
            })
        });
        let begin = std::time::Instant::now();
        let (now, later): (Vec<_>, Vec<_>) = std::mem::take(&mut self.landings)
            .into_iter()
            .partition(|l| display || l.before.is_none());
        self.landings = later;
        let result = now
            .last()
            .unwrap()
            .submission
            .recv()
            .map_err(|_| "GPU submission failed".to_string())
            .and_then(|id| {
                self.wait_ns += begin.elapsed().as_nanos() as u64;
                self.wait(id)
            })
            .and_then(|()| {
                now.into_iter()
                    .try_for_each(|l| self.land_one(l, ram.as_deref_mut()))
            });
        if let Err(e) = result {
            self.failed = true;
            self.fault = Some(format!(
                "GPU readback failed ({e}). Reload a known good state before resuming."
            ));
        }
        self.elapsed_ns += begin.elapsed().as_nanos() as u64;
    }
    fn land_one(&mut self, l: Landing, ram: Option<&mut MemMut<'_>>) -> Result<(), String> {
        let len = l.range.len();
        {
            let data = l
                .buffer
                .slice(..len as u64)
                .get_mapped_range()
                .map_err(|e| e.to_string())?;
            let at = texture_offset(l.range.start, len).unwrap();
            self.texture_ram[at..at + len].copy_from_slice(&data);
            if let Some(ram) = ram {
                let dst = &mut ram[l.range.clone()];
                match &l.before {
                    // The CPU may have drawn on top of the new picture.
                    Some(before) if before[..] != dst[..] => {
                        for ((d, old), new) in dst
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .zip(before.as_chunks::<4>().0)
                            .zip(data.as_chunks::<4>().0)
                        {
                            if d == old {
                                *d = *new;
                            }
                        }
                    }
                    _ => dst.copy_from_slice(&data),
                }
                if let Some(s) = &mut self.scaled {
                    for c in &mut s.copies {
                        c.refresh(&l.range, ram.view());
                    }
                }
            }
        }
        self.readback_bytes += len as u64;
        l.buffer.unmap();
        self.idle.push(l.buffer);
        self.below.extend(l.before);
        Ok(())
    }
    /// Triangles worth a submission before the next copy barrier.
    pub const PREFIX: usize = 1536;
    // Start a large draw while the guest is still producing subsequent
    // geometry. Keep texture snapshots and LOD pointers live until the
    // original copy barrier. Only newly appended words need uploading.
    pub fn submit_prefix(&mut self, efb: &mut [u32], depth: &mut [u32], min: usize) {
        if self.failed || self.prims.len() < min {
            return;
        }
        let start = std::time::Instant::now();
        if let Err(e) = self.dispatch(efb, depth, &(0..0), &(0..0), None, false) {
            self.failed = true;
            self.fault = Some(e);
            return;
        }
        self.rendered += self.prims.len() as u64;
        self.batches += 1;
        self.elapsed_ns += start.elapsed().as_nanos() as u64;
        self.uploaded = self.data.len();
        self.clear_bins();
    }
    pub fn discard(&mut self) {
        self.data.clear();
        self.uploaded = 0;
        self.sampled.clear();
        self.overwritten = [0; 2];
        self.invalidate();
        self.clear_bins();
    }
    fn clear_bins(&mut self) {
        self.prims.clear();
        self.runs.clear();
        self.batch_tiles = [0; 2];
        if let Some(xf) = &mut self.xf {
            xf.reset()
        }
        self.refs = 0;
        self.tiles.clear()
    }
    pub fn flush(&mut self, efb: &mut [u32], depth: &mut [u32]) {
        self.sync(efb, depth, 0..528, 0..528, None)
    }
    /// Submit everything so that later draws start a new scene. The planes
    /// stay on the GPU.
    pub fn barrier(&mut self, efb: &mut [u32], depth: &mut [u32]) {
        self.sync(efb, depth, 0..0, 0..0, None)
    }
    pub fn copy_rows(
        &mut self,
        efb: &mut [u32],
        depth: &mut [u32],
        rows: std::ops::Range<u32>,
        z: bool,
        clear: bool,
    ) {
        if clear && self.clear.is_some() && self.prims.is_empty() {
            // A second queued clear would discard GPU-only rows.
            self.flush(efb, depth);
        } else if z {
            // Paired depth/color effects often immediately sample the same
            // rectangle. Share one wait when both planes were modified.
            self.sync(efb, depth, rows.clone(), rows, None)
        } else {
            self.sync(efb, depth, rows, 0..0, None)
        }
    }
    /// Queue a copy of the EFB. Guest RAM receives it in `land`.
    pub fn encode_copy(
        &mut self,
        efb: &mut [u32],
        depth: &mut [u32],
        t: Transfer,
        ram: Mem<'_>,
    ) -> bool {
        if self.failed
            || t.len == 0
            || t.len > PIXELS * 4
            || !(t.dest | t.len).is_multiple_of(4)
            || texture_offset(t.dest, t.len).is_none_or(|at| at + t.len > self.texture_ram.len())
            || self.prims.is_empty() && !self.resident
        {
            return false;
        }
        self.sync(efb, depth, 0..0, 0..0, Some((t, ram)));
        !self.failed
    }
    fn sync(
        &mut self,
        efb: &mut [u32],
        depth: &mut [u32],
        color: std::ops::Range<u32>,
        z: std::ops::Range<u32>,
        transfer: Option<(Transfer, Mem<'_>)>,
    ) {
        if !self.failed
            && (transfer.is_some()
                || !self.prims.is_empty()
                || self.color_rows.overlaps(&color)
                || self.depth_rows.overlaps(&z))
        {
            let begin = std::time::Instant::now();
            if let Err(e) = self.dispatch(efb, depth, &color, &z, transfer, true) {
                // Earlier submissions may still own rows never read by
                // the CPU. Don't silently continue with a stale snapshot.
                self.failed = true;
                self.fault = Some(format!(
                    "GPU readback failed ({e}). Reload a known good state before resuming."
                ));
                let mut data = self.sent.take().map_or(Vec::new(), |d| d.to_vec());
                if !self.sampled.is_empty() {
                    data.resize(SCENE + self.texture_ram.len() / 4, 0);
                    bytemuck::cast_slice_mut(&mut data[SCENE..]).copy_from_slice(&self.texture_ram);
                }
                for &p in &self.prims {
                    let tri = &data[p..];
                    let idx = tri[23] as usize;
                    let mat = Material::packed(&data[idx..], bytemuck::cast_slice(&data));
                    software(tri, &mat, efb, depth)
                }
            } else {
                self.elapsed_ns += begin.elapsed().as_nanos() as u64;
                self.batches += u64::from(!self.prims.is_empty());
                self.rendered += self.prims.len() as u64;
            }
        }
        self.discard()
    }
}

// The enhanced target never backs a guest read. Snapshots track the XFB
// address and exact YUV bytes so CPU-written video falls back to native.
struct Scaled {
    target: Arc<enhanced::Target>,
    copies: std::collections::VecDeque<Copy>,
    details: detail::Details,
}
struct Copy {
    dest: usize,
    width: usize,
    rows: usize,
    pairs: Vec<u32>,
    image: Image,
    /// Closed or signalled once the picture's commands are in the queue.
    ready: Receiver<()>,
}
impl Copy {
    /// Take the picture's bytes from RAM after part of it changed.
    fn refresh(&mut self, changed: &std::ops::Range<usize>, ram: Mem<'_>) {
        let range = self.dest..self.dest + self.rows * self.width * 2;
        if range.start >= changed.end || changed.start >= range.end {
            return;
        }
        self.pairs.clear();
        self.pairs.extend(
            ram[range]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_be_bytes(b)),
        );
    }
}
/// What draws for a machine. The exact engine is the reference for the other one.
pub(crate) enum Renderer {
    Exact(Engine),
    Painter(Box<paint::Painter>),
}
impl Renderer {
    pub fn create(device: &Device, queue: &Queue, wii: bool) -> Self {
        // GCX_EXACT compares pictures and speed with the reference.
        if cfg!(test) || std::env::var_os("GCX_EXACT").is_some() {
            Self::Exact(Engine::create(device, queue, wii))
        } else {
            Self::Painter(Box::new(paint::Painter::create(device, queue, wii)))
        }
    }
}
#[derive(Clone)]
pub(crate) struct Image {
    pub buffer: Arc<Buffer>,
    pub capture: Arc<()>,
    /// Origin, row step and how the copy read the stored samples.
    pub rect: [u32; 4],
}
impl Engine {
    pub fn set_scale(&mut self, k: u32) {
        let k = k.clamp(1, MAX_SCALE);
        if self.scale != k {
            self.scaled = None;
            self.denied_scale = None;
            self.scale = k;
        }
        if k <= self.max_scale && k > 1 && self.enhanced.is_none() {
            // Pipelines compile on their own threads and fit every scale. No
            // guest state crosses threads and no frame waits for them.
            let shapes = shape::Shapes::default();
            let pipelines = enhanced::Pipelines::new(&self.device, shapes.known.clone(), false);
            self.shapes = Some(shapes);
            let progress = pipelines.progress();
            self.enhanced = Some((Arc::new(Mutex::new(pipelines)), progress));
        }
        if k <= self.max_scale && self.denied_scale.is_none() {
            self.scale_note = None;
        }
    }
    /// Whether an enhanced picture is drawn or about to be.
    pub fn enlarges(&self) -> bool {
        self.scale > 1
    }
    pub fn shaders_ready(&self) -> bool {
        self.scale <= 1
            || self.scale > self.max_scale
            || self
                .enhanced
                .as_ref()
                .is_some_and(|(_, p)| p.start().is_some())
    }
    /// Highest enhanced scale the attached device limits allow.
    pub fn max_scale(&self) -> u32 {
        self.max_scale
    }
    /// Why the requested scale has no enhanced target on this device.
    pub fn scale_note(&self) -> Option<&str> {
        self.scale_note.as_deref()
    }
    fn init_scaled(&mut self, efb: &[u32], depth: &[u32]) {
        let k = self.scale;
        if k > self.max_scale {
            self.denied_scale = Some(k);
            self.scale_note = Some(format!(
                "Requested {k}x; this GPU supports up to {}x enhanced scaling",
                self.max_scale
            ));
            return;
        }
        self.scale_note = None;
        let Some((pipelines, progress)) = &self.enhanced else {
            return;
        };
        match progress.start() {
            None => return,
            Some(true) => {}
            Some(false) => {
                self.denied_scale = Some(k);
                self.scale_note = Some(format!(
                    "Failed to prepare {k}x shaders, using native output"
                ));
                return;
            }
        }
        // This happens once per scale change, so write to the queue directly.
        self.submit.drain();
        let gpu = &self.gpu;
        if !self.resident {
            let plane = (PIXELS * 4) as u64;
            gpu.queue
                .write_buffer(&gpu.fb, 0, bytemuck::cast_slice(efb));
            gpu.queue
                .write_buffer(&gpu.fb, plane, bytemuck::cast_slice(depth));
            self.resident = true;
        }
        gpu.queue
            .write_buffer(&gpu.bin, (HEAD as u64 - 1) * 4, bytemuck::cast_slice(&[k]));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        // Room for the textures of a field, about two whole pictures.
        let limits = self.device.limits();
        let bytes = (2 * scaled_bytes(k))
            .min(limits.max_buffer_size)
            .min(limits.max_storage_buffer_binding_size as u64);
        let details = self.device.create_buffer(&BufferDescriptor {
            label: Some("Enlarged EFB copies"),
            size: bytes & !255,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let target = enhanced::Target::new(
            &self.device,
            &mut pipelines.lock().unwrap(),
            k,
            [&gpu.scene, &gpu.bin, &gpu.fb, &details],
            &mut encoder,
        );
        gpu.queue.submit([encoder.finish()]);
        self.scaled = Some(Scaled {
            target: Arc::new(target),
            copies: Default::default(),
            details: detail::Details::new(k, bytes),
        })
    }
    pub fn capture(
        &mut self,
        ram: Mem<'_>,
        dest: usize,
        stride: usize,
        [x, y, width, rows, step]: [usize; 5],
        alias: u32,
    ) {
        let Some(s) = &mut self.scaled else { return };
        let old = s
            .copies
            .iter()
            .position(|c| c.dest == dest)
            .and_then(|i| s.copies.remove(i));
        if self.failed
            || self.clear.is_some()
            || !width.is_multiple_of(2)
            || stride != width * 2
            || rows > crate::video::H
        {
            if crate::video::trace_scanout() {
                eprintln!(
                    "scanout: copy {dest:08x} {width}x{rows} stride {stride} not captured (failed {}, clear {})",
                    self.failed,
                    self.clear.is_some()
                );
            }
            return;
        }
        // EFB rows a display copy reads for `n` XFB rows (n >= 1).
        let read = |n: usize| (((n - 1) * step) >> 8) + 1;
        // Boot code can build one XFB from several EFB copies, each band
        // continuing the rows of the one before (the IPL uses two). Put
        // this band's scaled rows under the earlier band so that one image
        // covers the whole picture. The bands must fit one EFB together:
        // adjacent XFBs of successive frames do not, and stay separate.
        let band = s.copies.iter().rposition(|c| {
            let [cx, cy, cstep, view] = c.image.rect;
            let r = dest.wrapping_sub(c.dest) / stride;
            dest > c.dest
                && (dest - c.dest).is_multiple_of(stride)
                && c.width == width
                && cx as usize == x
                && cstep as usize == step
                && view == alias
                && r <= c.rows
                && (r * step).is_multiple_of(256)
                && cy as usize + ((r * step) >> 8) + read(rows) <= EFB_ROWS
                && y + read(rows) <= EFB_ROWS
        });
        // A few rows cannot be a picture by themselves. Keeping them would
        // push out the copy the VI is still showing.
        if band.is_none() && rows < 16 {
            return;
        }
        let first = band.and_then(|i| s.copies.remove(i));
        let start = first.as_ref().map_or(dest, |c| c.dest);
        let total = (dest - start) / stride + rows;
        if !ram.holds(start, total * stride) {
            return;
        }
        let k = s.target.k;
        let size = scaled_bytes(k);
        let create = || {
            Arc::new(self.device.create_buffer(&BufferDescriptor {
                label: Some("Enhanced scanout"),
                size,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }))
        };
        // A worker retains its image through queue submission. Reuse an
        // old display buffer only after no queued client can still submit it.
        let (mut pairs, buffer, rect, band, old) = if let Some(first) = first {
            let shared = Arc::strong_count(&first.image.buffer) != 1;
            let buffer = if shared {
                create()
            } else {
                first.image.buffer.clone()
            };
            let at = first.image.rect[1] as usize + (((dest - start) / stride * step) >> 8);
            let band = [y as u32, at as u32, read(rows) as u32];
            let old = shared.then_some(first.image.buffer);
            (first.pairs, buffer, first.image.rect, band, old)
        } else {
            let (pairs, recycled) = old
                .map(|c| (c.pairs, Some(c.image.buffer)))
                .unwrap_or_default();
            let buffer = recycled
                .filter(|b| Arc::strong_count(b) == 1)
                .unwrap_or_else(create);
            let rect = [x as u32, y as u32, step as u32, alias];
            (pairs, buffer, rect, [0, 0, EFB_ROWS as u32], None)
        };
        let (submitted, ready) = sync_channel(1);
        let (gpu, target, to) = (self.gpu.clone(), s.target.clone(), buffer.clone());
        self.submit.run(move || {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            if let Some(old) = old {
                encoder.copy_buffer_to_buffer(&old, 0, &to, 0, size);
            }
            let [y, at, rows] = band;
            target.snapshot(&mut encoder, &to, y, at, rows);
            gpu.queue.submit([encoder.finish()]);
            let _ = submitted.send(());
        });
        // Without bytes no scanout can match before the copy has landed.
        pairs.clear();
        let image = Image {
            buffer,
            capture: Arc::new(()),
            rect,
        };
        if s.copies.len() == 3 {
            s.copies.pop_front();
        }
        let mut copy = Copy {
            dest: start,
            width,
            rows: total,
            pairs,
            image,
            ready,
        };
        let range = start..start + total * stride;
        if !self
            .landings
            .iter()
            .any(|l| l.range.start < range.end && range.start < l.range.end)
        {
            copy.refresh(&range, ram);
        }
        s.copies.push_back(copy)
    }
    pub fn scanout(&self, v: &crate::video::Scanout) -> Option<Image> {
        self.scaled
            .as_ref()?
            .copies
            .iter()
            .rev()
            .find(|c| c.dest == v.address && c.width == v.width && c.pairs.starts_with(&v.pairs))
            .map(|c| {
                // The presenter submits on its own.
                let _ = c.ready.recv();
                c.image.clone()
            })
    }
    /// The recorded copies next to a scanout, for GCX_TRACE_SCANOUT.
    pub fn scanout_trace(&self, v: &crate::video::Scanout) -> String {
        let Some(s) = &self.scaled else {
            return format!("no {}x target (device max {}x)", self.scale, self.max_scale);
        };
        let mut line = format!("vi {:08x} {}x{}", v.address, v.width, v.height);
        for c in &s.copies {
            let same = c
                .pairs
                .iter()
                .zip(&v.pairs)
                .take_while(|(a, b)| a == b)
                .count();
            line += &format!(
                " | copy {:08x} w{} rows {} matching {}/{}",
                c.dest,
                c.width,
                c.rows,
                same,
                v.pairs.len()
            );
        }
        line
    }
}

#[cfg(test)]
impl Engine {
    pub fn specialize(&self, on: bool) {
        self.submit.drain();
        self.enhanced.as_ref().unwrap().0.lock().unwrap().force = Some(on);
    }
    pub fn scaled_pixel(&self, x: usize, y: usize) -> u32 {
        self.submit.drain();
        let s = self.scaled.as_ref().unwrap();
        let mut enc = self.device.create_command_encoder(&Default::default());
        s.target
            .read(&mut enc, &self.gpu.staging, [x as u32, y as u32]);
        let id = self.gpu.queue.submit([enc.finish()]);
        let slice = self.gpu.staging.slice(..4);
        slice.map_async(MapMode::Read, |r| r.unwrap());
        self.device
            .poll(PollType::Wait {
                submission_index: Some(id),
                timeout: None,
            })
            .unwrap();
        let pixel = u32::from_ne_bytes(slice.get_mapped_range().unwrap()[..].try_into().unwrap());
        self.gpu.staging.unmap();
        pixel
    }
}
