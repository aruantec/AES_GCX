//! Ordered 8x8 compute rasterizer. The CPU bins projected triangles. Each lane
//! owns one EFB pixel and applies every covering primitive in FIFO order.
use crate::{
    gx::software,
    material::{Material, Program, layout},
};
use std::{collections::HashMap, sync::Arc};
use wgpu::*;
#[path = "tiles.rs"]
mod tiles;
#[path = "visibility.rs"]
mod visibility;
#[path = "xf.rs"]
mod xf;
const PIXELS: usize = 640 * 528;
const TILES: usize = PIXELS / 64;
const SCENE: usize = 8 * 1024 * 1024;
const REFS: usize = 2 * 1024 * 1024;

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
pub struct Transfer<'a> {
    pub rect: [usize; 4],
    pub step: usize,
    pub format: u32,
    pub pixel_format: u32,
    pub stride: usize,
    pub dst: &'a mut [u8],
}
impl Transfer<'_> {
    // Repeated visibility probes often inspect the same scanlines at
    // different X coordinates. A short continuous depth read covers them
    // all and requires no packing dispatch.
    fn depth_band(&self) -> Option<std::ops::Range<usize>> {
        let [_, y, _, h] = self.rect;
        (self.format == 6 && self.pixel_format == 3 && self.dst.len() == 64 && h <= 8)
            .then_some(y..y + h)
    }
    fn pack_depth(&mut self, depth: &[u32]) {
        let [x, y, w, h] = self.rect;
        for i in 0..16 {
            let px = x + ((i % 4) * self.step).min(w - 1);
            let py = y + ((i / 4) * self.step).min(h - 1);
            let [_, r, g, b] = depth[py * 640 + px].to_be_bytes();
            self.dst[i * 2..i * 2 + 2].copy_from_slice(&[255, r]);
            self.dst[32 + i * 2..34 + i * 2].copy_from_slice(&[g, b]);
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
struct CopyKey {
    rect: [usize; 4],
    step: usize,
    format: u32,
    pixel: u32,
    stride: usize,
    len: usize,
}
// Learn from completed native copy intervals, independent of host timing.
// With multiple large draws ending in texture reads, submit a prefix
// while the CPU is still building the tail of each draw. Small probes
// already have an early fence and do not benefit from extra submissions.
#[derive(Default)]
struct CopyPressure {
    prefix: usize,
    heavy_reads: u8,
    overlap: bool,
}
impl CopyPressure {
    const EARLY: usize = 2048;

    fn barrier(&mut self, tail: usize, texture_bytes: usize) {
        if texture_bytes > 64 && self.prefix + tail >= Self::EARLY {
            self.heavy_reads = self.heavy_reads.saturating_add(1);
        }
        self.prefix = 0;
    }
    fn scanout(&mut self) {
        self.overlap = self.heavy_reads >= 2;
        self.heavy_reads = 0;
        self.prefix = 0;
    }
}

pub struct Engine {
    pressure: CopyPressure,
    pub(crate) xf: Option<xf::Transform>,
    depth_band: std::ops::Range<usize>,
    rgba_key: Option<CopyKey>,
    rgba_bytes: Vec<u8>,
    small_copy: Option<(CopyKey, [u8; 64])>,
    // A matching depth request after a color read enables speculation
    // for the next pair. Only a completed read can satisfy the CPU.
    predict_depth: bool,
    depth_key: Option<CopyKey>,
    depth_bytes: Vec<u8>,
    pack: ComputePipeline,
    pack_group: BindGroup,
    params: Buffer,
    packed: Buffer,
    device: Device,
    queue: Queue,
    pipeline: ComputePipeline,
    module: ShaderModule,
    variants: [Option<ComputePipeline>; 3],
    group: BindGroup,
    scene: Buffer,
    bin: Buffer,
    fb: Buffer,
    staging: Buffer,
    scale: u32,
    scaled: Option<Scaled>,
    resident: bool,
    clear: Option<[u32; 4]>,
    pub(crate) overwritten: [u32; 2],
    data: Vec<u32>,
    uploaded: usize,
    index: Vec<u32>,
    tiles: tiles::Tiles,
    prims: Vec<usize>,
    refs: usize,
    coverage: u8,
    pub hardware_triangles: u64,
    color_rows: Rows,
    depth_rows: Rows,
    textures: HashMap<(u32, usize), u32>,
    // Large textures keep a fixed byte address above the transient scene.
    // The host shadow mirrors queued writes and is never guest state.
    texture_ram: Vec<u8>,
    sampled: Vec<std::ops::Range<usize>>,
    last: Option<(Program, u32, [u64; 2])>,
    lods: Vec<([u64; 2], u32)>,
    pub elapsed_ns: u64,
    pub wait_ns: u64,
    pub readback_bytes: u64,
    pub upload_bytes: u64,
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
        let j = 13 + 7 * i;
        if m[j + 5] == u32::MAX {
            continue;
        }
        let desc = m[j + 3];
        if n == 3 || (desc >> 20) & 15 != 1 || m[j + 4] & 15 != 0 {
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
    let mut m = [0; 34];
    m[7] = 3;
    m[16] = (1 << 20) | (239 << 10) | 319;
    m[23] = (1 << 20) | (119 << 10) | 159;
    m[30] = m[23] + 1;
    mark_video_planes(&mut m);
    assert_eq!(m[13] | m[20] | m[27], 0);
    m[30] = m[23];
    mark_video_planes(&mut m);
    assert_eq!(m[13] & m[20] & m[27], 1 << 25);
}

impl Engine {
    pub fn create(device: &Device, queue: &Queue) -> Self {
        let module = device.create_shader_module(include_wgsl!("raster.wgsl"));
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("GX ordered tiles"),
            layout: None,
            module: &module,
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
        let scene = buffer(SCENE + crate::RAM / 4, storage);
        let bin = buffer(REFS + TILES + 9, storage | BufferUsages::COPY_SRC);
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
            module: &device.create_shader_module(include_wgsl!("efb_copy.wgsl")),
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let params = buffer(8, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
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
            pressure: CopyPressure::default(),
            depth_band: 0..0,
            rgba_key: None,
            rgba_bytes: vec![],
            small_copy: None,
            predict_depth: false,
            depth_key: None,
            depth_bytes: Vec::new(),
            pack,
            pack_group,
            params,
            packed,
            texture_ram: vec![0; crate::RAM],
            sampled: Vec::new(),
            device: device.clone(),
            queue: queue.clone(),
            pipeline,
            module,
            variants: Default::default(),
            group,
            scene,
            bin,
            fb,
            staging,
            scale: 1,
            scaled: None,
            resident: false,
            clear: None,
            overwritten: [0; 2],
            data: Vec::new(),
            uploaded: 0,
            index: Vec::new(),
            tiles: tiles::Tiles::new(),
            prims: Vec::new(),
            refs: 0,
            coverage: 0,
            hardware_triangles: 0,
            color_rows: Rows::empty(),
            depth_rows: Rows::empty(),
            textures: HashMap::new(),
            last: None,
            lods: Vec::new(),
            elapsed_ns: 0,
            wait_ns: 0,
            readback_bytes: 0,
            upload_bytes: 0,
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
    fn material(&mut self, s: &Program, levels: [u64; 2], ram: &[u8], tlut: &[u8]) -> Option<u32> {
        if let Some((last, idx, lod)) = &self.last
            && last == s
        {
            if levels == *lod {
                return Some(*idx);
            }
            if let Some(&(_, ptr)) = self.lods.iter().find(|p| p.0 == levels) {
                return Some(ptr);
            }
        } else {
            self.lods.clear();
        }
        // A second binding is only needed when the enhanced image can
        // use finer texels. Both versions use the same texture cache.
        let finer = if levels[0] != levels[1] {
            Some(self.pack_program(s, levels[1], ram, tlut, None)?)
        } else {
            None
        };
        let offset = self.pack_program(s, levels[0], ram, tlut, finer)?;
        if self.lods.len() < 32 {
            self.lods.push((levels, offset));
        }
        self.last = Some((*s, offset, levels));
        Some(offset)
    }
    fn pack_program(
        &mut self,
        s: &Program,
        levels: u64,
        ram: &[u8],
        tlut: &[u8],
        finer: Option<u32>,
    ) -> Option<u32> {
        let mut resolved = *s;
        resolved.select_levels(levels);
        let mut m = resolved.0;
        // Only enhance the display pass for planar 4:2:0 video. Detect
        // two half-size chroma textures and a full-size intensity plane
        // independent of TEV stage order, addresses or disc identity.
        if self.scale > 1 {
            mark_video_planes(&mut m);
        }
        for i in 0..m[7] as usize {
            let d = 13 + i * 7;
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
                    if self.data.len() + size / 4 + m.len() + 45 > SCENE {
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
            let len = ((desc as usize & 1023) + 1).div_ceil(w)
                * ((desc as usize >> 10 & 1023) + 1).div_ceil(h)
                * size;
            if let Some(idx) = self.textures.get(&(base, len)) {
                m[d + 5] = *idx;
                continue;
            }
            if self.data.len() + len / 4 + m.len() + 45 > SCENE {
                return None;
            }
            let addr = base as usize;
            if len >= 1024
                && addr.is_multiple_of(4)
                && let Some(bytes) = ram.get(addr..addr + len)
                && let Some(ptr) = self.cached_texture(addr, bytes)
            {
                self.textures.insert((base, len), ptr);
                m[d + 5] = ptr;
                continue;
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
        if self.data.len() + m.len() + 45 + usize::from(finer.is_some()) > SCENE {
            return None;
        }
        if let Some(ptr) = finer {
            // Host-only flag. The preceding word is the scaled binding.
            m[5] |= 1 << 28;
            self.data.push(ptr);
        }
        let offset = self.data.len() as u32;
        let words = 13 + 7 * m[7] as usize + if m[5] & (1 << 29) != 0 { 5 } else { 0 };
        self.data.extend_from_slice(&m[..words]);
        Some(offset)
    }
    fn cached_texture(&mut self, addr: usize, bytes: &[u8]) -> Option<u32> {
        let range = addr..addr + bytes.len();
        let shadow = self.texture_ram.get_mut(range.clone())?;
        let ptr = (SCENE * 4 + addr) as u32;
        // Exact comparison covers DMA, JIT stores, texture copies and
        // restored states, even if a game reuses part of a larger image.
        if shadow != bytes {
            if self
                .sampled
                .iter()
                .any(|r| r.start < range.end && range.start < r.end)
            {
                // An earlier primitive still needs the old version.
                return None;
            }
            shadow.copy_from_slice(bytes);
            self.queue.write_buffer(&self.scene, u64::from(ptr), bytes);
            self.upload_bytes += bytes.len() as u64;
        }
        self.sampled.push(range);
        Some(ptr)
    }
    #[cfg(test)]
    pub(crate) fn enable_transform(&mut self, lighting_only: bool) {
        self.xf = Some(xf::Transform::new(&self.device, &self.scene, lighting_only));
    }
    pub fn can_transform(&self) -> bool {
        self.last.is_some() && self.xf.as_ref().is_some_and(|x| x.has_room())
    }
    pub fn triangle_offset(&self) -> u32 {
        *self.prims.last().unwrap() as u32
    }
    pub fn repeat(&mut self, tri: &[u32; 45], ram: &[u8], tlut: &[u8]) -> bool {
        if self.failed || self.refs + TILES > REFS || self.data.len() + 45 > SCENE {
            return false;
        }
        let Some((program, offset, levels)) = &self.last else {
            return false;
        };
        let level = program.pixel_levels(tri, self.scale);
        let ptr = if *levels == level {
            *offset
        } else if let Some(&(_, ptr)) = self.lods.iter().find(|p| p.0 == level) {
            ptr
        } else {
            // The GX registers did not change. Resolve only the new mip
            // combination and reuse this draw's already computed gradients.
            let program = *program;
            let Some(ptr) = self.material(&program, level, ram, tlut) else {
                return false;
            };
            ptr
        };
        self.bin_triangle(tri, ptr)
    }
    pub fn enqueue(&mut self, tri: &[u32; 45], mat: &Program, ram: &[u8], tlut: &[u8]) -> bool {
        if self.failed || self.refs + TILES > REFS || self.data.len() + 45 > SCENE {
            return false;
        }
        let Some(offset) = self.material(mat, mat.pixel_levels(tri, self.scale), ram, tlut) else {
            return false;
        };
        self.bin_triangle(tri, offset)
    }
    fn bin_triangle(&mut self, tri: &[u32; 45], offset: u32) -> bool {
        if self.scale == 4 && self.coverage != 3 {
            self.coverage |= Self::coverage(&self.data[offset as usize..]);
        }
        let pos = self.data.len();
        self.prims.push(pos);
        let flags = self.data[offset as usize + 5];
        if flags >> 31 != 0 {
            self.data.extend_from_slice(tri);
        } else {
            self.data.extend_from_slice(&tri[..24]);
        }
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
        self.refs += ((x1 - x0) * (y1 - y0)) as usize;
        self.tiles.push(tri, pos);
        true
    }
    pub fn invalidate_frame(&mut self) {
        self.pressure = CopyPressure::default();
        self.color_rows = Rows::empty();
        self.depth_rows = Rows::empty();
        self.rgba_key = None;
        self.small_copy = None;
        self.depth_band = 0..0;
        self.depth_key = None;
        self.resident = false;
        self.clear = None;
        self.scaled = None
    }
    pub fn clear_rect(&mut self, [x, y, w, h]: [usize; 4], color: u32, z: u32) {
        self.rgba_key = None;
        self.small_copy = None;
        self.depth_band = 0..0;
        self.depth_key = None;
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
    fn dispatch(
        &mut self,
        efb: &mut [u32],
        depth: &mut [u32],
        color: &std::ops::Range<u32>,
        z_rows: &std::ops::Range<u32>,
        transfer: Option<Transfer<'_>>,
    ) -> Result<(), String> {
        if self.scale > 1 && self.scaled.is_none() {
            self.init_scaled(efb, depth)
        }
        let draw = !self.prims.is_empty() || self.clear.is_some();
        let hardware = matches!(self.coverage, 1 | 2)
            && self.prims.len() >= 1024
            && self.overwritten == [0, 0]
            && self.refs + self.prims.len() <= REFS
            && self.scaled.as_ref().is_some_and(|s| s.k == 4);
        let plane = (PIXELS * 4) as u64;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        // A small texture read only needs the intersecting native tiles.
        // Render them before the read fence, then finish the rest of the
        // EFB in queue order while the guest resumes. Display copies still
        // wait on the whole native draw.
        let band = transfer.as_ref().and_then(Transfer::depth_band);
        let early = transfer
            .as_ref()
            .filter(|t| draw && t.format != 16 && t.dst.len() <= 64 && self.prims.len() >= 512)
            .map(|t| {
                let [x, y, w, h] = t.rect.map(|v| v as u32);
                if band.is_some() {
                    [0, y / 8, 80, (y + h).div_ceil(8)]
                } else {
                    [x / 8, y / 8, (x + w).div_ceil(8), (y + h).div_ceil(8)]
                }
            })
            .filter(|[a, b, c, d]| a < c && b < d && (band.is_some() || (c - a) * (d - b) <= 16));
        let mut rows = 0;
        if draw {
            self.rgba_key = None;
            self.small_copy = None;
            self.depth_band = 0..0;
            self.depth_key = None;
            // Dispatch the union of pending clear and draw rows. The
            // native dirty range can also include earlier submissions.
            rows = self
                .color_rows
                .hi
                .max(self.clear.map_or(0, |c| c[1] >> 16))
                .div_ceil(8);
            self.index.clear();
            self.index.resize(TILES + 1, 0);
            self.index.extend(self.clear.take().unwrap_or_default());
            self.index.extend(self.overwritten);
            let [a, b, c, d] = early.unwrap_or_default();
            self.index.extend([a | (b << 16), c | (d << 16)]);
            self.tiles.begin_pack(&mut self.index);
            self.queue.write_buffer(
                &self.scene,
                (self.uploaded * 4) as u64,
                bytemuck::cast_slice(&self.data[self.uploaded..]),
            );
            self.tiles.finish_pack(&mut self.index);
            if hardware {
                self.index.extend(self.prims.iter().map(|&p| p as u32));
            }
            self.queue
                .write_buffer(&self.bin, 0, bytemuck::cast_slice(&self.index));
            if let Some(xf) = &mut self.xf {
                self.upload_bytes += xf.dispatch(&self.queue, &mut encoder);
            }
            if !self.resident {
                self.queue
                    .write_buffer(&self.fb, 0, bytemuck::cast_slice(efb));
                self.queue
                    .write_buffer(&self.fb, plane, bytemuck::cast_slice(depth));
            }
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.group, &[]);
                if let Some([a, b, c, d]) = early {
                    // The extra group marks full-width early bands.
                    pass.dispatch_workgroups(if c - a == 80 { 81 } else { c - a }, d - b, 1);
                } else {
                    pass.dispatch_workgroups(80, rows, 1);
                }
            }
            self.upload_bytes += ((self.data.len() - self.uploaded + self.index.len()) * 4) as u64;
        }
        let colors = self.color_rows.consume(color);
        let z = self.depth_rows.consume(z_rows);
        let color_bytes = (colors.len() * 4) as u64;
        let z_bytes = (z.len() * 4) as u64;
        if color_bytes != 0 {
            encoder.copy_buffer_to_buffer(
                &self.fb,
                (colors.start * 4) as u64,
                &self.staging,
                0,
                color_bytes,
            );
        }
        if z_bytes != 0 {
            encoder.copy_buffer_to_buffer(
                &self.fb,
                plane + (z.start * 4) as u64,
                &self.staging,
                color_bytes,
                z_bytes,
            )
        }
        // RGB565 and the upper 16 bits of Z have the same tiled layout.
        // Keep the extra plane private until a matching guest copy arrives.
        let mut paired = false;
        let packed_bytes = if let Some(range) = &band {
            let bytes = range.len() as u64 * 640 * 4;
            encoder.copy_buffer_to_buffer(
                &self.fb,
                plane + range.start as u64 * 640 * 4,
                &self.staging,
                0,
                bytes,
            );
            bytes
        } else if let Some(t) = &transfer {
            let [x, y, w, h] = t.rect;
            let words = t.stride / 4;
            let rows = t.dst.len() / t.stride;
            if t.format == 4 && t.pixel_format != 3 && t.dst.len() <= PIXELS * 2 {
                self.depth_key = Some(CopyKey {
                    rect: t.rect,
                    step: t.step,
                    format: 11,
                    pixel: 3,
                    stride: t.stride,
                    len: t.dst.len(),
                });
                paired = self.predict_depth;
                self.predict_depth = false;
                self.depth_bytes.clear();
            }
            let params = [
                x as u32,
                y as u32,
                w as u32,
                h as u32,
                t.format
                    | if paired {
                        (t.dst.len() as u32 / 4) << 8
                    } else {
                        0
                    },
                t.step as u32,
                words as u32,
                t.pixel_format,
            ];
            self.queue
                .write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pack);
                pass.set_bind_group(0, &self.pack_group, &[]);
                pass.dispatch_workgroups(words.div_ceil(64) as u32, rows as u32, 1);
            }
            let bytes = t.dst.len() as u64 * if paired { 2 } else { 1 };
            encoder.copy_buffer_to_buffer(&self.packed, 0, &self.staging, 0, bytes);
            bytes
        } else {
            0
        };
        // Only native samples are visible to the guest. Keep the 4x
        // draws from prefixes and texture copies queued in FIFO order.
        // Explicit sync and display transfers drain the queue, as do
        // the limits on saved bins and retained scene space.
        // A paired copy already covers both planes. Start the enhanced
        // work immediately behind its native fence so it can overlap
        // subsequent CPU work instead of accumulating at scanout.
        // For a scanline probe the rest of the native tiles already
        // follow its early fence. Run their scaled pass directly behind
        // them, in parallel with CPU preparation of the next batch.
        // A native texture read without a draw must not launch the
        // enhanced backlog in front of the next native read. It does not
        // need a new bin buffer either.
        let defer = (draw || transfer.is_some())
            && (!self.pressure.overlap || transfer.is_some())
            && band.is_none()
            && !paired
            && !hardware
            && self.data.len() < SCENE / 2
            && transfer
                .as_ref()
                .map_or_else(|| color.is_empty() && z_rows.is_empty(), |t| t.format != 16)
            && self
                .scaled
                .as_ref()
                .is_some_and(|s| s.k == 4 && s.pending < 6);
        if defer && draw {
            let s = self.scaled.as_mut().unwrap();
            let bytes = (self.index.len() * 4) as u64;
            if s.deferred
                .get(s.pending)
                .is_none_or(|(buf, _, _)| buf.size() < bytes)
            {
                let buf = self.device.create_buffer(&BufferDescriptor {
                    label: Some("GX ordered copy bins"),
                    size: bytes.next_power_of_two(),
                    usage: BufferUsages::COPY_DST | BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let group = self.device.create_bind_group(&BindGroupDescriptor {
                    label: None,
                    layout: &s.pipeline.get_bind_group_layout(0),
                    entries: &[
                        BindGroupEntry {
                            binding: 0,
                            resource: self.scene.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: buf.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: s.fb.as_entire_binding(),
                        },
                    ],
                });
                s.deferred.truncate(s.pending);
                s.deferred.push((buf, group, 0));
            }
            let (buf, _, height) = &mut s.deferred[s.pending];
            *height = rows;
            encoder.copy_buffer_to_buffer(&self.bin, 0, buf, 0, bytes);
            s.pending += 1;
        }
        // For a prefix without CPU reads, the native and enhanced passes
        // can share one submission. Only an actual read needs an early fence.
        let mut commands = Some(encoder);
        let pending = if color_bytes + z_bytes + packed_bytes != 0 {
            let submission = self.queue.submit([commands.take().unwrap().finish()]);
            let slice = self.staging.slice(..color_bytes + z_bytes + packed_bytes);
            let (done, result) = std::sync::mpsc::sync_channel(1);
            slice.map_async(MapMode::Read, move |r| {
                let _ = done.send(r);
            });
            Some((slice, result, submission))
        } else {
            None
        };

        if early.is_some() {
            let encoder = commands
                .get_or_insert_with(|| self.device.create_command_encoder(&Default::default()));
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups(80, rows, 1);
        }
        // Only native rows are visible to the CPU. Submit enhanced work
        // after their copy, ahead of the next queue write or XFB snapshot.
        // FIFO order protects the shared scene and tile buffers.
        if !defer
            && let Some(s) = &mut self.scaled
            && (draw || s.pending != 0)
        {
            let encoder = commands
                .get_or_insert_with(|| self.device.create_command_encoder(&Default::default()));
            for (_, group, height) in &s.deferred[..s.pending] {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&s.pipeline);
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(80 * s.k, height * s.k, 1);
            }
            s.pending = 0;
            if hardware {
                let v = s.hardware.get_or_insert_with(|| {
                    visibility::Visibility::new(&self.device, &self.scene, &self.bin, &s.fb, s.k)
                });
                v.encode(encoder, s.k, self.prims.len() as u32);
                self.hardware_triangles += self.prims.len() as u64;
            } else if draw {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&s.pipeline);
                pass.set_bind_group(0, &s.group, &[]);
                pass.dispatch_workgroups(80 * s.k, rows * s.k, 1)
            }
        }
        if let Some(encoder) = commands {
            self.queue.submit([encoder.finish()]);
        }
        let Some((slice, result, submission)) = pending else {
            self.resident = true;
            return Ok(());
        };
        let wait = std::time::Instant::now();
        self.device
            .poll(PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|e| e.to_string())?;
        result
            .recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        {
            self.wait_ns += wait.elapsed().as_nanos() as u64;
            self.readback_bytes += color_bytes + z_bytes + packed_bytes;
            let mapped = slice.get_mapped_range().map_err(|e| e.to_string())?;
            if let Some(mut t) = transfer {
                if let Some(range) = band {
                    depth[range.start * 640..range.end * 640]
                        .copy_from_slice(bytemuck::cast_slice(&mapped));
                    self.depth_band = range;
                    t.pack_depth(depth);
                } else {
                    let (requested, extra) = mapped.split_at(t.dst.len());
                    t.dst.copy_from_slice(requested);
                    if paired {
                        self.depth_bytes.extend_from_slice(extra);
                    }
                }
            } else {
                let (rgb, values) = bytemuck::cast_slice(&mapped).split_at(colors.len());
                efb[colors].copy_from_slice(rgb);
                depth[z].copy_from_slice(values);
            }
        }
        self.staging.unmap();
        self.resident = true;
        Ok(())
    }
    // Start a large draw while the guest is still producing subsequent
    // geometry. Keep texture snapshots and LOD pointers live until the
    // original copy barrier. Only newly appended words need uploading.
    fn coverage(m: &[u32]) -> u8 {
        let mode = m[4];
        // All triangles must replace RGB and agree on whether to
        // replace alpha. A conditional alpha test could expose an
        // earlier triangle, as could texture-controlled depth.
        let alpha = m[6];
        let always = alpha == 0 || (alpha >> 16 == 0x3f || alpha >> 16 == 0x7f);
        if always && m[5] & 0xc1f == 0x17 && mode & 1 == 0 && (mode & 8 != 0 || mode & 65535 == 0) {
            if mode & 0x2000010 == 0x2000010 { 2 } else { 1 }
        } else {
            3
        }
    }
    // A material boundary may need another enhanced render pass. Avoid
    // splitting small batches for the visibility fast path. Explicit copy
    // and synchronization barriers still submit immediately.
    pub fn prefix_limit(&self) -> usize {
        match self.scale {
            4 if self.pressure.overlap => CopyPressure::EARLY,
            4 => 8192,
            _ => 3072,
        }
    }
    pub fn split(&mut self, program: &Program, efb: &mut [u32], depth: &mut [u32]) {
        if self.scale == 4
            && self.prims.len() >= 4096
            && self.coverage != 3
            && self.coverage != Self::coverage(&program.0)
        {
            self.submit_prefix(efb, depth, 4096);
        }
    }
    pub fn submit_prefix(&mut self, efb: &mut [u32], depth: &mut [u32], min: usize) {
        if self.failed || self.prims.len() < min {
            return;
        }
        let start = std::time::Instant::now();
        if let Err(e) = self.dispatch(efb, depth, &(0..0), &(0..0), None) {
            self.failed = true;
            self.fault = Some(e);
            return;
        }
        self.pressure.prefix += self.prims.len();
        self.rendered += self.prims.len() as u64;
        self.batches += 1;
        self.elapsed_ns += start.elapsed().as_nanos() as u64;
        self.uploaded = self.data.len();
        self.clear_bins();
    }
    fn end_copy(&mut self) {
        if self.scaled.as_ref().is_some_and(|s| s.pending != 0) && !self.failed {
            // Keep the append-only geometry and sampled texture ranges
            // live, even when the CPU reuses a texture address immediately.
            self.uploaded = self.data.len();
            self.overwritten = [0; 2];
            self.invalidate();
            self.clear_bins();
        } else {
            self.discard();
        }
    }
    pub fn discard(&mut self) {
        if let Some(s) = &mut self.scaled {
            s.pending = 0;
        }
        self.data.clear();
        self.uploaded = 0;
        self.sampled.clear();
        self.overwritten = [0; 2];
        self.invalidate();
        self.clear_bins();
    }
    fn clear_bins(&mut self) {
        self.coverage = 0;
        self.prims.clear();
        if let Some(xf) = &mut self.xf {
            xf.reset()
        }
        self.refs = 0;
        self.tiles.clear()
    }
    pub fn flush(&mut self, efb: &mut [u32], depth: &mut [u32]) {
        self.sync(efb, depth, 0..528, 0..528, None)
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
    pub fn encode_copy(&mut self, efb: &mut [u32], depth: &mut [u32], t: Transfer<'_>) -> bool {
        if self.failed
            || t.dst.is_empty()
            || t.dst.len() > PIXELS * 4
            || self.prims.is_empty() && !self.resident
        {
            return false;
        }
        if let Some(range) = t.depth_band() {
            if self.prims.is_empty()
                && self.clear.is_none()
                && range.start >= self.depth_band.start
                && range.end <= self.depth_band.end
            {
                let mut t = t;
                t.pack_depth(depth);
                self.end_copy();
            } else {
                self.sync(efb, depth, 0..0, 0..0, Some(t));
            }
            return !self.failed;
        }
        // Transfer caches observe one unchanged generation of the EFB.
        let key = CopyKey {
            rect: t.rect,
            step: t.step,
            format: t.format,
            pixel: t.pixel_format,
            stride: t.stride,
            len: t.dst.len(),
        };
        if self.prims.is_empty() && self.clear.is_none() && self.depth_key == Some(key) {
            self.predict_depth = true;
            if self.depth_bytes.len() == key.len {
                t.dst.copy_from_slice(&self.depth_bytes);
                self.end_copy();
                return true;
            }
        }
        if key.len <= 64 {
            if self.prims.is_empty()
                && self.clear.is_none()
                && let Some((old, bytes)) = &self.small_copy
                && *old == key
            {
                t.dst.copy_from_slice(&bytes[..key.len]);
                self.end_copy();
                return true;
            }
            let mut bytes = [0; 64];
            self.sync(
                efb,
                depth,
                0..0,
                0..0,
                Some(Transfer {
                    dst: &mut bytes[..key.len],
                    ..t
                }),
            );
            if !self.failed {
                t.dst.copy_from_slice(&bytes[..key.len]);
                self.small_copy = Some((key, bytes));
            }
        } else if key.format == 6 {
            // Different destinations can request an identical RGBA plane.
            // Retain packed bytes, never a reference to mutable guest RAM.
            if self.prims.is_empty() && self.clear.is_none() && self.rgba_key == Some(key) {
                t.dst.copy_from_slice(&self.rgba_bytes);
                self.end_copy();
                return true;
            }
            self.sync(
                efb,
                depth,
                0..0,
                0..0,
                Some(Transfer {
                    dst: &mut *t.dst,
                    ..t
                }),
            );
            if !self.failed {
                self.rgba_bytes.clear();
                self.rgba_bytes.extend_from_slice(t.dst);
                self.rgba_key = Some(key);
            }
        } else {
            self.sync(efb, depth, 0..0, 0..0, Some(t));
        }
        !self.failed
    }
    fn sync(
        &mut self,
        efb: &mut [u32],
        depth: &mut [u32],
        color: std::ops::Range<u32>,
        z: std::ops::Range<u32>,
        transfer: Option<Transfer<'_>>,
    ) {
        if !self.failed
            && (transfer.is_some()
                || self.scaled.as_ref().is_some_and(|s| s.pending != 0)
                || !self.prims.is_empty()
                || self.color_rows.overlaps(&color)
                || self.depth_rows.overlaps(&z))
        {
            let begin = std::time::Instant::now();
            let bytes = transfer
                .as_ref()
                .filter(|t| t.format != 16)
                .map_or(0, |t| t.dst.len());
            self.pressure.barrier(self.prims.len(), bytes);
            if let Err(e) = self.dispatch(efb, depth, &color, &z, transfer) {
                // Earlier submissions may still own rows never read by
                // the CPU. Don't silently continue with a stale snapshot.
                self.failed = true;
                self.fault = Some(format!(
                    "GPU readback failed ({e}). Reload a known good state before resuming."
                ));
                if !self.sampled.is_empty() {
                    self.data.resize(SCENE + crate::RAM / 4, 0);
                    bytemuck::cast_slice_mut(&mut self.data[SCENE..])
                        .copy_from_slice(&self.texture_ram);
                }
                for &p in &self.prims {
                    let tri = &self.data[p..];
                    let idx = tri[23] as usize;
                    let mat = Material::packed(&self.data[idx..], bytemuck::cast_slice(&self.data));
                    software(tri, &mat, efb, depth)
                }
            } else {
                self.elapsed_ns += begin.elapsed().as_nanos() as u64;
                self.batches += u64::from(!self.prims.is_empty());
                self.rendered += self.prims.len() as u64;
            }
        }
        self.end_copy()
    }
}

// The enhanced target never backs a guest read. Snapshots track the XFB
// address and exact YUV bytes so CPU-written video falls back to native.
struct Scaled {
    // A native texture copy can be followed immediately by another
    // readback. Save only its ordered bins, keeping scene bytes immutable.
    deferred: Vec<(Buffer, BindGroup, u32)>,
    pending: usize,
    hardware: Option<visibility::Visibility>,
    k: u32,
    fb: Buffer,
    group: BindGroup,
    pipeline: ComputePipeline,
    copies: std::collections::VecDeque<Copy>,
}
struct Copy {
    dest: usize,
    width: usize,
    pairs: Vec<u32>,
    image: Image,
}
#[derive(Clone)]
pub(crate) struct Image {
    pub buffer: Arc<Buffer>,
    pub capture: Arc<()>,
    pub rect: [u32; 4],
}
impl Engine {
    pub fn set_scale(&mut self, k: u32) {
        if self.scale != k {
            self.scaled = None;
            self.scale = k;
        }
    }
    fn init_scaled(&mut self, efb: &[u32], depth: &[u32]) {
        let k = self.scale;
        // A scale switch replaces only the target. Reuse the specialized
        // pipeline when the host returns to a previously selected scale.
        let pipeline = self.variants[k as usize - 2]
            .get_or_insert_with(|| {
                self.device
                    .create_compute_pipeline(&ComputePipelineDescriptor {
                        label: Some("GX scaled tiles"),
                        layout: None,
                        module: &self.module,
                        entry_point: Some("main"),
                        compilation_options: PipelineCompilationOptions {
                            constants: &[("scale", k as f64)],
                            ..Default::default()
                        },
                        cache: None,
                    })
            })
            .clone();
        let fb = self.device.create_buffer(&BufferDescriptor {
            label: Some("Enhanced EFB"),
            size: (PIXELS * 8) as u64 * u64::from(k * k),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        {
            let mut initial = vec![0u32; PIXELS * 2 * (k * k) as usize];
            let mut rows = initial.chunks_exact_mut(640 * k as usize);
            for src in [efb, depth] {
                for line in src.as_chunks::<640>().0 {
                    for _ in 0..k {
                        for (dst, pixel) in
                            rows.next().unwrap().chunks_exact_mut(k as usize).zip(line)
                        {
                            dst.fill(*pixel)
                        }
                    }
                }
            }
            self.queue
                .write_buffer(&fb, 0, bytemuck::cast_slice(&initial));
        }
        let group = self.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.scene.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: self.bin.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: fb.as_entire_binding(),
                },
            ],
        });
        self.scaled = Some(Scaled {
            pending: 0,
            deferred: Vec::new(),
            hardware: None,
            k,
            fb,
            group,
            pipeline,
            copies: Default::default(),
        })
    }
    pub fn capture(
        &mut self,
        ram: &[u8],
        dest: usize,
        stride: usize,
        [x, y, width, rows, step]: [usize; 5],
    ) {
        self.pressure.scanout();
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
            return;
        }
        let Some(data) = ram.get(dest..dest + rows * stride) else {
            return;
        };
        let (mut pairs, recycled) = old
            .map(|c| (c.pairs, Some(c.image.buffer)))
            .unwrap_or_default();
        pairs.clear();
        pairs.extend(
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_be_bytes(b)),
        );
        // A worker retains its image through queue submission. Reuse an
        // old display buffer only after no queued client can still submit it.
        let buffer = recycled
            .filter(|b| Arc::strong_count(b) == 1)
            .unwrap_or_else(|| {
                Arc::new(self.device.create_buffer(&BufferDescriptor {
                    label: Some("Enhanced scanout"),
                    size: s.fb.size() / 2,
                    usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }))
            });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&s.fb, 0, &buffer, 0, buffer.size());
        self.queue.submit([encoder.finish()]);
        let image = Image {
            buffer,
            capture: Arc::new(()),
            rect: [x as u32, y as u32, step as u32, 0],
        };
        if s.copies.len() == 3 {
            s.copies.pop_front();
        }
        s.copies.push_back(Copy {
            dest,
            width,
            pairs,
            image,
        })
    }
    pub fn scanout(&self, v: &crate::video::Scanout) -> Option<Image> {
        self.scaled
            .as_ref()?
            .copies
            .iter()
            .rev()
            .find(|c| c.dest == v.address && c.width == v.width && c.pairs.starts_with(&v.pairs))
            .map(|c| c.image.clone())
    }
}

#[test]
fn repeated_draws_before_native_copies_enable_early_submission() {
    let mut p = CopyPressure::default();
    p.barrier(4096, 64);
    p.barrier(4096, 8192);
    p.scanout();
    assert!(!p.overlap);
    p.barrier(4096, 8192);
    p.barrier(2048, 1024);
    p.scanout();
    assert!(p.overlap);
    // A split must not make its own draw appear small next time.
    p.prefix = 2048;
    p.barrier(100, 8192);
    p.prefix = 2048;
    p.barrier(100, 1024);
    p.scanout();
    assert!(p.overlap);
    p.barrier(4096, 0);
    p.scanout();
    assert!(!p.overlap);
}

#[cfg(test)]
impl Engine {
    pub fn scaled_pixel(&self, x: usize, y: usize) -> u32 {
        let s = self.scaled.as_ref().unwrap();
        let mut enc = self.device.create_command_encoder(&Default::default());
        let addr = (y * 640 * s.k as usize + x) * 4;
        enc.copy_buffer_to_buffer(&s.fb, addr as u64, &self.staging, 0, 4);
        let id = self.queue.submit([enc.finish()]);
        let slice = self.staging.slice(..4);
        slice.map_async(MapMode::Read, |r| r.unwrap());
        self.device
            .poll(PollType::Wait {
                submission_index: Some(id),
                timeout: None,
            })
            .unwrap();
        let pixel = u32::from_ne_bytes(slice.get_mapped_range().unwrap()[..].try_into().unwrap());
        self.staging.unmap();
        pixel
    }
}
