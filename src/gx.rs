//! Streaming GX FIFO, transform, clipping and native-resolution rasterization.
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
const WIDTH: usize = 640;
const HEIGHT: usize = 528;
#[derive(Clone, Copy, Default, Serialize, Deserialize)]
struct Vertex {
    x: f32,
    z: f32,
    w: f32,
    y: f32,
    rgb: [f32; 4],
    uv: [f32; 2],
    // Serialized separately so states with older vertex layouts still load.
    #[serde(skip)]
    extra: [f32; 10],
}
// List-local work only. Resolve any surviving strip endpoints before
// returning to the FIFO so snapshots never contain deferred attributes.
#[derive(Default)]
struct Lighting {
    normal: [f32; 3],
    eye: [f32; 3],
    matrix: u32,
}
#[derive(Clone, Copy, Default)]
struct Input {
    pos: [f32; 3],
    normal: [f32; 3],
    rgb: [f32; 4],
    rgb1: [f32; 4],
    coords: [[f32; 2]; 4],
    matrix: u32,
    matrices: u32,
}
#[cfg(feature = "host-gpu")]
impl Input {
    fn packed(&self) -> [u32; 17] {
        let mut words = [0; 17];
        words[..3].copy_from_slice(&self.pos.map(f32::to_bits));
        words[3..6].copy_from_slice(&self.normal.map(f32::to_bits));
        words[6] = pack_color(self.rgb);
        words[7] = pack_color(self.rgb1);
        for (pair, uv) in words[8..16]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(self.coords)
        {
            *pair = uv.map(f32::to_bits)
        }
        words[16] = self.matrix | self.matrices << 6;
        words
    }
}
// Cache only source attributes. Check every byte spanned by each indexed
// array, including any gaps, before reusing a decode. Matrix contents,
// generated coordinates, lighting, visibility and clipping remain live.
#[derive(Default)]
struct Decoded {
    key: [u32; 7],
    spans: [(usize, usize); 3],
    source: Vec<u8>,
    values: Vec<Input>,
}
impl Decoded {
    fn inputs<'a>(
        &'a mut self,
        g: &Gx,
        bytes: &[u8],
        unique: &[u16],
        ram: &[u8],
    ) -> Option<&'a [Input]> {
        let cp = &g.cp;
        let lo = cp[0x50] & 0x1ffff;
        let vat = cp[0x70 + (g.kind & 7) as usize];
        let normal = matches!(lo, 0x1e00 | 0x1e05);
        if unique.len() < 24
            || unique.len() > 512
            || cp[0x60] & 65535 != 3
            || vat & 15 != 9
            || vat >> 21 & 15 != 7
            || !(normal && matches!(vat >> 9 & 15, 6 | 8) || lo == 0x6600 && vat >> 13 & 15 == 11)
        {
            return None;
        }
        let prefix = if lo == 0x1e05 { 2 } else { 0 };
        if g.need != prefix + 6 {
            return None;
        }
        let mid = if normal { 1 } else { 2 };
        let key = [
            lo,
            vat,
            cp[0x30],
            cp[0xb0],
            cp[0xb0 + mid],
            cp[0xb4],
            unique.len() as u32,
        ];
        let arrays = [0, mid, 4];
        if self.key != key {
            let mut first = [usize::MAX; 3];
            let mut last = [0usize; 3];
            for &i in unique {
                let p = &bytes[i as usize + prefix..];
                for j in 0..3 {
                    let k = short(&p[j * 2..]);
                    first[j] = first[j].min(k);
                    last[j] = last[j].max(k);
                }
            }
            let sizes = [
                12,
                if !normal {
                    4
                } else if vat >> 9 & 15 == 6 {
                    6
                } else {
                    12
                },
                4,
            ];
            self.spans = std::array::from_fn(|j| {
                let stride = (cp[0xb0 + arrays[j]] & 255) as usize;
                (first[j] * stride, (last[j] - first[j]) * stride + sizes[j])
            });
            self.key = key;
            self.values.clear();
        }
        let mut parts = [&[][..]; 3];
        let mut offset = 0;
        let mut hit = self.values.len() == unique.len();
        for j in 0..3 {
            let (start, len) = self.spans[j];
            if offset + len > (unique.len() * 64).min(16384) {
                return None;
            }
            let at = g.array(arrays[j], 0) + start;
            parts[j] = ram.get(at..at + len)?;
            hit = hit && self.source.get(offset..offset + len) == Some(parts[j]);
            offset += len;
        }
        if !hit {
            self.values.clear();
            self.source.clear();
            for part in parts {
                self.source.extend_from_slice(part);
            }
            for &i in unique {
                let at = i as usize;
                self.values.push(g.unpack(&bytes[at..at + g.need], ram)?);
            }
        }
        Some(&self.values)
    }
}
// Cache the topology of a contiguous run of strips. The complete
// header and index bytes and VAT stride must match. Array contents, XF
// matrices and material state are evaluated afresh on every execution.
#[derive(Default)]
struct Plan {
    decoded: Option<Box<Decoded>>,
    bytes: Vec<u8>,
    stride: usize,
    unique: Vec<u16>,
    faces: Vec<[u16; 3]>,
    last: [u16; 2],
    odd: bool,
}
impl Plan {
    fn prepare(&mut self, bytes: &[u8], size: usize) {
        if self.stride == size && self.bytes == bytes {
            return;
        }
        self.decoded = None;
        self.stride = size;
        self.bytes.clear();
        self.bytes.extend_from_slice(bytes);
        self.unique.clear();
        self.faces.clear();
        let mut lookup = [0u16; 256];
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == 0 {
                i += 1;
                continue;
            }
            if bytes[i] != bytes[0] || i + 3 > bytes.len() {
                self.unique.clear();
                return;
            }
            let n = short(&bytes[i + 1..]);
            i += 3;
            if n < 3 || i + n * size > bytes.len() {
                self.unique.clear();
                return;
            }
            let mut last = [0; 2];
            for j in 0..n {
                let record = &bytes[i..i + size];
                let key = vertex_hash(record) * 2;
                let id = if let Some(id) = lookup[key..key + 2].iter().copied().find(|&id| {
                    if id == 0 {
                        return false;
                    }
                    let at = self.unique[usize::from(id - 1)] as usize;
                    record == &bytes[at..at + size]
                }) {
                    id - 1
                } else {
                    self.unique.push(i as u16);
                    lookup[key + 1] = lookup[key];
                    lookup[key] = self.unique.len() as u16;
                    lookup[key] - 1
                };
                if j >= 2 {
                    self.faces.push([last[j & 1], last[1 - (j & 1)], id])
                }
                last = [last[1], id];
                i += size;
            }
            self.last = last;
            self.odd = !n.is_multiple_of(2);
        }
    }
}
struct StripPoint {
    #[cfg(feature = "host-gpu")]
    light_token: u64,
    vertex: Vertex,
    light: Option<Lighting>,
    planes: u32,
    projected: [u32; 7],
    packed: bool,
}
impl StripPoint {
    fn resolve(&mut self, g: &Gx) -> Vertex {
        if let Some(l) = self.light.take() {
            self.vertex.rgb = g.light(0, self.vertex.rgb, l.normal, l.matrix, l.eye);
        }
        self.vertex
    }
}
#[derive(Serialize, Deserialize)]
pub(crate) struct Gx {
    #[cfg(feature = "host-gpu")]
    #[serde(skip)]
    pub engine: Option<crate::raster::Engine>,
    #[serde(skip)]
    transformed: Vec<Vertex>,
    #[serde(skip)]
    strip: Vec<StripPoint>,
    #[serde(skip)]
    plans: Vec<Plan>,
    #[cfg(feature = "host-gpu")]
    #[serde(skip)]
    raw: Vec<(Input, u64)>,
    pub finish: bool,
    pub token: Option<u16>,
    #[serde(skip)]
    pub lists_ns: u64,
    #[serde(skip)]
    pub copy_ns: u64,
    pub bytes: u64,
    pub copies: u64,
    pub triangles: u64,
    pub rejected: u64,
    pub recent: VecDeque<u32>,
    pub tev: [u32; 8],
    pub konst: [u32; 8],
    pub depth: Vec<u32>,
    odd: bool,
    pub cp: Vec<u32>,
    pub bp: Vec<u32>,
    pub(crate) xf: Vec<u32>,
    pub efb: Vec<u32>,
    // Version 3 appends the palette bank after the legacy state payload.
    #[serde(skip)]
    pub tlut: Vec<u8>,
    packet: Vec<u8>,
    need: usize,
    remaining: u16,
    kind: u8,
    vertices: Vec<Vertex>,
    #[serde(skip)]
    attributes: Option<[Attr; 13]>,
    #[serde(skip)]
    attribute_format: u8,
    #[serde(skip)]
    attribute_bytes: usize,
    mask: u32,
}
#[inline]
fn pack_color(rgb: [f32; 4]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is baseline on x86-64. Load exactly four floats.
        // Widen before adding 0.5, preserving the reference tie rule.
        unsafe {
            let rgba = _mm_loadu_ps(rgb.as_ptr());
            let clamped = _mm_min_ps(_mm_max_ps(rgba, _mm_setzero_ps()), _mm_set1_ps(255.));
            let pair = |v| _mm_cvttpd_epi32(_mm_add_pd(_mm_cvtps_pd(v), _mm_set1_pd(0.5)));
            let words = _mm_unpacklo_epi64(pair(clamped), pair(_mm_movehl_ps(clamped, clamped)));
            let halves = _mm_packs_epi32(words, words);
            (_mm_cvtsi128_si32(_mm_packus_epi16(halves, halves)) as u32).swap_bytes()
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    u32::from_be_bytes(rgb.map(|n| (f64::from(n) + 0.5) as u8))
}
fn vertex_hash(record: &[u8]) -> usize {
    let v = match record {
        [a, b, c, ..] if record.len() == 3 => u32::from_be_bytes([0, *a, *b, *c]),
        [a, b] => u16::from_be_bytes([*a, *b]) as u32,
        [a] => *a as u32,
        _ => word(record),
    };
    (v.wrapping_mul(2654435761) >> 25) as usize
}
fn word(data: &[u8]) -> u32 {
    u32::from_be_bytes(data[..4].try_into().unwrap())
}
fn short(data: &[u8]) -> usize {
    u16::from_be_bytes([data[0], data[1]]) as usize
}
fn component(s: &[u8], ty: u32, shift: u32) -> f32 {
    let n = match ty {
        0 => s[0] as f32,
        1 => s[0] as i8 as f32,
        2 => short(s) as f32,
        3 => short(s) as i16 as f32,
        _ => return f32::from_bits(word(s)),
    };
    n * f32::from_bits((127 - shift) << 23)
}
fn color(s: &[u8], ty: u32) -> [f32; 4] {
    let n = short(s) as u32;
    match ty {
        0 => [
            (n >> 11) * 255 / 31,
            (n >> 5 & 63) * 255 / 63,
            (n & 31) * 255 / 31,
            255,
        ]
        .map(|v| v as f32),
        3 => [n >> 12, n >> 8 & 15, n >> 4 & 15, n & 15].map(|v| (v * 17) as f32),
        4 => {
            let v = n << 8 | s[2] as u32;
            [v >> 18, v >> 12 & 63, v >> 6 & 63, v & 63].map(|v| ((v << 2) | (v >> 4)) as f32)
        }
        5 => [s[0], s[1], s[2], s[3]].map(f32::from),
        _ => [s[0], s[1], s[2], 255].map(f32::from),
    }
}
impl Gx {
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "host-gpu")]
            engine: None,
            transformed: Vec::new(),
            strip: Vec::new(),
            plans: Vec::new(),
            #[cfg(feature = "host-gpu")]
            raw: Vec::new(),
            finish: false,
            token: None,
            lists_ns: 0,
            copy_ns: 0,
            bytes: 0,
            copies: 0,
            triangles: 0,
            rejected: 0,
            recent: VecDeque::new(),
            tev: [0; 8],
            konst: [0; 8],
            depth: vec![0xffffff; WIDTH * HEIGHT],
            odd: false,
            cp: vec![0; 256],
            bp: vec![0; 256],
            xf: vec![0; 0x1100],
            efb: vec![0; WIDTH * HEIGHT],
            tlut: vec![0; 512 * 1024],
            packet: Vec::new(),
            need: 0,
            remaining: 0,
            kind: 0,
            vertices: Vec::new(),
            attributes: None,
            attribute_format: 0,
            attribute_bytes: 0,
            mask: 0xffffff,
        }
    }
    pub fn packet_progress(&self) -> (u8, usize, usize, u16) {
        (
            if self.remaining > 0 {
                self.kind
            } else {
                self.packet.first().copied().unwrap_or(0)
            },
            self.packet.len(),
            self.need,
            self.remaining,
        )
    }
    pub fn interpolants(&mut self) -> impl Iterator<Item = &mut [f32; 10]> {
        self.vertices.iter_mut().map(|v| &mut v.extra)
    }
    pub fn valid(&self) -> bool {
        self.cp.len() == 256
            && self.bp.len() == 256
            && self.xf.len() == 0x1100
            && self.efb.len() == WIDTH * HEIGHT
            && self.depth.len() == WIDTH * HEIGHT
            && self.packet.len() <= 65540
            && self.need <= 65541
            && self.vertices.len() <= 4
            && self.recent.len() <= 64
            && self.packet.len() < self.need.max(1)
            && (self.remaining == 0 || self.need > 0)
    }
    /// A payload can be copied at once when it cannot complete a command
    /// until its last byte. Earlier packet boundaries can issue RAM reads.
    #[inline]
    pub fn can_accept_payload(&self, n: usize) -> bool {
        (!self.packet.is_empty() || self.remaining != 0) && self.packet.len() + n <= self.need
    }
    #[inline]
    pub fn payload<const N: usize>(&mut self, data: [u8; N], ram: &mut [u8]) {
        debug_assert!(self.can_accept_payload(N));
        self.packet.extend_from_slice(&data);
        self.bytes += N as u64;
        if self.packet.len() == self.need {
            self.complete(ram, false);
        }
    }
    pub fn feed(&mut self, byte: u8, ram: &mut [u8]) {
        self.push(byte, ram, false)
    }
    fn push(&mut self, byte: u8, ram: &mut [u8], nested: bool) {
        self.bytes += 1;
        if self.packet.is_empty() && self.remaining == 0 {
            self.need = match byte {
                0 | 0x48 => return,
                8 => 6,
                0x10 | 0x20 | 0x28 | 0x30 | 0x38 | 0x61 => 5,
                0x40 => 9,
                0x80..=0xbf => 3,
                _ => {
                    self.rejected += 1;
                    return;
                }
            };
        }
        self.packet.push(byte);
        if self.packet.len() == self.need {
            self.complete(ram, nested);
        }
    }
    fn complete(&mut self, ram: &mut [u8], nested: bool) {
        if self.remaining != 0 {
            if let Some(v) = self.vertex(&self.packet, ram) {
                self.draw(v, ram)
            } else {
                self.rejected += 1
            }
            self.remaining -= 1;
            self.packet.clear();
            return;
        }
        let op = self.packet[0];
        if op == 0x10 && self.packet.len() == 5 {
            self.need = 5 + 4 * ((short(&self.packet[1..]) & 0xfff) + 1);
            return;
        }
        #[cfg(feature = "host-gpu")]
        if matches!(op, 0x10 | 0x20 | 0x28 | 0x30 | 0x38)
            && let Some(xf) = self.engine.as_mut().and_then(|e| e.xf.as_mut())
        {
            let cmd = short(&self.packet[3..]);
            let (base, count) = if op == 0x10 {
                (cmd, (self.packet.len() - 5) / 4)
            } else {
                (cmd & 4095, (cmd >> 12) + 1)
            };
            xf.written(base, count)
        }
        let mut list = None;
        match op {
            8 if self.packet.len() >= 6 => {
                self.attributes = None;
                self.cp[self.packet[1] as usize] = word(&self.packet[2..])
            }
            0x10 if self.packet.len() >= 5 => {
                let base = short(&self.packet[3..]);
                // The packed program also selects the second color channel
                // and ST generators. Rebuild it on XF configuration changes.
                #[cfg(feature = "host-gpu")]
                if base + (self.packet.len() - 5) / 4 > 0x1009
                    && base <= 0x103f
                    && let Some(engine) = &mut self.engine
                {
                    engine.reset_program()
                }
                for (i, v) in self.packet[5..].as_chunks::<4>().0.iter().enumerate() {
                    if let Some(reg) = self.xf.get_mut(base + i) {
                        *reg = word(v)
                    }
                }
            }
            0x20 | 0x28 | 0x30 | 0x38 if self.packet.len() >= 5 => {
                let idx = 12 + ((op - 0x20) / 8) as usize;
                let at = self.array(idx, short(&self.packet[1..]));
                let cmd = short(&self.packet[3..]);
                #[cfg(feature = "host-gpu")]
                if (cmd & 4095) + (cmd >> 12) >= 0x1009
                    && let Some(engine) = &mut self.engine
                {
                    engine.reset_program()
                }
                for j in 0..=cmd >> 12 {
                    if let Some(data) = ram.get(at + j * 4..at + j * 4 + 4) {
                        self.xf[(cmd & 4095) + j] = word(data)
                    }
                }
            }
            0x40 if !nested && self.packet.len() >= 9 => {
                let at = (word(&self.packet[1..]) & 0x3ffffff) as usize;
                let n = word(&self.packet[5..]) as usize;
                if at + n <= ram.len() {
                    list = Some(at..at + n)
                }
            }
            0x61 if self.packet.len() >= 5 => {
                #[cfg(feature = "host-gpu")]
                if let Some(engine) = &mut self.engine {
                    engine.reset_program()
                }
                let v = word(&self.packet[1..]);
                if self.recent.len() == 64 {
                    self.recent.pop_front();
                }
                self.recent.push_back(v);
                let reg = (v >> 24) as usize;
                self.bp[reg] = (self.bp[reg] & !self.mask) | (v & self.mask);
                if (0xe0..=0xe7).contains(&reg) {
                    let dest = if v & 0x800000 == 0 {
                        &mut self.tev
                    } else {
                        &mut self.konst
                    };
                    dest[reg - 0xe0] = self.bp[reg]
                }
                self.mask = if reg == 254 { v & 0xffffff } else { 0xffffff };
                match reg {
                    #[cfg(feature = "host-gpu")]
                    0x66 => {
                        if let Some(engine) = &mut self.engine {
                            engine.invalidate()
                        }
                    }
                    0x65 => {
                        let src = (self.bp[0x64] & 0x1fffff) as usize * 32;
                        let dst = (self.bp[0x65] & 1023) as usize * 512;
                        let n =
                            ((self.bp[0x65] >> 10 & 2047) as usize * 32).min(self.tlut.len() - dst);
                        if let Some(data) = ram.get(src..src + n) {
                            self.tlut[dst..dst + n].copy_from_slice(data);
                            #[cfg(feature = "host-gpu")]
                            if let Some(engine) = &mut self.engine {
                                engine.invalidate()
                            }
                        }
                    }
                    0x45 => self.finish = true,
                    0x47 => self.token = Some(v as u16),
                    0x52 => {
                        let start = std::time::Instant::now();
                        self.copy(ram);
                        self.copy_ns += start.elapsed().as_nanos() as u64
                    }
                    _ => {}
                }
            }
            0x80..=0xbf if self.packet.len() >= 3 => {
                self.begin_draw(op, short(&self.packet[1..]) as u16);
            }
            _ => self.rejected += 1,
        }
        self.packet.clear();
        if let Some(range) = list {
            #[cfg(feature = "host-gpu")]
            if let Some(engine) = &mut self.engine {
                engine.submit_prefix(&mut self.efb, &mut self.depth, engine.prefix_limit());
            }
            let start = std::time::Instant::now();
            let copies = self.copy_ns;
            self.list(range, ram);
            self.lists_ns +=
                (start.elapsed().as_nanos() as u64).saturating_sub(self.copy_ns - copies);
        }
    }
    #[inline]
    fn begin_draw(&mut self, op: u8, count: u16) {
        self.kind = op;
        self.odd = false;
        self.vertices.clear();
        self.remaining = count;
        if self.attributes.is_none() || self.attribute_format != op & 7 {
            self.attribute_format = op & 7;
            let layout = self.layout();
            self.attribute_bytes = layout.iter().map(|a| a.bytes()).sum();
            self.attributes = Some(layout);
        }
        self.need = self.attribute_bytes;
        if self.need == 0 {
            self.remaining = 0;
            self.rejected += 1
        }
    }
    #[inline(never)]
    fn list(&mut self, range: std::ops::Range<usize>, ram: &mut [u8]) {
        #[cfg(feature = "host-gpu")]
        if self
            .engine
            .as_ref()
            .is_some_and(|e| e.xf.as_ref().is_some_and(|x| !x.lighting_only) && !e.failed)
        {
            return self.list_inner::<true>(range, ram);
        }
        self.list_inner::<false>(range, ram)
    }
    #[inline]
    fn strip_triangle<const GPU: bool>(
        &mut self,
        strip: &mut [StripPoint],
        [a, b, id]: [usize; 3],
        ram: &[u8],
    ) {
        self.triangles += 1;
        let flags = [strip[a].planes, strip[b].planes, strip[id].planes];
        if flags[0] & flags[1] & flags[2] != 0 {
            return;
        }
        let planes = flags[0] | flags[1] | flags[2];
        let ids = [a, b, id];
        if planes == 0 {
            let mut p = ids.map(|j| strip[j].projected);
            if let Some(area) = self.visible(&p) {
                // The host computes bounds and mip footprints. For a
                // resident material the GPU can light the vertices and
                // write their final interpolants without a readback.
                #[cfg(feature = "host-gpu")]
                if (GPU
                    || strip[id].light.is_some()
                        && strip[a].light.is_some()
                        && strip[b].light.is_some())
                    && self.engine.as_ref().is_some_and(|e| e.can_transform())
                {
                    let Some(tri) = self.setup_triangle(ids.map(|j| &strip[j].vertex), p, area)
                    else {
                        return;
                    };
                    let engine = self.engine.as_mut().unwrap();
                    if engine.repeat(&tri, ram, &self.tlut) {
                        let mut order = ids;
                        if area < 0 {
                            order.swap(1, 2)
                        }
                        let at = engine.triangle_offset();
                        let xf = engine.xf.as_mut().unwrap();
                        let vertices = order.map(|idx| {
                            if GPU {
                                let (input, token) = &mut self.raw[idx];
                                xf.vertex(&self.xf, token, || input.packed())
                            } else {
                                let pt = &mut strip[idx];
                                let l = pt.light.as_ref().unwrap();
                                xf.light_vertex(
                                    &self.xf,
                                    &mut pt.light_token,
                                    l.eye,
                                    l.normal,
                                    l.matrix,
                                    pt.vertex.rgb,
                                )
                            }
                        });
                        xf.triangle(at, vertices);
                        return;
                    }
                }
                for (pt, j) in p.iter_mut().zip(ids) {
                    let point = &mut strip[j];
                    if !point.packed {
                        let rgb = point.resolve(self).rgb;
                        point.projected[6] = pack_color(rgb);
                        point.packed = true;
                    }
                    pt[6] = point.projected[6];
                }
                self.projected(ids.map(|j| &strip[j].vertex), p, area, ram);
            }
        } else {
            self.clip(ids.map(|j| strip[j].resolve(self)), planes, ram);
        }
    }
    fn planned<const GPU: bool>(&mut self, start: usize, bytes: &[u8], ram: &[u8]) -> bool {
        if self.plans.is_empty() {
            self.plans.resize_with(4096, Plan::default)
        }
        let slot = (start as u32).wrapping_mul(2654435761) as usize >> 20;
        let mut plan = std::mem::take(&mut self.plans[slot]);
        plan.prepare(bytes, self.need);
        let mut strip = std::mem::take(&mut self.strip);
        strip.clear();
        // A rigid, untextured strip with lighting disabled consumes only
        // XYZ. Validate all normal references just as the FIFO would, but
        // avoid decoding them and resolve the constant color once per list.
        let vat = self.cp[0x70 + (self.kind & 7) as usize];
        let flat = self.need == 4
            && self.cp[0x50] & 0x1ffff == 0x1e00
            && self.cp[0x60] & 0xffff == 0
            && vat & 15 == 9
            && matches!(vat >> 9 & 15, 6 | 8)
            && self.xf[0x101a] != 0
            && self.xf[0x103f] == 0
            && self.xf[0x1009] == 1
            && (self.xf[0x100e] | self.xf[0x1010]) & 2 == 0;
        let ok = !plan.unique.is_empty()
            && if flat {
                let rgb = self.unlit(0, [255.; 4]);
                let color = pack_color(rgb);
                let normal_size = if vat >> 9 & 15 == 6 { 6 } else { 12 };
                let matrix = self.cp[0x30] & 63;
                plan.unique.iter().all(|&offset| {
                    let data = &bytes[usize::from(offset)..];
                    if self.array(1, short(&data[2..])) + normal_size > ram.len() {
                        return false;
                    }
                    let at = self.array(0, short(data));
                    let Some(p) = ram.get(at..at + 12) else {
                        return false;
                    };
                    let pos = std::array::from_fn(|j| f32::from_bits(word(&p[j * 4..])));
                    let [x, y, z, w] = self.viewport(self.eye_space(pos, matrix));
                    if ![x, y, z, w].iter().all(|c| c.is_finite()) {
                        return false;
                    }
                    let vertex = Vertex {
                        x,
                        y,
                        z,
                        w,
                        rgb,
                        ..Default::default()
                    };
                    let planes = vertex.outside();
                    let mut projected = if planes == 0 {
                        vertex.project()
                    } else {
                        [0; 7]
                    };
                    projected[6] = color;
                    strip.push(StripPoint {
                        #[cfg(feature = "host-gpu")]
                        light_token: 0,
                        vertex,
                        planes,
                        projected,
                        light: None,
                        packed: true,
                    });
                    true
                })
            } else {
                let cached = plan.decoded.get_or_insert_with(Default::default).inputs(
                    self,
                    bytes,
                    &plan.unique,
                    ram,
                );
                plan.unique.iter().enumerate().all(|(i, &offset)| {
                    let at = usize::from(offset);
                    let mut light = None;
                    let input = match cached {
                        Some(values) => Some(values[i]),
                        None => self.unpack(&bytes[at..at + self.need], ram),
                    };
                    let Some(input) = input else {
                        return false;
                    };
                    let Some(v) = self.transform::<true>(input, &mut light) else {
                        return false;
                    };
                    #[cfg(feature = "host-gpu")]
                    if GPU {
                        self.raw.push((input, 0));
                    }
                    let planes = v.outside();
                    let projected = if planes == 0 { v.project() } else { [0; 7] };
                    strip.push(StripPoint {
                        #[cfg(feature = "host-gpu")]
                        light_token: 0,
                        vertex: v,
                        light,
                        planes,
                        projected,
                        packed: false,
                    });
                    true
                })
            };
        if ok {
            for ids in &plan.faces {
                if flat {
                    self.strip_triangle::<false>(&mut strip, ids.map(usize::from), ram);
                } else {
                    self.strip_triangle::<GPU>(&mut strip, ids.map(usize::from), ram);
                }
            }
            for j in plan.last {
                let v = strip[usize::from(j)].resolve(self);
                self.vertices.push(v)
            }
            self.odd = plan.odd;
            self.remaining = 0;
            self.bytes += bytes.len() as u64;
        }
        self.strip = strip;
        self.plans[slot] = plan;
        ok
    }
    fn list_inner<const GPU: bool>(&mut self, mut range: std::ops::Range<usize>, ram: &mut [u8]) {
        #[cfg(feature = "host-gpu")]
        if GPU {
            self.raw.clear()
        }
        if self.remaining == 0
            && self.packet.is_empty()
            && (48..=16384).contains(&range.len())
            && ram[range.start] & 0xf8 == 0x98
        {
            let input = &ram[range.clone()];
            // Establish the VAT before consulting a cached index stream.
            self.begin_draw(input[0], short(&input[1..]) as u16);
            if self.need != 0 && self.planned::<GPU>(range.start, input, ram) {
                return;
            }
            #[cfg(feature = "host-gpu")]
            if GPU {
                self.raw.clear();
            }
            // Invalid records need the ordinary per-vertex rejection rules.
            // Resume immediately after the header already consumed above.
            self.bytes += 3;
            range.start += 3;
        }
        // No CPU writes can interleave these records. Drop all prior
        // matches on a register change, copy or vertex format change.
        let mut offsets = [0u32; 128];
        let mut strip = std::mem::take(&mut self.strip);
        strip.clear();
        let mut cache = [(0u32, 0usize); 128];
        self.transformed.resize(128, Vertex::default());
        let mut first = range.start;
        let mut format = self.kind & 7;
        let mut i = range.start;
        while i < range.end {
            // Decode a complete primitive header without three trips through
            // the byte FIFO. Partial headers still cross list boundaries.
            if self.remaining == 0 && self.packet.is_empty() {
                let op = ram[i];
                if op == 0 {
                    let start = i;
                    while i < range.end && ram[i] == 0 {
                        i += 1;
                    }
                    self.bytes += (i - start) as u64;
                    continue;
                }
                if (0x80..=0xbf).contains(&op) && range.end - i >= 3 {
                    self.begin_draw(op, short(&ram[i + 1..]) as u16);
                    self.bytes += 3;
                    i += 3;
                    continue;
                }
            }
            // A vertex batch in a display list is already contiguous in
            // RAM. Decode complete records in place and preserve partial
            // packets for the next FIFO submission.
            if self.remaining != 0
                && self.packet.is_empty()
                && self.need > 0
                && self.need <= range.end - i
            {
                let n = (self.remaining as usize).min((range.end - i) / self.need);
                let end = i + n * self.need;
                let size = self.need;

                if format != self.kind & 7 {
                    first = i;
                    format = self.kind & 7
                }
                if self.kind & 0xf8 == 0x98
                    && self.vertices.is_empty()
                    && n == self.remaining as usize
                {
                    // Discard entries only between draws. Register and VAT
                    // barriers invalidate hits via the source offset.
                    if strip.len() >= 512 {
                        strip.clear();
                        #[cfg(feature = "host-gpu")]
                        if GPU {
                            self.raw.clear()
                        }
                        cache.fill((0, 0));
                    }
                    let mut prev = [0usize; 2];
                    let mut used = 0;
                    for (j, record) in ram[i..end].chunks_exact(size).enumerate() {
                        let key = vertex_hash(record);
                        let (old, mut id) = cache[key];
                        let old = old as usize;
                        if old <= first || ram[old - 1..old - 1 + size] != *record {
                            let mut light = None;
                            let Some(input) = self.unpack(record, ram) else {
                                self.rejected += 1;
                                continue;
                            };
                            let Some(vertex) = self.transform::<true>(input, &mut light) else {
                                self.rejected += 1;
                                continue;
                            };
                            let planes = vertex.outside();
                            let projected = if planes == 0 {
                                vertex.project()
                            } else {
                                [0; 7]
                            };
                            id = strip.len();
                            #[cfg(feature = "host-gpu")]
                            if GPU {
                                self.raw.push((input, 0))
                            }
                            strip.push(StripPoint {
                                #[cfg(feature = "host-gpu")]
                                light_token: 0,
                                vertex,
                                planes,
                                projected,
                                light,
                                packed: false,
                            });
                            cache[key] = ((i + j * size + 1) as u32, id);
                        }
                        if used < 2 {
                            prev[used] = id;
                            used += 1;
                            continue;
                        }
                        let [a, b] = if self.odd { [prev[1], prev[0]] } else { prev };
                        self.odd = !self.odd;
                        prev = [prev[1], id];
                        self.strip_triangle::<GPU>(&mut strip, [a, b, id], ram);
                    }
                    // A complete following header discards both endpoints.
                    // Preserve them when the FIFO can observe a partial draw.
                    if end + 3 > range.end || !(0x80..=0xbf).contains(&ram[end]) {
                        for j in &prev[..used] {
                            let v = strip[*j].resolve(self);
                            self.vertices.push(v);
                        }
                    }
                } else {
                    for (j, record) in ram[i..end].chunks_exact(size).enumerate() {
                        let decoded = {
                            let key = vertex_hash(record);
                            let old = offsets[key] as usize;
                            if old > first && ram[old - 1..old - 1 + size] == *record {
                                Some(self.transformed[key])
                            } else {
                                let value = self.vertex(record, ram);
                                if let Some(v) = value {
                                    self.transformed[key] = v;
                                    offsets[key] = (i + j * size + 1) as u32;
                                }
                                value
                            }
                        };
                        if let Some(v) = decoded {
                            self.draw(v, ram)
                        } else {
                            self.rejected += 1
                        }
                    }
                }
                self.remaining -= n as u16;
                self.bytes += (end - i) as u64;
                i = end;
            } else {
                if self.packet.is_empty() && !(0x80..=0xbf).contains(&ram[i]) && ram[i] != 0 {
                    first = i + 1
                }
                self.push(ram[i], ram, true);
                i += 1;
            }
        }
        self.strip = strip;
    }
    fn array(&self, i: usize, index: usize) -> usize {
        (self.cp[0xa0 + i] & 0x3ffffff) as usize + (self.cp[0xb0 + i] & 255) as usize * index
    }
    fn layout(&self) -> [Attr; 13] {
        let fmt = (self.kind & 7) as usize;
        let (lo, hi) = (self.cp[0x50], self.cp[0x60]);
        let (a, b, c) = (
            self.cp[0x70 + fmt],
            self.cp[0x80 + fmt],
            self.cp[0x90 + fmt],
        );
        let mut parts = [Attr::default(); 13];
        parts[0] = Attr {
            mode: 1,
            size: (lo & 511).count_ones() as usize,
            ..Default::default()
        };
        for i in 0..12 {
            let mode = if i < 4 {
                lo >> (9 + 2 * i)
            } else {
                hi >> (2 * i - 8)
            } & 3;
            let spec = match i {
                0 => a,
                1 => a >> 9,
                2 => a >> 13,
                3 => a >> 17,
                4 => a >> 21,
                5..=8 => b >> (9 * (i - 5)),
                _ => c >> (5 + 9 * (i - 9)),
            };
            let ty = spec >> 1 & 7;
            let unit = match ty {
                0 | 1 => 1,
                2 | 3 => 2,
                _ => 4,
            };
            let size = match i {
                0 => unit * (2 + (spec & 1) as usize),
                1 => unit * if spec & 1 != 0 { 9 } else { 3 },
                2 | 3 => match ty {
                    0 | 3 => 2,
                    1 | 4 => 3,
                    _ => 4,
                },
                _ => unit * (1 + (spec & 1) as usize),
            };
            parts[i + 1] = Attr {
                mode,
                size,
                ty,
                unit,
                triple: i == 1 && spec & 1 != 0 && a >> 31 != 0,
            };
        }
        parts
    }
    fn vertex(&self, packet: &[u8], ram: &[u8]) -> Option<Vertex> {
        self.transform::<false>(self.unpack(packet, ram)?, &mut None)
    }
    #[inline(always)]
    fn unpack(&self, packet: &[u8], ram: &[u8]) -> Option<Input> {
        let pos;
        let mut normal = [0.0; 3];
        let mut rgb = [255.0; 4];
        let mut coords = [[0.; 2]; 4];
        let rgb1 = [255.; 4];
        let mut matrices = self.cp[0x30] >> 6;
        let mut matrix = self.cp[0x30] & 63;

        let vat = self.cp[0x70 + (self.kind & 7) as usize];
        // Common indexed layouts use 16-bit indices into packed XYZ,
        // normal, optional RGBA8 and ST arrays. Decode complete records
        // directly, retaining the generic path for all other VATs.
        let lo = self.cp[0x50] & 0x1ffff;
        let color_index = lo & 0x6000 != 0;
        let hi = self.cp[0x60] & 0xffff;
        if matches!(lo, 0x400 | 0x5400 | 0x600)
            && hi == 2 + u32::from(lo == 0x600)
            && vat & 15 == 9
            && vat >> 21 & 15 == 9
            && (lo != 0x5400 || (vat >> 13 & 15 == 11 && vat >> 9 & 15 == 8))
        {
            // Packed byte indices and their 16-bit position/ST variant.
            let indexed = |j: usize, index: usize, n: usize| {
                let p = self.array(j, index);
                ram.get(p..p + n)
            };
            let (pi, ti) = if lo == 0x600 {
                let b = packet.get(..4)?;
                (short(b), short(&b[2..]))
            } else {
                let b = packet.get(..if lo == 0x5400 { 4 } else { 2 })?;
                if lo == 0x5400 {
                    let n = indexed(1, b[1] as usize, 12)?;
                    normal = std::array::from_fn(|j| f32::from_bits(word(&n[j * 4..])));
                    let c = indexed(2, b[2] as usize, 4)?;
                    rgb = std::array::from_fn(|i| c[i] as f32);
                }
                (b[0] as usize, b[b.len() - 1] as usize)
            };
            let p = indexed(0, pi, 12)?;
            let t = indexed(4, ti, 8)?;
            pos = std::array::from_fn(|j| f32::from_bits(word(&p[j * 4..])));
            coords[0] = [f32::from_bits(word(t)), f32::from_bits(word(&t[4..]))];
        } else if lo == 0x6600
            && matches!(hi, 3 | 15)
            && vat & 15 == 9
            && vat >> 13 & 15 == 11
            && vat >> 21 & 15 == 7
            && (hi == 3 || self.cp[0x80 + (self.kind & 7) as usize] & 15 == 7)
        {
            let b = packet.get(..if hi == 3 { 6 } else { 8 })?;
            let at = self.array(0, short(b));
            let p = ram.get(at..at + 12)?;
            pos = std::array::from_fn(|i| f32::from_bits(word(&p[4 * i..])));
            let at = self.array(2, short(&b[2..]));
            rgb = ram.get(at..at + 4)?.first_chunk::<4>()?.map(f32::from);
            for (j, st) in coords
                .iter_mut()
                .take(if hi == 3 { 1 } else { 2 })
                .enumerate()
            {
                let at = self.array(4 + j, short(&b[4 + j * 2..]));
                let t = ram.get(at..at + 4)?;
                let shift = if j == 0 {
                    vat >> 25
                } else {
                    self.cp[0x80 + (self.kind & 7) as usize] >> 4
                } & 31;
                let scale = f32::from_bits((127 - shift) << 23);
                *st = [
                    short(t) as i16 as f32 * scale,
                    short(&t[2..]) as i16 as f32 * scale,
                ];
            }
        } else if matches!(lo & !0x1ff, 0x7e00 | 0x1e00)
            && (hi == 3 || hi == 0)
            && matches!(vat & 15, 7 | 9)
            && matches!(vat >> 9 & 15, 6 | 8)
            && (!color_index || vat >> 13 & 15 == 11)
            && (hi == 0 || vat >> 21 & 15 == 7)
        {
            let prefix = (lo & 0x1ff).count_ones() as usize;
            let indices = packet.get(..prefix)?;
            if lo & 1 != 0 {
                matrix = u32::from(indices[0] & 63);
            }
            let mut mask = lo >> 1 & 15;
            let mut k = (lo & 1) as usize;
            while mask != 0 {
                let shift = 6 * mask.trailing_zeros();
                matrices = (matrices & !(63 << shift)) | (u32::from(indices[k] & 63) << shift);
                mask &= mask - 1;
                k += 1;
            }
            let size = 4 + 2 * usize::from(color_index) + 2 * usize::from(hi == 3);
            let data = packet.get(prefix..prefix + size)?;
            let get = |j: usize, off: usize, n: usize| {
                let p = self.array(j, short(&data[off..]));
                ram.get(p..p + n)
            };
            let scaled =
                |s: &[u8], shift: u32| short(s) as i16 as f32 * f32::from_bits((127 - shift) << 23);
            if vat & 15 == 7 {
                let p = get(0, 0, 6)?;
                pos = std::array::from_fn(|i| scaled(&p[2 * i..], vat >> 4 & 31));
            } else {
                let p = get(0, 0, 12)?;
                pos = std::array::from_fn(|i| f32::from_bits(word(&p[4 * i..])));
            }
            if vat >> 9 & 15 == 6 {
                let n = get(1, 2, 6)?;
                normal = std::array::from_fn(|i| scaled(&n[2 * i..], 14));
            } else {
                let n = get(1, 2, 12)?;
                normal = std::array::from_fn(|i| f32::from_bits(word(&n[4 * i..])));
            }
            if color_index {
                let c = get(2, 4, 4)?;
                rgb = std::array::from_fn(|i| c[i] as f32);
            }
            if hi != 0 {
                let st = get(4, if color_index { 6 } else { 4 }, 4)?;
                coords[0] = [scaled(st, vat >> 25 & 31), scaled(&st[2..], vat >> 25 & 31)];
            }
        } else {
            return self.unpack_generic(packet, ram);
        }
        Some(Input {
            pos,
            normal,
            rgb,
            rgb1,
            coords,
            matrix,
            matrices,
        })
    }
    #[inline(never)]
    fn unpack_generic(&self, packet: &[u8], ram: &[u8]) -> Option<Input> {
        let mut pos = [0.0; 3];
        let mut normal = [0.0; 3];
        let mut rgb = [255.0; 4];
        let mut coords = [[0.; 2]; 4];
        let mut rgb1 = [255.; 4];
        let count = (self.xf[0x103f] as usize).min(4);
        let mut matrices = self.cp[0x30] >> 6;
        let mut matrix = self.cp[0x30] & 63;

        let vat = self.cp[0x70 + (self.kind & 7) as usize];
        let mut at = 0;
        // A state may be restored partway through a draw.
        let restored;
        let layout = if let Some(layout) = &self.attributes {
            layout
        } else {
            restored = self.layout();
            &restored
        };
        for (j, attr) in layout[..if count > 1 || self.xf[0x1040] >> 7 & 31 > 5 {
            9
        } else {
            6
        }]
            .iter()
            .enumerate()
        {
            let n = attr.bytes();
            if n == 0 {
                continue;
            }
            let data = packet.get(at..at + n)?;
            at += n;
            if j == 0 {
                let mut mask = self.cp[0x50] >> 1 & 15;
                let mut off = (self.cp[0x50] & 1) as usize;
                while mask != 0 {
                    let shift = 6 * mask.trailing_zeros();
                    matrices = (matrices & !(63 << shift)) | (u32::from(data[off] & 63) << shift);
                    mask &= mask - 1;
                    off += 1;
                }
                if self.cp[0x50] & 1 != 0 {
                    matrix = (data[0] & 63) as u32
                }
                continue;
            }

            let s = if attr.mode == 1 {
                data
            } else {
                let p = self.array(
                    j - 1,
                    if attr.mode == 2 {
                        data[0] as usize
                    } else {
                        short(data)
                    },
                );
                ram.get(p..p + attr.size)?
            };
            if j == 1 {
                let read =
                    |index: usize| component(&s[index * attr.unit..], attr.ty, vat >> 4 & 31);
                pos = [
                    read(0),
                    read(1),
                    if s.len() > 2 * attr.unit { read(2) } else { 0. },
                ];
            } else if j == 2 {
                normal = std::array::from_fn(|i| {
                    component(
                        &s[i * attr.unit..],
                        attr.ty,
                        if attr.unit == 1 { 6 } else { 14 },
                    )
                });
            } else if j == 3 || j == 4 {
                let target = if j == 3 { &mut rgb } else { &mut rgb1 };
                *target = color(s, attr.ty);
            } else {
                let shift = if j == 5 {
                    vat >> 25
                } else {
                    self.cp[0x80 + (self.kind & 7) as usize] >> (4 + 9 * (j - 6))
                } & 31;
                coords[j - 5][0] = component(s, attr.ty, shift);
                if s.len() > attr.unit {
                    coords[j - 5][1] = component(&s[attr.unit..], attr.ty, shift)
                }
            }
        }
        Some(Input {
            pos,
            normal,
            rgb,
            rgb1,
            coords,
            matrix,
            matrices,
        })
    }
    #[inline(always)]
    fn eye_space(&self, [x, y, z]: [f32; 3], matrix: u32) -> [f32; 3] {
        let f = |i: usize| f32::from_bits(self.xf[i]);
        let row = |i: usize| {
            let r = matrix as usize * 4 + i * 4;
            f(r) * x + f(r + 1) * y + f(r + 2) * z + f(r + 3)
        };
        [row(0), row(1), row(2)]
    }
    #[inline(always)]
    fn viewport(&self, [u, v, t]: [f32; 3]) -> [f32; 4] {
        let f = |i: usize| f32::from_bits(self.xf[i]);
        let ortho = self.xf[0x1026] != 0;
        let w = if ortho { 1.0 } else { -t };

        let offset = if ortho { 1.0 } else { t };
        let x = (f(0x1020) * u + f(0x1021) * offset) * f(0x101a) + (f(0x101d) - 342.0) * w;
        let y = (f(0x1022) * v + f(0x1023) * offset) * f(0x101b) + (f(0x101e) - 342.0) * w;
        let z = (f(0x1024) * t + f(0x1025)) * f(0x101c) + f(0x101f) * w;
        [x, y, z, w]
    }
    #[inline(always)]
    fn transform<const DEFER: bool>(
        &self,
        input: Input,
        light: &mut Option<Lighting>,
    ) -> Option<Vertex> {
        let Input {
            pos,
            normal,
            mut rgb,
            rgb1,
            coords,
            matrix,
            matrices,
        } = input;
        let count = (self.xf[0x103f] as usize).min(4);
        let mut extra = [0.; 10];
        let mut uv = coords[0];
        if count > 0 {
            uv = self.texgen(0, matrices & 63, pos, normal, &coords);
            for k in 1..count {
                let st = self.texgen(k, matrices >> (k * 6) & 63, pos, normal, &coords);
                extra[2 * k - 2..2 * k].copy_from_slice(&st)
            }
        }
        let [mut x, mut y, mut z] = pos;
        let mut w = 1.0;
        if self.xf[0x101a] != 0 {
            let [u, v, t] = self.eye_space(pos, matrix);
            if DEFER && self.xf[0x1009] == 1 && (self.xf[0x100e] | self.xf[0x1010]) & 2 != 0 {
                *light = Some(Lighting {
                    normal,
                    matrix,
                    eye: [u, v, t],
                });
            } else if self.xf[0x1009] == 1 && (self.xf[0x100e] | self.xf[0x1010]) & 2 == 0 {
                rgb = self.unlit(0, rgb);
            } else if self.xf[0x1009] != 0 {
                rgb = self.light(0, rgb, normal, matrix, [u, v, t]);
                if self.xf[0x1009] > 1 {
                    extra[6..].copy_from_slice(&self.light(1, rgb1, normal, matrix, [u, v, t]))
                }
            }
            [x, y, z, w] = self.viewport([u, v, t]);
        }

        ([x, y, z, w].iter().all(|v| v.is_finite())).then_some(Vertex {
            x,
            y,
            z,
            w,
            rgb,
            uv,
            extra,
        })
    }
    #[inline(always)]
    fn texgen(
        &self,
        index: usize,
        matrix: u32,
        pos: [f32; 3],
        normal: [f32; 3],
        coords: &[[f32; 2]; 4],
    ) -> [f32; 2] {
        let xf = &self.xf;
        let config = xf[0x1040 + index];
        let source = (config >> 7 & 31) as usize;
        let uv = coords
            .get(source.wrapping_sub(5))
            .copied()
            .unwrap_or(coords[index]);
        if config & 0x70 != 0 {
            return uv;
        }
        let mut source = match config >> 7 & 31 {
            0 => pos,
            1 => normal,
            5..=8 => [uv[0], uv[1], 1.],
            _ => return uv,
        };
        if config & 4 == 0 {
            source[2] = 1.
        }
        let rows = |start: usize, src: [f32; 3], project: bool| {
            let row = |i: usize| {
                let j = start + i * 4;
                src[0] * f32::from_bits(xf[j])
                    + src[1] * f32::from_bits(xf[j + 1])
                    + src[2] * f32::from_bits(xf[j + 2])
                    + f32::from_bits(xf[j + 3])
            };
            [row(0), row(1), if project { row(2) } else { 1. }]
        };
        let mut stq = rows(matrix as usize * 4, source, config & 2 != 0);
        if xf[0x1012] & 1 != 0 {
            let dual = xf[0x1050 + index];
            if dual & 256 != 0 {
                let len = dot(stq, stq).sqrt();
                if len > 0. {
                    stq = stq.map(|n| n / len)
                }
            }
            stq = rows(0x500 + (dual as usize & 63) * 4, stq, true);
        }
        let [s, t, q] = stq;
        if q == 1. || q == 0. {
            [s, t]
        } else {
            [s / q, t / q]
        }
    }
    #[inline]
    fn draw(&mut self, v: Vertex, ram: &[u8]) {
        let kind = self.kind & 0xf8;
        if self.vertices.len() >= 4 {
            self.vertices.clear()
        }
        match (kind, self.vertices.as_slice()) {
            (0x80 | 0x88, &[a, b, c]) => {
                self.vertices.clear();
                self.triangle(a, b, c, ram);
                self.triangle(a, c, v, ram)
            }
            (0x90 | 0x98 | 0xa0, &[a, b]) => {
                match kind {
                    0x98 => {
                        self.vertices[0] = b;
                        self.vertices[1] = v
                    }
                    0xa0 => self.vertices[1] = v,
                    _ => self.vertices.clear(),
                }
                let reverse = kind == 0x98 && self.odd;
                self.odd = !self.odd;
                if reverse {
                    self.triangle(b, a, v, ram)
                } else {
                    self.triangle(a, b, v, ram)
                }
            }
            _ => self.vertices.push(v),
        }
    }
    #[inline]
    fn triangle(&mut self, a: Vertex, b: Vertex, c: Vertex, ram: &[u8]) {
        self.triangles += 1;
        let input = [a, b, c];
        let flags = [a.outside(), b.outside(), c.outside()];
        if flags[0] & flags[1] & flags[2] != 0 {
            return;
        }
        let planes = flags[0] | flags[1] | flags[2];
        if planes == 0 {
            self.raster(input, ram);
            return;
        }
        self.clip(input, planes, ram)
    }
    #[inline(never)]
    fn clip(&mut self, input: [Vertex; 3], mut planes: u32, ram: &[u8]) {
        // Clip before dividing by W. Preserve strip parity and all varyings.
        let mut buffers = [[Vertex::default(); 12]; 2];
        let [mut src, mut dst] = buffers.each_mut();
        src[..3].copy_from_slice(&input);
        let mut n = 3;
        while planes != 0 {
            let plane = planes.trailing_zeros();
            planes &= planes - 1;
            let mut last = src[n - 1];
            let mut d = last.distance(plane);
            let mut len = 0;
            for &v in &src[..n] {
                let next = v.distance(plane);
                if (next >= 0.) != (d >= 0.) {
                    dst[len] = last.interpolate(v, d / (d - next));
                    len += 1
                }
                if next >= 0. {
                    dst[len] = v;
                    len += 1
                }
                last = v;
                d = next;
            }
            if len < 3 {
                return;
            }
            std::mem::swap(&mut src, &mut dst);
            n = len;
        }
        for i in 2..n {
            self.raster([src[0], src[i - 1], src[i]], ram)
        }
    }
    fn raster(&mut self, v: [Vertex; 3], ram: &[u8]) {
        let mut p = v.map(|v| v.project());
        if let Some(area) = self.visible(&p) {
            for (pt, vertex) in p.iter_mut().zip(&v) {
                pt[6] = pack_color(vertex.rgb);
            }
            self.projected(v.each_ref(), p, area, ram)
        }
    }
    #[inline]
    fn visible(&self, p: &[[u32; 7]; 3]) -> Option<i32> {
        let area = edge(&p[0], &p[1], p[2][0] as i32, p[2][1] as i32);
        let cull = self.bp[0] >> 14 & 3;
        (area != 0 && cull != 3 && !(cull == 1 && area < 0 || cull == 2 && area > 0))
            .then_some(area)
    }
    #[inline]
    fn setup_triangle(
        &self,
        v: [&Vertex; 3],
        mut p: [[u32; 7]; 3],
        area: i32,
    ) -> Option<[u32; 45]> {
        let (a, b, off) = (self.bp[32], self.bp[33], self.bp[0x59]);
        let clip = |shift: u32, offset: i32, limit: usize| {
            if b == 0 {
                return (0, limit);
            }
            let s = |v: u32| ((v >> shift & 2047) as i32 - offset).clamp(0, limit as i32) as usize;
            (s(a), (s(b) + 1).min(limit))
        };
        let (left, right) = clip(12, 2 * (off & 1023) as i32, WIDTH);
        let (top, bottom) = clip(0, 2 * (off >> 10 & 1023) as i32, HEIGHT);
        let span = |i: usize, low: usize, high: usize| {
            let v = p.map(|a| a[i] as usize);
            (
                low.max(v.into_iter().min().unwrap() / 16),
                high.min(v.into_iter().max().unwrap().div_ceil(16)),
            )
        };
        let (x0, x1) = span(0, left, right);
        let (y0, y1) = span(1, top, bottom);
        if x0 >= x1 || y0 >= y1 {
            return None;
        }

        if area < 0 {
            p.swap(1, 2)
        }

        let mut tri = [0u32; 45];
        if self.xf[0x103f] > 1 || self.xf[0x1009] > 1 {
            let verts = if area < 0 {
                [&v[0], &v[2], &v[1]]
            } else {
                [&v[0], &v[1], &v[2]]
            };
            for (dst, pt) in tri[24..].as_chunks_mut::<7>().0.iter_mut().zip(verts) {
                for (d, x) in dst[..6].iter_mut().zip(pt.extra) {
                    *d = x.to_bits()
                }
                dst[6] = pack_color(pt.extra[6..].try_into().unwrap())
            }
        }
        for i in 0..3 {
            tri[i * 7..i * 7 + 7].copy_from_slice(&p[i])
        }

        tri[21] = x0 as u32 | (y0 as u32) << 16;
        tri[22] = x1 as u32 | (y1 as u32) << 16;
        Some(tri)
    }
    #[inline(always)]
    fn projected(&mut self, v: [&Vertex; 3], p: [[u32; 7]; 3], area: i32, ram: &[u8]) {
        let Some(tri) = self.setup_triangle(v, p, area) else {
            return;
        };
        #[cfg(feature = "host-gpu")]
        if self.remaining != 0
            && let Some(engine) = &mut self.engine
            && engine.repeat(&tri, ram, &self.tlut)
        {
            return;
        }
        self.submit_triangle(tri, ram)
    }
    #[inline(never)]
    fn submit_triangle(&mut self, tri: [u32; 45], ram: &[u8]) {
        let program = crate::material::Program::build(self);
        #[cfg(feature = "host-gpu")]
        if let Some(engine) = &mut self.engine
            && !engine.failed
        {
            engine.split(&program, &mut self.efb, &mut self.depth);
            if engine.enqueue(&tri, &program, ram, &self.tlut) {
                return;
            }
            engine.flush(&mut self.efb, &mut self.depth);
            if engine.enqueue(&tri, &program, ram, &self.tlut) {
                return;
            }
        }
        #[cfg(feature = "host-gpu")]
        if let Some(engine) = &mut self.engine {
            engine.invalidate_frame()
        }
        let mut program = program;
        program.select_levels(program.levels(&tri));
        let material = crate::material::Material::with_palette(program, ram, &self.tlut);
        software(&tri, &material, &mut self.efb, &mut self.depth);
    }
    pub fn flush(&mut self) {
        #[cfg(feature = "host-gpu")]
        if let Some(engine) = &mut self.engine {
            engine.flush(&mut self.efb, &mut self.depth)
        }
    }
    fn copy(&mut self, ram: &mut [u8]) {
        let start = self.bp[0x49] as usize;
        let extent = self.bp[0x4a] as usize;
        let (x, y) = (start & 1023, start >> 10 & 1023);
        if x >= WIDTH || y >= HEIGHT {
            self.flush();
            return;
        }
        let width = ((extent & 1023) + 1).min(WIDTH - x);
        let height = ((extent >> 10 & 1023) + 1).min(HEIGHT - y);
        let dest = self.bp[0x4b] as usize * 32;
        let stride = (self.bp[0x4d] & 1023) as usize * 32;
        let clear = (self.bp[0x4f] & 65535) << 16 | (self.bp[0x50] & 65535);
        let display = self.bp[0x52] & 0x4000 != 0;
        let step = if self.bp[0x52] & 1024 != 0 {
            (self.bp[0x4e] & 511) as usize
        } else {
            256
        };
        let step = if step == 0 { 256 } else { step };
        let rows = (((height - 1) * 256) / step + 1).min(1024);
        #[cfg(not(feature = "host-gpu"))]
        let encoded = false;
        #[cfg(feature = "host-gpu")]
        let encoded = if let Some(engine) = &mut self.engine {
            let cmd = self.bp[0x52];
            // Texture copies observe only native samples. An immediate
            // copy-clear kills enhanced pixels without displaying them.
            if !display && cmd & 0x800 != 0 {
                engine.overwritten = [
                    (x | y << 16) as u32,
                    ((x + width) | (y + height) << 16) as u32,
                ];
            }
            let fmt = if display {
                16
            } else {
                (cmd >> 4 & 7) | (cmd & 8)
            };
            let sample = if display {
                step
            } else if cmd & 512 == 0 {
                1
            } else {
                2
            };
            let shape = match fmt {
                16 if width.is_multiple_of(2) => (width * 2, rows),
                16 => (0, 0),
                _ => {
                    let (tw, th) = match fmt {
                        0 => (8, 8),
                        1 | 2 | 7..=10 => (8, 4),
                        _ => (4, 4),
                    };
                    let tile_size = if fmt == 6 { 64 } else { 32 };
                    (
                        (width / sample).div_ceil(tw) * tile_size,
                        (height / sample).div_ceil(th),
                    )
                }
            };
            stride != 0
                && stride == shape.0
                && ram
                    .get_mut(dest..dest + stride * shape.1)
                    .is_some_and(|dst| {
                        engine.encode_copy(
                            &mut self.efb,
                            &mut self.depth,
                            crate::raster::Transfer {
                                rect: [x, y, width, height],
                                step: sample,
                                format: fmt | if !display && cmd & 0x8000 != 0 { 32 } else { 0 },
                                pixel_format: self.bp[0x43] & 7,
                                stride,
                                dst,
                            },
                        )
                    })
        } else {
            false
        };
        #[cfg(feature = "host-gpu")]
        if !encoded && let Some(engine) = &mut self.engine {
            let z = !display && self.bp[0x43] & 7 == 3;
            engine.copy_rows(
                &mut self.efb,
                &mut self.depth,
                y as u32..(y + height) as u32,
                z,
                self.bp[0x52] & 0x800 != 0,
            );
        }
        if !display && !encoded {
            self.texture_copy(ram, dest, stride, [x, y, width, height]);
        }
        if display {
            if !encoded && stride >= width * 2 {
                for row in 0..rows {
                    let p = (y + ((row * step) >> 8)) * WIDTH + x;
                    let line = &self.efb[p..p + width];
                    let out = dest + row * stride;
                    let Some(data) = ram.get_mut(out..out + width * 2) else {
                        break;
                    };
                    for (dst, src) in data
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(line.as_chunks::<2>().0)
                    {
                        dst.copy_from_slice(&yuv(src[0], src[1]))
                    }
                }
            }
            #[cfg(feature = "host-gpu")]
            if let Some(engine) = &mut self.engine {
                engine.capture(ram, dest, stride, [x, y, width, rows, step])
            }
            self.copies += 1
        }
        if self.bp[0x52] & 0x800 != 0 {
            #[cfg(feature = "host-gpu")]
            if let Some(engine) = &mut self.engine {
                engine.clear_rect([x, y, width, height], clear, self.bp[0x51] & 0xffffff)
            }
            for row in 0..height {
                let p = (y + row) * WIDTH + x;
                self.efb[p..p + width].fill(clear);
                self.depth[p..p + width].fill(self.bp[0x51] & 0xffffff)
            }
        }
    }
}
#[derive(Default, Copy, Clone)]
struct Attr {
    mode: u32,
    size: usize,
    ty: u32,
    unit: usize,
    triple: bool,
}
impl Attr {
    fn bytes(self) -> usize {
        match self.mode {
            0 => 0,
            1 => self.size,
            n => (n as usize - 1) * if self.triple { 3 } else { 1 },
        }
    }
}
fn yuv(a: u32, b: u32) -> [u8; 4] {
    let components = |v: u32| {
        let [_, r, g, b] = v.to_be_bytes().map(i32::from);
        [
            (66 * r + 129 * g + 25 * b + 128) / 256 + 16,
            -38 * r - 74 * g + 112 * b,
            112 * r - 94 * g - 18 * b,
        ]
    };
    let [y, u, v] = components(a);
    let [z, s, t] = components(b);
    [y, 128 + ((u + s + 256) >> 9), z, 128 + ((v + t + 256) >> 9)].map(|v| v.clamp(0, 255) as u8)
}

impl Vertex {
    fn distance(&self, i: u32) -> f32 {
        match i {
            0 => self.w - 0.0001,
            1 => self.x,
            2 => WIDTH as f32 * self.w - self.x,
            3 => self.y,
            4 => HEIGHT as f32 * self.w - self.y,
            5 => self.z,
            _ => 16777216.0 * self.w - self.z,
        }
    }
    fn outside(&self) -> u32 {
        u32::from(self.w < 0.0001)
            | u32::from(self.x < 0.) << 1
            | u32::from(self.x > WIDTH as f32 * self.w) << 2
            | u32::from(self.y < 0.) << 3
            | u32::from(self.y > HEIGHT as f32 * self.w) << 4
            | u32::from(self.z < 0.) << 5
            | u32::from(self.z > 16777216. * self.w) << 6
    }
    fn interpolate(self, b: Self, t: f32) -> Self {
        let lerp = |x: f32, y: f32| x + (y - x) * t;
        Self {
            x: lerp(self.x, b.x),
            y: lerp(self.y, b.y),
            z: lerp(self.z, b.z),
            w: lerp(self.w, b.w),
            rgb: std::array::from_fn(|i| lerp(self.rgb[i], b.rgb[i])),
            uv: std::array::from_fn(|i| lerp(self.uv[i], b.uv[i])),
            extra: std::array::from_fn(|i| lerp(self.extra[i], b.extra[i])),
        }
    }
    fn project(&self) -> [u32; 7] {
        let iw = 1.0 / self.w;
        [
            // Widen before adding half to avoid rounding a value just
            // below the midpoint up to the next integer.
            ((f64::from(self.x * iw * 16.) + 0.5) as i32).clamp(0, 10240) as u32,
            ((f64::from(self.y * iw * 16.) + 0.5) as i32).clamp(0, 8448) as u32,
            (self.z * iw).clamp(0., 16777215.).to_bits(),
            iw.to_bits(),
            self.uv[0].to_bits(),
            self.uv[1].to_bits(),
            0,
        ]
    }
}
fn edge(a: &[u32], b: &[u32], x: i32, y: i32) -> i32 {
    let (ax, ay) = (a[0] as i32, a[1] as i32);
    (b[0] as i32 - ax) * (y - ay) - (b[1] as i32 - ay) * (x - ax)
}
pub(crate) fn software(
    tri: &[u32],
    mat: &crate::material::Material,
    efb: &mut [u32],
    depth: &mut [u32],
) {
    let v = [&tri[..7], &tri[7..14], &tri[14..21]];
    let area = edge(v[0], v[1], v[2][0] as i32, v[2][1] as i32) as f32;
    let inv = area.recip();
    let mut top = [false; 3];
    for i in 0..3 {
        let (a, b) = (v[(i + 1) % 3], v[(i + 2) % 3]);
        top[i] = b[1] < a[1] || b[1] == a[1] && b[0] > a[0];
    }
    let zmode = mat.program.0[5];
    let colors = v.map(|p| p[6].to_be_bytes().map(f32::from));
    let f = |i: usize| v.map(|p| f32::from_bits(p[i]));
    let (z, q, u, t) = (f(2), f(3), f(4), f(5));
    for y in tri[21] >> 16..tri[22] >> 16 {
        for x in tri[21] & 65535..tri[22] & 65535 {
            let (px, py) = (x as i32 * 16 + 8, y as i32 * 16 + 8);
            let e = [
                edge(v[1], v[2], px, py),
                edge(v[2], v[0], px, py),
                edge(v[0], v[1], px, py),
            ];
            if (0..3).any(|i| e[i] < 0 || e[i] == 0 && !top[i]) {
                continue;
            }
            let i = y as usize * WIDTH + x as usize;
            let w = e.map(|n| n as f32 * inv);
            let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let d = dot(w, z).round().clamp(0., 16777215.) as u32;

            let p = std::array::from_fn(|j| w[j] * q[j]);
            let recip = (p[0] + p[1] + p[2]).recip();
            let mut uv = [[0.; 2]; 4];
            uv[0] = [dot(p, u) * recip, dot(p, t) * recip];
            let mut secondary = [0; 4];
            if zmode >> 31 != 0 {
                for (k, st) in uv[1..].iter_mut().enumerate() {
                    *st = std::array::from_fn(|c| {
                        dot(
                            p,
                            std::array::from_fn(|j| f32::from_bits(tri[24 + 7 * j + 2 * k + c])),
                        ) * recip
                    });
                }
                secondary = std::array::from_fn(|c| {
                    dot(
                        w,
                        std::array::from_fn(|j| tri[30 + j * 7].to_be_bytes()[c] as f32),
                    )
                    .round() as i32
                })
            }
            let d = mat.z(uv, d);
            if zmode & 1 != 0 && !crate::material::compare(zmode >> 1, d, depth[i]) {
                continue;
            }
            let rgba = std::array::from_fn(|j| dot(w, colors.map(|c| c[j])).round() as i32);
            if let Some(value) = mat.pixel_at(uv, [rgba, secondary], efb[i], d) {
                efb[i] = value;
                if zmode & 17 == 17 {
                    depth[i] = d
                }
            }
        }
    }
}

impl Gx {
    fn texture_copy(&self, ram: &mut [u8], dest: usize, stride: usize, rect: [usize; 4]) {
        let cmd = self.bp[0x52];
        // Dispatch once per copy. Constant tile sizes let the inner loop
        // use shifts and remove unused color and depth conversions.
        let copy = match ((cmd >> 4) & 7) | (cmd & 8) {
            0 => Self::tiles::<0>,
            1 | 8 => Self::tiles::<1>,
            2 => Self::tiles::<2>,
            4 => Self::tiles::<4>,
            5 => Self::tiles::<5>,
            6 => Self::tiles::<6>,
            7 => Self::tiles::<7>,
            9 => Self::tiles::<9>,
            10 => Self::tiles::<10>,
            11 => Self::tiles::<11>,
            12 => Self::tiles::<12>,
            _ => Self::tiles::<3>,
        };
        copy(self, ram, dest, stride, rect)
    }
    fn tiles<const FORMAT: u32>(
        &self,
        ram: &mut [u8],
        dest: usize,
        stride: usize,
        [x, y, w, h]: [usize; 4],
    ) {
        let cmd = self.bp[0x52];
        let step = if cmd & 512 == 0 { 1 } else { 2 };
        let format = FORMAT;
        let z = self.bp[0x43] & 7 == 3;
        let size = if format == 6 { 64 } else { 32 };
        if stride == 0 {
            return;
        }
        let (tw, th) = match format {
            0 => (8, 8),
            1 | 2 | 7..=10 => (8, 4),
            _ => (4, 4),
        };
        let cols = (w / step).div_ceil(tw).min(stride / size);
        for ty in 0..(h / step).div_ceil(th) {
            for tx in 0..cols {
                let base = dest + ty * stride + tx * size;
                let Some(tile) = ram.get_mut(base..base + size) else {
                    return;
                };
                for j in 0..tw * th {
                    let sx = ((tx * tw + j % tw) * step).min(w - 1);
                    let sy = ((ty * th + j / tw) * step).min(h - 1);
                    let p = (y + sy) * WIDTH + x + sx;
                    let [a, r, g, b] = if z {
                        self.depth[p].to_be_bytes()
                    } else if step == 1 || sx + 1 >= w || sy + 1 >= h {
                        self.efb[p].to_be_bytes()
                    } else {
                        let a = [
                            self.efb[p],
                            self.efb[p + 1],
                            self.efb[p + WIDTH],
                            self.efb[p + WIDTH + 1],
                        ];
                        let rb = a.map(|n| n & 0xff00ff).iter().sum::<u32>() >> 2 & 0xff00ff;
                        let g = (a.map(|n| (n >> 8) & 0xff00ff).iter().sum::<u32>() >> 2
                            & 0xff00ff)
                            << 8;
                        (rb | g).to_be_bytes()
                    };
                    let alpha = if self.bp[0x43] & 7 == 1 { a } else { 255 };
                    let intensity = if !z && cmd & 0x8000 != 0 {
                        ((66 * r as u32 + 129 * g as u32 + 25 * b as u32 + 128) / 256 + 16) as u8
                    } else {
                        r
                    };
                    match format {
                        0 => {
                            if j & 1 == 0 {
                                tile[j / 2] = intensity & 0xf0
                            } else {
                                tile[j / 2] |= intensity >> 4
                            }
                        }
                        1 | 8 => tile[j] = intensity,
                        2 => tile[j] = (alpha & 0xf0) | intensity >> 4,
                        7 => tile[j] = alpha,
                        9 => tile[j] = g,
                        10 => tile[j] = b,
                        12 => {
                            tile[j * 2] = b;
                            tile[j * 2 + 1] = g
                        }
                        6 => {
                            tile[j * 2] = alpha;
                            tile[j * 2 + 1] = r;
                            tile[j * 2 + 32] = g;
                            tile[j * 2 + 33] = b
                        }
                        4 => {
                            tile[j * 2] = (r & 248) | (g >> 5);
                            tile[j * 2 + 1] = ((g & 28) << 3) | (b >> 3)
                        }
                        5 if alpha < 224 => {
                            tile[j * 2] = ((alpha >> 5) << 4) | (r >> 4);
                            tile[j * 2 + 1] = (g & 240) | (b >> 4)
                        }
                        5 => {
                            tile[j * 2] = 128 | ((r >> 3) << 2) | (g >> 6);
                            tile[j * 2 + 1] = ((g >> 3) << 5) | (b >> 3)
                        }
                        11 => {
                            tile[j * 2] = g;
                            tile[j * 2 + 1] = r
                        }
                        _ => {
                            tile[j * 2] = alpha;
                            tile[j * 2 + 1] = intensity
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn vertex(x: f32, y: f32) -> Vertex {
        Vertex {
            x,
            y,
            z: 2.,
            w: 1.,
            rgb: [255., 0., 0., 255.],
            uv: [0.; 2],
            extra: [0.; 10],
        }
    }
    #[test]
    fn scissor_xy_and_top_left_rule() {
        let mut g = Gx::new();
        g.bp[32] = 0x156156;
        g.bp[33] = 0x3b5315;
        g.bp[89] = 0x2acab;
        g.triangle(vertex(500., 0.), vertex(620., 0.), vertex(500., 90.), &[]);
        assert_eq!(g.efb[640 + 600], 0xff0000);
        assert_eq!(g.efb[640 + 611], 0);
        g.triangle(vertex(0., 450.), vertex(100., 450.), vertex(0., 510.), &[]);
        assert_eq!(g.efb[460 * 640 + 1], 0)
    }
    #[test]
    fn xfb_inverse_vertical_scale_precedes_clear() {
        let mut g = Gx::new();
        g.bp[0x4a] = 1 | (2 << 10);
        g.bp[0x4d] = 1;
        g.bp[0x4e] = 128;
        g.bp[0x52] = 0x4c00;
        g.efb[0] = 0xff0000;
        g.efb[640] = 0x00ff00;
        g.efb[1280] = 0xff;
        let mut mem = [0; 32 * 6];
        g.copy(&mut mem);
        for (row, color) in [0xff0000, 0xff0000, 0xff00, 0xff00, 0xff]
            .into_iter()
            .enumerate()
        {
            assert_eq!(mem[row * 32..row * 32 + 4], yuv(color, 0))
        }
        assert_eq!(mem[160..], [0; 32]);
        assert_eq!(g.efb[0], 0)
    }
    #[test]
    fn narrow_texture_copies_preserve_adjacent_memory() {
        for (mode, rows) in [(0x0b, 4), (0x13, 4), (0x03, 8)] {
            let mut g = Gx::new();
            g.efb.fill(0xabcdef);
            g.bp[0x52] = mode;
            g.bp[0x4a] = 7 | ((rows - 1) << 10);
            g.bp[0x4d] = 1;
            let mut ram = [0; 96];
            g.copy(&mut ram);
            assert!(
                ram[..32]
                    .iter()
                    .all(|&x| x == if rows == 8 { 0xaa } else { 0xab })
            );
            assert_eq!(ram[32..], [0; 64])
        }
    }
    #[test]
    fn rgba_copy_respects_blocks_and_stride() {
        let mut g = Gx::new();
        g.efb[4] = 0x112233;
        g.efb[4 * 640] = 0x445566;
        g.bp[0x52] = 0x63;
        g.bp[0x4a] = 7 | (7 << 10);
        g.bp[0x4d] = 6;
        let mut ram = vec![0; 384];
        g.copy(&mut ram);
        assert_eq!(&ram[64..66], &[255, 17]);
        assert_eq!(&ram[96..98], &[34, 51]);
        assert_eq!(&ram[192..194], &[255, 68]);
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
impl Gx {
    #[inline(always)]
    fn unlit(&self, channel: usize, mut rgb: [f32; 4]) -> [f32; 4] {
        let ctrl = (self.xf[0x100e + channel] & 1, self.xf[0x1010 + channel] & 1);
        if ctrl != (1, 1) {
            let mat = self.xf[0x100c + channel].to_be_bytes().map(f32::from);
            if ctrl.0 == 0 {
                rgb[..3].copy_from_slice(&mat[..3])
            }
            if ctrl.1 == 0 {
                rgb[3] = mat[3]
            }
        }
        rgb
    }
    fn light(
        &self,
        channel: usize,
        vertex: [f32; 4],
        normal: [f32; 3],
        matrix: u32,
        pos: [f32; 3],
    ) -> [f32; 4] {
        let xf = &self.xf;
        let vec3 = |i: usize| [xf[i], xf[i + 1], xf[i + 2]].map(f32::from_bits);
        let matrix = 0x400 + (matrix as usize & 31) * 3;
        if (xf[0x100e + channel] | xf[0x1010 + channel]) & 2 == 0 {
            return self.unlit(channel, vertex);
        }
        let mut n = std::array::from_fn(|r| dot(normal, vec3(matrix + r * 3)));
        let len = dot(n, n);
        if len > 0.0 {
            let f = len.sqrt().recip();
            n = n.map(|c| c * f)
        }
        let material = xf[0x100c + channel].to_be_bytes().map(f32::from);
        let ambient = xf[0x100a + channel].to_be_bytes().map(f32::from);
        let mut result = vertex;
        for (ctrl, range) in [(xf[0x100e + channel], 0..3), (xf[0x1010 + channel], 3..4)] {
            let input = if ctrl & 1 != 0 { vertex } else { material };
            if ctrl & 2 == 0 {
                result[range.clone()].copy_from_slice(&input[range]);
                continue;
            }
            let mut light = if ctrl & 64 != 0 { vertex } else { ambient };
            let mut mask = (ctrl >> 2 & 15) | (ctrl >> 7 & 240);
            while mask != 0 {
                let i = 0x600 + mask.trailing_zeros() as usize * 16;
                mask &= mask - 1;
                let col = xf[i + 3].to_be_bytes();
                if col[..3] == [0; 3] && range.start == 0 {
                    continue;
                }
                let point = vec3(i + 10);
                let mut l = std::array::from_fn(|j| point[j] - pos[j]);
                let d2 = dot(l, l);
                if d2 <= 0.0 {
                    continue;
                }
                let distance = d2.sqrt();
                let inv = 1.0 / distance;
                l = l.map(|c| c * inv);
                let cos = dot(n, l);
                let mut weight = match ctrl >> 7 & 3 {
                    0 => 1.,
                    1 => cos,
                    _ => cos.max(0.),
                };
                if ctrl & 512 != 0 {
                    let angular = vec3(i + 4);
                    let radial = vec3(i + 7);
                    // A constant attenuation does not consume the direction.
                    // An unused XF row may contain arbitrary bits. Squaring
                    // that direction first can yield 0 * infinity and lose
                    // the entire light even for a positive diffuse dot.
                    let cone = if angular[1..] == [0., 0.]
                        && (ctrl & 1024 != 0 || radial[1..] == [0., 0.])
                    {
                        0.
                    } else if ctrl & 1024 != 0 {
                        dot(l, vec3(i + 13)).max(0.)
                    } else if cos > 0. {
                        dot(n, vec3(i + 13)).max(0.)
                    } else {
                        0.
                    };
                    let poly = |c: [f32; 3], x: f32, x2: f32| {
                        let mut v = c[0];
                        if c[1] != 0. {
                            v += c[1] * x
                        }
                        if c[2] != 0. {
                            v += c[2] * x2
                        }
                        v
                    };
                    let a = poly(angular, cone, cone * cone).max(0.);
                    let k = if ctrl & 1024 != 0 {
                        poly(radial, distance, d2)
                    } else {
                        poly(radial, cone, cone * cone)
                    };
                    if k <= 0.0 {
                        continue;
                    }
                    weight *= a / k;
                }
                for j in range.clone() {
                    light[j] += weight * col[j] as f32
                }
            }
            for j in range {
                result[j] = input[j] * light[j].clamp(0., 255.) / 255.
            }
        }
        result
    }
}
#[cfg(test)]
mod rendering_tests {
    use super::*;
    fn point(x: f32, y: f32, z: f32, c: [f32; 4]) -> Vertex {
        Vertex {
            x,
            y,
            z,
            w: 1.,
            rgb: c,
            uv: [x / 32., y / 32.],
            extra: [0.; 10],
        }
    }
    fn sample(g: &mut Gx, ram: &[u8]) {
        let quad = |g: &mut Gx, z: f32, c: [f32; 4]| {
            let a = point(0., 0., z, c);
            let b = point(32., 0., z, c);
            let d = point(0., 32., z, c);
            let e = point(32., 32., z, c);
            g.triangle(a, b, e, ram);
            g.triangle(a, e, d, ram)
        };
        g.bp[64] = 0x13;
        quad(g, 100., [0., 255., 0., 255.]);
        quad(g, 200., [255., 0., 0., 255.]);
        g.bp[0x28] = 64;
        g.bp[0x30] = 7;
        g.bp[0x31] = 7;
        g.bp[0x88] = 7 | (7 << 10) | (14 << 20);
        g.bp[0xc0] = 0x88fff;
        g.bp[0xc1] = 0x8ffc0;
        g.bp[0x41] = 0x4a9;
        g.bp[0] = 1 << 10;
        g.bp[0xc2] = 0x8f0af;
        g.bp[0xc3] = 0x8ff80;
        quad(g, 50., [128., 255., 255., 255.]);
        g.flush()
    }
    fn extended_stages(g: &mut Gx) {
        g.bp.fill(0);
        g.xf[0x1009] = 2;
        g.xf[0x103f] = 2;
        g.bp[0x28] = 64 + 8 + 128;
        g.bp[0xc0] = 0x1b8faf;
        g.bp[0xc1] = 0x8ffc0;
        g.bp[0x88] = 4 << 20 | 7 | (7 << 10);
        g.bp[0x80] = 0x40;
        g.bp[0x84] = 0x1000;
        g.bp[0x32] = 7;
        g.bp[0x33] = 7;
        let mut data = [0u8; 160];
        for pair in data[128..].as_chunks_mut::<2>().0 {
            *pair = 0x07e0u16.to_be_bytes()
        }
        let mut p = [
            point(0., 0., 1., [0.; 4]),
            point(4., 0., 1., [0.; 4]),
            point(0., 4., 1., [0.; 4]),
        ];
        p[1].extra[0] = 1.;
        p[2].extra[1] = 1.;
        for v in &mut p {
            v.extra[6..].copy_from_slice(&[33., 69., 99., 255.])
        }
        g.triangle(p[0], p[1], p[2], &data);
        g.flush();
        assert_eq!(g.efb[0] & 0xffffff, 0x214563)
    }
    #[test]
    fn indexed_position_normal_color_and_st_match_generic_decode() {
        let mut g = Gx::new();
        let mut ram = [0; 160];
        for i in 0..5 {
            g.cp[0xa0 + i] = 32 * i as u32;
            g.cp[0xb0 + i] = 8;
        }
        ram[8..14].copy_from_slice(&[0, 4, 0xff, 0xf8, 0, 10]);
        ram[40..46].copy_from_slice(&[0x40, 0, 0, 0, 0, 0]);
        ram[72..76].copy_from_slice(&[1, 2, 3, 200]);
        ram[136..140].copy_from_slice(&[0, 32, 0xff, 0xf0]);
        g.cp[0x50] = 0x7e00;
        g.cp[0x60] = 3;
        g.cp[0x70] = 7 | 1 << 4 | 6 << 9 | 11 << 13 | 7 << 21 | 5 << 25;
        let packet = [0, 1, 0, 1, 0, 1, 0, 1];
        let fast = g.vertex(&packet, &ram).unwrap();
        assert_eq!([fast.x, fast.y, fast.z], [2., -4., 5.]);
        assert_eq!(fast.rgb, [1., 2., 3., 200.]);
        assert_eq!(fast.uv, [1., -0.5]);
        // An explicit ST matrix index of zero leaves the transform unchanged.
        g.cp[0x50] |= 2;
        let indexed = g.vertex(&[&[0][..], &packet].concat(), &ram).unwrap();
        assert_eq!(fast.project(), indexed.project());
        // An unused high ST descriptor forces the general decoder.
        g.cp[0x60] |= 1 << 14;
        let generic = g.vertex(&[&[0][..], &packet].concat(), &ram).unwrap();
        assert_eq!(fast.project(), generic.project());
        assert_eq!(fast.rgb, generic.rgb);
    }
    #[test]
    fn packed_vertex_alpha_survives_decode() {
        assert_eq!(color(&[0x1f, 0x80], 3), [17., 255., 136., 0.]);
        assert_eq!(color(&[0xff, 0, 0x20], 4), [255., 195., 0., 130.]);
        assert_eq!(color(&[1, 2, 3, 0], 2), [1., 2., 3., 255.]);
    }

    #[test]
    fn packed_channels_match_scalar_rounding() {
        for n in 0..256 {
            let v = n as f32 + 0.5;
            for c in [
                [v.next_down(), v, v.next_up(), 255.],
                [-1., f32::NAN, f32::INFINITY, v],
            ] {
                assert_eq!(
                    pack_color(c),
                    u32::from_be_bytes(c.map(|x| (f64::from(x) + 0.5) as u8))
                )
            }
        }
    }
    #[test]
    fn rigid_unlit_strip_matches_fifo_even_with_bad_normal() {
        let mut a = Gx::new();
        let mut b = Gx::new();
        for g in [&mut a, &mut b] {
            g.cp[0x50] = 0x1e00;
            g.cp[0x70] = 9 | 8 << 9;
            g.cp[0xa0] = 64;
            g.cp[0xa1] = 128;
            g.cp[0xb0] = 12;
            g.cp[0xb1] = 12;
            for r in [0, 5, 10, 0x101a, 0x101b, 0x101c, 0x1020, 0x1022, 0x1024] {
                g.xf[r] = 1f32.to_bits();
            }
            g.xf[0x101d] = 342f32.to_bits();
            g.xf[0x101e] = 342f32.to_bits();
            g.xf[0x1026] = 1;
            g.xf[0x1009] = 1;
            g.xf[0x100c] = 0x12345678;
        }
        let mut ram = [0u8; 144];
        ram[..19].copy_from_slice(&[0x98, 0, 4, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0]);
        for (i, p) in [[-1f32, 0., 1.], [0., 8., 1.], [8., 0., 1.], [8., 8., 1.]]
            .into_iter()
            .enumerate()
        {
            for (j, f) in p.into_iter().enumerate() {
                let at = 64 + i * 12 + j * 4;
                ram[at..at + 4].copy_from_slice(&f.to_be_bytes());
            }
        }
        for normal in [0, 2] {
            ram[18] = normal;
            a.list(0..64, &mut ram);
            for i in 0..64 {
                b.feed(ram[i], &mut ram)
            }
            assert!(bincode::serialize(&a).unwrap() == bincode::serialize(&b).unwrap());
        }
        assert_eq!(a.efb[0] & 0xffffff, 0x123456);
        assert_eq!(a.rejected, 1);
    }
    #[test]
    fn decoded_strip_checks_source_bytes_and_live_transform() {
        let mut fast = Gx::new();
        let mut reference = Gx::new();
        let mut ram = vec![0u8; 1024];
        ram[..3].copy_from_slice(&[0x98, 0, 24]);
        for i in 0..24 {
            for j in 0..3 {
                ram[3 + i * 6 + j * 2 + 1] = i as u8;
            }
            let at = 192 + i * 12;
            for (j, f) in [(i / 2) as f32, (i % 2) as f32 * 8., 1.]
                .into_iter()
                .enumerate()
            {
                ram[at + 4 * j..at + 4 * j + 4].copy_from_slice(&f.to_be_bytes());
            }
        }
        for g in [&mut fast, &mut reference] {
            g.cp[0x50] = 0x6600;
            g.cp[0x60] = 3;
            g.cp[0x70] = 9 | 11 << 13 | 7 << 21;
            for (j, at, stride) in [(0, 192, 12), (2, 512, 4), (4, 640, 4)] {
                g.cp[0xa0 + j] = at;
                g.cp[0xb0 + j] = stride;
            }
            for r in [0, 5, 10, 0x101a, 0x101b, 0x101c, 0x1020, 0x1022, 0x1024] {
                g.xf[r] = 1f32.to_bits();
            }
            g.xf[0x101d] = 342f32.to_bits();
            g.xf[0x101e] = 342f32.to_bits();
            g.xf[0x1026] = 1;
        }
        for step in 0..8 {
            match step {
                1 => {
                    fast.xf[3] = 3f32.to_bits();
                    reference.xf[3] = fast.xf[3];
                }
                2 => ram[512 + 23 * 4] = 200,
                3 => ram[640 + 23 * 4 + 1] = 15,
                4 => ram[192 + 23 * 12..196 + 23 * 12].copy_from_slice(&14f32.to_be_bytes()),
                5 => {
                    fast.cp[0xb2] = 0;
                    reference.cp[0xb2] = 0;
                }
                6 => ram[3 + 23 * 6 + 1] = 20,
                7 => ram[3 + 23 * 6] = 1,
                _ => {}
            }
            fast.list(0..160, &mut ram);
            for j in 0..160 {
                reference.feed(ram[j], &mut ram)
            }
            if step == 0 {
                assert_eq!(fast.plans[0].decoded.as_ref().unwrap().values.len(), 24);
            }
            assert!(
                bincode::serialize(&fast).unwrap() == bincode::serialize(&reference).unwrap(),
                "step {step}"
            );
            assert_eq!(
                fast.vertices.last().unwrap().uv,
                reference.vertices.last().unwrap().uv
            );
        }
    }

    #[test]
    fn topology_rechecks_indices_vertex_arrays_and_endpoints() {
        let mut fast = Gx::new();
        let mut reference = Gx::new();
        let mut ram = vec![0; 256];
        for g in [&mut fast, &mut reference] {
            g.cp[0x50] = 3 << 9;
            g.cp[0x70] = 9;
            g.cp[0xa0] = 128;
            g.cp[0xb0] = 12;
        }
        for i in 0..5 {
            ram[11 * i..11 * i + 11].copy_from_slice(&[0x98, 0, 4, 0, 0, 0, 1, 0, 2, 0, 3])
        }
        for (i, p) in [[0f32, 0., 1.], [0., 8., 1.], [8., 0., 1.], [8., 8., 1.]]
            .into_iter()
            .enumerate()
        {
            for (j, f) in p.into_iter().enumerate() {
                let at = 128 + i * 12 + j * 4;
                ram[at..at + 4].copy_from_slice(&f.to_be_bytes());
            }
        }
        for n in 0..4 {
            if n == 1 {
                ram[128..132].copy_from_slice(&3f32.to_be_bytes())
            }
            if n == 2 {
                ram[54] = 2
            }
            if n == 3 {
                ram[54] = 250
            }
            fast.list(0..64, &mut ram);
            for i in 0..64 {
                reference.feed(ram[i], &mut ram)
            }
            assert!(bincode::serialize(&fast).unwrap() == bincode::serialize(&reference).unwrap());
        }
    }
    #[test]
    fn strip_cache_preserves_parity_clipping_lighting_and_pending_vertices() {
        let mut bytes = Vec::new();
        for offset in [0., 3.] {
            bytes.extend_from_slice(&[0x98, 0, 8]);
            for (x, y) in [
                (-2., 0.),
                (0., 8.),
                (8., 0.),
                (8., 8.),
                (8., 8.),
                (8., 0.),
                (0., 8.),
                (0., 0.),
            ] {
                for f in [x + offset, y, 1f32] {
                    bytes.extend_from_slice(&f.to_be_bytes());
                }
            }
        }
        let mut a = Gx::new();
        let mut b = Gx::new();
        for g in [&mut a, &mut b] {
            g.cp[0x50] = 1 << 9;
            g.cp[0x70] = 9;
            for i in [0, 5, 10, 0x101a, 0x101b, 0x101c, 0x1020, 0x1022, 0x1024] {
                g.xf[i] = 1f32.to_bits();
            }
            g.xf[0x101d] = 342f32.to_bits();
            g.xf[0x101e] = 342f32.to_bits();
            g.xf[0x1026] = 1;
            g.xf[0x1009] = 1;
            g.xf[0x100e] = 2;
            g.xf[0x100a] = 0x6090c0ff;
            g.xf[0x100c] = 0xffffffff;
        }
        bytes.extend_from_slice(&[0, 0, 0, 0x98, 0, 0]);
        let end = bytes.len() - 1;
        a.list(0..end, &mut bytes);
        a.feed(bytes[end], &mut []);
        for byte in bytes {
            b.feed(byte, &mut []);
        }
        assert!(a.efb.iter().any(|&v| v != 0));
        assert!(bincode::serialize(&a).unwrap() == bincode::serialize(&b).unwrap());
    }
    #[test]
    fn generated_st_selects_tiled_mip_and_secondary_color() {
        extended_stages(&mut Gx::new())
    }
    #[test]
    fn pending_vertex_state_restores_secondary_attributes() {
        let mut core = crate::GameCube::new();
        let mut v = point(0., 0., 1., [0.; 4]);
        v.extra[0] = 0.625;
        v.extra[8] = 192.;
        core.state.bus.gx.vertices.push(v);
        let mut data = core.save_state();
        core.load_state(&data).unwrap();
        assert_eq!(core.state.bus.gx.vertices[0].extra, v.extra);
        data.truncate(data.len() - 164);
        data[8..12].copy_from_slice(&3u32.to_le_bytes());
        data.extend(crc32fast::hash(&data).to_le_bytes());
        core.load_state(&data).unwrap();
        assert_eq!(core.state.bus.gx.vertices[0].extra, [0.; 10])
    }
    #[test]
    fn transformed_texture_coordinates() {
        let mut g = Gx::new();
        g.xf[0x1040] = 6;
        g.xf[4] = 2f32.to_bits();
        g.xf[9] = 1f32.to_bits();
        g.xf[14] = 1f32.to_bits();
        assert_eq!(
            g.texgen(0, 1, [2., 3., 4.], [0.; 3], &[[0.; 2]; 4]),
            [1., 0.75]
        );
        g.xf[0x1012] = 1;
        g.xf[0x500] = 1f32.to_bits();
        g.xf[0x505] = 1f32.to_bits();
        g.xf[0x50a] = 2f32.to_bits();
        assert_eq!(
            g.texgen(0, 1, [2., 3., 4.], [0.; 3], &[[0.; 2]; 4]),
            [0.5, 0.375]
        );
    }
    fn alpha_and_filter(g: &mut Gx) {
        g.bp.fill(0);
        g.bp[0x43] = 1;
        let mut data = [0u8; 32];
        let draw = |g: &mut Gx, alpha: f32, data: &[u8]| {
            let v = |x, y| Vertex {
                uv: [0.5, 0.5],
                ..point(x, y, 1., [17., 34., 51., alpha])
            };
            g.triangle(v(0., 0.), v(8., 0.), v(0., 8.), data);
            g.flush();
        };
        g.bp[0x41] = 24;
        draw(g, 60., &data);
        for (mode, alpha, want) in [
            (0x135, 80., 140),
            (0x935, 40., 100),
            (0x935, 150., 0),
            (0x135, 200., 200),
            (0x135, 80., 255),
        ] {
            g.bp[0x41] = mode;
            draw(g, alpha, &data);
            assert_eq!(g.efb[0], (want << 24) | 0x112233);
        }
        g.bp[0x42] = 0x123;
        draw(g, 128., &data);
        assert_eq!(g.efb[0], 0x23112233);
        g.bp.fill(0);
        g.bp[0x28] = 64;
        g.bp[0x30] = 1;
        g.bp[0x31] = 1;
        g.bp[0x88] = (1 << 20) | (1 << 10) | 1;
        g.bp[0xc0] = 0x8fff8;
        g.bp[0xc1] = 0x8ffc0;
        g.bp[0x43] = 1;
        g.bp[0x41] = 24;
        data[1] = 64;
        data[8] = 128;
        data[9] = 192;
        g.bp[0x80] = 0x90;
        draw(g, 0., &data);
        assert_eq!(g.efb[0], 0x60606060);
        g.bp[0x80] = 0;
        draw(g, 0., &data);
        assert_eq!(g.efb[0], 0xc0c0c0c0);
    }
    #[test]
    fn shadow_alpha_and_linear_texel_centers() {
        alpha_and_filter(&mut Gx::new());
    }
    #[test]
    fn alpha_shadow_copy() {
        let mut g = Gx::new();
        g.bp[0x43] = 1;
        g.bp[0x52] = 0x53;
        g.bp[0x4a] = 3 | (3 << 10);
        g.bp[0x4d] = 1;
        g.efb[0] = 0x40abcdef;
        g.efb[1] = 0xffffffff;
        let mut mem = [0; 32];
        g.copy(&mut mem);
        assert_eq!(mem[..4], [0x2a, 0xce, 0xff, 0xff]);
    }
    #[test]
    fn coverage_depth_and_combiner() {
        let mut g = Gx::new();
        let mut ram = [0; 32];
        ram[0] = 0xf8;
        ram[31] = 3;
        sample(&mut g, &ram);
        assert_eq!(g.depth[0], 50);
        assert_eq!(g.efb[0], 0x800000);
        assert_eq!(g.efb[31 * 640 + 31], 0xff00);
        assert_eq!(g.depth[32], 0xffffff)
    }
    #[test]
    fn z_texture_clear_and_near_clip() {
        let mut g = Gx::new();
        g.bp[0x28] = 64;
        g.bp[0x88] = 6 << 20;
        g.bp[245] = 10;
        g.bp[64] = 31;
        g.bp[192] = 0x8fffc;
        let ram = [255u8; 64];
        let [a, b, c] = [
            point(0., 0., 0., [0.; 4]),
            point(32., 0., 0., [0.; 4]),
            point(0., 32., 0., [0.; 4]),
        ];
        g.depth[0] = 0;
        g.triangle(a, b, c, &ram);
        assert_eq!(g.depth[0], 0xffffff);
        g.bp[245] = 0;
        g.bp[192] = 0;
        g.triangle(
            Vertex { z: -10., ..a },
            Vertex { z: 10., ..b },
            Vertex { z: 10., ..c },
            &ram,
        );
        assert_eq!(g.depth[0], 0xffffff);
        assert!(g.depth[17] < 10)
    }
    #[test]
    fn constant_light_ignores_unused_direction() {
        let mut g = Gx::new();
        g.xf[0x100e] = 0x70a;
        g.xf[0x100a] = 0x64648200;
        g.xf[0x100c] = u32::MAX;
        g.xf[0x408] = 1f32.to_bits();
        g.xf[0x613] = 0xdcb4b4ff;
        for i in [0x614, 0x617, 0x61c] {
            g.xf[i] = 1f32.to_bits();
        }
        for dir in [0., 1., 6.49e19, f32::INFINITY] {
            g.xf[0x61f] = dir.to_bits();
            assert_eq!(g.light(0, [0.; 4], [0., 0., 1.], 0, [0.; 3]), [255.; 4]);
            assert_eq!(
                g.light(0, [0.; 4], [0., 0., -1.], 0, [0.; 3]),
                [100., 100., 130., 255.]
            );
        }
    }
    #[test]
    fn ambient_does_not_bypass_material() {
        let mut g = Gx::new();
        g.xf[0x100a] = 0x804020ff;
        g.xf[0x100c] = 0xffffffff;
        g.xf[0x100e] = 2;
        assert_eq!(
            g.light(0, [0.; 4], [0.; 3], 0, [0.; 3]),
            [128., 64., 32., 255.]
        )
    }
    #[cfg(feature = "host-gpu")]
    #[test]
    #[ignore = "requires a GPU"]
    fn real_gpu_raster_matches_reference() {
        let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
        let mut m = crate::GameCube::new();
        m.set_renderer_gpu(true);
        let start = std::time::Instant::now();
        while m.state.bus.gx.engine.is_none() {
            m.poll_picture();
            assert!(
                m.gpu_active() && start.elapsed().as_secs() < 30,
                "{}",
                m.gpu_note()
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let g = &mut m.state.bus.gx;
        let mut ram = [0; 32];
        ram[0] = 0xf8;
        ram[31] = 3;
        let mut reference = Gx::new();
        sample(&mut reference, &ram);
        sample(g, &ram);
        assert_eq!(g.engine.as_ref().unwrap().rendered, 6);
        assert!(g.efb == reference.efb);
        assert!(g.depth == reference.depth);
        for (cmd, format, stride) in [
            (0x60, 1, 512),
            (0x260, 1, 256),
            (0x8000, 1, 128),
            (0x8010, 1, 128),
            (0x8020, 1, 128),
            (0x8030, 1, 256),
            (0x40, 1, 256),
            (0x50, 1, 256),
            (0x70, 1, 128),
            (8, 3, 128),
            (0x18, 3, 128),
            (0x28, 3, 128),
            (0x48, 3, 256),
            (0x258, 1, 128),
            (0x230 | 8, 3, 128),
            (0x4000, 1, 64),
            (0x4c00, 1, 64),
        ] {
            let mut actual = [0xa5; 4096];
            let mut expected = actual;
            for (target, out) in [(&mut *g, &mut actual), (&mut reference, &mut expected)] {
                target.bp.fill(0);
                target.bp[0x43] = format;
                target.bp[0x4a] = 31 | (31 << 10);
                target.bp[0x4d] = stride / 32;
                target.bp[0x4e] = 320;
                target.bp[0x52] = cmd;
                target.copy(out);
            }
            assert!(actual == expected, "copy {cmd:x}");
        }
        g.flush();
        assert!(g.efb == reference.efb && g.depth == reference.depth);
        // Train the paired color/Z read, then demand byte-identical
        // tiled data with no second transfer. A changed origin must miss.
        for round in 0..3 {
            for (cmd, format) in [(0x240, 1), (0x238, 3)] {
                let before = g.engine.as_ref().unwrap().readback_bytes;
                let mut actual = [0xa5; 512];
                let mut expected = actual;
                for (target, out) in [(&mut *g, &mut actual), (&mut reference, &mut expected)] {
                    target.bp.fill(0);
                    target.bp[0x43] = format;
                    target.bp[0x49] = if round == 2 && format == 3 { 2 } else { 0 };
                    target.bp[0x4a] = 31 | (31 << 10);
                    target.bp[0x4d] = 4;
                    target.bp[0x52] = cmd;
                    target.copy(out);
                }
                assert_eq!(actual, expected);
                if format == 3 && round > 0 {
                    assert_eq!(
                        g.engine.as_ref().unwrap().readback_bytes == before,
                        round == 1
                    );
                }
            }
        }
        // Multiple destinations may observe one unchanged depth tile.
        // A subsequent clear must force a fresh transfer.
        let read_at = |g: &mut Gx, x: usize| {
            let mut out = [0; 64];
            let engine = g.engine.as_mut().unwrap();
            assert!(engine.encode_copy(
                &mut g.efb,
                &mut g.depth,
                crate::raster::Transfer {
                    rect: [x, 0, 2, 2],
                    step: 1,
                    format: 6,
                    pixel_format: 3,
                    stride: 64,
                    dst: &mut out
                }
            ));
            (out, engine.readback_bytes)
        };
        let read_tile = |g: &mut Gx| read_at(g, 0);
        let first = read_tile(g);
        assert_eq!(first, read_tile(g));
        g.engine
            .as_mut()
            .unwrap()
            .clear_rect([0, 0, 2, 2], 0, 0x123456);
        let second = read_tile(g);
        assert_ne!(first.0, second.0);
        assert_eq!(first.1 + 2 * WIDTH as u64 * 4, second.1);
        assert_eq!(second, read_tile(g));
        let rgba = |g: &mut Gx, x| {
            let engine = g.engine.as_mut().unwrap();
            let mut out = [0; 128];
            assert!(engine.encode_copy(
                &mut g.efb,
                &mut g.depth,
                crate::raster::Transfer {
                    rect: [x, 0, 8, 4],
                    step: 1,
                    format: 6,
                    pixel_format: 1,
                    stride: 128,
                    dst: &mut out
                }
            ));
            (out, engine.readback_bytes)
        };
        let saved = rgba(g, 0);
        assert_eq!(saved, rgba(g, 0));
        assert_eq!(rgba(g, 8).1, saved.1 + 128);
        g.engine
            .as_mut()
            .unwrap()
            .clear_rect([8, 0, 8, 4], 0xffff8844, 0);
        let fresh = rgba(g, 8);
        assert_eq!(fresh.1, saved.1 + 256);
        assert_ne!(saved.0, fresh.0);
        assert_eq!(fresh, rgba(g, 8));
        g.engine.as_mut().unwrap().invalidate_frame();
        // A rewritten texture must not change earlier triangles in the
        // same submission. The next batch may replace the cached bytes.
        g.bp.fill(0);
        g.bp[0x28] = 64;
        g.bp[0x88] = 63 | (63 << 10) | (1 << 20);
        g.bp[0xc0] = 0x88fff;
        g.bp[0xc1] = 0x8ffc0;
        let textured = |g: &mut Gx, x: f32, value: u8| {
            let p = |x, y| point(x, y, 1., [255.; 4]);
            g.triangle(p(x, 0.), p(x + 8., 0.), p(x, 8.), &[value; 4096]);
        };
        textured(g, 0., 0x33);
        g.engine.as_mut().unwrap().invalidate();
        textured(g, 8., 0x77);
        g.flush();
        assert_eq!(g.efb[0] & 0xffffff, 0x333333);
        assert_eq!(g.efb[8] & 0xffffff, 0x777777);
        textured(g, 16., 0xaa);
        g.flush();
        assert_eq!(g.efb[16] & 0xffffff, 0xaaaaaa);
        let before = g.engine.as_ref().unwrap().upload_bytes;
        textured(g, 24., 0xaa);
        g.flush();
        assert_eq!(g.efb[24] & 0xffffff, 0xaaaaaa);
        assert!(g.engine.as_ref().unwrap().upload_bytes - before < 80 * 66 * 4 + 4096);
        for projection in [0, 1] {
            for mode in [2, 4, 5, 6, 7] {
                for target in [&mut *g, &mut reference] {
                    target.bp.fill(0);
                    target.bp[0xee] = 1f32.to_bits() >> 12;
                    target.bp[0xef] = 0xc00000;
                    target.bp[0xf0] = 1;
                    target.bp[0xf1] = mode << 21
                        | projection << 20
                        | if projection == 0 {
                            1.5f32.to_bits() >> 12
                        } else {
                            0
                        };
                    target.bp[0xf2] = 0xff0000;
                    let p = |x, y| point(x, y, 8388608., [0., 0., 255., 255.]);
                    target.triangle(p(0., 0.), p(8., 0.), p(0., 8.), &[]);
                    target.flush();
                }
                assert_eq!(g.efb[0], reference.efb[0]);
                if mode == 2 {
                    assert_eq!(g.efb[0] & 0xffffff, 0x800080);
                }
            }
        }
        for target in [g, &mut reference] {
            target.bp.fill(0);
            target.bp[0x43] = 1;
            target.bp[0x41] = 24;
            let c = [255.; 4];
            target.triangle(
                point(0., 0., 1., c),
                point(32., 0., 1., c),
                point(0., 32., 1., c),
                &[],
            );
            target.bp[0x41] = 16;
            target.bp[0x42] = 0x148;
            target.triangle(
                point(0., 0., 1., c),
                point(8., 0., 1., c),
                point(0., 8., 1., c),
                &[],
            );
            target.flush();
            assert_eq!(target.efb[0], 0x48ffffff);
            assert_eq!(target.efb[10], 0xffffffff);
            // Change the palette between two draws sharing texture memory.
            target.bp.fill(0);
            target.bp[0x28] = 64;
            target.bp[0x88] = 9 << 20;
            target.bp[0x98] = 0x400;
            target.bp[0xc0] = 0x88fff;
            let mut data = [0; 544];
            for (x, color) in [(0., 0xf800u16), (16., 0x07e0)] {
                data[32..34].copy_from_slice(&color.to_be_bytes());
                for cmd in [0x64000001u32, 0x65004000] {
                    target.feed(0x61, &mut data);
                    target.payload(cmd.to_be_bytes(), &mut data);
                }
                target.triangle(
                    point(x, 0., 1., c),
                    point(x + 8., 0., 1., c),
                    point(x, 8., 1., c),
                    &data,
                );
            }
            target.flush();
            assert_eq!(target.efb[0] & 0xffffff, 0xff0000);
            assert_eq!(target.efb[16] & 0xffffff, 0x00ff00);
            extended_stages(target);
            alpha_and_filter(target)
        }
        m.set_scale(4);
        let g = &mut m.state.bus.gx;
        g.bp.fill(0);
        g.bp[0x40] = 0x17;
        g.efb.fill(0);
        g.depth.fill(0xffffff);
        g.engine.as_mut().unwrap().invalidate_frame();
        for i in 0..1024 {
            let c = if i == 1022 {
                [255., 0., 0., 255.]
            } else {
                [0., 255., 0., 255.]
            };
            let z = if i == 1023 { 10. } else { 5. };
            g.triangle(
                point(0., 0., z, c),
                point(8., 0., z, c),
                point(0., 8., z, c),
                &[],
            );
        }
        g.engine
            .as_mut()
            .unwrap()
            .submit_prefix(&mut g.efb, &mut g.depth, 1024);
        g.flush();
        let e = g.engine.as_ref().unwrap();
        assert_eq!(e.hardware_triangles, 1024);
        assert_eq!(e.scaled_pixel(1, 1) & 0xffffff, 0xff0000);
        assert_eq!(e.scaled_pixel(30, 30), 0);
        assert_eq!(g.efb[0] & 0xffffff, 0xff0000);
        // A two-texel footprint selects the second tile at native
        // resolution, but the base image on the 4x display.
        g.bp.fill(0);
        g.bp[0x28] = 64;
        g.bp[0x88] = 7 | (7 << 10) | (1 << 20);
        g.bp[0x80] = 0x40;
        g.bp[0x84] = 0x1000;
        g.bp[0x30] = 63;
        g.bp[0x31] = 63;
        g.bp[0xc0] = 0x88fff;
        g.bp[0xc1] = 0x8ffc0;
        let mut tiles = [0x33; 96];
        tiles[64..].fill(0x99);
        g.triangle(
            point(0., 0., 1., [0.; 4]),
            point(8., 0., 1., [0.; 4]),
            point(0., 8., 1., [0.; 4]),
            &tiles,
        );
        g.flush();
        assert_eq!(g.efb[0] & 0xffffff, 0x999999);
        assert_eq!(
            g.engine.as_ref().unwrap().scaled_pixel(1, 1) & 0xffffff,
            0x333333
        );
        // Consecutive texture reads retain ordered 4x draws. Reuse the
        // same RAM for each texture and include a cached tile read.
        g.bp.fill(0);
        g.bp[0x28] = 64;
        g.bp[0x88] = 63 | (63 << 10) | (1 << 20);
        g.bp[0xc0] = 0x88fff;
        g.bp[0xc1] = 0x8ffc0;
        for (x, v) in [(0., 0x33), (8., 0x77), (16., 0xaa)] {
            textured(g, x, v);
            let tile = read_tile(g);
            assert_eq!(tile, read_tile(g));
        }
        textured(g, 24., 0x99);
        g.engine
            .as_mut()
            .unwrap()
            .submit_prefix(&mut g.efb, &mut g.depth, 1);
        g.flush();
        let e = g.engine.as_ref().unwrap();
        for (x, want) in [(0, 0x333333), (8, 0x777777), (16, 0xaaaaaa), (24, 0x999999)] {
            assert_eq!(g.efb[x] & 0xffffff, want);
            assert_eq!(e.scaled_pixel(x * 4 + 1, 1) & 0xffffff, want);
        }
        // Split a packed read from a larger blended draw. Both the early
        // tile and the remaining tiles must receive the addition once.
        g.efb.fill(0);
        g.depth.fill(0xffffff);
        g.engine.as_mut().unwrap().invalidate_frame();
        g.bp.fill(0);
        g.bp[0x41] = 1 | 8 | (1 << 5) | (1 << 8);
        for i in 0..512 {
            let x = (i % 32 * 8) as f32;
            let y = (i / 32 * 8) as f32;
            let p = |x, y| point(x, y, 1., [39., 77., 121., 255.]);
            g.triangle(p(x, y), p(x + 8., y), p(x, y + 8.), &[]);
        }
        // A second native read from another tile must not replay the blend.
        for x in [8, 16] {
            let mut bytes = [0; 64];
            assert!(g.engine.as_mut().unwrap().encode_copy(
                &mut g.efb,
                &mut g.depth,
                crate::raster::Transfer {
                    rect: [x, 8, 4, 4],
                    step: 1,
                    format: 6,
                    pixel_format: 0,
                    stride: 64,
                    dst: &mut bytes
                }
            ));
            assert_eq!([bytes[1], bytes[32], bytes[33]], [39, 77, 121]);
        }
        g.flush();
        assert_eq!(
            g.engine.as_ref().unwrap().scaled_pixel(33, 33) & 0xffffff,
            0x274d79
        );
        for (x, y) in [(0, 0), (8, 8), (248, 120)] {
            assert_eq!(g.efb[y * WIDTH + x] & 0xffffff, 0x274d79);
        }
        // A whole scanline band can supply disjoint Z probes with one
        // fence. Use distinct depths to detect accidental packed-tile reuse.
        g.bp.fill(0);
        g.bp[0x40] = 0x1f;
        for i in 0..512 {
            let x = (i % 32 * 8) as f32;
            let y = (i / 32 * 8) as f32;
            let p = |x, y| point(x, y, (0x112200 + i) as f32, [255.; 4]);
            g.triangle(p(x, y), p(x + 8., y), p(x, y + 8.), &[]);
        }
        let (near, count) = read_tile(g);
        let (far, next) = read_at(g, 248);
        assert_eq!(count, next);
        assert_eq!([near[0], near[1], near[32], near[33]], [255, 17, 34, 0]);
        assert_eq!([far[0], far[1], far[32], far[33]], [255, 17, 34, 31]);
        assert_eq!(read_tile(g), (near, count));
        g.flush();
        assert_eq!(g.depth[120 * WIDTH + 248], 0x1123ff);
        // A strip spans two lit triangles. The repeated material uses the
        // transform pass. A matrix update in the same submission must be
        // visible only to the next strip.
        for lighting_only in [false, true] {
            g.engine.as_mut().unwrap().enable_transform(lighting_only);
            g.engine.as_mut().unwrap().invalidate_frame();
            let mut bytes = vec![];
            for offset in [0f32, 12.] {
                bytes.extend_from_slice(&[0x10, 0, 0, 0, 3]);
                bytes.extend_from_slice(&offset.to_be_bytes());
                bytes.extend_from_slice(&[0x98, 0, 4]);
                for (x, y) in [(0f32, 0f32), (0., 8.), (8., 0.), (8., 8.)] {
                    for f in [x, y, 1., 0., 0., 1.] {
                        bytes.extend_from_slice(&f.to_be_bytes())
                    }
                }
            }
            let mut sw = Gx::new();
            for target in [&mut *g, &mut sw] {
                target.xf.fill(0);
                target.cp.fill(0);
                target.attributes = None;
                target.bp.fill(0);
                target.efb.fill(0);
                target.depth.fill(0xffffff);
                target.cp[0x50] = 1 << 9 | 1 << 11;
                target.cp[0x70] = 9 | 8 << 9;
                for i in [
                    0, 5, 10, 0x408, 0x101a, 0x101b, 0x101c, 0x1020, 0x1022, 0x1024, 0x614, 0x617,
                ] {
                    target.xf[i] = 1f32.to_bits()
                }
                target.xf[0x101d] = 342f32.to_bits();
                target.xf[0x101e] = 342f32.to_bits();
                target.xf[0x1026] = 1;
                target.xf[0x1009] = 1;
                target.xf[0x100e] = 0x70a;
                target.xf[0x100a] = 0x20304000;
                target.xf[0x100c] = u32::MAX;
                target.xf[0x613] = 0xb44824ff;
                target.xf[0x61c] = 1e6f32.to_bits();
                target.xf[0x61f] = 6.49e19f32.to_bits();
                target.list(0..bytes.len(), &mut bytes);
                target.flush();
            }
            assert!(g.engine.as_ref().unwrap().xf.as_ref().unwrap().total >= 2);
            assert!(sw.efb[6 * WIDTH + 18] != 0);
            assert!(g.efb == sw.efb && g.depth == sw.depth);
            if lighting_only {
                // Exercise non-axis-aligned normals on both sides of
                // color rounding boundaries, without changing projection.
                let mut stream = vec![];
                for y in 0..24 {
                    stream.extend_from_slice(&[0x98, 1, 0]);
                    for x in 0..128 {
                        for dy in 0..2 {
                            let n = (x + y * 128) as f32;
                            for v in [
                                x as f32 * 3.,
                                (y + dy) as f32 * 3.,
                                1.,
                                0.35 + n / 4096.,
                                0.42,
                                1.,
                            ] {
                                stream.extend_from_slice(&v.to_be_bytes());
                            }
                        }
                    }
                }
                for target in [&mut *g, &mut sw] {
                    target.xf[0x400] = 1f32.to_bits();
                    target.xf[0x404] = 1f32.to_bits();
                    target.xf[0x613] = 0xe2afbaff;
                    target.xf[0x61a] = 170f32.to_bits();
                    target.xf[0x61b] = 30f32.to_bits();
                    target.xf[0x61c] = 171f32.to_bits();
                    target.list(0..stream.len(), &mut stream);
                    target.flush();
                }
                assert!(g.engine.as_ref().unwrap().xf.as_ref().unwrap().total > 2000);
                assert!(g.efb == sw.efb && g.depth == sw.depth);
            }
        }
    }
}
