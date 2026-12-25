//! State of the graphics unit as programs set it with GX2.
//!
//! Every call becomes a packet of a few words, which either changes the state at once or goes
//! to a display list. Structures are read at the time of the call like on the console, where
//! their registers are copied to the command buffer. A packet never has more words than the
//! register writes it stands for, since programs reserve space for those.
//!
//! References: the public WUT headers `include/gx2/*.h`, https://github.com/devkitPro/wut
//! (v1.9.2), and for the fields of registers the AMD Radeon R6xx/R7xx 3D Register Reference
//! Guide, 2009, https://www.x.org/docs/AMD/old/R6xx_3D_Registers.pdf
//!
//! Assumptions:
//! - Integer arguments behind the eighth are in the stack frame of the caller, 8 bytes behind
//!   its start (System V ABI for PowerPC).
//! - The default state tests and writes depth with LESS, writes all channels, does not cull
//!   and has no blending, alpha test, stencil test, polygon offset or restart index.
//! - The slope of a polygon offset is stored in units of 1/16 in its register.
//! - Selecting context 0 only ends the storing of changes.
//! - The offsets of calls with a GX2RBuffer count bytes.
//! - The headers do not declare GX2ConvertDepthBufferToTextureSurface. Its arguments are
//!   like those of GX2ResolveAAColorBuffer. GX2SubmitUserTimeStamp takes the address and in
//!   r5 and r6 the value, in r7 the end of the pipe (0 top, 1 bottom) and in r8 whether
//!   the work also raises an event. The kind of that event is the number of the end.
//!   The GPU writes the low word of the value first, unlike a number of the processor: the
//!   packet EVENT_WRITE_EOP of the public guide has this order and an optional interrupt
//!   after the write. A title waits forever with the other order.
//! - Models can bring lists with register writes of the hardware for their programs. The
//!   packets are those of the public guide.
use super::{Cpu, Memory, ops::Op};
use serde::{Deserialize, Serialize};

const TAG: u32 = 0x4700_0000;
/// Textures and samplers of a stage.
pub(super) const UNITS: usize = 18;

/// A picture in memory with a view of it, in the form of a key. All zero means none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) struct Surf(pub [u32; 7]);

fn field(value: u32, at: u32, bits: u32) -> u32 {
    (value & ((1 << bits) - 1)) << at
}

impl Surf {
    /// The part all structures start with. `extra` words follow it.
    fn header(m: &Memory, ptr: u32, extra: usize) -> Result<(Self, [u32; 6]), String> {
        let mut rest = [0; 6];
        if ptr == 0 {
            return Ok((Self::default(), rest));
        }
        let data = m.view(ptr, 0x74 + 4 * extra)?;
        let w = |at: usize| u32::from_be_bytes(data[at..at + 4].try_into().unwrap());
        for (i, r) in rest.iter_mut().enumerate().take(extra) {
            *r = w(0x74 + 4 * i);
        }
        let format = w(0x14);
        if format == 0 {
            return Ok((Self::default(), rest));
        }
        let [width, height, depth, mips] = [4, 8, 0xc, 0x10].map(|at| w(at).max(1));
        let limits = [
            (width, 8192),
            (height, 8192),
            (depth, 8192),
            (mips, 14),
            (w(0x3c), 8192),
            (w(0), 7),
            (w(0x18), 3),
            (w(0x30), 31),
        ];
        if limits.iter().any(|(v, max)| v > max) {
            return Err(format!(
                "invalid surface {width}x{height}x{depth}, dimension {}, {mips} levels, pitch {}",
                w(0),
                w(0x3c)
            ));
        }
        let swizzle = w(0x34);
        Ok((
            Self([
                w(0x24),
                if mips > 1 { w(0x2c) } else { 0 },
                (width - 1) | (height - 1) << 13 | field(format, 26, 6),
                (depth - 1)
                    | field(w(0x3c), 13, 14)
                    | (mips - 1) << 27
                    | u32::from(w(0x1c) & 4 != 0) << 31,
                w(0) | w(0x30) << 3
                    | w(0x18) << 8
                    | field(swizzle >> 8, 10, 3)
                    | field(format >> 6, 13, 6)
                    | field(swizzle >> 16, 19, 4),
                0,
                0,
            ]),
            rest,
        ))
    }
    fn view(mut self, mip: u32, mips: u32, slice: u32, slices: u32, map: u32) -> Self {
        if self.none() {
            return self;
        }
        let mip = mip.min(self.mips() - 1);
        let mips = mips.clamp(1, self.mips() - mip);
        let slice = slice.min(self.depth() - 1);
        let slices = slices.clamp(1, self.depth() - slice);
        self.0[4] |= mip << 23 | mips << 27;
        self.0[5] = slice | slices << 13;
        self.0[6] = map;
        self
    }
    pub fn texture(m: &Memory, ptr: u32) -> Result<Self, String> {
        let (s, [mip, mips, slice, slices, map, _]) = Self::header(m, ptr, 5)?;
        // No count means all that remain.
        let mips = if mips == 0 { 15 } else { mips };
        let slices = if slices == 0 { 8192 } else { slices };
        let map = map
            .to_be_bytes()
            .into_iter()
            .enumerate()
            .fold(0, |v, (i, s)| v | field(s.into(), 3 * i as u32, 3));
        Ok(s.view(mip, mips, slice, slices, map))
    }
    /// A color or depth buffer.
    pub fn target(m: &Memory, ptr: u32) -> Result<Self, String> {
        let (s, [mip, slice, slices, ..]) = Self::header(m, ptr, 3)?;
        Ok(s.view(mip, 1, slice, slices, 0o3210))
    }
    pub fn part(m: &Memory, ptr: u32, level: u32, slice: u32) -> Result<Self, String> {
        let (s, _) = Self::header(m, ptr, 0)?;
        if s.none() || level >= s.mips() {
            return Err(format!("surface has no level {level}"));
        }
        Ok(s.view(level, 1, slice, 1, 0o3210))
    }
    #[inline]
    pub fn none(&self) -> bool {
        self.0[2] >> 26 == 0
    }
    pub fn image(&self) -> u32 {
        self.0[0]
    }
    pub fn mipmaps(&self) -> u32 {
        self.0[1]
    }
    pub fn width(&self) -> u32 {
        (self.0[2] & 0x1fff) + 1
    }
    pub fn height(&self) -> u32 {
        (self.0[2] >> 13 & 0x1fff) + 1
    }
    pub fn depth(&self) -> u32 {
        (self.0[3] & 0x1fff) + 1
    }
    pub fn pitch(&self) -> u32 {
        self.0[3] >> 13 & 0x3fff
    }
    pub fn mips(&self) -> u32 {
        (self.0[3] >> 27 & 15) + 1
    }
    pub fn format(&self) -> u32 {
        self.0[2] >> 26 | (self.0[4] >> 13 & 63) << 6
    }
    pub fn dim(&self) -> u32 {
        self.0[4] & 7
    }
    pub fn tile(&self) -> u32 {
        self.0[4] >> 3 & 31
    }
    pub fn aa(&self) -> u32 {
        self.0[4] >> 8 & 3
    }
    /// The swizzle word of GX2Surface.
    pub fn swizzle(&self) -> u32 {
        (self.0[4] >> 10 & 7) << 8 | (self.0[4] >> 19 & 15) << 16
    }
    pub fn first_mip(&self) -> u32 {
        self.0[4] >> 23 & 15
    }
    pub fn view_mips(&self) -> u32 {
        self.0[4] >> 27 & 15
    }
    pub fn first_slice(&self) -> u32 {
        self.0[5] & 0x1fff
    }
    pub fn view_slices(&self) -> u32 {
        self.0[5] >> 13 & 0x3fff
    }
    /// Component of the texture for each component read, 4 for zero and 5 for one.
    pub fn map(&self) -> [u8; 4] {
        std::array::from_fn(|i| (self.0[6] >> (3 * i) & 7).min(5) as u8)
    }
    /// The memory without the view. sRGB and plain formats share it.
    #[cfg(any(test, feature = "host-gpu"))]
    pub fn storage(&self) -> Self {
        let mut s = *self;
        // The purpose of the memory and the first 1D level have no influence.
        s.0[3] &= !(1 << 31);
        s.0[4] &= 0x0007_ffff & !(1 << 17);
        s.0[5] = 0;
        s.0[6] = 0;
        // One and more slices of two dimensions have the same layout.
        let dim = match s.dim() {
            2 => 2,
            6 | 7 => 6,
            _ => 1,
        };
        s.0[4] = s.0[4] & !7 | dim;
        s
    }
    /// The same memory with another size. The rows stay where they are.
    #[cfg(feature = "host-gpu")]
    pub fn resized(mut self, width: u32, height: u32) -> Self {
        self.0[2] = self.0[2] & !0x03ff_ffff | (width - 1) | (height - 1) << 13;
        self
    }
    /// Writes a GX2Surface without its sizes.
    pub fn write(&self, m: &mut Memory, at: u32) {
        for (offset, value) in [
            (0, self.dim()),
            (4, self.width()),
            (8, self.height()),
            (0xc, self.depth()),
            (0x10, self.mips()),
            (0x14, self.format()),
            (0x18, self.aa()),
            (0x1c, 1),
            (0x24, self.image()),
            (0x2c, self.mipmaps()),
            (0x30, self.tile()),
            (0x34, self.swizzle()),
        ] {
            m.set(at + offset, value);
        }
    }
}

/// The integer and floating point arguments of a call.
pub(super) struct Call<'a> {
    pub r: [u32; 8],
    pub cpu: &'a Cpu,
    /// Arguments in front of those in `r`.
    pub skip: u32,
}
impl<'a> Call<'a> {
    pub fn new(r: [u32; 8], cpu: &'a Cpu) -> Self {
        Self { r, cpu, skip: 0 }
    }
    /// From 1 on.
    pub fn f(&self, i: usize) -> f32 {
        f64::from_bits(self.cpu.fpr[i][0]) as f32
    }
    /// The integer argument `i`, counted from 0.
    pub fn arg(&self, m: &mut Memory, i: usize) -> u32 {
        match self.r.get(i) {
            Some(&v) => v,
            None => m.word(
                self.cpu.gpr[1]
                    .wrapping_add(8)
                    .wrapping_add(4 * (i as u32 + self.skip - 8)),
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Packet {
    pub op: Op,
    pub slot: u32,
    pub len: usize,
    pub words: [u32; 18],
}
impl Packet {
    fn new(op: Op, slot: u32, data: &[u32]) -> Self {
        let mut words = [0; 18];
        words[..data.len()].copy_from_slice(data);
        Self {
            op,
            slot,
            len: data.len(),
            words,
        }
    }
    pub fn head(&self) -> u32 {
        TAG | self.slot << 16 | (self.len as u32) << 10 | self.op as u32
    }
    /// Operation, slot and number of words.
    pub fn parse(head: u32) -> Option<(Op, u32, usize)> {
        let op = Op::new((head & 0x3ff) as u16).filter(|op| op.recorded())?;
        let len = (head >> 10 & 63) as usize;
        (head >> 24 == TAG >> 24 && len <= 18).then_some((op, head >> 16 & 0xff, len))
    }
}

/// One sampler with its border color in the form of a key.
pub(super) type Sampler = [u32; 3];

/// What changed since the last draw.
pub(super) mod dirty {
    pub const PROGRAM: u32 = 1;
    pub const VERTICES: u32 = 2;
    pub const TEXTURES: u32 = 4;
    pub const BLOCKS: u32 = 8;
    pub const REGISTERS: u32 = 0x10;
    pub const PIPELINE: u32 = 0x20;
    pub const TARGETS: u32 = 0x40;
    pub const DYNAMIC: u32 = 0x80;
    pub const ALL: u32 = 0xff;
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct State {
    pub color: [Surf; 8],
    pub depth: Surf,
    /// X, Y, width, height, near and far depth.
    pub viewport: [f32; 6],
    pub scissor: [u32; 4],
    pub vertex_shader: u32,
    pub pixel_shader: u32,
    pub geometry_shader: u32,
    /// Address and size of the fetch program, number of attributes and both divisors.
    pub fetch: [u32; 5],
    /// Size, stride and address.
    pub attributes: [[u32; 3]; 16],
    /// Of the vertex, pixel and geometry stage.
    pub textures: [[Surf; UNITS]; 3],
    pub samplers: [[Sampler; UNITS]; 3],
    pub borders: [[[u32; 4]; UNITS]; 3],
    /// Size and address.
    pub blocks: [[[u32; 2]; 16]; 3],
    /// Uniform registers by stage and the number of words in use.
    pub registers: [Vec<u32>; 2],
    pub extent: [u32; 2],
    /// DB_DEPTH_CONTROL.
    pub depth_control: u32,
    /// DB_STENCILREFMASK and DB_STENCILREFMASK_BF.
    pub stencil: [u32; 2],
    /// CB_BLEND0_CONTROL and the following.
    pub blend: [u32; 8],
    pub blend_color: [u32; 4],
    /// SX_ALPHA_TEST_CONTROL and SX_ALPHA_REF.
    pub alpha_test: [u32; 2],
    /// DB_ALPHA_TO_MASK.
    pub alpha_to_mask: u32,
    /// CB_COLOR_CONTROL.
    pub color_control: u32,
    /// CB_TARGET_MASK.
    pub target_mask: u32,
    /// PA_SU_SC_MODE_CNTL.
    pub polygon: u32,
    /// Slope and constant of the front and the back, and the limit.
    pub polygon_offset: [u32; 5],
    /// Bit 0 rasterizer, bit 1 clipping at the near and far plane, bit 2 depth from 0.
    pub clip: u32,
    pub restart: u32,
    pub mode: u32,
    /// The states of GX2SetSpecialState that are on, one bit each.
    pub special: u32,
    pub point_limits: u32,
    pub point_size: u32,
    pub line_width: u32,
    pub sample_mask: u32,
    pub stream_out: u32,
    /// Size, address and stride in bytes of the stream buffers.
    pub streams: [[u32; 3]; 4],
    /// Bytes that were written to each one.
    pub written: [u32; 4],
    #[serde(skip, default = "all")]
    pub dirty: u32,
}
fn all() -> u32 {
    dirty::ALL
}

impl Default for State {
    fn default() -> Self {
        Self {
            color: Default::default(),
            depth: Default::default(),
            viewport: [0., 0., 1280., 720., 0., 1.],
            scissor: [0, 0, 8192, 8192],
            vertex_shader: 0,
            pixel_shader: 0,
            geometry_shader: 0,
            fetch: [0; 5],
            attributes: [[0; 3]; 16],
            textures: Default::default(),
            samplers: Default::default(),
            borders: Default::default(),
            blocks: Default::default(),
            registers: [vec![0; 1024], vec![0; 1024]],
            extent: [0; 2],
            depth_control: 1 << 1 | 1 << 2 | 1 << 4 | 7 << 8 | 7 << 20,
            stencil: [0x00ff_ff00; 2],
            blend: [1; 8],
            blend_color: [0; 4],
            alpha_test: [7, 0],
            alpha_to_mask: 0,
            color_control: 0xcc << 16,
            target_mask: u32::MAX,
            polygon: 2 << 5 | 2 << 8,
            polygon_offset: [0; 5],
            clip: 3,
            restart: u32::MAX,
            mode: 1,
            special: 0,
            point_limits: 0xffff_0000,
            point_size: 0x0008_0008,
            line_width: 8,
            sample_mask: u32::MAX,
            stream_out: 0,
            streams: [[0; 3]; 4],
            written: [0; 4],
            dirty: dirty::ALL,
        }
    }
}

impl State {
    /// Positions are pixels of the target and depths, and the viewport does nothing.
    pub fn plain_positions(&self) -> bool {
        self.special & 1 != 0
    }
}

fn flag(value: u32, at: u32) -> u32 {
    u32::from(value != 0) << at
}
/// Fields with their position and width.
fn pack(fields: &[(u32, u32, u32)]) -> u32 {
    fields
        .iter()
        .fold(0, |word, &(value, at, bits)| word | field(value, at, bits))
}
/// Half a size with 4 fractional bits.
fn half_size(v: f32) -> u32 {
    (v * 8.).round().clamp(0., 65535.) as u32
}

pub(super) fn depth_register(v: [u32; 13]) -> u32 {
    let [
        test,
        write,
        compare,
        stencil,
        back,
        f,
        fp,
        fz,
        ff,
        b,
        bp,
        bz,
        bf,
    ] = v;
    flag(stencil, 0)
        | flag(test, 1)
        | flag(write, 2)
        | flag(back, 7)
        | pack(&[
            (compare, 4, 3),
            (f, 8, 3),
            (ff, 11, 3),
            (fp, 14, 3),
            (fz, 17, 3),
            (b, 20, 3),
            (bf, 23, 3),
            (bp, 26, 3),
            (bz, 29, 3),
        ])
}
pub(super) fn blend_register(v: [u32; 7]) -> u32 {
    let [
        source,
        target,
        combine,
        separate,
        alpha_source,
        alpha_target,
        alpha_combine,
    ] = v;
    pack(&[
        (source, 0, 5),
        (combine, 5, 3),
        (target, 8, 5),
        (alpha_source, 16, 5),
        (alpha_combine, 21, 3),
        (alpha_target, 24, 5),
    ]) | flag(separate, 29)
}
pub(super) fn polygon_register(v: [u32; 9]) -> u32 {
    let [
        face,
        front,
        back,
        mode,
        front_mode,
        back_mode,
        offset_front,
        offset_back,
        offset_other,
    ] = v;
    flag(front, 0)
        | flag(back, 1)
        | flag(face, 2)
        | flag(mode, 3)
        | pack(&[(front_mode, 5, 3), (back_mode, 8, 3)])
        | flag(offset_front, 11)
        | flag(offset_back, 12)
        | flag(offset_other, 13)
}
pub(super) fn color_register([rop, blend, multi, write]: [u32; 4]) -> u32 {
    pack(&[(rop, 16, 8), (blend, 8, 8)]) | flag(multi, 1) | flag(u32::from(write == 0), 4)
}
pub(super) fn mask_register(v: [u32; 8]) -> u32 {
    v.iter()
        .enumerate()
        .fold(0, |w, (i, &m)| w | field(m, 4 * i as u32, 4))
}
pub(super) fn stencil_register([mask, write, reference]: [u32; 3]) -> u32 {
    pack(&[(reference, 0, 8), (mask, 8, 8), (write, 16, 8)])
}

/// The calls with a GX2RBuffer as those with the memory of the buffer. Offsets are in bytes,
/// but a draw starts at a number of an index (measured: the parts of a mesh in Tekken Tag
/// Tournament 2 follow each other by their count).
pub(super) fn plain_form(op: Op, r: [u32; 8], m: &Memory) -> Result<(Op, [u32; 8]), String> {
    use Op::*;
    let buffer = if op == GX2RDrawIndexed { r[1] } else { r[0] };
    let data = m.view(buffer, 16)?;
    let w = |i: usize| u32::from_be_bytes(data[4 * i..4 * i + 4].try_into().unwrap());
    let (len, at) = (w(1).saturating_mul(w(2)), w(3));
    let [_, b, c, d, e, f, g, _] = r;
    Ok(match op {
        GX2RBeginDisplayListEx => (GX2BeginDisplayListEx, [at, len, 1, 0, 0, 0, 0, 0]),
        GX2REndDisplayList => (GX2EndDisplayList, [at, 0, 0, 0, 0, 0, 0, 0]),
        GX2RSetAttributeBuffer => {
            let args = [b, len.saturating_sub(d), c, at.wrapping_add(d)];
            (
                GX2SetAttribBuffer,
                [args[0], args[1], args[2], args[3], 0, 0, 0, 0],
            )
        }
        GX2RDrawIndexed => {
            // 32 bits for the odd types, see INDEX_TYPES.
            let size = if c & 1 == 0 { 2 } else { 4 };
            let start = at.wrapping_add(e.wrapping_mul(size));
            (GX2DrawIndexedEx, [r[0], d, c, start, f, g, 0, 0])
        }
        GX2RCallDisplayList => (GX2CallDisplayList, [at, b, 0, 0, 0, 0, 0, 0]),
        _ => (GX2DirectCallDisplayList, [at, b, 0, 0, 0, 0, 0, 0]),
    })
}

/// Turns a call that can stand in a display list into a packet.
pub(super) fn encode(op: Op, call: &Call, m: &mut Memory) -> Result<Packet, String> {
    use Op::*;
    let r = call.r;
    let [a, b, c, d, e, f, g, _] = r;
    let bits = |i: usize| call.f(i).to_bits();
    let slot = |v: u32, count: usize| {
        if (v as usize) < count {
            Ok(v)
        } else {
            Err(format!("invalid slot {v}"))
        }
    };
    let read = |m: &Memory, ptr: u32, words: usize| -> Result<[u32; 12], String> {
        let mut out = [0; 12];
        for (o, w) in out.iter_mut().zip(m.view(ptr, words * 4)?.chunks_exact(4)) {
            *o = u32::from_be_bytes(w.try_into().unwrap());
        }
        Ok(out)
    };
    Ok(match op {
        GX2CallDisplayList => Packet::new(op, 0, &[a, b]),
        GX2SetStreamOutContext => {
            // Where the last output has ended, or the start of the buffer.
            let [.., context] = read(m, b, 8)?;
            Packet::new(op, slot(a, 4)?, &[if c == 0 { 0 } else { context }])
        }
        GX2DirectCallDisplayList => Packet::new(GX2CallDisplayList, 0, &[a, b]),
        GX2SetContextState | GX2SetPrimitiveRestartIndex => Packet::new(op, 0, &[a]),
        GX2SetDefaultState
        | GX2QueryEndConditionalRender
        | GX2ExpandAAColorBuffer
        | GX2ExpandDepthBuffer => Packet::new(op, 0, &[]),
        GX2SetVertexShader | GX2SetPixelShader | GX2SetGeometryShader => {
            let len = match op {
                GX2SetVertexShader => 0x134,
                GX2SetPixelShader => 0xe8,
                _ => 0xb0,
            };
            if a != 0 {
                m.view(a, len)?;
            }
            Packet::new(op, 0, &[a])
        }
        GX2SetFetchShader => {
            let [_, _, size, program, count, _, x, y, ..] = read(m, a, 8)?;
            Packet::new(op, 0, &[program, size, count, x, y])
        }
        GX2SetColorBuffer => Packet::new(op, slot(b, 8)?, &Surf::target(m, a)?.0),
        GX2SetDepthBuffer => Packet::new(op, 0, &Surf::target(m, a)?.0),
        GX2SetViewport => Packet::new(op, 0, &[1, 2, 3, 4, 5, 6].map(bits)),
        GX2SetViewportReg => {
            let v = read(m, a, 6)?.map(f32::from_bits);
            let (w, h) = (2. * v[0], -2. * v[2]);
            Packet::new(
                GX2SetViewport,
                0,
                &[v[1] - w / 2., v[3] - h / 2., w, h, v[5] - v[4], v[5] + v[4]].map(f32::to_bits),
            )
        }
        GX2SetScissor => {
            let [x, y, w, h] = [a, b, c, d].map(|v| v.min(8192));
            Packet::new(op, 0, &[x | y << 16, w | h << 16])
        }
        GX2SetScissorReg => {
            let [tl, br, ..] = read(m, a, 2)?;
            let [x, y, r, b] = [tl, tl >> 16, br, br >> 16].map(|v| v & 0x3fff);
            let (w, h) = (r.saturating_sub(x), b.saturating_sub(y));
            Packet::new(GX2SetScissor, 0, &[x | y << 16, w | h << 16])
        }
        GX2SetAttribBuffer => Packet::new(op, slot(a, 16)?, &[b, c, d]),
        GX2SetVertexTexture | GX2SetPixelTexture | GX2SetGeometryTexture => {
            Packet::new(op, slot(b, UNITS)?, &Surf::texture(m, a)?.0)
        }
        GX2SetVertexSampler | GX2SetPixelSampler | GX2SetGeometrySampler => {
            let regs = if a == 0 { [0; 12] } else { read(m, a, 3)? };
            Packet::new(op, slot(b, UNITS)?, &regs[..3])
        }
        GX2SetVertexSamplerBorderColor
        | GX2SetPixelSamplerBorderColor
        | GX2SetGeometrySamplerBorderColor => {
            Packet::new(op, slot(a, UNITS)?, &[1, 2, 3, 4].map(bits))
        }
        GX2SetVertexUniformBlock | GX2SetPixelUniformBlock | GX2SetGeometryUniformBlock => {
            Packet::new(op, slot(a, 16)?, &[b, c])
        }
        GX2RSetVertexUniformBlock | GX2RSetPixelUniformBlock | GX2RSetGeometryUniformBlock => {
            let [_, size, count, data, ..] = read(m, a, 4)?;
            let len = size.saturating_mul(count).saturating_sub(c);
            let op = match op {
                GX2RSetVertexUniformBlock => GX2SetVertexUniformBlock,
                GX2RSetPixelUniformBlock => GX2SetPixelUniformBlock,
                _ => GX2SetGeometryUniformBlock,
            };
            Packet::new(op, slot(b, 16)?, &[len, data.wrapping_add(c)])
        }
        // The values follow in a display list.
        GX2SetVertexUniformReg | GX2SetPixelUniformReg => {
            if a > 1024 || b > 1024 - a {
                return Err("invalid shader register range".into());
            }
            Packet::new(op, 0, &[a << 16 | b])
        }
        GX2SetDepthStencilControl => {
            let v = std::array::from_fn(|i| call.arg(m, i));
            Packet::new(GX2SetDepthStencilControlReg, 0, &[depth_register(v)])
        }
        GX2SetDepthOnlyControl => {
            let mut v = [0; 13];
            (v[0], v[1], v[2], v[5], v[9]) = (a, b, c, 7, 7);
            Packet::new(GX2SetDepthStencilControlReg, 0, &[depth_register(v)])
        }
        GX2SetDepthStencilControlReg
        | GX2SetAlphaToMaskReg
        | GX2SetColorControlReg
        | GX2SetTargetChannelMasksReg
        | GX2SetPolygonControlReg
        | GX2SetPointLimitsReg
        | GX2SetPointSizeReg
        | GX2SetLineWidthReg
        | GX2SetAAMaskReg => Packet::new(op, 0, &read(m, a, 1)?[..1]),
        GX2SetAlphaTestReg | GX2SetStencilMaskReg => Packet::new(op, 0, &read(m, a, 2)?[..2]),
        GX2SetBlendConstantColorReg => Packet::new(op, 0, &read(m, a, 4)?[..4]),
        GX2SetPolygonOffsetReg => Packet::new(op, 0, &read(m, a, 5)?[..5]),
        GX2SetBlendControlReg => {
            let [target, value, ..] = read(m, a, 2)?;
            Packet::new(op, slot(target, 8)?, &[value])
        }
        GX2SetBlendControl => Packet::new(
            GX2SetBlendControlReg,
            slot(a, 8)?,
            &[blend_register(r[1..].try_into().unwrap())],
        ),
        GX2SetBlendConstantColor => {
            Packet::new(GX2SetBlendConstantColorReg, 0, &[1, 2, 3, 4].map(bits))
        }
        GX2SetAlphaTest => Packet::new(GX2SetAlphaTestReg, 0, &[b & 7 | flag(a, 3), bits(1)]),
        GX2SetAlphaToMask => Packet::new(GX2SetAlphaToMaskReg, 0, &[flag(a, 0) | b << 8]),
        GX2SetColorControl => {
            Packet::new(GX2SetColorControlReg, 0, &[color_register([a, b, c, d])])
        }
        GX2SetTargetChannelMasks => {
            Packet::new(GX2SetTargetChannelMasksReg, 0, &[mask_register(r)])
        }
        GX2SetCullOnlyControl => Packet::new(
            GX2SetPolygonControlReg,
            0,
            &[polygon_register([a, b, c, 0, 2, 2, 0, 0, 0])],
        ),
        GX2SetPolygonControl => {
            let v = std::array::from_fn(|i| call.arg(m, i));
            Packet::new(GX2SetPolygonControlReg, 0, &[polygon_register(v)])
        }
        GX2SetPolygonOffset => {
            // Constant before slope in the call, the other way round in the registers.
            let slope = |i| (call.f(i) * 16.).to_bits();
            Packet::new(
                GX2SetPolygonOffsetReg,
                0,
                &[slope(2), bits(1), slope(4), bits(3), bits(5)],
            )
        }
        GX2SetStencilMask => Packet::new(
            GX2SetStencilMaskReg,
            0,
            &[stencil_register([a, b, c]), stencil_register([d, e, f])],
        ),
        GX2SetRasterizerClipControl => {
            Packet::new(GX2SetRasterizerClipControlEx, 0, &[flag(a, 0) | flag(b, 1)])
        }
        GX2SetRasterizerClipControlEx | GX2SetRasterizerClipControlHalfZ => Packet::new(
            GX2SetRasterizerClipControlEx,
            0,
            &[flag(a, 0) | flag(b, 1) | flag(c, 2)],
        ),
        GX2SetShaderModeEx => Packet::new(op, 0, &[a]),
        GX2SetSpecialState => Packet::new(op, 0, &[a, flag(b, 0)]),
        GX2SetPointLimits => Packet::new(
            GX2SetPointLimitsReg,
            0,
            &[half_size(call.f(1)) | half_size(call.f(2)) << 16],
        ),
        GX2SetPointSize => Packet::new(
            GX2SetPointSizeReg,
            0,
            &[half_size(call.f(2)) | half_size(call.f(1)) << 16],
        ),
        GX2SetLineWidth => Packet::new(GX2SetLineWidthReg, 0, &[half_size(call.f(1))]),
        GX2SetAAMask => Packet::new(
            GX2SetAAMaskReg,
            0,
            &[pack(&[(a, 0, 8), (b, 8, 8), (c, 16, 8), (d, 24, 8)])],
        ),
        GX2SetTessellation => Packet::new(op, 0, &[a, b, c]),
        GX2SetMinTessellationLevel | GX2SetMaxTessellationLevel => Packet::new(op, 0, &[bits(1)]),
        GX2SetGeometryShaderInputRingBuffer | GX2SetGeometryShaderOutputRingBuffer => {
            Packet::new(op, 0, &[a, b])
        }
        GX2SetStreamOutEnable => Packet::new(op, 0, &[a]),
        GX2SetStreamOutBuffer => {
            let [size, at, stride, ..] = read(m, b, 8)?;
            Packet::new(op, slot(a, 4)?, &[size, at, stride])
        }
        GX2SaveStreamOutContext => {
            let [.., context] = read(m, b, 8)?;
            Packet::new(op, slot(a, 4)?, &[context])
        }
        GX2DrawEx | GX2DrawEx2 => {
            let base = if op == GX2DrawEx2 { e } else { 0 };
            Packet::new(GX2DrawEx2, a & 31, &[b, c, d, base])
        }
        GX2DrawIndexedEx | GX2DrawIndexedEx2 | GX2DrawIndexedImmediateEx => {
            let base = if op == GX2DrawIndexedEx2 { g } else { 0 };
            let kind = INDEX_TYPES
                .iter()
                .position(|&t| t == c)
                .ok_or("unknown index type")?;
            Packet::new(
                GX2DrawIndexedEx2,
                a & 31 | (kind as u32) << 5,
                &[b, d, e, f, base],
            )
        }
        GX2ClearColor => {
            let mut words = [0; 11];
            words[..7].copy_from_slice(&Surf::target(m, a)?.0);
            for (i, w) in words[7..].iter_mut().enumerate() {
                *w = bits(i + 1);
            }
            Packet::new(op, 0, &words)
        }
        GX2ClearDepthStencilEx => {
            let mut words = [0; 8];
            words[..7].copy_from_slice(&Surf::target(m, a)?.0);
            words[7] = bits(1);
            // The slot has only eight bits, so the flags use a free field of the view.
            words[6] = field(b, 0, 8) | field(c, 8, 2);
            Packet::new(op, 0, &words)
        }
        GX2CopySurface | GX2ResolveAAColorBuffer | GX2ConvertDepthBufferToTextureSurface => {
            let mut words = [0; 14];
            let (from, to) = if op == GX2CopySurface {
                (Surf::part(m, a, b, c)?, Surf::part(m, d, e, f)?)
            } else {
                (Surf::target(m, a)?, Surf::part(m, b, c, d)?)
            };
            words[..7].copy_from_slice(&from.0);
            words[7..].copy_from_slice(&to.0);
            // Textures read depth buffers as they are here, so a conversion is a copy.
            let copy = op != GX2ResolveAAColorBuffer;
            Packet::new(if copy { GX2CopySurface } else { op }, 0, &words)
        }
        GX2CopyColorBufferToScanBuffer => Packet::new(op, b & 15, &Surf::target(m, a)?.0),
        GX2QueryBegin | GX2QueryEnd => Packet::new(op, a & 15, &[b]),
        GX2QueryBeginConditionalRender => Packet::new(op, a & 15, &[b, c, d]),
        GX2SampleTopGPUCycle | GX2SampleBottomGPUCycle => Packet::new(op, 0, &[a]),
        GX2SubmitUserTimeStamp => Packet::new(op, 0, &[a, c, d, e, f]),
        other => return Err(format!("{} cannot be recorded", other.name())),
    })
}

/// GX2IndexType: little endian with 16 and 32 bits, then the same in big endian. The
/// packets of draws have the position in this list.
const INDEX_TYPES: [u32; 4] = [0, 1, 4, 9];

/// The functions that write registers to a structure. False for all others.
pub(super) fn init_register(op: Op, call: &Call, m: &mut Memory) -> Result<bool, String> {
    use Op::*;
    let set = match op {
        GX2InitAlphaTestReg => GX2SetAlphaTest,
        GX2InitAlphaToMaskReg => GX2SetAlphaToMask,
        GX2InitBlendConstantColorReg => GX2SetBlendConstantColor,
        GX2InitBlendControlReg => GX2SetBlendControl,
        GX2InitColorControlReg => GX2SetColorControl,
        GX2InitDepthStencilControlReg => GX2SetDepthStencilControl,
        GX2InitPolygonControlReg => GX2SetPolygonControl,
        GX2InitPolygonOffsetReg => GX2SetPolygonOffset,
        GX2InitStencilMaskReg => GX2SetStencilMask,
        GX2InitTargetChannelMasksReg => GX2SetTargetChannelMasks,
        GX2InitScissorReg => GX2SetScissor,
        GX2InitViewportReg => GX2SetViewport,
        _ => return Ok(false),
    };
    let to = call.r[0];
    let mut r = [0; 8];
    r[..7].copy_from_slice(&call.r[1..]);
    r[7] = call.arg(m, 8);
    let rest = Call {
        r,
        cpu: call.cpu,
        skip: 1,
    };
    let packet = encode(set, &rest, m)?;
    let mut words = packet.words;
    let mut len = packet.len;
    match op {
        GX2InitBlendControlReg => {
            words[1] = words[0];
            words[0] = packet.slot;
            len = 2;
        }
        GX2InitScissorReg => {
            let [at, size, ..] = words;
            words[0] = at | 1 << 31;
            words[1] = at + size;
        }
        GX2InitViewportReg => {
            let [x, y, w, h, near, far] = std::array::from_fn(|i| f32::from_bits(words[i]));
            let regs = [
                w / 2.,
                x + w / 2.,
                -h / 2.,
                y + h / 2.,
                (far - near) / 2.,
                (far + near) / 2.,
            ];
            words[..6].copy_from_slice(&regs.map(f32::to_bits));
        }
        _ => {}
    }
    m.view(to, 4 * len)?;
    for (i, w) in words[..len].iter().enumerate() {
        m.set(to + 4 * i as u32, *w);
    }
    Ok(true)
}

fn replace<T: PartialEq>(old: &mut T, new: T, dirty: &mut u32, bits: u32) {
    if *old != new {
        *old = new;
        *dirty |= bits;
    }
}

impl State {
    /// Values for uniform registers in guest order.
    pub fn set_registers(&mut self, stage: usize, at: u32, data: &[u8]) {
        let at = at as usize;
        let count = data.len() / 4;
        let Some(regs) = self.registers[stage].get_mut(at..at + count) else {
            return;
        };
        for (r, w) in regs.iter_mut().zip(data.chunks_exact(4)) {
            *r = u32::from_be_bytes(w.try_into().unwrap());
        }
        self.extent[stage] = self.extent[stage].max((at + count) as u32);
        self.dirty |= dirty::REGISTERS;
    }
    /// Applies a register write of a hardware packet. Numbers are those of the context
    /// registers. False for registers that this state does not have.
    pub fn apply_register(&mut self, register: u32, value: u32) -> bool {
        use Op::*;
        let mut w = [0; 18];
        w[0] = value;
        let op = match register {
            0x8e => GX2SetTargetChannelMasksReg,
            0x103 => GX2SetPrimitiveRestartIndex,
            0x104 => {
                w[1] = self.alpha_test[1];
                GX2SetAlphaTestReg
            }
            0x10e => {
                w[..2].copy_from_slice(&[self.alpha_test[0], value]);
                GX2SetAlphaTestReg
            }
            0x105..=0x108 => {
                w[..4].copy_from_slice(&self.blend_color);
                w[register as usize - 0x105] = value;
                GX2SetBlendConstantColorReg
            }
            0x10c | 0x10d => {
                w[..2].copy_from_slice(&self.stencil);
                w[register as usize - 0x10c] = value;
                GX2SetStencilMaskReg
            }
            0x1e0..=0x1e7 => {
                return self.apply(GX2SetBlendControlReg, register - 0x1e0, &w);
            }
            0x200 => GX2SetDepthStencilControlReg,
            0x202 => GX2SetColorControlReg,
            0x205 => GX2SetPolygonControlReg,
            0x280 => GX2SetPointSizeReg,
            0x281 => GX2SetPointLimitsReg,
            0x282 => GX2SetLineWidthReg,
            0x351 => GX2SetAlphaToMaskReg,
            _ => return false,
        };
        self.apply(op, 0, &w)
    }
    /// Applies a packet. False if it does not belong to the state.
    pub fn apply(&mut self, op: Op, slot: u32, w: &[u32; 18]) -> bool {
        use Op::*;
        use dirty::*;
        let i = slot as usize;
        let d = &mut self.dirty;
        let surf = || Surf(w[..7].try_into().unwrap());
        let four = [w[0], w[1], w[2], w[3]];
        match op {
            GX2SetDefaultState => {
                // Assumption: bound resources stay.
                let new = Self::default();
                self.viewport = new.viewport;
                self.scissor = new.scissor;
                self.depth_control = new.depth_control;
                self.stencil = new.stencil;
                self.blend = new.blend;
                self.blend_color = new.blend_color;
                self.alpha_test = new.alpha_test;
                self.alpha_to_mask = new.alpha_to_mask;
                self.color_control = new.color_control;
                self.target_mask = new.target_mask;
                self.polygon = new.polygon;
                self.polygon_offset = new.polygon_offset;
                self.clip = new.clip;
                self.restart = new.restart;
                self.point_limits = new.point_limits;
                self.point_size = new.point_size;
                self.line_width = new.line_width;
                self.sample_mask = new.sample_mask;
                self.stream_out = new.stream_out;
                self.dirty = ALL;
            }
            GX2SetColorBuffer => replace(&mut self.color[i & 7], surf(), d, TARGETS),
            GX2SetDepthBuffer => replace(&mut self.depth, surf(), d, TARGETS),
            GX2SetViewport => {
                let v = std::array::from_fn(|i| f32::from_bits(w[i]));
                replace(&mut self.viewport, v, d, DYNAMIC);
            }
            GX2SetScissor => {
                let v = [w[0] & 0xffff, w[0] >> 16, w[1] & 0xffff, w[1] >> 16];
                replace(&mut self.scissor, v, d, DYNAMIC);
            }
            GX2SetVertexShader => replace(&mut self.vertex_shader, w[0], d, PROGRAM),
            GX2SetPixelShader => replace(&mut self.pixel_shader, w[0], d, PROGRAM),
            GX2SetGeometryShader => replace(&mut self.geometry_shader, w[0], d, PROGRAM),
            GX2SetFetchShader => {
                let v = [w[0], w[1], w[2], w[3], w[4]];
                replace(&mut self.fetch, v, d, PROGRAM | VERTICES);
            }
            GX2SetAttribBuffer => {
                let v = [w[0], w[1], w[2]];
                replace(&mut self.attributes[i & 15], v, d, VERTICES);
            }
            GX2SetVertexTexture => {
                replace(&mut self.textures[0][i % UNITS], surf(), d, TEXTURES);
            }
            GX2SetPixelTexture => {
                replace(&mut self.textures[1][i % UNITS], surf(), d, TEXTURES);
            }
            GX2SetGeometryTexture => self.textures[2][i % UNITS] = surf(),
            GX2SetVertexSampler => {
                let v = [w[0], w[1], w[2]];
                replace(&mut self.samplers[0][i % UNITS], v, d, TEXTURES);
            }
            GX2SetPixelSampler => {
                let v = [w[0], w[1], w[2]];
                replace(&mut self.samplers[1][i % UNITS], v, d, TEXTURES);
            }
            GX2SetGeometrySampler => self.samplers[2][i % UNITS] = [w[0], w[1], w[2]],
            GX2SetVertexSamplerBorderColor => {
                replace(&mut self.borders[0][i % UNITS], four, d, TEXTURES);
            }
            GX2SetPixelSamplerBorderColor => {
                replace(&mut self.borders[1][i % UNITS], four, d, TEXTURES);
            }
            GX2SetGeometrySamplerBorderColor => self.borders[2][i % UNITS] = four,
            GX2SetVertexUniformBlock => {
                replace(&mut self.blocks[0][i & 15], [w[0], w[1]], d, BLOCKS);
            }
            GX2SetPixelUniformBlock => {
                replace(&mut self.blocks[1][i & 15], [w[0], w[1]], d, BLOCKS);
            }
            GX2SetGeometryUniformBlock => self.blocks[2][i & 15] = [w[0], w[1]],
            GX2SetDepthStencilControlReg => replace(&mut self.depth_control, w[0], d, PIPELINE),
            GX2SetBlendControlReg => replace(&mut self.blend[i & 7], w[0], d, PIPELINE),
            GX2SetBlendConstantColorReg => replace(&mut self.blend_color, four, d, DYNAMIC),
            GX2SetAlphaTestReg => {
                replace(&mut self.alpha_test, [w[0], w[1]], d, PROGRAM | DYNAMIC);
            }
            GX2SetAlphaToMaskReg => replace(&mut self.alpha_to_mask, w[0], d, PIPELINE),
            GX2SetColorControlReg => replace(&mut self.color_control, w[0], d, PIPELINE),
            GX2SetTargetChannelMasksReg => replace(&mut self.target_mask, w[0], d, PIPELINE),
            GX2SetPolygonControlReg => replace(&mut self.polygon, w[0], d, PIPELINE),
            GX2SetPolygonOffsetReg => {
                let v = [w[0], w[1], w[2], w[3], w[4]];
                replace(&mut self.polygon_offset, v, d, PIPELINE);
            }
            GX2SetStencilMaskReg => {
                replace(&mut self.stencil, [w[0], w[1]], d, PIPELINE | DYNAMIC);
            }
            GX2SetRasterizerClipControlEx => replace(&mut self.clip, w[0], d, PIPELINE | DYNAMIC),
            GX2SetPrimitiveRestartIndex => self.restart = w[0],
            GX2SetShaderModeEx => replace(&mut self.mode, w[0], d, PROGRAM),
            GX2SetSpecialState => {
                let bit = 1 << (w[0] & 31);
                let new = if w[1] != 0 {
                    self.special | bit
                } else {
                    self.special & !bit
                };
                replace(&mut self.special, new, d, DYNAMIC);
            }
            GX2SetPointLimitsReg => self.point_limits = w[0],
            GX2SetPointSizeReg => self.point_size = w[0],
            GX2SetLineWidthReg => self.line_width = w[0],
            GX2SetAAMaskReg => self.sample_mask = w[0],
            GX2SetStreamOutEnable => self.stream_out = w[0],
            GX2SetStreamOutBuffer => self.streams[i & 3] = [w[0], w[1], w[2]],
            // Only geometry programs, tessellation and stream output use these.
            GX2SetTessellation
            | GX2SetMinTessellationLevel
            | GX2SetMaxTessellationLevel
            | GX2SetGeometryShaderInputRingBuffer
            | GX2SetGeometryShaderOutputRingBuffer => {}
            _ => return false,
        }
        true
    }
    pub fn valid(&self) -> bool {
        self.registers.iter().all(|r| r.len() == 1024) && self.extent.iter().all(|&e| e <= 1024)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AT: u32 = 0x1100_0000;

    fn run(state: &mut State, m: &mut Memory, op: Op, r: &[u32], f: &[f64]) -> Packet {
        let mut cpu = Cpu::new();
        cpu.gpr[1] = AT + 0x8000;
        let mut call = Call::new([0; 8], &cpu);
        for (i, &v) in r.iter().enumerate() {
            match call.r.get_mut(i) {
                Some(out) => *out = v,
                None => m.set(AT + 0x8008 + (i as u32 - 8) * 4, v),
            }
        }
        let mut regs = Cpu::new();
        regs.gpr[1] = AT + 0x8000;
        for (i, &v) in f.iter().enumerate() {
            regs.fpr[i + 1][0] = v.to_bits();
        }
        call.cpu = &regs;
        let p = encode(op, &call, m).unwrap();
        assert_eq!(
            Packet::parse(p.head()),
            Some((p.op, p.slot, p.len)),
            "{op:?}"
        );
        assert!(state.apply(p.op, p.slot, &p.words), "{op:?}");
        p
    }

    #[test]
    fn calls_and_registers_set_the_same_state() {
        let mut m = Memory::new();
        let mut a = State::default();
        let mut b = State::default();
        // All 13 arguments, the last five from the stack.
        run(
            &mut a,
            &mut m,
            Op::GX2SetDepthStencilControl,
            &[1, 0, 4, 1, 1, 6, 1, 2, 3, 5, 4, 7, 6],
            &[],
        );
        let word = 0b0111 & !4 | 4 << 4 | 1 << 7 | 6 << 8 | 3 << 11 | 1 << 14 | 2 << 17;
        let word = word | 5 << 20 | 6 << 23 | 4 << 26 | 7 << 29;
        assert_eq!(a.depth_control, word);
        m.set(AT, word);
        run(&mut b, &mut m, Op::GX2SetDepthStencilControlReg, &[AT], &[]);
        assert_eq!(a.depth_control, b.depth_control);

        run(
            &mut a,
            &mut m,
            Op::GX2SetPolygonControl,
            &[1, 0, 1, 1, 1, 2, 1, 0, 1],
            &[],
        );
        assert_eq!(a.polygon, 2 | 4 | 8 | 1 << 5 | 2 << 8 | 1 << 11 | 1 << 13);
        run(
            &mut a,
            &mut m,
            Op::GX2SetBlendControl,
            &[3, 4, 5, 0, 1, 1, 0, 4],
            &[],
        );
        assert_eq!(a.blend[3], 4 | 5 << 8 | 1 << 16 | 4 << 21 | 1 << 29);
        run(
            &mut a,
            &mut m,
            Op::GX2SetColorControl,
            &[0xcc, 5, 0, 0],
            &[],
        );
        assert_eq!(a.color_control, 0xcc_0510);
        run(
            &mut a,
            &mut m,
            Op::GX2SetStencilMask,
            &[1, 2, 3, 4, 5, 6],
            &[],
        );
        assert_eq!(a.stencil, [0x02_0103, 0x05_0406]);
        run(
            &mut a,
            &mut m,
            Op::GX2SetPolygonOffset,
            &[],
            &[2., 3., 4., 5., 6.],
        );
        assert_eq!(a.polygon_offset.map(f32::from_bits), [48., 2., 80., 4., 6.]);
        run(
            &mut a,
            &mut m,
            Op::GX2SetViewport,
            &[],
            &[10., 20., 640., 480., 0., 1.],
        );
        for (i, v) in [320f32, 330., -240., 260., 0.5, 0.5]
            .into_iter()
            .enumerate()
        {
            m.set(AT + 4 * i as u32, v.to_bits());
        }
        run(&mut b, &mut m, Op::GX2SetViewportReg, &[AT], &[]);
        assert_eq!(a.viewport, b.viewport);
        run(&mut a, &mut m, Op::GX2SetScissor, &[8, 16, 100, 50], &[]);
        let mut cpu = Cpu::new();
        cpu.gpr[1] = AT + 0x8000;
        let call = Call::new([AT, 8, 16, 100, 50, 0, 0, 0], &cpu);
        assert!(init_register(Op::GX2InitScissorReg, &call, &mut m).unwrap());
        assert_eq!(
            [m.word(AT), m.word(AT + 4)],
            [1 << 31 | 16 << 16 | 8, 66 << 16 | 108]
        );
        run(&mut b, &mut m, Op::GX2SetScissorReg, &[AT], &[]);
        assert_eq!(a.scissor, [8, 16, 100, 50]);
        assert_eq!(a.scissor, b.scissor);
        assert_eq!(m.fault, None);
    }

    #[test]
    fn surfaces_keep_their_fields_and_views() {
        let mut m = Memory::new();
        let words = [
            5,
            8192,
            256,
            6,
            9,
            0x41a,
            0,
            1,
            0x1234,
            0x1400_0000,
            0x99,
            0x1500_0000,
            4,
            0x000d_0300,
            0x800,
            8192,
        ];
        for (i, v) in words.into_iter().enumerate() {
            m.set(AT + 4 * i as u32, v);
        }
        for (i, v) in [2, 3, 1, 4, 0x0201_0005].into_iter().enumerate() {
            m.set(AT + 0x74 + 4 * i as u32, v);
        }
        let mut state = State::default();
        run(&mut state, &mut m, Op::GX2SetPixelTexture, &[AT, 7], &[]);
        let s = state.textures[1][7];
        assert_eq!((s.width(), s.height(), s.depth()), (8192, 256, 6));
        assert_eq!((s.mips(), s.format(), s.dim(), s.tile()), (9, 0x41a, 5, 4));
        assert_eq!((s.pitch(), s.image(), s.aa()), (8192, 0x1400_0000, 0));
        assert_eq!((s.first_mip(), s.view_mips()), (2, 3));
        assert_eq!((s.first_slice(), s.view_slices()), (1, 4));
        assert_eq!(s.map(), [2, 1, 0, 5]);
        s.write(&mut m, AT + 0x200);
        for at in [0, 4, 8, 0xc, 0x10, 0x14, 0x24, 0x2c, 0x30, 0x34] {
            assert_eq!(m.word(AT + 0x200 + at), m.word(AT + at), "{at:x}");
        }
        // Another view and the plain format share the storage.
        m.set(AT + 0x14, 0x1a);
        m.set(AT + 0x74, 0);
        run(&mut state, &mut m, Op::GX2SetPixelTexture, &[AT, 8], &[]);
        assert_ne!(state.textures[1][8], s);
        assert_eq!(state.textures[1][8].storage(), s.storage());
        assert_eq!(s.storage().format(), 0x1a);
        // The state does not follow later changes of the structure.
        m.set(AT + 4, 16);
        assert_eq!(state.textures[1][8].width(), 8192);
        run(&mut state, &mut m, Op::GX2SetPixelTexture, &[0, 8], &[]);
        assert!(state.textures[1][8].none());
        m.set(AT + 4, 9000);
        assert!(Surf::texture(&m, AT).is_err());
    }

    #[test]
    fn only_changes_mark_the_state() {
        let mut m = Memory::new();
        let mut s = State::default();
        s.dirty = 0;
        run(&mut s, &mut m, Op::GX2SetTargetChannelMasks, &[15; 8], &[]);
        assert_eq!(s.dirty, 0);
        run(&mut s, &mut m, Op::GX2SetTargetChannelMasks, &[7], &[]);
        assert_eq!((s.dirty, s.target_mask), (dirty::PIPELINE, 7));
        s.dirty = 0;
        run(
            &mut s,
            &mut m,
            Op::GX2SetPixelUniformBlock,
            &[3, 256, AT],
            &[],
        );
        assert_eq!((s.dirty, s.blocks[1][3]), (dirty::BLOCKS, [256, AT]));
        s.set_registers(0, 6, &[0, 0, 0, 1, 0, 0, 0, 2]);
        assert_eq!((s.registers[0][7], s.extent), (2, [8, 0]));
        let copy: State = bincode::deserialize(&bincode::serialize(&s).unwrap()).unwrap();
        assert!(copy.valid() && copy.dirty == dirty::ALL);
        assert_eq!((copy.target_mask, copy.registers), (7, s.registers.clone()));
    }
}

#[test]
fn draws_from_buffers_start_at_an_index() {
    let mut m = Memory::new();
    let buffer = 0x1100_0000;
    for (i, v) in [0, 2, 300, 0x1200_0000].into_iter().enumerate() {
        m.set(buffer + 4 * i as u32, v);
    }
    // Mode, buffer, type, count, first index, first vertex and instances.
    for (kind, start) in [(0, 20), (4, 20), (1, 40), (9, 40)] {
        let call = [4, buffer, kind, 30, 10, 7, 1, 0];
        let (op, args) = plain_form(Op::GX2RDrawIndexed, call, &m).unwrap();
        assert_eq!(op, Op::GX2DrawIndexedEx);
        assert_eq!(args, [4, 30, kind, 0x1200_0000 + start, 7, 1, 0, 0]);
    }
}
