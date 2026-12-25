//! Conversion of vertices and indices to what the host reads.
//!
//! References: the public WUT headers `include/gx2/enum.h` (GX2AttribFormat with its flag
//! bits, GX2EndianSwapMode, GX2PrimitiveMode) and `include/gx2/shaders.h`
//! (GX2AttribStream), https://github.com/devkitPro/wut (v1.9.2). Formats and byte swaps of
//! vertex fetches: AMD R700-Family Instruction Set Architecture, 2009, chapter 5.
//!
//! Assumptions:
//! - The unit that reads vertices is little endian. The swap modes reverse the bytes of
//!   every 16 or 32 bits, the default those of each component. No swap leaves the bytes.
//! - The first component of a packed element has the lowest bits, like in textures.
//! - Selections for components: 0 to 3 are X to W, 4 is zero, 5 is one, 7 is not written
//!   and reads as zero.
//! - Unsigned and signed fractions divide by the largest value, integers stay integers.
//!   The flag for scaled values turns integers into floats.
//! - Flat values come from the first vertex like in Direct3D (PROVOKING_VTX_LAST of
//!   PA_SU_SC_MODE_CNTL is 0). That is vertex i for triangle i of a strip and i + 1 in a fan.
//! - Quad strips and strips keep the direction of the first triangle.
//! - A vertex that is only partly in its buffer keeps that part, the rest reads as zero. A
//!   title fetches four values where its buffer has three, up to the last vertex, and needs
//!   these three.
use serde::{Deserialize, Serialize};
use std::{borrow::Cow, ops::Range};

const INTEGER: u32 = 0x100;
const SIGNED: u32 = 0x200;
const DEGAMMA: u32 = 0x400;
const SCALED: u32 = 0x800;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    Int,
    Float,
}

/// Bits of each component from the lowest one on.
fn layout(base: u32) -> Option<(&'static [u8], Kind)> {
    Some(match base {
        0x00 => (&[8], Kind::Int),
        0x01 => (&[4, 4], Kind::Int),
        0x02 => (&[16], Kind::Int),
        0x03 => (&[16], Kind::Float),
        0x04 => (&[8, 8], Kind::Int),
        0x05 => (&[32], Kind::Int),
        0x06 => (&[32], Kind::Float),
        0x07 => (&[16, 16], Kind::Int),
        0x08 => (&[16, 16], Kind::Float),
        0x09 => (&[11, 11, 10], Kind::Float),
        0x0a => (&[8, 8, 8, 8], Kind::Int),
        0x0b => (&[10, 10, 10, 2], Kind::Int),
        0x0c => (&[32, 32], Kind::Int),
        0x0d => (&[32, 32], Kind::Float),
        0x0e => (&[16, 16, 16, 16], Kind::Int),
        0x0f => (&[16, 16, 16, 16], Kind::Float),
        0x10 => (&[32, 32, 32], Kind::Int),
        0x11 => (&[32, 32, 32], Kind::Float),
        0x12 => (&[32, 32, 32, 32], Kind::Int),
        0x13 => (&[32, 32, 32, 32], Kind::Float),
        _ => return None,
    })
}

/// What a shader gets from an attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Number {
    Float,
    Uint,
    Sint,
}

/// The format in the converted buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) enum Host {
    Unorm8x4,
    Snorm8x4,
    Uint8x4,
    Sint8x4,
    Unorm8x2,
    Snorm8x2,
    Uint8x2,
    Sint8x2,
    Unorm16x2,
    Snorm16x2,
    Uint16x2,
    Sint16x2,
    Float16x2,
    Unorm16x4,
    Snorm16x4,
    Uint16x4,
    Sint16x4,
    Float16x4,
    /// Components of 32 bits.
    Float(u8),
    Uint(u8),
    Sint(u8),
    Unorm10x3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Move {
    Bytes,
    Swap2,
    Swap4,
    /// Unpacks each component to 32 bits and selects.
    Unpack,
}

/// One attribute in a buffer and its place in the converted vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Element {
    format: u32,
    endian: u32,
    mask: u32,
    /// Offset in the vertex of the program.
    pub from: u32,
    /// Offset in the converted one, a multiple of 4.
    pub to: u32,
    /// Bytes of the program.
    pub size: u32,
    pub host: Host,
    pub number: Number,
    kind: Move,
}

impl Element {
    pub fn new(format: u32, endian: u32, mask: u32, from: u32, to: u32) -> Result<Self, String> {
        use Host as H;
        let unknown = || format!("unsupported attribute format {format:x}");
        let (bits, kind) = layout(format & 0xff).ok_or_else(unknown)?;
        let flags = format & !0xff;
        if flags & !(INTEGER | SIGNED | SCALED) != 0
            || flags & DEGAMMA != 0
            || kind == Kind::Float && flags & (INTEGER | SIGNED) != 0
        {
            return Err(unknown());
        }
        if endian > 3 {
            return Err(format!("unsupported endian swap {endian}"));
        }
        let size = bits.iter().map(|&b| u32::from(b)).sum::<u32>() / 8;
        let count = bits.len();
        let usual = (0..4).fold(0, |m, i| {
            let select = if i < count {
                i as u32
            } else {
                4 + u32::from(i == 3)
            };
            m << 8 | select
        });
        for i in 0..4 {
            if matches!(mask >> (8 * i) & 255, 6 | 8..) {
                return Err(format!("unsupported component selection {mask:08x}"));
            }
        }
        let signed = flags & SIGNED != 0;
        let integer = flags & INTEGER != 0;
        let number = match (integer, signed) {
            (false, _) => Number::Float,
            (true, false) => Number::Uint,
            (true, true) => Number::Sint,
        };
        let one = |unorm: H, snorm: H, uint: H, sint: H| match (integer, signed) {
            (false, false) => unorm,
            (false, true) => snorm,
            (true, false) => uint,
            (true, true) => sint,
        };
        let direct = match format & 0xff {
            _ if flags & SCALED != 0 && kind == Kind::Int => None,
            0x04 => Some(one(H::Unorm8x2, H::Snorm8x2, H::Uint8x2, H::Sint8x2)),
            0x0a => Some(one(H::Unorm8x4, H::Snorm8x4, H::Uint8x4, H::Sint8x4)),
            0x07 => Some(one(H::Unorm16x2, H::Snorm16x2, H::Uint16x2, H::Sint16x2)),
            0x0e => Some(one(H::Unorm16x4, H::Snorm16x4, H::Uint16x4, H::Sint16x4)),
            0x08 => Some(H::Float16x2),
            0x0f => Some(H::Float16x4),
            0x06 | 0x0d | 0x11 | 0x13 => Some(H::Float(count as u8)),
            0x05 | 0x0c | 0x10 | 0x12 if integer => Some(if signed {
                H::Sint(count as u8)
            } else {
                H::Uint(count as u8)
            }),
            0x0b if !signed && !integer => Some(H::Unorm10x3),
            _ => None,
        }
        .filter(|_| mask == usual);
        let unit = match endian {
            0 => 1,
            1 => 2,
            2 => 4,
            _ => (u32::from(bits[0]) / 8).max(1),
        };
        let packed = matches!(format & 0xff, 0x09 | 0x0b);
        let unit = if packed && endian == 3 { 4 } else { unit };
        let (host, kind) = match direct {
            Some(host) => (
                host,
                match unit {
                    1 => Move::Bytes,
                    2 => Move::Swap2,
                    _ if size % 4 != 0 => Move::Unpack,
                    _ => Move::Swap4,
                },
            ),
            None => (H::Float(4), Move::Unpack),
        };
        let host = if kind == Move::Unpack {
            match number {
                Number::Float => H::Float(4),
                Number::Uint => H::Uint(4),
                Number::Sint => H::Sint(4),
            }
        } else {
            host
        };
        Ok(Self {
            format,
            endian: unit,
            mask,
            from,
            to,
            size,
            host,
            number,
            kind,
        })
    }
    /// Bytes in the converted vertex, a multiple of 4.
    pub fn bytes(&self) -> u32 {
        if self.kind == Move::Unpack {
            16
        } else {
            self.size.next_multiple_of(4)
        }
    }
    /// All components with 32 bits.
    pub fn unpack(&self, from: &[u8]) -> [u32; 4] {
        let mut raw = [0u8; 16];
        let raw = &mut raw[..from.len()];
        raw.copy_from_slice(from);
        for unit in raw.chunks_exact_mut(self.endian as usize) {
            unit.reverse();
        }
        let mut all = 0u128;
        for (i, &b) in raw.iter().enumerate() {
            all |= u128::from(b) << (8 * i);
        }
        let (bits, kind) = layout(self.format & 0xff).unwrap_or((&[], Kind::Int));
        let one = match self.number {
            Number::Float => 1f32.to_bits(),
            _ => 1,
        };
        let mut parts = [0; 4];
        let mut at = 0;
        for (part, &bits) in parts.iter_mut().zip(bits) {
            let raw = (all >> at) as u32 & (u32::MAX >> (32 - u32::from(bits)));
            at += u32::from(bits);
            *part = match (kind, bits) {
                (Kind::Float, 32) => raw,
                (Kind::Float, 16) => half(raw >> 15, raw >> 10 & 31, raw & 0x3ff, 10),
                (Kind::Float, bits) => {
                    let mantissa = u32::from(bits) - 5;
                    half(0, raw >> mantissa, raw & ((1 << mantissa) - 1), mantissa)
                }
                (Kind::Int, _) => self.integer(raw, u32::from(bits)),
            };
        }
        std::array::from_fn(|i| match self.mask >> (24 - 8 * i) & 7 {
            s @ 0..=3 => parts[s as usize],
            5 => one,
            _ => 0,
        })
    }
    /// Unpacks this element of many vertices, whose places in the data come with the outputs.
    pub fn unpack_all<'a>(
        &self,
        data: &[u8],
        all: impl Iterator<Item = (usize, &'a mut [u32; 4])>,
    ) {
        let (from, len) = (self.from as usize, self.size as usize);
        let whole = |(bits, kind): (&[u8], Kind)| {
            kind == Kind::Float && self.endian == 4 && bits.iter().all(|b| *b == 32)
        };
        if !layout(self.format & 0xff).is_some_and(whole) {
            return all.for_each(|(at, out)| *out = self.unpack(&data[at + from..][..len]));
        }
        // The usual numbers only have to change places.
        let places: [usize; 4] = std::array::from_fn(|i| (self.mask >> (24 - 8 * i) & 7) as usize);
        for (at, out) in all {
            let mut parts = [0, 0, 0, 0, 0, 1f32.to_bits(), 0, 0];
            for (part, b) in parts
                .iter_mut()
                .zip(data[at + from..][..len].chunks_exact(4))
            {
                *part = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
            }
            *out = places.map(|i| parts[i]);
        }
    }
    fn integer(&self, raw: u32, bits: u32) -> u32 {
        let signed = ((raw << (32 - bits)) as i32) >> (32 - bits);
        let negative = self.format & SIGNED != 0;
        if self.format & INTEGER != 0 {
            return if negative { signed as u32 } else { raw };
        }
        let scaled = self.format & SCALED != 0;
        let value = match (negative, scaled) {
            (true, true) => signed as f32,
            (false, true) => raw as f32,
            (true, false) => {
                let most = ((1i64 << (bits - 1)) - 1) as f64;
                (f64::from(signed) / most).max(-1.) as f32
            }
            (false, false) => (f64::from(raw) / f64::from(u32::MAX >> (32 - bits))) as f32,
        };
        value.to_bits()
    }
}

/// A float with 5 bits of exponent as a single.
fn half(sign: u32, exponent: u32, mantissa: u32, bits: u32) -> u32 {
    let scale = 2f32.powi(-(bits as i32));
    let value = match exponent {
        0 => mantissa as f32 * scale * 2f32.powi(-14),
        31 if mantissa == 0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1. + mantissa as f32 * scale) * 2f32.powi(e as i32 - 15),
    };
    value.to_bits() | sign << 31
}

/// Converts `count` vertices behind each other. `data` starts at the first one and ends
/// behind the last element of the last one. Each is repeated `repeat` times.
pub(super) fn convert(
    elements: &[Element],
    data: &[u8],
    stride: usize,
    count: usize,
    repeat: usize,
    out: &mut [u8],
) {
    let size: usize = elements.iter().map(|e| e.bytes() as usize).sum();
    for e in elements {
        let (from, to, len) = (e.from as usize, e.to as usize, e.size as usize);
        // The common sizes get loops of their own.
        macro_rules! each {
            (|$a:ident, $b:ident| $body:expr) => {
                for i in 0..count {
                    let $a = &data[i * stride + from..][..len];
                    let $b = &mut out[i * size + to..][..len];
                    $body
                }
            };
        }
        match (e.kind, len) {
            (Move::Swap4, 4) => each!(|a, b| swap4::<4>(a, b)),
            (Move::Swap4, 8) => each!(|a, b| swap4::<8>(a, b)),
            (Move::Swap4, 12) => each!(|a, b| swap4::<12>(a, b)),
            (Move::Swap4, _) => each!(|a, b| swap4::<16>(a, b)),
            (Move::Swap2, 4) => each!(|a, b| swap2::<4>(a, b)),
            (Move::Swap2, 8) => each!(|a, b| swap2::<8>(a, b)),
            (Move::Swap2, _) => each!(|a, b| {
                b.copy_from_slice(a);
                b.chunks_exact_mut(2).for_each(|c| c.reverse());
            }),
            (Move::Bytes, 4) => each!(|a, b| b[..4].copy_from_slice(&a[..4])),
            (Move::Bytes, _) => each!(|a, b| b.copy_from_slice(a)),
            (Move::Unpack, _) => {
                for i in 0..count {
                    let v = e.unpack(&data[i * stride + from..][..len]);
                    for (o, v) in out[i * size + to..][..16].chunks_exact_mut(4).zip(v) {
                        o.copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
    }
    if repeat > 1 {
        for i in (0..count * repeat).rev() {
            let from = i / repeat * size;
            out.copy_within(from..from + size, i * size);
        }
    }
}
fn swap4<const N: usize>(a: &[u8], b: &mut [u8]) {
    let (a, b): (&[u8; N], &mut [u8]) = (a.try_into().unwrap(), &mut b[..N]);
    for (a, b) in a.chunks_exact(4).zip(b.chunks_exact_mut(4)) {
        let v = u32::from_be_bytes(a.try_into().unwrap());
        b.copy_from_slice(&v.to_le_bytes());
    }
}
fn swap2<const N: usize>(a: &[u8], b: &mut [u8]) {
    let (a, b): (&[u8; N], &mut [u8]) = (a.try_into().unwrap(), &mut b[..N]);
    for (a, b) in a.chunks_exact(2).zip(b.chunks_exact_mut(2)) {
        b.copy_from_slice(&[a[1], a[0]]);
    }
}

/// The part of a buffer with `count` vertices from number `begin` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Window {
    /// Vertices that have something in the buffer.
    pub count: u32,
    /// Bytes that these need, and how many of them the buffer has.
    pub need: u32,
    pub have: u32,
}
/// `extent` is the end of the last attribute in a vertex. An attribute can be larger than
/// what a title stores of it, so the last vertex may reach over the end of the buffer.
/// Only what is behind the end is zero then, not the whole vertex.
pub(super) fn window(size: u32, stride: u32, extent: u32, begin: u32, count: u32) -> Window {
    let count = match stride {
        0 if size == 0 => 0,
        0 => count,
        _ => size.div_ceil(stride).saturating_sub(begin).min(count),
    };
    if count == 0 {
        return Window {
            count,
            need: 0,
            have: 0,
        };
    }
    let need = (count - 1).saturating_mul(stride).saturating_add(extent);
    let left = size - begin.wrapping_mul(stride);
    Window {
        count,
        need,
        have: if left < need { left & !3 } else { need },
    }
}
/// The bytes of a window with zeros behind the end of the buffer.
pub(super) fn padded(data: &[u8], need: u32) -> Cow<'_, [u8]> {
    if data.len() >= need as usize {
        return data.into();
    }
    let mut all = data.to_vec();
    all.resize(need as usize, 0);
    all.into()
}

/// Basic form of the primitives of a mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) enum Shape {
    Points,
    Lines,
    Triangles,
}
pub(super) fn shape(mode: u32) -> Option<Shape> {
    Some(match mode {
        1 => Shape::Points,
        2 | 3 | 18 => Shape::Lines,
        4 | 5 | 6 | 17 | 19 | 20 => Shape::Triangles,
        _ => return None,
    })
}
/// Whether the vertices of a mode need no list of indices.
pub(super) fn plain(mode: u32) -> bool {
    matches!(mode, 1 | 2 | 4 | 17)
}

/// Bytes of an index by its kind in the packet.
pub(super) fn index_bytes(kind: u32) -> usize {
    if kind & 1 == 0 { 2 } else { 4 }
}

/// Reads indices, in the kind of the packet: bit 0 is 32 bits, bit 1 is big endian.
pub(super) fn read_indices(kind: u32, data: &[u8]) -> Vec<u32> {
    let short = data.chunks_exact(2).map(|b| [b[0], b[1]]);
    let long = data.chunks_exact(4).map(|b| [b[0], b[1], b[2], b[3]]);
    match kind {
        0 => short.map(|b| u16::from_le_bytes(b).into()).collect(),
        1 => long.map(u32::from_le_bytes).collect(),
        2 => short.map(|b| u16::from_be_bytes(b).into()).collect(),
        _ => long.map(u32::from_be_bytes).collect(),
    }
}

/// Turns the vertices of a mode into a list of points, lines or triangles. A restart
/// index begins the next primitive. Also returns the smallest and the largest index.
pub(super) fn expand(mode: u32, ids: &[u32], restart: Option<u32>) -> (Vec<u32>, Range<u32>) {
    let mut out = Vec::with_capacity(ids.len() * if plain(mode) { 1 } else { 3 });
    let mut part = |v: &[u32]| match mode {
        1 => out.extend(v),
        2 => out.extend(&v[..v.len() & !1]),
        4 | 17 => out.extend(&v[..v.len() / 3 * 3]),
        3 => v.windows(2).for_each(|w| out.extend(w)),
        18 => {
            v.windows(2).for_each(|w| out.extend(w));
            if v.len() > 2 {
                out.extend([v[v.len() - 1], v[0]]);
            }
        }
        5 => v
            .windows(2)
            .skip(1)
            .for_each(|w| out.extend([w[0], w[1], v[0]])),
        6 => v.windows(3).enumerate().for_each(|(i, w)| {
            out.extend(if i & 1 == 0 {
                [w[0], w[1], w[2]]
            } else {
                [w[0], w[2], w[1]]
            })
        }),
        19 => v
            .chunks_exact(4)
            .for_each(|q| out.extend([q[0], q[1], q[2], q[0], q[2], q[3]])),
        20 => v
            .windows(4)
            .step_by(2)
            .for_each(|q| out.extend([q[0], q[1], q[3], q[0], q[3], q[2]])),
        _ => {}
    };
    match restart {
        Some(restart) if ids.contains(&restart) => {
            ids.split(|&i| i == restart).for_each(&mut part);
        }
        _ => part(ids),
    }
    let mut range = u32::MAX..0;
    for &i in &out {
        range.start = range.start.min(i);
        range.end = range.end.max(i);
    }
    (out, range)
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn sel(x: u32, y: u32, z: u32, w: u32) -> u32 {
        x << 24 | y << 16 | z << 8 | w
    }

    fn floats(format: u32, endian: u32, mask: u32, data: &[u8]) -> [f32; 4] {
        let e = Element::new(format, endian, mask, 0, 0).unwrap();
        e.unpack(data).map(f32::from_bits)
    }

    #[test]
    fn unpacks_every_shape() {
        let all = sel(0, 1, 2, 3);
        assert_eq!(
            floats(0x806, 3, sel(0, 4, 4, 5), &1.5f32.to_be_bytes()),
            [1.5, 0., 0., 1.]
        );
        assert_eq!(
            floats(0x806, 0, sel(0, 4, 4, 5), &1.5f32.to_le_bytes())[0],
            1.5
        );
        assert_eq!(floats(0x0a, 3, all, &[0, 255, 51, 255]), [0., 1., 0.2, 1.]);
        assert_eq!(
            floats(0x20a, 3, all, &[0x81, 0x80, 127, 0]),
            [-1., -1., 1., 0.]
        );
        assert_eq!(floats(0x0a, 2, all, &[0, 255, 51, 255])[0], 1.);
        assert_eq!(floats(0xa0a, 3, all, &[0xff, 2, 3, 4]), [-1., 2., 3., 4.]);
        assert_eq!(
            floats(0x08, 3, sel(0, 1, 4, 5), &[0x3c, 0, 0xc0, 0]),
            [1., -2., 0., 1.]
        );
        assert_eq!(floats(0x01, 3, sel(1, 0, 7, 5), &[0xf0]), [1., 0., 0., 1.]);
        let packed = 511u32 | (0x201 << 10) | (3 << 30);
        let v = floats(0x20b, 3, all, &packed.to_be_bytes());
        assert_eq!(v, [1., -1., 0., -1.]);
        // 1.0 in 11, 2.0 in 11 and 0.5 in 10 bits.
        let packed = 15u32 << 6 | (16 << 6) << 11 | (14 << 5) << 22;
        assert_eq!(
            floats(0x809, 3, sel(0, 1, 2, 5), &packed.to_be_bytes()),
            [1., 2., 0.5, 1.]
        );
        let e = Element::new(0x302, 3, sel(0, 4, 4, 5), 0, 0).unwrap();
        assert_eq!(
            (e.number, e.unpack(&[0xff, 0xfe])),
            (Number::Sint, [-2i32 as u32, 0, 0, 1])
        );
        assert!(Element::new(0x14, 3, all, 0, 0).is_err());
        assert!(Element::new(0x106, 3, all, 0, 0).is_err());
        assert!(Element::new(0x0a, 3, sel(0, 1, 2, 6), 0, 0).is_err());
    }

    #[test]
    fn unpacks_many_vertices_like_one() {
        let data: Vec<u8> = (0..96u32).map(|i| (i * 37 % 251) as u8).collect();
        for (format, size) in [(0x806, 4), (0x811, 12), (0x813, 16), (0x0a, 4), (0x10a, 4)] {
            for mask in [sel(0, 1, 2, 3), sel(2, 4, 5, 0)] {
                for endian in [0, 3] {
                    let e = Element::new(format, endian, mask, 8, 0).unwrap();
                    let places = [48, 0, 24, 24];
                    let mut out = [[7; 4]; 4];
                    e.unpack_all(&data, places.into_iter().zip(&mut out));
                    let one = places.map(|at| e.unpack(&data[at + 8..][..size]));
                    assert_eq!(out, one, "{format:x} {mask:x} {endian}");
                }
            }
        }
    }

    #[test]
    fn converts_interleaved_vertices() {
        let e = [
            Element::new(0x811, 3, sel(0, 1, 2, 5), 0, 0).unwrap(),
            Element::new(0x0a, 3, sel(0, 1, 2, 3), 12, 12).unwrap(),
            Element::new(0x08, 3, sel(0, 1, 4, 5), 16, 16).unwrap(),
        ];
        assert_eq!(e.map(|e| e.bytes()), [12, 4, 4]);
        assert_eq!(
            e.map(|e| e.host),
            [Host::Float(3), Host::Unorm8x4, Host::Float16x2]
        );
        let mut data = vec![];
        for i in 0..3u8 {
            for v in 0..3u8 {
                data.extend(f32::from(i * 3 + v).to_be_bytes());
            }
            data.extend([i, 2, 3, 4, 0x3c, i, 0x40, 0]);
            data.extend([0xee; 4]);
        }
        let mut out = vec![0; 20 * 6];
        convert(&e, &data[..68], 24, 3, 2, &mut out);
        for i in 0..6 {
            let v = &out[i * 20..][..20];
            let n = i as u8 / 2;
            assert_eq!(v[8..12], f32::from(n * 3 + 2).to_le_bytes());
            assert_eq!(v[12..], [n, 2, 3, 4, n, 0x3c, 0, 0x40]);
        }
    }

    #[test]
    fn keeps_the_part_of_a_vertex_in_the_buffer() {
        let get = |size, stride, extent, begin, count| {
            let w = window(size, stride, extent, begin, count);
            [w.count, w.need, w.have]
        };
        assert_eq!(get(64, 16, 16, 0, 4), [4, 64, 64]);
        // Four values of which the buffer has three.
        assert_eq!(get(48, 12, 16, 0, 4), [4, 52, 48]);
        assert_eq!(get(48, 12, 16, 0, 3), [3, 40, 40]);
        assert_eq!(get(48, 12, 16, 3, 9), [1, 16, 12]);
        assert_eq!(get(48, 12, 16, 4, 1), [0, 0, 0]);
        assert_eq!(get(50, 12, 16, 4, 1), [1, 16, 0]);
        // Without a stride all vertices are the same.
        assert_eq!(get(12, 0, 16, 7, 3), [3, 16, 12]);
        assert_eq!(get(0, 0, 16, 0, 3), [0, 0, 0]);
        assert_eq!(get(u32::MAX, 1, 16, u32::MAX, 5), [0, 0, 0]);
        assert_eq!(*padded(&[1, 2], 4), [1, 2, 0, 0]);
        assert_eq!(*padded(&[1, 2], 2), [1, 2]);
    }

    #[test]
    fn expands_primitives() {
        let ids: Vec<u32> = (10..16).collect();
        let run = |mode| expand(mode, &ids, None).0;
        assert_eq!(run(4), [10, 11, 12, 13, 14, 15]);
        assert_eq!(run(5)[..6], [11, 12, 10, 12, 13, 10]);
        assert_eq!(run(6)[..6], [10, 11, 12, 11, 13, 12]);
        assert_eq!(run(19), [10, 11, 12, 10, 12, 13]);
        assert_eq!(
            run(20)[..12],
            [10, 11, 13, 10, 13, 12, 12, 13, 15, 12, 15, 14]
        );
        assert_eq!(run(3)[..4], [10, 11, 11, 12]);
        assert_eq!(run(18)[8..], [14, 15, 15, 10]);
        let data = [0, 1, 0, 2, 0, 3, 0xff, 0xff, 0, 7, 0, 8, 0, 9, 0, 10];
        let ids = read_indices(2, &data);
        let (list, range) = expand(6, &ids, Some(0xffff));
        assert_eq!(list, [1, 2, 3, 7, 8, 9, 8, 10, 9]);
        assert_eq!(range, 1..10);
        assert_eq!(read_indices(0, &[1, 2]), [0x201]);
        assert_eq!(read_indices(1, &[1, 2, 0, 0]), [0x201]);
        assert_eq!(read_indices(3, &[0, 0, 1, 2]), [0x102]);
        assert_eq!(expand(4, &[], None).1, u32::MAX..0);
    }
}
