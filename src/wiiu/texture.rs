//! Unpacking of GX2 texture levels to RGBA8: UNORM RGBA8 and the
//! compressed BC1, BC2 and BC3 layouts.
//!
//! The element order of the tiled surface comes from `tiles::load`, which
//! returns the elements (texels, or 4x4 blocks for the compressed formats)
//! of one level and slice row by row. Format values are the public
//! `GX2SurfaceFormat` entries of `include/gx2/enum.h`
//! (https://github.com/devkitPro/wut, v1.9.2, December 2026):
//! `UNORM_R8_G8_B8_A8` 0x1a and `SRGB_R8_G8_B8_A8` 0x41a, `BC1` 0x31 / 0x431,
//! `BC2` 0x32 / 0x432, `BC3` 0x33 / 0x433.
//!
//! The BC block bytes are read as the public DXT layout describes them
//! (Direct3D DXT1 to DXT5): 16-bit color endpoints and the BC3 alpha
//! indices little-endian inside the block, DXT1 indices and BC2 alpha
//! nibbles with the first texel in the lowest bits. Whether the guest stores
//! blocks word-swapped is not known; if it does, the endpoint and index
//! reads flip. Other assumptions: RGB565 expands by bit replication, BC1
//! interpolation divides by 3 with nearest rounding, BC2 and BC3 color
//! blocks always use the four-color mode, BC3 alpha divides by 7 or 5 with
//! nearest rounding, and an sRGB format unpacks to its same 8-bit bytes.
//!
//! The size returned is the logical mip size: the header's level-0 width
//! and height shifted down by the level, the rule surface.rs uses. The 4x4
//! blocks of a compressed picture cover at least that many texels, so the
//! blocks past the logical edge are dropped (a 3x2 texture decodes to 3x2,
//! a 1x1 mip to one texel). The decoded allocation is computed with checked
//! multiplication and bounded before it is made.
//!
//! Two packed color formats are read and written as well, one big-endian
//! 32-bit word per pixel: `UNORM_R10_G10_B10_A2` (0x19) keeps the red
//! channel in the high bits (31..22), then green 21..12, blue 11..2 and the
//! two-bit alpha in 1..0; `UNORM_A2_B10_G10_R10` (0x1b) has alpha in 31..30
//! and blue, green, red in the ten-bit fields below it. Ten-bit channels
//! convert to and from eight bits with nearest rounding; the alpha steps
//! 0, 85, 170, 255. `store_rgba` writes a logical, tightly packed RGBA8
//! picture into the tiled first level through the surface's own element
//! addresses.
//!
//! Small inputs unpack as well: `UNORM_R8` (0x01) and `UNORM_R8_G8` (0x07)
//! put their values in red (and green) with blue zero and alpha one,
//! `UNORM_R5_G6_B5` (0x08) expands by bit replication, `BC4` (0x34) is a red
//! ramp and `BC5` (0x35) a red and a green ramp, both with blue zero and
//! alpha one.
//!
//! # Description
//!
//! `Description` is the interface for the renderer. It covers all entries of
//! `GX2SurfaceFormat` but the two-plane NV12, in both directions. The result is in a
//! format of wgpu.
//!
//! Component order: the R700 instruction set guide states that memory is little
//! endian, and texture headers of owner media leave the byte swap of the register
//! guide off. So elements are little endian, and the first component in the GX2 name
//! has the lowest bits. The register guide names the same formats from the highest
//! bits on (COLOR_2_10_10_10 is R10_G10_B10_A2). The one 16-bit texture found on
//! owner media, R5_G6_B5, agrees with that. The rest is not measured. In
//! particular it is assumed that the names of A1_B5_G5_R5 and A2_B10_G10_R10 tell
//! which component a shader gets as red.
//!
//! Formats without a direct match in wgpu expand like this. No other swizzle than the
//! one of the texture is needed, the components stay in their places:
//! - R4_G4 to Rg8Unorm. R5_G6_B5, R5_G5_B5_A1, R4_G4_B4_A4 and A1_B5_G5_R5 to
//!   Rgba8Unorm. R5_G6_B5 gets alpha 1.
//! - A2_B10_G10_R10 to Rgb10a2 with exchanged fields. Signed R10_G10_B10_A2 to
//!   Rgba16Float and Rgba16Sint.
//! - Depth surfaces: D16 is Depth16Unorm. The 24-bit formats, which are UNORM in the
//!   register guide in spite of the name FLOAT_D24_S8, and X8_X24 become
//!   Depth32FloatStencil8. Their data is one f32 for each texel, the stencil has its
//!   own functions. As textures they become R32Float.
//! - X24_G8 and G8_X24 to Rg8Uint with the stencil in green and zero in red.
//! - BC formats stay compressed, see `Description::decompressed` for the others.
//!
//! `rgba`, `store_rgba` and `tiles::clear_depth` are older. They take the 10-bit and
//! depth formats as big endian, which contradicts the above.
#![allow(dead_code)]
use super::{
    Memory,
    tiles::{self, Image},
};
use std::ops::Range;

/// `GX2SurfaceFormat` entries this module unpacks.
const FORMAT_R8: u32 = 0x01;
const FORMAT_R8G8: u32 = 0x07;
const FORMAT_R5G6B5: u32 = 0x08;
const FORMAT_R10G10B10A2: u32 = 0x19;
const FORMAT_RGBA8: u32 = 0x1a;
const FORMAT_A2B10G10R10: u32 = 0x1b;
const FORMAT_SRGB_RGBA8: u32 = 0x41a;
const FORMAT_BC1: u32 = 0x31;
const FORMAT_SRGB_BC1: u32 = 0x431;
const FORMAT_BC2: u32 = 0x32;
const FORMAT_SRGB_BC2: u32 = 0x432;
const FORMAT_BC3: u32 = 0x33;
const FORMAT_SRGB_BC3: u32 = 0x433;
const FORMAT_BC4: u32 = 0x34;
const FORMAT_BC5: u32 = 0x35;

/// Largest decoded RGBA8 allocation accepted: a validated 8192x8192 header
/// asks for exactly this much, so an unchecked size cannot run away.
const MAX_DECODED: usize = 256 << 20;

/// Unpack one level and slice of the texture at `addr` to row-major RGBA8:
/// the width and height in pixels and the bytes.
pub(super) fn rgba(
    m: &mut super::Memory,
    addr: u32,
    level: u32,
    slice: u32,
) -> Result<(usize, usize, Vec<u8>), String> {
    let linear = super::tiles::load(m, addr, level, slice)?;
    let format = m.word(addr + 0x14);
    let (block, kind) = match format {
        // Already four 8-bit components in the element order of the level.
        FORMAT_RGBA8 | FORMAT_SRGB_RGBA8 => {
            return Ok((linear.width, linear.height, linear.data));
        }
        FORMAT_R10G10B10A2 | FORMAT_A2B10G10R10 => {
            let (width, height) = (linear.width, linear.height);
            let mut out = vec![0u8; width * height * 4];
            for (i, px) in out.chunks_exact_mut(4).enumerate() {
                let at = i * 4;
                let word = u32::from_be_bytes([
                    linear.data[at],
                    linear.data[at + 1],
                    linear.data[at + 2],
                    linear.data[at + 3],
                ]);
                let (r, g, b, a) = if format == FORMAT_R10G10B10A2 {
                    (word >> 22, word >> 12 & 0x3ff, word >> 2 & 0x3ff, word & 3)
                } else {
                    (
                        word & 0x3ff,
                        word >> 10 & 0x3ff,
                        word >> 20 & 0x3ff,
                        word >> 30,
                    )
                };
                px.copy_from_slice(&[ten(r), ten(g), ten(b), two(a)]);
            }
            return Ok((width, height, out));
        }
        // R8, R8G8 and R5G6B5 hold one pixel per element.
        FORMAT_R8 | FORMAT_R8G8 | FORMAT_R5G6B5 => {
            let (width, height) = (linear.width, linear.height);
            let bytes = if format == FORMAT_R8 { 1 } else { 2 };
            let mut out = vec![0u8; width * height * 4];
            for (i, px) in out.chunks_exact_mut(4).enumerate() {
                let at = i * bytes;
                px.copy_from_slice(&small(format, &linear.data[at..at + bytes]));
            }
            return Ok((width, height, out));
        }
        FORMAT_BC1 | FORMAT_SRGB_BC1 => (8, Block::Bc1),
        FORMAT_BC2 | FORMAT_SRGB_BC2 => (16, Block::Bc2),
        FORMAT_BC3 | FORMAT_SRGB_BC3 => (16, Block::Bc3),
        FORMAT_BC4 => (8, Block::Bc4),
        FORMAT_BC5 => (16, Block::Bc5),
        _ => return Err(format!("unsupported texture format {format:x}")),
    };
    // The logical mip size: the header's level-0 width and height shifted
    // down, as surface.rs computes it. A compressed picture covers whole 4x4
    // blocks at least that large, so the texels past the logical edge are
    // dropped (a 3x2 texture decodes to 3x2, a 1x1 mip to one texel).
    let shift = level.min(31);
    let logical = |full: u32| (full >> shift).max(1) as usize;
    let (width, height) = (logical(m.word(addr + 4)), logical(m.word(addr + 8)));
    let bytes = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(4))
        .filter(|&bytes| bytes <= MAX_DECODED)
        .ok_or_else(|| format!("texture {width}x{height} is too large to unpack"))?;
    let mut out = vec![0u8; bytes];
    for y in 0..linear.height {
        for x in 0..linear.width {
            let at = (y * linear.width + x) * block;
            let texels = decode(&linear.data[at..at + block], kind);
            for (i, texel) in texels.chunks_exact(4).enumerate() {
                let (px, py) = (x * 4 + i % 4, y * 4 + i / 4);
                if px >= width || py >= height {
                    continue;
                }
                let to = (py * width + px) * 4;
                out[to..to + 4].copy_from_slice(texel);
            }
        }
    }
    Ok((width, height, out))
}

/// `store_rgba`: write a logical, tightly packed row-major RGBA8 picture
/// (width times height times four bytes) into the first level and slice of
/// a color surface, through the surface's own tiled element addresses. The
/// formats are RGBA8 (0x1a, 0x41a) and the packed 32-bit formats
/// `UNORM_R10_G10_B10_A2` (0x19) and `UNORM_A2_B10_G10_R10` (0x1b); the
/// eight-bit channels become ten bits with nearest rounding and alpha two.
pub(super) fn store_rgba(m: &mut Memory, addr: u32, data: &[u8]) -> Result<(), String> {
    let color = super::tiles::Color::read(m, addr)?;
    let format = m.word(addr + 0x14);
    let bytes = color
        .width
        .checked_mul(color.height)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or("color surface size overflow")?;
    if data.len() != bytes {
        return Err(format!(
            "color surface takes {bytes} RGBA8 bytes, got {}",
            data.len()
        ));
    }
    let mut packed = data.to_vec();
    if !matches!(format, FORMAT_RGBA8 | FORMAT_SRGB_RGBA8) {
        for px in packed.chunks_exact_mut(4) {
            let value = pack(format, [px[0], px[1], px[2], px[3]]);
            px.copy_from_slice(&value.to_be_bytes());
        }
    }
    color.store(m, &packed)
}

/// Ten-bit UNORM to eight bits with nearest rounding.
fn ten(v: u32) -> u8 {
    ((v * 255 + 511) / 1023) as u8
}

/// Two-bit UNORM to eight bits: the steps 0, 85, 170 and 255.
fn two(v: u32) -> u8 {
    (v * 85) as u8
}

/// Eight-bit channels to the packed ten-bit word of `format`.
fn pack(format: u32, [r, g, b, a]: [u8; 4]) -> u32 {
    let wide = |v: u8| (u32::from(v) * 1023 + 127) / 255;
    let alpha = (u32::from(a) * 3 + 127) / 255;
    if format == FORMAT_R10G10B10A2 {
        wide(r) << 22 | wide(g) << 12 | wide(b) << 2 | alpha
    } else {
        alpha << 30 | wide(b) << 20 | wide(g) << 10 | wide(r)
    }
}

/// How one compressed block is laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Block {
    Bc1,
    Bc2,
    Bc3,
    Bc4,
    Bc5,
}

/// One compressed block as 16 RGBA8 texels, four per row of the 4x4 block.
/// BC2 and BC3 hold eight alpha bytes before their color block, which always
/// uses the four-color mode; BC4 is one red ramp, BC5 a red and a green one.
fn decode(block: &[u8], kind: Block) -> [u8; 64] {
    let mut texels = [0u8; 64];
    if kind == Block::Bc4 {
        for (i, v) in ramp(&block[..8]).iter().enumerate() {
            texels[i * 4..i * 4 + 4].copy_from_slice(&[*v, 0, 0, 255]);
        }
        return texels;
    }
    if kind == Block::Bc5 {
        let red = ramp(&block[..8]);
        let green = ramp(&block[8..]);
        for i in 0..16 {
            texels[i * 4..i * 4 + 4].copy_from_slice(&[red[i], green[i], 0, 255]);
        }
        return texels;
    }
    // BC2 and BC3 hold eight alpha bytes before the color block, and that
    // color block always uses the four-color mode.
    let split = matches!(kind, Block::Bc2 | Block::Bc3);
    let color = if split { &block[8..] } else { block };
    let c0 = u16::from_le_bytes([color[0], color[1]]);
    let c1 = u16::from_le_bytes([color[2], color[3]]);
    let first = unpair(c0);
    let second = unpair(c1);
    let transparent = !split && c0 <= c1;
    let palette = if !transparent {
        [
            first,
            second,
            mix(first, second, 2, 1),
            mix(first, second, 1, 2),
        ]
    } else {
        // BC1 with c0 <= c1: the fourth palette entry is transparent black.
        [first, second, mix(first, second, 1, 1), [0, 0, 0]]
    };
    let alpha = if split {
        if kind == Block::Bc3 {
            ramp(&block[..8])
        } else {
            alpha_bc2(&block[..8])
        }
    } else {
        [255u8; 16]
    };
    for i in 0..16 {
        let index = (color[4 + i / 4] >> (2 * (i % 4))) & 3;
        let rgb = palette[index as usize];
        let a = if transparent && index == 3 {
            0
        } else {
            alpha[i]
        };
        texels[i * 4..i * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], a]);
    }
    texels
}

/// RGB565 to eight bits per channel by bit replication.
fn unpair(c: u16) -> [u8; 3] {
    let r = (c >> 11 & 31) as u8;
    let g = (c >> 5 & 63) as u8;
    let b = (c & 31) as u8;
    [r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2]
}

/// One pixel of the uncompressed small formats: single-channel formats
/// report their value in red, R8G8 in red and green, both with blue zero and
/// alpha one; R5G6B5 expands by bit replication.
fn small(format: u32, bytes: &[u8]) -> [u8; 4] {
    match format {
        FORMAT_R8 => [bytes[0], 0, 0, 255],
        FORMAT_R8G8 => [bytes[0], bytes[1], 0, 255],
        _ => {
            // GPU texture elements are little endian with R in the low
            // five bits. The GX2 texture swizzle is applied afterwards.
            let [b, g, r] = unpair(u16::from_le_bytes([bytes[0], bytes[1]]));
            [r, g, b, 255]
        }
    }
}

/// Weighted mix of two colors `wa : wb` with nearest rounding.
fn mix(a: [u8; 3], b: [u8; 3], wa: u32, wb: u32) -> [u8; 3] {
    let d = wa + wb;
    [0, 1, 2].map(|i| ((u32::from(a[i]) * wa + u32::from(b[i]) * wb + d / 2) / d) as u8)
}

/// BC2: sixteen 4-bit alphas, the first texel in the lowest bits.
fn alpha_bc2(bytes: &[u8]) -> [u8; 16] {
    let bits = u64::from_le_bytes(bytes.try_into().unwrap());
    std::array::from_fn(|i| ((bits >> (4 * i)) & 0xf) as u8 * 17)
}

/// The eight-byte ramp block shared by BC3 alpha, BC4 and BC5: two endpoints
/// and sixteen 3-bit indices in the 48 bits after them; a0 > a1 gives the
/// eight-step ramp, otherwise the six-step one with 0 and 255 at the end.
fn ramp(bytes: &[u8]) -> [u8; 16] {
    let (a0, a1) = (bytes[0], bytes[1]);
    let bits = bytes[2..8]
        .iter()
        .enumerate()
        .fold(0u64, |value, (i, &b)| value | u64::from(b) << (8 * i));
    let table: [u8; 8] = if a0 > a1 {
        std::array::from_fn(|i| {
            let k = i as u32;
            match i {
                0 => a0,
                1 => a1,
                _ => ((u32::from(a0) * (8 - k) + u32::from(a1) * (k - 1) + 3) / 7) as u8,
            }
        })
    } else {
        std::array::from_fn(|i| {
            let k = i as u32;
            match i {
                0 => a0,
                1 => a1,
                2..=5 => ((u32::from(a0) * (6 - k) + u32::from(a1) * (k - 1) + 2) / 5) as u8,
                6 => 0,
                _ => 255,
            }
        })
    };
    std::array::from_fn(|i| table[(bits >> (3 * i)) as usize & 7])
}

/// The structure a description is read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Surface,
    Texture,
    Color,
    Depth,
}

/// Contents of the host texture. The names are those of wgpu.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Format {
    R8Unorm,
    R8Snorm,
    R8Uint,
    R8Sint,
    Rg8Unorm,
    Rg8Snorm,
    Rg8Uint,
    Rg8Sint,
    Rgba8Unorm,
    Rgba8UnormSrgb,
    Rgba8Snorm,
    Rgba8Uint,
    Rgba8Sint,
    R16Unorm,
    R16Snorm,
    R16Uint,
    R16Sint,
    R16Float,
    Rg16Unorm,
    Rg16Snorm,
    Rg16Uint,
    Rg16Sint,
    Rg16Float,
    Rgba16Unorm,
    Rgba16Snorm,
    Rgba16Uint,
    Rgba16Sint,
    Rgba16Float,
    R32Uint,
    R32Sint,
    R32Float,
    Rg32Uint,
    Rg32Sint,
    Rg32Float,
    Rgba32Uint,
    Rgba32Sint,
    Rgba32Float,
    Rgb10a2Unorm,
    Rgb10a2Uint,
    Rg11b10Ufloat,
    Bc1RgbaUnorm,
    Bc1RgbaUnormSrgb,
    Bc2RgbaUnorm,
    Bc2RgbaUnormSrgb,
    Bc3RgbaUnorm,
    Bc3RgbaUnormSrgb,
    Bc4RUnorm,
    Bc4RSnorm,
    Bc5RgUnorm,
    Bc5RgSnorm,
    Depth16Unorm,
    Depth32Float,
    Depth32FloatStencil8,
}

/// What a shader gets from the format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Number {
    Float,
    Uint,
    Sint,
    Depth,
}

impl Format {
    /// Bytes of a texel or a 4x4 block in the data of `decode`.
    pub(super) fn bytes(self) -> usize {
        use Format::*;
        match self {
            R8Unorm | R8Snorm | R8Uint | R8Sint => 1,
            Rg8Unorm | Rg8Snorm | Rg8Uint | Rg8Sint => 2,
            R16Unorm | R16Snorm | R16Uint | R16Sint | R16Float | Depth16Unorm => 2,
            Rgba16Unorm | Rgba16Snorm | Rgba16Uint | Rgba16Sint | Rgba16Float => 8,
            Rg32Uint | Rg32Sint | Rg32Float => 8,
            Bc1RgbaUnorm | Bc1RgbaUnormSrgb | Bc4RUnorm | Bc4RSnorm => 8,
            Rgba32Uint | Rgba32Sint | Rgba32Float => 16,
            Bc2RgbaUnorm | Bc2RgbaUnormSrgb | Bc3RgbaUnorm | Bc3RgbaUnormSrgb => 16,
            Bc5RgUnorm | Bc5RgSnorm => 16,
            _ => 4,
        }
    }

    /// Texels along the edge of a block.
    pub(super) fn block(self) -> usize {
        use Format::*;
        match self {
            Bc1RgbaUnorm | Bc1RgbaUnormSrgb | Bc2RgbaUnorm | Bc2RgbaUnormSrgb | Bc3RgbaUnorm
            | Bc3RgbaUnormSrgb | Bc4RUnorm | Bc4RSnorm | Bc5RgUnorm | Bc5RgSnorm => 4,
            _ => 1,
        }
    }

    pub(super) fn number(self) -> Number {
        use Format::*;
        match self {
            R8Uint | Rg8Uint | Rgba8Uint | R16Uint | Rg16Uint | Rgba16Uint | R32Uint | Rg32Uint
            | Rgba32Uint | Rgb10a2Uint => Number::Uint,
            R8Sint | Rg8Sint | Rgba8Sint | R16Sint | Rg16Sint | Rgba16Sint | R32Sint | Rg32Sint
            | Rgba32Sint => Number::Sint,
            Depth16Unorm | Depth32Float | Depth32FloatStencil8 => Number::Depth,
            _ => Number::Float,
        }
    }

    /// The color format with the data of `decode`: another one only for depth.
    pub(super) fn data(self) -> Self {
        match self {
            Self::Depth16Unorm => Self::R16Unorm,
            Self::Depth32Float | Self::Depth32FloatStencil8 => Self::R32Float,
            other => other,
        }
    }

    #[cfg(feature = "host-gpu")]
    pub(super) fn wgpu(self) -> wgpu::TextureFormat {
        macro_rules! same {
            ($($name:ident)*) => {
                match self { $(Self::$name => wgpu::TextureFormat::$name,)* }
            };
        }
        same!(
            R8Unorm R8Snorm R8Uint R8Sint Rg8Unorm Rg8Snorm Rg8Uint Rg8Sint Rgba8Unorm
            Rgba8UnormSrgb Rgba8Snorm Rgba8Uint Rgba8Sint R16Unorm R16Snorm R16Uint R16Sint
            R16Float Rg16Unorm Rg16Snorm Rg16Uint Rg16Sint Rg16Float Rgba16Unorm Rgba16Snorm
            Rgba16Uint Rgba16Sint Rgba16Float R32Uint R32Sint R32Float Rg32Uint Rg32Sint
            Rg32Float Rgba32Uint Rgba32Sint Rgba32Float Rgb10a2Unorm Rgb10a2Uint Rg11b10Ufloat
            Bc1RgbaUnorm Bc1RgbaUnormSrgb Bc2RgbaUnorm Bc2RgbaUnormSrgb Bc3RgbaUnorm
            Bc3RgbaUnormSrgb Bc4RUnorm Bc4RSnorm Bc5RgUnorm Bc5RgSnorm Depth16Unorm Depth32Float
            Depth32FloatStencil8
        )
    }
}

/// How the elements in memory become those of the host format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Convert {
    None,
    /// Bits of each component from the lowest one on, and whether alpha comes first.
    Packed([u8; 4], bool),
    /// A2B10G10R10 to the order of Rgb10a2.
    Reverse10,
    Snorm10,
    Sint10,
    /// 16-bit normalized to half floats, signed or not.
    Half(bool),
    /// Depth and stencil of the 32-bit and the 64-bit element.
    Depth24,
    Stencil24,
    Depth32,
    Stencil32,
    Unpack(Block, bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Dimension {
    D1,
    D2,
    D3,
    Cube,
    D1Array,
    D2Array,
    Multisample,
    MultisampleArray,
}

/// The part of the surface that a binding uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct View {
    pub(super) first_mip: u32,
    pub(super) mips: u32,
    pub(super) first_slice: u32,
    pub(super) slices: u32,
    /// Sources of the four components for the shader: 0 to 3 are red to alpha of the
    /// host format, 4 is zero and 5 is one.
    pub(super) components: [u8; 4],
}

/// A guest surface and the host texture for it. Mip levels and slices are always those
/// of the surface. Slices are layers, faces or the slices of a volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Description {
    pub(super) dimension: Dimension,
    pub(super) width: u32,
    pub(super) height: u32,
    /// Slices of a volume, else 1.
    pub(super) depth: u32,
    /// Array layers, with six for each cube. 1 for a volume.
    pub(super) layers: u32,
    pub(super) mips: u32,
    pub(super) samples: u32,
    pub(super) format: Format,
    pub(super) number: Number,
    pub(super) guest_format: u32,
    pub(super) view: View,
    convert: Convert,
    image: Image,
}

impl Description {
    /// Bytes of the structures.
    fn len(kind: Kind) -> usize {
        match kind {
            Kind::Surface => 0x74,
            Kind::Texture | Kind::Color => 0x9c,
            Kind::Depth => 0xac,
        }
    }

    pub(super) fn read(m: &Memory, addr: u32, kind: Kind) -> Result<Self, String> {
        let bytes = m.view(addr, Self::len(kind))?;
        Self::parse(kind, |offset| {
            let at = offset as usize;
            u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap())
        })
    }

    /// Same with the words of a structure by their byte offset, such as from a copy
    /// that a display list keeps.
    pub(super) fn parse(kind: Kind, mut word: impl FnMut(u32) -> u32) -> Result<Self, String> {
        let mut image = Image::parse(&mut word);
        let surface = image.surface;
        // Structures for other uses of the same memory have the same image.
        image.surface.usage = 0;
        image.surface.swizzle &= 0x700;
        // Checks the sizes, too.
        surface.level(0)?;
        let dimension = match surface.dim {
            0 => Dimension::D1,
            1 => Dimension::D2,
            2 => Dimension::D3,
            3 => Dimension::Cube,
            4 => Dimension::D1Array,
            5 => Dimension::D2Array,
            6 => Dimension::Multisample,
            _ => Dimension::MultisampleArray,
        };
        let volume = dimension == Dimension::D3;
        let depth_surface = kind == Kind::Depth || surface.usage & 4 != 0;
        let (format, convert) = host(surface.format, depth_surface)?;
        let mut view = View {
            components: [0, 1, 2, 3],
            ..View::default()
        };
        match kind {
            Kind::Surface => {}
            Kind::Texture => {
                view.first_mip = word(0x74);
                view.mips = word(0x78);
                view.first_slice = word(0x7c);
                view.slices = word(0x80);
                view.components = word(0x84).to_be_bytes();
                if view.components.iter().any(|&c| c > 5) {
                    return Err(format!(
                        "invalid component selection {:x?}",
                        view.components
                    ));
                }
            }
            Kind::Color | Kind::Depth => {
                view.first_mip = word(0x74);
                view.mips = 1;
                view.first_slice = word(0x78);
                view.slices = word(0x7c);
            }
        }
        // Levels after the one with a single texel are of no use to a host.
        let largest = match volume {
            true => surface.width.max(surface.height).max(surface.depth),
            false => surface.width.max(surface.height),
        };
        let mips = surface.levels.min(largest.ilog2() + 1);
        if view.first_mip >= mips {
            return Err(format!("view of level {} of {mips}", view.first_mip));
        }
        // Slices of the first viewed level. A count of zero means all that remain.
        let slices = match volume {
            true => (surface.depth >> view.first_mip).max(1),
            false => surface.depth,
        };
        if view.first_slice >= slices {
            return Err(format!("view of slice {} of {slices}", view.first_slice));
        }
        let limit = |count: u32, most: u32| if count == 0 { most } else { count.min(most) };
        view.mips = limit(view.mips, mips - view.first_mip);
        view.slices = limit(view.slices, slices - view.first_slice);
        let description = Self {
            dimension,
            width: surface.width,
            height: surface.height,
            depth: if volume { surface.depth } else { 1 },
            layers: if volume { 1 } else { surface.depth },
            mips,
            samples: 1 << surface.aa,
            format,
            number: format.number(),
            guest_format: surface.format,
            view,
            convert,
            image,
        };
        let whole = (surface.width | surface.height) % 4 == 0;
        Ok(
            if format.block() > 1 && (!whole || volume || surface.dim % 4 == 0) {
                description.decompressed()
            } else {
                description
            },
        )
    }

    /// The same without the view, for a cache of whole host textures.
    pub(super) fn whole(mut self) -> Self {
        self.view = View {
            mips: self.mips,
            slices: self.slices(0),
            components: [0, 1, 2, 3],
            ..View::default()
        };
        self
    }

    /// The same with compressed blocks unpacked by `decode`, for hosts without BC
    /// formats. `encode` is not possible then. Other formats do not change. Textures
    /// that the host cannot have as BC are always like this: sizes that are no
    /// multiples of 4, volumes and one-dimensional ones.
    pub(super) fn decompressed(mut self) -> Self {
        use Format::*;
        let (format, block, signed) = match self.format {
            Bc1RgbaUnorm => (Rgba8Unorm, Block::Bc1, false),
            Bc1RgbaUnormSrgb => (Rgba8UnormSrgb, Block::Bc1, false),
            Bc2RgbaUnorm => (Rgba8Unorm, Block::Bc2, false),
            Bc2RgbaUnormSrgb => (Rgba8UnormSrgb, Block::Bc2, false),
            Bc3RgbaUnorm => (Rgba8Unorm, Block::Bc3, false),
            Bc3RgbaUnormSrgb => (Rgba8UnormSrgb, Block::Bc3, false),
            Bc4RUnorm => (R8Unorm, Block::Bc4, false),
            Bc4RSnorm => (R8Snorm, Block::Bc4, true),
            Bc5RgUnorm => (Rg8Unorm, Block::Bc5, false),
            Bc5RgSnorm => (Rg8Snorm, Block::Bc5, true),
            _ => return self,
        };
        self.format = format;
        self.convert = Convert::Unpack(block, signed);
        self
    }

    /// The same with half floats in place of 16-bit normalized colors, for hosts
    /// without those formats. Values keep 11 significant bits.
    pub(super) fn without_norm16(mut self) -> Self {
        use Format::*;
        let (format, signed) = match self.format {
            R16Unorm => (R16Float, false),
            Rg16Unorm => (Rg16Float, false),
            Rgba16Unorm => (Rgba16Float, false),
            R16Snorm => (R16Float, true),
            Rg16Snorm => (Rg16Float, true),
            Rgba16Snorm => (Rgba16Float, true),
            _ => return self,
        };
        self.format = format;
        self.convert = Convert::Half(signed);
        self
    }

    pub(super) fn is_depth(&self) -> bool {
        self.number == Number::Depth
    }

    /// Whether the memory also has stencil values, see `decode_stencil`.
    pub(super) fn has_stencil(&self) -> bool {
        matches!(self.guest_format & 0x3f, 0x11 | 0x1c) && self.guest_format != 0x11
    }

    /// Width, height and slices of a level in texels.
    pub(super) fn size(&self, mip: u32) -> [u32; 3] {
        let size = |full: u32| full.checked_shr(mip).unwrap_or(0).max(1);
        [size(self.width), size(self.height), self.slices(mip)]
    }

    pub(super) fn slices(&self, mip: u32) -> u32 {
        match self.dimension {
            Dimension::D3 => self.depth.checked_shr(mip).unwrap_or(0).max(1),
            _ => self.layers,
        }
    }

    /// Bytes of a row of texels or blocks in the data of `decode`.
    pub(super) fn row(&self, mip: u32) -> usize {
        (self.size(mip)[0] as usize).div_ceil(self.format.block()) * self.format.bytes()
    }

    /// Rows of texels or blocks in the data of `decode`.
    pub(super) fn rows(&self, mip: u32) -> usize {
        (self.size(mip)[1] as usize).div_ceil(self.format.block())
    }

    /// Bytes of one slice in the data of `decode`.
    pub(super) fn bytes(&self, mip: u32) -> usize {
        self.row(mip) * self.rows(mip)
    }

    /// Guest memory of all slices of a level, padding included.
    pub(super) fn range(&self, mip: u32) -> Result<Range<u32>, String> {
        let first = self.image.plane(mip, 0)?;
        let last = self.image.plane(mip, self.slices(mip) - 1)?;
        Ok(first.base..last.base + last.extent as u32)
    }

    /// Guest memory of one slice. Four slices of a thick tile mode share theirs.
    pub(super) fn slice_range(&self, mip: u32, slice: u32) -> Result<Range<u32>, String> {
        let plane = self.image.plane(mip, slice)?;
        Ok(plane.base..plane.base + plane.extent as u32)
    }

    /// Guest memory of every level.
    pub(super) fn ranges(&self) -> Result<Vec<Range<u32>>, String> {
        (0..self.mips).map(|mip| self.range(mip)).collect()
    }

    /// Address of the first level, the usual identity of a surface.
    pub(super) fn address(&self) -> u32 {
        self.image.image
    }

    /// One slice of one level in the host format: rows without padding, little endian.
    /// Sample 0 of a multisample surface. Depth as f32, D16 as u16.
    pub(super) fn decode(&self, m: &Memory, mip: u32, slice: u32) -> Result<Vec<u8>, String> {
        let mut out = vec![0; self.bytes(mip)];
        self.decode_into(m, mip, slice, 0, &mut out, self.row(mip))?;
        Ok(out)
    }

    /// Same from a copy of the memory in `slice_range`.
    pub(super) fn decode_copy(
        &self,
        guest: &[u8],
        mip: u32,
        slice: u32,
    ) -> Result<Vec<u8>, String> {
        let mut out = vec![0; self.bytes(mip)];
        self.decode_guest(guest, mip, slice, 0, &mut out, self.row(mip))?;
        Ok(out)
    }

    /// Same for any sample, to a buffer with a row every `stride` bytes.
    pub(super) fn decode_into(
        &self,
        m: &Memory,
        mip: u32,
        slice: u32,
        sample: u32,
        out: &mut [u8],
        stride: usize,
    ) -> Result<(), String> {
        let guest = self.image.plane(mip, slice)?.view(m)?;
        self.decode_guest(guest, mip, slice, sample, out, stride)
    }
    fn decode_guest(
        &self,
        guest: &[u8],
        mip: u32,
        slice: u32,
        sample: u32,
        out: &mut [u8],
        stride: usize,
    ) -> Result<(), String> {
        let plane = self.image.plane(mip, slice)?;
        let (row, rows, sample) = (self.row(mip), self.rows(mip), sample as usize);
        if self.convert == Convert::None {
            return plane.load_from(guest, sample, out, stride);
        }
        let len = (rows - 1) * stride + row;
        let short = out.len() < len || guest.len() < plane.extent;
        if stride < row || short || sample >= plane.samples {
            return Err("invalid size of a surface transfer".into());
        }
        let lines = match self.convert {
            Convert::Unpack(..) => 32,
            _ => 8,
        };
        tiles::bands(row * rows, &mut out[..len], stride, lines, |band, out| {
            let packed = plane.row();
            let mut data = vec![0; packed * 8];
            plane.load_band(guest, band, sample, &mut data, packed);
            if let Convert::Unpack(block, signed) = self.convert {
                for (from, out) in data.chunks(packed).zip(out.chunks_mut(stride * 4)) {
                    unpack(block, signed, from, out, stride, row, self.format.bytes());
                }
                return;
            }
            for (from, out) in data.chunks(packed).zip(out.chunks_mut(stride)) {
                self.convert.expand(from, &mut out[..row]);
            }
        });
        Ok(())
    }

    /// Writes one slice of one level back, with data as from `decode`. All samples of a
    /// multisample surface get it. Padding and the stencil bits next to a depth stay.
    pub(super) fn encode(
        &self,
        m: &mut Memory,
        mip: u32,
        slice: u32,
        data: &[u8],
    ) -> Result<(), String> {
        for sample in 0..self.samples {
            self.encode_from(m, mip, slice, sample, data, self.row(mip))?;
        }
        Ok(())
    }

    /// Same for one sample, from a buffer with a row every `stride` bytes.
    pub(super) fn encode_from(
        &self,
        m: &mut Memory,
        mip: u32,
        slice: u32,
        sample: u32,
        data: &[u8],
        stride: usize,
    ) -> Result<(), String> {
        let plane = self.image.plane(mip, slice)?;
        let (row, rows, sample) = (self.row(mip), self.rows(mip), sample as usize);
        let area = (plane.width, plane.height);
        if self.convert == Convert::None {
            return plane.store(m, sample, data, stride, area);
        }
        if matches!(self.convert, Convert::Unpack(..)) {
            return Err(format!(
                "compression to format {:x} is not supported",
                self.guest_format
            ));
        }
        if stride < row || data.len() < (rows - 1) * stride + row {
            return Err("invalid size of a surface transfer".into());
        }
        let mut packed = vec![0; plane.row() * rows];
        if self.convert.partial() {
            plane.load(m, sample, &mut packed, plane.row())?;
        }
        for (to, from) in packed
            .chunks_exact_mut(plane.row())
            .zip(data.chunks(stride))
        {
            self.convert.pack(&from[..row], to);
        }
        plane.store(m, sample, &packed, plane.row(), area)
    }

    /// The conversion and size of an element for the stencil values only.
    fn stencil(&self) -> Result<Convert, String> {
        match self.guest_format & 0x3f {
            _ if !self.has_stencil() => Err("surface without stencil".into()),
            0x11 => Ok(Convert::Stencil24),
            _ => Ok(Convert::Stencil32),
        }
    }

    /// The stencil values of a depth surface, one byte each.
    pub(super) fn decode_stencil(
        &self,
        m: &Memory,
        mip: u32,
        slice: u32,
    ) -> Result<Vec<u8>, String> {
        self.stencil()?;
        let plane = self.image.plane(mip, slice)?;
        let mut data = vec![0; plane.row() * plane.height];
        plane.load(m, 0, &mut data, plane.row())?;
        let at = stencil_at(plane.bytes);
        Ok(data.chunks_exact(plane.bytes).map(|e| e[at]).collect())
    }

    /// Writes stencil values of all samples and keeps the depth.
    pub(super) fn encode_stencil(
        &self,
        m: &mut Memory,
        mip: u32,
        slice: u32,
        data: &[u8],
    ) -> Result<(), String> {
        self.stencil()?;
        let plane = self.image.plane(mip, slice)?;
        if data.len() != plane.width * plane.height {
            return Err("invalid size of a stencil transfer".into());
        }
        let at = stencil_at(plane.bytes);
        let mut all = vec![0; plane.row() * plane.height];
        for sample in 0..plane.samples {
            plane.load(m, sample, &mut all, plane.row())?;
            for (element, &value) in all.chunks_exact_mut(plane.bytes).zip(data) {
                element[at] = value;
            }
            let area = (plane.width, plane.height);
            plane.store(m, sample, &all, plane.row(), area)?;
        }
        Ok(())
    }

    /// Dimension of the host texture. One-dimensional ones have a height of 1.
    #[cfg(feature = "host-gpu")]
    pub(super) fn texture_dimension(&self) -> wgpu::TextureDimension {
        match self.dimension {
            Dimension::D3 => wgpu::TextureDimension::D3,
            _ => wgpu::TextureDimension::D2,
        }
    }

    #[cfg(feature = "host-gpu")]
    pub(super) fn view_dimension(&self) -> wgpu::TextureViewDimension {
        use wgpu::TextureViewDimension as V;
        match self.dimension {
            Dimension::D1 | Dimension::D2 | Dimension::Multisample => V::D2,
            Dimension::D3 => V::D3,
            Dimension::Cube if self.view.slices > 6 => V::CubeArray,
            Dimension::Cube => V::Cube,
            Dimension::D1Array | Dimension::D2Array | Dimension::MultisampleArray => V::D2Array,
        }
    }

    #[cfg(feature = "host-gpu")]
    pub(super) fn extent(&self) -> wgpu::Extent3d {
        wgpu::Extent3d {
            width: self.width,
            height: self.height,
            depth_or_array_layers: self.depth * self.layers,
        }
    }
}

/// Host format and conversion of a GX2SurfaceFormat.
fn host(format: u32, depth: bool) -> Result<(Format, Convert), String> {
    use Format::*;
    let unknown = || format!("unsupported surface format {format:x}");
    // Unsigned and signed fractions, then integers. sRGB, 4, is only there for some.
    let kind = match format >> 8 {
        0 | 4 | 8 => 0,
        kind @ 1..=3 => [0, 2, 1, 3][kind as usize],
        _ => return Err(unknown()),
    };
    let float = matches!(
        format & 0xff,
        0x06 | 0x0e | 0x10 | 0x11 | 0x16 | 0x1c | 0x1e | 0x20 | 0x23
    );
    if format >> 8 == 8 && !float {
        return Err(unknown());
    }
    let srgb = format >> 8 == 4;
    let of = |all: [Format; 4]| (all[kind], Convert::None);
    let packed = |bits, reverse| match kind {
        0 => Ok((Rgba8Unorm, Convert::Packed(bits, reverse))),
        _ => Err(unknown()),
    };
    let color = |linear, gamma| (if srgb { gamma } else { linear }, Convert::None);
    if depth {
        match format & 0xff {
            0x05 => return Ok((Depth16Unorm, Convert::None)),
            0x0e => return Ok((Depth32Float, Convert::None)),
            0x11 => return Ok((Depth32FloatStencil8, Convert::Depth24)),
            0x1c => return Ok((Depth32FloatStencil8, Convert::Depth32)),
            _ => {}
        }
    }
    Ok(match format & 0xff {
        0x01 => of([R8Unorm, R8Snorm, R8Uint, R8Sint]),
        0x02 if kind == 0 => (Rg8Unorm, Convert::Packed([4, 4, 0, 0], false)),
        0x05 => of([R16Unorm, R16Snorm, R16Uint, R16Sint]),
        0x06 => (R16Float, Convert::None),
        0x07 => of([Rg8Unorm, Rg8Snorm, Rg8Uint, Rg8Sint]),
        0x08 => packed([5, 6, 5, 0], false)?,
        0x0a => packed([5, 5, 5, 1], false)?,
        0x0b => packed([4, 4, 4, 4], false)?,
        0x0c => packed([5, 5, 5, 1], true)?,
        0x0d if kind == 2 => (R32Uint, Convert::None),
        0x0d if kind == 3 => (R32Sint, Convert::None),
        0x0e => (R32Float, Convert::None),
        0x0f => of([Rg16Unorm, Rg16Snorm, Rg16Uint, Rg16Sint]),
        0x10 => (Rg16Float, Convert::None),
        0x11 if kind == 0 => (R32Float, Convert::Depth24),
        0x11 if kind == 2 => (Rg8Uint, Convert::Stencil24),
        0x16 => (Rg11b10Ufloat, Convert::None),
        0x19 => match kind {
            0 => (Rgb10a2Unorm, Convert::None),
            1 => (Rgba16Float, Convert::Snorm10),
            2 => (Rgb10a2Uint, Convert::None),
            _ => (Rgba16Sint, Convert::Sint10),
        },
        0x1a if srgb => (Rgba8UnormSrgb, Convert::None),
        0x1a => of([Rgba8Unorm, Rgba8Snorm, Rgba8Uint, Rgba8Sint]),
        0x1b if kind == 0 => (Rgb10a2Unorm, Convert::Reverse10),
        0x1b if kind == 2 => (Rgb10a2Uint, Convert::Reverse10),
        0x1c if kind == 0 => (R32Float, Convert::Depth32),
        0x1c if kind == 2 => (Rg8Uint, Convert::Stencil32),
        0x1d if kind == 2 => (Rg32Uint, Convert::None),
        0x1d if kind == 3 => (Rg32Sint, Convert::None),
        0x1e => (Rg32Float, Convert::None),
        0x1f => of([Rgba16Unorm, Rgba16Snorm, Rgba16Uint, Rgba16Sint]),
        0x20 => (Rgba16Float, Convert::None),
        0x22 if kind == 2 => (Rgba32Uint, Convert::None),
        0x22 if kind == 3 => (Rgba32Sint, Convert::None),
        0x23 => (Rgba32Float, Convert::None),
        0x31 => color(Bc1RgbaUnorm, Bc1RgbaUnormSrgb),
        0x32 => color(Bc2RgbaUnorm, Bc2RgbaUnormSrgb),
        0x33 => color(Bc3RgbaUnorm, Bc3RgbaUnormSrgb),
        0x34 if kind < 2 => ([Bc4RUnorm, Bc4RSnorm][kind], Convert::None),
        0x35 if kind < 2 => ([Bc5RgUnorm, Bc5RgSnorm][kind], Convert::None),
        _ => return Err(unknown()),
    })
}

/// Place of the stencil byte in an element with depth.
fn stencil_at(bytes: usize) -> usize {
    if bytes == 4 { 3 } else { 4 }
}

/// An IEEE half from a value of at most 1 in size, rounded to the nearest.
fn half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    let size = f32::from_bits(bits & 0x7fff_ffff);
    if size < 6.103_515_6e-5 {
        // A multiple of 2^-24.
        return sign | (size * 16_777_216.0).round_ties_even() as u16;
    }
    let bits = size.to_bits() - (112 << 23);
    let round = bits & 0x1fff;
    let short = bits >> 13;
    sign | (short + u32::from(round > 0x1000 || round == 0x1000 && short & 1 != 0)) as u16
}

fn single(half: u16) -> f32 {
    let (exponent, fraction) = (half >> 10 & 31, f32::from(half & 0x3ff));
    let size = match exponent {
        0 => fraction / 16_777_216.0,
        31 if fraction == 0.0 => f32::INFINITY,
        31 => return f32::NAN,
        _ => (1.0 + fraction / 1024.0) * 2f32.powi(i32::from(exponent) - 15),
    };
    if half & 0x8000 != 0 { -size } else { size }
}

/// Applies `f` to all elements of `A` and `B` bytes.
#[inline(always)]
fn each<const A: usize, const B: usize>(
    from: &[u8],
    to: &mut [u8],
    f: impl Fn([u8; A], [u8; B]) -> [u8; B],
) {
    let (from, to) = (from.as_chunks::<A>().0, to.as_chunks_mut::<B>().0);
    for (from, to) in from.iter().zip(to) {
        *to = f(*from, *to);
    }
}

/// The same bits of a wider field, the highest ones repeated below. That is the
/// nearest value for fields of 4, 5 and 6 bits.
#[inline(always)]
fn widen(value: u32, bits: u32) -> u8 {
    match bits {
        0 => 0,
        1 => (value * 255) as u8,
        _ => (value << (8 - bits) | value >> (2 * bits - 8)) as u8,
    }
}

#[inline(always)]
fn narrow(value: u8, bits: u32) -> u32 {
    let most = (1 << bits) - 1;
    (u32::from(value) * most + 127) / 255
}

impl Convert {
    /// Whether an element has bits that `pack` does not write.
    fn partial(self) -> bool {
        matches!(
            self,
            Self::Depth24 | Self::Stencil24 | Self::Depth32 | Self::Stencil32
        )
    }

    /// Red to alpha as shift and width in the 16-bit element.
    #[inline(always)]
    fn fields(bits: [u8; 4], alpha_first: bool) -> [(u32, u32); 4] {
        let [r, g, b, a] = bits.map(u32::from);
        if alpha_first {
            // A, B, G, R from the lowest bit on.
            [(a + b + g, r), (a + b, g), (a, b), (0, a)]
        } else {
            [(0, r), (r, g), (r + g, b), (r + g + b, a)]
        }
    }

    fn expand(self, from: &[u8], to: &mut [u8]) {
        let word = u32::from_le_bytes;
        let ten = |v: u32, at: u32| (v << (22 - at)) as i32 >> 22;
        match self {
            Self::None | Self::Unpack(..) => to.copy_from_slice(from),
            Self::Packed([4, 4, 0, 0], _) => {
                each(from, to, |[v], _| [(v & 15) * 17, (v >> 4) * 17]);
            }
            // Each layout gets its own loop, which the compiler can vectorize.
            Self::Packed([5, 6, 5, _], _) => expand16::<5, 6, 5, 0, false>(from, to),
            Self::Packed([4, ..], _) => expand16::<4, 4, 4, 4, false>(from, to),
            Self::Packed(_, false) => expand16::<5, 5, 5, 1, false>(from, to),
            Self::Packed(_, true) => expand16::<5, 5, 5, 1, true>(from, to),
            Self::Reverse10 => each(from, to, |v, _| {
                let v = word(v);
                (v >> 22 | (v >> 12 & 0x3ff) << 10 | (v >> 2 & 0x3ff) << 20 | v << 30).to_le_bytes()
            }),
            Self::Snorm10 => each(from, to, |v, _| {
                let v = word(v);
                let part = |at| half((ten(v, at) as f32 / 511.0).max(-1.0));
                let alpha = half((v as i32 >> 30).max(-1) as f32);
                halves([part(0), part(10), part(20), alpha])
            }),
            Self::Sint10 => each(from, to, |v, _| {
                let v = word(v);
                halves([
                    ten(v, 0) as u16,
                    ten(v, 10) as u16,
                    ten(v, 20) as u16,
                    (v as i32 >> 30) as u16,
                ])
            }),
            Self::Half(false) => each(from, to, |v, _| {
                half(f32::from(u16::from_le_bytes(v)) / 65535.0).to_le_bytes()
            }),
            Self::Half(true) => each(from, to, |v, _| {
                half((f32::from(i16::from_le_bytes(v)) / 32767.0).max(-1.0)).to_le_bytes()
            }),
            Self::Depth24 => each(from, to, |v, _| {
                ((word(v) & 0xff_ffff) as f32 / 16_777_215.0).to_le_bytes()
            }),
            Self::Stencil24 => each(from, to, |v: [u8; 4], _| [0, v[3]]),
            Self::Depth32 => each(from, to, |v: [u8; 8], _| [v[0], v[1], v[2], v[3]]),
            Self::Stencil32 => each(from, to, |v: [u8; 8], _| [0, v[4]]),
        }
    }

    fn pack(self, from: &[u8], to: &mut [u8]) {
        let word = u32::from_le_bytes;
        let parts = |v: [u8; 8]| [0, 2, 4, 6].map(|i| u16::from_le_bytes([v[i], v[i + 1]]));
        match self {
            Self::None | Self::Unpack(..) => to.copy_from_slice(from),
            Self::Packed([4, 4, 0, 0], _) => each(from, to, |[r, g], _| {
                [(narrow(r, 4) | narrow(g, 4) << 4) as u8]
            }),
            Self::Packed(bits, first) => {
                let fields = Self::fields(bits, first);
                each(from, to, |v: [u8; 4], _| {
                    let mut all = 0;
                    for (v, (at, bits)) in v.into_iter().zip(fields) {
                        all |= narrow(v, bits) << at;
                    }
                    (all as u16).to_le_bytes()
                });
            }
            Self::Reverse10 => each(from, to, |v, _| {
                let v = word(v);
                (v << 22 | (v >> 10 & 0x3ff) << 12 | (v >> 20 & 0x3ff) << 2 | v >> 30).to_le_bytes()
            }),
            Self::Snorm10 => each(from, to, |v, _| {
                let part = |v: u16, most: f32| {
                    (single(v).clamp(-1.0, 1.0) * most).round_ties_even() as i32 as u32
                };
                let [r, g, b, a] = parts(v);
                let rgb = [r, g, b].map(|v| part(v, 511.0) & 0x3ff);
                (rgb[0] | rgb[1] << 10 | rgb[2] << 20 | part(a, 1.0) << 30).to_le_bytes()
            }),
            Self::Sint10 => each(from, to, |v, _| {
                let part = |v: u16, most: i16| (v as i16).clamp(-most - 1, most) as u32;
                let [r, g, b, a] = parts(v);
                let rgb = [r, g, b].map(|v| part(v, 511) & 0x3ff);
                (rgb[0] | rgb[1] << 10 | rgb[2] << 20 | part(a, 1) << 30).to_le_bytes()
            }),
            Self::Half(signed) => each(from, to, |v, _| {
                let v = single(u16::from_le_bytes(v));
                if signed {
                    ((v.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i16).to_le_bytes()
                } else {
                    ((v.clamp(0.0, 1.0) * 65535.0).round_ties_even() as u16).to_le_bytes()
                }
            }),
            Self::Depth24 => each(from, to, |v, old| {
                // In double precision, as the product needs more than 24 bits.
                let v = f64::from(f32::from_le_bytes(v)).clamp(0.0, 1.0);
                let depth = (v * 16_777_215.0).round_ties_even() as u32;
                (depth | word(old) & 0xff00_0000).to_le_bytes()
            }),
            Self::Stencil24 => each(from, to, |[_, s], old: [u8; 4]| [old[0], old[1], old[2], s]),
            Self::Depth32 => each(from, to, |v: [u8; 4], old: [u8; 8]| {
                let mut new = old;
                new[..4].copy_from_slice(&v);
                new
            }),
            Self::Stencil32 => each(from, to, |[_, s], old: [u8; 8]| {
                let mut new = old;
                new[4] = s;
                new
            }),
        }
    }
}

fn expand16<const R: u8, const G: u8, const B: u8, const A: u8, const FIRST: bool>(
    from: &[u8],
    to: &mut [u8],
) {
    each(from, to, |v: [u8; 2], _| {
        let v = u32::from(u16::from_le_bytes(v));
        let part = |(at, bits): (u32, u32)| widen(v >> at & ((1 << bits) - 1), bits);
        let [r, g, b, a] = Convert::fields([R, G, B, A], FIRST);
        let a = if A == 0 { 255 } else { part(a) };
        [part(r), part(g), part(b), a]
    });
}

fn halves(v: [u16; 4]) -> [u8; 8] {
    let v = v.map(u16::to_le_bytes);
    std::array::from_fn(|i| v[i / 2][i % 2])
}

/// Unpacks a row of blocks to at most four rows of `row` bytes.
fn unpack(
    block: Block,
    signed: bool,
    from: &[u8],
    out: &mut [u8],
    stride: usize,
    row: usize,
    bytes: usize,
) {
    let size = if matches!(block, Block::Bc1 | Block::Bc4) {
        8
    } else {
        16
    };
    for (x, block_bytes) in from.chunks_exact(size).enumerate() {
        let texels = if signed {
            signed_ramps(block_bytes)
        } else {
            decode(block_bytes, block)
        };
        let start = x * 4 * bytes;
        let len = (row - start).min(4 * bytes);
        for (y, line) in out.chunks_mut(stride).enumerate() {
            let line = &mut line[start..start + len];
            let texels = texels[y * 16..][..16].chunks_exact(4);
            for (to, texel) in line.chunks_exact_mut(bytes).zip(texels) {
                to.copy_from_slice(&texel[..bytes]);
            }
        }
    }
}

/// Signed BC4 and BC5, with the texels in the layout of `decode`. -128 counts as -127.
fn signed_ramps(block: &[u8]) -> [u8; 64] {
    let mut texels = [0; 64];
    for (channel, bytes) in block.chunks_exact(8).enumerate() {
        let ends = [bytes[0], bytes[1]].map(|v| i32::from((v as i8).max(-127)));
        let [a, b] = ends;
        // Nearest rounding, away from zero in the middle.
        let mix = |x: i32, y: i32, n: i32| {
            let sum = a * x + b * y;
            (sum + n / 2 * sum.signum()) / n
        };
        let table: [i32; 8] = std::array::from_fn(|i| {
            let k = i as i32;
            match i {
                0 => a,
                1 => b,
                _ if a > b => mix(8 - k, k - 1, 7),
                6 => -127,
                7 => 127,
                _ => mix(6 - k, k - 1, 5),
            }
        });
        let bits = u64::from_le_bytes(bytes.try_into().unwrap()) >> 16;
        for i in 0..16 {
            texels[i * 4 + channel] = table[(bits >> (3 * i)) as usize & 7] as i8 as u8;
        }
    }
    texels
}

#[cfg(test)]
mod tests {
    use super::*;

    const AT: u32 = 0x1000_0000;
    const IMAGE: u32 = 0x1100_0000;

    /// A GX2Surface header at `at`: dimension 2D, the level-0 picture size
    /// in pixels, one mip level, linear tile mode.
    fn create(m: &mut Memory, at: u32, width: u32, height: u32, format: u32) {
        create_mips(m, at, width, height, 1, format);
    }

    fn create_mips(m: &mut Memory, at: u32, width: u32, height: u32, levels: u32, format: u32) {
        m.fill(at, 0x74, 0).unwrap();
        for (index, value) in [1u32, width, height, 1, levels].into_iter().enumerate() {
            m.set(at + index as u32 * 4, value);
        }
        m.set(at + 0x14, format);
        m.set(at + 0x1c, 1);
        m.set(at + 0x30, 16);
        let args = [at, 0, 0, 0, 0, 0, 0, 0];
        super::super::surface::call("GX2CalcSurfaceSizeAndAlignment", args, m)
            .unwrap()
            .unwrap();
        let image = IMAGE + (at - AT) * 0x1000;
        m.set(at + 0x24, image);
        let mips = (image + m.word(at + 0x20)).next_multiple_of(8192);
        m.set(at + 0x2c, mips);
    }

    fn texel(data: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
        let at = (y * width + x) * 4;
        data[at..at + 4].try_into().unwrap()
    }

    /// Six bytes holding sixteen 3-bit values, first value lowest.
    fn indices3(values: [u64; 16]) -> [u8; 6] {
        let bits = values
            .iter()
            .enumerate()
            .fold(0u64, |v, (i, &k)| v | k << (3 * i));
        std::array::from_fn(|i| (bits >> (8 * i)) as u8)
    }

    #[test]
    fn rgba8_levels_come_back_unchanged() {
        let mut m = Memory::new();
        create(&mut m, AT, 4, 4, FORMAT_RGBA8);
        let image = m.word(AT + 0x24);
        let pitch = m.word(AT + 0x3c) as usize;
        // Texels 0 to 15 of the level, four rows of four, with the surface's
        // own row pitch in memory.
        let texel = |i: u8| [i + 1, i + 65, i + 129, i + 193];
        let mut expected = Vec::new();
        for y in 0..4u8 {
            let mut row = Vec::new();
            for x in 0..4u8 {
                let t = texel(y * 4 + x);
                row.extend_from_slice(&t);
                expected.extend_from_slice(&t);
            }
            m.put(image + (usize::from(y) * pitch * 4) as u32, &row)
                .unwrap();
        }
        let (width, height, data) = rgba(&mut m, AT, 0, 0).unwrap();
        assert_eq!((width, height), (4, 4));
        assert_eq!(data, expected);
        // The sRGB format holds the same bytes.
        m.set(AT + 0x14, FORMAT_SRGB_RGBA8);
        assert_eq!(rgba(&mut m, AT, 0, 0).unwrap().2, expected);
    }

    #[test]
    fn bc1_uses_four_colors_and_the_transparent_mode() {
        let mut m = Memory::new();
        create(&mut m, AT, 4, 4, FORMAT_BC1);
        let image = m.word(AT + 0x24);
        // Four colors: red (0xf800) beats blue (0x001f). Row 0 uses the
        // palette in order, the other rows use color 0.
        m.put(image, &[0x00, 0xf8, 0x1f, 0x00, 0xe4, 0x00, 0x00, 0x00])
            .unwrap();
        let (width, height, data) = rgba(&mut m, AT, 0, 0).unwrap();
        assert_eq!((width, height), (4, 4));
        assert_eq!(texel(&data, 4, 0, 0), [255, 0, 0, 255]);
        assert_eq!(texel(&data, 4, 1, 0), [0, 0, 255, 255]);
        assert_eq!(texel(&data, 4, 2, 0), [170, 0, 85, 255]);
        assert_eq!(texel(&data, 4, 3, 0), [85, 0, 170, 255]);
        assert_eq!(texel(&data, 4, 0, 3), [255, 0, 0, 255]);
        // Three colors: blue (0x001f) is not above red (0xf800), so index 3
        // is transparent black and index 2 is the two halves.
        m.put(image, &[0x1f, 0x00, 0x00, 0xf8, 0xe4, 0x00, 0x00, 0x00])
            .unwrap();
        let (_, _, data) = rgba(&mut m, AT, 0, 0).unwrap();
        assert_eq!(texel(&data, 4, 0, 0), [0, 0, 255, 255]);
        assert_eq!(texel(&data, 4, 1, 0), [255, 0, 0, 255]);
        assert_eq!(texel(&data, 4, 2, 0), [128, 0, 128, 255]);
        assert_eq!(texel(&data, 4, 3, 0), [0, 0, 0, 0]);
    }

    #[test]
    fn bc2_reads_explicit_alpha_and_always_four_colors() {
        let mut m = Memory::new();
        create(&mut m, AT, 4, 4, FORMAT_BC2);
        let image = m.word(AT + 0x24);
        // Hex digits are the alphas of texels 0 to 15, first texel lowest.
        m.put(
            image,
            &[
                0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, // alpha
                0x1f, 0x00, 0x00, 0xf8, 0xe4, 0x00, 0x00, 0x00, // color
            ],
        )
        .unwrap();
        let (width, height, data) = rgba(&mut m, AT, 0, 0).unwrap();
        assert_eq!((width, height), (4, 4));
        for i in 0..16 {
            assert_eq!(texel(&data, 4, i % 4, i / 4)[3], i as u8 * 17, "{i}");
        }
        // Blue is below red, yet index 3 is the mixed color, not transparent.
        assert_eq!(texel(&data, 4, 1, 0), [255, 0, 0, 17]);
        assert_eq!(texel(&data, 4, 3, 0), [170, 0, 85, 51]);
    }

    #[test]
    fn bc3_selects_eight_or_six_alpha_steps() {
        let mut m = Memory::new();
        create(&mut m, AT, 4, 4, FORMAT_BC3);
        let image = m.word(AT + 0x24);
        let colors = [0x00, 0xf8, 0x00, 0xf8, 0x00, 0x00, 0x00, 0x00];
        // a0 > a1: the eight-step ramp from 255 to 0.
        let mut block = vec![255, 0];
        block.extend_from_slice(&indices3(std::array::from_fn(|i| i as u64 % 8)));
        block.extend_from_slice(&colors);
        m.put(image, &block).unwrap();
        let (_, _, data) = rgba(&mut m, AT, 0, 0).unwrap();
        let ramp = [255, 0, 219, 182, 146, 109, 73, 36];
        for i in 0..16 {
            assert_eq!(
                texel(&data, 4, i % 4, i / 4),
                [255, 0, 0, ramp[i % 8]],
                "{i}"
            );
        }
        // a0 <= a1: six steps from 0 to 255, then 0 and 255.
        let mut block = vec![0, 255];
        block.extend_from_slice(&indices3(std::array::from_fn(|i| i as u64 % 8)));
        block.extend_from_slice(&colors);
        m.put(image, &block).unwrap();
        let (_, _, data) = rgba(&mut m, AT, 0, 0).unwrap();
        let ramp = [0, 255, 51, 102, 153, 204, 0, 255];
        for i in 0..16 {
            assert_eq!(
                texel(&data, 4, i % 4, i / 4),
                [255, 0, 0, ramp[i % 8]],
                "{i}"
            );
        }
    }

    #[test]
    fn rejects_formats_levels_and_addresses_it_cannot_unpack() {
        let mut m = Memory::new();
        create(&mut m, AT, 4, 4, 0x02);
        assert!(rgba(&mut m, AT, 0, 0).is_err());
        create(&mut m, AT, 4, 4, FORMAT_BC1);
        assert!(rgba(&mut m, AT, 1, 0).is_err());
        assert!(rgba(&mut m, AT, 0, 1).is_err());
        assert!(rgba(&mut m, 2, 0, 0).is_err());
        create(&mut m, AT, 8, 8, 0x0c);
        assert!(rgba(&mut m, AT, 0, 0).is_err());
    }

    #[test]
    fn compressed_blocks_crop_to_the_logical_mip_size() {
        let mut m = Memory::new();
        // A 3x2 BC1 texture is one 4x4 block covering 3x2 texels.
        create(&mut m, AT, 3, 2, FORMAT_BC1);
        let image = m.word(AT + 0x24);
        m.put(image, &[0x00, 0xf8, 0x1f, 0x00, 0xe4, 0xe4, 0xe4, 0xe4])
            .unwrap();
        let (width, height, data) = rgba(&mut m, AT, 0, 0).unwrap();
        assert_eq!((width, height), (3, 2));
        assert_eq!(data.len(), 3 * 2 * 4);
        assert_eq!(texel(&data, 3, 0, 0), [255, 0, 0, 255]);
        assert_eq!(texel(&data, 3, 1, 0), [0, 0, 255, 255]);
        assert_eq!(texel(&data, 3, 2, 0), [170, 0, 85, 255]);
        assert_eq!(texel(&data, 3, 0, 1), [255, 0, 0, 255]);
        assert_eq!(texel(&data, 3, 2, 1), [170, 0, 85, 255]);
        // A 2x2 texture with two levels: the second level is one texel.
        create_mips(&mut m, AT, 2, 2, 2, FORMAT_BC1);
        let image = m.word(AT + 0x24);
        m.put(image, &[0x00, 0xf8, 0x1f, 0x00, 0xe4, 0x00, 0x00, 0x00])
            .unwrap();
        assert_eq!(rgba(&mut m, AT, 0, 0).unwrap().0, 2);
        // Level 1 has its own block at the mipmaps pointer: green beats blue,
        // texel 0 is green, and only the leading 1x1 texel is kept.
        let mip = m.word(AT + 0x2c);
        m.put(mip, &[0xe0, 0x07, 0x1f, 0x00, 0x00, 0x00, 0x00, 0x00])
            .unwrap();
        let (width, height, data) = rgba(&mut m, AT, 1, 0).unwrap();
        assert_eq!((width, height), (1, 1));
        assert_eq!(data, [0, 255, 0, 255]);
    }

    #[test]
    fn ten_bit_packs_decode_to_rgba8() {
        let mut m = Memory::new();
        // 0x19: R in 31..22, G in 21..12, B in 11..2, A in 1..0.
        create(&mut m, AT, 2, 1, FORMAT_R10G10B10A2);
        let image = m.word(AT + 0x24);
        let word = 1023u32 << 22 | 512 << 12 | 3;
        m.put(image, &word.to_be_bytes()).unwrap();
        let (width, height, data) = rgba(&mut m, AT, 0, 0).unwrap();
        assert_eq!((width, height), (2, 1));
        assert_eq!(&data[..4], [255, 128, 0, 255]);
        // 0x1b: A in 31..30, then B in 29..20, G in 19..10, R in 9..0.
        create(&mut m, AT, 2, 1, FORMAT_A2B10G10R10);
        let image = m.word(AT + 0x24);
        let word = 3u32 << 30 | 1023 << 20 | 512 << 10 | 1023;
        m.put(image, &word.to_be_bytes()).unwrap();
        let data = rgba(&mut m, AT, 0, 0).unwrap().2;
        assert_eq!(&data[..4], [255, 128, 255, 255]);
    }

    #[test]
    fn store_rgba_round_trips_the_color_formats() {
        let mut m = Memory::new();
        // RGBA8: an exact round trip.
        for format in [FORMAT_RGBA8, FORMAT_SRGB_RGBA8] {
            create(&mut m, AT, 3, 2, format);
            let data: Vec<u8> = (0..24u8).map(|i| i * 10 + 1).collect();
            store_rgba(&mut m, AT, &data).unwrap();
            let (width, height, back) = rgba(&mut m, AT, 0, 0).unwrap();
            assert_eq!((width, height), (3, 2));
            assert_eq!(back, data);
        }
        // The packed formats keep every eight-bit value of the ten-bit
        // channels; two alpha bits give the 0, 85, 170 and 255 steps.
        for format in [FORMAT_R10G10B10A2, FORMAT_A2B10G10R10] {
            create(&mut m, AT, 1, 1, format);
            for v in 0..=255u8 {
                store_rgba(&mut m, AT, &[v, v, v, 255]).unwrap();
                assert_eq!(rgba(&mut m, AT, 0, 0).unwrap().2, [v, v, v, 255], "{v}");
            }
            for (a, expected) in [(0u8, 0u8), (85, 85), (128, 170), (200, 170), (255, 255)] {
                store_rgba(&mut m, AT, &[0, 0, 0, a]).unwrap();
                assert_eq!(rgba(&mut m, AT, 0, 0).unwrap().2[3], expected, "{a}");
            }
        }
        // A tiled 2D surface takes the same picture through its measured
        // element order, and a wrong length is refused.
        create(&mut m, AT, 8, 8, FORMAT_RGBA8);
        m.set(AT + 0x30, 4);
        let args = [AT, 0, 0, 0, 0, 0, 0, 0];
        super::super::surface::call("GX2CalcSurfaceSizeAndAlignment", args, &mut m)
            .unwrap()
            .unwrap();
        let data: Vec<u8> = (0..=255u8).map(|i| i.wrapping_mul(7) ^ 0x5a).collect();
        assert!(store_rgba(&mut m, AT, &data[..4]).is_err());
        store_rgba(&mut m, AT, &data).unwrap();
        assert_eq!(rgba(&mut m, AT, 0, 0).unwrap().2, data);
        // A format without RGB bytes is refused.
        create(&mut m, AT, 4, 4, 0x32);
        assert!(store_rgba(&mut m, AT, &[0; 64]).is_err());
    }

    #[test]
    fn small_and_single_channel_formats_decode() {
        let mut m = Memory::new();
        // R8: the value in red, blue zero, alpha one.
        create(&mut m, AT, 2, 1, FORMAT_R8);
        let image = m.word(AT + 0x24);
        m.put(image, &[0x40, 0xc8]).unwrap();
        let (width, height, data) = rgba(&mut m, AT, 0, 0).unwrap();
        assert_eq!((width, height), (2, 1));
        assert_eq!(data, [0x40, 0, 0, 255, 0xc8, 0, 0, 255]);
        // R8G8: red and green.
        create(&mut m, AT, 1, 1, FORMAT_R8G8);
        let image = m.word(AT + 0x24);
        m.put(image, &[0x12, 0x34]).unwrap();
        assert_eq!(rgba(&mut m, AT, 0, 0).unwrap().2, [0x12, 0x34, 0, 255]);
        // R5G6B5: red, green and blue by bit replication.
        create(&mut m, AT, 4, 1, FORMAT_R5G6B5);
        let image = m.word(AT + 0x24);
        for (i, w) in [0x001fu16, 0x07e0, 0xf800, 0x8410].into_iter().enumerate() {
            m.put(image + i as u32 * 2, &w.to_le_bytes()).unwrap();
        }
        let (width, height, data) = rgba(&mut m, AT, 0, 0).unwrap();
        assert_eq!((width, height), (4, 1));
        assert_eq!(&data[..4], [255, 0, 0, 255]);
        assert_eq!(&data[4..8], [0, 255, 0, 255]);
        assert_eq!(&data[8..12], [0, 0, 255, 255]);
        assert_eq!(&data[12..16], [132, 130, 132, 255]);
    }

    #[test]
    fn bc4_and_bc5_decode_their_ramps() {
        let mut m = Memory::new();
        // BC4: a0 > a1 gives the eight-step ramp in red.
        create(&mut m, AT, 4, 4, FORMAT_BC4);
        let image = m.word(AT + 0x24);
        let mut block = vec![255, 0];
        block.extend_from_slice(&indices3(std::array::from_fn(|i| i as u64 % 8)));
        m.put(image, &block).unwrap();
        let (width, height, data) = rgba(&mut m, AT, 0, 0).unwrap();
        assert_eq!((width, height), (4, 4));
        let red = [255, 0, 219, 182, 146, 109, 73, 36];
        for i in 0..16 {
            assert_eq!(
                texel(&data, 4, i % 4, i / 4),
                [red[i % 8], 0, 0, 255],
                "{i}"
            );
        }
        // BC5: a red and a green ramp in one block.
        create(&mut m, AT, 4, 4, FORMAT_BC5);
        let image = m.word(AT + 0x24);
        let mut block = vec![255, 0];
        block.extend_from_slice(&indices3(std::array::from_fn(|i| i as u64 % 8)));
        block.extend_from_slice(&[0, 255]);
        block.extend_from_slice(&indices3(std::array::from_fn(|i| i as u64 % 8)));
        m.put(image, &block).unwrap();
        let (width, height, data) = rgba(&mut m, AT, 0, 0).unwrap();
        assert_eq!((width, height), (4, 4));
        let green = [0, 255, 51, 102, 153, 204, 0, 255];
        for i in 0..16 {
            assert_eq!(
                texel(&data, 4, i % 4, i / 4),
                [red[i % 8], green[i % 8], 0, 255],
                "{i}"
            );
        }
    }

    /// The value of every GX2SurfaceFormat that one plane can describe.
    const ALL: [u32; 63] = [
        0x002, 0x00b, 0x001, 0x007, 0x01a, 0x005, 0x00f, 0x01f, 0x008, 0x00a, 0x00c, 0x011, 0x01b,
        0x019, 0x031, 0x032, 0x033, 0x034, 0x035, 0x101, 0x107, 0x11a, 0x105, 0x10f, 0x11f, 0x10d,
        0x11d, 0x122, 0x11b, 0x119, 0x111, 0x11c, 0x201, 0x207, 0x21a, 0x205, 0x20f, 0x21f, 0x219,
        0x234, 0x235, 0x301, 0x307, 0x31a, 0x305, 0x30f, 0x31f, 0x30d, 0x31d, 0x322, 0x319, 0x41a,
        0x431, 0x432, 0x433, 0x80e, 0x81e, 0x823, 0x806, 0x810, 0x820, 0x816, 0x811,
    ];

    fn describe(m: &mut Memory, words: [u32; 7], tile: u32, kind: Kind) -> Description {
        m.fill(AT, 0xac, 0).unwrap();
        for (i, value) in words.into_iter().enumerate() {
            m.set(AT + i as u32 * 4, value);
        }
        m.set(AT + 0x1c, if kind == Kind::Depth { 4 } else { 1 });
        m.set(AT + 0x30, tile);
        m.set(AT + 0x34, 0x500);
        m.set(AT + 0x84, 0x0001_0203);
        let args = [AT, 0, 0, 0, 0, 0, 0, 0];
        crate::wiiu::surface::call("GX2CalcSurfaceSizeAndAlignment", args, m)
            .unwrap()
            .unwrap();
        m.set(AT + 0x24, IMAGE);
        let mips = (IMAGE + m.word(AT + 0x20)).next_multiple_of(8192);
        m.set(AT + 0x2c, mips);
        Description::read(m, AT, kind).unwrap()
    }

    #[test]
    fn every_format_survives_both_directions() {
        let mut m = Memory::new();
        for format in ALL.into_iter().chain([0x81c]) {
            let kinds: &[Kind] = match format {
                0x005 | 0x80e | 0x011 | 0x811 | 0x81c => &[Kind::Texture, Kind::Depth],
                _ => &[Kind::Texture],
            };
            for &kind in kinds {
                for tile in [2, 4, 16] {
                    let d = describe(&mut m, [5, 84, 36, 3, 3, format, 0], tile, kind);
                    assert_eq!(d.is_depth(), kind == Kind::Depth, "{format:x}");
                    let ranges = d.ranges().unwrap();
                    let end = ranges.iter().map(|r| r.end).max().unwrap();
                    for (i, at) in (IMAGE..end).step_by(4).enumerate() {
                        m.set(at, (i as u32 + format).wrapping_mul(0x9e37_79b1));
                    }
                    for mip in 0..3 {
                        for slice in 0..3 {
                            let what = format!("{format:x} {tile} {mip} {slice}");
                            let data = d.decode(&m, mip, slice).unwrap();
                            assert_eq!(data.len(), d.bytes(mip));
                            let range = d.slice_range(mip, slice).unwrap();
                            let len = range.len();
                            let old = m.view(range.start, len).unwrap().to_vec();
                            d.encode(&mut m, mip, slice, &data).unwrap();
                            // The smallest signed value has two codes.
                            if !matches!(format, 0x219) {
                                let new = m.view(range.start, len).unwrap();
                                assert!(new == old, "{what}");
                            }
                            assert!(d.decode(&m, mip, slice).unwrap() == data, "{what}");
                            let mut halves = d.without_norm16();
                            if halves != d {
                                let data = halves.decode(&m, mip, slice).unwrap();
                                halves.encode(&mut m, mip, slice, &data).unwrap();
                                halves = halves.whole();
                                assert!(halves.decode(&m, mip, slice).unwrap() == data);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packed_components_have_their_places() {
        let mut m = Memory::new();
        let mut one = |format, kind, bytes: &[u8]| {
            let d = describe(&mut m, [1, 1, 1, 1, 1, format, 0], 16, kind);
            m.put(IMAGE, bytes).unwrap();
            d.decode(&m, 0, 0).unwrap()
        };
        let t = Kind::Texture;
        assert_eq!(one(0x02, t, &[0xf3]), [0x33, 0xff]);
        // Each component in turn, red from the lowest bits.
        assert_eq!(one(0x08, t, &0x001fu16.to_le_bytes()), [255, 0, 0, 255]);
        assert_eq!(one(0x08, t, &0xf800u16.to_le_bytes()), [0, 0, 255, 255]);
        assert_eq!(one(0x0a, t, &0x801fu16.to_le_bytes()), [255, 0, 0, 255]);
        assert_eq!(one(0x0a, t, &0x7c00u16.to_le_bytes()), [0, 0, 255, 0]);
        assert_eq!(one(0x0b, t, &0xa321u16.to_le_bytes()), [17, 34, 51, 170]);
        // Alpha from the lowest bit.
        assert_eq!(one(0x0c, t, &0xf801u16.to_le_bytes()), [255, 0, 0, 255]);
        assert_eq!(one(0x0c, t, &0x003eu16.to_le_bytes()), [0, 0, 255, 0]);
        let ten = |v: Vec<u8>| {
            let v = u32::from_le_bytes(v.try_into().unwrap());
            [v & 0x3ff, v >> 10 & 0x3ff, v >> 20 & 0x3ff, v >> 30]
        };
        let word = 1u32 | 2 << 10 | 3 << 20 | 2 << 30;
        assert_eq!(ten(one(0x19, t, &word.to_le_bytes())), [1, 2, 3, 2]);
        let word = 2u32 | 3 << 2 | 2 << 12 | 1 << 22;
        assert_eq!(ten(one(0x1b, t, &word.to_le_bytes())), [1, 2, 3, 2]);
        let word = 511u32 | 0x201 << 10 | 1 << 30;
        let expected = [0x3c00u16, 0xbc00, 0, 0x3c00].map(u16::to_le_bytes);
        assert_eq!(one(0x219, t, &word.to_le_bytes()), expected.concat());
        let expected = [511u16, 0xfe01, 0, 1].map(u16::to_le_bytes);
        assert_eq!(one(0x319, t, &word.to_le_bytes()), expected.concat());
        // Depth in the low 24 bits, stencil above.
        let word = 0x5aff_ffffu32.to_le_bytes();
        for (format, kind) in [(0x011, t), (0x811, Kind::Depth)] {
            assert_eq!(one(format, kind, &word), 1f32.to_le_bytes());
        }
        assert_eq!(one(0x111, t, &word), [0, 0x5a]);
        let long = [0, 0, 0, 0x3f, 0x77, 0, 0, 0];
        assert_eq!(one(0x81c, Kind::Depth, &long), 0.5f32.to_le_bytes());
        assert_eq!(one(0x11c, t, &long), [0, 0x77]);
    }

    #[test]
    fn halves_are_exact() {
        assert_eq!([0.0, 1.0, -1.0, 0.5].map(half), [0, 0x3c00, 0xbc00, 0x3800]);
        for bits in 0..=0x3c00u16 {
            assert_eq!(half(single(bits)), bits);
            assert_eq!(half(-single(bits)), bits | 0x8000);
        }
    }

    #[test]
    fn stencil_and_depth_do_not_disturb_each_other() {
        let mut m = Memory::new();
        for format in [0x811, 0x81c] {
            let d = describe(&mut m, [6, 40, 24, 1, 1, format, 1], 4, Kind::Depth);
            assert!(d.has_stencil());
            let stencil: Vec<u8> = (0..40 * 24).map(|i| (i * 7) as u8).collect();
            let depth: Vec<u8> = (0..40 * 24u32)
                .flat_map(|i| (i as f32 / 4096.0).to_le_bytes())
                .collect();
            d.encode(&mut m, 0, 0, &depth).unwrap();
            d.encode_stencil(&mut m, 0, 0, &stencil).unwrap();
            d.encode(&mut m, 0, 0, &depth).unwrap();
            assert_eq!(d.decode_stencil(&m, 0, 0).unwrap(), stencil);
            let mut out = vec![0; d.bytes(0)];
            for sample in 0..2 {
                d.decode_into(&m, 0, 0, sample, &mut out, d.row(0)).unwrap();
                for (a, b) in out.chunks(4).zip(depth.chunks(4)) {
                    let [a, b] = [a, b].map(|v| f32::from_le_bytes(v.try_into().unwrap()));
                    assert!((a - b).abs() < 1e-7);
                }
            }
            assert!(
                d.decode_into(&m, 0, 0, 2, &mut out, d.row(0)).is_err(),
                "no such sample"
            );
        }
        let d = describe(&mut m, [1, 8, 8, 1, 1, 0x80e, 0], 4, Kind::Depth);
        assert!(!d.has_stencil() && d.decode_stencil(&m, 0, 0).is_err());
    }

    #[test]
    fn describes_views_and_memory() {
        let mut m = Memory::new();
        let d = describe(&mut m, [3, 64, 64, 12, 3, 0x433, 0], 4, Kind::Texture);
        assert_eq!((d.layers, d.depth, d.mips, d.samples), (12, 1, 3, 1));
        assert_eq!(d.format, Format::Bc3RgbaUnormSrgb);
        assert_eq!(d.size(1), [32, 32, 12]);
        assert_eq!((d.row(1), d.rows(1)), (8 * 16, 8));
        // Counts of zero stand for all.
        assert_eq!((d.view.mips, d.view.slices), (3, 12));
        assert_eq!(d.range(0).unwrap(), IMAGE..IMAGE + m.word(AT + 0x20));
        let end = d.range(2).unwrap().end;
        let mips = m.word(AT + 0x2c);
        // Padding of slices to a power of two is not used.
        assert!(end <= mips + m.word(AT + 0x28));
        assert_eq!(d.range(1).unwrap().start, mips);
        // Another view is the same texture.
        for (offset, value) in [
            (0x74, 1),
            (0x78, 1),
            (0x7c, 6),
            (0x80, 6),
            (0x84, 0x0504_0100),
        ] {
            m.set(AT + offset, value);
        }
        let other = Description::read(&m, AT, Kind::Texture).unwrap();
        assert_ne!(other, d);
        assert_eq!(other.whole(), d.whole());
        m.set(AT + 0x1c, 3);
        let used = Description::read(&m, AT, Kind::Texture).unwrap();
        assert_eq!(used, other);
        assert_eq!((other.view.first_mip, other.view.first_slice), (1, 6));
        assert_eq!(other.view.components, [5, 4, 1, 0]);
        m.set(AT + 0x74, 3);
        assert!(Description::read(&m, AT, Kind::Texture).is_err());

        // A volume, also with thick tiles, and one level as a target.
        for tile in [4, 7] {
            let d = describe(&mut m, [2, 32, 32, 16, 3, 0x01a, 0], tile, Kind::Texture);
            assert_eq!((d.depth, d.layers), (16, 1));
            assert_eq!(d.size(2), [8, 8, 4]);
            let data: Vec<Vec<u8>> = (0..16u32)
                .map(|z| (0..4096).map(|i| (i * 3 + z * 17) as u8).collect())
                .collect();
            for (z, data) in data.iter().enumerate() {
                d.encode(&mut m, 0, z as u32, data).unwrap();
            }
            for (z, data) in data.iter().enumerate() {
                assert!(d.decode(&m, 0, z as u32).unwrap() == *data);
            }
            assert!(d.decode(&m, 1, 8).is_err());
        }
        for (offset, value) in [(0x74, 1), (0x78, 2), (0x7c, 1)] {
            m.set(AT + offset, value);
        }
        let d = Description::read(&m, AT, Kind::Color).unwrap();
        let view = d.view;
        assert_eq!((view.first_mip, view.mips), (1, 1));
        assert_eq!((view.first_slice, view.slices), (2, 1));
        assert!(Description::read(&m, 0x4fff_fff0, Kind::Color).is_err());
        m.set(AT + 0x24, 0x4fff_f800);
        let d = Description::read(&m, AT, Kind::Color).unwrap();
        assert!(d.decode(&m, 0, 0).is_err() && d.range(0).is_err());
    }

    #[test]
    fn rejects_formats_and_drops_useless_levels() {
        let mut m = Memory::new();
        let d = describe(&mut m, [1, 8, 4, 1, 6, 0x1a, 0], 2, Kind::Texture);
        assert_eq!((d.mips, d.view.mips), (4, 4));
        for format in [0, 0x81, 0x03, 0x81a, 0x334, 0x00d, 0x51a] {
            m.set(AT + 0x14, format);
            let result = Description::read(&m, AT, Kind::Texture);
            assert!(result.is_err(), "{format:x}");
        }
    }

    #[test]
    fn unpacks_blocks_the_host_cannot_have() {
        let mut m = Memory::new();
        // Seven texels are not whole blocks, so the result is the one of `rgba`.
        for format in [0x31, 0x32, 0x33] {
            let d = describe(&mut m, [1, 135, 71, 1, 2, format, 0], 4, Kind::Texture);
            assert_eq!(d.format, Format::Rgba8Unorm);
            for (i, at) in (IMAGE..d.range(1).unwrap().end).step_by(4).enumerate() {
                m.set(at, (i as u32 + 9).wrapping_mul(0x9e37_79b1));
            }
            for mip in 0..2 {
                let (_, _, expected) = rgba(&mut m, AT, mip, 0).unwrap();
                assert!(d.decode(&m, mip, 0).unwrap() == expected, "{format:x}");
            }
            assert!(d.encode(&mut m, 0, 0, &vec![0; d.bytes(0)]).is_err());
        }
        let d = describe(&mut m, [1, 8, 8, 1, 1, 0x235, 0], 16, Kind::Texture);
        assert_eq!(d.format, Format::Bc5RgSnorm);
        let d = d.decompressed();
        assert_eq!((d.format, d.bytes(0)), (Format::Rg8Snorm, 128));
        // Red: 127 and -127 with the indices 0 to 7. Green: -128 and 100, index 6 and 7.
        let mut block = vec![127, 0x81];
        block.extend_from_slice(&indices3(std::array::from_fn(|i| i as u64 % 8)));
        block.extend_from_slice(&[0x80, 100]);
        block.extend_from_slice(&indices3(std::array::from_fn(|i| [0, 6, 7, 2][i % 4])));
        m.put(IMAGE, &block).unwrap();
        let data = d.decode(&m, 0, 0).unwrap();
        let at = |x: usize, y: usize| [data[y * 16 + x * 2] as i8, data[y * 16 + x * 2 + 1] as i8];
        assert_eq!([at(0, 0), at(1, 0)], [[127, -127], [-127, -127]]);
        assert_eq!([at(2, 0), at(3, 0)], [[91, 127], [54, -82]]);
    }

    #[test]
    fn copies_of_the_memory_decode_the_same() {
        let mut m = Memory::new();
        for format in [0x01, 0x07, 0x08, 0x1a, 0x1b, 0x31, 0x33, 0x811] {
            for tile in [1, 2, 4] {
                let d = describe(&mut m, [5, 60, 36, 3, 3, format, 0], tile, Kind::Texture);
                let all = d.ranges().unwrap();
                for i in (all[0].start..all[2].end).step_by(4) {
                    m.set(i, i.wrapping_mul(0x9e37_79b9));
                }
                for (mip, slice) in [(0, 0), (0, 2), (1, 1), (2, 2)] {
                    let range = d.slice_range(mip, slice).unwrap();
                    let copy = m.view(range.start, range.len()).unwrap().to_vec();
                    let out = d.decode_copy(&copy, mip, slice).unwrap();
                    assert!(
                        out == d.decode(&m, mip, slice).unwrap(),
                        "{format:x} {tile}"
                    );
                    let short = &copy[..copy.len() - 1];
                    assert!(d.decode_copy(short, mip, slice).is_err());
                }
            }
        }
    }

    #[test]
    #[ignore = "speed measurement"]
    fn decode_speed() {
        let mut m = Memory::new();
        for (format, name) in [
            (0x01, "R8"),
            (0x07, "RG8"),
            (0x08, "RGB565"),
            (0x1a, "RGBA8"),
            (0x1b, "A2B10G10R10"),
            (0x31, "BC1"),
            (0x33, "BC3"),
            (0x811, "D24S8 depth"),
        ] {
            for tile in [2, 4] {
                let d = describe(
                    &mut m,
                    [1, 1024, 1024, 1, 1, format, 0],
                    tile,
                    Kind::Texture,
                );
                let len = d.range(0).unwrap().len();
                // Copies over more memory than the caches have.
                let copies = ((192 << 20) / len) as u32;
                for i in 0..copies {
                    m.fill(IMAGE + i * len as u32, len, 1).unwrap();
                }
                let mut out = vec![0; d.bytes(0)];
                let mut run = |many: bool, rounds: u32| {
                    let start = std::time::Instant::now();
                    for i in 0..rounds {
                        let mut d = d;
                        d.image.image += if many { i % copies * len as u32 } else { 0 };
                        d.decode_into(&m, 0, 0, 0, &mut out, d.row(0)).unwrap();
                    }
                    let time = start.elapsed().as_secs_f64() / f64::from(rounds);
                    (time * 1e6, len as f64 / time / 1e9)
                };
                let (warm, cold) = (run(false, 400), run(true, copies));
                println!(
                    "{name:12} mode {tile} warm {:7.1} us {:5.1} GB/s, cold {:7.1} us {:5.1} GB/s",
                    warm.0, warm.1, cold.0, cold.1
                );
            }
        }
        let start = std::time::Instant::now();
        for _ in 0..1_000_000 {
            std::hint::black_box(Description::read(&m, AT, Kind::Texture).unwrap());
        }
        println!("read {:.0} ns", start.elapsed().as_secs_f64() * 1e3);
    }
}
