//! GX2 surface layout, texture registers and samplers.
//!
//! References:
//! - Structures, enumerations and function signatures: the public homebrew headers
//!   https://github.com/devkitPro/wut/tree/master/include/gx2
//! - Register fields, and the pitch and height rules of each tile mode (see
//!   CB_COLOR0_SIZE): AMD Radeon R6xx/R7xx 3D Register Reference Guide, 2009,
//!   https://www.x.org/docs/AMD/old/R6xx_3D_Registers.pdf
//!
//! Measured on 1582 surface headers in the texture files of owner media, which carry
//! the results of the original layout code. The rules below reproduce all of them:
//! - The guide's configuration is 256-byte groups, 4 banks and 2 pipes.
//! - 2D tiled surfaces are aligned to one macro tile and at least 2 KiB, others to
//!   256 bytes.
//! - Mip levels, slices included, are padded to powers of two. Levels narrower or
//!   lower than a macro tile and all after them are 1D tiled.
//! - Swizzle bits 16 and up hold the first 1D tiled level of a 2D tiled surface, 13
//!   if there is none. Bits 8 to 10 are the swizzle proper. It is part of the
//!   offsets of 1D tiled levels, unless these start with level 1.
//!
//! Twelve headers also contain the texture registers and agree in the first four
//! words. All of this covers tile modes 2 and 4, one sample and formats of 1, 2, 4,
//! 8 and 16 bytes. The rest follows the guide or is marked as an assumption:
//! - The guide gives the pitch and height multiples of THIN2, THIN4 and THICK. Thick
//!   tiles hold four slices, so the slices are padded to four.
//! - 2B and 3B modes also swap banks at boundaries the guide leaves to a configuration
//!   register. They are laid out like 2D and 3D here, without swaps and extra padding.
//! - Small levels of a thick surface use the thick 1D mode.
//! - Multisample surfaces keep the 2D mode at any size, as the Evergreen guide
//!   excludes 1D modes for them.
//! - Rows of the special linear mode have no padding. Titles fill such surfaces with
//!   packed rows of 32, 128 and 133 elements.
//! - The register words of color and depth buffers are stored in the order of their
//!   register addresses. Their order in the structure is not documented.

use super::Memory;

const SURFACE_LEN: usize = 0x74;
const COLOR_BUFFER_LEN: usize = 0x9c;
const DEPTH_BUFFER_LEN: usize = 0xac;
const TEXTURE_LEN: usize = 0x9c;
const SAMPLER_LEN: usize = 12;

const GROUP_BYTES: u64 = 256;
const BANKS: u64 = 4;
const PIPES: u64 = 2;

const DIM_3D: u32 = 2;
const DIM_CUBE: u32 = 3;
const DIM_MSAA: u32 = 6;

pub(super) const TILE_DEFAULT: u32 = 0;
pub(super) const TILE_1D: u32 = 2;
const TILE_1D_THICK: u32 = 3;
pub(super) const TILE_2D: u32 = 4;
const TILE_LINEAR_SPECIAL: u32 = 16;

const USE_DEPTH: u32 = 4;
const NO_1D_LEVEL: u32 = 13;
const SWIZZLE_SHIFT: u32 = 8;
const SWIZZLE_BITS: u32 = 7 << SWIZZLE_SHIFT;

/// Handles the functions of this module, `None` for all others.
///
/// GX2InitSamplerLOD takes its arguments in floating point registers and is not handled
/// here. GX2CopySurface is in tiles.rs.
pub(super) fn call(name: &str, args: [u32; 8], m: &mut Memory) -> Option<Result<u32, String>> {
    let [a, b, c, d, e, ..] = args;
    Some(
        match name {
            "GX2CalcSurfaceSizeAndAlignment" => calc_surface(m, a),
            "GX2SetSurfaceSwizzle" => set_swizzle(m, a, b),
            "GX2GetSurfaceSwizzle" => {
                return Some(
                    check(a, SURFACE_LEN)
                        .map(|()| (m.word(a + 0x34) & SWIZZLE_BITS) >> SWIZZLE_SHIFT),
                );
            }
            "GX2InitTextureRegs" => init_texture(m, a),
            "GX2InitColorBufferRegs" => init_color(m, a),
            "GX2InitDepthBufferRegs" => init_depth(m, a),
            // Hierarchical depth only speeds up drawing.
            "GX2InitDepthBufferHiZEnable" => check(a, DEPTH_BUFFER_LEN).map(|()| {
                let info = m.word(a + DEPTH_INFO) & !TILE_SURFACE_ENABLE;
                m.set(a + DEPTH_INFO, info | u32::from(b != 0) << 25);
            }),
            // Not declared in the headers. Assumed to be the size of a texel. Whether
            // it counts texels or blocks of a compressed format is not known.
            "GX2GetSurfaceFormatBits" => {
                return Some(match element(a) {
                    Ok((bytes, 1)) => Ok(bytes as u32 * 8),
                    Ok(_) => Err(format!("size of a texel of format {a:x} is not known")),
                    Err(e) => Err(e),
                });
            }
            // Not declared in the headers. Assumed from their names: the pitch in elements
            // and the bytes of a slice of a level, and the swizzle that is part of the
            // address of a level with macro tiles.
            "GX2GetSurfaceMipPitch"
            | "GX2GetSurfaceMipSliceSize"
            | "GX2GetSurfaceSwizzleOffset" => {
                return Some(mip_info(m, name, a, b));
            }
            // The argument is a format, or a structure that has one.
            "GX2SurfaceIsCompressed" => {
                let format = if a > 0xffff { m.word(a + 0x14) } else { a };
                return Some(Ok(u32::from((0x31..=0x35).contains(&(format & 0x3f)))));
            }
            "GX2CalcDepthBufferHiZInfo" => depth_info(m, a, b, c),
            "GX2CalcColorBufferAuxInfo" => color_info(m, a, b, c),
            "GX2CalcTVSize" => scan_size(m, tv_size(a), [b, c, d, e]),
            "GX2CalcDRCSize" => scan_size(m, drc_size(a), [b, c, d, e]),
            "GX2InitSampler" => init_sampler(m, a, b, c),
            "GX2InitSamplerClamping" => {
                sampler_fields(m, a, &[(b, 0, 3, 7), (c, 3, 3, 7), (d, 6, 3, 7)])
            }
            // The guide reserves bits 19 to 21. Assumed to hold the ratio.
            "GX2InitSamplerXYFilter" => {
                sampler_fields(m, a, &[(b, 9, 3, 2), (c, 12, 3, 2), (d, 19, 3, 4)])
            }
            "GX2InitSamplerZMFilter" => sampler_fields(m, a, &[(b, 15, 2, 2), (c, 17, 2, 2)]),
            "GX2InitSamplerBorderType" => sampler_fields(m, a, &[(b, 22, 2, 3)]),
            "GX2InitSamplerDepthCompare" => sampler_fields(m, a, &[(b, 26, 3, 7)]),
            _ => return None,
        }
        .map(|()| 0),
    )
}

fn mip_info(m: &mut Memory, name: &str, addr: u32, level: u32) -> Result<u32, String> {
    let surface = Surface::read(m, addr)?;
    let size = surface.level(level)?;
    // The first level may have any pitch.
    let pitch = match m.word(addr + 0x3c) {
        own if level == 0 && own != 0 => own,
        _ => size.pitch,
    };
    Ok(match name {
        "GX2GetSurfaceMipPitch" => pitch,
        "GX2GetSurfaceMipSliceSize" => pitch * size.lines * size.bytes * size.samples,
        _ if mode(size.tile).is_some_and(|mode| mode.macro_tiled) => surface.swizzle & SWIZZLE_BITS,
        _ => 0,
    })
}

fn check(addr: u32, len: usize) -> Result<(), String> {
    if addr % 4 != 0 || !Memory::range(addr, len) {
        return Err(format!("invalid structure address {addr:08x}"));
    }
    Ok(())
}

/// Properties of a tile mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Mode {
    pub(super) tiled: bool,
    pub(super) macro_tiled: bool,
    /// Tiles of 8x8 elements in a macro tile, 0 by 0 without macro tiles.
    pub(super) columns: usize,
    pub(super) rows: usize,
    /// Slices in a tile.
    pub(super) thickness: usize,
    /// 3D modes move the pipes from slice to slice, too.
    pub(super) volume: bool,
}

/// None for unknown modes and for the default, which stands for another one.
pub(super) fn mode(tile: u32) -> Option<Mode> {
    let factor = match tile {
        5 | 9 => 2,
        6 | 10 => 4,
        _ => 1,
    };
    let macro_tiled = (TILE_2D..TILE_LINEAR_SPECIAL).contains(&tile);
    if tile == TILE_DEFAULT || tile > TILE_LINEAR_SPECIAL {
        return None;
    }
    Some(Mode {
        tiled: macro_tiled || matches!(tile, TILE_1D | TILE_1D_THICK),
        macro_tiled,
        columns: if macro_tiled { 4 / factor } else { 0 },
        rows: if macro_tiled { 2 * factor } else { 0 },
        thickness: if matches!(tile, 3 | 7 | 11 | 13 | 15) {
            4
        } else {
            1
        },
        volume: matches!(tile, 12..=15),
    })
}

/// The part of GX2Surface that determines its layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Surface {
    pub(super) dim: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth: u32,
    pub(super) levels: u32,
    pub(super) format: u32,
    pub(super) aa: u32,
    pub(super) usage: u32,
    pub(super) tile: u32,
    pub(super) swizzle: u32,
}

/// One mip level, in elements. A compressed block is one element.
pub(super) struct Level {
    pub(super) tile: u32,
    /// Size of an element of one sample.
    pub(super) bytes: u32,
    pub(super) samples: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) slices: u32,
    pub(super) pitch: u32,
    /// Height with padding.
    pub(super) lines: u32,
    /// Slices with padding.
    planes: u32,
    alignment: u64,
}

#[derive(Debug, PartialEq)]
struct Layout {
    tile: u32,
    /// In elements. A compressed block is one element.
    pitch: u32,
    alignment: u32,
    image_size: u32,
    mip_size: u32,
    first_1d_level: u32,
    /// Level 1 relative to the image, then levels 2 and up relative to the mipmaps.
    offsets: [u32; 13],
}

impl Surface {
    pub(super) fn read(m: &mut Memory, addr: u32) -> Result<Self, String> {
        check(addr, SURFACE_LEN)?;
        Ok(Self::parse(|offset| m.word(addr + offset)))
    }

    /// Takes the words of a GX2Surface by their offset.
    pub(super) fn parse(mut word: impl FnMut(u32) -> u32) -> Self {
        Self {
            dim: word(0),
            width: word(4),
            height: word(8).max(1),
            depth: word(0xc).max(1),
            levels: word(0x10).max(1),
            format: word(0x14),
            aa: word(0x18),
            usage: word(0x1c),
            tile: word(0x30),
            swizzle: word(0x34),
        }
    }

    pub(super) fn level(&self, level: u32) -> Result<Level, String> {
        let (bytes, block) = element(self.format)?;
        let sizes = [self.width, self.height, self.depth];
        if self.dim > 7
            || sizes.iter().any(|s| !(1..=8192).contains(s))
            || self.levels > 14
            || self.aa > 3
            || self.aa != 0 && self.levels > 1
            || self.dim == DIM_CUBE && self.depth % 6 != 0
        {
            return Err(format!(
                "invalid surface {}x{}x{}, dimension {}, {} levels, AA {}",
                self.width, self.height, self.depth, self.dim, self.levels, self.aa
            ));
        }
        if level >= self.levels {
            return Err(format!("surface has no level {level}"));
        }
        let samples = 1 << self.aa;
        let size = |full: u32| (full >> level).max(1);
        let slices = if self.dim == DIM_3D {
            size(self.depth)
        } else {
            self.depth
        };
        let extent = [size(self.width), size(self.height), slices];
        let padded = if level > 0 {
            extent.map(u32::next_power_of_two)
        } else {
            extent
        };
        let x = u64::from(padded[0].div_ceil(block));
        let y = u64::from(padded[1].div_ceil(block));
        let mut tile = self.tile;
        let mut rules = Rules::new(tile, bytes * samples)?;
        if samples > 1 && rules.thickness > 1 {
            return Err("multisample surface with thick tiles".into());
        }
        // Assumption for the default mode: programs read the choice back from the
        // structure, which then has one of the other modes. Textures of retail titles
        // that leave the choice to the library have 2D tiles also if they are smaller
        // than a macro tile. Volumes were not seen.
        if rules.macro_tiled && (level > 0 || tile == TILE_DEFAULT) {
            tile = match () {
                () if level == 0 && rules.thickness == 1 => TILE_2D,
                () if rules.holds(x, y) || samples > 1 => tile.max(TILE_2D),
                () if rules.thickness > 1 => TILE_1D_THICK,
                () => TILE_1D,
            };
            rules = Rules::new(tile, bytes * samples)?;
        }
        Ok(Level {
            tile,
            bytes: bytes as u32,
            samples: samples as u32,
            width: extent[0].div_ceil(block),
            height: extent[1].div_ceil(block),
            slices,
            pitch: x.next_multiple_of(rules.pitch) as u32,
            lines: y.next_multiple_of(rules.height) as u32,
            planes: padded[2].next_multiple_of(rules.thickness),
            alignment: rules.alignment,
        })
    }

    fn layout(&self) -> Result<Layout, String> {
        let first = self.level(0)?;
        let macro_tiled = mode(first.tile).is_some_and(|mode| mode.macro_tiled);
        let mut layout = Layout {
            tile: first.tile,
            pitch: first.pitch,
            alignment: word(first.alignment)?,
            image_size: 0,
            mip_size: 0,
            first_1d_level: if macro_tiled { NO_1D_LEVEL } else { 0 },
            offsets: [0; 13],
        };
        let mut offset = 0u64;
        for level in 0..self.levels {
            let size = self.level(level)?;
            if macro_tiled && size.tile != first.tile && layout.first_1d_level == NO_1D_LEVEL {
                layout.first_1d_level = level;
                if level > 1 {
                    offset += u64::from(self.swizzle & SWIZZLE_BITS);
                }
            }
            let len = [
                size.pitch,
                size.lines,
                size.planes,
                size.bytes * size.samples,
            ]
            .into_iter()
            .map(u64::from)
            .product::<u64>()
            .next_multiple_of(GROUP_BYTES);
            if level == 0 {
                layout.image_size = word(len)?;
                if self.levels > 1 {
                    layout.offsets[0] = layout.image_size;
                }
            } else {
                if level > 1 {
                    layout.offsets[level as usize - 1] = word(offset)?;
                }
                offset += len;
            }
        }
        layout.mip_size = word(offset)?;
        Ok(layout)
    }
}

fn word(value: u64) -> Result<u32, String> {
    u32::try_from(value).map_err(|_| "surface is too large".into())
}

/// Multiples a level is padded to, in elements, and the address alignment.
struct Rules {
    macro_tiled: bool,
    pitch: u64,
    height: u64,
    thickness: u32,
    alignment: u64,
}

impl Rules {
    /// `bytes` is the size of an element with all of its samples.
    fn new(tile: u32, bytes: u64) -> Result<Self, String> {
        let kind = if tile == TILE_DEFAULT { TILE_2D } else { tile };
        let mode = mode(kind).ok_or_else(|| format!("tile mode {tile} is not supported"))?;
        let (pitch, height) = if mode.macro_tiled {
            (
                (GROUP_BYTES * BANKS / (8 * bytes)).max(8 * mode.columns as u64),
                8 * mode.rows as u64,
            )
        } else if mode.tiled {
            ((GROUP_BYTES / (8 * bytes)).max(8), 8)
        } else if tile == TILE_LINEAR_SPECIAL {
            (1, 1)
        } else {
            ((GROUP_BYTES / bytes).max(64), 1)
        };
        Ok(Self {
            macro_tiled: mode.macro_tiled,
            pitch,
            height,
            thickness: mode.thickness as u32,
            alignment: if mode.macro_tiled {
                (pitch * height * bytes * mode.thickness as u64).max(GROUP_BYTES * BANKS * PIPES)
            } else {
                GROUP_BYTES
            },
        })
    }

    /// Whether a level fills at least one tile of this mode.
    fn holds(&self, x: u64, y: u64) -> bool {
        x >= self.pitch && y >= self.height
    }
}

/// Bytes per element and texels along an element's edge.
pub(super) fn element(format: u32) -> Result<(u64, u32), String> {
    Ok(match format & 0xff {
        0x01 | 0x02 => (1, 1),
        0x05..=0x08 | 0x0a..=0x0c => (2, 1),
        0x0d..=0x11 | 0x16 | 0x19..=0x1b => (4, 1),
        0x1c..=0x20 => (8, 1),
        0x22 | 0x23 => (16, 1),
        0x31 | 0x34 => (8, 4),
        0x32 | 0x33 | 0x35 => (16, 4),
        _ => return Err(format!("surface format {format:x} is not supported")),
    })
}

fn calc_surface(m: &mut Memory, addr: u32) -> Result<(), String> {
    let surface = Surface::read(m, addr)?;
    // GX2_SURFACE_FORMAT_INVALID denotes an unconfigured surface.
    // No image or mip storage can be assigned until a format is selected.
    if surface.format == 0 {
        for field in [0x20, 0x28, 0x38, 0x3c] {
            m.set(addr + field, 0)
        }
        return Ok(());
    }
    store_layout(m, addr, &surface)
}

fn store_layout(m: &mut Memory, addr: u32, surface: &Surface) -> Result<(), String> {
    let layout = surface.layout()?;
    let swizzle = surface.swizzle & 0xffff | layout.first_1d_level << 16;
    for (offset, value) in [
        (0x20, layout.image_size),
        (0x28, layout.mip_size),
        (0x30, layout.tile),
        (0x34, swizzle),
        (0x38, layout.alignment),
        (0x3c, layout.pitch),
    ] {
        m.set(addr + offset, value);
    }
    for (index, offset) in layout.offsets.into_iter().enumerate() {
        m.set(addr + 0x40 + index as u32 * 4, offset);
    }
    Ok(())
}

/// Sets the swizzle and the level offsets that contain it. Assumptions: the argument
/// is the plain number from 0 to 7, and the image pointers do not change. The
/// renderer has to take the swizzle from the structure.
fn set_swizzle(m: &mut Memory, addr: u32, swizzle: u32) -> Result<(), String> {
    if swizzle > 7 {
        return Err(format!("invalid surface swizzle {swizzle:x}"));
    }
    let mut surface = Surface::read(m, addr)?;
    surface.swizzle = surface.swizzle & !SWIZZLE_BITS | swizzle << SWIZZLE_SHIFT;
    store_layout(m, addr, &surface)
}

/// Fills SQ_TEX_RESOURCE words 0, 1, 4, 5 and 6. The two address words are missing
/// from the structure.
fn init_texture(m: &mut Memory, addr: u32) -> Result<(), String> {
    check(addr, TEXTURE_LEN)?;
    let surface = Surface::read(m, addr)?;
    surface.layout()?;
    let (_, block) = element(surface.format)?;
    let tile = match surface.tile {
        TILE_DEFAULT => return Err("texture has no tile mode yet".into()),
        TILE_LINEAR_SPECIAL => 0,
        tile => tile,
    };
    let mut pitch = m.word(addr + 0x3c).saturating_mul(block);
    if surface.tile == TILE_LINEAR_SPECIAL {
        // The GPU does not use these, but the field has to hold something.
        pitch = pitch.saturating_add(7) & !7;
    }
    if pitch < surface.width || pitch > 8 << 11 || pitch % 8 != 0 {
        return Err(format!("invalid texture pitch {pitch}"));
    }
    let multisample = matches!(surface.dim, DIM_MSAA | 7);
    if multisample != (surface.aa != 0) {
        return Err(format!(
            "texture dimension {} with AA {}",
            surface.dim, surface.aa
        ));
    }
    let [first_level, mut levels, first_slice, mut slices] =
        [0x74, 0x78, 0x7c, 0x80].map(|offset| m.word(addr + offset));
    if levels == 0 {
        // Assumption: programs that leave a count out mean all that remain.
        levels = surface.levels.saturating_sub(first_level);
    }
    if slices == 0 {
        slices = surface.depth.saturating_sub(first_slice);
    }
    let last_level = first_level.saturating_add(levels);
    let last_slice = first_slice.saturating_add(slices);
    if levels == 0 || last_level > 16 || slices == 0 || last_slice > 8192 {
        return Err(format!(
            "invalid texture view, levels {first_level}+{levels}, slices {first_slice}+{slices}"
        ));
    }
    let select = m.word(addr + 0x84).to_be_bytes();
    if select.iter().any(|&s| s > 5) {
        return Err(format!("invalid component selection {select:x?}"));
    }
    // Assumption for cubes: the guide does not say whether they count in faces.
    let depth = match surface.dim {
        DIM_CUBE => surface.depth / 6 - 1,
        _ => surface.depth - 1,
    };
    let word0 = surface.dim
        | tile << 3
        | u32::from(surface.usage & USE_DEPTH != 0) << 7
        | (pitch / 8 - 1) << 8
        | (surface.width - 1) << 19;
    let word1 = (surface.height - 1) | depth << 13 | (surface.format & 0x3f) << 26;
    // The upper format bits: integer, signed, sRGB and float. The last one is assumed
    // to select SQ_NUM_FORMAT_SCALED.
    let kind = surface.format >> 8;
    let signed = if kind & 2 != 0 { 0x55 } else { 0 };
    let number = kind & 1 | (kind >> 3 & 1) << 1;
    // Endian swap stays off. Guest data is big-endian for every element size.
    let mut word4 = signed | number << 8 | (kind >> 2 & 1) << 11 | 2 << 14 | first_level << 28;
    for (index, select) in select.into_iter().enumerate() {
        word4 |= u32::from(select) << (16 + 3 * index);
    }
    // Assumption: multisample textures, which have one level, give the logarithm of
    // their samples in place of the last level.
    let last_level = if multisample {
        surface.aa
    } else {
        last_level - 1
    };
    let word5 = last_level | first_slice << 4 | (last_slice - 1) << 17;
    // Valid texture. Bit 4 is reserved in the guide and set in every measured header.
    // Some also have PERF_MODULATION at 7.
    let word6 = 2 << 30 | 1 << 4;
    for (index, value) in [word0, word1, word4, word5, word6].into_iter().enumerate() {
        m.set(addr + 0x88 + index as u32 * 4, value);
    }
    Ok(())
}

/// Offset of the word with DB_DEPTH_INFO, see `init_depth`.
const DEPTH_INFO: u32 = 0x98;
const TILE_SURFACE_ENABLE: u32 = 1 << 25;

/// PITCH_TILE_MAX and SLICE_TILE_MAX, SLICE_START and SLICE_MAX of the viewed level.
fn target_words(m: &mut Memory, addr: u32, surface: &Surface) -> Result<[u32; 2], String> {
    surface.layout()?;
    let [level, first, count] = [0x74, 0x78, 0x7c].map(|offset| m.word(addr + offset));
    let level = surface.level(level)?;
    let last = first.saturating_add(count.max(1) - 1);
    let tiles = level.pitch * level.lines.next_multiple_of(8) / 64;
    Ok([
        (level.pitch.div_ceil(8) - 1) & 0x3ff | (tiles.max(1) - 1) << 10,
        first & 0x7ff | (last & 0x7ff) << 13,
    ])
}

/// Hardware array mode of a level. The special linear mode is the general one.
fn array_mode(tile: u32) -> u32 {
    if tile == TILE_LINEAR_SPECIAL { 0 } else { tile }
}

/// CB_COLOR_SIZE, VIEW, INFO and MASK. The last word stays zero.
fn init_color(m: &mut Memory, addr: u32) -> Result<(), String> {
    check(addr, COLOR_BUFFER_LEN)?;
    let surface = Surface::read(m, addr)?;
    let [size, view] = target_words(m, addr, &surface)?;
    let tile = surface.level(m.word(addr + 0x74))?.tile;
    let (number, blend) = match surface.format >> 8 {
        // Clamped to the range of the target.
        0 => (0, 1 << 20),
        2 => (1, 1 << 20),
        4 => (6, 1 << 20),
        // Without blending.
        1 => (4, 1 << 22),
        3 => (5, 1 << 22),
        _ => (7, 0),
    };
    let info = (surface.format & 0x3f) << 2 | array_mode(tile) << 8 | number << 12 | blend;
    for (index, value) in [size, view, info, 0, 0].into_iter().enumerate() {
        m.set(addr + 0x88 + index as u32 * 4, value);
    }
    Ok(())
}

/// DB_DEPTH_SIZE, VIEW and INFO, DB_HTILE_SURFACE, DB_PRELOAD_CONTROL,
/// DB_PREFETCH_LIMIT and PA_SU_POLY_OFFSET_DB_FMT_CNTL.
fn init_depth(m: &mut Memory, addr: u32) -> Result<(), String> {
    check(addr, DEPTH_BUFFER_LEN)?;
    let surface = Surface::read(m, addr)?;
    let [size, view] = target_words(m, addr, &surface)?;
    let level = surface.level(m.word(addr + 0x74))?;
    // DB_DEPTH_INFO format, then depth bits (negative) and whether it is a float.
    let (format, offset) = match surface.format & 0x3f {
        0x05 => (1, 0xf0),
        0x11 if surface.format >> 8 == 8 => (3, 0xe8),
        0x11 => (2, 0xe8),
        0x0e => (6, 0xe9 | 1 << 8),
        0x1c => (7, 0xe9 | 1 << 8),
        _ => (0, 0),
    };
    let info = format | array_mode(level.tile) << 15;
    let lines = level.lines.div_ceil(8) - 1;
    for (index, value) in [size, view, info, 3, 0, lines, offset]
        .into_iter()
        .enumerate()
    {
        m.set(addr + 0x90 + index as u32 * 4, value);
    }
    Ok(())
}

/// Stores a size and an alignment if the caller asks for them.
fn store_info(m: &mut Memory, targets: [u32; 2], values: [u32; 2]) -> Result<(), String> {
    for (target, value) in targets.into_iter().zip(values) {
        if target != 0 {
            check(target, 4)?;
            m.set(target, value);
        }
    }
    Ok(())
}

/// One word per 8x8 texels (AMD Evergreen/Cayman programming guide, 7.3), padded to
/// 64x64. Nothing reads this memory here, so only its presence matters.
fn depth_info(m: &mut Memory, addr: u32, size: u32, alignment: u32) -> Result<(), String> {
    check(addr, DEPTH_BUFFER_LEN)?;
    let surface = Surface::read(m, addr)?;
    let layout = surface.layout()?;
    let blocks = u64::from(layout.pitch.div_ceil(64)) * u64::from(surface.height.div_ceil(64));
    let len = (blocks * 256 * u64::from(surface.depth)).next_multiple_of(2048);
    store_info(m, [size, alignment], [word(len)?, 2048])
}

/// Room for sample masks. The guide gives 4 bits per 8x8 texels for the coverage
/// masks. The fragment masks hold the number of a color for each sample, which is an
/// assumption: 1 bit with two samples and 2 with four, padded to bytes, and 3 with
/// eight, padded to 4 bits for each sample. Titles fill the fast memory to its end, so
/// more than this is too much for them.
fn color_info(m: &mut Memory, addr: u32, size: u32, alignment: u32) -> Result<(), String> {
    let surface = Surface::read(m, addr)?;
    let layout = surface.layout()?;
    let len = if surface.aa == 0 {
        0
    } else {
        let blocks =
            u64::from(layout.pitch.div_ceil(128)) * u64::from(surface.height.div_ceil(128));
        let texel = if surface.aa == 3 { 4 } else { 1 };
        blocks * (128 + 128 * 128 * texel) * u64::from(surface.depth)
    };
    let len = len.next_multiple_of(2048);
    store_info(m, [size, alignment], [word(len)?, 2048])
}

fn tv_size(mode: u32) -> Result<(u32, u32), String> {
    match mode {
        1 => Ok((640, 480)),
        2 => Ok((854, 480)),
        3 => Ok((1280, 720)),
        5 => Ok((1920, 1080)),
        _ => Err(format!("invalid TV mode {mode}")),
    }
}

fn drc_size(mode: u32) -> Result<(u32, u32), String> {
    match mode {
        1 | 2 => Ok((854, 480)),
        _ => Err(format!("invalid GamePad mode {mode}")),
    }
}

/// Width and height of the scan buffers of the TV or the GamePad.
pub(super) fn scan_extent(tv: bool, mode: u32) -> Result<(u32, u32), String> {
    if tv { tv_size(mode) } else { drc_size(mode) }
}

fn scan_surface((width, height): (u32, u32), format: u32) -> Surface {
    Surface {
        dim: 1,
        width,
        height,
        depth: 1,
        levels: 1,
        format,
        aa: 0,
        usage: 0,
        tile: TILE_2D,
        swizzle: 0,
    }
}

/// The scan buffer at an address as a GX2ColorBuffer. It has the tile mode that its size
/// is computed with. A title that draws to it takes this mode from the structure, but has
/// its own idea of the pitch, so all of the words have to agree.
pub(super) fn scan_buffer(
    size: (u32, u32),
    format: u32,
    image: u32,
) -> Result<[u32; 0x9c / 4], String> {
    let layout = scan_surface(size, format).layout()?;
    let mut words = [0; 0x9c / 4];
    for (at, value) in [
        (0, 1),
        (4, size.0),
        (8, size.1),
        (0xc, 1),
        (0x10, 1),
        (0x14, format),
        (0x1c, 2),
        (0x20, layout.image_size),
        (0x24, image),
        (0x30, layout.tile),
        (0x34, layout.first_1d_level << 16),
        (0x38, layout.alignment),
        (0x3c, layout.pitch),
        (0x7c, 1),
    ] {
        words[at / 4] = value;
    }
    Ok(words)
}

/// Size of all scan buffers. The purpose of the second result is not documented.
fn scan_size(
    m: &mut Memory,
    size: Result<(u32, u32), String>,
    [format, count, out, unknown]: [u32; 4],
) -> Result<(), String> {
    if !(1..=4).contains(&count) {
        return Err(format!("invalid number of scan buffers {count}"));
    }
    let len = u64::from(scan_surface(size?, format).layout()?.image_size) * u64::from(count);
    check(out, 4)?;
    store_info(m, [out, unknown], [word(len)?, 0])
}

/// Same clamping and filter in all directions, no mipmaps, full level range.
fn init_sampler(m: &mut Memory, addr: u32, clamp: u32, filter: u32) -> Result<(), String> {
    check(addr, SAMPLER_LEN)?;
    if clamp > 7 || filter > 2 {
        return Err(format!("invalid sampler clamp {clamp}, filter {filter}"));
    }
    m.set(
        addr,
        clamp | clamp << 3 | clamp << 6 | filter << 9 | filter << 12,
    );
    m.set(addr + 4, 0x3ff << 10);
    // Assumption: TYPE marks a valid sampler. The guide only gives its position.
    m.set(addr + 8, 1 << 31);
    Ok(())
}

/// Replaces fields of SQ_TEX_SAMPLER_WORD0: value, shift, width and largest value.
/// The enumerations have the values of the hardware.
fn sampler_fields(
    m: &mut Memory,
    addr: u32,
    fields: &[(u32, u32, u32, u32)],
) -> Result<(), String> {
    check(addr, SAMPLER_LEN)?;
    let mut word = m.word(addr);
    for &(value, shift, width, max) in fields {
        if value > max {
            return Err(format!("invalid sampler setting {value}"));
        }
        word = word & !(((1 << width) - 1) << shift) | value << shift;
    }
    m.set(addr, word);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const AT: u32 = 0x1000_0000;
    const TILE_LINEAR_ALIGNED: u32 = 1;
    const RGBA8: u32 = 0x1a;
    const BC1: u32 = 0x31;
    const BC3: u32 = 0x33;

    fn surface(width: u32, height: u32, format: u32, levels: u32) -> Surface {
        Surface {
            dim: 1,
            width,
            height,
            depth: 1,
            levels,
            format,
            aa: 0,
            usage: 1,
            tile: TILE_2D,
            swizzle: 0,
        }
    }

    fn store(m: &mut Memory, s: &Surface) {
        for (offset, value) in [
            (0, s.dim),
            (4, s.width),
            (8, s.height),
            (0xc, s.depth),
            (0x10, s.levels),
            (0x14, s.format),
            (0x18, s.aa),
            (0x1c, s.usage),
            (0x30, s.tile),
            (0x34, s.swizzle),
        ] {
            m.set(AT + offset, value);
        }
    }

    fn run(m: &mut Memory, name: &str, args: &[u32]) -> Result<u32, String> {
        let mut all = [0; 8];
        all[..args.len()].copy_from_slice(args);
        let result = call(name, all, m).expect("handled");
        assert_eq!(m.fault, None);
        result
    }

    #[test]
    fn pads_to_the_documented_multiples() {
        // Bytes per element, then pitch and alignment for the modes 1, 2 and 4.
        for (format, linear, small, large) in [
            (0x01, 256, 32, (128, 2048)),
            (0x08, 128, 16, (64, 2048)),
            (RGBA8, 64, 8, (32, 2048)),
            (0x1f, 64, 8, (32, 4096)),
            (0x22, 64, 8, (32, 8192)),
        ] {
            for (tile, pitch, height, alignment) in [
                (TILE_LINEAR_ALIGNED, linear, 1, 256),
                (TILE_1D, small, 8, 256),
                (TILE_2D, large.0, 16, large.1),
            ] {
                let s = Surface {
                    tile,
                    ..surface(1, 1, format, 1)
                };
                let layout = s.layout().unwrap();
                assert_eq!((layout.pitch, layout.alignment), (pitch, alignment));
                let bytes = element(format).unwrap().0 as u32;
                assert_eq!(layout.image_size, pitch * height * bytes);
                let wider = Surface {
                    width: pitch + 1,
                    ..s
                };
                assert_eq!(wider.layout().unwrap().pitch, pitch * 2);
            }
        }
    }

    #[test]
    fn places_mip_levels() {
        // 300x200 in 4x4 blocks of 8 bytes: 75x50, then powers of two.
        let mut s = surface(300, 200, BC1, 6);
        s.swizzle = 0x500;
        let layout = s.layout().unwrap();
        assert_eq!(layout.pitch, 96);
        assert_eq!(layout.image_size, 96 * 64 * 8);
        // Level 1 is 256x128, 64x32 blocks. Level 2 is 128x64, 32x16 blocks and the
        // last to fill a macro tile. Then 16x8, 8x4 and 4x2 blocks in 8x8 tiles.
        let level2 = 64 * 32 * 8;
        let level3 = level2 + 32 * 16 * 8 + 0x500;
        let level4 = level3 + 16 * 8 * 8;
        let level5 = level4 + 8 * 8 * 8;
        assert_eq!(
            layout.offsets[..6],
            [layout.image_size, level2, level3, level4, level5, 0]
        );
        assert_eq!(layout.mip_size, level5 + 8 * 8 * 8);
        assert_eq!(layout.first_1d_level, 3);

        // The swizzle is absent if level 1 is the first small one.
        let mut s = surface(32, 32, RGBA8, 3);
        s.swizzle = 0x700;
        let layout = s.layout().unwrap();
        assert_eq!(layout.first_1d_level, 1);
        assert_eq!(layout.offsets[..3], [0x1000, 0x400, 0]);
        assert_eq!(layout.mip_size, 0x500);
    }

    #[test]
    fn pads_the_slices_of_mip_levels() {
        let cube = Surface {
            dim: DIM_CUBE,
            depth: 6,
            tile: TILE_1D,
            ..surface(16, 16, RGBA8, 2)
        };
        let layout = cube.layout().unwrap();
        assert_eq!(layout.image_size, 16 * 16 * 4 * 6);
        assert_eq!(layout.mip_size, 8 * 8 * 4 * 8);
        let volume = Surface {
            dim: DIM_3D,
            depth: 16,
            ..cube
        };
        assert_eq!(volume.layout().unwrap().mip_size, 8 * 8 * 4 * 8);
        assert!(Surface { depth: 5, ..cube }.layout().is_err());
    }

    #[test]
    fn writes_the_layout_into_the_structure() {
        let mut m = Memory::new();
        let mut s = surface(64, 64, RGBA8, 4);
        s.tile = TILE_DEFAULT;
        store(&mut m, &s);
        m.set(AT + 0x24, 0x1234_0000);
        run(&mut m, "GX2CalcSurfaceSizeAndAlignment", &[AT]).unwrap();
        let fields = [0x20, 0x24, 0x28, 0x30, 0x34, 0x38, 0x3c].map(|o| m.word(AT + o));
        // Levels of 32x32, 16x16 and 8x8. The first one fills a macro tile.
        assert_eq!(
            fields,
            [0x4000, 0x1234_0000, 0x1500, 4, 0x2_0000, 0x800, 64]
        );
        assert_eq!(
            [0x40, 0x44, 0x48].map(|o| m.word(AT + o)),
            [0x4000, 0x1000, 0x1400]
        );

        run(&mut m, "GX2SetSurfaceSwizzle", &[AT, 3]).unwrap();
        assert_eq!(run(&mut m, "GX2GetSurfaceSwizzle", &[AT]), Ok(3));
        assert_eq!(m.word(AT + 0x34), 0x2_0300);
        assert_eq!([0x44, 0x48].map(|o| m.word(AT + o)), [0x1300, 0x1700]);
        // Setting it again must not add up.
        run(&mut m, "GX2SetSurfaceSwizzle", &[AT, 0]).unwrap();
        assert_eq!([0x44, 0x48].map(|o| m.word(AT + o)), [0x1000, 0x1400]);
        assert!(run(&mut m, "GX2SetSurfaceSwizzle", &[AT, 8]).is_err());

        // Smaller than a macro tile.
        s.width = 16;
        store(&mut m, &s);
        run(&mut m, "GX2CalcSurfaceSizeAndAlignment", &[AT]).unwrap();
        assert_eq!((m.word(AT + 0x30), m.word(AT + 0x34)), (4, 0x1_0000));
    }

    #[test]
    fn encodes_texture_registers() {
        let mut m = Memory::new();
        let mut s = surface(256, 128, BC3 | 0x400, 5);
        store(&mut m, &s);
        run(&mut m, "GX2CalcSurfaceSizeAndAlignment", &[AT]).unwrap();
        for (offset, value) in [
            (0x74, 1),
            (0x78, 3),
            (0x7c, 0),
            (0x80, 1),
            (0x84, 0x0201_0005),
        ] {
            m.set(AT + offset, value);
        }
        let words = |m: &mut Memory| [0, 1, 2, 3, 4].map(|i| m.word(AT + 0x88 + i * 4));
        run(&mut m, "GX2InitTextureRegs", &[AT]).unwrap();
        // 64 blocks of pitch are 256 texels, 32 units of 8.
        let expected = [
            1 | 4 << 3 | 31 << 8 | 255 << 19,
            127 | 0x33 << 26,
            1 << 11 | 2 << 14 | 2 << 16 | 1 << 19 | 5 << 25 | 1 << 28,
            3,
            0x8000_0010,
        ];
        assert_eq!(words(&mut m), expected);

        // An array of signed integers, linear, second and third slice.
        s = Surface {
            dim: 5,
            depth: 4,
            levels: 1,
            tile: TILE_LINEAR_SPECIAL,
            ..surface(100, 10, 0x31a, 1)
        };
        store(&mut m, &s);
        run(&mut m, "GX2CalcSurfaceSizeAndAlignment", &[AT]).unwrap();
        for (offset, value) in [(0x74, 0), (0x78, 1), (0x7c, 1), (0x80, 2), (0x84, 0x10203)] {
            m.set(AT + offset, value);
        }
        run(&mut m, "GX2InitTextureRegs", &[AT]).unwrap();
        let expected = words(&mut m);
        // Without counts, the second to fourth slice.
        for offset in [0x10, 0x78, 0x80] {
            m.set(AT + offset, 0);
        }
        run(&mut m, "GX2InitTextureRegs", &[AT]).unwrap();
        let mut all = expected;
        all[3] = 1 << 4 | 3 << 17;
        assert_eq!(words(&mut m), all);
        for (offset, value) in [(0x74, 1), (0x7c, 4)] {
            let old = m.word(AT + offset);
            m.set(AT + offset, value);
            assert!(run(&mut m, "GX2InitTextureRegs", &[AT]).is_err());
            m.set(AT + offset, old);
        }
        // Nor a depth.
        m.set(AT + 0xc, 0);
        m.set(AT + 0x7c, 0);
        run(&mut m, "GX2InitTextureRegs", &[AT]).unwrap();
        assert_eq!(words(&mut m)[3], 0);
        let words = expected;
        // A pitch of 104.
        assert_eq!(words[0], 5 | 12 << 8 | 99 << 19);
        assert_eq!(words[1], 9 | 3 << 13 | 0x1a << 26);
        assert_eq!(words[2], 0x55 | 1 << 8 | 0x0688_8000);
        assert_eq!(words[3], 1 << 4 | 2 << 17);
    }

    #[test]
    fn rejects_what_it_cannot_describe() {
        let good = surface(64, 64, RGBA8, 1);
        assert!(good.layout().is_ok());
        for bad in [
            Surface { width: 0, ..good },
            Surface {
                height: 8193,
                ..good
            },
            Surface { dim: 8, ..good },
            Surface { levels: 15, ..good },
            Surface { aa: 4, ..good },
            Surface {
                aa: 1,
                levels: 2,
                ..good
            },
            Surface { tile: 17, ..good },
            Surface {
                tile: 7,
                aa: 1,
                ..good
            },
            Surface { format: 0, ..good },
            Surface {
                format: 0x81,
                ..good
            },
            Surface {
                width: 8192,
                height: 8192,
                depth: 8192,
                ..good
            },
        ] {
            assert!(bad.layout().is_err());
        }
        let mut m = Memory::new();
        for name in [
            "GX2CalcSurfaceSizeAndAlignment",
            "GX2InitTextureRegs",
            "GX2InitDepthBufferHiZEnable",
            "GX2InitSampler",
        ] {
            for addr in [0, AT + 2, 0x4fff_fffc] {
                assert!(run(&mut m, name, &[addr]).is_err(), "{name} {addr:x}");
            }
        }
        store(&mut m, &good);
        assert!(
            run(&mut m, "GX2InitTextureRegs", &[AT]).is_err(),
            "no pitch"
        );
        run(&mut m, "GX2CalcSurfaceSizeAndAlignment", &[AT]).unwrap();
        m.set(AT + 0x74, 1);
        assert!(
            run(&mut m, "GX2InitTextureRegs", &[AT]).is_err(),
            "no such level"
        );
        assert!(call("GX2CopySurface", [0; 8], &mut m).is_none());
    }

    #[test]
    fn reports_buffer_sizes() {
        let mut m = Memory::new();
        let (size, extra) = (AT + 0x200, AT + 0x204);
        run(&mut m, "GX2CalcTVSize", &[3, RGBA8, 2, size, extra]).unwrap();
        assert_eq!(m.word(size), 1280 * 720 * 4 * 2);
        run(&mut m, "GX2CalcDRCSize", &[1, RGBA8, 1, size, extra]).unwrap();
        assert_eq!(m.word(size), 864 * 480 * 4);
        assert!(run(&mut m, "GX2CalcTVSize", &[9, RGBA8, 1, size, extra]).is_err());

        let mut s = surface(1280, 720, 0x811, 1);
        s.usage = USE_DEPTH;
        store(&mut m, &s);
        run(&mut m, "GX2CalcDepthBufferHiZInfo", &[AT, size, extra]).unwrap();
        assert!(m.word(size) >= 1280 / 8 * 720 / 8 * 4);
        assert_eq!(m.word(size) % m.word(extra), 0);
        run(&mut m, "GX2CalcColorBufferAuxInfo", &[AT, size, 0]).unwrap();
        assert_eq!(m.word(size), 0);
        s.aa = 2;
        store(&mut m, &s);
        run(&mut m, "GX2CalcColorBufferAuxInfo", &[AT, size, extra]).unwrap();
        assert!(m.word(size) > 1280 * 720);
    }

    #[test]
    fn describes_the_other_tile_modes() {
        // Pitch and height multiples of the guide for 4 bytes, then the alignment.
        for (tile, pitch, height, slices, alignment) in [
            (TILE_1D_THICK, 8, 8, 4, 256),
            (5, 32, 32, 1, 4096),
            (6, 32, 64, 1, 8192),
            (7, 32, 16, 4, 8192),
            (8, 32, 16, 1, 2048),
            (9, 32, 32, 1, 4096),
            (10, 32, 64, 1, 8192),
            (11, 32, 16, 4, 8192),
            (12, 32, 16, 1, 2048),
            (13, 32, 16, 4, 8192),
            (14, 32, 16, 1, 2048),
            (15, 32, 16, 4, 8192),
        ] {
            let s = Surface {
                tile,
                ..surface(1, 1, RGBA8, 1)
            };
            let layout = s.layout().unwrap();
            assert_eq!(layout.tile, tile);
            assert_eq!((layout.pitch, layout.alignment), (pitch, alignment));
            assert_eq!(layout.image_size, pitch * height * slices * 4);
        }
        // The narrower macro tiles show with elements of 16 bytes.
        for (tile, pitch, height) in [(4, 32, 16), (5, 16, 32), (6, 8, 64)] {
            let s = Surface {
                tile,
                ..surface(1, 1, 0x823, 1)
            };
            let layout = s.layout().unwrap();
            assert_eq!(layout.pitch, pitch);
            assert_eq!(layout.image_size, pitch * height * 16);
        }
        // A volume with thick tiles: 64x64x32, then 32x32x16 and 16x16x8.
        let volume = Surface {
            dim: DIM_3D,
            depth: 32,
            tile: 7,
            ..surface(64, 64, RGBA8, 3)
        };
        let layout = volume.layout().unwrap();
        assert_eq!(layout.first_1d_level, 2);
        assert_eq!(layout.offsets[1], 32 * 32 * 16 * 4);
        assert_eq!(volume.level(2).unwrap().tile, TILE_1D_THICK);
        // Four samples need four times the memory and never a 1D mode.
        let samples = Surface {
            aa: 2,
            tile: TILE_DEFAULT,
            ..surface(100, 10, RGBA8, 1)
        };
        let layout = samples.layout().unwrap();
        assert_eq!((layout.tile, layout.pitch), (TILE_2D, 128));
        assert_eq!(layout.image_size, 128 * 16 * 16);
    }

    #[test]
    fn encodes_target_registers() {
        let mut m = Memory::new();
        let mut s = surface(1280, 720, 0x816, 1);
        store(&mut m, &s);
        m.set(AT + 0x7c, 1);
        run(&mut m, "GX2InitColorBufferRegs", &[AT]).unwrap();
        let words = |m: &mut Memory, at| [0, 1, 2, 3].map(|i| m.word(AT + at + i * 4));
        let size = 159 | (160 * 90 - 1) << 10;
        assert_eq!(
            words(&mut m, 0x88),
            [size, 0, 0x16 << 2 | 4 << 8 | 7 << 12, 0]
        );
        s.format = 0x811;
        s.depth = 4;
        s.dim = 5;
        store(&mut m, &s);
        m.set(AT + 0x78, 1);
        m.set(AT + 0x7c, 2);
        run(&mut m, "GX2InitDepthBufferRegs", &[AT]).unwrap();
        let expected = [size, 1 | 2 << 13, 3 | 4 << 15, 3];
        assert_eq!(words(&mut m, 0x90), expected);
        run(&mut m, "GX2InitDepthBufferHiZEnable", &[AT, 1]).unwrap();
        assert_eq!(words(&mut m, 0x90)[2], expected[2] | 1 << 25);
        run(&mut m, "GX2InitDepthBufferHiZEnable", &[AT, 0]).unwrap();
        assert_eq!(words(&mut m, 0x90), expected);
        assert_eq!(run(&mut m, "GX2GetSurfaceFormatBits", &[0x81f]), Ok(64));
        assert!(run(&mut m, "GX2GetSurfaceFormatBits", &[BC1]).is_err());
    }

    #[test]
    fn encodes_multisample_texture_registers() {
        let mut m = Memory::new();
        let s = Surface {
            dim: DIM_MSAA,
            aa: 2,
            ..surface(64, 32, RGBA8, 1)
        };
        store(&mut m, &s);
        run(&mut m, "GX2CalcSurfaceSizeAndAlignment", &[AT]).unwrap();
        run(&mut m, "GX2InitTextureRegs", &[AT]).unwrap();
        assert_eq!(m.word(AT + 0x88), 6 | 4 << 3 | 7 << 8 | 63 << 19);
        assert_eq!(m.word(AT + 0x94), 2);
        m.set(AT + 0x18, 0);
        assert!(run(&mut m, "GX2InitTextureRegs", &[AT]).is_err());
    }

    #[test]
    fn sets_sampler_fields() {
        let mut m = Memory::new();
        run(&mut m, "GX2InitSampler", &[AT, 2, 1]).unwrap();
        assert_eq!(m.word(AT), 0o222 | 1 << 9 | 1 << 12);
        run(&mut m, "GX2InitSamplerClamping", &[AT, 1, 6, 0]).unwrap();
        run(&mut m, "GX2InitSamplerXYFilter", &[AT, 0, 1, 4]).unwrap();
        run(&mut m, "GX2InitSamplerZMFilter", &[AT, 1, 2]).unwrap();
        run(&mut m, "GX2InitSamplerBorderType", &[AT, 3]).unwrap();
        run(&mut m, "GX2InitSamplerDepthCompare", &[AT, 3]).unwrap();
        let expected = 0o061 | 1 << 12 | 1 << 15 | 2 << 17 | 4 << 19 | 3 << 22 | 3 << 26;
        assert_eq!(m.word(AT), expected);
        assert!(run(&mut m, "GX2InitSamplerZMFilter", &[AT, 3, 0]).is_err());
        assert_eq!(m.word(AT), expected);
    }

    /// GCX_WIIU_TEXTURES names a folder with uncompressed .bfres files. Their texture
    /// headers hold a GX2Texture behind the FTEX signature. They are only read.
    #[test]
    #[ignore = "set GCX_WIIU_TEXTURES to a folder of extracted .bfres files"]
    fn matches_owner_texture_headers() {
        let root = std::env::var_os("GCX_WIIU_TEXTURES").expect("GCX_WIIU_TEXTURES required");
        let mut folders = vec![std::path::PathBuf::from(root)];
        let mut checked = 0;
        while let Some(folder) = folders.pop() {
            for path in std::fs::read_dir(folder).unwrap().flatten() {
                let path = path.path();
                if path.is_dir() {
                    folders.push(path);
                    continue;
                }
                if path.extension().is_none_or(|e| e != "bfres") {
                    continue;
                }
                let bytes = std::fs::read(&path).unwrap();
                for (at, _) in bytes
                    .windows(4)
                    .enumerate()
                    .step_by(4)
                    .filter(|(_, w)| w == b"FTEX")
                {
                    let Some(header) = bytes.get(at + 4..at + 4 + SURFACE_LEN) else {
                        continue;
                    };
                    let mut m = Memory::new();
                    m.put(AT, header).unwrap();
                    run(&mut m, "GX2CalcSurfaceSizeAndAlignment", &[AT]).unwrap();
                    let mut result = [0; SURFACE_LEN];
                    m.bytes(AT, &mut result).unwrap();
                    assert_eq!(result, header, "{} at {at:x}", path.display());
                    checked += 1;
                }
            }
        }
        println!("{checked} texture headers agree");
        assert!(checked > 0);
    }

    #[test]
    fn packs_rows_of_the_special_linear_mode() {
        // Format, width, then the pitch of the special and of the aligned mode.
        for (format, width, special, aligned) in [
            (0x01, 128, 128, 256),
            (0x823, 32, 32, 64),
            (0x1a, 20, 20, 64),
            (0x33, 532, 133, 192),
        ] {
            for (tile, pitch) in [(TILE_LINEAR_SPECIAL, special), (1, aligned)] {
                let layout = Surface {
                    tile,
                    ..surface(width, 32, format, 1)
                }
                .layout()
                .unwrap();
                assert_eq!(layout.pitch, pitch, "format {format:x} mode {tile}");
            }
        }
    }
}
