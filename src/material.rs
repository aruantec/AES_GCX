//! Packed TEV inputs shared by the software and compute rasterizers.
use crate::{gx::Gx, mem::Mem};
type Color = [i32; 4];
// The header holds four TEV registers, PE state and the swap tables. Stages
// follow with eight words each, then fog and up to four 8-word indirect
// texture bindings. The high byte of a TEV alpha word holds the forward
// distance to its indirect binding in words.
pub const HEADER: usize = 14;
pub const STAGE: usize = 8;
pub const WORDS: usize = HEADER + STAGE * 16 + 5 + 8 * 4;
// Header word 5 starts with the Z mode in bits 0..4 and the Z texture mode in
// bits 8..11. Bits 16..18 count indirect bindings. The rest are host flags.
pub const PROJECTIVE: u32 = 1 << 5;
/// RGB8 drawing over an EFB that stores RGBA6 samples, and the reverse.
pub const RGB_OVER_ALPHA: u32 = 1 << 6;
pub const ALPHA_OVER_RGB: u32 = 1 << 7;
pub const UPPER_COORDS: u32 = 1 << 26;
pub const LOGIC: u32 = 1 << 27;
pub const FOG: u32 = 1 << 29;
pub const LOD: u32 = 1 << 30;
pub const SECONDARY: u32 = 1 << 31;
// Stage word 0 keeps host flags above the 24-bit color combiner.
const LINEAR: u32 = 1 << 24;
pub const UPPER: u32 = 1 << 26;
const MAGNIFY: u32 = 1 << 27;
pub const NEEDS_LOD: u32 = 1 << 28;
const TRILINEAR: u32 = 1 << 29;
pub const SWAP: u32 = 1 << 30;
/// The stage's texture has an enlarged version for the enhanced picture.
pub const ENLARGED: u32 = 1 << 31;
// Identity, RRRA, GGGA and BBBA, the tables GXInit programs (libogc gx.c).
const IDENTITY: u32 = 0xe4;
pub fn direct_words(s: &[u32]) -> usize {
    HEADER + STAGE * s[7] as usize + if s[5] & FOG != 0 { 5 } else { 0 }
}
pub fn program_words(s: &[u32]) -> usize {
    direct_words(s) + 8 * ((s[5] >> 16) & 7) as usize
}
/// Words of the largest triangle record: seven per vertex, bounds, material,
/// secondary attributes, upper coordinates and projective divisors.
pub const RECORD: usize = 69 + 24;
#[derive(Clone, Copy, PartialEq)]
pub struct Program(pub [u32; WORDS]);
pub struct Material<'a> {
    pub program: Program,
    ram: Mem<'a>,
    palette: &'a [u8],
}
// The four color and alpha inputs can independently select a texture.
// A depth texture still needs the last sample even for a register move.
fn coord_index(s: &[u32]) -> usize {
    ((s[3] >> 24 & 3) | if s[0] & UPPER != 0 { 4 } else { 0 }) as usize
}
fn reads_texture(color: u32, alpha: u32) -> bool {
    (0..4).any(|i| matches!(color >> (4 * i) & 15, 8 | 9) || alpha >> (4 + 3 * i) & 7 == 4)
}
#[test]
fn texture_operands_are_independent() {
    assert!(!reads_texture(0x8fff0, 0x8ff80));
    for i in 0..4 {
        assert!(reads_texture(8 << (4 * i), 0));
        assert!(reads_texture(9 << (4 * i), 0));
        assert!(reads_texture(0, 4 << (4 + 3 * i)));
    }
}
#[test]
fn lod_bias_clamp_and_scaled_footprint() {
    // Word 7: minimum, maximum (4.4) and signed bias in 1/32 steps.
    let level =
        |rho, bias: i8, min: u32, max: u32| lod(rho, min | max << 8 | u32::from(bias as u8) << 16);
    assert_eq!(level(4., 0, 0, 0x20), (64, false));
    assert_eq!(level(4., -32, 0, 0x20), (32, false));
    assert_eq!(level(16., 0, 0, 0x20), (64, false));
    assert_eq!(level(1., 0, 0, 0x20), (0, true));
    assert_eq!(level(0.25, 0, 0x18, 0x20), (48, true));
    assert_eq!(level(0., 0, 0, 0xa0), (0, true));
    // Each doubling of the sample density selects one finer level.
    assert_eq!(level(6. / 2., 0, 0, 0xa0).0 + 32, level(6., 0, 0, 0xa0).0);
}
/// Level of detail in 1/32 steps and whether the sample is magnified. The
/// mantissa approximates log2 linearly between powers of two.
fn lod(rho: f32, limits: u32) -> (u32, bool) {
    let bias = (limits << 8) as i32 >> 24;
    let level = (rho.to_bits() >> 18) as i32 - (127 << 5) + bias;
    let (min, max) = ((limits & 255) << 1, (limits >> 8 & 255) << 1);
    ((level.max(0) as u32).max(min).min(max), level <= 0)
}
/// Interpret the 24 color bits of an RGBA6 sample as RGB8 and the reverse.
/// Both EFB formats share one memory cell (YAGCD PE control, BP 0x43).
pub fn as_rgb8(c: u32) -> u32 {
    let [a, r, g, b] = c.to_be_bytes().map(|v| u32::from(v >> 2));
    0xff000000 | r << 18 | g << 12 | b << 6 | a
}
pub fn as_rgba6(c: u32) -> u32 {
    let widen = |shift: u32| {
        let v = c >> shift & 63;
        v << 2 | v >> 4
    };
    widen(0) << 24 | widen(18) << 16 | widen(12) << 8 | widen(6)
}
// Store an RGB8 result into the RGBA6 cell. Components whose six stored bits
// did not change keep the extra host precision of the earlier draw.
fn keep_rgba6(c: u32, old: u32) -> u32 {
    let new = as_rgba6(c);
    let changed = (new ^ old) & 0xfcfcfcfc;
    let mask = (0..4).fold(0, |m, i| {
        m | if changed >> (8 * i) & 255 != 0 {
            255 << (8 * i)
        } else {
            0
        }
    });
    old & !mask | new & mask
}
#[test]
fn efb_formats_share_one_memory_cell() {
    let cell = 0x40c08104u32;
    assert_eq!(
        as_rgb8(cell),
        0xff000000 | 48 << 18 | 32 << 12 | 1 << 6 | 16
    );
    for v in [0, 0x123456, 0xffffff, 0x00003f] {
        assert_eq!(as_rgb8(as_rgba6(v)), 0xff000000 | v);
    }
    // Setting low blue bits only changes the stored alpha component.
    let set = keep_rgba6(as_rgb8(cell) | 0x3f, cell);
    assert_eq!(set, 0xffc08104);
    assert_eq!(keep_rgba6(as_rgb8(cell), cell), cell);
}
#[derive(Clone, Copy, Default)]
pub struct Coords {
    pub uv: [[f32; 2]; 8],
    /// Largest change of each coordinate to an adjacent sample.
    pub step: [[f32; 2]; 8],
}
impl Coords {
    /// Interpolate coordinate `k` from its vertex values with perspective
    /// weights `p`. `slopes` holds the change of `p` per column and row.
    #[inline(always)]
    pub fn set(
        &mut self,
        k: usize,
        p: [f32; 3],
        slopes: &[[f32; 3]; 2],
        st: [[f32; 3]; 2],
        q: [f32; 3],
    ) {
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let recip = dot(p, q).recip();
        let uv = st.map(|c| dot(p, c) * recip);
        self.uv[k] = uv;
        let [x, y] = slopes.map(|d| {
            let q = dot(d, q);
            std::array::from_fn::<f32, 2, _>(|c| ((dot(d, st[c]) - uv[c] * q) * recip).abs())
        });
        self.step[k] = std::array::from_fn(|c| x[c].max(y[c]));
    }
}
/// How the current PE format reinterprets the stored EFB samples.
pub fn efb_alias(g: &Gx) -> u32 {
    match (g.efb_format(), g.bp[0x43] & 7) {
        (1, 0) => RGB_OVER_ALPHA,
        (0, 1) => ALPHA_OVER_RGB,
        _ => 0,
    }
}
/// A stored sample as the aliased format reads it.
pub fn efb_view(c: u32, alias: u32) -> u32 {
    match alias {
        RGB_OVER_ALPHA => as_rgb8(c),
        ALPHA_OVER_RGB => as_rgba6(c),
        _ => c,
    }
}
/// An aliased color in the format of the stored samples.
pub fn efb_store(c: u32, alias: u32) -> u32 {
    match alias {
        RGB_OVER_ALPHA => as_rgba6(c),
        ALPHA_OVER_RGB => as_rgb8(c),
        _ => c,
    }
}
fn unpack(n: u32) -> Color {
    n.to_be_bytes().map(i32::from)
}
fn reg(ar: u32, gb: u32) -> u32 {
    u32::from_be_bytes([ar as u8, (gb >> 12) as u8, gb as u8, (ar >> 12) as u8])
}
impl Program {
    // When the sole stage copies a fixed TEV register, the logic result
    // depends only on the corresponding destination bit. Evaluate the
    // complete combiner (including alpha test and write masks) twice.
    pub fn logic_masks(&self) -> Option<(u32, u32)> {
        let s = &self.0;
        if s[4] & 3 != 2
            || s[5] & (FOG | RGB_OVER_ALPHA | ALPHA_OVER_RGB | 0xc00) != 0
            || s[7] != 1
            || s[HEADER + 5] != u32::MAX
            || s[HEADER] & 0xfffff8 != 0x8fff0
            || s[HEADER + 1] & 0xffffc0 != 0x8ff80
        {
            return None;
        }
        let m = Material::with_palette(*self, &[], &[]);
        let sample = |d| m.pixel_at(&Coords::default(), [[0; 4]; 2], d, 0);
        let zero = sample(0)?;
        Some((zero ^ sample(u32::MAX)?, zero))
    }

    pub fn build(g: &Gx) -> Self {
        let b = &g.bp;
        let mut s = [0u32; WORDS];
        for i in 0..4 {
            s[i] = reg(g.tev[i * 2], g.tev[i * 2 + 1]);
            let hi = |v: u32| ((v >> 8) & 7) | ((v >> 8) & 0x7000);
            s[8 + i] = reg(hi(g.tev[i * 2]), hi(g.tev[i * 2 + 1]))
        }
        s[4] = b[0x41] & 65535;
        if b[0x43] & 7 == 1 {
            s[4] |= 1 << 25 | (b[0x42] & 511) << 16
        }
        s[5] = (b[0x40] & 31) | (b[245] & 15) << 8;
        s[5] |= efb_alias(g);
        s[12] = b[244];
        // Each table spans the low bits of two konst registers: red and green
        // first, then blue and alpha. All zero means never programmed.
        for (i, &reg) in b[0xf6..0xfe].iter().enumerate() {
            s[13] |= (reg & 15) << (4 * i)
        }
        if s[13] == 0 {
            s[13] = u32::from_be_bytes([0xea, 0xd5, 0xc0, 0xe4]);
        }
        s[6] = b[0xf3];
        if b[0xc0] != 0 || b[0xc1] != 0 {
            s[7] = (b[0] >> 10 & 15) + 1;
        }
        let fog = HEADER + STAGE * s[7] as usize;
        if matches!(b[0xf1] >> 21, 2 | 4..=7) {
            // The GX sign/exponent and top 11 mantissa bits correspond
            // to bits 31..12 of an IEEE single (YAGCD BP EE through F2).
            let a = f32::from_bits(b[0xee] << 12);
            let c = f32::from_bits(b[0xf1] << 12);
            if a.is_finite() && c.is_finite() {
                s[5] |= FOG;
                s[fog..fog + 5].copy_from_slice(&[
                    a.to_bits(),
                    b[0xef],
                    b[0xf0] & 31,
                    b[0xf1],
                    b[0xf2],
                ]);
            }
        }
        let tail = direct_words(&s);
        let mut indirect = [0u32; 4];
        let mut used = 0usize;
        for i in 0..s[7] as usize {
            let d = HEADER + i * STAGE;
            s[d] = b[192 + 2 * i];
            s[d + 1] = b[193 + 2 * i];
            let table = |k: u32| s[13] >> (8 * (s[d + 1] >> k & 3)) & 255;
            if table(0) != IDENTITY || table(2) != IDENTITY {
                s[d] |= SWAP;
            }
            let k = b[246 + i / 2] >> (4 + 10 * (i & 1));
            let konst = |index: u32, c: usize| {
                if index < 8 {
                    return [255, 224, 192, 160, 128, 96, 64, 32][index as usize];
                }
                let j = (index & 3) as usize * 2;
                let col = reg(g.konst[j], g.konst[j + 1]).to_be_bytes();
                if index >= 16 {
                    col[((index - 16) / 4) as usize]
                } else {
                    col[c]
                }
            };
            s[d + 2] = u32::from_be_bytes(std::array::from_fn(|c| {
                konst(if c == 3 { k >> 5 & 31 } else { k & 31 }, c)
            }));
            let unit = b[40 + i / 2] >> (12 * (i & 1));
            // High descriptor bits select generated ST and raster channels.
            let channel = unit >> 7 & 7;
            let coord = unit >> 3 & 7;
            let secondary = channel == 1 && g.xf[0x1009] > 1;
            let depth = i + 1 == s[7] as usize && s[5] & 0xc00 != 0;
            let sample = unit & 64 != 0 && (depth || reads_texture(s[d], s[d + 1]));
            let index = if sample && coord < g.xf[0x103f].min(8) {
                coord
            } else {
                0
            };
            if index != 0 || secondary {
                s[5] |= SECONDARY
            }
            if index >= 4 {
                s[d] |= UPPER;
                s[5] |= UPPER_COORDS;
            }
            if sample && g.projective >> index & 1 != 0 {
                s[5] |= PROJECTIVE | SECONDARY | UPPER_COORDS
            }
            s[d + 3] =
                (index & 3) << 24 | (secondary as u32) << 26 | (u32::from(channel >= 5)) << 27;
            if sample {
                let t = ((unit & 3) + ((unit & 4) << 3)) as usize;
                // GX scales texture coordinates independently from the texture
                // dimensions. A register value of zero means texel units.
                let su = 0x30 + ((unit >> 3 & 7) as usize) * 2;
                s[d + 6] = (b[su] & 65535) | (b[su + 1] << 16);
                s[d + 3] |= b[0x88 + t];
                s[d + 4] = b[0x80 + t] & 15;
                // Filters: bit 4 magnifies and bit 7 minifies linearly. Bits
                // 5..6 select no mipmaps, the nearest one or a blend of two.
                let mode = b[0x80 + t];
                if mode & 0x80 != 0 {
                    s[d] |= LINEAR;
                }
                if mode & 0x10 != 0 {
                    s[d] |= MAGNIFY;
                }
                let limits = b[0x84 + t];
                let max = if mode & 0x60 == 0 {
                    0
                } else {
                    (limits >> 8 & 255).min(10 << 4)
                };
                if max != 0 || (mode >> 7 ^ mode >> 4) & 1 != 0 {
                    s[5] |= LOD;
                    s[d] |= NEEDS_LOD;
                    if mode & 0x40 != 0 {
                        s[d] |= TRILINEAR;
                    }
                    s[d + 7] = (limits & 255).min(max)
                        | max << 8
                        | (mode >> 9 & 255) << 16
                        | max.div_ceil(16) << 24;
                }
                if matches!(s[d + 3] >> 20 & 15, 8..=10) {
                    let palette = b[0x98 + t];
                    s[d + 4] |= (palette >> 10 & 3) << 4 | (palette & 1023) << 15
                }
                s[d + 5] = (b[0x94 + t] & 0xffffff) * 32;
            } else {
                s[d + 5] = u32::MAX;
                continue;
            }
            // GX_SetTevIndWarp: 8-bit displacement, regular 2x3 matrix.
            let cmd = b[0x10 + i];
            let matrix = (cmd >> 9) & 15;
            let source = cmd & 3;
            if !(1..=3).contains(&matrix) || cmd & 0xc != 0 || source >= (b[0] >> 16) & 7 {
                continue;
            }
            let order = b[0x27] >> (6 * source);
            let coord = (order >> 3) & 7;
            if coord >= g.xf[0x103f].min(8) {
                continue;
            }
            let slot = if let Some(k) = indirect[..used].iter().position(|&x| x == cmd) {
                k
            } else {
                if used == 4 {
                    continue;
                }
                let k = used;
                indirect[k] = cmd;
                used += 1;
                let p = tail + 8 * k;
                let tex = ((order & 3) + ((order & 4) << 3)) as usize;
                let scale = b[0x25 + (source >> 1) as usize] >> ((source & 1) * 8);
                let su = 0x30 + 2 * coord as usize;
                let mat = 6 + (matrix as usize - 1) * 3;
                s[p..p + 3].copy_from_slice(&b[mat..mat + 3]);
                if b[0x80 + tex] & 0x90 == 0x90 {
                    s[p] |= LINEAR;
                }
                if coord >= 4 {
                    s[p] |= UPPER;
                    s[5] |= UPPER_COORDS;
                }
                if g.projective >> coord & 1 != 0 {
                    s[5] |= PROJECTIVE | SECONDARY | UPPER_COORDS
                }
                s[p + 3] = b[0x88 + tex] | (coord & 3) << 24;
                s[p + 4] = b[0x80 + tex] & 15;
                if matches!(s[p + 3] >> 20 & 15, 8..=10) {
                    let pal = b[0x98 + tex];
                    s[p + 4] |= (pal >> 10 & 3) << 4 | (pal & 1023) << 15;
                }
                s[p + 5] = (b[0x94 + tex] & 0xffffff) * 32;
                s[p + 6] = ((b[su] & 65535) >> (scale & 15))
                    | (((b[su + 1] & 65535) >> (scale >> 4 & 15)) << 16);
                s[p + 7] = cmd;
                if coord != 0 {
                    s[5] |= SECONDARY;
                }
                k
            };
            s[d + 1] |= ((tail + slot * 8 - d) as u32) << 24;
        }
        s[5] |= (used as u32) << 16;
        Self(s)
    }
}
/// An indirect map and the texture it moves often share their texel edges. A
/// small step, larger than the rounding of both, puts samples right at an edge
/// behind it in both of them.
fn texels(uv: [f32; 2], stage: &[u32]) -> [f32; 2] {
    const EDGE: f32 = 1. / (1 << 20) as f32;
    let size = [stage[6] & 65535, stage[6] >> 16];
    std::array::from_fn(|i| (uv[i] + EDGE) * (size[i] + 1) as f32)
}
#[test]
fn a_map_and_its_texture_change_over_together() {
    let mut plane = [0; STAGE];
    let mut map = [0; STAGE];
    plane[6] = 447 << 16 | 639;
    map[6] = 3 << 16 | 79;
    for column in 1..80 {
        // Around an edge which both share, and farther away from it.
        let edge = column as f32 / 80.;
        let near = [edge.next_down(), edge, edge.next_up()];
        for u in near.into_iter().chain([-3e-3, -3e-5, 3e-5, 3e-3].map(|d| edge + d)) {
            let [a, b] = [texels([u, 0.], &plane), texels([u, 0.], &map)];
            assert_eq!((a[0] / 8.).floor(), b[0].floor(), "{column}");
        }
    }
}
pub fn compare(code: u32, a: u32, b: u32) -> bool {
    match code & 7 {
        0 => false,
        1 => a < b,
        2 => a == b,
        3 => a <= b,
        4 => a > b,
        5 => a != b,
        6 => a >= b,
        _ => true,
    }
}
fn rgb565(n: u16) -> Color {
    let v = n as i32;
    [
        (v >> 11) * 255 / 31,
        (v >> 5 & 63) * 255 / 63,
        (v & 31) * 255 / 31,
        255,
    ]
}
fn rgb5a3(p: i32) -> Color {
    if p & 32768 != 0 {
        [
            (p >> 10 & 31) * 255 / 31,
            (p >> 5 & 31) * 255 / 31,
            (p & 31) * 255 / 31,
            255,
        ]
    } else {
        [
            (p >> 8 & 15) * 17,
            (p >> 4 & 15) * 17,
            (p & 15) * 17,
            (p >> 12 & 7) * 255 / 7,
        ]
    }
}

pub fn layout(desc: u32) -> (usize, usize, usize) {
    match desc >> 20 & 15 {
        0 | 8 | 14 => (8, 8, 32),
        1 | 2 | 9 => (8, 4, 32),
        6 => (4, 4, 64),
        _ => (4, 4, 32),
    }
}
impl<'a> Material<'a> {
    #[cfg(feature = "host-gpu")]
    pub fn packed(words: &[u32], ram: &'a [u8]) -> Self {
        Self {
            program: {
                let mut p = Program([0; WORDS]);
                let used = program_words(words);
                p.0[..used].copy_from_slice(&words[..used]);
                p
            },
            ram: Mem::from(ram),
            palette: ram,
        }
    }
    #[cfg(test)]
    pub fn new(g: &'a Gx, ram: impl Into<Mem<'a>>) -> Self {
        Self::with_palette(Program::build(g), ram, &g.tlut)
    }
    pub fn with_palette(program: Program, ram: impl Into<Mem<'a>>, palette: &'a [u8]) -> Self {
        Self {
            program,
            ram: ram.into(),
            palette,
        }
    }
    fn sample_stage(&self, at: &Coords, pass: usize) -> Color {
        let s = &self.program.0;
        let uv = &at.uv;
        let stage = &s[HEADER + pass * STAGE..];
        let coord = coord_index(stage);
        let (base, delta) = if stage[1] >> 24 == 0 {
            (uv[coord], [0.; 2])
        } else {
            let mut delta = [0.; 2];
            for i in (0..=pass).rev() {
                let prev = &s[HEADER + i * STAGE..];
                let (st, offset, add) = self.stage_offset(uv, prev);
                let place = texels(st, prev);
                for j in 0..2 {
                    delta[j] += place[j] + offset[j];
                }
                if !add {
                    break;
                }
            }
            ([0.; 2], delta)
        };
        if stage[0] & NEEDS_LOD == 0 {
            return self.texel(base, stage, delta, 0, stage[0] & LINEAR != 0);
        }
        let step = at.step[coord];
        let size = [(stage[6] & 65535) + 1, (stage[6] >> 16) + 1].map(|n| n as f32);
        let (level, magnified) = lod((step[0] * size[0]).max(step[1] * size[1]), stage[7]);
        let linear = stage[0] & if magnified { MAGNIFY } else { LINEAR } != 0;
        if stage[0] & TRILINEAR == 0 {
            return self.texel(base, stage, delta, (level + 16) >> 5, linear);
        }
        let near = self.texel(base, stage, delta, level >> 5, linear);
        let part = (level & 31) as i32;
        if part == 0 {
            return near;
        }
        let far = self.texel(base, stage, delta, (level >> 5) + 1, linear);
        std::array::from_fn(|i| (near[i] * (32 - part) + far[i] * part + 16) >> 5)
    }
    fn stage_offset(&self, uv: &[[f32; 2]; 8], stage: &[u32]) -> ([f32; 2], [f32; 2], bool) {
        let st = uv[coord_index(stage)];
        let distance = (stage[1] >> 24) as usize;
        if distance == 0 {
            return (st, [0.; 2], false);
        }
        let m = &stage[distance..];
        let place = texels(uv[coord_index(m)], m);
        let [_, g, b, a] = self.texel([0.; 2], m, place, 0, m[0] & LINEAR != 0);
        let cmd = m[7];
        let mut abg = [a, b, g];
        for (i, c) in abg.iter_mut().enumerate() {
            if cmd & (16 << i) != 0 {
                *c -= 128;
            }
        }
        let exp = (m[0] >> 22 & 3) | (m[1] >> 20 & 12) | (m[2] >> 18 & 48);
        let scale = f32::from_bits((127 + exp - 17 - 10) << 23);
        let delta = std::array::from_fn(|axis| {
            let mut sum = 0;
            for k in 0..3 {
                let v = ((m[k] >> (11 * axis)) << 21) as i32 >> 21;
                sum += v * abg[k];
            }
            sum as f32 * scale
        });
        let mut base = st;
        for (i, c) in base.iter_mut().enumerate() {
            if (cmd >> (13 + 3 * i)) & 7 == 6 {
                *c = 0.;
            }
        }
        (base, delta, cmd & 0x100000 != 0)
    }
    fn texel(
        &self,
        uv: [f32; 2],
        stage: &[u32],
        offset: [f32; 2],
        level: u32,
        linear: bool,
    ) -> Color {
        let desc = stage[3];
        let mode = stage[4];
        let mut base = stage[5];
        if base == u32::MAX {
            return [255; 4];
        }
        let mut width = (desc & 1023) as usize + 1;
        let mut height = (desc >> 10 & 1023) as usize + 1;
        let (w, h, bytes) = layout(desc);
        for _ in 0..level {
            base += (width.div_ceil(w) * height.div_ceil(h) * bytes) as u32;
            width = (width / 2).max(1);
            height = (height / 2).max(1);
        }
        let shrink = 1. / (1 << level) as f32;
        let x = (uv[0] * ((stage[6] & 65535) + 1) as f32 + offset[0]) * shrink;
        let y = (uv[1] * ((stage[6] >> 16) + 1) as f32 + offset[1]) * shrink;
        let point = |x: i32, y: i32| {
            let coord = |t: i32, n: usize, wrap: u32| match wrap & 3 {
                1 => t.rem_euclid(n as i32) as usize,
                2 => {
                    let i = t.rem_euclid(2 * n as i32) as usize;
                    i.min(n * 2 - 1 - i)
                }
                _ => t.clamp(0, n as i32 - 1) as usize,
            };
            let x = coord(x, width, mode);
            let y = coord(y, height, mode >> 2);
            self.tap(desc, mode, base, width, x, y)
        };
        if !linear {
            return point(x.floor() as i32, y.floor() as i32);
        }
        let (x, y) = (x - 0.5, y - 0.5);
        let (u, v) = (x.floor(), y.floor());
        let (a, b) = (((x - u) * 128.) as i32, ((y - v) * 128.) as i32);
        // Neighbors are whole texels apart. Adding one to the coordinate
        // instead can round past the adjacent texel.
        let (u, v) = (u as i32, v as i32);
        if a == 0 && b == 0 {
            return point(u, v);
        }
        let (p, q, r, s) = (
            point(u, v),
            point(u.wrapping_add(1), v),
            point(u, v.wrapping_add(1)),
            point(u.wrapping_add(1), v.wrapping_add(1)),
        );
        std::array::from_fn(|i| {
            let top = p[i] * (128 - a) + q[i] * a;
            let bottom = r[i] * (128 - a) + s[i] * a;
            (top * (128 - b) + bottom * b + 8192) >> 14
        })
    }
    fn tap(&self, desc: u32, mode: u32, base: u32, width: usize, x: usize, y: usize) -> Color {
        let (w, h, size) = layout(desc);
        let tile = base as usize + ((y / h) * width.div_ceil(w) + x / w) * size;
        let Some(t) = self.ram.get(tile..tile + size) else {
            return [0; 4];
        };
        let i = y % h * w + x % w;
        let half = |p| u16::from_be_bytes([t[p], t[p + 1]]);
        match desc >> 20 & 15 {
            8..=10 => {
                let idx = match desc >> 20 & 15 {
                    8 => (t[i / 2] >> if i % 2 == 0 { 4 } else { 0 }) as usize & 15,
                    9 => t[i] as usize,
                    _ => half(i * 2) as usize & 0x3fff,
                };
                let ptr = (mode >> 6) as usize + idx * 2;
                let Some(entry) = self.palette.get(ptr..ptr + 2) else {
                    return [0; 4];
                };
                let v = u16::from_be_bytes([entry[0], entry[1]]);
                match mode >> 4 & 3 {
                    1 => rgb565(v),
                    2 => rgb5a3(v as i32),
                    _ => [entry[1], entry[1], entry[1], entry[0]].map(i32::from),
                }
            }
            0 => {
                let v = (t[i / 2] >> if i % 2 == 0 { 4 } else { 0 }) & 15;
                [v as i32 * 17; 4]
            }
            1 => [t[i] as i32; 4],
            2 => {
                let v = t[i] as i32;
                let l = (v & 15) * 17;
                [l, l, l, (v >> 4) * 17]
            }
            3 => {
                let l = t[i * 2 + 1] as i32;
                [l, l, l, t[i * 2] as i32]
            }
            4 => rgb565(half(2 * i)),
            5 => rgb5a3(half(2 * i) as i32),
            6 => [t[2 * i + 1], t[2 * i + 32], t[2 * i + 33], t[2 * i]].map(i32::from),
            14 => {
                let p = (y & 4) * 4 + (x & 4) * 2;
                let (n, m) = (half(p), half(p + 2));
                let (a, b) = (rgb565(n), rgb565(m));
                let sel = t[p + 4 + (y & 3)] >> (6 - 2 * (x & 3)) & 3;
                match sel {
                    0 => a,
                    1 => b,
                    _ if n <= m => [
                        (a[0] + b[0]) / 2,
                        (a[1] + b[1]) / 2,
                        (a[2] + b[2]) / 2,
                        if sel == 3 { 0 } else { 255 },
                    ],
                    _ => {
                        let k = if sel == 2 { 5 } else { 3 };
                        std::array::from_fn(|j| (k * a[j] + (8 - k) * b[j]) / 8)
                    }
                }
            }
            _ => [255; 4],
        }
    }
    #[cfg(test)]
    pub fn flat(&self) -> Option<u32> {
        if self.program.0[4] & 1 != 0 {
            return None;
        }
        self.pixel([[0.; 2]; 8], [[0; 4]; 2], 0)
    }
    #[cfg(test)]
    pub fn shade(&self, uv: [f32; 2], raster: Color, dst: u32) -> u32 {
        self.pixel([uv; 8], [raster; 2], dst).unwrap_or(dst)
    }
    pub fn z(&self, at: &Coords, old: u32) -> u32 {
        let s = &self.program.0;
        let mode = s[5] >> 8;
        if mode & 12 == 0 || s[7] == 0 {
            return old;
        }
        let [r, g, b, a] = self.sample_stage(at, s[7] as usize - 1).map(|v| v as u32);
        let z = match mode & 3 {
            0 => a,
            1 => a << 8 | r,
            _ => r << 16 | g << 8 | b,
        };
        (z + s[12] + if mode & 12 == 4 { old } else { 0 }) & 0xffffff
    }
    #[cfg(test)]
    pub fn pixel(&self, uv: [[f32; 2]; 8], colors: [Color; 2], dst: u32) -> Option<u32> {
        let step = [[0.; 2]; 8];
        self.pixel_at(&Coords { uv, step }, colors, dst, 0)
    }
    pub fn pixel_at(&self, at: &Coords, colors: [Color; 2], dst: u32, z: u32) -> Option<u32> {
        let flags = self.program.0[5];
        if flags & RGB_OVER_ALPHA != 0 {
            let value = self.evaluate::<true>(at, colors, as_rgb8(dst), z)?;
            return Some(keep_rgba6(value, dst));
        }
        if flags & ALPHA_OVER_RGB != 0 {
            let value = self.evaluate::<true>(at, colors, as_rgba6(dst), z)?;
            return Some(as_rgb8(value));
        }
        self.evaluate::<true>(at, colors, dst, z)
    }
    fn evaluate<const FAST: bool>(
        &self,
        at: &Coords,
        colors: [Color; 2],
        dst: u32,
        z: u32,
    ) -> Option<u32> {
        let s = &self.program.0;
        let mut regs: [Color; 4] = std::array::from_fn(|i| {
            let lo = unpack(s[i]);
            let hi = unpack(s[8 + i]);
            std::array::from_fn(|j| (lo[j] | hi[j] << 8) << 21 >> 21)
        });
        let mut src = colors[0];
        for pass in 0..s[7] as usize {
            let stage = &s[HEADER + pass * STAGE..];
            let ce = stage[0] & 0xffffff;
            let ae = stage[1] & 0xfffff0;
            // Pure register moves do not need a second fetch of a Z texture.
            if FAST && ce == 0x8fff0 && ae == 0x8ff80 {
                src = regs[0].map(|v| v.clamp(0, 255));
                regs[0] = src;
                continue;
            }
            let mut tex = self.sample_stage(at, pass);
            let mut raster = if stage[3] & (1 << 27) != 0 {
                [0; 4]
            } else {
                colors[(stage[3] >> 26 & 1) as usize]
            };
            if stage[0] & SWAP != 0 {
                let swizzle = |c: Color, k: u32| {
                    let table = s[13] >> (8 * (stage[1] >> k & 3));
                    std::array::from_fn(|i| c[(table >> (2 * i) & 3) as usize])
                };
                raster = swizzle(raster, 0);
                tex = swizzle(tex, 2);
            }
            let constant = unpack(stage[2]);
            // Common clamped texture modulates bypass general operand decoding.
            if FAST && matches!(ce, 0x8f8af | 0x18f8af) && matches!(ae, 0x8dff0 | 0x8f2f0) {
                let shift = ce >> 20;
                for i in 0..3 {
                    src[i] = (((tex[i] * (raster[i] & 255) + 127) / 255) << shift).min(255);
                }
                src[3] = if ae == 0x8dff0 {
                    constant[3]
                } else {
                    (tex[3] * (raster[3] & 255) + 127) / 255
                };
                regs[0] = src;
                continue;
            }
            if FAST && ce == 0x8f28f && ae == 0x8e670 {
                src = std::array::from_fn(|i| ((regs[1][i] & 255) * tex[i] + 127) / 255);
                regs[0] = src;
                continue;
            }
            if FAST && ce == 0xfff2 && ae == 0x3350f0 {
                // Register RGB passthrough with an independent A8 comparison.
                src = regs[1];
                src[3] = if regs[2][3] & 255 > tex[3] {
                    src[3] & 255
                } else {
                    0
                };
                regs[0] = src;
                continue;
            }
            let args: [[i32; 4]; 4] = std::array::from_fn(|i| {
                let alpha = i == 3;
                let env = stage[alpha as usize];
                let arg = |k: u32| {
                    let sel = if alpha {
                        (env >> (4 + 3 * k) & 7) * 2 + 1
                    } else {
                        env >> (4 * k) & 15
                    };
                    let channel = if sel & 1 == 0 { i } else { 3 };
                    match sel {
                        0..=7 => regs[sel as usize / 2][channel],
                        8 | 9 => tex[channel],
                        10 | 11 => raster[channel],
                        12 => 255,
                        13 if alpha => constant[3],
                        13 => 128,
                        14 => constant[i],
                        _ => 0,
                    }
                };
                let (a, b, c, d) = (arg(3), arg(2), arg(1), arg(0));
                let (a, b, c) = (a & 255, b & 255, c & 255);
                [a, b, c, d]
            });
            let pack = |k: usize| args[0][k] | args[1][k] << 8 | args[2][k] << 16;
            for (i, p) in src.iter_mut().enumerate() {
                let [a, b, c, d] = args[i];
                let env = stage[usize::from(i == 3)];
                let mix = (a * (255 - c) + b * c + 127) / 255;
                let bias = match env >> 16 & 3 {
                    1 => 128,
                    2 => -128,
                    _ => 0,
                };
                let value = d + bias + if env & 0x40000 != 0 { -mix } else { mix };
                let n = if env >> 16 & 3 == 3 {
                    let test = if env >> 20 & 3 == 3 {
                        if env & 0x40000 != 0 { a == b } else { a > b }
                    } else {
                        let left = pack(0);
                        let right = pack(1);
                        let mask = (1 << (8 * ((env >> 20 & 3) + 1))) - 1;
                        if env & 0x40000 != 0 {
                            left & mask == right & mask
                        } else {
                            left & mask > right & mask
                        }
                    };
                    d + if test { c } else { 0 }
                } else {
                    match env >> 20 & 3 {
                        1 => value * 2,
                        2 => value * 4,
                        3 => value / 2,
                        _ => value,
                    }
                };
                *p = if env & 0x80000 != 0 {
                    n.clamp(0, 255)
                } else {
                    n.clamp(-1024, 1023)
                };
            }
            regs[(stage[0] >> 22 & 3) as usize][..3].copy_from_slice(&src[..3]);
            regs[(stage[1] >> 22 & 3) as usize][3] = src[3];
        }
        src = src.map(|n| n & 255);
        let test = s[6];
        if test != 0 {
            let a = compare(test >> 16, src[3] as u32, test & 255);
            let b = compare(test >> 19, src[3] as u32, test >> 8 & 255);
            if !match test >> 22 & 3 {
                0 => a && b,
                1 => a || b,
                2 => a != b,
                _ => a == b,
            } {
                return None;
            }
        }
        if s[5] & FOG != 0 {
            let f = &s[HEADER + STAGE * s[7] as usize..];
            let a = f32::from_bits(f[0]);
            let eye = if f[3] & (1 << 20) != 0 {
                a * (z as f32 / 16777216.)
            } else {
                let b = f[1] as f32 - (z >> f[2]) as f32;
                if b == 0. { 1. } else { a * 16777216. / b }
            };
            let t = (eye - f32::from_bits(f[3] << 12)).clamp(0., 1.);
            let weight = match f[3] >> 21 {
                4 => 1. - (-8. * t).exp2(),
                5 => 1. - (-8. * t * t).exp2(),
                6 => (-8. * (1. - t)).exp2(),
                7 => (-8. * (1. - t) * (1. - t)).exp2(),
                _ => t,
            };
            let k = (weight * 256. + 0.5) as i32;
            for (p, q) in src[..3].iter_mut().zip(&unpack(f[4])[1..]) {
                *p = (*p * (256 - k) + q * k + 128) >> 8;
            }
        }
        let blend = s[4];
        let has_alpha = blend & (1 << 25) != 0;
        let da = if has_alpha { (dst >> 24) as i32 } else { 255 };
        // Shadow volumes update only EFB alpha. Blend it against the
        // previous value unless the PE forces a destination constant.
        let combine = |i: usize, back: i32| {
            let factor = |code: u32, other: i32| match code & 7 {
                0 => 0,
                1 => 255,
                6 => da,
                7 => 255 - da,
                2 => other,
                3 => 255 - other,
                4 => src[3],
                5 => 255 - src[3],
                _ => 0,
            };
            let result = if blend & 1 != 0 {
                if blend & 2048 != 0 {
                    back - src[i]
                } else {
                    (src[i] * factor(blend >> 8, back) + back * factor(blend >> 5, src[i]) + 127)
                        / 255
                }
            } else if blend & 2 != 0 && i < 3 {
                // GX_LO_* encodes the four outputs in order 11, 10, 01, 00.
                let a = src[i];
                let bit = |mask| -i32::from(blend & mask != 0);
                (a & back & bit(0x1000))
                    | (a & !back & bit(0x2000))
                    | (!a & back & bit(0x4000))
                    | (!a & !back & bit(0x8000) & 255)
            } else {
                src[i]
            };
            result.clamp(0, 255) as u32
        };
        let mut alpha = dst >> 24;
        if has_alpha && blend & 16 != 0 {
            alpha = if blend & (1 << 24) != 0 {
                blend >> 16 & 255
            } else {
                combine(3, da)
            }
        }
        if blend & 65535 != 0 && blend & 8 == 0 {
            return Some((dst & 0xffffff) | (alpha << 24));
        }
        let mut out = 0;
        for i in 0..3 {
            let back = (dst >> (16 - 8 * i) & 255) as i32;
            out = (out << 8) | combine(i, back);
        }
        Some(out | (alpha << 24))
    }
}

#[test]
fn logic_truth_table_and_write_masks() {
    // At each bit the pair (0x33, 0x55) covers all four input combinations.
    for op in 0..16 {
        let mut p = Program([0; WORDS]);
        p.0[4] = 10 | op << 12;
        let m = Material::with_palette(p, &[], &[]);
        let rgb = m.shade([0.; 2], [0x33; 4], 0x72555555);
        assert_eq!(rgb, 0x72000000 | op * 0x111111);
        p.0[4] &= !8;
        assert_eq!(
            Material::with_palette(p, &[], &[]).shade([0.; 2], [0x33; 4], 0x72555555),
            0x72555555
        );
    }
}

#[test]
fn constant_logic_preserves_destination_and_tests_alpha() {
    let mut p = Program([0; WORDS]);
    p.0[1] = 0x593aecff;
    p.0[7] = 1;
    p.0[HEADER] = 0x8fff2;
    p.0[HEADER + 1] = 0x8ff90;
    p.0[HEADER + 5] = u32::MAX;
    for op in 0..16 {
        p.0[4] = 10 | op << 12;
        let (keep, flip) = p.logic_masks().unwrap();
        let m = Material::with_palette(p, &[], &[]);
        for dst in [0x10fe2233, 0xdeadbeef, 0x33445566] {
            assert_eq!(m.shade([0.; 2], [0; 4], dst), (dst & keep) ^ flip);
        }
    }
    p.0[6] = 1; // both comparisons NEVER
    assert_eq!(p.logic_masks(), None);
    p.0[6] = 0;
    p.0[HEADER] = 0x8fffa; // varying raster input
    assert_eq!(p.logic_masks(), None);
}

#[test]
fn short_combiners_match_full_tev() {
    for (ce, ae) in [
        (0x8fff0, 0x8ff80),
        (0x8f8af, 0x8f2f0),
        (0x18f8af, 0x8dff0),
        (0x18f8af, 0x8f2f0),
        (0x8f28f, 0x8e670),
        (0xfff2, 0x3350f0),
    ] {
        for v in [0u8, 1, 16, 127, 128, 222, 255] {
            let mut p = Program([0; WORDS]);
            p.0[..3].copy_from_slice(&[0x95acff2a, 0x3c942f79, 0x14241580]);
            p.0[4] = 0x2000018;
            p.0[7] = 1;
            p.0[8] = 0x01070400;
            p.0[9] = 0x01030304;
            p.0[HEADER..HEADER + 4].copy_from_slice(&[ce, ae, 0x17144c78, 1 << 20]);
            let tex = [v; 32];
            let m = Material::with_palette(p, &tex, &[]);
            let colors = [[171, 1, 251, 130], [13; 4]];
            let reference = m.evaluate::<false>(&Coords::default(), colors, 0, 0);
            assert_eq!(
                m.pixel_at(&Coords::default(), colors, 0, 0),
                reference,
                "{ce:x} {ae:x} {v}"
            );
        }
    }
}
