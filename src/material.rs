//! Packed TEV inputs shared by the software and compute rasterizers.
use crate::gx::Gx;
type Color = [i32; 4];
pub const WORDS: usize = 13 + 7 * 16 + 5;
#[derive(Clone, Copy, PartialEq)]
pub struct Program(pub [u32; WORDS]);
pub struct Material<'a> {
    pub program: Program,
    ram: &'a [u8],
    palette: &'a [u8],
}
#[test]
fn scaled_mip_uses_unclamped_footprint() {
    let mut p = Program([0; WORDS]);
    p.0[5] = 1 << 30;
    p.0[7] = 1;
    p.0[16] = 2 << 28;
    let mut tri = [0; 45];
    tri[7] = 16;
    tri[15] = 16;
    tri[11] = 4f32.to_bits();
    assert_eq!(p.pixel_levels(&tri, 1), [2, 2]);
    assert_eq!(p.pixel_levels(&tri, 2), [2, 1]);
    assert_eq!(p.pixel_levels(&tri, 4), [2, 0]);
    tri[11] = 16f32.to_bits();
    assert_eq!(p.pixel_levels(&tri, 4), [2, 2]);
}
fn unpack(n: u32) -> Color {
    n.to_be_bytes().map(i32::from)
}
fn reg(ar: u32, gb: u32) -> u32 {
    u32::from_be_bytes([ar as u8, (gb >> 12) as u8, gb as u8, (ar >> 12) as u8])
}
impl Program {
    pub fn levels(&self, tri: &[u32]) -> u64 {
        self.pixel_levels(tri, 1)[0]
    }
    // Compute the texture footprint once. Keep the native level for
    // guest-visible copies and choose the scaled level before clamping.
    pub fn pixel_levels(&self, tri: &[u32], scale: u32) -> [u64; 2] {
        if self.0[5] & (1 << 30) == 0 {
            return [0; 2];
        }
        let delta = |k: usize, j: usize| (tri[k + j] as i32 - tri[k] as i32) as f32;
        let (x1, y1, x2, y2) = (delta(0, 7), delta(1, 7), delta(0, 14), delta(1, 14));
        let inv = 16. / (x1 * y2 - x2 * y1).abs();
        let mut levels = [0; 2];
        let reciprocal = 1. / scale as f32;
        for i in 0..self.0[7] as usize {
            let d = 13 + i * 7;
            let desc = self.0[d + 3];
            let max = desc >> 28;
            if max == 0 {
                continue;
            }
            let coord = (desc >> 24 & 3) as usize;
            let base = if coord == 0 { 4 } else { 22 + 2 * coord };
            let su = self.0[d + 6];
            let footprint = |j: usize, size: u32| {
                let a = f32::from_bits(tri[base + j]);
                let b = f32::from_bits(tri[base + j + 7]) - a;
                let c = f32::from_bits(tri[base + j + 14]) - a;
                (b * y2 - c * y1).abs().max((c * x1 - b * x2).abs()) * size as f32 * inv
            };
            let rho = footprint(0, (su & 65535) + 1).max(footprint(1, (su >> 16) + 1));
            // Round log2 to the nearest mip without a transcendental.
            let level = |r: f32| {
                let exponent = (r * std::f32::consts::SQRT_2).to_bits() >> 23;
                u64::from(exponent.saturating_sub(127).min(max)) << (4 * i)
            };
            levels[0] |= level(rho);
            levels[1] |= level(rho * reciprocal);
        }
        levels
    }
    pub fn select_levels(&mut self, mut levels: u64) {
        while levels != 0 {
            let i = levels.trailing_zeros() as usize / 4;
            let n = levels >> (i * 4) & 15;
            levels &= !(15u64 << (i * 4));
            let st = &mut self.0[13 + i * 7..];
            let (w, h, bytes) = layout(st[3]);
            let (mut width, mut height) = (
                (st[3] as usize & 1023) + 1,
                (st[3] as usize >> 10 & 1023) + 1,
            );
            for _ in 0..n {
                st[5] += (width.div_ceil(w) * height.div_ceil(h) * bytes) as u32;
                width = (width / 2).max(1);
                height = (height / 2).max(1);
            }
            st[3] = st[3] & !0xfffff | (width as u32 - 1) | (height as u32 - 1) << 10;
            st[6] = ((st[6] & 65535) >> n) | ((st[6] >> 16 >> n) << 16)
        }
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
        s[5] = b[0x40] | (b[245] & 15) << 8;
        s[12] = b[244];
        s[6] = b[0xf3];
        if b[0xc0] != 0 || b[0xc1] != 0 {
            s[7] = (b[0] >> 10 & 15) + 1;
        }
        let fog = 13 + 7 * s[7] as usize;
        if matches!(b[0xf1] >> 21, 2 | 4..=7) {
            // The GX sign/exponent and top 11 mantissa bits correspond
            // to bits 31..12 of an IEEE single (YAGCD BP EE through F2).
            let a = f32::from_bits(b[0xee] << 12);
            let c = f32::from_bits(b[0xf1] << 12);
            if a.is_finite() && c.is_finite() {
                s[5] |= 1 << 29;
                s[fog..fog + 5].copy_from_slice(&[
                    a.to_bits(),
                    b[0xef],
                    b[0xf0] & 31,
                    b[0xf1],
                    b[0xf2],
                ]);
            }
        }
        for i in 0..s[7] as usize {
            let d = 13 + i * 7;
            s[d] = b[192 + 2 * i];
            s[d + 1] = b[193 + 2 * i];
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
            let index = if unit & 64 != 0 && coord < g.xf[0x103f].min(4) {
                coord
            } else {
                0
            };
            if index != 0 || secondary {
                s[5] |= 1 << 31
            }
            s[d + 3] = index << 24 | (secondary as u32) << 26 | (u32::from(channel >= 5)) << 27;
            if unit & 64 != 0 {
                let t = ((unit & 3) + ((unit & 4) << 3)) as usize;
                // GX scales texture coordinates independently from the texture
                // dimensions. A register value of zero means texel units.
                let su = 0x30 + ((unit >> 3 & 7) as usize) * 2;
                s[d + 6] = (b[su] & 65535) | (b[su + 1] << 16);
                s[d + 3] |= b[0x88 + t];
                s[d + 4] = b[0x80 + t] & 15;
                // Both filters request linear sampling, independent of LOD.
                // Keep the flag above the 24-bit BP color combiner.
                if b[0x80 + t] & 0x90 == 0x90 {
                    s[d] |= 1 << 24;
                }
                if b[0x80 + t] & 0x60 != 0 {
                    let max = ((b[0x84 + t] >> 12) & 15).min(10);
                    if max != 0 {
                        s[5] |= 1 << 30;
                        s[d + 3] |= max << 28
                    }
                }
                if matches!(s[d + 3] >> 20 & 15, 8..=10) {
                    let palette = b[0x98 + t];
                    s[d + 4] |= (palette >> 10 & 3) << 4 | (palette & 1023) << 15
                }
                s[d + 5] = (b[0x94 + t] & 0xffffff) * 32;
            } else {
                s[d + 5] = u32::MAX
            }
        }
        Self(s)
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
                let used =
                    13 + 7 * words[7] as usize + if words[5] & (1 << 29) != 0 { 5 } else { 0 };
                p.0[..used].copy_from_slice(&words[..used]);
                p
            },
            ram,
            palette: ram,
        }
    }
    #[cfg(test)]
    pub fn new(g: &'a Gx, ram: &'a [u8]) -> Self {
        Self::with_palette(Program::build(g), ram, &g.tlut)
    }
    pub fn with_palette(program: Program, ram: &'a [u8], palette: &'a [u8]) -> Self {
        Self {
            program,
            ram,
            palette,
        }
    }
    fn texel(&self, uv: [f32; 2], stage: &[u32]) -> Color {
        let desc = stage[3];
        let mode = stage[4];
        let base = stage[5];
        if base == u32::MAX {
            return [255; 4];
        }
        let width = (desc & 1023) as usize + 1;
        let height = (desc >> 10 & 1023) as usize + 1;
        let x = uv[0] * ((stage[6] & 65535) + 1) as f32;
        let y = uv[1] * ((stage[6] >> 16) + 1) as f32;
        let point = |x: f32, y: f32| {
            let coord = |f: f32, n: usize, wrap: u32| {
                let t = f.floor() as i32;
                match wrap & 3 {
                    1 => t.rem_euclid(n as i32) as usize,
                    2 => {
                        let i = t.rem_euclid(2 * n as i32) as usize;
                        i.min(n * 2 - 1 - i)
                    }
                    _ => t.clamp(0, n as i32 - 1) as usize,
                }
            };
            let x = coord(x, width, mode);
            let y = coord(y, height, mode >> 2);
            self.tap(desc, mode, base, width, x, y)
        };
        if stage[0] & (1 << 24) == 0 {
            return point(x, y);
        }
        let (x, y) = (x - 0.5, y - 0.5);
        let (u, v) = (x.floor(), y.floor());
        let (a, b) = (((x - u) * 128.) as i32, ((y - v) * 128.) as i32);
        let (p, q, r, s) = (
            point(u, v),
            point(u + 1., v),
            point(u, v + 1.),
            point(u + 1., v + 1.),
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
        self.pixel([[0.; 2]; 4], [[0; 4]; 2], 0)
    }
    #[cfg(test)]
    pub fn shade(&self, uv: [f32; 2], raster: Color, dst: u32) -> u32 {
        self.pixel([uv; 4], [raster; 2], dst).unwrap_or(dst)
    }
    pub fn z(&self, uv: [[f32; 2]; 4], old: u32) -> u32 {
        let s = &self.program.0;
        let mode = s[5] >> 8;
        if mode & 12 == 0 || s[7] == 0 {
            return old;
        }
        let st = &s[13 + (s[7] as usize - 1) * 7..];
        let [r, g, b, a] = self
            .texel(uv[(st[3] >> 24 & 3) as usize], st)
            .map(|v| v as u32);
        let z = match mode & 3 {
            0 => a,
            1 => a << 8 | r,
            _ => r << 16 | g << 8 | b,
        };
        (z + s[12] + if mode & 12 == 4 { old } else { 0 }) & 0xffffff
    }
    #[cfg(test)]
    pub fn pixel(&self, uv: [[f32; 2]; 4], colors: [Color; 2], dst: u32) -> Option<u32> {
        self.pixel_at(uv, colors, dst, 0)
    }
    pub fn pixel_at(&self, uv: [[f32; 2]; 4], colors: [Color; 2], dst: u32, z: u32) -> Option<u32> {
        let s = &self.program.0;
        let mut regs: [Color; 4] = std::array::from_fn(|i| {
            let lo = unpack(s[i]);
            let hi = unpack(s[8 + i]);
            std::array::from_fn(|j| (lo[j] | hi[j] << 8) << 21 >> 21)
        });
        let mut src = colors[0];
        for pass in 0..s[7] as usize {
            let stage = &s[13 + pass * 7..];
            let tex = self.texel(uv[(stage[3] >> 24 & 3) as usize], stage);
            let raster = if stage[3] & (1 << 27) != 0 {
                [0; 4]
            } else {
                colors[(stage[3] >> 26 & 1) as usize]
            };
            let constant = unpack(stage[2]);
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
        if s[5] & (1 << 29) != 0 {
            let f = &s[13 + 7 * s[7] as usize..];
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
