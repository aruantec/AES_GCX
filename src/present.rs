//! Presentation-only pixel operations. Integer twin of scanout.wgsl.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Deinterlace {
    #[default]
    Off,
    Weave,
    Bob,
    Blend,
    Adaptive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentOpts {
    pub smooth: bool,
    pub anti_alias: bool,
    /// Unsharp mask strength, from 0 to 3.
    pub sharpness: u8,
    pub remove_field_blur: bool,
    pub deinterlace: Deinterlace,
}
impl Default for PresentOpts {
    fn default() -> Self {
        Self {
            smooth: true,
            anti_alias: false,
            sharpness: 0,
            remove_field_blur: false,
            deinterlace: Deinterlace::Off,
        }
    }
}
impl PresentOpts {
    pub(crate) fn flags(self, interlace: bool, odd: bool, history: bool) -> u32 {
        let mode = if interlace {
            self.deinterlace as u32
        } else {
            0
        };
        // Do not invalidate the enhanced XFB cache for an input that
        // neither the CPU filter nor the scanout shader will inspect.
        let odd = odd && matches!(mode, 1 | 2 | 4);
        let history = history && matches!(mode, 1 | 4);
        self.smooth as u32
            | (self.anti_alias as u32) << 1
            | (self.sharpness.min(3) as u32) << 2
            | (self.remove_field_blur as u32) << 4
            | mode << 5
            | (odd as u32) << 8
            | (history as u32) << 9
    }
}
#[test]
fn only_field_selecting_filters_change_with_parity() {
    for mode in [
        Deinterlace::Off,
        Deinterlace::Blend,
        Deinterlace::Weave,
        Deinterlace::Bob,
        Deinterlace::Adaptive,
    ] {
        let p = PresentOpts {
            deinterlace: mode,
            ..Default::default()
        };
        assert_eq!(p.flags(false, true, true), p.flags(false, false, false));
        assert_eq!(
            p.flags(true, true, false) != p.flags(true, false, false),
            matches!(
                mode,
                Deinterlace::Weave | Deinterlace::Bob | Deinterlace::Adaptive
            )
        );
        assert_eq!(
            p.flags(true, true, true) & 512 != 0,
            matches!(mode, Deinterlace::Weave | Deinterlace::Adaptive)
        );
    }
}

type Color = [i32; 3];
fn unpack(n: u32) -> Color {
    [(n >> 16) as i32, (n >> 8 & 255) as i32, (n & 255) as i32]
}
fn pack([r, g, b]: Color) -> u32 {
    ((r as u32) << 16) | ((g as u32) << 8) | b as u32
}
fn pixel(image: &[u32], w: usize, x: usize, y: usize) -> Color {
    unpack(crate::video::convert(image[(y * w + x) / 2])[x & 1])
}
pub(crate) fn filter(image: &[u32], previous: &[u32], w: usize, h: usize, flags: u32) -> Vec<u32> {
    let mode = flags >> 5 & 7;
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        let top = if y == 0 { 1.min(h - 1) } else { y - 1 };
        let bottom = if y + 1 == h {
            y.saturating_sub(1)
        } else {
            y + 1
        };
        for x in 0..w {
            let mut c = pixel(image, w, x, y);
            let u = pixel(image, w, x, top);
            let d = pixel(image, w, x, bottom);
            let v: Color = std::array::from_fn(|i| (u[i] + d[i] + 1) / 2);
            if mode == 3 {
                c = std::array::from_fn(|i| (c[i] + v[i] + 1) / 2)
            } else if mode != 0 && (y & 1) as u32 != (flags >> 8 & 1) {
                let old = if flags & 512 != 0 {
                    pixel(previous, w, x, y)
                } else {
                    c
                };
                let moving = (0..3).any(|i| (old[i] - c[i]).abs() > 24);
                c = if mode == 2 || mode == 4 && moving {
                    v
                } else {
                    old
                };
            }
            let l = pixel(image, w, x.saturating_sub(1), y);
            let r = pixel(image, w, (x + 1).min(w - 1), y);
            let gain = (flags >> 2 & 3) as i32;
            for i in 0..3 {
                let mean = (l[i] + r[i] + u[i] + d[i] + 2) / 4;
                let blur = if flags & 16 != 0 {
                    (c[i] - v[i]) / 2
                } else {
                    0
                };
                let aa = if flags & 2 != 0 { (mean - c[i]) / 2 } else { 0 };
                c[i] = (c[i] + blur + aa + (c[i] - mean) * gain / 4).clamp(0, 255)
            }
            out.push(pack(c))
        }
    }
    out
}
#[cfg(all(test, feature = "host-gpu"))]
pub(crate) fn resize(src: &[u32], w: usize, h: usize, k: usize, smooth: bool) -> Vec<u32> {
    let get = |x: usize, y: usize| unpack(src[y.min(h - 1) * w + x.min(w - 1)]);
    let n = k as i32;
    let mut out = Vec::new();
    for y in 0..h * k {
        for x in 0..w * k {
            let (i, j) = (x / k, y / k);
            let a = get(i, j);
            if !smooth {
                out.push(pack(a));
                continue;
            }
            let (b, c, d) = (get(i + 1, j), get(i, j + 1), get(i + 1, j + 1));
            let (u, v) = ((x % k) as i32, (y % k) as i32);
            out.push(pack(std::array::from_fn(|p| {
                ((a[p] * (n - u) + b[p] * u) * (n - v) + (c[p] * (n - u) + d[p] * u) * v) / (n * n)
            })))
        }
    }
    out
}
