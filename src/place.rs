//! Vertex positions of display lists. Most triangles of a mesh face away or
//! lie outside the screen, so a list first places its vertices and culls.
//! Colors and texture coordinates follow for the visible rest only.
use super::{HEIGHT, WIDTH};

/// What culling needs. `full` is one plus the index of the complete vertex.
#[derive(Clone, Copy, Default)]
pub(super) struct Place {
    pub x: i32,
    pub y: i32,
    pub planes: u32,
    pub full: u32,
}
/// Clip and eye space positions of the same vertex.
#[derive(Clone, Copy, Default)]
#[repr(C, align(16))]
pub(super) struct Spot {
    pub clip: [f32; 4],
    pub eye: [f32; 4],
}

/// The current transform state, prepared for a run of vertices.
pub(super) struct Placer<'a> {
    xf: &'a [u32],
    view: View,
    matrix: u32,
    columns: Columns,
}
/// Projection and viewport: `clip = (eye * scale + offset * o) * size + center * w`
/// with `w` and `o` from the projection type.
struct View {
    enabled: bool,
    ortho: bool,
    scale: [f32; 4],
    offset: [f32; 4],
    size: [f32; 4],
    center: [f32; 4],
}
type Columns = [[f32; 4]; 4];

impl<'a> Placer<'a> {
    pub fn new(xf: &'a [u32], shift: u32) -> Self {
        let f = |i: usize| f32::from_bits(xf[i]);
        // The scissor box offset (BP 0x59, two-pixel units biased by 342)
        // moves screen coordinates into the EFB. An unset register leaves
        // them unchanged.
        let [sx, sy] = if shift == 0 {
            [342.; 2]
        } else {
            [shift & 1023, shift >> 10 & 1023].map(|v| (2 * v) as f32)
        };
        let mut placer = Self {
            xf,
            view: View {
                enabled: xf[0x101a] != 0,
                ortho: xf[0x1026] != 0,
                scale: [f(0x1020), f(0x1022), f(0x1024), 0.],
                offset: [f(0x1021), f(0x1023), f(0x1025), 0.],
                size: [f(0x101a), f(0x101b), f(0x101c), 0.],
                center: [f(0x101d) - sx, f(0x101e) - sy, f(0x101f), 1.],
            },
            matrix: 0,
            columns: Default::default(),
        };
        placer.load(0);
        placer
    }
    fn load(&mut self, matrix: u32) {
        self.matrix = matrix;
        let m = &self.xf[matrix as usize * 4..][..12];
        self.columns = std::array::from_fn(|c| [m[c], m[c + 4], m[c + 8], 0].map(f32::from_bits));
    }
    /// Place a vertex, unless its position isn't finite.
    #[inline(always)]
    pub fn place(&mut self, pos: [f32; 3], matrix: u32) -> Option<(Place, Spot)> {
        if !self.view.enabled {
            let [x, y, z] = pos;
            return finish_scalar(Spot {
                clip: [x, y, z, 1.],
                eye: [0.; 4],
            });
        }
        if matrix != self.matrix {
            self.load(matrix);
        }
        #[cfg(target_arch = "x86_64")]
        return vector(&self.columns, &self.view, pos);
        #[cfg(not(target_arch = "x86_64"))]
        scalar(&self.columns, &self.view, pos)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn vector(m: &Columns, v: &View, [x, y, z]: [f32; 3]) -> Option<(Place, Spot)> {
    use std::arch::x86_64::*;
    /// Bits of `outside` for a mask of x, y, z and w below their lower limit,
    /// and of x, y and z above their upper one.
    const LOW: [u8; 16] = spread([2, 8, 32, 1]);
    const HIGH: [u8; 16] = spread([4, 16, 64, 0]);
    // SAFETY: SSE2 is part of x86-64. Loads and stores cover whole arrays.
    unsafe {
        let load = |a: &[f32; 4]| _mm_loadu_ps(a.as_ptr());
        let sum = _mm_add_ps(
            _mm_mul_ps(load(&m[0]), _mm_set1_ps(x)),
            _mm_mul_ps(load(&m[1]), _mm_set1_ps(y)),
        );
        let sum = _mm_add_ps(sum, _mm_mul_ps(load(&m[2]), _mm_set1_ps(z)));
        let eye = _mm_add_ps(sum, load(&m[3]));
        let t = _mm_cvtss_f32(_mm_movehl_ps(eye, eye));
        let (w, o) = if v.ortho { (1., 1.) } else { (-t, t) };
        let offset = _mm_mul_ps(load(&v.offset), _mm_setr_ps(o, o, 1., 0.));
        let ndc = _mm_add_ps(_mm_mul_ps(load(&v.scale), eye), offset);
        let ws = _mm_set1_ps(w);
        let clip = _mm_add_ps(
            _mm_mul_ps(ndc, load(&v.size)),
            _mm_mul_ps(load(&v.center), ws),
        );
        // W itself, whatever the unused lane of the products holds.
        let last = _mm_castsi128_ps(_mm_setr_epi32(0, 0, 0, -1));
        let clip = _mm_or_ps(_mm_andnot_ps(last, clip), _mm_and_ps(last, ws));
        let exponent = _mm_set1_epi32(0x7f80_0000);
        let special = _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(clip), exponent), exponent);
        if _mm_movemask_epi8(special) != 0 {
            return None;
        }
        let low = _mm_movemask_ps(_mm_cmplt_ps(clip, _mm_setr_ps(0., 0., 0., 0.0001)));
        let limit = _mm_setr_ps(WIDTH as f32, HEIGHT as f32, 16777216., 0.);
        let high = _mm_movemask_ps(_mm_cmpgt_ps(clip, _mm_mul_ps(limit, ws)));
        let mut place = Place {
            planes: u32::from(LOW[low as usize & 15] | HIGH[high as usize & 15]),
            ..Default::default()
        };
        if place.planes == 0 {
            let iw = _mm_set1_ps(1. / w);
            let grid = _mm_mul_ps(_mm_mul_ps(clip, iw), _mm_set1_ps(16.));
            // Widen before adding half, see `Vertex::project`.
            let xy = _mm_cvttpd_epi32(_mm_add_pd(_mm_cvtps_pd(grid), _mm_set1_pd(0.5)));
            let xy = _mm_cvtsi128_si64(xy);
            place.x = (xy as i32).clamp(0, 16 * WIDTH as i32);
            place.y = ((xy >> 32) as i32).clamp(0, 16 * HEIGHT as i32);
        }
        let mut spot = Spot::default();
        _mm_store_ps(spot.clip.as_mut_ptr(), clip);
        _mm_store_ps(spot.eye.as_mut_ptr(), eye);
        Some((place, spot))
    }
}
#[cfg(target_arch = "x86_64")]
const fn spread(bits: [u8; 4]) -> [u8; 16] {
    let mut table = [0; 16];
    let mut i = 0;
    while i < 64 {
        if i / 4 >> (i % 4) & 1 != 0 {
            table[i / 4] |= bits[i % 4];
        }
        i += 1;
    }
    table
}

#[cfg(any(test, not(target_arch = "x86_64")))]
fn scalar(m: &Columns, v: &View, [x, y, z]: [f32; 3]) -> Option<(Place, Spot)> {
    let [a, b, t] = std::array::from_fn(|i| m[0][i] * x + m[1][i] * y + m[2][i] * z + m[3][i]);
    let (w, o) = if v.ortho { (1., 1.) } else { (-t, t) };
    let axis = |i: usize, eye: f32, o: f32| {
        (v.scale[i] * eye + v.offset[i] * o) * v.size[i] + v.center[i] * w
    };
    finish_scalar(Spot {
        clip: [axis(0, a, o), axis(1, b, o), axis(2, t, 1.), w],
        eye: [a, b, t, 0.],
    })
}
fn finish_scalar(spot: Spot) -> Option<(Place, Spot)> {
    let [x, y, z, w] = spot.clip;
    if !spot.clip.iter().all(|v| v.is_finite()) {
        return None;
    }
    let vertex = super::Vertex {
        x,
        y,
        z,
        w,
        ..Default::default()
    };
    let mut place = Place {
        planes: vertex.outside(),
        ..Default::default()
    };
    if place.planes == 0 {
        let [x, y, ..] = vertex.project();
        (place.x, place.y) = (x as i32, y as i32);
    }
    Some((place, spot))
}

#[test]
fn vector_placement_matches_scalar_rounding() {
    let mut seed = 0x9e37_79b9u32;
    let mut next = |low: f32, high: f32| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        low + (high - low) * (seed >> 8) as f32 / 16777216.
    };
    let (mut inside, mut clipped, mut infinite) = (0, 0, 0);
    for round in 0..400 {
        let mut xf = vec![0u32; 0x1058];
        let mut set = |at: usize, v: f32| xf[at] = v.to_bits();
        for i in 0..12 {
            set(i, next(-2., 2.));
        }
        set(11, next(-60., -5.));
        for (i, v) in [320., -264., 16777215., 662., 606., 16777215.]
            .into_iter()
            .enumerate()
        {
            set(0x101a + i, v);
        }
        for (i, v) in [1.3, 0.01, 1.7, -0.02, -0.0002, -0.2]
            .into_iter()
            .enumerate()
        {
            set(0x1020 + i, v * next(0.8, 1.2));
        }
        xf[0x1026] = u32::from(round % 5 == 0);
        let shift = if round % 3 == 0 { 0 } else { 0x2_ac00 + round };
        let mut placer = Placer::new(&xf, shift);
        for i in 0..200 {
            let mut pos = std::array::from_fn(|_| next(-15., 15.));
            if i % 50 == 49 {
                pos[i % 3] = [f32::INFINITY, f32::NAN, 1e38][i / 50 % 3];
            }
            let fast = placer.place(pos, 0);
            let slow = scalar(&placer.columns, &placer.view, pos);
            match (fast, slow) {
                (Some((p, s)), Some((q, t))) => {
                    assert_eq!((p.x, p.y, p.planes), (q.x, q.y, q.planes), "{pos:?}");
                    assert_eq!(s.clip.map(f32::to_bits), t.clip.map(f32::to_bits));
                    assert_eq!(s.eye[..3], t.eye[..3]);
                    inside += u32::from(p.planes == 0);
                    clipped += u32::from(p.planes != 0);
                }
                (None, None) => infinite += 1,
                _ => panic!("{pos:?}"),
            }
        }
    }
    assert!(
        inside > 5000 && clipped > 5000 && infinite > 100,
        "{inside} {clipped} {infinite}"
    );
}
