//! Flat shapes of a menu often miss their neighbour by a fraction of a pixel.
//! The console never shows such a gap, because it holds no pixel centre. The
//! enhanced picture has samples in between, so there the later shape starts
//! where the earlier one ends. The native picture keeps the guest's corners.

/// A corner in pixels, and per axis whether its triangle lies above (1) or
/// below (-1) that coordinate only.
#[derive(Clone, Copy, Default)]
struct Corner {
    at: [f32; 2],
    side: [i8; 2],
    moved: [f32; 2],
}
#[derive(Default)]
pub(crate) struct Seams {
    recent: [Corner; Seams::KEEP],
    next: usize,
}
impl Seams {
    /// Corners to look back at, a few quads.
    const KEEP: usize = 24;
    const SAME: f32 = 1. / 256.;
    /// The corners of a flat triangle for the enhanced picture.
    pub fn close(&mut self, corners: [[f32; 2]; 3]) -> [[f32; 2]; 3] {
        let bounds = [0, 1].map(|i| {
            let v = corners.map(|c| c[i]);
            [v[0].min(v[1]).min(v[2]), v[0].max(v[1]).max(v[2])]
        });
        let mut found = corners.map(|at| {
            let side = std::array::from_fn(|i| {
                let [low, high] = bounds[i];
                i8::from(at[i] == low) - i8::from(at[i] == high)
            });
            let moved = self.place(at, side);
            Corner { at, side, moved }
        });
        // A sliver must not lose its area.
        let [a, b, c] = found.map(|f| f.moved);
        if (b[0] - a[0]) * (c[1] - a[1]) == (b[1] - a[1]) * (c[0] - a[0]) {
            found.iter_mut().for_each(|f| f.moved = f.at);
        }
        for f in found {
            self.recent[self.next] = f;
            self.next = (self.next + 1) % Self::KEEP;
        }
        found.map(|f| f.moved)
    }
    fn place(&self, at: [f32; 2], side: [i8; 2]) -> [f32; 2] {
        let near = |a: f32, b: f32| (a - b).abs() < Self::SAME;
        // Triangles of one shape share corners and have to keep doing so.
        if let Some(c) = self
            .recent
            .iter()
            .find(|c| c.side != [0; 2] && near(c.at[0], at[0]) && near(c.at[1], at[1]))
        {
            return c.moved;
        }
        let mut to = at;
        for i in 0..2 {
            let neighbour = self.recent.iter().find(|c| {
                let gap = (at[i] - c.at[i]) * f32::from(side[i]);
                side[i] != 0
                    && c.side[i] == -side[i]
                    && near(c.at[1 - i], at[1 - i])
                    && gap > 0.
                    && gap < 1.
                    && (at[i] - 0.5).ceil() == (c.at[i] - 0.5).ceil()
            });
            if let Some(c) = neighbour {
                to[i] = c.moved[i];
            }
        }
        to
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Both triangles of a rectangle, as their moved corners.
    fn quad(s: &mut Seams, [x0, x1]: [f32; 2], [y0, y1]: [f32; 2]) -> [[f32; 2]; 6] {
        let a = s.close([[x0, y0], [x1, y0], [x1, y1]]);
        let b = s.close([[x0, y0], [x1, y1], [x0, y1]]);
        [a[0], a[1], a[2], b[0], b[1], b[2]]
    }
    fn corners([x0, x1]: [f32; 2], [y0, y1]: [f32; 2]) -> [[f32; 2]; 6] {
        [[x0, y0], [x1, y0], [x1, y1], [x0, y0], [x1, y1], [x0, y1]]
    }
    #[test]
    fn a_gap_without_a_pixel_centre_closes_for_both_triangles() {
        // The header of a menu: two rectangles 0.18 pixels apart.
        let y = [0., 85.55];
        let mut s = Seams::default();
        assert_eq!(quad(&mut s, [0., 169.1639], y), corners([0., 169.1639], y));
        let right = quad(&mut s, [169.34729, 331.05], y);
        assert_eq!(right, corners([169.1639, 331.05], y));
        // The other order and the other axis.
        let mut s = Seams::default();
        quad(&mut s, [169.34729, 331.05], y);
        let left = quad(&mut s, [0., 169.1639], y);
        assert_eq!(left, corners([0., 169.34729], y));
        let mut s = Seams::default();
        quad(&mut s, [10., 40.], [5., 20.6]);
        let below = quad(&mut s, [10., 40.], [21.2, 30.]);
        assert_eq!(below, corners([10., 40.], [20.6, 30.]));
    }
    #[test]
    fn visible_gaps_overlaps_and_thin_shapes_stay() {
        let y = [0., 20.];
        for x in [[10.6, 20.], [9.9, 20.], [11.2, 20.]] {
            let mut s = Seams::default();
            quad(&mut s, [0., 10.2], y);
            assert_eq!(quad(&mut s, x, y), corners(x, y));
        }
        // A neighbour at another height is none.
        let mut s = Seams::default();
        quad(&mut s, [0., 10.2], y);
        let other = [3., 23.];
        assert_eq!(
            quad(&mut s, [10.4, 20.], other),
            corners([10.4, 20.], other)
        );
        // Thinner than any pixel, with nothing next to it.
        let mut s = Seams::default();
        assert_eq!(quad(&mut s, [10., 10.3], y), corners([10., 10.3], y));
    }
}
