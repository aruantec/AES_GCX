//! Enlarged versions of EFB copies which the enhanced picture samples in
//! place of the native texture. They live in one buffer on the GPU, in the
//! format of the guest's texture with every side multiplied by the scale.
//! The guest cannot see them, and a changed byte in RAM retires them.
use std::ops::Range;

struct Entry {
    /// Guest memory of the native copy and the bytes from one row of tiles to the next.
    range: Range<usize>,
    stride: usize,
    /// Bytes in each row of tiles and the rows that the enlarged version has. A copy may
    /// fill only a corner of the texture, and leaves the rest of an earlier one alone.
    filled: [usize; 2],
    /// Bytes in the buffer, empty while there is no enlarged version.
    at: Range<usize>,
    /// Sampled since the last copy to this place.
    wanted: bool,
    /// Copies in a row which no draw sampled.
    ignored: u8,
    used: u64,
}
pub(super) struct Details {
    k: usize,
    capacity: usize,
    list: Vec<Entry>,
    clock: u64,
}
impl Details {
    /// Marks an address in the buffer of enlarged copies.
    pub const FLAG: u32 = 1 << 31;
    const ENTRIES: usize = 64;
    /// An effect may copy every field and never sample the result, or a copy
    /// may only be meant for the CPU. Stop enlarging it after this many.
    const PATIENCE: u8 = 3;
    pub fn new(k: u32, capacity: u64) -> Self {
        Self {
            k: k as usize,
            capacity: capacity.min(u64::from(Self::FLAG) - 1) as usize & !255,
            list: Vec::new(),
            clock: 0,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }
    /// A copy is about to replace `rows` rows of tiles with `row` bytes each. Returns
    /// the byte offset for its enlarged version if there should be one.
    pub fn store(
        &mut self,
        start: usize,
        [row, rows, stride]: [usize; 3],
        able: bool,
    ) -> Option<usize> {
        self.clock += 1;
        let known = self
            .list
            .iter()
            .position(|e| e.range.start == start && e.stride == stride)
            .map(|i| self.list.swap_remove(i));
        let mut filled = [row, rows];
        let (at, ignored) = known.map_or((0..0, 0), |e| {
            let ignored = if e.wanted { 0 } else { e.ignored + 1 };
            if !e.at.is_empty() && e.filled[0] >= row && e.filled[1] >= rows {
                filled = e.filled
            }
            (e.at, ignored.min(Self::PATIENCE))
        });
        let range = start..start + (filled[1] - 1) * stride + filled[0];
        self.list
            .retain(|e| e.range.start >= range.end || range.start >= e.range.end);
        let len = stride * filled[1] * self.k * self.k;
        let at = if !able || ignored == Self::PATIENCE {
            0..0
        } else if at.len() >= len {
            at
        } else {
            self.room(len).map_or(0..0, |p| p..p + len)
        };
        let place = (!at.is_empty()).then_some(at.start);
        if self.list.len() == Self::ENTRIES {
            self.evict();
        }
        self.list.push(Entry {
            range,
            stride,
            filled,
            at,
            wanted: false,
            ignored,
            used: self.clock,
        });
        place
    }
    /// First gap of `len` bytes. Older versions make room if there is none.
    fn room(&mut self, len: usize) -> Option<usize> {
        if len > self.capacity {
            return None;
        }
        loop {
            let mut taken: Vec<_> = self
                .list
                .iter()
                .filter(|e| !e.at.is_empty())
                .map(|e| e.at.clone())
                .collect();
            taken.sort_unstable_by_key(|r| r.start);
            let mut at = 0;
            for r in taken {
                if r.start - at >= len {
                    return Some(at);
                }
                at = r.end.next_multiple_of(256);
            }
            if at + len <= self.capacity {
                return Some(at);
            }
            self.evict();
        }
    }
    fn evict(&mut self) {
        if let Some(i) = (0..self.list.len()).min_by_key(|&i| self.list[i].used) {
            self.list.swap_remove(i);
        }
    }
    /// The guest changed these bytes after the copy.
    pub fn touch(&mut self, range: &Range<usize>) {
        self.list
            .retain(|e| e.range.start >= range.end || range.start >= e.range.end);
    }
    /// The shader address of the enlarged version of a texture whose rows of tiles are
    /// as far apart as the ones of a copy, and the columns and rows of texels which it
    /// has, 0 for all of them. The shader takes others from the native texture.
    pub fn find(&mut self, base: usize, desc: u32) -> Option<[u32; 2]> {
        let e = self.list.iter_mut().find(|e| e.range.start == base)?;
        let (tw, th, size) = crate::material::layout(desc);
        let (w, h) = ((desc as usize & 1023) + 1, (desc as usize >> 10 & 1023) + 1);
        let row = w.div_ceil(tw) * size;
        if row != e.stride {
            return None;
        }
        let part = |have: usize, all: usize| if have < all { have as u32 } else { 0 };
        let columns = part(e.filled[0] / size * tw, w);
        let rows = part(e.filled[1] * th, h);
        e.wanted = true;
        self.clock += 1;
        e.used = self.clock;
        (!e.at.is_empty()).then(|| [e.at.start as u32 | Self::FLAG, columns | rows << 16])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // 64x32 RGB565: 16 tiles of 32 bytes in 8 rows.
    const DESC: u32 = 4 << 20 | 31 << 10 | 63;
    const LEN: usize = 16 * 32 * 8;
    const TIGHT: [usize; 3] = [512, 8, 512];
    fn whole(at: usize) -> Option<[u32; 2]> {
        Some([at as u32 | Details::FLAG, 0])
    }
    fn details() -> Details {
        Details::new(4, (LEN * 16 * 3) as u64)
    }
    #[test]
    fn only_the_texture_of_an_unchanged_copy_has_an_enlarged_version() {
        let mut d = details();
        let at = d.store(0x1000, TIGHT, true).unwrap();
        assert_eq!(d.find(0x1000, DESC), whole(at));
        // Fewer rows and a partial tile at the right keep the layout, another width or
        // address does not.
        assert_eq!(d.find(0x1000, DESC - (16 << 10)), whole(at));
        assert_eq!(d.find(0x1000, DESC - 1), whole(at));
        assert_eq!(d.find(0x1000, DESC - 32), None);
        // The rows behind the copy are native.
        let taller = d.find(0x1000, DESC + (4 << 10)).unwrap();
        assert_eq!(taller, [at as u32 | Details::FLAG, 32 << 16]);
        assert_eq!(d.find(0x1020, DESC), None);
        d.touch(&(0x0..0x1000));
        assert!(d.find(0x1000, DESC).is_some());
        d.touch(&(0x1010..0x1014));
        assert_eq!(d.find(0x1000, DESC), None);
    }
    #[test]
    fn a_copy_into_a_corner_leaves_the_rest_of_an_earlier_one() {
        let mut d = details();
        // Half of the columns and rows of the texture.
        let corner = [256, 4, 512];
        let at = d.store(0x1000, corner, true).unwrap();
        let part = Some([at as u32 | Details::FLAG, 32 | 16 << 16]);
        assert_eq!(d.find(0x1000, DESC), part);
        // The rest stays when the corner is replaced, until the guest writes there.
        let at = d.store(0x1000, TIGHT, true).unwrap();
        assert_eq!(d.find(0x1000, DESC), whole(at));
        assert_eq!(d.store(0x1000, corner, true), Some(at));
        assert_eq!(d.find(0x1000, DESC), whole(at));
        d.touch(&(0x1000 + LEN - 4..0x1000 + LEN));
        assert_eq!(d.find(0x1000, DESC), None);
        // More columns but fewer rows: only the last copy counts.
        d.store(0x1000, [256, 8, 512], true).unwrap();
        d.store(0x1000, [512, 4, 512], true).unwrap();
        assert_eq!(d.find(0x1000, DESC).unwrap()[1], 16 << 16);
    }
    #[test]
    fn copies_nobody_samples_stop_costing_time_until_a_draw_wants_them() {
        let mut d = details();
        let copy = |d: &mut Details| d.store(0, TIGHT, true).is_some();
        assert!(
            (0..6)
                .map(|_| copy(&mut d))
                .eq([true, true, true, false, false, false])
        );
        // The first draw still gets the native texture, the next copy is back.
        assert_eq!(d.find(0, DESC), None);
        for _ in 0..6 {
            assert!(copy(&mut d));
            assert!(d.find(0, DESC).is_some());
        }
        // Without shaders there is nothing to sample yet.
        assert_eq!(d.store(0, TIGHT, false), None);
        assert_eq!(d.find(0, DESC), None);
        assert!(copy(&mut d));
    }
    #[test]
    fn a_full_buffer_drops_the_version_unused_for_longest() {
        let mut d = details();
        let at = |i: usize| i * 0x10000;
        for i in 0..3 {
            assert!(d.store(at(i), TIGHT, true).is_some());
        }
        assert!(d.find(at(0), DESC).is_some());
        assert!(d.store(at(3), TIGHT, true).is_some());
        let left = [0, 1, 2, 3].map(|i| d.find(at(i), DESC));
        assert!(left[0].is_some() && left[1].is_none() && left[2].is_some() && left[3].is_some());
        assert!(left[0] != left[2] && left[2] != left[3] && left[0] != left[3]);
        assert_eq!(d.store(at(4), [512, 32, 512], true), None);
        // An overlapping copy replaces what it overwrites.
        assert!(d.store(at(3) + 512, [512, 1, 512], true).is_some());
        assert_eq!(d.find(at(3), DESC), None);
    }
}
