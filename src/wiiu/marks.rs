//! Which parts of memory may have changed since the renderer looked at them.
//!
//! Programs announce their writes to the GPU by storing or flushing cache lines and with
//! GX2Invalidate. Large copies by the system are noted as well. A mark only says that the
//! contents have to be compared again, so a wrong one costs time but no correctness.

const PAGE: u32 = 12;
const BLOCK: u32 = 18;

pub(super) struct Marks {
    now: u32,
    all: u32,
    pages: Vec<u32>,
    blocks: Vec<u32>,
}

impl Marks {
    pub fn new(limit: usize) -> Self {
        Self {
            now: 1,
            all: 0,
            pages: vec![0; limit >> PAGE],
            blocks: vec![0; limit >> BLOCK],
        }
    }
    /// The number of the last mark.
    #[cfg_attr(not(feature = "host-gpu"), allow(dead_code))]
    #[inline]
    pub fn now(&self) -> u32 {
        self.now
    }
    pub fn mark_all(&mut self) {
        self.now += 1;
        self.all = self.now;
    }
    #[inline]
    pub fn mark(&mut self, start: u32, len: usize) {
        if len == 0 {
            return;
        }
        self.now += 1;
        let last = (start as usize).saturating_add(len - 1);
        for (list, shift) in [(&mut self.pages, PAGE), (&mut self.blocks, BLOCK)] {
            let from = (start as usize >> shift).min(list.len());
            let to = ((last >> shift) + 1).min(list.len());
            list[from..to].fill(self.now);
        }
    }
    /// Calls `f` with the number of each page of 4 KiB marked after `seen`. Returns true if
    /// a mark for all memory came after it.
    #[cfg(feature = "host-gpu")]
    pub fn pages(&self, seen: u32, mut f: impl FnMut(usize)) -> bool {
        for block in (0..self.blocks.len()).filter(|&b| self.blocks[b] > seen) {
            let first = block << (BLOCK - PAGE);
            for (i, _) in self.pages[first..first + (1 << (BLOCK - PAGE))]
                .iter()
                .enumerate()
                .filter(|p| *p.1 > seen)
            {
                f(first + i);
            }
        }
        self.all > seen
    }
    /// Whether the area was marked after the mark number `seen`.
    #[cfg_attr(not(feature = "host-gpu"), allow(dead_code))]
    #[inline]
    pub fn since(&self, start: u32, len: usize, seen: u32) -> bool {
        if seen == self.now || len == 0 {
            return false;
        }
        if self.all > seen {
            return true;
        }
        let last = (start as usize).saturating_add(len - 1);
        let to = ((last >> BLOCK) + 1).min(self.blocks.len());
        for block in (start as usize >> BLOCK).min(to)..to {
            if self.blocks[block] > seen {
                let first = (start as usize >> PAGE).max(block << (BLOCK - PAGE));
                let end = ((last >> PAGE) + 1).min((block + 1) << (BLOCK - PAGE));
                if self.pages[first..end].iter().any(|&v| v > seen) {
                    return true;
                }
            }
        }
        false
    }
}

/// A fast checksum. Lists of the renderer on disk have it, too.
#[cfg_attr(not(feature = "host-gpu"), allow(dead_code))]
pub(super) fn digest(data: &[u8], seed: u64) -> u64 {
    const K: [u64; 4] = [
        0x9e37_79b1_85eb_ca87,
        0xc2b2_ae3d_27d4_eb4f,
        0x1656_67b1_9e37_79f9,
        0x85eb_ca77_c2b2_ae63,
    ];
    let word = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
    let mut lanes = K.map(|k| k ^ seed);
    let mut chunks = data.chunks_exact(32);
    for c in &mut chunks {
        for (i, lane) in lanes.iter_mut().enumerate() {
            *lane = (*lane ^ word(&c[i * 8..i * 8 + 8]))
                .wrapping_mul(K[i])
                .rotate_left(29);
        }
    }
    let mut out = data.len() as u64;
    for lane in lanes {
        out = (out ^ lane).wrapping_mul(K[0]).rotate_left(31);
    }
    let rest = chunks.remainder();
    let mut last = [0; 32];
    last[..rest.len()].copy_from_slice(rest);
    for c in last.chunks_exact(8) {
        out = (out ^ word(c)).wrapping_mul(K[1]).rotate_left(27);
    }
    out ^ out >> 32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marks_cover_pages_and_everything() {
        let mut m = Marks::new(1 << 24);
        let seen = m.now();
        assert!(!m.since(0, 1 << 24, seen));
        m.mark(0x4_0ff0, 0x20);
        assert!(m.since(0x4_0000, 1, seen) && m.since(0x4_1fff, 1, seen));
        assert!(!m.since(0x4_2000, 0x1000, seen) && !m.since(0, 0x4_0000, seen));
        assert!(m.since(0, 1 << 24, seen));
        #[cfg(feature = "host-gpu")]
        {
            let mut pages = Vec::new();
            assert!(!m.pages(seen, |p| pages.push(p)));
            assert_eq!(pages, [0x40, 0x41]);
        }
        let seen = m.now();
        assert!(!m.since(0x4_0000, 1, seen));
        // Ranges behind the end of memory are cut off.
        m.mark(0xff_f000, usize::MAX);
        m.mark(0xffff_f000, 64);
        assert!(m.since(0xff_ffff, 1, seen) && !m.since(0xff_e000, 0x1000, seen));
        let seen = m.now();
        m.mark_all();
        assert!(m.since(0, 1, seen));
        #[cfg(feature = "host-gpu")]
        assert!(m.pages(seen, |_| ()));
    }

    #[test]
    fn digest_sees_every_byte() {
        let mut data = vec![7u8; 77];
        let first = digest(&data, 1);
        assert_ne!(first, digest(&data, 2));
        assert_ne!(first, digest(&data[..76], 1));
        for i in 0..data.len() {
            data[i] ^= 1;
            assert_ne!(first, digest(&data, 1), "{i}");
            data[i] ^= 1;
        }
    }
}
