// A worker only sees compact projected edges, never emulated memory.
// One queue preserves the guest's triangle order across work segments.
use super::TILES;
use std::sync::mpsc::{self, Receiver, SyncSender};
type Lists = Vec<Vec<u32>>;
type Edges = [u32; 9];
const CHUNK: usize = 512;
struct Work {
    edges: Vec<Edges>,
    index: Option<Vec<u32>>,
}
struct Worker {
    tx: SyncSender<Work>,
    rx: Receiver<Work>,
}
pub(super) struct Tiles {
    worker: Option<Worker>,
    local: Lists,
    sent: bool,
    edges: Vec<Edges>,
}
fn bin(lists: &mut Lists, tri: Edges) {
    let [_, _, _, _, _, _, a, b, pos] = tri;
    let x0 = (a & 65535) / 8;
    let x1 = (b & 65535).div_ceil(8);
    let y0 = (a >> 16) / 8;
    let y1 = (b >> 16).div_ceil(8);
    if (x1 - x0) * (y1 - y0) <= 6 {
        for y in y0..y1 {
            for x in x0..x1 {
                lists[(y * 80 + x) as usize].push(pos);
            }
        }
        return;
    }
    // An edge is affine. Its maximum over a tile occurs at the
    // corner selected by the signs of its x and y coefficients.
    // Include boundaries for all sample grids, even at 4x.
    let mut row = [0i32; 3];
    let mut step_x = [0i32; 3];
    let mut step_y = [0i32; 3];
    for i in 0..3 {
        let j = i * 2;
        let k = (j + 2) % 6;
        let dx = tri[k] as i32 - tri[j] as i32;
        let dy = tri[k + 1] as i32 - tri[j + 1] as i32;
        let x = (x0 as i32 + i32::from(dy < 0)) * 128 - tri[j] as i32;
        let y = (y0 as i32 + i32::from(dx > 0)) * 128 - tri[j + 1] as i32;
        row[i] = dx * y - dy * x;
        step_x[i] = -dy * 128;
        step_y[i] = dx * 128;
    }
    for y in y0..y1 {
        let mut e = row;
        for x in x0..x1 {
            if (e[0] | e[1] | e[2]) >= 0 {
                lists[(y * 80 + x) as usize].push(pos);
            }
            for i in 0..3 {
                e[i] += step_x[i];
            }
        }
        for i in 0..3 {
            row[i] += step_y[i];
        }
    }
}
// The first TILES+1 words are offsets followed by the eight clear/skip/read
// words supplied by the dispatcher. Preserve primitive order per tile.
fn pack(lists: &mut Lists, index: &mut Vec<u32>) {
    debug_assert_eq!(index.len(), TILES + 9);
    for (i, tile) in lists.iter_mut().enumerate() {
        index[i] = index.len() as u32;
        if !tile.is_empty() {
            index.extend_from_slice(tile);
            tile.clear();
        }
    }
    index[TILES] = index.len() as u32;
}
impl Tiles {
    pub fn new() -> Self {
        let (tx, tasks) = mpsc::sync_channel::<Work>(3);
        let (done, rx) = mpsc::channel();
        let worker = std::thread::Builder::new()
            .name("GX tiles".into())
            .spawn(move || {
                // Keep the per-tile allocations on their owning thread.
                let mut lists = vec![Vec::new(); TILES];
                while let Ok(mut work) = tasks.recv() {
                    for tri in work.edges.drain(..) {
                        bin(&mut lists, tri)
                    }
                    if let Some(index) = &mut work.index {
                        if index.is_empty() {
                            for tile in &mut lists {
                                tile.clear()
                            }
                        } else {
                            pack(&mut lists, index);
                        }
                    }
                    if done.send(work).is_err() {
                        break;
                    }
                }
            })
            .ok()
            .map(|_| Worker { tx, rx });
        Self {
            worker,
            local: vec![Vec::new(); TILES],
            sent: false,
            edges: Vec::with_capacity(CHUNK),
        }
    }
    #[inline]
    pub fn push(&mut self, tri: &[u32], pos: usize) {
        let e = [
            tri[0], tri[1], tri[7], tri[8], tri[14], tri[15], tri[21], tri[22], pos as u32,
        ];
        self.edges.push(e);
        if self.edges.len() == CHUNK && self.worker.is_some() {
            self.send(None);
        }
    }
    fn send(&mut self, index: Option<Vec<u32>>) {
        let worker = self.worker.as_ref().unwrap();
        let edges = worker
            .rx
            .try_recv()
            .map(|w| {
                debug_assert!(w.index.is_none());
                w.edges
            })
            .unwrap_or_else(|_| Vec::with_capacity(CHUNK));
        let work = Work {
            edges: std::mem::replace(&mut self.edges, edges),
            index,
        };
        worker.tx.send(work).expect("GX tile worker");
        self.sent = true;
    }
    // Begin before uploading the scene. The caller only needs to wait
    // when it is ready to upload the finished index.
    pub fn begin_pack(&mut self, index: &mut Vec<u32>) {
        if self.sent {
            self.send(Some(std::mem::take(index)));
        } else {
            for e in self.edges.drain(..) {
                bin(&mut self.local, e)
            }
            pack(&mut self.local, index);
        }
    }
    pub fn finish_pack(&mut self, index: &mut Vec<u32>) {
        if self.sent {
            let worker = self.worker.as_ref().unwrap();
            loop {
                let work = worker.rx.recv().expect("GX tile worker");
                if let Some(packed) = work.index {
                    *index = packed;
                    self.sent = false;
                    break;
                }
            }
        }
    }
    pub fn clear(&mut self) {
        self.edges.clear();
        if self.sent {
            // Discard a partial batch without submitting any references.
            self.send(Some(Vec::new()));
            self.finish_pack(&mut Vec::new());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_preserves_order_header_and_batch_boundaries() {
        let mut tiles = Tiles::new();
        let mut tri = [0; 24];
        tri[22] = 8 | (8 << 16);
        let mut index = Vec::new();
        for n in [CHUNK + 1, 1, CHUNK * 2, CHUNK - 1, 0] {
            for i in 0..CHUNK + 17 {
                tiles.push(&tri, i + 99);
            }
            tiles.clear();
            for i in 0..n {
                tiles.push(&tri, i + 1)
            }
            index.clear();
            index.resize(TILES + 9, 123);
            tiles.begin_pack(&mut index);
            tiles.finish_pack(&mut index);
            assert_eq!(index[0] as usize, TILES + 9);
            assert!(
                index[1..=TILES]
                    .iter()
                    .all(|&x| x as usize == TILES + 9 + n)
            );
            assert_eq!(&index[TILES + 1..TILES + 9], &[123; 8]);
            assert!(index[TILES + 9..].iter().copied().eq(1..=n as u32));
        }
    }
}
