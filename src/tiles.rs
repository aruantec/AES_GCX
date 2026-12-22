// A worker only sees compact projected edges, never emulated memory.
// One queue preserves the guest's triangle order across work segments.
use super::{HEAD, TILES};
use std::sync::mpsc::{self, Receiver, SyncSender};
type Lists = Vec<Vec<u32>>;
type Edges = [u32; 9];
const CHUNK: usize = 512;
enum After {
    Nothing,
    /// Append the lists to this header and hand it to the submission.
    Pack(Vec<u32>, SyncSender<Vec<u32>>),
    Discard,
}
struct Work {
    edges: Vec<Edges>,
    after: After,
}
/// The finished index of a batch, possibly still in the making.
pub(super) enum Packed {
    Ready(Vec<u32>),
    Pending(Receiver<Vec<u32>>),
}
impl Packed {
    pub fn wait(self) -> Vec<u32> {
        match self {
            Self::Ready(index) => index,
            Self::Pending(rx) => rx.recv().expect("GX tile worker"),
        }
    }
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
// The first TILES+1 words are offsets followed by the clear and scale words
// supplied by the dispatcher. Preserve primitive order per tile.
fn pack(lists: &mut Lists, index: &mut Vec<u32>) {
    debug_assert_eq!(index.len(), HEAD);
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
                    match std::mem::replace(&mut work.after, After::Nothing) {
                        After::Nothing => {}
                        After::Pack(mut index, to) => {
                            pack(&mut lists, &mut index);
                            let _ = to.send(index);
                        }
                        After::Discard => {
                            for tile in &mut lists {
                                tile.clear()
                            }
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
        // The upper halves are for the enhanced picture.
        let [a, b, c, d, e, f] = [0, 1, 7, 8, 14, 15].map(|i| tri[i] & 0xffff);
        let e = [a, b, c, d, e, f, tri[21], tri[22], pos as u32];
        self.edges.push(e);
        if self.edges.len() == CHUNK && self.worker.is_some() {
            self.send(After::Nothing);
        }
    }
    fn send(&mut self, after: After) {
        let worker = self.worker.as_ref().unwrap();
        let edges = worker
            .rx
            .try_recv()
            .map(|w| w.edges)
            .unwrap_or_else(|_| Vec::with_capacity(CHUNK));
        let work = Work {
            edges: std::mem::replace(&mut self.edges, edges),
            after,
        };
        worker.tx.send(work).expect("GX tile worker");
        self.sent = true;
    }
    /// Finish the batch. Only the submission has to wait for the lists.
    pub fn pack(&mut self, mut index: Vec<u32>) -> Packed {
        if self.sent {
            let (tx, rx) = mpsc::sync_channel(1);
            self.send(After::Pack(index, tx));
            self.sent = false;
            Packed::Pending(rx)
        } else {
            for e in self.edges.drain(..) {
                bin(&mut self.local, e)
            }
            pack(&mut self.local, &mut index);
            Packed::Ready(index)
        }
    }
    pub fn clear(&mut self) {
        self.edges.clear();
        if self.sent {
            // Discard a partial batch without submitting any references.
            self.send(After::Discard);
            self.sent = false;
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
        for n in [CHUNK + 1, 1, CHUNK * 2, CHUNK - 1, 0] {
            for i in 0..CHUNK + 17 {
                tiles.push(&tri, i + 99);
            }
            tiles.clear();
            for i in 0..n {
                tiles.push(&tri, i + 1)
            }
            let index = tiles.pack(vec![123; HEAD]).wait();
            assert_eq!(index[0] as usize, HEAD);
            assert!(index[1..=TILES].iter().all(|&x| x as usize == HEAD + n));
            assert_eq!(&index[TILES + 1..HEAD], &[123; HEAD - TILES - 1]);
            assert!(index[HEAD..].iter().copied().eq(1..=n as u32));
        }
    }
}
