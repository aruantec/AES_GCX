//! The body of a state: deflated parts, which several threads pack and unpack at the same
//! time. Titles use up to a GiB of memory, and with one thread that takes many seconds.
//!
//! Each part has its length in front of it, and a length of zero ends the list.
use flate2::{Compression, read::DeflateDecoder, write::DeflateEncoder};
use std::io::{Error, Read, Result, Write};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

/// Bytes in a part before it is packed.
const PART: usize = 2 << 20;
/// Parts that wait for each thread.
const WAITING: usize = 2;

fn threads() -> usize {
    // The threads of the host application need a processor, too.
    std::thread::available_parallelism().map_or(1, |n| n.get().saturating_sub(2).clamp(1, 16))
}

/// Hands parts to the threads in turn, so their order is known without numbers.
struct Packer {
    part: Vec<u8>,
    to: Vec<SyncSender<Vec<u8>>>,
    count: usize,
}
impl Packer {
    fn send(&mut self) -> Result<()> {
        let part = std::mem::replace(&mut self.part, Vec::with_capacity(PART));
        let to = &self.to[self.count % self.to.len()];
        self.count += 1;
        to.send(part).map_err(|_| Error::other("state thread"))
    }
}
impl Write for Packer {
    #[inline]
    fn write(&mut self, data: &[u8]) -> Result<usize> {
        let n = data.len().min(PART - self.part.len());
        self.part.extend_from_slice(&data[..n]);
        if self.part.len() == PART {
            self.send()?;
        }
        Ok(n)
    }
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

/// Appends what `write` writes to `out`.
pub(super) fn pack(
    out: &mut Vec<u8>,
    write: impl FnOnce(&mut dyn Write) -> std::result::Result<(), String>,
) -> std::result::Result<(), String> {
    let lists = std::thread::scope(|scope| {
        let mut to = Vec::new();
        let mut workers = Vec::new();
        for _ in 0..threads() {
            let (sender, parts) = sync_channel::<Vec<u8>>(WAITING);
            to.push(sender);
            workers.push(scope.spawn(move || {
                let pack = |part: Vec<u8>| {
                    let small = Vec::with_capacity(part.len() / 2);
                    let mut packed = DeflateEncoder::new(small, Compression::fast());
                    packed.write_all(&part)?;
                    packed.finish()
                };
                parts.into_iter().map(pack).collect::<Result<Vec<_>>>()
            }));
        }
        let mut packer = Packer {
            part: Vec::with_capacity(PART),
            to,
            count: 0,
        };
        write(&mut packer)?;
        if !packer.part.is_empty() {
            packer.send().map_err(|e| e.to_string())?;
        }
        // The threads end when nobody can send parts any more.
        drop(packer);
        let join = |w: std::thread::ScopedJoinHandle<'_, Result<Vec<Vec<u8>>>>| {
            let list = w.join().map_err(|_| "state thread".to_owned())?;
            list.map_err(|e| e.to_string())
        };
        workers
            .into_iter()
            .map(join)
            .collect::<std::result::Result<Vec<_>, String>>()
    })?;
    let all: usize = lists.iter().flatten().map(|p| p.len() + 4).sum();
    out.reserve(all + 8);
    let mut lists: Vec<_> = lists.into_iter().map(Vec::into_iter).collect();
    let mut turn = 0;
    while let Some(part) = lists[turn].next() {
        out.extend((part.len() as u32).to_le_bytes());
        out.extend(part);
        turn = (turn + 1) % lists.len();
    }
    out.extend([0; 4]);
    Ok(())
}

struct Unpacker {
    part: Vec<u8>,
    at: usize,
    from: Vec<Receiver<Result<Vec<u8>>>>,
    count: usize,
}
impl Read for Unpacker {
    #[inline]
    fn read(&mut self, out: &mut [u8]) -> Result<usize> {
        while self.at == self.part.len() {
            // A thread without more parts is gone.
            let Ok(part) = self.from[self.count % self.from.len()].recv() else {
                return Ok(0);
            };
            (self.part, self.at) = (part?, 0);
            self.count += 1;
        }
        let n = out.len().min(self.part.len() - self.at);
        out[..n].copy_from_slice(&self.part[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

/// Lets `read` read what `pack` has packed.
pub(super) fn unpack<T>(
    mut data: &[u8],
    read: impl FnOnce(&mut dyn Read) -> std::result::Result<T, String>,
) -> std::result::Result<T, String> {
    let mut parts = Vec::new();
    loop {
        let (len, rest) = data.split_first_chunk().ok_or("Damaged Wii U state")?;
        let len = u32::from_le_bytes(*len) as usize;
        if len == 0 {
            break;
        }
        let (part, rest) = rest.split_at_checked(len).ok_or("Damaged Wii U state")?;
        parts.push(part);
        data = rest;
    }
    let parts = &parts;
    std::thread::scope(|scope| {
        let threads = threads();
        let mut from = Vec::new();
        for i in 0..threads {
            let (sender, parts_of) = sync_channel(WAITING);
            from.push(parts_of);
            scope.spawn(move || {
                for part in parts.iter().skip(i).step_by(threads) {
                    let mut out = Vec::with_capacity(PART);
                    // One more byte than allowed tells a part that is too long.
                    let mut from = DeflateDecoder::new(*part).take(PART as u64 + 1);
                    let result = from.read_to_end(&mut out).and_then(|n| match n {
                        0..=PART => Ok(out),
                        _ => Err(Error::other("Damaged Wii U state")),
                    });
                    // The reader has stopped.
                    if sender.send(result).is_err() {
                        break;
                    }
                }
            });
        }
        read(&mut Unpacker {
            part: Vec::new(),
            at: 0,
            from,
            count: 0,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packed(data: &[u8], step: usize) -> Vec<u8> {
        let mut out = vec![7];
        pack(&mut out, |w| {
            let mut pieces = data.chunks(step);
            pieces
                .try_for_each(|p| w.write_all(p))
                .map_err(|e| e.to_string())
        })
        .unwrap();
        assert_eq!(out.remove(0), 7);
        out
    }
    fn unpacked(data: &[u8]) -> std::result::Result<Vec<u8>, String> {
        unpack(data, |r| {
            let mut out = Vec::new();
            r.read_to_end(&mut out).map_err(|e| e.to_string())?;
            Ok(out)
        })
    }
    #[test]
    fn many_parts_keep_their_order() {
        let parts = 3 * threads() + 1;
        for len in [0, 1, PART - 1, PART, PART + 1, parts * PART + 5] {
            let data: Vec<u8> = (0..len).map(|i| (i ^ i >> 9 ^ i >> 21) as u8).collect();
            let state = packed(&data, 777_777);
            assert!(unpacked(&state).unwrap() == data, "{len}");
            // The size of the pieces does not matter.
            assert!(packed(&data, 1 << 20) == state);
        }
    }
    #[test]
    fn damaged_parts_are_refused() {
        let state = packed(&vec![5; 5 * PART], PART);
        assert!(unpacked(&state[..state.len() - 4]).is_err());
        assert!(unpacked(&state[..9]).is_err());
        let mut wrong = state.clone();
        wrong[4..12].fill(0xff);
        assert!(unpacked(&wrong).is_err());
        // More in a part than fits.
        let mut large = DeflateEncoder::new(Vec::new(), Compression::fast());
        large.write_all(&vec![0; PART + 1]).unwrap();
        let large = large.finish().unwrap();
        let mut state = (large.len() as u32).to_le_bytes().to_vec();
        state.extend(large);
        state.extend([0; 4]);
        assert!(unpacked(&state).is_err());
    }
    #[test]
    fn a_reader_may_stop_and_a_writer_may_fail() {
        let state = packed(&vec![5; 100 * PART], PART);
        assert_eq!(unpack(&state, |_| Ok(3)).unwrap(), 3);
        assert!(pack(&mut Vec::new(), |_| Err("no".into())).is_err());
    }
}
