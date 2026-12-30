//! Reads the disc on a thread of its own. A console goes on while the drive works, so the
//! title should not wait for the storage of the host either. The reader hears about a
//! request when the guest starts the drive. The contents go to guest memory when the
//! emulated drive has finished, and only then somebody has to wait for what is not there
//! yet. So nothing here influences the guest.
use std::{
    collections::VecDeque,
    fs::File,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
};

/// Bytes that are read at once behind the last request, and at most in total. Titles read
/// their files from the start to the end.
const STEP: usize = 256 << 10;
const AHEAD: usize = 4 << 20;
/// Requests that nobody has asked for again, for example since a state was loaded.
const WAITING: usize = 8;

/// Bytes at an address, wherever a file is read by others at the same time.
pub(crate) fn read_at(file: &File, at: u64, out: &mut [u8]) -> std::io::Result<()> {
    let mut done = 0;
    while done < out.len() {
        let (at, out) = (at + done as u64, &mut out[done..]);
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, out, at);
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, out, at);
        #[cfg(not(any(windows, unix)))]
        let n = {
            use std::io::{Read, Seek, SeekFrom};
            let mut file = file;
            file.seek(SeekFrom::Start(at)).and_then(|_| file.read(out))
        };
        match n {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => done += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Something with the contents of a disc.
pub(crate) trait Source: Send + 'static {
    fn read(&mut self, at: u64, out: &mut [u8]) -> Result<(), String>;
    fn size(&self) -> u64;
}
impl Source for File {
    fn read(&mut self, at: u64, out: &mut [u8]) -> Result<(), String> {
        read_at(self, at, out).map_err(|e| format!("Read at {at:#x}: {e}"))
    }
    fn size(&self) -> u64 {
        self.metadata().map_or(0, |m| m.len())
    }
}

struct Job {
    at: u64,
    len: usize,
    data: Option<Result<Vec<u8>, String>>,
}
#[derive(Default)]
struct State {
    jobs: VecDeque<Job>,
    /// Contents behind the last request, from this address on.
    next: u64,
    ahead: Vec<u8>,
    /// How much of them the reader wants.
    room: usize,
    closed: bool,
}
impl State {
    fn known(&self, at: u64, len: usize) -> &[u8] {
        let from = at.checked_sub(self.next).map(|n| n as usize);
        let rest = from.and_then(|n| self.ahead.get(n..)).unwrap_or_default();
        &rest[..rest.len().min(len)]
    }
    fn job(&self, at: u64, len: usize) -> Option<usize> {
        let end = at + len as u64;
        let has = |j: &Job| j.at <= at && end <= j.at + j.len as u64;
        self.jobs.iter().position(has)
    }
}

struct Shared<S> {
    source: Mutex<S>,
    state: Mutex<State>,
    /// There is work, or some of it is done.
    wake: Condvar,
    ready: Condvar,
}
impl<S: Source> Shared<S> {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
    fn source(&self) -> MutexGuard<'_, S> {
        self.source.lock().unwrap_or_else(PoisonError::into_inner)
    }
    fn work(&self) {
        let mut state = self.state();
        while !state.closed {
            if let Some(job) = state.jobs.iter().find(|j| j.data.is_none()) {
                let (at, len) = (job.at, job.len);
                let end = at + len as u64;
                let mut data = state.known(at, len).to_vec();
                // Titles go on where they were, or somewhere else.
                let follows = at >= state.next && at <= state.next + state.ahead.len() as u64;
                drop(state);
                let known = data.len();
                data.resize(len, 0);
                let result = match known == len {
                    true => Ok(()),
                    false => self.source().read(at + known as u64, &mut data[known..]),
                };
                state = self.state();
                if follows {
                    let used = (end - state.next) as usize;
                    let used = used.min(state.ahead.len());
                    state.ahead.drain(..used);
                    state.room = AHEAD;
                } else {
                    state.ahead.clear();
                    state.room = STEP;
                }
                state.next = end;
                let mut jobs = state.jobs.iter_mut();
                let same = |j: &&mut Job| j.data.is_none() && (j.at, j.len) == (at, len);
                if let Some(job) = jobs.find(same) {
                    job.data = Some(result.map(|()| data));
                }
                self.ready.notify_all();
                continue;
            }
            let at = state.next + state.ahead.len() as u64;
            if state.ahead.len() < state.room {
                drop(state);
                let mut source = self.source();
                let left = source.size().saturating_sub(at).min(STEP as u64);
                let mut data = vec![0; left as usize];
                let good = left != 0 && source.read(at, &mut data).is_ok();
                drop(source);
                state = self.state();
                if good {
                    state.ahead.extend(data);
                } else {
                    state.room = 0;
                }
                continue;
            }
            state = self
                .wake
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

pub(crate) struct Reader<S: Source> {
    shared: Arc<Shared<S>>,
    /// The thread starts with the first request.
    running: bool,
}
impl<S: Source> Drop for Reader<S> {
    fn drop(&mut self) {
        self.shared.state().closed = true;
        self.shared.wake.notify_all();
    }
}
impl<S: Source> Reader<S> {
    pub fn new(source: S) -> Self {
        Self {
            shared: Arc::new(Shared {
                source: Mutex::new(source),
                state: Mutex::default(),
                wake: Condvar::new(),
                ready: Condvar::new(),
            }),
            running: false,
        }
    }
    /// The disc itself. Whoever holds it keeps the thread from reading.
    pub fn source(&self) -> MutexGuard<'_, S> {
        self.shared.source()
    }
    /// The guest is going to ask for these bytes.
    pub fn expect(&mut self, at: u64, len: usize) {
        // No console has more memory than that.
        if len == 0 || len > 128 << 20 {
            return;
        }
        if !self.running {
            let shared = self.shared.clone();
            let thread = std::thread::Builder::new().name("GX disc".into());
            // Without a thread `read` does all of the work.
            if thread.spawn(move || shared.work()).is_err() {
                return;
            }
            self.running = true;
        }
        let mut state = self.shared.state();
        if state.job(at, len).is_some() {
            return;
        }
        if state.jobs.len() >= WAITING {
            state.jobs.pop_front();
        }
        state.jobs.push_back(Job {
            at,
            len,
            data: None,
        });
        drop(state);
        self.shared.wake.notify_all();
    }
    pub fn read(&mut self, at: u64, out: &mut [u8]) -> Result<(), String> {
        let len = out.len();
        let mut state = self.shared.state();
        while let Some(i) = state.job(at, len) {
            if state.jobs[i].data.is_none() {
                state = self
                    .shared
                    .ready
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
                continue;
            }
            let Some(Job {
                at: start,
                data: Some(data),
                ..
            }) = state.jobs.remove(i)
            else {
                break;
            };
            let from = (at - start) as usize;
            out.copy_from_slice(&data?[from..from + len]);
            return Ok(());
        }
        let known = state.known(at, len);
        if known.len() == len {
            out.copy_from_slice(known);
            return Ok(());
        }
        drop(state);
        self.source().read(at, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bytes that depend on the address, and how often somebody read.
    struct Pattern(Arc<Mutex<Vec<(u64, usize)>>>);
    const SIZE: u64 = 10 << 20;
    fn byte(at: u64) -> u8 {
        (at ^ at >> 7 ^ at >> 15) as u8
    }
    impl Source for Pattern {
        fn read(&mut self, at: u64, out: &mut [u8]) -> Result<(), String> {
            self.0.lock().unwrap().push((at, out.len()));
            if at + out.len() as u64 > SIZE {
                return Err("outside".into());
            }
            for (i, b) in out.iter_mut().enumerate() {
                *b = byte(at + i as u64);
            }
            Ok(())
        }
        fn size(&self) -> u64 {
            SIZE
        }
    }
    #[test]
    fn contents_do_not_depend_on_what_was_expected() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut reader = Reader::new(Pattern(log.clone()));
        let mut at = 0;
        for i in 0..600u64 {
            // Files from the start to the end, jumps, and requests that change.
            let len = [32, 4096, 100_000, 1 << 20][i as usize % 4];
            at = match i % 23 {
                0 => i * 0x3_1234 % (SIZE - (1 << 20)),
                _ if at + 2 * len as u64 > SIZE => 5,
                _ => at,
            };
            match i % 7 {
                0 => {}
                1 => reader.expect(at + 1, len),
                2 => reader.expect(at.saturating_sub(16), len + 100),
                _ => reader.expect(at, len),
            }
            let mut out = vec![0; len];
            reader.read(at, &mut out).unwrap();
            let right = |(i, b): (usize, &u8)| *b == byte(at + i as u64);
            assert!(out.iter().enumerate().all(right), "{i}");
            at += len as u64;
        }
        assert!(reader.shared.state().jobs.len() <= WAITING);
        // At the end of the disc and behind it.
        reader.expect(SIZE - 8, 16);
        assert!(reader.read(SIZE - 8, &mut [0; 16]).is_err());
        reader.read(SIZE - 8, &mut [0; 8]).unwrap();
    }
    #[test]
    fn the_next_part_of_a_file_is_there_already() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut reader = Reader::new(Pattern(log.clone()));
        reader.expect(1000, 5000);
        reader.read(1000, &mut [0; 5000]).unwrap();
        // The thread goes on by itself.
        for _ in 0..1000 {
            if reader.shared.state().ahead.len() >= STEP {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        reader.read(6000, &mut [0; 5000]).unwrap();
        assert_eq!(*log.lock().unwrap(), [(1000, 5000), (6000, STEP)]);
    }
}
