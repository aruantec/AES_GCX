//! Reads files of the title before it asks for them, so that a slow drive does not hold it
//! up when it streams music or loads a scene. The data only goes to the cache of the host
//! system. What the title gets, and when, does not depend on it.
//!
//! What the title does ask for is read by a thread of its own, so that picture and sound go
//! on. The title gets the data when the drive of the console would have it, see `fs`. Only
//! if the drive of the host is slower than that, everything waits for it.
//!
//! Files are read a few megabytes in front of the title. In addition a list in the cache
//! folder tells which file came after which one in earlier sessions. It has names of files
//! below the folder of the title and how much of them was read, but nothing of their
//! contents.
use super::content::{Job, Title, clean, read_at};
use bincode::Options;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    fs::File,
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
        mpsc,
    },
    thread::JoinHandle,
    time::Duration,
};

/// Bytes in front of the position of the title. Half of it is read at once.
const WINDOW: u64 = 4 << 20;
const PIECE: u64 = 256 << 10;
/// Core cycles after the opening of a file in which its data counts as needed at once, a
/// fifth of a second.
const BURST: u64 = 1 << 28;
/// Bytes and files that are read because of the list.
const GUESS: u64 = 192 << 20;
const FILES: usize = 256;
/// Names that a search in the list looks at, since the title waits for it.
const NEAR: usize = 2048;
/// Files that one is known to follow.
const WAYS: usize = 8;

const MAGIC: &[u8; 8] = b"GCXUFL\x01\0";
const LIST_LIMIT: u64 = 4 << 20;
const NAMES: usize = 16384;

#[derive(Default, Serialize, Deserialize)]
struct Known {
    /// Bytes that the title read soon after it had opened the file.
    bytes: u64,
    /// The files that were opened next, the latest one first.
    next: Vec<String>,
}
/// Files by their name in the title. The start of the title has an empty one.
type List = BTreeMap<String, Known>;

fn load(path: &Path) -> Option<List> {
    use std::io::Read;
    let mut data = Vec::new();
    let file = File::open(path).ok()?;
    file.take(LIST_LIMIT + 1).read_to_end(&mut data).ok()?;
    let (body, check) = data.split_last_chunk::<4>()?;
    if data.len() as u64 > LIST_LIMIT
        || body.get(..8)? != MAGIC
        || crc32fast::hash(body).to_le_bytes() != *check
    {
        return None;
    }
    let mut list: List = bincode::DefaultOptions::new()
        .with_limit(LIST_LIMIT)
        .deserialize(&body[8..])
        .ok()?;
    for known in list.values_mut() {
        known.bytes = known.bytes.min(GUESS);
    }
    let good = |name: &String| name.is_empty() || clean(name).as_ref() == Some(name);
    let known = |(name, k): (&String, &Known)| {
        good(name) && k.next.len() <= WAYS && k.next.iter().all(good)
    };
    (list.len() <= NAMES && list.iter().all(known)).then_some(list)
}
fn pack(list: &List) -> Result<Vec<u8>, String> {
    let mut data = MAGIC.to_vec();
    bincode::DefaultOptions::new()
        .with_limit(LIST_LIMIT)
        .serialize_into(&mut data, list)
        .map_err(|e| e.to_string())?;
    data.extend(crc32fast::hash(&data).to_le_bytes());
    Ok(data)
}
fn store(path: &Path, data: &[u8]) -> Result<(), String> {
    let part = path.with_extension(format!("{}.part", std::process::id()));
    let done = std::fs::create_dir_all(path.parent().unwrap_or(Path::new(".")))
        .and_then(|_| std::fs::write(&part, data))
        .and_then(|_| std::fs::rename(&part, path));
    if done.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    done.map_err(|e| e.to_string())
}

struct Item {
    path: PathBuf,
    closed: AtomicBool,
}
struct Request {
    item: Arc<Item>,
    from: u64,
    to: u64,
}
struct Open {
    name: String,
    item: Arc<Item>,
    size: u64,
    /// Everything before this place was asked for.
    end: u64,
    /// When it was opened.
    time: u64,
}

#[derive(Default)]
struct Work {
    /// For open files.
    near: VecDeque<Request>,
    /// Names of files that will probably follow, and how much of them.
    far: VecDeque<(String, u64)>,
    list: List,
    path: Option<PathBuf>,
    changed: bool,
    closed: bool,
}
#[derive(Default)]
struct Shared {
    work: Mutex<Work>,
    signal: Condvar,
    /// Reads of the title itself that are not complete.
    busy: AtomicUsize,
}
impl Shared {
    fn lock(&self) -> MutexGuard<'_, Work> {
        self.work.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// The title is about to read, or has read. Guesses wait for that.
    fn reading(&self, busy: bool) {
        if busy {
            self.busy.fetch_add(1, Relaxed);
            return;
        }
        // With the lock the thread cannot miss it on its way to sleep.
        let work = self.lock();
        self.busy.fetch_sub(1, Relaxed);
        drop(work);
        self.signal.notify_one();
    }
}

type Data = Result<Vec<u8>, String>;
/// Data that is on its way.
pub(super) struct Fetch(mpsc::Receiver<Data>);
impl Fetch {
    /// Waits for the drive of the host if it is not done.
    pub fn wait(self) -> Data {
        let gone = |_| Err("the thread for files has ended".into());
        self.0.recv().unwrap_or_else(gone)
    }
}
struct Reader {
    jobs: mpsc::Sender<(Job, mpsc::Sender<Data>)>,
    thread: JoinHandle<()>,
}

/// The thread and the open files by their handle in the guest.
#[derive(Default)]
pub(super) struct Ahead {
    files: BTreeMap<u32, Open>,
    /// The file that was opened last, and all that were read in this session.
    last: String,
    guessed: HashSet<String>,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    reader: Option<Reader>,
}
impl Drop for Ahead {
    fn drop(&mut self) {
        if let Some(Reader { jobs, thread }) = self.reader.take() {
            drop(jobs);
            let _ = thread.join();
        }
        for (_, file) in std::mem::take(&mut self.files) {
            file.item.closed.store(true, Relaxed);
        }
        self.shared.lock().closed = true;
        self.shared.signal.notify_all();
        if let Some(thread) = self.thread.take() {
            // It may still have to write the list.
            let _ = thread.join();
        }
    }
}

impl Ahead {
    /// Uses the list of earlier sessions in a file.
    pub fn start(&mut self, path: PathBuf, title: &Title) {
        let list = load(&path).unwrap_or_default();
        let mut work = self.shared.lock();
        work.list = list;
        work.path = Some(path);
        drop(work);
        self.follow(title);
    }
    pub fn open(&mut self, id: u32, name: &str, path: &Path, size: u64, now: u64, title: &Title) {
        self.close(id);
        let item = Arc::new(Item {
            path: path.to_owned(),
            closed: AtomicBool::new(false),
        });
        let name = name.to_ascii_lowercase();
        let new = Open {
            name: name.clone(),
            item,
            size,
            end: 0,
            time: now,
        };
        self.files.insert(id, new);
        if name != self.last {
            let last = std::mem::replace(&mut self.last, name.clone());
            self.guessed.insert(name.clone());
            let mut work = self.shared.lock();
            if work.list.len() < NAMES || work.list.contains_key(&last) {
                let next = &mut work.list.entry(last).or_default().next;
                if next.first() != Some(&name) {
                    next.retain(|n| *n != name);
                    next.insert(0, name);
                    next.truncate(WAYS);
                    work.changed = true;
                }
            }
            drop(work);
            self.follow(title);
        }
        self.moved(id, 0, now, title);
    }
    /// Asks for the files that came after the last one before.
    fn follow(&mut self, title: &Title) {
        let mut guard = self.shared.lock();
        let work = &mut *guard;
        // What was asked for and is not on its way any more was a wrong guess.
        for (name, _) in work.far.drain(..) {
            self.guessed.remove(&name);
        }
        // This one is open already.
        self.guessed.insert(self.last.clone());
        let mut seen = HashSet::from([&self.last]);
        let mut ways = VecDeque::from([&self.last]);
        let mut bytes = 0;
        while let Some(name) = ways.pop_front()
            && seen.len() < NEAR
            && work.far.len() < FILES
            && bytes < GUESS
        {
            let Some(known) = work.list.get(name) else {
                continue;
            };
            if known.bytes != 0 && self.guessed.insert(name.clone()) {
                bytes += known.bytes;
                work.far.push_back((name.clone(), known.bytes));
            }
            ways.extend(known.next.iter().filter(|n| seen.insert(n)));
        }
        let any = !work.far.is_empty();
        drop(guard);
        if any {
            self.run(title);
        }
    }
    pub fn close(&mut self, id: u32) {
        if let Some(old) = self.files.remove(&id) {
            old.item.closed.store(true, Relaxed);
        }
    }
    /// Reads for the title in the order of the calls.
    pub fn fetch(&mut self, job: Job) -> Fetch {
        let (to, from) = mpsc::channel();
        if self.reader.is_none() {
            let (jobs, list) = mpsc::channel::<(Job, mpsc::Sender<Data>)>();
            let shared = self.shared.clone();
            let work = move || {
                for (job, to) in list {
                    // Nobody waits for it any more after a state was loaded.
                    let _ = to.send(job());
                    shared.reading(false);
                }
            };
            let thread = std::thread::Builder::new().name("Wii U drive".into());
            let thread = thread.spawn(work).ok();
            self.reader = thread.map(|thread| Reader { jobs, thread });
        }
        match &self.reader {
            Some(reader) => {
                self.shared.reading(true);
                // The thread ends only with this side of the channel.
                let _ = reader.jobs.send((job, to));
            }
            None => _ = to.send(job()),
        }
        Fetch(from)
    }
    /// The title goes on reading at `pos`.
    pub fn moved(&mut self, id: u32, pos: u64, now: u64, title: &Title) {
        let Some(file) = self.files.get_mut(&id) else {
            return;
        };
        // The title may set a position behind the end.
        let pos = pos.min(file.size);
        if now.saturating_sub(file.time) < BURST && pos != 0 {
            let mut work = self.shared.lock();
            if work.list.len() < NAMES || work.list.contains_key(&file.name) {
                let known = work.list.entry(file.name.clone()).or_default();
                if known.bytes < pos {
                    known.bytes = pos;
                    work.changed = true;
                }
            }
        }
        if pos > file.end || pos.saturating_add(WINDOW) < file.end {
            // Somewhere else in the file.
            file.end = pos;
        }
        let to = file.end.saturating_add(WINDOW / 2).min(file.size);
        if file.end - pos > WINDOW / 2 || to <= file.end {
            return;
        }
        let request = Request {
            item: file.item.clone(),
            from: file.end,
            to,
        };
        file.end = to;
        let mut work = self.shared.lock();
        // With a full queue the drive has enough to do.
        if work.near.len() < 64 {
            work.near.push_back(request);
        }
        drop(work);
        self.run(title);
    }
    fn run(&mut self, title: &Title) {
        self.shared.signal.notify_one();
        if self.thread.is_some() {
            return;
        }
        let (shared, title) = (self.shared.clone(), title.folder());
        self.thread = std::thread::Builder::new()
            .name("Wii U files".into())
            .spawn(move || run(&shared, title.as_ref()))
            .ok();
    }
}

/// Reads until `stop` or the end of the file. Returns whether there may be more.
fn touch(file: &File, from: u64, to: u64, data: &mut Vec<u8>, stop: impl Fn() -> bool) -> bool {
    let mut at = from;
    while at < to && !stop() {
        data.resize((to - at).min(PIECE) as usize, 0);
        match read_at(file, at, data) {
            Ok(n) if n != 0 => at += n as u64,
            _ => return false,
        }
    }
    true
}

fn run(shared: &Shared, title: Option<&Title>) {
    let mut data = Vec::new();
    let mut open: Option<(Arc<Item>, File)> = None;
    // A guess that is not complete yet.
    let mut guess: Option<(File, u64, u64)> = None;
    let mut work = shared.lock();
    loop {
        if let Some(r) = work.near.pop_front() {
            drop(work);
            if open.as_ref().is_none_or(|o| !Arc::ptr_eq(&o.0, &r.item)) {
                let file = File::open(&r.item.path).ok();
                open = file.map(|file| (r.item.clone(), file));
            }
            if let Some((item, file)) = &open {
                touch(file, r.from, r.to, &mut data, || item.closed.load(Relaxed));
            }
            work = shared.lock();
            continue;
        }
        if work.closed {
            break;
        }
        if shared.busy.load(Relaxed) == 0 {
            if let Some((file, at, end)) = guess.take() {
                drop(work);
                let to = end.min(at + PIECE);
                let more = touch(&file, at, to, &mut data, || false) && to < end;
                guess = more.then_some((file, to, end));
                work = shared.lock();
                continue;
            }
            if let Some((name, bytes)) = work.far.pop_front() {
                drop(work);
                let path = title.and_then(|t| t.host(&name));
                let file = path.and_then(|p| File::open(p).ok());
                guess = file.map(|file| (file, 0, bytes));
                work = shared.lock();
                continue;
            }
        }
        let wait = shared
            .signal
            .wait_timeout(work, Duration::from_secs(2))
            .unwrap_or_else(|e| e.into_inner());
        work = wait.0;
        if wait.1.timed_out() {
            // Does not hold files that nobody needs.
            open = None;
            work = save(shared, work);
        }
    }
    drop(save(shared, work));
}
/// Writes the list if there is something new. The title does not wait for the drive.
fn save<'a>(shared: &'a Shared, mut work: MutexGuard<'a, Work>) -> MutexGuard<'a, Work> {
    let Some(path) = work.path.clone().filter(|_| work.changed) else {
        return work;
    };
    work.changed = false;
    let data = pack(&work.list);
    drop(work);
    if let Err(e) = data.and_then(|data| store(&path, &data)) {
        eprintln!("Wii U files, list for the next session: {e}");
    }
    shared.lock()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Temp(PathBuf);
    impl Temp {
        fn new(name: &str) -> (Self, Title) {
            let dir = std::env::temp_dir().join(format!("gcxu-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(dir.join("code")).unwrap();
            std::fs::create_dir_all(dir.join("content")).unwrap();
            let title = Title::open(&dir, &[]).unwrap();
            (Self(dir), title)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn stays_a_window_in_front() {
        let (dir, title) = Temp::new("window");
        let path = dir.0.join("content/a");
        std::fs::write(&path, vec![1; 100]).unwrap();
        let mut ahead = Ahead::default();
        let end = |a: &Ahead| a.files[&1].end;
        ahead.open(1, "content/a", &path, 100 << 20, 0, &title);
        assert_eq!(end(&ahead), WINDOW / 2);
        // Enough is on its way, then more is needed.
        let mut go = |pos, wanted| {
            ahead.moved(1, pos, 0, &title);
            assert_eq!(end(&ahead), wanted, "{pos}");
        };
        go(0, WINDOW);
        go(1000, WINDOW);
        go(WINDOW / 2 + 1000, WINDOW * 3 / 2);
        // Another place in both directions, and the end of the file.
        go(50 << 20, (50 << 20) + WINDOW / 2);
        go(0, WINDOW / 2);
        go((100 << 20) - 10, 100 << 20);
        let item = ahead.files[&1].item.clone();
        ahead.close(1);
        assert!(item.closed.load(Relaxed) && ahead.files.is_empty());
        ahead.moved(1, 5, 0, &title);
        // A path that is gone is no reason to fail.
        ahead.open(2, "content/b", &dir.0.join("nothing"), 10, 0, &title);
    }

    #[test]
    fn the_next_session_knows_the_order() {
        let (dir, title) = Temp::new("order");
        let list = dir.0.join("cache/list");
        let session = |names: &[&str]| {
            let mut ahead = Ahead::default();
            // A thread would take the guesses away.
            ahead.thread = std::thread::Builder::new().spawn(|| ()).ok();
            ahead.start(list.clone(), &title);
            let mut out = Vec::new();
            for (i, name) in [""].iter().chain(names).enumerate() {
                if i != 0 {
                    let path = dir.0.join(name);
                    ahead.open(1, name, &path, 5000, 0, &title);
                    ahead.moved(1, 1000 * i as u64, 5, &title);
                    // Too late to count.
                    ahead.moved(1, 4000, BURST, &title);
                }
                let far = &ahead.shared.lock().far;
                out.push(
                    far.iter()
                        .map(|(n, b)| format!("{n} {b}"))
                        .collect::<Vec<_>>(),
                );
            }
            drop(save(&ahead.shared, ahead.shared.lock()));
            out
        };
        let abc = ["content/a", "content/b", "content/C"];
        assert!(session(&abc).iter().all(|far| far.is_empty()));
        let all = ["content/a 1000", "content/b 2000", "content/c 3000"];
        let second = session(&abc);
        assert_eq!(second[0], all);
        // Known files are not read again.
        assert_eq!(second[1], all[1..]);
        assert!(second[3].is_empty());
        // Another way through the title and a loop. The latest way comes first.
        session(&["content/a", "content/c", "content/a"]);
        // The file read again went further.
        assert_eq!(session(&[])[0], ["content/a 3000", all[2], all[1]]);

        let good = std::fs::read(&list).unwrap();
        for at in [0, 9, good.len() / 2, good.len() - 1] {
            let mut bad = good.clone();
            bad[at] ^= 4;
            std::fs::write(&list, bad).unwrap();
            assert!(load(&list).is_none(), "{at}");
        }
        for len in [0, 3, 12, good.len() - 1] {
            std::fs::write(&list, &good[..len]).unwrap();
            assert!(load(&list).is_none(), "{len}");
        }
        // Names never leave the title.
        let mut bad = List::new();
        bad.insert("../a".into(), Known::default());
        store(&list, &pack(&bad).unwrap()).unwrap();
        assert!(load(&list).is_none());
        // Nor do sizes that lie keep the thread busy.
        let mut big = List::new();
        let known = |next: &str| Known {
            bytes: u64::MAX,
            next: vec![next.into()],
        };
        big.insert(String::new(), known("content/a"));
        big.insert("content/a".into(), known("content/b"));
        big.insert("content/b".into(), known("content/a"));
        store(&list, &pack(&big).unwrap()).unwrap();
        assert_eq!(session(&[])[0], [format!("content/a {GUESS}")]);
    }

    #[test]
    fn reading_ends_with_the_file() {
        let (dir, title) = Temp::new("end");
        let path = dir.0.join("content/a");
        std::fs::write(&path, [1; 100]).unwrap();
        let (file, mut data) = (File::open(&path).unwrap(), Vec::new());
        assert!(touch(&file, 0, 100, &mut data, || false));
        assert!(!touch(&file, 0, 101, &mut data, || false));
        assert!(!touch(&file, u64::MAX - 5, u64::MAX, &mut data, || false));
        // A position far behind the end is not a size.
        let mut ahead = Ahead::default();
        ahead.open(1, "content/a", &path, 100, 0, &title);
        ahead.moved(1, 1 << 40, 1, &title);
        assert_eq!(ahead.shared.lock().list["content/a"].bytes, 100);
    }

    #[test]
    fn a_thread_reads_and_writes_the_list() {
        let (dir, title) = Temp::new("thread");
        let list = dir.0.join("cache/list");
        std::fs::write(dir.0.join("content/a"), vec![1; 3 << 20]).unwrap();
        for _ in 0..2 {
            let mut ahead = Ahead::default();
            ahead.start(list.clone(), &title);
            ahead.shared.reading(true);
            ahead.open(1, "content/a", &dir.0.join("content/a"), 3 << 20, 0, &title);
            ahead.shared.reading(false);
            ahead.moved(1, 3 << 20, 1, &title);
            ahead.open(
                2,
                "content/missing",
                &dir.0.join("content/missing"),
                9,
                2,
                &title,
            );
            ahead.moved(2, 9, 3, &title);
        }
        let list = load(&list).unwrap();
        assert_eq!(list[""].next, ["content/a"]);
        assert_eq!(list["content/a"].bytes, 3 << 20);
        assert_eq!(list["content/a"].next, ["content/missing"]);
    }
}
