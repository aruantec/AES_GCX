//! Where the time of the host goes. Numbers for diagnostics, nothing depends on them.
use std::{
    sync::atomic::{AtomicU64, Ordering::Relaxed},
    time::Instant,
};

#[derive(Clone, Copy)]
pub(super) enum Kind {
    /// Programs to the language of the host, on the thread of the guest.
    Translate,
    /// Modules and pipelines, on other threads.
    Module,
    Pipeline,
    /// The guest waits for the thread that hands work to the host.
    Wait,
    /// That thread waits for a pipeline.
    Stall,
    /// It hands over work, without the stalls.
    Submit,
    /// New textures, whether memory has changed, and data of textures.
    Create,
    Check,
    Decode,
    /// Results for the guest.
    Read,
    /// The search for known programs.
    Seek,
}
const NAMES: [&str; 11] = [
    "translate",
    "module",
    "pipeline",
    "wait",
    "stall",
    "submit",
    "create",
    "check",
    "decode",
    "read",
    "seek",
];
static TIMES: [[AtomicU64; 2]; NAMES.len()] =
    [const { [const { AtomicU64::new(0) }; 2] }; NAMES.len()];

pub(super) fn timed<T>(kind: Kind, work: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = work();
    let [time, count] = &TIMES[kind as usize];
    time.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    count.fetch_add(1, Relaxed);
    result
}

/// Seconds and count of each kind of work so far, in all renderers of the process.
pub fn times() -> [(&'static str, f64, u64); NAMES.len()] {
    std::array::from_fn(|i| {
        let [time, count] = &TIMES[i];
        (
            NAMES[i],
            time.load(Relaxed) as f64 / 1e9,
            count.load(Relaxed),
        )
    })
}
