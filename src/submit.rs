//! One thread owns the order of queue writes and submissions. The emulated
//! machine only hands over finished batches, and waits for them where the
//! guest can observe a result.
use std::sync::{
    Arc, Mutex,
    mpsc::{self, SyncSender},
};
type Job = Box<dyn FnOnce() + Send>;

pub(super) struct Submitter {
    worker: Option<(SyncSender<Job>, std::thread::JoinHandle<()>)>,
}
impl Submitter {
    /// Batches in flight before the producer has to wait.
    const DEPTH: usize = 32;
    pub fn new() -> Self {
        let (tx, jobs) = mpsc::sync_channel::<Job>(Self::DEPTH);
        let worker = std::thread::Builder::new()
            .name("GX submission".into())
            .spawn(move || jobs.iter().for_each(|job| job()))
            .ok()
            .map(|thread| (tx, thread));
        Self { worker }
    }
    /// Run a job behind all earlier ones.
    pub fn run(&self, job: impl FnOnce() + Send + 'static) {
        match &self.worker {
            // A failed job ends the thread. Whoever waits for its result
            // finds the channel closed and reports the failure.
            Some((tx, _)) => drop(tx.send(Box::new(job))),
            None => job(),
        }
    }
    /// Wait until every earlier job has reached the queue.
    pub fn drain(&self) {
        let (tx, rx) = mpsc::sync_channel(1);
        self.run(move || {
            let _ = tx.send(());
        });
        let _ = rx.recv();
    }
}
impl Drop for Submitter {
    fn drop(&mut self) {
        if let Some((tx, thread)) = self.worker.take() {
            drop(tx);
            let _ = thread.join();
        }
    }
}

/// Reuses the large word lists which travel between the threads.
#[derive(Clone, Default)]
pub(super) struct Pool(Arc<Mutex<Vec<Vec<u32>>>>);
impl Pool {
    pub fn take(&self) -> Vec<u32> {
        self.0
            .lock()
            .ok()
            .and_then(|mut v| v.pop())
            .unwrap_or_default()
    }
    pub fn give(&self, mut words: Vec<u32>) {
        words.clear();
        if let Ok(mut v) = self.0.lock()
            && v.len() < 8
        {
            v.push(words);
        }
    }
    /// Return a shared list once its last user is done.
    pub fn release(&self, words: Arc<Vec<u32>>) {
        if let Some(words) = Arc::into_inner(words) {
            self.give(words);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jobs_run_in_order_and_drain_waits_for_them() {
        let submit = Submitter::new();
        let seen = Arc::new(Mutex::new(Vec::new()));
        for i in 0..100 {
            let seen = seen.clone();
            submit.run(move || seen.lock().unwrap().push(i));
        }
        submit.drain();
        assert!(seen.lock().unwrap().iter().copied().eq(0..100));
    }

    #[test]
    fn a_failed_job_closes_its_channel_without_blocking_later_ones() {
        let submit = Submitter::new();
        let (tx, rx) = mpsc::sync_channel::<()>(1);
        submit.run(move || {
            let _tx = tx;
            std::panic::resume_unwind(Box::new("expected"));
        });
        assert!(rx.recv().is_err());
        submit.run(|| ());
        submit.drain();
    }

    #[test]
    fn shared_lists_return_after_their_last_user() {
        let pool = Pool::default();
        let words = Arc::new(vec![1, 2, 3]);
        let other = words.clone();
        pool.release(words);
        assert_eq!(pool.take().capacity(), 0);
        pool.release(other);
        let words = pool.take();
        assert!(words.is_empty() && words.capacity() >= 3);
    }
}
