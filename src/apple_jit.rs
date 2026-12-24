//! Apple Silicon tiering experiment. Compile bounded, register-only CTR loops.
//! Guest memory and interrupt handling stay in the normal dispatcher.
use super::{Cpu, Profile};
use std::{
    path::PathBuf,
    sync::{Mutex, OnceLock, mpsc},
    thread,
};

type Entry = unsafe extern "C" fn(*mut u32, u32);
type Key = (u32, Vec<u32>);
const MAX: usize = 128;
const SPACE: usize = 8 << 20;
unsafe extern "C" {
    fn mmap(addr: *mut u8, size: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn pthread_jit_write_protect_np(enabled: i32);
    fn sys_icache_invalidate(ptr: *mut u8, len: usize);
}

// One process-wide MAP_JIT region. Pages are append-only and never recycled
// while another session could be calling a published entry.
fn publish(code: &[u32]) -> Option<Entry> {
    static ARENA: OnceLock<Mutex<(usize, usize, std::collections::HashMap<Vec<u32>, Entry>)>> =
        OnceLock::new();
    let mut arena = ARENA
        .get_or_init(|| {
            // SAFETY: anonymous, private Darwin MAP_JIT mapping, no fixed address.
            let ptr = unsafe { mmap(std::ptr::null_mut(), SPACE, 7, 0x1000 | 0x0800 | 2, -1, 0) };
            Mutex::new((ptr as usize, 0, Default::default()))
        })
        .lock()
        .ok()?;
    if let Some(entry) = arena.2.get(code) {
        return Some(*entry);
    }
    let len = std::mem::size_of_val(code);
    if matches!(arena.0, 0 | usize::MAX) || len == 0 || arena.1 + len > SPACE {
        return None;
    }
    let dst = (arena.0 + arena.1) as *mut u8;
    // SAFETY: the lock serializes disjoint writes. No allocation, callback
    // or fallible work occurs with thread-local write protection disabled.
    let entry = unsafe {
        pthread_jit_write_protect_np(0);
        std::ptr::copy_nonoverlapping(code.as_ptr().cast::<u8>(), dst, len);
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(dst, len);
        std::mem::transmute::<*mut u8, Entry>(dst)
    };
    arena.1 += len.next_multiple_of(64);
    arena.2.insert(code.to_vec(), entry);
    Some(entry)
}

#[derive(Clone, Copy)]
enum Op {
    Delta(usize, u32),
    Binary(usize, usize, usize, u32),
}
fn decode(words: &[u32]) -> Option<Vec<Op>> {
    let mut ops = Vec::new();
    for &w in words {
        let d = (w >> 21 & 31) as usize;
        let a = (w >> 16 & 31) as usize;
        let b = (w >> 11 & 31) as usize;
        match w >> 26 {
            14 | 15 if d == a && a != 0 => {
                ops.push(Op::Delta(d, (w as i16 as u32) << ((w >> 26 & 1) * 16)))
            }
            31 if w & 1 == 0 => match w >> 1 & 1023 {
                // Same no-op cache hints as Cpu::execute.
                54 | 86 | 246 | 278 | 470 | 982 => (),
                266 => ops.push(Op::Binary(d, a, b, 0x0b000000)),
                40 => ops.push(Op::Binary(d, b, a, 0x4b000000)),
                444 => ops.push(Op::Binary(a, d, b, 0x2a000000)),
                316 => ops.push(Op::Binary(a, d, b, 0x4a000000)),
                28 => ops.push(Op::Binary(a, d, b, 0x0a000000)),
                _ => return None,
            },
            _ => return None,
        }
    }
    (!ops.is_empty()).then_some(ops)
}

fn load(g: usize, r: u32) -> u32 {
    0xb9400000 | (g as u32) << 10 | r
}
fn store(g: usize, r: u32) -> u32 {
    0xb9000000 | (g as u32) << 10 | r
}
fn constant(code: &mut Vec<u32>, v: u32) {
    code.push(0x52800002 | ((v & 65535) << 5)); // movz w2
    if v >> 16 != 0 {
        code.push(0x72a00002 | ((v >> 16) << 5));
    }
}

// x0 points at 32 guest GPRs. w1 is a strictly positive trip count.
// w2 is scratch. w3..w15 are caller-saved, all spills stay inside the GPRs.
fn emit(words: &[u32], tier: u8) -> Option<Vec<u32>> {
    let mut ops = decode(words)?;
    let mut regs = [0u32; 32];
    let mut next = 3;
    let mut dirty = [false; 32];
    for op in &ops {
        let (d, a, b) = match *op {
            Op::Delta(d, _) => (d, d, d),
            Op::Binary(d, a, b, _) => (d, a, b),
        };
        dirty[d] = true;
        for g in [d, a, b] {
            if regs[g] == 0 {
                regs[g] = next;
                next += 1;
            }
        }
    }
    if next > 16 {
        return None;
    }
    let mut code = Vec::new();
    if tier >= 2 {
        for (g, &r) in regs.iter().enumerate() {
            if r != 0 {
                code.push(load(g, r));
            }
        }
    }
    // Fold independent induction variables to one multiply-add per GPR.
    let folded = tier == 3 && ops.iter().all(|op| matches!(op, Op::Delta(..)));
    if folded {
        let mut sums = [0u32; 32];
        for op in &ops {
            if let Op::Delta(d, v) = *op {
                sums[d] = sums[d].wrapping_add(v);
            }
        }
        ops = (0..32)
            .filter(|&i| sums[i] != 0)
            .map(|i| Op::Delta(i, sums[i]))
            .collect();
    }
    let start = code.len();
    for op in ops {
        let d = match op {
            Op::Delta(d, v) => {
                if tier == 1 {
                    code.push(load(d, regs[d]));
                }
                constant(&mut code, v);
                let r = regs[d];
                code.push(if folded {
                    0x1b020020 | r << 10 | r
                } else {
                    0x0b020000 | r << 5 | r
                });
                d
            }
            Op::Binary(d, a, b, ins) => {
                if tier == 1 {
                    code.extend([load(a, regs[a]), load(b, regs[b])]);
                }
                code.push(ins | regs[b] << 16 | regs[a] << 5 | regs[d]);
                d
            }
        };
        if tier == 1 {
            code.push(store(d, regs[d]));
        }
    }
    if !folded {
        code.push(0x71000421); // subs w1,w1,#1
        let offset = (start as i32 - code.len() as i32) as u32;
        code.push(0x54000001 | (offset & 0x7ffff) << 5); // b.ne
    }
    if tier >= 2 {
        for (g, &r) in regs.iter().enumerate() {
            if dirty[g] {
                code.push(store(g, r));
            }
        }
    }
    code.push(0xd65f03c0); // ret
    Some(code)
}

struct Slot {
    key: Key,
    hits: u32,
    tier: u8,
    pending: bool,
    entry: Option<Entry>,
}
type Request = (Key, u8);
type Reply = (Key, u8, Option<Entry>, bool);
struct Worker {
    tx: mpsc::SyncSender<Request>,
    rx: mpsc::Receiver<Reply>,
}
fn worker(root: Option<PathBuf>, id: u32) -> Option<Worker> {
    let (tx, jobs) = mpsc::sync_channel::<Request>(32);
    let (results, rx) = mpsc::channel();
    thread::Builder::new()
        .name("gcx-opt".into())
        .spawn(move || {
            let dir = root.map(|p| p.join(format!("arm64-v1/{id:08x}")));
            while let Ok((key, mut tier)) = jobs.recv() {
                let file = dir.as_ref().map(|p| p.join(format!("{:08x}.bin", key.0)));
                let mut cached = false;
                let mut entry = None;
                if tier == 1
                    && let Some(path) = &file
                    && path.metadata().is_ok_and(|m| m.len() < 4096)
                    && let Ok(data) = std::fs::read(path)
                    && let Some(code) = emit(&key.1, 3)
                    && let Ok(expected) = bincode::serialize(&(&key.1, &code))
                    && expected == data
                {
                    // Never trust executable bytes from disk. Check the entire
                    // artifact against the current deterministic emitter first.
                    entry = publish(&code);
                    cached = entry.is_some();
                    tier = 3;
                } else if let Some(code) = emit(&key.1, tier) {
                    entry = publish(&code);
                    // Persist the optimized form once a loop reaches T2.
                    // Short scenes often finish before live T3 promotion.
                    if tier == 2
                        && entry.is_some()
                        && let Some(file) = file
                        && let Some(optimized) = emit(&key.1, 3)
                        && let Ok(data) = bincode::serialize(&(&key.1, &optimized))
                        && std::fs::create_dir_all(file.parent().unwrap()).is_ok()
                    {
                        let tmp = file.with_extension(format!(
                            "{}.{:?}.tmp",
                            std::process::id(),
                            thread::current().id()
                        ));
                        if std::fs::write(&tmp, data).is_ok() {
                            let _ = std::fs::rename(tmp, file);
                        }
                    }
                }
                if results.send((key, tier, entry, cached)).is_err() {
                    break;
                }
            }
        })
        .ok()?;
    Some(Worker { tx, rx })
}

pub(crate) struct Cache {
    pub enabled: bool,
    root: Option<PathBuf>,
    slots: Vec<Option<Slot>>,
    worker: Option<Worker>,
}
impl Cache {
    pub fn new() -> Self {
        let root = std::env::var_os("GCX_JIT_CACHE")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(|h| PathBuf::from(h).join("Library/Caches/AES_Oxide/GCX"))
            });
        Self {
            enabled: std::env::var_os("GCX_NO_TIERS").is_none(),
            root,
            slots: (0..MAX).map(|_| None).collect(),
            worker: None,
        }
    }
    pub fn drain(&mut self, profile: &mut Profile) {
        if let Some(worker) = &self.worker {
            while let Ok((key, tier, entry, cached)) = worker.rx.try_recv() {
                if let Some(s) = &mut self.slots[index(key.0)]
                    && s.key == key
                {
                    s.pending = false;
                    s.tier = tier;
                    s.entry = entry;
                    profile.disk_hits += cached as u64;
                }
            }
        }
    }
    pub fn run(
        &mut self,
        cpu: &mut Cpu,
        ram: &[u8],
        branch: u32,
        budget: u64,
        id: u32,
        profile: &mut Profile,
    ) -> u64 {
        let pc = cpu.pc;
        let back = -(branch as i16 as i32);
        if !(4..=48).contains(&back) || cpu.ctr < 2 || pc >> 30 == 1 {
            return 0;
        }
        let width = 1 + back as u64 / 4;
        let trips = ((budget - 1) / width).min((cpu.ctr - 1) as u64);
        if trips == 0 {
            return 0;
        }
        let end = (pc & 0x3fffffff) as usize;
        if end < back as usize || end + 4 > ram.len() {
            return 0;
        }
        let src = &ram[end - back as usize..end];
        let idx = index(pc);
        if self.slots[idx].as_ref().is_none_or(|s| {
            s.key.0 != pc
                || s.key.1.len() * 4 != src.len()
                || s.key
                    .1
                    .iter()
                    .zip(src.chunks_exact(4))
                    .any(|(&w, b)| w.to_be_bytes() != b)
        }) {
            let words = src
                .chunks_exact(4)
                .map(|b| u32::from_be_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>();
            let tier = if decode(&words).is_some() { 0 } else { 255 };
            self.slots[idx] = Some(Slot {
                key: (pc, words),
                hits: 0,
                tier,
                pending: false,
                entry: None,
            });
        }
        let s = self.slots[idx].as_mut().unwrap();
        if s.tier == 255 {
            return 0;
        }
        s.hits = s.hits.saturating_add(1);
        if !s.pending && s.tier < 3 && s.hits >= [8, 64, 512][s.tier as usize] {
            if self.worker.is_none() {
                self.worker = worker(self.root.clone(), id);
            }
            if let Some(worker) = &self.worker {
                s.pending = worker.tx.try_send((s.key.clone(), s.tier + 1)).is_ok();
            } else {
                self.enabled = false;
            }
        }
        let Some(entry) = s.entry else {
            return 0;
        };
        // SAFETY: the exact body was rechecked above. Only the emitter's
        // fixed GPR offsets are accessible, and all code lives for the process.
        unsafe {
            entry(cpu.gpr.as_mut_ptr(), trips as u32);
        }
        cpu.ctr -= 1 + trips as u32;
        cpu.pc = if cpu.ctr == 0 {
            pc.wrapping_add(4)
        } else {
            pc - back as u32
        };
        let n = 1 + trips * width;
        profile.native_instructions += n;
        profile.dispatches += 1;
        profile.tier_cycles[s.tier as usize - 1] += n;
        n
    }
}
fn index(pc: u32) -> usize {
    ((pc >> 2) as usize) % MAX
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_tiers_match_powerpc() {
        let mut bus = crate::bus::Bus::new();
        for body in [
            vec![0x7c0018ac, 0x38630020],
            vec![0x3863ffff, 0x3c630003, 0x38a58000],
            vec![0x7c642a14, 0x7c851850, 0x7ca32278, 0x7c862b78, 0x7cc72838],
        ] {
            for n in [1, 2, 7, 83] {
                let mut cpu = Cpu::new();
                cpu.gpr = std::array::from_fn(|i| (i as u32).wrapping_mul(0x9e3779b9));
                let initial = cpu.gpr;
                for _ in 0..n {
                    for &word in &body {
                        assert!(cpu.execute(word, &mut bus));
                    }
                }
                for tier in 1..=3 {
                    let mut gpr = initial;
                    let code = emit(&body, tier).unwrap();
                    let f = publish(&code).unwrap();
                    // SAFETY: emitter-generated code, 32 registers and n > 0.
                    unsafe {
                        f(gpr.as_mut_ptr(), n);
                    }
                    assert_eq!(gpr, cpu.gpr, "tier {tier} count {n}");
                }
            }
        }
        for word in [0x80000000, 0x90000000, 0x7c642a15, 0x48000000, 0x44000002] {
            assert!(emit(&[word], 1).is_none());
        }
    }

    #[test]
    fn short_loop_cached_at_second_tier() {
        let dir = std::env::temp_dir().join(format!(
            "gcx-short-{}-{:?}",
            std::process::id(),
            thread::current().id()
        ));
        let key = (4, vec![0x38630020]);
        let worker = worker(Some(dir.clone()), 42).unwrap();
        for tier in [2, 1] {
            worker.tx.send((key.clone(), tier)).unwrap();
            let (_, actual, entry, reused) = worker
                .rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap();
            assert!(entry.is_some());
            assert_eq!(
                (actual, reused),
                if tier == 2 { (2, false) } else { (3, true) }
            );
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn cache_promotes_reloads_and_rejects_modified_code() {
        let dir = std::env::temp_dir().join(format!(
            "gcx-tier-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let mut ram = [0u8; 32];
        ram[..4].copy_from_slice(&0x38630020u32.to_be_bytes());
        let mut profile = Profile::default();
        for cycle in 0..3 {
            let mut cache = Cache::new();
            cache.root = Some(dir.clone());
            let mut cpu = Cpu::new();
            let start = std::time::Instant::now();
            let mut seen = [false; 4];
            loop {
                assert!(start.elapsed().as_secs() < 5);
                cache.drain(&mut profile);
                cpu.pc = 4;
                cpu.ctr = 20;
                cpu.gpr[3] = 0;
                let n = cache.run(&mut cpu, &ram, 0x4200fffc, 16, 5, &mut profile);
                if n != 0 {
                    assert_eq!((cpu.pc, cpu.ctr, cpu.gpr[3], n), (0, 12, 224, 15));
                    let tier = cache.slots[index(4)].as_ref().unwrap().tier;
                    seen[tier as usize] = true;
                    if tier == 3 {
                        break;
                    }
                }
                std::thread::yield_now();
            }
            if cycle == 1 {
                assert_eq!(profile.disk_hits, 1);
                assert!(!seen[1] && !seen[2]);
                let file = dir.join("arm64-v1/00000005/00000004.bin");
                let mut data = std::fs::read(&file).unwrap();
                *data.last_mut().unwrap() ^= 1;
                std::fs::write(file, data).unwrap();
            } else {
                assert!(seen[1] && seen[2]);
            }
            let mut changed = ram;
            changed[3] = 4;
            cpu.pc = 4;
            assert_eq!(
                cache.run(&mut cpu, &changed, 0x4200fffc, 16, 5, &mut profile),
                0
            );
        }
        assert_eq!(profile.disk_hits, 1);
        let _ = std::fs::remove_dir_all(dir);
    }
}
