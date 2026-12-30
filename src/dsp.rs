//! A machine owns one audio execution thread. It never sees live MEM1 while
//! the CPU is running. For masked tasks the next block can be computed early,
//! then validated against the actual voice parameters at the guest strobe.
use super::{Aram, BLOCK, Mixer, STRIDE, Voice};
use std::sync::mpsc::{self, Receiver, SyncSender};

struct Parameter {
    index: usize,
    before: [u8; STRIDE],
    after: [u8; STRIDE],
}
struct Batch {
    table: usize,
    mask: [u16; 4],
    coeff: [i16; 32],
    voices: Vec<Voice>,
    params: Vec<Parameter>,
    sum: [[i64; 2]; BLOCK],
    active: u64,
}
impl Batch {
    fn new() -> Box<Self> {
        Box::new(Self {
            table: 0,
            mask: [0; 4],
            coeff: [0; 32],
            voices: vec![],
            params: vec![],
            sum: [[0; 2]; BLOCK],
            active: 0,
        })
    }
    fn capture(&mut self, mixer: &Mixer, ram: &[u8]) {
        self.voices.clone_from(&mixer.voices);
        self.table = mixer.place.table;
        self.mask = mixer.mask;
        self.coeff = mixer.coeff;
        self.params.clear();
        for (i, v) in self.voices.iter_mut().enumerate() {
            if self.mask[i / 16] & (0x8000 >> (i % 16)) == 0 {
                v.started = false;
                continue;
            }
            let p = mixer.place.table + i * STRIDE;
            if let Some(s) = ram.get(p..p + STRIDE) {
                let bytes = s.try_into().unwrap();
                self.params.push(Parameter {
                    index: i,
                    before: bytes,
                    after: bytes,
                });
            }
        }
    }
    fn valid(&self, mixer: &Mixer, ram: &[u8]) -> bool {
        self.table == mixer.place.table
            && self.coeff == mixer.coeff
            && self.voices.len() == mixer.voices.len()
            && self.mask == mixer.mask
            && self.params.iter().all(|v| {
                let p = mixer.place.table + v.index * STRIDE;
                ram.get(p..p + STRIDE) == Some(&v.before[..])
            })
    }
    fn execute(&mut self, aram: &[u8]) {
        self.sum.fill([0; 2]);
        self.active = 0;
        for v in &mut self.params {
            if self.voices[v.index].mix(&mut v.after, aram, &self.coeff, &mut self.sum) {
                self.active += 1;
            }
        }
    }
}
#[test]
fn predicted_voice_block_requires_the_same_table_and_coefficients() {
    let ram = [0; STRIDE * 2];
    let mut mixer = Mixer {
        voices: vec![Voice::default()],
        mask: [0x8000, 0, 0, 0],
        ..Default::default()
    };
    let mut b = Batch::new();
    b.capture(&mixer, &ram);
    assert!(b.valid(&mixer, &ram));
    mixer.place.table = STRIDE;
    assert!(!b.valid(&mixer, &ram));
    mixer.place.table = 0;
    mixer.coeff[3] = 123;
    assert!(!b.valid(&mixer, &ram));
}

enum Task {
    Voices(Box<Batch>),
    Ax {
        ram: crate::space::Ram,
        pointer: u32,
        words: u16,
        active: u64,
        peak: u16,
        mixed: u64,
    },
}
pub(super) struct Worker {
    tx: SyncSender<(Task, Aram)>,
    rx: Receiver<Task>,
    free: Option<Box<Batch>>,
    pending: bool,
}
impl Worker {
    pub fn spawn() -> Option<Self> {
        let (tx, tasks) = mpsc::sync_channel::<(Task, Aram)>(1);
        let (done, rx) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("GC DSP".into())
            .spawn(move || {
                while let Ok((mut task, aram)) = tasks.recv() {
                    match &mut task {
                        Task::Voices(b) => b.execute(&aram),
                        Task::Ax {
                            ram,
                            pointer,
                            words,
                            active,
                            peak,
                            mixed,
                        } => {
                            let mut stats = Mixer::default();
                            crate::ax::render(&mut stats, ram, &aram, *pointer, *words);
                            *active = stats.active;
                            *peak = stats.peak;
                            *mixed = stats.mixed;
                        }
                    }
                    drop(aram);
                    if done.send(task).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self {
            tx,
            rx,
            free: None,
            pending: false,
        })
    }
    fn collect(&mut self) -> Box<Batch> {
        self.pending = false;
        let Task::Voices(b) = self.rx.recv().expect("DSP task") else {
            unreachable!()
        };
        b
    }
    pub fn cancel(&mut self) {
        if self.pending {
            self.free = Some(self.collect());
        }
    }
    fn start(&mut self, mut b: Box<Batch>, mixer: &Mixer, ram: &[u8], aram: &Aram) {
        b.capture(mixer, ram);
        self.tx
            .send((Task::Voices(b), aram.clone()))
            .expect("DSP worker");
        self.pending = true;
    }
    pub fn mix(&mut self, mixer: &mut Mixer, ram: &mut [u8], aram: &Aram) -> [[i64; 2]; BLOCK] {
        let predicted = self.pending;
        let mut b = if predicted {
            self.collect()
        } else {
            self.free.take().unwrap_or_else(Batch::new)
        };
        // At the strobe there is no guest work left to overlap. Avoid a
        // synchronous thread round trip on the first block or a miss.
        if !predicted || !b.valid(mixer, ram) {
            b.capture(mixer, ram);
            b.execute(aram);
        }
        for v in &b.params {
            let p = mixer.place.table + v.index * STRIDE;
            ram[p..p + STRIDE].copy_from_slice(&v.after);
        }
        mixer.active += b.active;
        std::mem::swap(&mut mixer.voices, &mut b.voices);
        let sum = b.sum;
        if mixer.index + 1 < mixer.blocks && mixer.mask != [0; 4] {
            self.start(b, mixer, ram, aram);
        } else {
            self.free = Some(b);
        }
        sum
    }
    // AX follows a guest-linked command list. Transfer exclusive ownership
    // of MEM1 until the reply, including aliasing voice and output buffers.
    pub fn ax(
        &mut self,
        mixer: &mut Mixer,
        ram: &mut crate::space::Ram,
        aram: &Aram,
        pointer: u32,
        words: u16,
    ) {
        self.cancel();
        self.tx
            .send((
                Task::Ax {
                    ram: std::mem::take(ram),
                    pointer,
                    words,
                    active: 0,
                    peak: 0,
                    mixed: 0,
                },
                aram.clone(),
            ))
            .expect("DSP worker");
        let Task::Ax {
            ram: data,
            active,
            peak,
            mixed,
            ..
        } = self.rx.recv().expect("AX reply")
        else {
            unreachable!()
        };
        *ram = data;
        mixer.peak = mixer.peak.max(peak);
        mixer.active += active;
        mixer.mixed += mixed;
    }
}
