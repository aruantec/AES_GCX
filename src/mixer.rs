//! Mailbox-level mixer for the observed 0x81/0x82 task family.
//! Offsets are 16-bit words in the guest's voice parameter table.
//!
//! A Wii has no auxiliary RAM. There the same task family first sends 0x8e
//! with one main memory address, and every voice address counts from it.
use crate::mem::MEM2_BASE;
use serde::{Deserialize, Serialize};
const BLOCK: usize = 80;
const STRIDE: usize = 384;
pub(crate) type Aram = std::sync::Arc<Vec<u8>>;
#[path = "dsp.rs"]
mod dsp;
/// The voice table and, once a Wii task named it, the main memory address
/// its sample addresses count from. Both share one saved word, whose upper
/// half is zero in every state written without a sample address.
#[derive(Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(from = "u64", into = "u64")]
struct Place {
    table: usize,
    samples: u32,
}
impl From<u64> for Place {
    fn from(n: u64) -> Self {
        Self {
            table: n as u32 as usize,
            samples: (n >> 32) as u32,
        }
    }
}
impl From<Place> for u64 {
    fn from(p: Place) -> u64 {
        u64::from(p.samples) << 32 | p.table as u64
    }
}
/// Where voices read their samples. ARAM only changes through its DMA, so a
/// worker may read it ahead of time. The CPU writes MEM2 at any moment.
#[derive(Clone, Copy)]
pub(crate) struct Banks<'a> {
    pub aram: &'a Aram,
    pub mem2: &'a [u8],
}
#[derive(Default, Serialize, Deserialize)]
pub(crate) struct Mixer {
    #[serde(skip)]
    worker: Option<dsp::Worker>,
    #[serde(skip)]
    inline: bool,
    command: Vec<u32>,
    place: Place,
    voices: Vec<Voice>,
    coeff: [i16; 32],
    out: [usize; 2],
    gain: u16,
    blocks: u8,
    index: u8,
    mask: [u16; 4],
    prefix: bool,
    pub mixed: u64,
    pub active: u64,
    pub peak: u16,
    /// Steps that the limiter of the Wii program still takes back up. At most ten blocks
    /// of 3 ms, so a state does without.
    #[serde(skip)]
    pub limiter: u16,
}
#[derive(Clone, Default, Serialize, Deserialize)]
struct Voice {
    base: usize,
    pos: u32,
    frac: u32,
    prev: i16,
    last: i16,
    loop_hist: [i16; 2],
    volume: [i32; 2],
    started: bool,
    done: bool,
}
fn sample(s: &[u8], i: usize) -> u16 {
    u16::from_be_bytes([s[i * 2], s[i * 2 + 1]])
}
fn long(s: &[u8], i: usize) -> u32 {
    (sample(s, i) as u32) << 16 | sample(s, i + 1) as u32
}
fn put(s: &mut [u8], i: usize, n: u16) {
    s[i * 2..i * 2 + 2].copy_from_slice(&n.to_be_bytes())
}
fn clip(x: i64) -> i16 {
    x.clamp(-32768, 32767) as i16
}

impl Voice {
    fn fetch(&mut self, mem: &[u8], codec: u16, coef: &[i16; 32]) -> Option<i16> {
        let i = self.pos as usize;
        let y = match codec {
            9 | 5 => {
                // AFC blocks carry sixteen residues and a predictor/scale byte.
                let n = codec as usize;
                let offset = self.base + (i / 16) * n;
                let frame = mem.get(offset..offset + n)?;
                let k = (frame[0] & 15) as usize * 2;
                let bits = if n == 9 { 4 } else { 2 };
                let bit = (i % 16) * bits;
                let signed = ((frame[1 + bit / 8] << (bit % 8)) as i8 >> (8 - bits)) as i64;
                let delta = signed << (frame[0] >> 4);
                let predicted =
                    self.last as i64 * coef[k] as i64 + self.prev as i64 * coef[k + 1] as i64;
                clip(delta + (predicted >> 11))
            }
            8 => (*mem.get(self.base + i)? as i8 as i16) << 8,
            16 | 0x21 => i16::from_be_bytes(
                mem.get(self.base + 2 * i..self.base + 2 * i + 2)?
                    .try_into()
                    .ok()?,
            ),
            _ => return None,
        };
        self.prev = self.last;
        self.last = y;
        self.pos += 1;
        Some(y)
    }
    // Report decoded input on the first block too. A streaming producer
    // polls the still-buffered samples plus the undecoded count to decide
    // when it is safe to overwrite the next part of its ARAM ring.
    fn report_position(&self, s: &mut [u8], codec: u16, end: u32) {
        let pos = self.pos.min(end);
        let (buffered, bytes) = match codec {
            5 | 9 => {
                let ready = pos.next_multiple_of(16).min(end);
                (ready - pos, ready.div_ceil(16) * u32::from(codec))
            }
            8 => (0, pos),
            16 => (0, pos * 2),
            _ => return,
        };
        put(s, 0x32, buffered as u16);
        let address = self.base as u32 + bytes;
        put(s, 0x38, (address >> 16) as u16);
        put(s, 0x39, address as u16);
        let remaining = end - pos - buffered;
        put(s, 0x3a, (remaining >> 16) as u16);
        put(s, 0x3b, remaining as u16);
    }
    fn mix(
        &mut self,
        s: &mut [u8],
        mem: &[u8],
        coeff: &[i16; 32],
        sum: &mut [[i64; 2]; BLOCK],
    ) -> bool {
        if sample(s, 0) == 0 {
            self.started = false;
            return false;
        }
        let codec = sample(s, 0x80);
        // MEM1 streams carry a sample capacity in a single word, a
        // circular PCM16 buffer and an independent count for the song.
        let stream = codec == 0x21;
        let (base, end, repeat) = if stream {
            (
                (long(s, 0x8c) & 0x03ff_ffff) as usize,
                u32::from(sample(s, 0x8a)),
                0,
            )
        } else {
            (long(s, 0x8c) as usize, long(s, 0x8a), long(s, 0x88))
        };
        let mut available = long(s, 0x3a);
        if base >= mem.len()
            || end == 0
            || !matches!(codec, 5 | 9 | 8 | 16 | 0x21)
            || (stream && base + 2 * end as usize > mem.len())
        {
            return false;
        }
        if sample(s, 4) != 0 || !self.started || self.base != base {
            *self = Voice {
                base,
                started: true,
                frac: 4096,
                ..Self::default()
            };
            put(s, 4, 0);
            put(s, 1, 0)
        }
        if self.done {
            return false;
        }
        let pitch = sample(s, 2) as u32;
        // In spatial mode the words after the route IDs are not individual
        // gains. The guest updates a packed position and a single envelope.
        // Approximate the front pair with equal-power panning.
        let mut target = [0i32; 2];
        if sample(s, 44) == 1 {
            let pan = (sample(s, 40) >> 8).min(126) as f32 / 126.;
            let gain = sample(s, 43) as i16 as f32;
            target = [1. - pan, pan].map(|p| (gain * p.sqrt()).round() as i32);
        } else {
            // The four-bus layout sends the front pair to the first two
            // destinations. The second pair can carry independent effect
            // sends and must not replace a silent front channel.
            let left = if (8..32).step_by(4).any(|i| sample(s, i) == 0xd00) {
                0xd00
            } else {
                0xd60
            };
            for i in (8..32).step_by(4) {
                let route = sample(s, i);
                if route == left || route == left + 0x60 {
                    target[usize::from(route != left)] = sample(s, i + 1) as i16 as i32
                }
            }
        }
        for (i, pair) in sum.iter_mut().enumerate() {
            while self.frac >= 4096 {
                if stream {
                    if available == 0 {
                        self.done = true;
                        break;
                    }
                    available -= 1;
                    if self.pos >= end {
                        self.pos = 0;
                    }
                }
                if self.pos == repeat {
                    self.loop_hist = [self.prev, self.last]
                }
                if self.pos >= end {
                    if sample(s, 0x81) != 0 && repeat < end {
                        self.pos = repeat;
                        // The producer replaces AFC predictor history when
                        // it refills the start of a circular buffer.
                        [self.prev, self.last] = if matches!(codec, 5 | 9) {
                            [sample(s, 0x83) as i16, sample(s, 0x82) as i16]
                        } else {
                            self.loop_hist
                        };
                    } else {
                        self.done = true;
                        break;
                    }
                }
                if self.fetch(mem, codec, coeff).is_none() {
                    self.done = true;
                    break;
                }
                self.frac -= 4096;
            }
            if self.done {
                put(s, 1, 1);
                break;
            }
            let v = self.prev as i64
                + (((self.last as i64 - self.prev as i64) * self.frac as i64) >> 12);
            for j in 0..2 {
                let gain =
                    self.volume[j] + (target[j] - self.volume[j]) * (i as i32 + 1) / BLOCK as i32;
                pair[j] += (v * gain as i64) >> 15;
            }
            self.frac += pitch;
        }
        self.volume = target;
        if stream {
            let cursor = long(s, 0x8c).wrapping_add(2 * (self.pos % end));
            // As with capacity at 0x8a, the count occupies the high
            // halfword. Report samples up to the ring boundary separately
            // from the total left in the song. A zero here on every block
            // makes the producer overwrite unplayed samples immediately.
            put(s, 0x36, (end - self.pos % end) as u16);
            put(s, 0x37, 0);
            put(s, 0x38, (cursor >> 16) as u16);
            put(s, 0x39, cursor as u16);
            put(s, 0x3a, (available >> 16) as u16);
            put(s, 0x3b, available as u16);
            return true;
        }
        self.report_position(s, codec, end);
        let left = end.saturating_sub(self.pos);
        put(s, 0x8e, (left >> 16) as u16);
        put(s, 0x8f, left as u16);
        true
    }
}
impl Mixer {
    pub fn valid(&self) -> bool {
        self.voices.len() <= 64
            && self.command.len() <= 64
            && self.place.table <= 0x3ffffff
            && self.place.samples <= 0x3fffffff
            && self.out.iter().all(|&p| p <= 0x3ffffff)
            && self.index <= self.blocks
            && self.voices.iter().all(|v| {
                v.frac < 70000
                    && v.pos <= 0x10000000
                    && v.volume.iter().all(|&n| i16::try_from(n).is_ok())
            })
    }
    pub fn packet(&mut self, word: u32, last: bool, ram: &[u8]) {
        if self.command.len() < 64 {
            self.command.push(word)
        }
        if !last {
            return;
        }
        self.cancel_prediction();
        let a = &self.command;
        match a[0] >> 24 {
            0x81 if a.len() >= 2 => {
                self.voices.clear();
                self.voices
                    .resize_with((a[0] & 255).min(64) as usize, Voice::default);
                self.place.table = (a[1] & 0x3ffffff) as usize;
                self.coeff = [0; 32];
                if a.len() >= 4 {
                    let p = (a[3] & 0x3ffffff) as usize;
                    if let Some(data) = ram.get(p..p + 64) {
                        for (dst, &v) in self.coeff.iter_mut().zip(data.as_chunks::<2>().0) {
                            *dst = i16::from_be_bytes(v)
                        }
                    }
                }
            }
            0x82 if a.len() >= 3 => {
                self.blocks = (a[0] >> 16) as u8;
                self.index = 0;
                self.prefix = false;
                self.mask = [0; 4];
                self.out = [a[1], a[2]].map(|p| (p & 0x3ffffff) as usize);
                self.gain = a[0] as u16;
            }
            0x8e if a.len() >= 2 => self.place.samples = a[1] & 0x3fffffff,
            _ => {}
        }
        self.command.clear()
    }
    pub fn rendering(&self) -> bool {
        self.index < self.blocks
    }
    // While rendering, the command buffer stages the words after the
    // CPU's DSP interrupt strobe. The two observed variants send either
    // one indexed 16-voice mask per strobe or two packed 32-voice masks.
    pub fn signal(&mut self) {
        if self.rendering() && self.prefix {
            self.command.clear();
            self.command.push(0)
        }
    }
    #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
    pub fn pending_poll(&self) -> bool {
        self.command.len() == 3 && self.rendering()
    }
    pub fn poll(&mut self, cycles: u64, ram: &mut [u8], banks: Banks) -> Option<u32> {
        // A zero second word could introduce the next indexed mask.
        // Allow a short guest-cycle window for its strobe.
        if self.command.len() != 3
            || !self.rendering()
            || (cycles as u32).wrapping_sub(self.command[2]) < 128
        {
            return None;
        }
        self.packed(0, ram, banks)
    }
    fn packed(&mut self, low: u32, ram: &mut [u8], banks: Banks) -> Option<u32> {
        let high = self.command[1];
        self.mask = [
            (high >> 16) as u16,
            high as u16,
            (low >> 16) as u16,
            low as u16,
        ];
        self.command.clear();
        self.prefix = false;
        self.finish_block(ram, banks)
    }
    pub fn sync(&mut self, mail: u32, cycles: u64, ram: &mut [u8], banks: Banks) -> Option<u32> {
        if !self.rendering() {
            return None;
        }
        if self.command.len() == 2 {
            if mail == 0 {
                self.command.push(cycles as u32);
                self.prefix = true;
                return None;
            }
            return self.packed(mail, ram, banks);
        }
        if !self.prefix && mail == 0 {
            self.prefix = true;
            return None;
        }
        self.prefix = false;
        let group = (mail >> 16) as usize;
        if self.command.len() == 1 && (group == 0 || group >= 4) {
            self.command.push(mail)
        } else {
            self.command.clear()
        }
        if group >= 4 {
            return None;
        }
        self.mask[group] = mail as u16;
        if group != 3 {
            return None;
        }
        self.finish_block(ram, banks)
    }
    pub fn cancel_prediction(&mut self) {
        if let Some(worker) = &mut self.worker {
            worker.cancel()
        }
    }
    fn worker(&mut self) -> Option<dsp::Worker> {
        if self.inline || !cfg!(feature = "dsp-worker") {
            return None;
        }
        if let Some(w) = self.worker.take() {
            return Some(w);
        }
        let worker = if std::env::var_os("GCX_SYNC_DSP").is_none() {
            dsp::Worker::spawn()
        } else {
            None
        };
        self.inline = worker.is_none();
        worker
    }
    pub fn ax(&mut self, ram: &mut crate::space::Ram, aram: &Aram, pointer: u32, words: u16) {
        if let Some(mut w) = self.worker() {
            w.ax(self, ram, aram, pointer, words);
            self.worker = Some(w)
        } else {
            crate::ax::render(self, ram, aram, pointer, words)
        }
    }
    fn finish_block(&mut self, ram: &mut [u8], banks: Banks) -> Option<u32> {
        // A predicted ARAM batch cannot observe guest writes to a MEM1
        // stream. Read those blocks at the strobe, never on a stale snapshot.
        let live_pcm = self.mask.iter().enumerate().any(|(group, &mask)| {
            let mut bits = mask;
            while bits != 0 {
                let i = group * 16 + bits.leading_zeros() as usize;
                let p = self.place.table + i * STRIDE;
                if i < self.voices.len()
                    && ram
                        .get(p..p + STRIDE)
                        .is_some_and(|s| sample(s, 0x80) == 0x21)
                {
                    return true;
                }
                bits &= !(0x8000 >> (i % 16));
            }
            false
        });
        // Samples in main memory change under a prediction the same way.
        let main = (self.place.samples != 0 && !banks.mem2.is_empty())
            .then_some(self.place.samples as usize);
        let sum = if !live_pcm
            && main.is_none()
            && let Some(mut w) = self.worker()
        {
            let sum = w.mix(self, ram, banks.aram);
            self.worker = Some(w);
            sum
        } else {
            self.cancel_prediction();
            let mut sum = [[0i64; 2]; BLOCK];
            for (i, v) in self.voices.iter_mut().enumerate() {
                if self.mask[i / 16] & (0x8000 >> (i % 16)) == 0 {
                    v.started = false;
                    continue;
                }
                let p = self.place.table + i * STRIDE;
                let Some(s) = ram.get(p..p + STRIDE) else {
                    continue;
                };
                let mut params: [u8; STRIDE] = s.try_into().unwrap();
                let stream = sample(s, 0x80) == 0x21;
                // Streams name main memory directly, on either console.
                let mem = if stream && long(s, 0x8c) & 0x30000000 == 0 {
                    &*ram
                } else if stream {
                    banks.mem2
                } else {
                    match main {
                        Some(at) if at >= MEM2_BASE => {
                            banks.mem2.get(at - MEM2_BASE..).unwrap_or_default()
                        }
                        Some(at) => ram.get(at..).unwrap_or_default(),
                        None => banks.aram,
                    }
                };
                let played = v.mix(&mut params, mem, &self.coeff, &mut sum);
                ram[p..p + STRIDE].copy_from_slice(&params);
                self.active += u64::from(played);
            }
            sum
        };
        self.mask = [0; 4];
        for ch in 0..2 {
            let p = self.out[ch] + self.index as usize * BLOCK * 2;
            if let Some(data) = ram.get_mut(p..p + BLOCK * 2) {
                for (i, lr) in sum.iter().enumerate() {
                    let v = clip((lr[ch] * self.gain as i64) >> 15);
                    self.peak = self.peak.max(v.unsigned_abs());
                    put(data, i, v as u16)
                }
            }
        }
        self.mixed += 1;
        self.index += 1;
        Some(0xf355ff00 | self.index as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn gamecube(aram: &Aram) -> Banks<'_> {
        Banks { aram, mem2: &[] }
    }
    // A Wii task names its sample memory once and the CPU keeps writing it.
    // A GameCube, and a Wii task that never named it, still read ARAM.
    #[test]
    fn wii_voices_read_main_memory_from_the_address_the_task_was_given() {
        let play = |command: Option<u32>, mem2: &mut Vec<u8>, aram: u8| {
            let mut m = Mixer::default();
            let mut ram = vec![0; 0x3000];
            for (i, word) in command.iter().enumerate() {
                m.packet(0x8e000000, false, &ram);
                m.packet(*word, i == 0, &ram);
            }
            for (i, word) in [0x81000001, 0x80000100].into_iter().enumerate() {
                m.packet(word, i == 1, &ram);
            }
            for (i, word) in [0x82037fff, 0x80001400, 0x80002000].into_iter().enumerate() {
                m.packet(word, i == 2, &ram);
            }
            for (k, v) in [
                (0, 1),
                (2, 4096),
                (4, 1),
                (8, 0xd00),
                (9, 0x4000),
                (0x80, 8),
                (0x8b, 640),
                (0x8d, 0x40),
            ] {
                put(&mut ram[0x100..], k, v)
            }
            let aram = Aram::new(vec![aram; 1024]);
            let mut level = [0; 3];
            for (block, out) in level.iter_mut().enumerate() {
                if block == 2 {
                    mem2.fill(0xe0);
                }
                m.mask[0] = 0x8000;
                let banks = Banks { aram: &aram, mem2 };
                m.finish_block(&mut ram, banks);
                *out = sample(&ram[0x1400 + 160 * block..], 79) as i16 / 256;
            }
            // The base survives a state, and the reader sees one plain word.
            let saved = bincode::serialize(&m.place).unwrap();
            assert_eq!(saved.len(), 8);
            assert!(bincode::deserialize::<Place>(&saved).unwrap() == m.place);
            assert!(m.valid());
            level
        };
        let samples = |level| {
            let mut mem2 = vec![0; 0x1000];
            mem2[0x840..0xac0].fill(level);
            mem2
        };
        assert_eq!(play(Some(0x90000800), &mut samples(64), 0), [31, 31, -16]);
        assert_eq!(play(None, &mut samples(64), 32), [15, 15, 15]);
        assert_eq!(play(Some(0x90000800), &mut vec![], 32), [15, 15, 15]);
        assert_eq!(play(Some(0x9ffffff0), &mut samples(64), 32), [0; 3]);
        let old = bincode::serialize(&0x8bc120usize).unwrap();
        let place: Place = bincode::deserialize(&old).unwrap();
        assert_eq!((place.table, place.samples), (0x8bc120, 0));
    }
    #[test]
    #[cfg(feature = "dsp-worker")]
    fn speculative_blocks_match_inline_after_parameter_mask_and_dma_changes() {
        let new = |inline| Mixer {
            inline,
            place: Place {
                table: 0x100,
                samples: 0,
            },
            voices: vec![Voice::default()],
            out: [0x1400, 0x2000],
            gain: 32767,
            blocks: 6,
            ..Default::default()
        };
        let mut a = new(false);
        a.worker = Some(dsp::Worker::spawn().unwrap());
        let mut b = new(true);
        let mut ram = vec![0; 0x3000];
        let mut aram = Aram::new(vec![64; 1024]);
        for (k, v) in [
            (0, 1),
            (2, 4096),
            (4, 1),
            (12, 0xd60),
            (13, 0x8000),
            (40, 0x3f00),
            (43, 0x4000),
            (44, 1),
            (0x80, 8),
            (0x8b, 640),
        ] {
            put(&mut ram[0x100..], k, v)
        }
        let mut reference = ram.clone();
        for i in 0..6 {
            if i == 2 {
                put(&mut ram[0x100..], 43, 0x2000);
                put(&mut reference[0x100..], 43, 0x2000);
            }
            if i == 3 {
                a.cancel_prediction();
                std::sync::Arc::make_mut(&mut aram).fill(32);
            }
            a.mask[0] = if i == 4 { 0 } else { 0x8000 };
            b.mask = a.mask;
            assert_eq!(
                a.finish_block(&mut ram, gamecube(&aram)),
                b.finish_block(&mut reference, gamecube(&aram))
            );
            assert_eq!(ram, reference);
            assert_eq!(
                bincode::serialize(&a).unwrap(),
                bincode::serialize(&b).unwrap()
            );
        }
        assert!(a.peak > 0);
    }
    #[test]
    fn main_memory_pcm_reads_fresh_data_on_wrap_and_stops_at_end() {
        let mut m = Mixer {
            voices: vec![Voice::default()],
            blocks: 3,
            gain: 32767,
            out: [512, 1024],
            ..Default::default()
        };
        let mut ram = vec![0; 2048];
        for (index, word) in [
            (0, 1),
            (2, 4096),
            (4, 1),
            (8, 0xd00),
            (9, 0x4000),
            (0x80, 0x21),
            (0x8a, 96),
            (0x8c, 0x8000),
            (0x8d, 1536),
            (0x3b, 162),
        ] {
            put(&mut ram, index, word);
        }
        let aram = std::sync::Arc::new(vec![0; 2048]);
        for (block, level) in [2000i16, -2000, 4000].into_iter().enumerate() {
            for i in 0..96 {
                put(&mut ram[1536..], i, level as u16);
            }
            m.mask[0] = 0x8000;
            m.finish_block(&mut ram, gamecube(&aram));
            assert_eq!(
                long(&ram, 0x3a),
                162u32.saturating_sub((block as u32 + 1) * 80)
            );
            assert_eq!(sample(&ram, 4), 0);
            assert_eq!(long(&ram, 0x36), [16, 32, 30][block] << 16);
            assert_eq!(long(&ram, 0x38), 0x8000_0600 + [160, 128, 132][block]);
            let output = &ram[512 + 160 * block..];
            if block < 2 {
                let last = sample(output, 79) as i16;
                assert!((last - level / 2).abs() <= 1);
            } else {
                assert_eq!(sample(&ram, 1), 1);
                assert_eq!(sample(output, 20), 0);
            }
            assert_eq!(sample(&ram[1024 + 160 * block..], 79), 0);
        }
    }

    #[test]
    fn refill_consumed_audio_during_ring_playback() {
        let mut table = [0; STRIDE];
        for (i, x) in [
            (0, 1),
            (2, 4096),
            (4, 1),
            (6, 1),
            (8, 0xd00),
            (9, 0x4000),
            (12, 0xd60),
            (13, 0x4000),
            (0x80, 9),
            (0x81, 0xff),
            (0x8b, 160),
            (0x8d, 32),
        ] {
            put(&mut table, i, x);
        }
        let mut v = Voice::default();
        let mut mem = [0u8; 32 + 90];
        for frame in mem[32..].chunks_exact_mut(9) {
            frame[0] = 0x80;
            frame[1..].fill(0x11);
        }
        for i in 0..3 {
            let mut out = [[0; 2]; BLOCK];
            assert!(v.mix(&mut table, &mem, &[0; 32], &mut out));
            assert_eq!(out[79], if i == 2 { [384, 384] } else { [128, 128] });
            assert_eq!(sample(&table, 1), 0);
            let consumed = if i == 1 { 160 } else { 80 };
            assert_eq!(long(&table, 0x38), 32 + consumed / 16 * 9);
            assert_eq!(long(&table, 0x3a), 160 - consumed);
            assert_eq!(sample(&table, 0x32), 0);
            if i == 0 {
                for frame in mem[32..77].chunks_exact_mut(9) {
                    frame[1..].fill(0x33);
                }
            }
        }
    }
    #[test]
    fn afc_ring_uses_updated_predictors_and_counts_partial_frames() {
        let mut table = [0; STRIDE];
        for (i, x) in [
            (0, 1),
            (2, 4096),
            (4, 1),
            (8, 0xd00),
            (9, 0x4000),
            (0x80, 9),
            (0x81, 1),
            (0x8b, 80),
        ] {
            put(&mut table, i, x);
        }
        let mut v = Voice::default();
        let mem = [0u8; 45];
        let mut coeff = [0; 32];
        coeff[0] = 2048;
        let mut out = [[0; 2]; BLOCK];
        assert!(v.mix(&mut table, &mem, &coeff, &mut out));
        put(&mut table, 0x82, 1200);
        put(&mut table, 0x83, 100);
        assert!(v.mix(&mut table, &mem, &coeff, &mut out));
        assert_eq!(out[1], [600, 0]);
        v.pos = 17;
        v.report_position(&mut table, 9, 80);
        assert_eq!(long(&table, 0x38), 18);
        assert_eq!(sample(&table, 0x32), 15);
        assert_eq!(long(&table, 0x3a), 48);
        v.pos = 70;
        v.report_position(&mut table, 16, 80);
        assert_eq!(long(&table, 0x38), 140);
        assert_eq!(long(&table, 0x3a), 10);
    }
    #[test]
    fn front_pair_is_independent_of_effect_sends() {
        let mut table = [0; STRIDE];
        for (k, v) in [
            (0, 1),
            (2, 4096),
            (4, 1),
            (8, 0xd00),
            (9, 0x4000),
            (12, 0xd60),
            (13, 0),
            (16, 0xdc0),
            (17, 0x6000),
            (20, 0xe20),
            (21, 0x2000),
            (0x80, 8),
            (0x8b, 160),
        ] {
            put(&mut table, k, v)
        }
        let mut v = Voice::default();
        for (left, right, expected) in [(0x4000, 0, [8192, 0]), (0, 0x2000, [0, 4096])] {
            put(&mut table, 9, left);
            put(&mut table, 13, right);
            let mut frames = [[0; 2]; BLOCK];
            assert!(v.mix(&mut table, &[64; 160], &[0; 32], &mut frames));
            assert_eq!(frames[BLOCK - 1], expected);
        }
    }
    #[test]
    fn spatial_envelope_and_pcm_end() {
        let mut table = [0; STRIDE];
        for (k, v) in [
            (0, 1),
            (2, 4096),
            (4, 1),
            (12, 0xd60),
            (13, 0x8000),
            (40, 0x3f00),
            (43, 0x4000),
            (44, 1),
            (0x80, 8),
            (0x8b, 80),
        ] {
            put(&mut table, k, v)
        }
        let mut v = Voice::default();
        let mut frames = [[0; 2]; BLOCK];
        assert!(v.mix(&mut table, &[64; 80], &[0; 32], &mut frames));
        assert_eq!(frames[79], [5792, 5792]);
        assert!(v.mix(&mut table, &[64; 80], &[0; 32], &mut frames));
        assert_eq!(sample(&table, 1), 1)
    }
}
