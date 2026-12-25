//! A voice: reading, resampling, filters, volume and its share of the devices.
//!
//! Positions are absolute: the address in units of a sample, nibbles for ADPCM. The
//! functions with "Ex" pass a pointer to samples, and offsets are relative to it. A title
//! with streamed music showed this: it gives the end relative to the block that plays and
//! the loop relative to the next one, and it asks for the position relative to the first.
//!
//! Assumptions:
//! - The end is the last sample that plays, then the loop follows. The loop may be behind
//!   the end. The voice then continues until the end is moved.
//! - A voice of type 1 is a stream. Its loop is the next block of the same sound, so the
//!   history of the decoder continues and only the predictor is loaded. A title passes
//!   undefined numbers as the history of such loops.
//! - Resampler 0 takes the nearest sample, 1 is linear. The others use four samples, which
//!   the size of `lastSample` suggests, with a cubic curve of our own.
//! - The delay of the start counts output samples, at most one frame.
//! - The DSP of the console hides jumps in some way. Here the last value of a voice that
//!   stops or moves fades within a few milliseconds.
use super::*;

/// The largest ratio of the resampler.
pub(super) const FASTEST: u32 = 8 << 16;
/// Samples that the resampler looks back.
const PAST: usize = 4;
const INPUT: usize = PAST + 1 + LONGEST * (FASTEST >> 16) as usize;
/// Factor for each sample of a jump.
const FADE: f32 = 0.96;
/// Silent as a 16-bit number.
const QUIET: f32 = 0.5;
/// -3 dB for channels that two speakers share.
pub(super) const SHARED: f32 = std::f32::consts::FRAC_1_SQRT_2;
const UNIT: f32 = 1. / 32768.;

/// A volume with its change for each sample.
#[derive(Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Gain {
    pub value: i32,
    pub delta: i32,
}
impl Gain {
    pub fn new(word: u32) -> Self {
        Self {
            value: (word >> 16) as i32,
            delta: i32::from(word as i16),
        }
    }
    fn silent(self) -> bool {
        self.value == 0 && self.delta <= 0
    }
    fn at(self, i: usize) -> f32 {
        (self.value + self.delta * i as i32).clamp(0, 65535) as f32 * UNIT
    }
    /// Adds a wave and moves on.
    fn mix(&mut self, wave: &[f32], out: &mut [f32]) {
        if self.silent() {
            return;
        }
        if self.delta == 0 {
            let gain = self.at(0);
            for (out, x) in out.iter_mut().zip(wave) {
                *out += x * gain;
            }
        } else {
            for (i, (out, x)) in out.iter_mut().zip(wave).enumerate() {
                *out += x * self.at(i);
            }
            self.advance(wave.len());
        }
    }
    fn advance(&mut self, n: usize) {
        self.value = (self.value + self.delta * n as i32).clamp(0, 65535);
    }
}

/// Volumes of the buses for each channel of the TV or the GamePad.
pub(super) type Pan = [[Gain; BUSES]; TV];

#[derive(Default, Serialize, Deserialize)]
pub(super) struct Voice {
    pub lpf: [i16; 4],
    pub biquad: [i16; 10],
    pub priority: u32,
    /// Callback for the loss of the voice: address, argument, extended.
    pub lost: (u32, u32, bool),
    pub src_type: u32,
    /// 0 for a sound, 1 for a stream.
    pub kind: u32,
    pub mixer: u32,
    pub decoder: adpcm::Decoder,
    pub pan: [Pan; 2],
    pub volume: Gain,
    pub format: u32,
    pub base: u32,
    /// The next sample to read.
    pub pos: u32,
    pub end: u32,
    pub start: u32,
    pub repeat: bool,
    pub active: bool,
    pub step: u32,
    pub frac: u32,
    pub loops: u32,
    /// Output samples until the start.
    pub delay: u32,
    /// The last samples that were read, the newest at the end.
    pub history: [i16; PAST],
    /// The newest one is in use, at this position.
    held: bool,
    playing: u32,
    /// Behind the end after a loop.
    free: bool,
    /// Moved while it ran.
    moved: bool,
    /// Last output and the rest of a jump.
    last: f32,
    fall: f32,
    /// Share of the GamePad in the output for the TV, and whether it was set.
    alone: f32,
    begun: bool,
}

/// Where the voices go.
pub(super) struct Mix {
    /// Channels of each bus for the TV and the GamePad.
    pub devices: [[Channels; BUSES]; 2],
    /// Stereo sound of voices that only the GamePad plays.
    pub alone: [[f32; LONGEST]; 2],
}

impl Voice {
    pub fn new(priority: u32, lost: (u32, u32, bool)) -> Self {
        Self {
            priority,
            lost,
            step: 1 << 16,
            volume: Gain::new(FULL << 16),
            ..Default::default()
        }
    }
    /// The position of an offset from the address of samples.
    pub fn absolute(&self, samples: u32, offset: u32) -> u32 {
        self.origin(samples).saturating_add_signed(offset as i32)
    }
    pub fn relative(&self, samples: u32, position: u32) -> u32 {
        position.wrapping_sub(self.origin(samples))
    }
    fn origin(&self, samples: u32) -> u32 {
        match self.format {
            0 => samples.wrapping_mul(2),
            10 => samples / 2,
            _ => samples,
        }
    }
    /// Writes `AXVoiceOffsets`.
    pub fn describe(&self, m: &mut Memory, p: u32) {
        m.write(p, 2, self.format);
        m.write(p + 2, 2, self.repeat as u32);
        for (at, position) in [(4, self.start), (8, self.end), (12, self.position())] {
            m.set(p + at, self.relative(self.base, position));
        }
        m.set(p + 16, self.base);
    }
    pub fn valid(&self) -> bool {
        let gains = self.pan.iter().flatten().flatten();
        self.step <= FASTEST
            && self.frac <= 0xffff
            && self.fall.is_finite()
            && self.last.is_finite()
            && gains
                .chain([&self.volume])
                .all(|g| (0..=65535).contains(&g.value) && i16::try_from(g.delta).is_ok())
    }
    /// The position that is heard.
    pub fn position(&self) -> u32 {
        if self.held { self.playing } else { self.pos }
    }
    /// The samples do not continue the last ones.
    pub fn jump(&mut self) {
        self.fall += std::mem::take(&mut self.last);
        self.moved = self.active;
        self.held = false;
        self.free = false;
        self.history = [0; PAST];
    }
    pub fn set_active(&mut self, on: bool) {
        if !on && self.active {
            self.jump();
            self.moved = false;
        }
        self.active = on;
    }
    pub fn audible(&self) -> bool {
        self.active || self.fall != 0.
    }
    /// Adds `n` samples to the mix.
    pub fn render(&mut self, m: &Memory, n: usize, mix: &mut Mix) {
        let mut wave = [0f32; LONGEST];
        let skip = n.min(self.delay as usize);
        let mut len = 0;
        if self.active {
            self.delay -= skip as u32;
            len = self.resample(m, &mut wave[skip..n]);
        }
        let end = skip + len;
        self.filter(&mut wave[skip..end]);
        if self.volume.delta == 0 {
            let volume = self.volume.at(0);
            wave[skip..end].iter_mut().for_each(|x| *x *= volume);
        } else {
            for (i, x) in wave[skip..end].iter_mut().enumerate() {
                *x *= self.volume.at(i);
            }
            self.volume.advance(len);
        }
        if len > 0 {
            if std::mem::take(&mut self.moved) {
                // Continue at the old value and approach the new sound.
                self.fall -= wave[skip];
            }
            self.last = wave[end - 1];
        }
        let rest = if self.active {
            0.
        } else {
            std::mem::take(&mut self.last)
        };
        if self.fall != 0. || rest != 0. {
            for (i, x) in wave[..n].iter_mut().enumerate() {
                if i == end {
                    self.fall += rest;
                }
                *x += self.fall;
                self.fall *= FADE;
            }
            if end == n {
                self.fall += rest;
            }
            if self.fall.abs() < QUIET {
                self.fall = 0.;
            }
        }
        self.share(&wave[..n], mix);
    }
    fn share(&mut self, wave: &[f32], mix: &mut Mix) {
        let n = wave.len();
        // What the TV plays too is not repeated for the GamePad.
        let quiet = self.pan[0].iter().flatten().all(|g| g.silent());
        let target = if quiet { 1. } else { 0. };
        if !self.begun {
            self.begun = true;
            self.alone = target;
        }
        if self.alone != 0. || quiet {
            let slope = (target - self.alone) / n as f32;
            for (ch, buses) in self.pan[1].iter().enumerate().take(PAD) {
                let gain = buses[0];
                if gain.silent() {
                    continue;
                }
                let scale = if ch < 2 { 1. } else { SHARED };
                for (i, (out, x)) in mix.alone[ch % 2].iter_mut().zip(wave).enumerate() {
                    *out += x * gain.at(i) * scale * (self.alone + slope * i as f32);
                }
            }
            self.alone = target;
        }
        for (pan, device) in self.pan.iter_mut().zip(&mut mix.devices) {
            for (ch, buses) in pan.iter_mut().enumerate() {
                for (gain, bus) in buses.iter_mut().zip(device.iter_mut()) {
                    gain.mix(wave, &mut bus[ch]);
                }
            }
        }
    }
    /// Reads and resamples. Returns how many samples there are before the end.
    fn resample(&mut self, m: &Memory, out: &mut [f32]) -> usize {
        let mut input = [0i16; INPUT];
        input[..PAST].copy_from_slice(&self.history);
        // Input 0 of this frame is the newest sample, or the next one without it.
        let first = usize::from(!self.held);
        let zero = PAST - 1 + first;
        let total = self.frac as usize + out.len() * self.step as usize;
        let need = first + (total >> 16);
        let got = self.fetch(m, &mut input[PAST..PAST + need]);
        if self.moved && got > 0 {
            let first = input[PAST];
            input[..PAST].fill(first);
        }
        let mut len = out.len();
        if got < need {
            // Outputs that begin on a sample that is there.
            let samples = (got + 1 - first) << 16;
            let left = samples.saturating_sub(self.frac as usize);
            len = len.min(left.div_ceil(self.step.max(1) as usize));
        }
        let mut at = self.frac;
        let step = self.step;
        let mut next = || {
            let (i, part) = ((at >> 16) as usize, (at & 0xffff) as f32 / 65536.);
            at += step;
            (i, part)
        };
        let x = |i: usize| f32::from(input[i]);
        match self.src_type {
            0 => {
                for out in &mut out[..len] {
                    *out = x(zero + next().0);
                }
            }
            1 => {
                for out in &mut out[..len] {
                    let (i, t) = next();
                    let (a, b) = (x(zero + i - 1), x(zero + i));
                    *out = a + (b - a) * t;
                }
            }
            _ => {
                for out in &mut out[..len] {
                    let (i, t) = next();
                    let s: &[i16; 4] = input[zero + i - 3..=zero + i].try_into().unwrap();
                    let [a, b, c, d] = s.map(f32::from);
                    // Through b and c, with the slopes of their neighbors.
                    let u = 3. * (b - c) + d - a;
                    *out = b + 0.5 * t * (c - a + t * (2. * a - 5. * b + 4. * c - d + t * u));
                }
            }
        }
        if got < need {
            self.held = false;
            self.history = [0; PAST];
            self.frac = 0;
        } else {
            let newest = zero + (total >> 16);
            self.history.copy_from_slice(&input[newest - 3..=newest]);
            self.held = true;
            self.frac = total as u32 & 0xffff;
        }
        len
    }
    /// Reads samples up to the end, or on from the loop. Returns their number.
    fn fetch(&mut self, m: &Memory, out: &mut [i16]) -> usize {
        let mut n = 0;
        while n < out.len() {
            if self.pos <= self.end {
                self.free = false;
            } else if !self.free {
                if !self.repeat {
                    self.active = false;
                    break;
                }
                self.pos = self.start;
                self.loops = self.loops.wrapping_add(1);
                self.free = self.start > self.end;
                if self.format == 0 {
                    self.decoder.restart(self.kind == 1);
                }
            }
            let end = if self.free { u32::MAX } else { self.end };
            let before = self.pos;
            let count = self.read(m, end, &mut out[n..]);
            if count > 0 {
                self.playing = self.pos - 1;
            } else if self.pos == before {
                // Not possible with a valid position. Never hang.
                self.active = false;
                break;
            }
            n += count;
        }
        n
    }
    /// Reads samples without a loop. Memory that does not exist is silent.
    fn read(&mut self, m: &Memory, end: u32, out: &mut [i16]) -> usize {
        if self.format == 0 {
            return self.decoder.fill(m, &mut self.pos, end, out);
        }
        let left = (end - self.pos).saturating_add(1) as usize;
        let n = out.len().min(left);
        let out = &mut out[..n];
        let pos = self.pos;
        if self.format == 10 {
            match pos.checked_mul(2).map(|p| m.view(p, 2 * n)) {
                Some(Ok(data)) => {
                    for (out, d) in out.iter_mut().zip(data.chunks_exact(2)) {
                        *out = i16::from_be_bytes([d[0], d[1]]);
                    }
                }
                _ => out.fill(0),
            }
        } else {
            match m.view(pos, n) {
                Ok(data) => {
                    for (out, d) in out.iter_mut().zip(data) {
                        *out = i16::from(*d as i8) << 8;
                    }
                }
                Err(_) => out.fill(0),
            }
        }
        self.pos = pos.saturating_add(n as u32);
        n
    }
    /// The low pass, y = a * x + b * y1 in Q15, and then the biquad in Q14. Both work at the
    /// rate of the mixer.
    fn filter(&mut self, wave: &mut [f32]) {
        if self.lpf[0] == 0 && self.biquad[0] == 0 {
            return;
        }
        let limit = |v: i64| v.clamp(-32768, 32767) as i16;
        let mul = |a: i16, b: i16| i64::from(a) * i64::from(b);
        for out in wave {
            // The conversion saturates.
            let mut x = out.round() as i16;
            let [on, y, a, b] = self.lpf;
            if on != 0 {
                x = limit((mul(a, x) + mul(b, y)) >> 15);
                self.lpf[1] = x;
            }
            let [on, x1, x2, y1, y2, b0, b1, b2, a1, a2] = self.biquad;
            if on != 0 {
                let sum = mul(b0, x) + mul(b1, x1) + mul(b2, x2) + mul(a1, y1) + mul(a2, y2);
                let y = limit(sum >> 14);
                self.biquad[1..5].copy_from_slice(&[x, x1, y, y1]);
                x = y;
            }
            *out = f32::from(x);
        }
    }
}
