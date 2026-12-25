//! The sound mixer of the console, with the calls of its library.
//!
//! References: interfaces and structures of WUT sndcore2 (voice.h, core.h, device.h and
//! result.h), and the driver for sound of the SDL port of devkitPro for frames of 3 ms, for
//! an end that is played and for 0x8000 as the normal volume. The mixer is our own.
//!
//! A frame of 3 ms has 96 or 144 samples for each voice. It is mixed for six channels of
//! the TV and four of the GamePad, each on a main and three auxiliary buses. The output is
//! stereo at 48 kHz. The sound of the GamePad is also available alone.
//!
//! Measured with two titles, from the arguments of their calls:
//! - AXInit without parameters mixes 96 samples in a frame, as the slopes of volumes show.
//! - A mix has four buses for each channel, six channels for the TV and four for the
//!   GamePad. Stereo pairs of voices use channel 0 for left and 1 for right.
//! - Final mix callbacks read an array of channel pointers and the numbers of channels and
//!   samples. Titles that work on 96 samples select the late resampler first.
//!
//! Assumptions:
//! - The other channels are left and right surround, center, LFE. LFE is not in the stereo
//!   output, center and surround are at -3 dB.
//! - AXVoiceBegin and AXVoiceEnd return how often the voice is still begun. A title starts
//!   a voice only if the first one does not return 0.
//! - A new voice is silent until it gets a mix. MIXAssignChannel gives it one.
//! - Callbacks for the auxiliary buses get the channel pointers, their data and the numbers
//!   of channels and samples. Callbacks run between two frames, so what they return is
//!   heard one frame later.
//! - One host output is enough: it plays the TV and in addition voices that only the
//!   GamePad plays, without the effects of the GamePad. A voice on both is not doubled.
//! - The filter from 32 to 48 kHz is a short windowed sine of our own.
//! - Remote speakers, compressors and virtual surround are not processed.
use super::*;

mod voice;
use voice::{FASTEST, Gain, Mix, SHARED, Voice};

const TV: usize = 6;
/// Channels of the GamePad.
const PAD: usize = 4;
const BUSES: usize = 4;
/// The most devices of one kind.
const IDS: u32 = 4;
const LONGEST: usize = 144;
/// Memory for the data of callbacks.
const SCRATCH: u32 = 0x0124_0000;
const VOICES: u32 = 0x0120_0000;
const VOICE_COUNT: u32 = 96;
/// The normal volume.
const FULL: u32 = 0x8000;
/// Results: no such device, the voice is running, the delay is too long.
const NO_DEVICE: u32 = -1i32 as u32;
const RUNNING: u32 = -18i32 as u32;
const TOO_LONG: u32 = -19i32 as u32;
type Channels = [[f32; LONGEST]; TV];

/// Taps for a third of a sample behind the sixth one, for 32 to 48 kHz. The gain is -1.4 dB
/// at 14 kHz, and images are below -40 dB from 20 kHz.
const TAPS: usize = 12;
const THIRD: [f32; TAPS] = [
    -0.0053384,
    0.01665796,
    -0.03937366,
    0.083379,
    -0.18515855,
    0.82230777,
    0.40271035,
    -0.13896798,
    0.06520666,
    -0.0301124,
    0.01190419,
    -0.00321495,
];

/// The TV or the GamePad.
#[derive(Serialize, Deserialize)]
struct Device {
    volume: u32,
    linear: bool,
    /// The final mix callback comes before the resampler.
    late: bool,
    /// Data on its way through callbacks, for each bus and for the final mix.
    returned: [bool; BUSES + 1],
    /// Last samples in front of the resampler.
    past: [[f32; TAPS]; TV],
}
impl Default for Device {
    fn default() -> Self {
        Self {
            volume: FULL,
            linear: false,
            late: false,
            returned: Default::default(),
            past: Default::default(),
        }
    }
}

#[derive(Default, Serialize, Deserialize)]
pub(super) struct Audio {
    channels: BTreeMap<u32, i32>,
    final_mix: BTreeMap<u32, u32>,
    aux: BTreeMap<(u32, u32, u32), (u32, u32)>,
    aux_volume: BTreeMap<(u32, u32, u32), u32>,
    volume: Option<u32>,
    init: bool,
    slow: bool,
    devices: [Device; 2],
    /// Last samples of the voices that only the GamePad plays.
    alone: [[f32; TAPS]; 2],
    /// Core that runs the callbacks.
    pub core: usize,
    frame_callback: u32,
    app_callbacks: Vec<u32>,
    protected: u32,
    /// How often AXVoiceBegin was called for a voice without its end.
    begun: BTreeMap<u32, u32>,
    voices: BTreeMap<u32, Voice>,
    /// Voices that were given back, until their last value has faded.
    fading: Vec<Voice>,
    /// A callback for the running thread.
    pub call: Option<(u32, [u32; 3])>,
    pub samples: Vec<i16>,
    /// The sound of the GamePad alone.
    #[serde(skip)]
    pub gamepad: Vec<i16>,
}
impl Audio {
    fn frame(&self) -> usize {
        if self.slow { 96 } else { LONGEST }
    }
    /// Samples for each second on the buses.
    pub fn rate(&self) -> u32 {
        if self.slow { 32000 } else { 48000 }
    }
    /// Whether a loaded state keeps the limits that the mixer relies on.
    pub fn valid(&self) -> bool {
        self.core < kernel::CORES && self.voices.values().chain(&self.fading).all(Voice::valid)
    }
    pub fn protected(&self) -> bool {
        self.protected != 0
    }
    fn final_mix(&self, device: u32) -> Option<u32> {
        self.final_mix.get(&device).copied().filter(|f| *f != 0)
    }
    /// The callback of an auxiliary bus and its data. The bus 0 is the main one.
    fn effect(&self, device: u32, bus: u32) -> Option<(u32, u32)> {
        self.aux
            .get(&(device, 0, bus - 1))
            .copied()
            .filter(|(f, _)| *f != 0)
    }
    /// Functions to call after each frame with their arguments.
    pub(super) fn callbacks(&self) -> Vec<(u32, [u32; 3])> {
        let mut list = Vec::new();
        if !self.init {
            return list;
        }
        for device in 0..2 {
            for bus in 1..BUSES as u32 {
                if let Some((f, user)) = self.effect(device, bus) {
                    let at = pointers(device, bus);
                    list.push((f, [at, user, at + 0x20]));
                }
            }
        }
        for device in 0..2 {
            if let Some(f) = self.final_mix(device) {
                list.push((f, [pointers(device, BUSES as u32) + 0x20, 0, 0]));
            }
        }
        list.extend(
            std::iter::once(self.frame_callback)
                .chain(self.app_callbacks.iter().copied())
                .filter(|f| *f != 0)
                .map(|f| (f, [0; 3])),
        );
        list
    }
    pub fn call(
        &mut self,
        name: &str,
        args @ [a, b, c, d, e, _, _, _]: [u32; 8],
        m: &mut Memory,
        cpu: &Cpu,
        core: usize,
    ) -> Result<u32, String> {
        match name {
            "MIXInit" => {
                self.channels.clear();
                return Ok(0);
            }
            "MIXAssignChannel" => {
                self.channels.insert(a, 0);
                if let Some(v) = self.voices.get_mut(&a) {
                    for channel in 0..2 {
                        v.pan[0][channel][0] = Gain::new(FULL << 16);
                    }
                }
                return Ok(0);
            }
            "MIXReleaseChannel" => {
                self.channels.remove(&a);
                return Ok(0);
            }
            "MIXInitInputControl" | "MIXSetInput" => {
                self.channels.insert(a, b as i16 as i32);
                return Ok(0);
            }
            "MIXUpdateSettings" => {
                for (id, db) in &self.channels {
                    if let Some(v) = self.voices.get_mut(id) {
                        let volume = 32768. * 10f32.powf(*db as f32 / 200.);
                        v.volume = Gain {
                            value: volume.round().clamp(0., 65535.) as i32,
                            delta: 0,
                        };
                    }
                }
                return Ok(0);
            }
            // The arguments are not documented.
            "MIXSetSoundMode"
            | "MIXSetDeviceSoundMode"
            | "MIXInitDeviceControl"
            | "MIXSetDeviceFader"
            | "MIXSetDeviceAux" => return Ok(0),
            "AXInit" | "AXInitWithParams" | "AXQuit" => {
                *self = Self {
                    init: name != "AXQuit",
                    slow: name != "AXInitWithParams" || m.word(a) != 1,
                    core,
                    channels: std::mem::take(&mut self.channels),
                    samples: std::mem::take(&mut self.samples),
                    gamepad: std::mem::take(&mut self.gamepad),
                    ..Self::default()
                };
                return Ok(0);
            }
            "AXIsInit" => return Ok(self.init as u32),
            "AXRegisterFrameCallback" | "AXRegisterCallback" => {
                return Ok(std::mem::replace(&mut self.frame_callback, a));
            }
            "AXRegisterAppFrameCallback" => {
                if a != 0 && !self.app_callbacks.contains(&a) {
                    self.app_callbacks.push(a)
                }
                return Ok(0);
            }
            "AXDeregisterAppFrameCallback" => {
                self.app_callbacks.retain(|p| *p != a);
                return Ok(0);
            }
            "AXUserBegin" => {
                self.protected = self.protected.saturating_add(1);
                return Ok(0);
            }
            "AXUserEnd" => {
                self.protected = self.protected.saturating_sub(1);
                return Ok(0);
            }
            "AXVoiceBegin" => {
                if !self.voices.contains_key(&a) {
                    return Ok(0);
                }
                let depth = self.begun.entry(a).or_default();
                *depth = depth.saturating_add(1);
                return Ok(*depth);
            }
            "AXVoiceEnd" => {
                let depth = self.begun.remove(&a).unwrap_or(0).saturating_sub(1);
                if depth > 0 {
                    self.begun.insert(a, depth);
                }
                return Ok(depth);
            }
            "AXVoiceIsProtected" => return Ok(self.begun.contains_key(&a) as u32),
            "AXGetMaxVoices" => return Ok(VOICE_COUNT),
            "AXUserIsProtected" => return Ok((self.protected > 0) as u32),
            "AXGetInputSamplesPerSec" => return Ok(self.rate()),
            "AXGetInputSamplesPerFrame" => return Ok(self.frame() as u32),
            "AXGetDeviceMode" => {
                if b != 0 {
                    m.set(b, 1)
                }
                return Ok(0);
            }
            "AXGetDeviceFinalMixCallback" => {
                m.set(b, self.final_mix.get(&a).copied().unwrap_or(0));
                return Ok(0);
            }
            "AXRegisterDeviceFinalMixCallback" => {
                if a > 2 {
                    return Ok(NO_DEVICE);
                }
                self.final_mix.insert(a, b);
                return Ok(0);
            }
            "AXGetAuxCallback" => {
                let (ptr, data) = self.aux.get(&(a, b, c)).copied().unwrap_or_default();
                if d != 0 {
                    m.set(d, ptr)
                }
                if e != 0 {
                    m.set(e, data)
                }
                return Ok(0);
            }
            "AXRegisterAuxCallback" => {
                if a > 2 {
                    return Ok(NO_DEVICE);
                }
                if b < IDS && c < BUSES as u32 - 1 {
                    self.aux.insert((a, b, c), (d, e));
                }
                return Ok(0);
            }
            "AXSetDeviceUpsampleStage" | "AXSetDeviceLinearUpsampler" | "AXSetDeviceVolume" => {
                if a > 2 {
                    return Ok(NO_DEVICE);
                }
                // There is only one GamePad.
                if let Some(device) = self.devices.get_mut(a as usize) {
                    match name {
                        "AXSetDeviceUpsampleStage" => device.late = b != 0,
                        "AXSetDeviceLinearUpsampler" if b == 0 => device.linear = c != 0,
                        "AXSetDeviceVolume" if b == 0 => device.volume = c & 0xffff,
                        _ => {}
                    }
                }
                return Ok(0);
            }
            "AXGetDeviceUpsampleStage" => {
                let late = self.devices.get(a as usize).is_some_and(|d| d.late);
                m.set(b, late as u32);
                return Ok(0);
            }
            "AXSetMasterDRCVolume" => {
                self.devices[1].volume = a & 0xffff;
                return Ok(0);
            }
            "AXGetMasterDRCVolume" => return Ok(self.devices[1].volume),
            "AXSetPpcLoadLimit"
            | "AXInitProfile"
            | "AXGetSwapProfile"
            | "AXSetMaxVoices"
            | "AXSetMode"
            | "AXSetDefaultMixerSelect"
            | "AXSetDeviceCompressor"
            | "AXStartTransitionAudio"
            | "AXSetUpTransitionAudio"
            | "AXRmtGetSamplesLeft" => return Ok(0),
            "AXSetMasterVolume" => {
                self.volume = Some(a & 0xffff);
                return Ok(0);
            }
            "AXSetAuxReturnVolume" => {
                if a > 2 {
                    return Ok(NO_DEVICE);
                }
                if b < IDS && c < BUSES as u32 - 1 {
                    self.aux_volume.insert((a, b, c), d & 0xffff);
                }
                return Ok(0);
            }
            "AXGetAuxReturnVolume" => {
                let volume = self.aux_volume.get(&(a, b, c)).copied().unwrap_or(FULL);
                m.write(d, 2, volume);
                return Ok(0);
            }
            "AXCheckVoiceOffsets" => {
                let end = m.word(a.wrapping_add(8));
                let start = m.word(a.wrapping_add(4));
                let at = m.word(a.wrapping_add(12));
                return Ok((at <= end && start <= end) as u32);
            }
            "AXComputeLpfCoefs" => {
                // The coefficients of a one pole low pass.
                let rate = f64::from(self.rate());
                let x = (-std::f64::consts::TAU * f64::from(a.min(24000)) / rate).exp();
                let pole = (x * 32768.).round().min(32767.) as u32;
                m.write(b, 2, 32768 - pole.max(1));
                m.write(c, 2, pole);
                return Ok(0);
            }
            // Virtual surround and remote speakers do not feed the stereo output.
            "AXSetDRCVSMode"
            | "AXSetDRCVSDownmixBalance"
            | "AXSetDRCVSLC"
            | "AXSetDRCVSOutputGain"
            | "AXSetDRCVSSpeakerPosition"
            | "AXSetDRCVSSurroundDepth"
            | "AXSetDRCVSSurroundLevelGain"
            | "AXSetDRCVSLimiter"
            | "AXSetDRCVSLimiterThreshold"
            | "AXRmtAdvancePtr"
            | "AXRmtGetSamples" => return Ok(0),
            "AXAcquireVoice" | "AXAcquireVoiceEx" => {
                let free = (0..VOICE_COUNT)
                    .map(|i| VOICES + i * 0x400)
                    .find(|p| !self.voices.contains_key(p));
                let p = match free {
                    Some(p) => p,
                    None => {
                        // Take the voice of the lowest priority below the new one.
                        let Some((&p, old)) = self
                            .voices
                            .iter()
                            .filter(|(_, v)| v.priority < a)
                            .min_by_key(|(_, v)| v.priority)
                        else {
                            return Ok(0);
                        };
                        if old.lost.0 != 0 {
                            let (f, user, extended) = old.lost;
                            self.call = Some((f, if extended { [p, user, 0] } else { [p, 0, 0] }));
                        }
                        self.release(p);
                        p
                    }
                };
                m.fill(p, 0x58, 0)?;
                m.set(p, (p - VOICES) / 0x400);
                m.set(p + 0x1c, a);
                m.set(p + 0x20, if name.ends_with("Ex") { 0 } else { b });
                m.set(p + 0x24, c);
                m.set(p + 0x48, if name.ends_with("Ex") { b } else { 0 });
                m.set(p + 8, FULL);
                let voice = Voice::new(a, (b, c, name.ends_with("Ex")));
                self.voices.insert(p, voice);
                return Ok(p);
            }
            "AXFreeVoice" => {
                if self.release(a) {
                    m.set(a + 4, 0);
                }
                return Ok(0);
            }
            _ => {}
        }
        let frame = self.frame() as u32;
        let v = self
            .voices
            .get_mut(&a)
            .ok_or("Unsupported AX command or invalid voice")?;
        match name {
            "AXSetVoiceOffsets" => {
                if !Memory::range(b, 20) {
                    return Err("bad audio descriptor".into());
                }
                let format = m.read(b, 2);
                if !matches!(format, 0 | 10 | 25) {
                    return Err(format!("Unsupported AX sample format {format}"));
                }
                v.jump();
                v.format = format;
                v.repeat = m.read(b + 2, 2) != 0;
                v.base = m.word(b + 16);
                [v.start, v.end, v.pos] = [4, 8, 12].map(|at| v.absolute(v.base, m.word(b + at)));
                v.frac = 0;
            }
            "AXSetVoiceVe" => {
                v.volume = Gain::new(m.word(b));
                m.set(a + 8, v.volume.value as u32);
            }
            "AXSetVoiceDeviceMix" => {
                let channels = match b {
                    0 => TV,
                    1 => PAD,
                    2 => return Ok(0),
                    _ => return Ok(NO_DEVICE),
                };
                if !Memory::range(d, channels * BUSES * 4) {
                    return Err("invalid mix data".into());
                }
                // There is only one TV and one GamePad.
                if c == 0 {
                    let gains = v.pan[b as usize][..channels].iter_mut().flatten();
                    for (i, gain) in gains.enumerate() {
                        *gain = Gain::new(m.word(d + 4 * i as u32));
                    }
                }
            }
            "AXSetVoiceVeDelta" => v.volume.delta = i32::from(b as i16),
            "AXSetVoiceCurrentOffset" => {
                v.jump();
                v.pos = v.absolute(v.base, b);
            }
            "AXSetVoiceEndOffset" => v.end = v.absolute(v.base, b),
            "AXSetVoiceLoopOffset" => v.start = v.absolute(v.base, b),
            "AXSetVoiceInitialTimeDelay" => {
                let delay = b & 0xffff;
                if v.active {
                    return Ok(RUNNING);
                }
                if delay > frame {
                    return Ok(TOO_LONG);
                }
                v.delay = delay;
            }
            "AXSetVoicePriority" => v.priority = b,
            "AXSetVoiceSrcType" => v.src_type = b,
            "AXSetVoiceMixerSelect" => v.mixer = b,
            "AXGetVoiceMixerSelect" => return Ok(v.mixer),
            "AXSetVoiceType" => v.kind = b,
            "AXSetVoiceRmtOn" | "AXSetVoiceRmtIIR" | "AXSetVoiceRmtIIRCoefs" => {}
            "AXSetVoiceSamplesAddr" => {
                v.jump();
                let old = v.base;
                v.base = b;
                [v.start, v.end, v.pos] =
                    [v.start, v.end, v.pos].map(|at| v.absolute(b, v.relative(old, at)));
            }
            "AXSetVoiceLpf" | "AXSetVoiceBiquad" => {
                let values: &mut [i16] = if name == "AXSetVoiceLpf" {
                    &mut v.lpf
                } else {
                    &mut v.biquad
                };
                if !Memory::range(b, 2 * values.len()) {
                    return Err("invalid voice filter".into());
                }
                for (i, w) in values.iter_mut().enumerate() {
                    *w = m.read(b + 2 * i as u32, 2) as i16
                }
            }
            "AXSetVoiceLpfCoefs" => v.lpf[2..].copy_from_slice(&[b as i16, c as i16]),
            "AXSetVoiceBiquadCoefs" => v.biquad[5..].copy_from_slice(&[
                b as i16,
                c as i16,
                d as i16,
                e as i16,
                args[5] as i16,
            ]),
            "AXSetVoiceAdpcm" => {
                v.decoder.configure(m, b)?;
            }
            "AXSetVoiceAdpcmLoop" => v.decoder.set_loop(m, b)?,
            "AXSetVoiceSrc" => {
                v.step = m.word(b).min(FASTEST);
                // The resampler of a running voice goes on, or it would click.
                if !v.active {
                    v.frac = m.read(b.wrapping_add(4), 2);
                }
            }
            "AXSetVoiceEndOffsetEx" => {
                v.end = v.absolute(c, b);
            }
            "AXSetVoiceLoopOffsetEx" => {
                v.start = v.absolute(c, b);
            }
            "AXIsVoiceRunning" => return Ok(v.active as u32),
            "AXSetVoiceSrcRatio" => {
                let ratio = f64::from_bits(cpu.fpr[1][0]) * 65536.;
                if ratio < 0. {
                    return Ok(-1i32 as u32);
                }
                if ratio > f64::from(FASTEST) {
                    return Ok(-2i32 as u32);
                }
                v.step = ratio as u32
            }
            "AXSetVoiceLoop" => v.repeat = b != 0,
            "AXSetVoiceState" => {
                v.set_active(b != 0);
                m.set(a + 4, b);
            }
            "AXGetVoiceLoopCount" => return Ok(v.loops),
            "AXGetVoiceCurrentOffsetEx" => {
                return Ok(v.relative(b, v.position()));
            }
            "AXGetVoiceOffsets" => {
                if !Memory::range(b, 20) {
                    return Err("bad audio descriptor".into());
                }
                v.describe(m, b);
            }
            _ => return Err("AX operation not implemented".into()),
        }
        if name.contains("Offset") || matches!(name, "AXSetVoiceLoop" | "AXSetVoiceSamplesAddr") {
            // The structure of the voice shows them too.
            v.describe(m, a + OFFSETS);
        }
        Ok(0)
    }
    /// Takes a voice out of the list. Its sound fades.
    fn release(&mut self, address: u32) -> bool {
        self.begun.remove(&address);
        let Some(mut voice) = self.voices.remove(&address) else {
            return false;
        };
        voice.set_active(false);
        if voice.audible() {
            self.fading.push(voice);
        }
        true
    }
    /// Renders one frame. Voices that were set up by callbacks after the last frame
    /// begin here.
    pub fn render(&mut self, m: &mut Memory) -> Result<(), String> {
        if !self.init && self.voices.is_empty() {
            return Ok(());
        }
        let n = self.frame();
        let mut mix = Box::new(Mix {
            devices: [[[[0.; LONGEST]; TV]; BUSES]; 2],
            alone: [[0.; LONGEST]; 2],
        });
        for (&p, v) in self.voices.iter_mut().filter(|(_, v)| v.audible()) {
            v.render(m, n, &mut mix);
            m.set(p + 4, v.active as u32);
            m.set(p + 8, v.volume.value as u32);
            m.set(p + OFFSETS + 12, v.relative(v.base, v.position()));
        }
        for v in &mut self.fading {
            v.render(m, n, &mut mix);
        }
        self.fading.retain(Voice::audible);
        let master = self.volume.unwrap_or(FULL) as f32 / FULL as f32;
        let mut output = [[[0f32; LONGEST]; 2]; 2];
        for (d, stereo) in output.iter_mut().enumerate() {
            let main = self.finish(m, d, n, &mix.devices[d])?;
            let gain = master * self.devices[d].volume as f32 / FULL as f32;
            for (side, out) in stereo.iter_mut().enumerate() {
                for (i, out) in out.iter_mut().enumerate() {
                    let rest = main[2 + side][i] + if d == 0 { main[4][i] } else { 0. };
                    *out = (main[side][i] + rest * SHARED) * gain;
                }
            }
        }
        // The output for the TV also has what is only on the GamePad.
        let device = &self.devices[1];
        let gain = master * device.volume as f32 / FULL as f32;
        for (side, data) in mix.alone.iter_mut().enumerate() {
            if self.slow {
                upsample(data, &mut self.alone[side], device.linear);
            }
            for (out, x) in output[0][side].iter_mut().zip(data) {
                *out += *x * gain;
            }
        }
        let [tv, pad] = &output;
        for (samples, [left, right]) in [(&mut self.samples, tv), (&mut self.gamepad, pad)] {
            if samples.len() > 48000 {
                // The host does not take any sound.
                samples.clear();
            }
            for (l, r) in left.iter().zip(right) {
                // The conversion saturates.
                samples.extend([l.round() as i16, r.round() as i16]);
            }
        }
        Ok(())
    }
    /// The effects and callbacks of a device. Returns its channels at 48 kHz.
    fn finish(
        &mut self,
        m: &mut Memory,
        d: usize,
        n: usize,
        mix: &[Channels; BUSES],
    ) -> Result<Channels, String> {
        let channels = [TV, PAD][d];
        let id = d as u32;
        let mut main = mix[0];
        for bus in 1..BUSES {
            // Nothing returns from a bus without an effect.
            let used = self.effect(id, bus as u32).is_some();
            let ready = std::mem::replace(&mut self.devices[d].returned[bus], used);
            if !used {
                continue;
            }
            let at = pointers(id, bus as u32);
            let mut wet = mix[bus];
            exchange(m, at, n, &mut wet[..channels], ready)?;
            let key = (id, 0, bus as u32 - 1);
            let gain = self.aux_volume.get(&key).copied().unwrap_or(FULL) as f32 / FULL as f32;
            for (out, wet) in main.iter_mut().flatten().zip(wet.iter().flatten()) {
                *out += wet * gain;
            }
        }
        let callback = self.final_mix(id).is_some();
        let device = &mut self.devices[d];
        let ready = std::mem::replace(&mut device.returned[BUSES], callback);
        let mut resample = |main: &mut Channels| {
            if n < LONGEST {
                for (data, past) in main.iter_mut().zip(&mut device.past).take(channels) {
                    upsample(data, past, device.linear);
                }
            }
        };
        let late = device.late;
        if !late {
            resample(&mut main);
        }
        if callback {
            let n = if late { n } else { LONGEST };
            let list = pointers(id, BUSES as u32);
            exchange(m, list, n, &mut main[..channels], ready)?;
            let at = list + 0x20;
            m.set(at, list);
            m.write(at + 4, 2, channels as u32);
            m.write(at + 6, 2, n as u32);
            m.write(at + 8, 2, 1);
            m.write(at + 10, 2, channels as u32);
        }
        if late {
            resample(&mut main);
        }
        Ok(main)
    }
}
/// Position of the offsets in the structure of a voice.
const OFFSETS: u32 = 0x34;
/// Address of the channel pointers of a bus. Its samples follow.
fn pointers(device: u32, bus: u32) -> u32 {
    SCRATCH + device * 0x8000 + bus * 0x1000
}
/// Hands samples to a callback and takes what it left from the frame before.
fn exchange(
    m: &mut Memory,
    list: u32,
    n: usize,
    channels: &mut [[f32; LONGEST]],
    ready: bool,
) -> Result<(), String> {
    for (ch, samples) in channels.iter_mut().enumerate() {
        let p = list + 0x40 + (ch * LONGEST * 4) as u32;
        let data = m.view_mut(p, n * 4)?;
        for (bytes, sample) in data.chunks_exact_mut(4).zip(samples) {
            let old = i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            bytes.copy_from_slice(&(sample.round() as i32).to_be_bytes());
            *sample = if ready { old as f32 } else { 0. };
        }
        m.set(list + ch as u32 * 4, p);
    }
    m.set(list + 0x20, channels.len() as u32);
    m.set(list + 0x24, n as u32);
    Ok(())
}
/// Makes 144 samples of the 96 at the start of `data`, with a delay of six.
fn upsample(data: &mut [f32; LONGEST], past: &mut [f32; TAPS], linear: bool) {
    let mut input = [0f32; TAPS + 96];
    input[..TAPS].copy_from_slice(past);
    input[TAPS..].copy_from_slice(&data[..96]);
    past.copy_from_slice(&input[96..]);
    // Two samples become three: at 0, 2/3 and 4/3.
    for (out, input) in data
        .chunks_exact_mut(3)
        .zip(input[1..].windows(TAPS + 1).step_by(2))
    {
        let [a, b, c] = [input[5], input[6], input[7]];
        out[0] = a;
        if linear {
            out[1] = a + (b - a) * (2. / 3.);
            out[2] = b + (c - b) * (1. / 3.);
        } else {
            let taps = THIRD.iter();
            out[1] = input[..TAPS]
                .iter()
                .zip(taps.clone().rev())
                .map(|(x, t)| x * t)
                .sum();
            out[2] = input[1..].iter().zip(taps).map(|(x, t)| x * t).sum();
        }
    }
}

#[cfg(test)]
mod tests;
