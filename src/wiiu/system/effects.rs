//! Sound effects and the parts of the sound libraries without voices.
//!
//! References: WUT sndcore2 (device.h), and for the filters M. R. Schroeder, "Natural
//! sounding artificial reverberation" (1962) and J. Dattorro, "Effect design" (1997).
//! The DSP code is our own.
//!
//! Assumptions:
//! - An effect of the kind "MultiCh" gets the arguments of a callback for an auxiliary bus:
//!   the array of channel pointers, the effect and the numbers of channels and samples. The
//!   others have no third argument, as one title shows that leaves an old pointer in its
//!   register: they work on left, right and surround, those for "Dpl2" on two surrounds,
//!   and on the samples of one frame. The input is replaced by the effect alone, because
//!   the dry sound is on the main bus.
//! - No public document describes the parameters in the effect structures. All presets are
//!   therefore fixed: a room of 1.5 seconds, a slow chorus, one echo of 250 ms. One title
//!   shows where its settings are: numbers from offset 0x110 for the reverb "HiExp" and from
//!   0x38 for the delay "Exp". What each of them means is open, so they are not used.
//! - Effects run at the rate of the buses, 32 or 48 kHz.
//! - The history is kept outside of guest memory, so the memory hooks are never called and
//!   the sizes for work memory are nominal.
use super::*;

/// Default functions of the hooks: allocation and release in the default heap.
const HOOKS: [u32; 2] = [TRAPS + 40, TRAPS + 44];
const WORK: u32 = 0x1000;
const CHANNELS: usize = 6;
const RATE: usize = 48000;

#[derive(Default, Serialize, Deserialize)]
pub(super) struct Effects {
    list: BTreeMap<u32, Effect>,
    hooks: Option<[u32; 2]>,
    volume: Option<u32>,
    modes: BTreeMap<u32, u32>,
}
#[derive(Serialize, Deserialize)]
struct Effect {
    kind: Kind,
    /// Samples for each second, in parts of `RATE`.
    speed: f32,
    channels: Vec<Channel>,
}
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Reverb,
    Chorus,
    Delay,
}
#[derive(Serialize, Deserialize, Default)]
struct Channel {
    lines: Vec<Line>,
    /// Low pass in the feedback of each line.
    damp: Vec<f32>,
    phase: u32,
}
#[derive(Serialize, Deserialize)]
struct Line {
    data: Vec<f32>,
    at: usize,
}
impl Line {
    fn new(len: usize) -> Self {
        Self {
            data: vec![0.; len.max(1)],
            at: 0,
        }
    }
    fn oldest(&self) -> f32 {
        self.data[self.at]
    }
    fn push(&mut self, v: f32) {
        // Tiny values are slow on some processors.
        self.data[self.at] = if v.abs() < 1e-3 { 0. } else { v };
        self.at += 1;
        if self.at == self.data.len() {
            self.at = 0;
        }
    }
    /// The value `back` samples ago, with linear interpolation. 1 is the newest.
    fn tap(&self, back: f32) -> f32 {
        let len = self.data.len();
        let whole = back as usize;
        let part = back - whole as f32;
        let get = |n: usize| self.data[(self.at + len - n.min(len - 1).max(1)) % len];
        get(whole) * (1. - part) + get(whole + 1) * part
    }
}

const COMBS: [usize; 4] = [1427, 1637, 1811, 1997];
const ALLPASS: [usize; 2] = [241, 83];
/// Gain of the feedback for a decay by 60 dB in 1.5 seconds: 0.001^(length / time).
const FEEDBACK: [f32; 4] = [0.8721, 0.8547, 0.8405, 0.8256];
const DAMPING: f32 = 0.3;
const REVERB_GAIN: f32 = 0.25;
const ECHO: usize = RATE / 4;
const ECHO_FEEDBACK: f32 = 0.4;
/// Center and depth of the chorus delay in samples, and turns per sample of 2^32.
const CHORUS: (f32, f32) = (720., 144.);
const CHORUS_STEP: u32 = 44739;

impl Channel {
    fn new(kind: Kind, speed: f32, index: usize) -> Self {
        let lengths: Vec<usize> = match kind {
            // The channels differ a little so that the room gets wide.
            Kind::Reverb => COMBS
                .iter()
                .chain(&ALLPASS)
                .map(|n| n + index * 23)
                .collect(),
            Kind::Chorus => vec![1024],
            Kind::Delay => vec![ECHO],
        };
        Self {
            damp: vec![0.; lengths.len()],
            lines: lengths
                .into_iter()
                .map(|n| Line::new((n as f32 * speed).round() as usize))
                .collect(),
            phase: (index as u32) << 30,
        }
    }
    fn next(&mut self, kind: Kind, speed: f32, input: f32) -> f32 {
        match kind {
            Kind::Reverb => {
                let mut sum = 0.;
                let (combs, passes) = self.lines.split_at_mut(COMBS.len());
                for ((line, damp), gain) in combs.iter_mut().zip(&mut self.damp).zip(FEEDBACK) {
                    let old = line.oldest();
                    *damp = old * (1. - DAMPING) + *damp * DAMPING;
                    if damp.abs() < 1e-3 {
                        *damp = 0.;
                    }
                    line.push(input + *damp * gain);
                    sum += old;
                }
                let mut v = sum * REVERB_GAIN;
                for line in passes {
                    let old = line.oldest();
                    let inner = v + old * 0.5;
                    line.push(inner);
                    v = old - inner * 0.5;
                }
                v
            }
            Kind::Chorus => {
                let step = (CHORUS_STEP as f32 / speed) as u32;
                self.phase = self.phase.wrapping_add(step);
                // A triangle from -1 to 1.
                let wave = (self.phase as i32 as f32 / 2f32.powi(31)).abs() * 2. - 1.;
                let line = &mut self.lines[0];
                line.push(input);
                line.tap((CHORUS.0 + CHORUS.1 * wave) * speed)
            }
            Kind::Delay => {
                let line = &mut self.lines[0];
                let old = line.oldest();
                line.push(input + old * ECHO_FEEDBACK);
                old
            }
        }
    }
}
impl Effects {
    /// Whether a loaded state has the lines that the effects use.
    pub(super) fn valid(&self) -> bool {
        self.list.values().all(|effect| {
            effect.channels.iter().enumerate().all(|(i, channel)| {
                let new = Channel::new(effect.kind, effect.speed.clamp(0., 1.), i);
                channel.damp.len() == new.damp.len()
                    && channel.lines.len() == new.lines.len()
                    && channel.lines.iter().zip(&new.lines).all(|(line, new)| {
                        line.data.len() == new.data.len() && line.at < line.data.len()
                    })
            })
        })
    }
}
impl Effect {
    fn new(kind: Kind, rate: u32) -> Self {
        let speed = rate as f32 / RATE as f32;
        Self {
            kind,
            speed,
            channels: (0..CHANNELS)
                .map(|i| Channel::new(kind, speed, i))
                .collect(),
        }
    }
    fn process(&mut self, channel: usize, samples: &mut [u8]) {
        let Some(state) = self.channels.get_mut(channel) else {
            return;
        };
        for data in samples.chunks_exact_mut(4) {
            let v = i32::from_be_bytes(data.try_into().unwrap());
            // The conversion saturates.
            let v = state.next(self.kind, self.speed, v as f32).round() as i32;
            data.copy_from_slice(&v.to_be_bytes());
        }
    }
}
fn kind(name: &str) -> Option<Kind> {
    [
        ("Reverb", Kind::Reverb),
        ("Chorus", Kind::Chorus),
        ("Delay", Kind::Delay),
    ]
    .into_iter()
    .find_map(|(text, kind)| name.contains(text).then_some(kind))
}

/// Calls of the sound libraries that are answered here instead of by the mixer.
pub(in super::super) fn owns(name: &str) -> bool {
    ["AXFX", "AXART", "AXPrepare", "AXDecode"]
        .iter()
        .any(|p| name.starts_with(p))
        || name.starts_with("AXGetAdpcm")
        || (name.starts_with("AXRegisterAux") && name != "AXRegisterAuxCallback")
        || (name.starts_with("AXSetAux") && name != "AXSetAuxReturnVolume")
        || matches!(
            name,
            "MIXGetDeviceSoundMode"
                | "MIXSetDeviceSoundMode"
                | "MIXSetSoundMode"
                | "MIXQuit"
                | "AXGetDRCVSMode"
                | "AXGetDeviceFinalOutput"
                | "AXGetDroppedVoiceCount"
                | "AXGetDspLoad"
                | "AXGetMasterVolume"
                | "AXSetMasterVolume"
                | "AXGetMode"
                | "AXGetNumVoices"
                | "AXRegisterExceedCallback"
                | "AXSetDeviceRemixMatrix"
        )
}

impl Process {
    /// Hands a call to the mixer under another name.
    fn mixer(&mut self, name: &str, args: [u32; 8]) -> Result<u32, String> {
        self.anchors = [self.cpu.gpr[2], self.cpu.gpr[13]];
        let core = self.kernel.core() as usize;
        self.audio.call(name, args, &mut self.mem, &self.cpu, core)
    }
    pub(super) fn effect_call(
        &mut self,
        name: &str,
        args @ [a, b, c, ..]: [u32; 8],
    ) -> Result<Option<Outcome>, String> {
        if name.starts_with("AXFX") {
            return self.effect(name, a, b, c);
        }
        let effects = &mut self.system.effects;
        let value = match name {
            "AXSetMasterVolume" => {
                effects.volume = Some(a);
                self.mixer(name, args)?
            }
            "AXGetMasterVolume" => effects.volume.unwrap_or(0x8000),
            "MIXSetSoundMode" => {
                effects.modes.insert(0, a);
                0
            }
            "MIXSetDeviceSoundMode" => {
                effects.modes.insert(a, b);
                0
            }
            // Stereo as after MIXInit.
            "MIXGetDeviceSoundMode" => {
                let mode = effects.modes.get(&a).copied().unwrap_or(1);
                if self.give(b, &mode.to_be_bytes()) {
                    0
                } else {
                    u32::MAX
                }
            }
            "AXRegisterAuxACallback" | "AXRegisterAuxBCallback" | "AXRegisterAuxCCallback" => {
                self.mixer("AXRegisterAuxCallback", [0, 0, bus(name), a, b, 0, 0, 0])?
            }
            "AXSetAuxAReturnVolume" | "AXSetAuxBReturnVolume" | "AXSetAuxCReturnVolume" => {
                self.mixer("AXSetAuxReturnVolume", [0, 0, bus(name), a, 0, 0, 0, 0])?
            }
            // Caches need no care.
            "AXPrepareEfxData" => 0,
            _ => return Ok(None),
        };
        return Ok(Some(Outcome::Value(value)));
        fn bus(name: &str) -> u32 {
            ["AuxA", "AuxB", "AuxC"]
                .iter()
                .position(|t| name.contains(t))
                .unwrap_or(0) as u32
        }
    }
    fn effect(&mut self, name: &str, a: u32, b: u32, c: u32) -> Result<Option<Outcome>, String> {
        if name.ends_with("Hooks") || name.ends_with("MemAllocFns") {
            let hooks = self.system.effects.hooks.unwrap_or(HOOKS);
            if name.contains("Set") {
                self.system.effects.hooks = Some([a, b]);
            } else {
                for (p, v) in [a, b].into_iter().zip(hooks) {
                    self.give(p, &v.to_be_bytes());
                }
            }
            return Ok(Some(Outcome::Value(0)));
        }
        let Some(kind) = kind(name) else {
            return Ok(None);
        };
        let value = if name.contains("GetMemSize") {
            WORK
        } else if name.contains("Callback") {
            let info = name.contains("MultiCh").then_some(c);
            let channels = if name.contains("Dpl2") { 4 } else { 3 };
            self.process(b, a, info, channels, kind);
            0
        } else if name.contains("Shutdown") {
            self.system.effects.list.remove(&a);
            1
        } else if name.contains("Init") {
            if traced() {
                let words: Vec<_> = (0..32)
                    .map(|i| self.mem.word(a.wrapping_add(i * 4)))
                    .collect();
                eprintln!("effect {name} {words:08x?}");
            }
            if self.system.effects.list.len() < 64 {
                self.system
                    .effects
                    .list
                    .insert(a, Effect::new(kind, self.audio.rate()));
            }
            1
        } else {
            // New settings, or a preset for them.
            1
        };
        Ok(Some(Outcome::Value(value)))
    }
    /// Runs an effect on the channels of a bus. Invalid addresses leave them as they are.
    /// Without `info`, the numbers of channels and samples, there are `channels`.
    fn process(&mut self, effect: u32, bus: u32, info: Option<u32>, channels: u32, kind: Kind) {
        let Some(effect) = self.system.effects.list.get_mut(&effect) else {
            return;
        };
        if effect.kind != kind || info.is_some_and(|p| !Memory::range(p, 8)) {
            return;
        }
        let rate = self.audio.rate();
        if effect.speed != rate as f32 / RATE as f32 {
            // It was made before AXInit set the rate.
            *effect = Effect::new(kind, rate);
        }
        // All buses have the samples of one frame of 3 ms.
        let frame = rate * 3 / 1000;
        let [channels, samples] = match info {
            Some(info) => [0, 4].map(|i| self.mem.word(info + i)),
            None => [channels, frame],
        };
        let channels = channels.min(CHANNELS as u32);
        let samples = samples.min(frame) as usize;
        for i in 0..channels {
            let p = self.mem.word(bus.wrapping_add(i * 4));
            if let Ok(data) = self.mem.view_mut(p, samples * 4) {
                effect.process(i as usize, data);
            }
        }
    }
}
