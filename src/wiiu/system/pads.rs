//! The libraries of the controllers: the GamePad and the settings of all others, of which
//! none is ever connected.
//!
//! References: WUT headers vpad/input.h, vpadbase/base.h, padscore/wpad.h, padscore/kpad.h
//! and nn/hpad/hpad.h, and WiiBrew (Wiimote, Speaker) for the 4-bit ADPCM of Yamaha that the
//! speaker of a remote plays.
//!
//! Settings can be read back. Without a motion sensor and a remote most of them have no
//! other effect. The defaults are those of the headers. Where only the KPAD function has a
//! documented default, the VPAD function of the same name shares it.
//!
//! A touch position is calibrated as (raw - adjust) * scale for a screen of 1280x720. The
//! default covers the 12 bits of the sensor.
//!
//! Assumptions: `WENCParams` keeps the last sample and the step here, and the first sample
//! of a byte is in its upper half. The gravity unit is a typical calibration value.
//! The callback for samples of the GamePad runs for each new sample on the core that set it.
//! The clamp thresholds of the sticks have no documented default and read as 0.
use super::*;
use crate::wiiu::vpad;
use Kind::*;

const NO_CONTROLLER: u32 = u32::MAX;
const GRAVITY: u16 = 0x68;
/// More than any controller library has.
const CHANNELS: u32 = 16;

#[derive(Default, Serialize, Deserialize)]
pub(super) struct State {
    /// Callbacks by setter and channel.
    callbacks: BTreeMap<(String, u32), u32>,
    /// What programs have set, by library, name and channel.
    settings: BTreeMap<(char, String, u32), [u32; 3]>,
    /// Core for the callback of the GamePad.
    core: u8,
}

/// How a setting is passed.
#[derive(Clone, Copy)]
enum Kind {
    /// Numbers in f1 to f3 and then through pointers.
    Floats(&'static [f32]),
    Integers(&'static [u32]),
    /// The result of the getter.
    Mode(u32),
    /// Stored through a pointer.
    Stored(u32),
}
const SETTINGS: [(&str, Kind); 26] = [
    ("AccParam", Floats(&[0., 1.])),
    ("PosParam", Floats(&[0., 1.])),
    ("HoriParam", Floats(&[0., 1.])),
    ("DistParam", Floats(&[0., 1.])),
    ("GyroAccReviseParam", Floats(&[0.03, 0.4])),
    ("MplsAccReviseParam", Floats(&[0.03, 0.4])),
    ("GyroDirReviseParam", Floats(&[0.5])),
    ("MplsDirReviseParam", Floats(&[0.5])),
    ("MplsDpdReviseParam", Floats(&[0.05])),
    ("GyroMagReviseParam", Floats(&[0., 0.])),
    ("GyroZeroPlayParam", Floats(&[0.005])),
    ("MplsZeroPlayParam", Floats(&[0.005])),
    ("CrossStickEmulationParamsL", Floats(&vpad::CROSS)),
    ("CrossStickEmulationParamsR", Floats(&vpad::CROSS)),
    ("LStickClampThreshold", Integers(&[0, 0])),
    ("RStickClampThreshold", Integers(&[0, 0])),
    ("AccPlayMode", Mode(0)),
    ("PosPlayMode", Mode(0)),
    ("HoriPlayMode", Mode(0)),
    ("DistPlayMode", Mode(0)),
    ("ButtonProcMode", Mode(0)),
    ("GyroZeroDriftMode", Stored(1)),
    ("MplsZeroDriftMode", Stored(1)),
    ("LcdMode", Stored(0xff)),
    ("GameControllerMode", Stored(0)),
    ("DpdDetection", Mode(0)),
];
/// Corrections with their parameter and whether they are on at the start.
const CORRECTIONS: [(&str, &str, bool); 9] = [
    ("GyroZeroPlay", "GyroZeroPlayParam", false),
    ("GyroDirRevise", "GyroDirReviseParam", true),
    ("GyroAccRevise", "GyroAccReviseParam", true),
    ("GyroMagRevise", "GyroMagReviseParam", false),
    ("MplsZeroPlay", "MplsZeroPlayParam", false),
    ("MplsDirRevise", "MplsDirReviseParam", true),
    ("MplsAccRevise", "MplsAccReviseParam", true),
    ("MplsDpdRevise", "MplsDpdReviseParam", true),
    ("AimingMode", "", true),
];
/// The largest values of the touch sensor and of the screen.
const TOUCH: f64 = 4095.;
const SCREEN: [f64; 2] = [1279., 719.];

impl State {
    fn get(&self, library: char, name: &str, channel: u32) -> [u32; 3] {
        let key = (library, name.to_owned(), channel);
        self.settings.get(&key).copied().unwrap_or_else(|| {
            let mut out = [0; 3];
            let known = SETTINGS.iter().find(|(n, _)| *n == name);
            match known.map(|(_, kind)| *kind) {
                Some(Floats(v)) => v.iter().zip(&mut out).for_each(|(v, o)| *o = v.to_bits()),
                Some(Integers(v)) => out[..v.len()].copy_from_slice(v),
                Some(Mode(v) | Stored(v)) => out[0] = v,
                None => {}
            }
            out
        })
    }
    fn set(&mut self, library: char, name: &str, channel: u32, value: [u32; 3]) {
        if channel < CHANNELS {
            self.settings
                .insert((library, name.to_owned(), channel), value);
        }
    }
    /// Stores a callback and returns the one before.
    fn callback(&mut self, name: &str, channel: u32, function: u32) -> u32 {
        if channel >= CHANNELS {
            return 0;
        }
        let key = (name.to_owned(), channel);
        self.callbacks.insert(key, function).unwrap_or(0)
    }
    pub(super) fn valid(&self) -> bool {
        usize::from(self.core) < kernel::CORES
    }
    fn correction(&self, library: char, name: &str, channel: u32) -> bool {
        let first = CORRECTIONS.iter().find(|c| c.0 == name);
        let key = (library, name.to_owned(), channel);
        let set = self.settings.get(&key).map(|v| v[0] != 0);
        set.unwrap_or(first.is_some_and(|c| c.2))
    }
}

impl Process {
    /// Settings with the usual names: Set, Get, Init, Enable, Disable and IsEnable.
    fn pad_setting(&mut self, name: &str, args: [u32; 8]) -> Option<u32> {
        let library = name.chars().next()?;
        let name = name.get(4..)?;
        let name = name.strip_prefix("BASE").unwrap_or(name);
        // This one belongs to all channels.
        let global = name.ends_with("DpdDetection");
        let channel = if global { 0 } else { args[0] };
        let pads = &mut self.system.pads;
        let action = ["Set", "Get", "Init"]
            .into_iter()
            .find_map(|a| name.strip_prefix(a).map(|n| (a, n)));
        if let Some((action, name)) = action
            && let Some(&(name, kind)) = SETTINGS.iter().find(|(n, _)| *n == name)
        {
            match action {
                "Get" => {
                    let value = pads.get(library, name, channel);
                    let count = match kind {
                        Mode(_) => return Some(value[0]),
                        Stored(_) => 1,
                        Floats(v) => v.len(),
                        Integers(v) => v.len(),
                    };
                    for (p, v) in args[1..].iter().zip(value).take(count) {
                        self.give(*p, &v.to_be_bytes());
                    }
                }
                "Set" => {
                    let value = match kind {
                        Floats(v) => [1, 2, 3].map(|i| {
                            let v = if i <= v.len() { self.cpu.fpr[i][0] } else { 0 };
                            (f64::from_bits(v) as f32).to_bits()
                        }),
                        _ if global => [args[0], 0, 0],
                        _ => [args[1], args[2], 0],
                    };
                    pads.set(library, name, channel, value);
                }
                _ => {
                    pads.settings.remove(&(library, name.to_owned(), channel));
                }
            }
            if library == 'V' && channel == 0 {
                let cross = |side| {
                    let name = format!("CrossStickEmulationParams{side}");
                    self.system.pads.get('V', &name, 0).map(f32::from_bits)
                };
                self.gamepad.crosses = [cross("L"), cross("R")];
            }
            return Some(0);
        }
        let (name, on) = if let Some(name) = name.strip_prefix("Enable") {
            (name, true)
        } else if let Some(name) = name.strip_prefix("Disable") {
            (name, false)
        } else if let Some(name) = name.strip_prefix("StartGyro") {
            (name, true)
        } else if let Some(name) = name.strip_prefix("StopGyro") {
            (name, false)
        } else {
            let name = name
                .strip_prefix("IsEnable")
                .or(name.strip_prefix("IsStarted"))?;
            // The parameter while the correction is on, or -1.
            let value = if name == "AimingMode" {
                return Some(u32::from(pads.correction(library, name, channel)));
            } else if name.ends_with("ZeroDrift") {
                match pads.get(library, &format!("{name}Mode"), channel)[0] {
                    3 => -1.,
                    _ => 0.,
                }
            } else {
                let parameter = CORRECTIONS.iter().find(|c| c.0 == name)?.1;
                if pads.correction(library, name, channel) {
                    f32::from_bits(pads.get(library, parameter, channel)[0])
                } else {
                    -1.
                }
            };
            self.cpu.fpr[1] = [f64::from(value).to_bits(); 2];
            return Some(0);
        };
        let name = if name == "MagRevise" {
            "GyroMagRevise"
        } else {
            name
        };
        CORRECTIONS.iter().find(|c| c.0 == name)?;
        pads.set(library, name, channel, [u32::from(on), 0, 0]);
        Some(0)
    }
    /// Adjustment and scale for touch positions.
    fn touch_calibration(&self, channel: u32) -> [[f64; 2]; 2] {
        let set = &self.system.pads.settings;
        let get = |name: &str| set.get(&('V', name.to_owned(), channel)).copied();
        let adjust = get("TouchAdjust").map_or([0.; 2], |[x, y, _]| [x, y].map(f64::from));
        let scale = get("TouchScale").map_or(SCREEN.map(|n| n / TOUCH), |[x, y, _]| {
            [x, y].map(|v| f64::from(f32::from_bits(v)))
        });
        [adjust, scale]
    }
    /// Converts a `VPADTouchData` to a screen of the given size.
    fn calibrate(&mut self, channel: u32, to: u32, from: u32, size: [f64; 2]) -> Outcome {
        let mut touch = [0; 8];
        if self.mem.bytes(from, &mut touch).is_ok() {
            let [adjust, scale] = self.touch_calibration(channel);
            for i in 0..2 {
                let raw = u16::from_be_bytes([touch[2 * i], touch[2 * i + 1]]);
                let value = (f64::from(raw) - adjust[i]) * scale[i] * size[i];
                // The scale is a rounded number.
                let value = (value + 1e-3).clamp(0., 65535.) as u16;
                touch[2 * i..2 * i + 2].copy_from_slice(&value.to_be_bytes());
            }
            self.give(to, &touch);
        }
        Outcome::Value(0)
    }
    /// Finds the calibration for two points. False if they are too close.
    fn calibration_from(&mut self, to: u32, points: [u32; 8]) -> bool {
        let p = points.map(|v| f64::from(v & 0xffff));
        let mut out = [0; 12];
        for i in 0..2 {
            let (touch, screen) = (p[4 + i] - p[i], p[6 + i] - p[2 + i]);
            if touch == 0. || screen == 0. {
                return false;
            }
            let scale = screen / touch;
            let adjust = (p[i] - p[2 + i] / scale).round().clamp(0., 65535.) as u16;
            out[2 * i..2 * i + 2].copy_from_slice(&adjust.to_be_bytes());
            out[4 + 4 * i..8 + 4 * i].copy_from_slice(&(scale as f32).to_be_bytes());
        }
        self.give(to, &out)
    }
    /// Requests the callback for a new sample. Returns the time of the next one.
    pub(in super::super) fn pad_sampled(&mut self, now: u64) -> u64 {
        let key = ("VPADSetSamplingCallback".to_owned(), 0);
        let callback = self.system.pads.callbacks.get(&key).copied();
        let Some(callback @ 1..) = callback else {
            return kernel::NEVER;
        };
        self.call_system(self.system.pads.core, callback, [0; 4]);
        (now / vpad::PERIOD + 1) * vpad::PERIOD
    }
    fn gamepad_call(
        &mut self,
        name: &str,
        [a, b, c, d, e, f, g, h]: [u32; 8],
    ) -> Result<Option<u32>, String> {
        let floats = [1, 2, 3].map(|i| f64::from_bits(self.cpu.fpr[i][0]) as f32);
        Ok(Some(match name {
            "VPADRead" => {
                let (count, error) = if a != 0 || b == 0 {
                    (0, -2i32)
                } else {
                    let tight = self.system.pads.get('V', "ButtonProcMode", 0)[0] == 1;
                    let limit = c.min(16) as usize;
                    // Without room, the samples stay.
                    let list = if limit == 0 {
                        vec![]
                    } else {
                        self.gamepad.read(self.mem.cycles, limit, tight)
                    };
                    for (i, status) in list.iter().enumerate() {
                        self.mem.put(b + (i * vpad::SIZE) as u32, status)?;
                    }
                    (list.len() as u32, if list.is_empty() { -1 } else { 0 })
                };
                if d != 0 {
                    self.mem.set(d, error as u32);
                }
                count
            }
            "VPADGetTPCalibratedPoint" => {
                self.calibrate(a, b, c, [1.; 2]);
                0
            }
            "VPADGetTPCalibratedPointEx" => {
                let size = match b {
                    0 => [1919. / SCREEN[0], 1079. / SCREEN[1]],
                    2 => [853. / SCREEN[0], 479. / SCREEN[1]],
                    _ => [1.; 2],
                };
                self.calibrate(a, c, d, size);
                0
            }
            "VPADGetTPCalibrationParam" => {
                let [adjust, scale] = self.touch_calibration(a);
                let mut out = vec![];
                out.extend(adjust.iter().flat_map(|v| (*v as u16).to_be_bytes()));
                out.extend(scale.iter().flat_map(|v| (*v as f32).to_be_bytes()));
                self.give(b, &out);
                0
            }
            "VPADSetTPCalibrationParam" => {
                let mut data = [0; 12];
                self.mem.bytes(b, &mut data)?;
                let word = |i: usize| u32::from_be_bytes(data[i..i + 4].try_into().unwrap());
                let pads = &mut self.system.pads;
                let adjust = [word(0) >> 16, word(0) & 0xffff, 0];
                pads.set('V', "TouchAdjust", a, adjust);
                pads.set('V', "TouchScale", a, [word(4), word(8), 0]);
                0
            }
            "VPADCalcTPCalibrationParam" => {
                // The ninth argument is on the stack.
                let last = self.mem.word(self.cpu.gpr[1].wrapping_add(8));
                let good = self.calibration_from(a, [b, c, d, e, f, g, h, last]);
                if good { 1 } else { u32::MAX }
            }
            "VPADResetTPToDefault" => {
                for name in ["TouchAdjust", "TouchScale"] {
                    let settings = &mut self.system.pads.settings;
                    settings.remove(&('V', name.to_owned(), a));
                }
                0
            }
            "VPADSetBtnRepeat" => {
                if a == 0 {
                    self.gamepad.set_repeat(floats[0], floats[1]);
                }
                0
            }
            "VPADSetGyroAngle" => {
                if a == 0 {
                    self.gamepad.angle = floats;
                }
                0
            }
            "VPADSetGyroDirection" => {
                let mut data = [0; 36];
                self.mem.bytes(b, &mut data)?;
                if a == 0 {
                    for (v, bytes) in self.gamepad.direction.iter_mut().zip(data.chunks(4)) {
                        *v = f32::from_be_bytes(bytes.try_into().unwrap());
                    }
                }
                0
            }
            "VPADSetSamplingCallback" => {
                let old = self.system.pads.callback(name, a, b);
                if a == 0 {
                    self.system.pads.core = self.kernel.core() as u8;
                    self.anchors = [self.cpu.gpr[2], self.cpu.gpr[13]];
                    let next = (self.mem.cycles / vpad::PERIOD + 1) * vpad::PERIOD;
                    self.kernel
                        .sample_pads_at(if b == 0 { kernel::NEVER } else { next });
                }
                old
            }
            "VPADBASEIsInit" => 1,
            "VPADBASEGetPowerButtonPressStatus" => {
                self.give(b, &[0; 4]);
                self.give(c, &[0; 4]);
                0
            }
            "VPADBASEGetSensorBarSetting" => {
                self.give(b, &[0]);
                0
            }
            "KPADRead" => 0,
            "KPADCalibrateDPD" => u32::MAX,
            "KPADWorkMplsCalibration" => {
                self.cpu.fpr[1] = [(-1f64).to_bits(); 2];
                0
            }
            "KPADGetProjectionPos" => {
                // The unit of the position is half of the width or height.
                let point = [b, b.wrapping_add(4)].map(|p| f32::from_bits(self.mem.word(p)));
                let rect = [0, 4, 8, 12].map(|i| f32::from_bits(self.mem.word(c.wrapping_add(i))));
                for i in 0..2 {
                    let (low, high) = (rect[i], rect[2 + i]);
                    let v = (low + high) / 2. + point[i] * (high - low) / 2.;
                    self.give(a.wrapping_add(4 * i as u32), &v.to_be_bytes());
                }
                0
            }
            _ => match self.pad_setting(name, [a, b, c, d, e, f, g, h]) {
                Some(value) => value,
                None => return Ok(None),
            },
        }))
    }
    pub(super) fn pad_call(
        &mut self,
        name: &str,
        args @ [a, b, c, d, e, ..]: [u32; 8],
    ) -> Result<Option<Outcome>, String> {
        if let Some(value) = self.gamepad_call(name, args)? {
            return Ok(Some(Outcome::Value(value)));
        }
        let value = match name {
            _ if name.contains("Set") && name.ends_with("Callback") => {
                self.system.pads.callback(name, a, b)
            }
            "WPADRead" | "WPADReadEx" => {
                if b != 0 {
                    self.mem.fill(b, 0x2a, 0)?;
                    self.mem.put(b + 0x28, &[0xfd, 0xff])?;
                }
                NO_CONTROLLER
            }
            "HPADRead" => {
                for i in 0..c.min(16) {
                    self.mem.fill(b + i * 0x18, 0x18, 0)?;
                    self.mem.set(b + i * 0x18 + 0x14, NO_CONTROLLER);
                }
                NO_CONTROLLER
            }
            "HPADGetGGGGStatus" => {
                self.mem.fill(b, 12, 0)?;
                NO_CONTROLLER
            }
            // Transfers to a controller call back with the error.
            "WPADControlDpd" | "WPADGetInfoAsync" => {
                if c == 0 {
                    NO_CONTROLLER
                } else {
                    let then = Then::Value(NO_CONTROLLER);
                    return Ok(Some(self.call_then(c, &[a, NO_CONTROLLER], then)));
                }
            }
            "WPADGetAccGravityUnit" => {
                let unit: Vec<u8> = [GRAVITY; 3].iter().flat_map(|v| v.to_be_bytes()).collect();
                self.give(c, &unit);
                0
            }
            // The buffer has the samples of KPADReadEx, which has none.
            "KPADGetUnifiedWpadStatus" => 0,
            "WENCGetEncodeData" => {
                let count = d.min(1 << 20) as usize;
                let samples = self.mem.view(c, count * 2)?;
                let samples: Vec<_> = samples
                    .chunks_exact(2)
                    .map(|v| i16::from_be_bytes([v[0], v[1]]))
                    .collect();
                let mut coder = if b == 0 {
                    Yamaha::default()
                } else {
                    Yamaha {
                        last: (self.mem.word(a) as i32).clamp(-32768, 32767),
                        step: (self.mem.word(a.wrapping_add(4)) as i32).clamp(127, 24576),
                    }
                };
                let mut out = vec![0; count.div_ceil(2)];
                for (i, v) in samples.into_iter().enumerate() {
                    out[i / 2] |= coder.encode(v) << (4 * (1 - i % 2));
                }
                self.mem.put(e, &out)?;
                self.mem.set(a, coder.last as u32);
                self.mem.set(a.wrapping_add(4), coder.step as u32);
                out.len() as u32
            }
            _ => return Ok(None),
        };
        Ok(Some(Outcome::Value(value)))
    }
}

/// State of an encoder or decoder.
pub(super) struct Yamaha {
    last: i32,
    step: i32,
}
impl Default for Yamaha {
    fn default() -> Self {
        Self { last: 0, step: 127 }
    }
}
impl Yamaha {
    fn encode(&mut self, sample: i16) -> u8 {
        let delta = i32::from(sample) - self.last;
        let size = (delta.abs() * 4 / self.step).min(7) as u8;
        let code = if delta < 0 { size | 8 } else { size };
        self.decode(code);
        code
    }
    pub(super) fn decode(&mut self, code: u8) -> i16 {
        const SCALE: [i32; 8] = [230, 230, 230, 230, 307, 409, 512, 614];
        let size = usize::from(code & 7);
        let delta = self.step * (size as i32 * 2 + 1) / 8;
        let delta = if code & 8 != 0 { -delta } else { delta };
        self.last = (self.last + delta).clamp(-32768, 32767);
        self.step = (self.step * SCALE[size] / 256).clamp(127, 24576);
        self.last as i16
    }
}
