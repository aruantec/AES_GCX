//! The GamePad: samples of its state in the `VPADStatus` layout.
//!
//! References:
//! - WUT header `vpad/input.h` (https://github.com/devkitPro/wut): the offsets, the size of
//!   0xac bytes, the buttons, "newest to oldest" with at most 16 samples, the button modes
//!   and the result "no new sample"
//! - https://garyodernichts.github.io/libdrc/docs/re/sc-input.html: the GamePad sends its
//!   state 180 times per second, touch positions have 12 bits
//! - WUT header `padscore/kpad.h` for the parameters of the emulated cross and of the button
//!   repeat, https://wiiubrew.org/wiki/Vpad.rpl for the ranges of volume and battery
//!
//! Samples follow the time of the emulated console. A state that the host sets counts for
//! all samples after it. A program that reads once in a field gets three new samples, one
//! that reads again at once gets none and keeps what it had.
//!
//! Assumptions, not measurements of hardware:
//! - Buttons of the same name are mapped to each other, START is +. Z is ZR. An analog
//!   trigger that is at least half down is ZL or ZR. C and TILT have no meaning here. The
//!   shared pad has no bits for the clicks of the sticks, see `WiiU::set_stick_clicks`.
//! - The centered byte 128 of a stick is 0.0, 255 is 1.0 and 0 is -1.0, right and up.
//! - In the loose mode, presses and releases compare with the last sample that was read, in
//!   the tight mode with the sample before.
//! - If a read in the tight mode has no room for all new samples, the oldest one that it
//!   returns also has the presses and releases of those that are lost.
//! - A direction of the emulated cross is on if the stick is outside of the radius and its
//!   angle differs from the direction by at most the range. The defaults, 0.5 and 67.5
//!   degrees, give eight equal directions.
//! - The first repeat comes after the delay, each further one after the pulse time. A newly
//!   pressed button starts the delay again.
//! - The pad rests flat on a table without motion: 1 g along -y, the axis through the
//!   screen, and axes without rotation. The battery and the volume are at their maximum.
//! - The two filtered touch positions repeat the sample.
//! - Without a touch both coordinates are marked as invalid. Titles that look at the mark
//!   alone would else see a finger in the upper left corner.
use crate::{Pad, buttons};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Length of the `VPADStatus` the guest reads back.
pub(super) const SIZE: usize = 0xac;
/// Core cycles between two samples.
pub(super) const PERIOD: u64 = 1_243_125_000 / RATE as u64;
const RATE: f32 = 180.;
/// Samples that the library keeps.
const KEPT: usize = 16;

/// `VPADButtons` bits this pad can report.
const VPAD_A: u32 = 0x8000;
const VPAD_B: u32 = 0x4000;
const VPAD_X: u32 = 0x2000;
const VPAD_Y: u32 = 0x1000;
const VPAD_LEFT: u32 = 0x0800;
const VPAD_RIGHT: u32 = 0x0400;
const VPAD_UP: u32 = 0x0200;
const VPAD_DOWN: u32 = 0x0100;
const VPAD_ZL: u32 = 0x0080;
const VPAD_ZR: u32 = 0x0040;
const VPAD_L: u32 = 0x0020;
const VPAD_R: u32 = 0x0010;
const VPAD_PLUS: u32 = 0x0008;
const VPAD_MINUS: u32 = 0x0004;
const VPAD_HOME: u32 = 0x0002;
const VPAD_STICK_R: u32 = 0x0002_0000;
const VPAD_STICK_L: u32 = 0x0004_0000;
/// Emulated crosses: right, up, left and down for the left and the right stick.
const CROSSES: [[u32; 4]; 2] = [
    [0x2000_0000, 0x1000_0000, 0x4000_0000, 0x0800_0000],
    [0x0200_0000, 0x0100_0000, 0x0400_0000, 0x0080_0000],
];
const VPAD_REPEAT: u32 = 0x8000_0000;

/// Offsets inside `VPADStatus` of the fields a sample fills.
const HOLD: usize = 0x00;
const TRIGGER: usize = 0x04;
const RELEASE: usize = 0x08;
const LEFT_STICK: usize = 0x0c;
const RIGHT_STICK: usize = 0x14;
const ACCELERATION: usize = 0x1c;
const MAGNITUDE: usize = 0x28;
const VERTICAL: usize = 0x30;
const ANGLE: usize = 0x44;
/// Bits for both coordinates in the last half word of a touch position.
const TP_INVALID: u16 = 3;
const TP_NORMAL: usize = 0x52;
const TP_FILTERED1: usize = 0x5a;
const TP_FILTERED2: usize = 0x62;
const DIRECTION: usize = 0x6c;
const SLIDE_VOLUME: usize = 0xa0;
const BATTERY: usize = 0xa1;
const SLIDE_VOLUME_EX: usize = 0xa3;

/// Analog trigger level that counts as the trigger's button pressed.
const ANALOG_PRESS: u8 = 0x80;
const BATTERY_FULL: u8 = 6;

/// How a stick acts as a cross: rotation and range in degrees, radius.
pub(super) type Cross = [f32; 3];
pub(super) const CROSS: Cross = [0., 67.5, 0.5];

/// What the host reports.
#[derive(Clone, Copy, Default, Serialize, Deserialize)]
pub(super) struct Input {
    pub pad: Pad,
    /// Clicks of the left and the right stick.
    pub clicks: [bool; 2],
    pub touch: Option<(u16, u16)>,
}
#[derive(Clone, Copy, Serialize, Deserialize)]
struct Sample {
    input: Input,
    hold: u32,
    trigger: u32,
    release: u32,
}
#[derive(Serialize, Deserialize)]
pub(super) struct GamePad {
    pub input: Input,
    /// Samples since the start.
    count: u64,
    /// Those that were not read, the oldest one first.
    samples: VecDeque<Sample>,
    /// Buttons in the newest sample and in the last one that was read.
    newest: u32,
    read: u32,
    /// Sample of the next repeat.
    next: u64,
    /// Repeat after a delay and then at intervals, in samples. No interval means off.
    pub repeat: [u64; 2],
    pub crosses: [Cross; 2],
    /// In turns.
    pub angle: [f32; 3],
    pub direction: [f32; 9],
}
impl Default for GamePad {
    fn default() -> Self {
        Self {
            input: Input::default(),
            count: 0,
            samples: VecDeque::new(),
            newest: 0,
            read: 0,
            next: 0,
            repeat: [0; 2],
            crosses: [CROSS; 2],
            angle: [0.; 3],
            direction: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
        }
    }
}
impl GamePad {
    pub fn valid(&self) -> bool {
        self.samples.len() <= KEPT
    }
    /// A new state at the time `now`. The samples before it have the old one.
    pub fn set(&mut self, input: Input, now: u64) {
        self.sample(now.div_ceil(PERIOD));
        self.input = input;
    }
    fn sample(&mut self, count: u64) {
        let hold = self.held();
        if count > self.count && hold & !self.newest != 0 {
            self.next = self.count + self.repeat[0];
        }
        for _ in self.count.max(count.saturating_sub(KEPT as u64))..count {
            if self.samples.len() == KEPT {
                self.samples.pop_front();
            }
            self.samples.push_back(Sample {
                input: self.input,
                hold,
                trigger: hold & !self.newest,
                release: self.newest & !hold,
            });
            self.newest = hold;
        }
        self.count = self.count.max(count);
    }
    /// Takes up to `limit` new samples, the newest one first. The older ones are lost.
    /// `tight` keeps the buttons of each sample.
    pub fn read(&mut self, now: u64, limit: usize, tight: bool) -> Vec<[u8; SIZE]> {
        self.sample(now / PERIOD + 1);
        let mut list: Vec<_> = self.samples.drain(..).rev().collect();
        for Sample {
            trigger, release, ..
        } in list.split_off(limit.min(list.len()))
        {
            if let Some(oldest) = list.last_mut() {
                oldest.trigger |= trigger;
                oldest.release |= release;
            }
        }
        let Some(&Sample { hold, .. }) = list.first() else {
            return vec![];
        };
        let mut flag = 0;
        if hold != 0 && self.repeat[1] != 0 && self.count > self.next {
            flag = VPAD_REPEAT;
            self.next += ((self.count - 1 - self.next) / self.repeat[1] + 1) * self.repeat[1];
        }
        if tight {
            list[0].hold |= flag;
        } else {
            for sample in &mut list {
                sample.hold = hold | flag;
                sample.trigger = hold & !self.read;
                sample.release = self.read & !hold;
            }
        }
        self.read = hold;
        list.iter().map(|sample| self.encode(sample)).collect()
    }
    /// Sets the repeat from times in seconds.
    pub fn set_repeat(&mut self, delay: f32, pulse: f32) {
        let samples = |seconds: f32| (seconds.clamp(0., 3600.) * RATE).round() as u64;
        self.repeat = [samples(delay), samples(pulse)];
        if pulse > 0. {
            self.repeat[1] = self.repeat[1].max(1);
        }
        self.next = self.count + self.repeat[0];
    }
    /// The status of one sample.
    fn encode(&self, sample: &Sample) -> [u8; SIZE] {
        let Input { pad, touch, .. } = sample.input;
        let mut out = [0u8; SIZE];
        put_u32(&mut out, HOLD, sample.hold);
        put_u32(&mut out, TRIGGER, sample.trigger);
        put_u32(&mut out, RELEASE, sample.release);
        put_floats(&mut out, LEFT_STICK, &pad.stick.map(axis));
        put_floats(&mut out, RIGHT_STICK, &pad.c_stick.map(axis));
        put_floats(&mut out, ACCELERATION, &[0., -1., 0.]);
        put_floats(&mut out, MAGNITUDE, &[1.]);
        put_floats(&mut out, VERTICAL, &[1., 0.]);
        put_floats(&mut out, ANGLE, &self.angle);
        put_floats(&mut out, DIRECTION, &self.direction);
        let point = match touch {
            Some((x, y)) => [x, y, 1, 0],
            None => [0, 0, 0, TP_INVALID],
        };
        for at in [TP_NORMAL, TP_FILTERED1, TP_FILTERED2] {
            for (i, value) in point.into_iter().enumerate() {
                put_u16(&mut out, at + 2 * i, value);
            }
        }
        out[SLIDE_VOLUME] = 255;
        out[SLIDE_VOLUME_EX] = 254;
        out[BATTERY] = BATTERY_FULL;
        out
    }
    /// The mask of the present state.
    fn held(&self) -> u32 {
        let Input { pad, clicks, .. } = self.input;
        let mut mask = held(&pad);
        for (on, target) in clicks.into_iter().zip([VPAD_STICK_L, VPAD_STICK_R]) {
            if on {
                mask |= target;
            }
        }
        for ((stick, bits), cross) in [pad.stick, pad.c_stick]
            .into_iter()
            .zip(CROSSES)
            .zip(self.crosses)
        {
            mask |= directions(stick.map(axis), bits, cross);
        }
        mask
    }
}

/// The directions of a cross that a stick stands for.
fn directions([x, y]: [f32; 2], bits: [u32; 4], [rotation, range, radius]: Cross) -> u32 {
    let length = x.hypot(y);
    if length == 0. || length < radius {
        return 0;
    }
    let angle = y.atan2(x).to_degrees() - rotation;
    (0..4)
        .filter(|i| {
            let away = (angle - *i as f32 * 90.).rem_euclid(360.);
            away.min(360. - away) <= range
        })
        .fold(0, |mask, i| mask | bits[i])
}

/// The VPAD button mask a GameCube-style pad holds; see the module notes.
fn held(pad: &crate::Pad) -> u32 {
    let k = pad.buttons;
    let mut mask = 0u32;
    for (source, target) in [
        (buttons::A, VPAD_A),
        (buttons::B, VPAD_B),
        (buttons::X, VPAD_X),
        (buttons::Y, VPAD_Y),
        (buttons::LEFT, VPAD_LEFT),
        (buttons::RIGHT, VPAD_RIGHT),
        (buttons::UP, VPAD_UP),
        (buttons::DOWN, VPAD_DOWN),
        (buttons::START, VPAD_PLUS),
        (buttons::MINUS, VPAD_MINUS),
        (buttons::HOME, VPAD_HOME),
        (buttons::L, VPAD_L),
        (buttons::R, VPAD_R),
        (buttons::Z, VPAD_ZR),
    ] {
        if k & source != 0 {
            mask |= target;
        }
    }
    for (level, target) in [(pad.triggers[0], VPAD_ZL), (pad.triggers[1], VPAD_ZR)] {
        if level >= ANALOG_PRESS {
            mask |= target;
        }
    }
    mask
}

/// One stick axis: the centered byte as the GamePad's -1 to 1. Each half has
/// its own scale, so the ends reach exactly -1 and 1 while every byte keeps
/// its own step.
fn axis(byte: u8) -> f32 {
    let d = f32::from(byte) - 128.0;
    if d < 0.0 { d / 128.0 } else { d / 127.0 }
}

fn put_u32(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_be_bytes());
}

fn put_floats(out: &mut [u8], at: usize, values: &[f32]) {
    for (i, value) in values.iter().enumerate() {
        put_u32(out, at + 4 * i, value.to_bits());
    }
}

fn put_u16(out: &mut [u8], at: usize, value: u16) {
    out[at..at + 2].copy_from_slice(&value.to_be_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u32_at(bytes: &[u8], at: usize) -> u32 {
        u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap())
    }
    fn u16_at(bytes: &[u8], at: usize) -> u16 {
        u16::from_be_bytes(bytes[at..at + 2].try_into().unwrap())
    }
    fn f32_at(bytes: &[u8], at: usize) -> f32 {
        f32::from_bits(u32_at(bytes, at))
    }
    fn pressed(buttons: u16) -> Input {
        Input {
            pad: Pad {
                buttons,
                ..Pad::default()
            },
            ..Input::default()
        }
    }
    /// Hold, trigger and release.
    fn edges(status: &[u8; SIZE]) -> [u32; 3] {
        [HOLD, TRIGGER, RELEASE].map(|at| u32_at(status, at))
    }
    fn mask(input: Input) -> u32 {
        let pad = GamePad {
            input,
            ..GamePad::default()
        };
        pad.held()
    }

    #[test]
    fn the_status_is_big_endian_with_each_field_at_its_documented_offset() {
        let mut pad = GamePad::default();
        pad.set(pressed(buttons::B), 0);
        let first = pad.read(0, 1, false);
        assert_eq!(first.len(), 1);
        for at in [TP_NORMAL, TP_FILTERED1, TP_FILTERED2] {
            let point = [0, 2, 4, 6].map(|i| u16_at(&first[0], at + i));
            assert_eq!(point, [0, 0, 0, TP_INVALID]);
        }
        let mut input = pressed(buttons::A);
        input.pad.stick = [180, 128];
        input.pad.c_stick = [128, 100];
        input.touch = Some((1500, 900));
        pad.set(input, PERIOD);
        let status = pad.read(PERIOD * 2, 1, false)[0];
        assert_eq!(edges(&status), [VPAD_A, VPAD_A, VPAD_B]);
        assert_eq!(status[..4], [0, 0, 0x80, 0]);
        assert_eq!(f32_at(&status, LEFT_STICK), 52. / 127.);
        assert_eq!(f32_at(&status, RIGHT_STICK + 4), -28. / 128.);
        for at in [TP_NORMAL, TP_FILTERED1, TP_FILTERED2] {
            assert_eq!(
                [0, 2, 4, 6].map(|i| u16_at(&status, at + i)),
                [1500, 900, 1, 0]
            );
        }
        // At rest: 1 g, flat, and axes that are perpendicular with the length 1.
        let g: f32 = (0..3)
            .map(|i| f32_at(&status, ACCELERATION + 4 * i).powi(2))
            .sum();
        assert_eq!((g, f32_at(&status, MAGNITUDE)), (1., 1.));
        assert_eq!(f32_at(&status, VERTICAL), 1.);
        let axes: Vec<f32> = (0..9).map(|i| f32_at(&status, DIRECTION + 4 * i)).collect();
        for i in 0..3 {
            for j in 0..3 {
                let dot: f32 = (0..3).map(|k| axes[3 * i + k] * axes[3 * j + k]).sum();
                assert_eq!(dot, f32::from(u8::from(i == j)));
            }
        }
        assert_eq!(status[SLIDE_VOLUME..SLIDE_VOLUME + 4], [255, 6, 0, 254]);
        // No motion, no error, no headphones, no magnet.
        for (start, end) in [
            (0x2c, 0x30),
            (0x34, 0x52),
            (0x6a, 0x6c),
            (0x90, 0xa0),
            (0xa4, SIZE),
        ] {
            assert!(status[start..end].iter().all(|b| *b == 0), "{start:x}");
        }
    }

    #[test]
    fn buttons_map_to_the_vpad_bits_of_the_same_name() {
        let mapped = [
            (buttons::A, VPAD_A),
            (buttons::B, VPAD_B),
            (buttons::X, VPAD_X),
            (buttons::Y, VPAD_Y),
            (buttons::LEFT, VPAD_LEFT),
            (buttons::RIGHT, VPAD_RIGHT),
            (buttons::UP, VPAD_UP),
            (buttons::DOWN, VPAD_DOWN),
            (buttons::START, VPAD_PLUS),
            (buttons::MINUS, VPAD_MINUS),
            (buttons::HOME, VPAD_HOME),
            (buttons::L, VPAD_L),
            (buttons::R, VPAD_R),
            (buttons::Z, VPAD_ZR),
            (buttons::C | buttons::TILT, 0),
        ];
        for (source, target) in mapped {
            assert_eq!(mask(pressed(source)), target);
        }
        assert_eq!(mask(pressed(u16::MAX)), 0xff7e);
        for (clicks, target) in [([true, false], 0x40000), ([false, true], 0x20000)] {
            let input = Input {
                clicks,
                ..Input::default()
            };
            assert_eq!(mask(input), target);
        }
        for (triggers, target) in [
            ([0x80, 0], VPAD_ZL),
            ([0, 0x80], VPAD_ZR),
            ([0x7f, 0x7f], 0),
        ] {
            let mut input = Input::default();
            input.pad.triggers = triggers;
            assert_eq!(mask(input), target);
        }
    }

    #[test]
    fn samples_follow_the_emulated_time() {
        let mut pad = GamePad::default();
        pad.set(pressed(buttons::A), 0);
        assert_eq!(pad.read(0, 16, false).len(), 1);
        // A loop until there is nothing new ends, and starts again with time.
        assert!(pad.read(PERIOD - 1, 16, false).is_empty());
        assert_eq!(pad.read(PERIOD, 16, false).len(), 1);
        let mut samples = 0;
        for field in 1..=600u64 {
            let now = PERIOD + field * 1_243_125_000 * 1001 / 60_000;
            let list = pad.read(now, 16, false);
            assert!((3..=4).contains(&list.len()));
            samples += list.len();
        }
        // 180 for each of 10.01 seconds.
        assert!((1801..=1802).contains(&samples), "{samples}");
        assert_eq!(pad.read(u64::MAX / 2, 100, false).len(), 16);
        assert_eq!(pad.read(u64::MAX / 2 + PERIOD * 8, 2, false).len(), 2);
    }

    #[test]
    fn a_press_is_reported_once_and_relative_to_the_last_read() {
        let mut pad = GamePad::default();
        let field = PERIOD * 3;
        pad.read(0, 1, false);
        pad.set(pressed(buttons::A), 1);
        // All samples of a read agree in the loose mode, also those from before.
        for status in pad.read(field, 16, false) {
            assert_eq!(edges(&status), [VPAD_A, VPAD_A, 0]);
        }
        assert_eq!(edges(&pad.read(2 * field, 1, false)[0]), [VPAD_A, 0, 0]);
        pad.set(pressed(buttons::A | buttons::B), 2 * field + 1);
        assert!(pad.read(2 * field + 2, 1, false).is_empty());
        let both = VPAD_A | VPAD_B;
        assert_eq!(edges(&pad.read(3 * field, 1, false)[0]), [both, VPAD_B, 0]);
        pad.set(pressed(0), 3 * field + 1);
        assert_eq!(edges(&pad.read(4 * field, 1, false)[0]), [0, 0, both]);
    }

    #[test]
    fn the_tight_mode_keeps_short_presses() {
        let run = |tight| {
            let mut pad = GamePad::default();
            pad.read(0, 1, tight);
            pad.set(pressed(buttons::A), PERIOD);
            pad.set(pressed(0), 2 * PERIOD);
            pad.read(3 * PERIOD, 16, tight)
                .iter()
                .map(edges)
                .collect::<Vec<_>>()
        };
        assert_eq!(run(true), [[0; 3], [0, 0, VPAD_A], [VPAD_A, VPAD_A, 0]]);
        assert_eq!(run(false), [[0; 3]; 3]);
        // A title with one buffer sees each press once.
        let mut pad = GamePad::default();
        pad.read(0, 1, true);
        pad.set(pressed(buttons::A), 1);
        let read = |pad: &mut GamePad, field: u64| edges(&pad.read(3 * field * PERIOD, 1, true)[0]);
        assert_eq!(read(&mut pad, 1), [VPAD_A, VPAD_A, 0]);
        assert_eq!(read(&mut pad, 2), [VPAD_A, 0, 0]);
        pad.set(pressed(0), 6 * PERIOD + 1);
        assert_eq!(read(&mut pad, 3), [0, 0, VPAD_A]);
        assert_eq!(read(&mut pad, 4), [0; 3]);
    }

    #[test]
    fn held_buttons_repeat() {
        let mut pad = GamePad::default();
        pad.set_repeat(0.5, 0.1);
        pad.set(pressed(buttons::A), 0);
        let second = 1_243_125_000;
        let mut at = vec![];
        for field in 0..=60u64 {
            let status = pad.read(field * second / 60, 1, false)[0];
            assert_eq!(edges(&status)[0] & !VPAD_REPEAT, VPAD_A);
            assert_eq!(edges(&status)[1], if field == 0 { VPAD_A } else { 0 });
            if edges(&status)[0] & VPAD_REPEAT != 0 {
                at.push(field);
            }
        }
        assert_eq!(at, [30, 36, 42, 48, 54, 60]);
        // A new button starts over, and none stops it.
        pad.set(pressed(buttons::A | buttons::B), second + 1);
        for (time, flag) in [(1.4, false), (1.6, true), (1.68, true), (1.69, false)] {
            let status = pad.read((time * second as f64) as u64, 1, false)[0];
            assert_eq!(edges(&status)[0] & VPAD_REPEAT != 0, flag, "{time}");
        }
        pad.set(pressed(0), 3 * second);
        assert_eq!(edges(&pad.read(4 * second, 1, false)[0])[0], 0);
    }

    #[test]
    fn sticks_run_from_minus_one_to_one_and_act_as_a_cross() {
        let mut last = f32::NEG_INFINITY;
        for byte in 0..=255u8 {
            assert!(axis(byte) > last);
            last = axis(byte);
        }
        assert_eq!([0, 128, 255].map(axis), [-1., 0., 1.]);
        let [right, up, left, down] = CROSSES[0];
        for (stick, target) in [
            ([255, 128], right),
            ([128, 255], up),
            ([0, 128], left),
            ([128, 0], down),
            ([230, 230], right | up),
            ([20, 20], left | down),
            ([180, 128], 0),
        ] {
            let mut input = Input::default();
            input.pad.stick = stick;
            assert_eq!(mask(input), target, "{stick:?}");
            input.pad.c_stick = stick;
            // The same directions, four bits lower.
            assert_eq!(mask(input), target | target >> 4);
        }
        // Turned by a quarter, and without diagonals.
        assert_eq!(directions([1., 0.], CROSSES[0], [90., 45., 0.5]), down);
        assert_eq!(directions([0.8, 0.6], CROSSES[0], [0., 40., 0.5]), right);
        assert_eq!(directions([0.2, 0.], CROSSES[0], [0., 45., 0.1]), right);
    }
}
