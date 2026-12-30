//! Synthetic Wii Remote HID report layer, written from the public
//! documentation at https://wiibrew.org/wiki/Wiimote (HID Interface, Status
//! Reporting, Data Reporting, Memory and Registers, Input Features, Feedback
//! Features).
//!
//! `output` receives one output report: the report ID first, no 0xa2 HID
//! prefix. It answers with zero or more input reports, each also starting at
//! the report ID with no 0xa1 prefix (data reads, status, acknowledges).
//! `input` builds the data report of the current reporting mode from a
//! `crate::Pad`. It returns `None` when the data is unchanged in a
//! non-continuous mode and no interleaved half is pending.
//!
//! Assumptions of this synthetic remote, not measurements of hardware:
//! - No extension controller is attached unless the host plugs a Nunchuk in
//!   (see `nunchuk.rs`). Without one, extension register reads answer error
//!   7, writes acknowledge 7, and the extension bytes of reports are zero.
//! - Pad mapping without a Nunchuk: A, B, X, Y, START, Z and the d-pad drive
//!   the matching core buttons (A, B, One, Two, Plus, Home, d-pad). A held L
//!   button or L trigger at least half down is Minus; a held B button or R
//!   trigger at least half down is B. The main stick moves the pointer. The C
//!   stick tilts the accelerometer up to 1 g per axis (+X right, +Y up, +Z
//!   out of the top) and the R trigger adds up to 1 g on Z.
//! - Pad mapping with a Nunchuk: the main stick, C and L (or an L trigger at
//!   least half down) are its stick, C and Z. The C stick points, or tilts
//!   while TILT is held. Z shakes the remote: about 3 g at 6 Hz for two
//!   reports per field. The other core buttons stay in place.
//! - MINUS and HOME press those core buttons in both mappings. C shakes a
//!   remote without a Nunchuk.
//! - The picture of the sensor bar is two dots 200 subpixels apart, symmetric
//!   about the aim. Accelerometer values use the EEPROM calibration block at
//!   0x16, its copy at 0x20, or the fallback.
//! - Factory EEPROM content at 0x00..0x29 is the sample calibration data of
//!   the reference page. Writes to the 0x1700-byte user window persist for
//!   the session.
//! - Speaker and IR camera registers echo what was written. The camera
//!   takes data only while both enables are set, control register 0xb00030
//!   bit 3 is set and the mode register 0xb00033 holds a documented mode
//!   number (1, 3 or 5). The IR slot of the chosen report selects the object
//!   format; empty slots and a camera without data read 0xff.
//! - Rumble and speaker mute are accepted without state; no feedback is
//!   generated. A data read past an accessible range answers an error packet
//!   (error 8 for memory, 7 for the unconnected extension) and stops.
use super::nunchuk::{self, Nunchuk};
use crate::{Pad, buttons};
use serde::{Deserialize, Serialize};

/// Core button bits of the first and second button byte.
const BTN_LEFT: u8 = 0x01;
const BTN_RIGHT: u8 = 0x02;
const BTN_DOWN: u8 = 0x04;
const BTN_UP: u8 = 0x08;
const BTN_PLUS: u8 = 0x10;
const BTN_TWO: u8 = 0x01;
const BTN_ONE: u8 = 0x02;
const BTN_B: u8 = 0x04;
const BTN_A: u8 = 0x08;
const BTN_MINUS: u8 = 0x10;
const BTN_HOME: u8 = 0x80;
/// Analog trigger level that counts as the trigger's button pressed.
pub(super) const ANALOG_PRESS: u8 = 0x80;

/// Result bytes of input report 0x22.
const OK: u8 = 0x00;
const ERR: u8 = 0x03;
const NO_EXTENSION: u8 = 0x07;
const NO_MEMORY: u8 = 0x08;

/// Full battery level returned by the status report.
const BATTERY: u8 = 0xc0;

/// EEPROM window the host can read and write.
const EEPROM_LEN: usize = 0x1700;
/// IR camera register file (0xb00000..=0xb00033) and its key offsets.
const IR_REGS: usize = 0x34;
const IR_CONTROL: usize = 0x30;
const IR_MODE: usize = 0x33;
/// One field's input: the pad and the subpixel the sensor bar centers on.
#[derive(Clone, Copy)]
pub(crate) struct Input {
    pub pad: Pad,
    pub aim: [i32; 2],
    pub nunchuk: bool,
}
impl From<Pad> for Input {
    fn from(pad: Pad) -> Self {
        Self {
            pad,
            aim: crate::wii::camera(pad.stick),
            nunchuk: false,
        }
    }
}
/// Acceleration of a shaking hand in 1/256 g, two reports per entry.
const SHAKE: [i32; 10] = [0, 450, 730, 730, 450, 0, -450, -730, -730, -450];

/// Speaker register file (0xa20000..=0xa20009).
const SPEAKER_REGS: usize = 10;
/// IR object size value and full-mode intensity of a synthetic dot.
const IR_SIZE: u8 = 5;
const IR_INTENSITY: u8 = 0xff;
/// Distance in subpixels between the two synthetic sensor-bar dots.
const BAR_SPAN: i32 = 200;
/// Empty IR slot coordinate, all ones after encoding.
const EMPTY: u16 = 0x3ff;

/// Sample calibration blocks of the reference page: IR reference values at
/// 0x00 (copy at 0x0b) and accelerometer zero point, 1 g values and motor
/// volume at 0x16 (copy at 0x20). Each block ends with its checksum.
const FACTORY_CALIBRATION: [u8; 42] = [
    0xa1, 0xaa, 0x8b, 0x99, 0xae, 0x9e, 0x78, 0x30, 0xa7, 0x74, 0xd3, 0xa1, 0xaa, 0x8b, 0x99, 0xae,
    0x9e, 0x78, 0x30, 0xa7, 0x74, 0xd3, 0x82, 0x82, 0x82, 0x15, 0x9c, 0x9c, 0x9e, 0x38, 0x40, 0x3e,
    0x82, 0x82, 0x82, 0x15, 0x9c, 0x9c, 0x9e, 0x38, 0x40, 0x3e,
];

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Remote {
    eeprom: Vec<u8>,
    ir_regs: Vec<u8>,
    /// Speaker registers, then the extension's. States from before the
    /// extension end after the speaker registers.
    regs: Vec<u8>,
    /// Reporting mode (input report ID) and repeat-unchanged flag.
    mode: u8,
    continuous: bool,
    /// High nibble of the LED byte, speaker enable and the two IR enables.
    leds: u8,
    speaker: bool,
    ir_enable: bool,
    ir_enable2: bool,
    /// Last known core button bytes for status and acknowledge reports.
    buttons: [u8; 2],
    /// Last sent data report for change detection, and the queued second
    /// half of an interleaved 0x3e/0x3f pair.
    last: Option<Vec<u8>>,
    pending: Option<Vec<u8>>,
}

impl Default for Remote {
    fn default() -> Self {
        let mut eeprom = vec![0u8; EEPROM_LEN];
        eeprom[..FACTORY_CALIBRATION.len()].copy_from_slice(&FACTORY_CALIBRATION);
        Self {
            eeprom,
            ir_regs: vec![0; IR_REGS],
            regs: vec![0; SPEAKER_REGS],
            mode: 0x30,
            continuous: false,
            leds: 0,
            speaker: false,
            ir_enable: false,
            ir_enable2: false,
            buttons: [0; 2],
            last: None,
            pending: None,
        }
    }
}

fn checksum(bytes: &[u8]) -> u8 {
    bytes.iter().fold(0x55u8, |sum, &b| sum.wrapping_add(b))
}

/// Accelerometer calibration in 10-bit counts per axis.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Cal {
    zero: [i32; 3],
    span: [i32; 3],
}

impl Cal {
    /// Used when both EEPROM copies fail their checksum.
    const FALLBACK: Self = Self {
        zero: [521, 521, 521],
        span: [106, 105, 111],
    };
    /// A block holds the 0 g bytes, their low bits, the 1 g bytes, their low
    /// bits, a motor volume and the checksum.
    fn parse(block: &[u8]) -> Option<Self> {
        if block.len() != 10 || checksum(&block[..9]) != block[9] {
            return None;
        }
        let low = |bits: u8, axis: usize| ((bits >> (4 - 2 * axis)) & 3) as i32;
        let mut zero = [0; 3];
        let mut span = [0; 3];
        for axis in 0..3 {
            zero[axis] = (block[axis] as i32) << 2 | low(block[3], axis);
            let one = (block[4 + axis] as i32) << 2 | low(block[7], axis);
            span[axis] = one - zero[axis];
        }
        span.iter().all(|&s| s > 0).then_some(Self { zero, span })
    }
}

impl Remote {
    /// Calibration from the first valid EEPROM copy, else the fallback.
    pub(super) fn valid(&self) -> bool {
        self.eeprom.len() == EEPROM_LEN
            && self.ir_regs.len() == IR_REGS
            && [SPEAKER_REGS, SPEAKER_REGS + nunchuk::LEN].contains(&self.regs.len())
            && matches!(self.mode,0x30..=0x37|0x3d..=0x3f)
            && self.pending.iter().chain(&self.last).all(|p| p.len() <= 23)
    }
    fn calibration(&self) -> Cal {
        for at in [0x16usize, 0x20] {
            if let Some(block) = self.eeprom.get(at..at + 10)
                && let Some(cal) = Cal::parse(block)
            {
                return cal;
            }
        }
        Cal::FALLBACK
    }
    fn extension(&mut self) -> Nunchuk<'_> {
        self.regs
            .resize(SPEAKER_REGS + nunchuk::LEN, nunchuk::ABSENT);
        Nunchuk(&mut self.regs[SPEAKER_REGS..])
    }
    /// The Nunchuk needs the host's tables for this session key.
    pub(super) fn wants_session(&self) -> Option<[u8; 16]> {
        let mut copy = self.regs.get(SPEAKER_REGS..)?.to_vec();
        (copy.len() == nunchuk::LEN)
            .then(|| Nunchuk(&mut copy).wanted())
            .flatten()
    }
    pub(super) fn begin_session(&mut self, tables: &[u8; 16]) {
        self.extension().begin_session(tables);
    }
    /// 10-bit accelerometer values: +-1 g tilt from the C stick and 1 g of
    /// gravity on Z, plus up to 1 g more from the R trigger. With a Nunchuk
    /// tilting needs TILT, and the trigger does nothing. `phase` is that of the
    /// shaking hand.
    fn accel(&self, pad: &Pad, nunchuk: bool, phase: usize) -> [u16; 3] {
        let cal = self.calibration();
        let tilt = |axis: usize| {
            let free = !nunchuk || pad.buttons & buttons::TILT != 0;
            i32::from(free) * (pad.c_stick[axis] as i32 - 128) * 2
        };
        let push = i32::from(!nunchuk) * pad.triggers[1] as i32;
        let shake = SHAKE[phase / 2 % SHAKE.len()];
        let g = [tilt(0) + shake, tilt(1), 256 + push + shake];
        let mut out = [0u16; 3];
        for (axis, slot) in out.iter_mut().enumerate() {
            let value = cal.zero[axis] + ((g[axis] * cal.span[axis]) >> 8);
            *slot = value.clamp(0, 1023) as u16;
        }
        out
    }
    /// Subpixel positions of the two tracked sensor-bar dots, or `None` while
    /// the IR camera is not taking data or looks past both of them.
    fn ir(&self, aim: [i32; 2]) -> Option<[(u16, u16); 2]> {
        if !(self.ir_enable
            && self.ir_enable2
            && self.ir_regs[IR_CONTROL] & 0x08 != 0
            && matches!(self.ir_regs[IR_MODE], 1 | 3 | 5))
        {
            return None;
        }
        let half = BAR_SPAN / 2;
        if !(-half..1024 + half).contains(&aim[0]) {
            return None;
        }
        let (x, y) = (aim[0].clamp(0, 1023), aim[1].clamp(0, 767));
        Some([
            ((x - half).clamp(0, 1023) as u16, y as u16),
            ((x + half).clamp(0, 1023) as u16, y as u16),
        ])
    }
    fn sample(&mut self, Input { pad, aim, .. }: Input) -> Sample {
        let phase = self.extension().update(&pad);
        let nunchuk = self.extension().connected();
        Sample {
            buttons: core_buttons(&pad, nunchuk),
            accel: self.accel(&pad, nunchuk, phase),
            ir: self.ir(aim),
            extension: self.extension().stream(),
        }
    }
    /// Set up the extension port before the host talks to the remote.
    pub(super) fn attach(&mut self, nunchuk: bool) {
        self.extension().plug(nunchuk);
    }
    /// Data report of the current mode, if one is due.
    pub(super) fn input(&mut self, input: impl Into<Input>) -> Option<Vec<u8>> {
        let input = input.into();
        let changed = self.extension().plug(input.nunchuk);
        let sample = self.sample(input);
        self.buttons = sample.buttons;
        if changed {
            // Both ways stop data reports until the host sets a mode again.
            self.extension().mute();
            self.last = None;
            self.pending = None;
            return Some(self.status());
        }
        if self.extension().muted() {
            return None;
        }
        if let Some(second) = self.pending.take() {
            return Some(second);
        }
        let interleaved = matches!(self.mode, 0x3e | 0x3f);
        let first = report(&sample, if interleaved { 0x3e } else { self.mode }, false);
        if !self.continuous && self.last.as_deref() == Some(first.as_slice()) {
            return None;
        }
        self.last = Some(first.clone());
        if interleaved {
            self.pending = Some(report(&sample, 0x3f, true));
        }
        Some(first)
    }
    /// Handle one output report (report ID first) and return the input
    /// reports it produces (report ID first): read data, status, acknowledges.
    pub(super) fn output(&mut self, data: &[u8]) -> Vec<Vec<u8>> {
        let Some(&id) = data.first() else {
            return Vec::new();
        };
        let Some(&flags) = data.get(1) else {
            return Vec::new();
        };
        if crate::wii::trace_ipc() {
            eprintln!("remote: output {data:02x?}");
        }
        let mut replies = Vec::new();
        let result = match id {
            // Rumble only; no feedback is generated.
            0x10 => OK,
            0x11 => {
                self.leds = flags & 0xf0;
                OK
            }
            0x12 => match data.get(2) {
                Some(&mode) => self.set_mode(flags & 0x04 != 0, mode),
                None => ERR,
            },
            0x13 => {
                self.ir_enable = flags & 0x04 != 0;
                OK
            }
            0x14 => {
                self.speaker = flags & 0x04 != 0;
                OK
            }
            0x15 => {
                replies.push(self.status());
                OK
            }
            0x16 => self.memory_write(flags & 0x04 != 0, data),
            0x17 => match (address(data), data.get(5..7)) {
                (Some(addr), Some(len)) => {
                    let len = u16::from_be_bytes([len[0], len[1]]);
                    replies = self.memory_read(flags & 0x04 != 0, addr, len);
                    OK
                }
                _ => ERR,
            },
            // Speaker data and speaker mute: accepted, no sound is produced.
            0x18 | 0x19 => OK,
            0x1a => {
                self.ir_enable2 = flags & 0x04 != 0;
                OK
            }
            _ => ERR,
        };
        // Memory writes always return a result, including IR and speaker setup.
        if id == 0x16 || flags & 0x02 != 0 {
            replies.push(vec![0x22, self.buttons[0], self.buttons[1], id, result]);
        }
        replies
    }
    fn set_mode(&mut self, continuous: bool, mode: u8) -> u8 {
        if !matches!(mode, 0x30..=0x37 | 0x3d..=0x3f) {
            return ERR;
        }
        self.mode = mode;
        self.continuous = continuous;
        self.extension().resume();
        self.last = None;
        self.pending = None;
        OK
    }
    fn status(&mut self) -> Vec<u8> {
        // Battery-low (bit 0) stays clear.
        let mut flags = self.leds;
        if self.extension().connected() {
            flags |= 0x02;
        }
        if self.speaker {
            flags |= 0x04;
        }
        if self.ir_enable && self.ir_enable2 {
            flags |= 0x08;
        }
        vec![0x20, self.buttons[0], self.buttons[1], flags, 0, 0, BATTERY]
    }
    /// Output report 0x16: write memory, or registers when bit 2 is set.
    fn memory_write(&mut self, regs: bool, data: &[u8]) -> u8 {
        let Some(addr) = address(data) else {
            return ERR;
        };
        let (Some(&size), Some(payload)) = (data.get(5), data.get(6..)) else {
            return ERR;
        };
        let size = (size as usize).min(16);
        if payload.len() < size {
            return ERR;
        }
        self.write(regs, addr, &payload[..size])
    }
    fn write(&mut self, regs: bool, addr: u32, bytes: &[u8]) -> u8 {
        let at = (addr & 0xffff) as usize;
        if !regs {
            return match at
                .checked_add(bytes.len())
                .and_then(|end| self.eeprom.get_mut(at..end))
            {
                Some(dst) => {
                    dst.copy_from_slice(bytes);
                    OK
                }
                None => NO_MEMORY,
            };
        }
        let table = match (addr >> 16) as u8 & 0xfe {
            0xa2 => &mut self.regs[..SPEAKER_REGS],
            0xb0 => &mut self.ir_regs[..],
            0xa4 if self.extension().connected() => {
                self.extension().write(at, bytes);
                return OK;
            }
            0xa4 | 0xa6 => return NO_EXTENSION,
            _ => return NO_MEMORY,
        };
        match at
            .checked_add(bytes.len())
            .and_then(|end| table.get_mut(at..end))
        {
            Some(dst) => {
                dst.copy_from_slice(bytes);
                OK
            }
            None => NO_MEMORY,
        }
    }
    /// Output report 0x17: up to 16 data bytes per 0x21 packet.
    fn memory_read(&mut self, regs: bool, addr: u32, len: u16) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < len as usize {
            let n = (len as usize - off).min(16);
            let at = addr.wrapping_add(off as u32);
            let mut packet = vec![0u8; 22];
            packet[0] = 0x21;
            packet[1] = self.buttons[0];
            packet[2] = self.buttons[1];
            packet[4] = (at >> 8) as u8;
            packet[5] = at as u8;
            if regs && (addr >> 16) as u8 & 0xfe == 0xa4 && self.extension().connected() {
                packet[3] = (n as u8 - 1) << 4;
                self.extension()
                    .read(at as usize & 0xffff, &mut packet[6..6 + n]);
                out.push(packet);
                off += n;
                continue;
            }
            match self.region(regs, at) {
                Ok((source, start)) => {
                    let count = (source.len() - start).min(n);
                    packet[3] = (count as u8 - 1) << 4;
                    packet[6..6 + count].copy_from_slice(&source[start..start + count]);
                    out.push(packet);
                }
                Err(error) => {
                    packet[3] = error;
                    out.push(packet);
                    break;
                }
            }
            off += n;
        }
        out
    }
    /// Readable bytes at `addr` as `(source, index)`, or an error nibble.
    fn region(&self, regs: bool, addr: u32) -> Result<(&[u8], usize), u8> {
        let at = (addr & 0xffff) as usize;
        if !regs {
            return if at < self.eeprom.len() {
                Ok((&self.eeprom, at))
            } else {
                Err(NO_MEMORY)
            };
        }
        let table = match (addr >> 16) as u8 & 0xfe {
            0xa2 => &self.regs[..SPEAKER_REGS],
            0xb0 => &self.ir_regs[..],
            0xa4 | 0xa6 => return Err(NO_EXTENSION),
            _ => return Err(NO_MEMORY),
        };
        if at < table.len() {
            Ok((table, at))
        } else {
            Err(NO_MEMORY)
        }
    }
}

/// Address field of reports 0x16 and 0x17: three big-endian bytes.
fn address(data: &[u8]) -> Option<u32> {
    let b = data.get(2..5)?;
    Some(u32::from_be_bytes([0, b[0], b[1], b[2]]))
}

/// Map the GameCube-style pad onto the two core button bytes.
fn core_buttons(pad: &Pad, nunchuk: bool) -> [u8; 2] {
    let k = pad.buttons;
    let mut first = 0u8;
    let mut second = 0u8;
    if k & buttons::LEFT != 0 {
        first |= BTN_LEFT;
    }
    if k & buttons::RIGHT != 0 {
        first |= BTN_RIGHT;
    }
    if k & buttons::DOWN != 0 {
        first |= BTN_DOWN;
    }
    if k & buttons::UP != 0 {
        first |= BTN_UP;
    }
    if k & buttons::START != 0 {
        first |= BTN_PLUS;
    }
    if k & buttons::X != 0 {
        second |= BTN_ONE;
    }
    if k & buttons::Y != 0 {
        second |= BTN_TWO;
    }
    if k & buttons::A != 0 {
        second |= BTN_A;
    }
    if k & buttons::B != 0 || pad.triggers[1] >= ANALOG_PRESS {
        second |= BTN_B;
    }
    let trigger = k & buttons::L != 0 || pad.triggers[0] >= ANALOG_PRESS;
    if k & buttons::MINUS != 0 || trigger && !nunchuk {
        second |= BTN_MINUS;
    }
    if k & buttons::HOME != 0 || k & buttons::Z != 0 && !nunchuk {
        second |= BTN_HOME;
    }
    [first, second]
}

/// Everything one data report is built from.
struct Sample {
    buttons: [u8; 2],
    accel: [u16; 3],
    ir: Option<[(u16, u16); 2]>,
    /// Extension bytes from register 8 on, zero past the controller's own.
    extension: [u8; 21],
}

/// Basic mode, 10 bytes: two 5-byte pairs of (X, Y) 10-bit positions.
fn ir_basic(ir: Option<&[(u16, u16); 2]>) -> [u8; 10] {
    let mut out = [0u8; 10];
    let coord = |i: usize| {
        ir.and_then(|dots| dots.get(i).copied())
            .unwrap_or((EMPTY, EMPTY))
    };
    for pair in 0..2 {
        let (x1, y1) = coord(2 * pair);
        let (x2, y2) = coord(2 * pair + 1);
        let at = 5 * pair;
        out[at] = x1 as u8;
        out[at + 1] = y1 as u8;
        out[at + 2] =
            (((y1 >> 8 & 3) << 6) | ((x1 >> 8 & 3) << 4) | ((y2 >> 8 & 3) << 2) | (x2 >> 8 & 3))
                as u8;
        out[at + 3] = x2 as u8;
        out[at + 4] = y2 as u8;
    }
    out
}

/// Extended mode, 12 bytes: three bytes per object with its size. Slots
/// beyond the two tracked dots stay 0xff.
fn ir_extended(ir: Option<&[(u16, u16); 2]>) -> [u8; 12] {
    let mut out = [0xffu8; 12];
    if let Some(dots) = ir {
        for (i, &(x, y)) in dots.iter().enumerate() {
            let at = 3 * i;
            out[at] = x as u8;
            out[at + 1] = y as u8;
            out[at + 2] = (((y >> 8 & 3) << 6) | ((x >> 8 & 3) << 4) | IR_SIZE as u16) as u8;
        }
    }
    out
}

/// Full mode, 36 bytes: nine bytes per object, two objects per 0x3e/0x3f
/// report, with the bounding box in 128x96 sensor pixels and an intensity.
fn ir_full(ir: Option<&[(u16, u16); 2]>) -> [u8; 36] {
    let mut out = [0xffu8; 36];
    if let Some(dots) = ir {
        for (i, &(x, y)) in dots.iter().enumerate() {
            let at = 9 * i;
            let sx = (x >> 3) as i32;
            let sy = (y >> 3) as i32;
            let clamp = |v: i32, max: i32| v.clamp(0, max) as u8;
            out[at] = x as u8;
            out[at + 1] = y as u8;
            out[at + 2] = (((y >> 8 & 3) << 6) | ((x >> 8 & 3) << 4) | IR_SIZE as u16) as u8;
            out[at + 3] = clamp(sx - 2, 127);
            out[at + 4] = clamp(sy - 2, 95);
            out[at + 5] = clamp(sx + 2, 127);
            out[at + 6] = clamp(sy + 2, 95);
            out[at + 7] = 0;
            out[at + 8] = IR_INTENSITY;
        }
    }
    out
}

/// One data report of `id` for `sample`. `second` selects the 0x3f half of
/// an interleaved pair (Y acceleration, Z bits 3:0, IR objects 3 and 4).
fn report(sample: &Sample, id: u8, second: bool) -> Vec<u8> {
    let [x, y, z] = sample.accel;
    let [b0, b1] = sample.buttons;
    // Every format fills its report up with extension bytes.
    let extend = |mut v: Vec<u8>, len: usize| {
        v.extend_from_slice(&sample.extension[..len - v.len()]);
        v
    };
    let ax = (x >> 2) as u8;
    let ay = (y >> 2) as u8;
    let az = (z >> 2) as u8;
    // Accelerometer LSBs ride in the unused button bits: X<1:0> in the first
    // byte, Z<1> and Y<1> in the second.
    let lsb = || {
        (
            b0 | (((x & 3) as u8) << 5),
            b1 | ((((z >> 1) & 1) as u8) << 6) | ((((y >> 1) & 1) as u8) << 5),
        )
    };
    match id {
        0x30 => vec![0x30, b0, b1],
        0x31 => {
            let (b0, b1) = lsb();
            vec![0x31, b0, b1, ax, ay, az]
        }
        0x32 => extend(vec![0x32, b0, b1], 11),
        0x33 => {
            let (b0, b1) = lsb();
            let mut v = vec![0x33, b0, b1, ax, ay, az];
            v.extend_from_slice(&ir_extended(sample.ir.as_ref()));
            v
        }
        0x34 => extend(vec![0x34, b0, b1], 22),
        0x35 => {
            let (b0, b1) = lsb();
            extend(vec![0x35, b0, b1, ax, ay, az], 22)
        }
        0x36 => {
            let mut v = vec![0x36, b0, b1];
            v.extend_from_slice(&ir_basic(sample.ir.as_ref()));
            extend(v, 22)
        }
        0x37 => {
            let (b0, b1) = lsb();
            let mut v = vec![0x37, b0, b1, ax, ay, az];
            v.extend_from_slice(&ir_basic(sample.ir.as_ref()));
            extend(v, 22)
        }
        0x3d => extend(vec![0x3d], 22),
        0x3e | 0x3f => {
            let full = ir_full(sample.ir.as_ref());
            let (id, byte, low, high) = if second {
                (0x3f, ay, 0u8, 2u8)
            } else {
                (0x3e, ax, 4, 6)
            };
            let b0 = b0 | (((az >> low) & 3) << 5);
            let b1 = b1 | (((az >> high) & 3) << 5);
            let mut v = vec![id, b0, b1, byte];
            let half = if second { &full[18..] } else { &full[..18] };
            v.extend_from_slice(half);
            v
        }
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sensitivity blocks of the Wii level 3 setting from the reference page.
    const WII_LEVEL_3: [u8; 9] = [0x02, 0x00, 0x00, 0x71, 0x01, 0x00, 0xaa, 0x00, 0x64];
    const WII_LEVEL_3_BLOCK2: [u8; 2] = [0x63, 0x03];

    fn with_buttons(buttons: u16) -> Pad {
        Pad {
            buttons,
            ..Pad::default()
        }
    }

    fn write_memory(
        r: &mut Remote,
        regs: bool,
        addr: u32,
        bytes: &[u8],
        ack: bool,
    ) -> Vec<Vec<u8>> {
        let flags = (if regs { 0x04 } else { 0 }) | (if ack { 0x02 } else { 0 });
        let mut out = vec![
            0x16,
            flags,
            (addr >> 16) as u8,
            (addr >> 8) as u8,
            addr as u8,
            bytes.len() as u8,
        ];
        out.extend_from_slice(bytes);
        out.resize(22, 0);
        r.output(&out)
    }

    fn read_memory(r: &mut Remote, regs: bool, addr: u32, len: u16) -> Vec<Vec<u8>> {
        let flags = if regs { 0x04 } else { 0 };
        let len = len.to_be_bytes();
        r.output(&[
            0x17,
            flags,
            (addr >> 16) as u8,
            (addr >> 8) as u8,
            addr as u8,
            len[0],
            len[1],
        ])
    }

    /// The documented camera setup with the Wii level 3 sensitivity.
    fn enable_ir(r: &mut Remote, mode: u8) {
        assert!(r.output(&[0x13, 0x04]).is_empty());
        assert!(r.output(&[0x1a, 0x04]).is_empty());
        assert_eq!(
            write_memory(r, true, 0x00b0_0030, &[0x08], false),
            vec![vec![0x22, 0, 0, 0x16, OK]]
        );
        assert_eq!(
            write_memory(r, true, 0x00b0_0000, &WII_LEVEL_3, false),
            vec![vec![0x22, 0, 0, 0x16, OK]]
        );
        assert_eq!(
            write_memory(r, true, 0x00b0_001a, &WII_LEVEL_3_BLOCK2, false),
            vec![vec![0x22, 0, 0, 0x16, OK]]
        );
        assert_eq!(
            write_memory(r, true, 0x00b0_0033, &[mode], false),
            vec![vec![0x22, 0, 0, 0x16, OK]]
        );
        assert_eq!(
            write_memory(r, true, 0x00b0_0030, &[0x08], false),
            vec![vec![0x22, 0, 0, 0x16, OK]]
        );
    }

    #[test]
    fn status_reports_leds_and_enable_flags() {
        let mut r = Remote::default();
        assert!(r.output(&[0x11, 0x20]).is_empty());
        let status = read_status(&mut r);
        assert_eq!(status, [0x20, 0x00, 0x00, 0x20, 0x00, 0x00, BATTERY]);
        // Speaker enable and both IR enables set their flag bits.
        r.output(&[0x14, 0x04]);
        r.output(&[0x13, 0x04]);
        r.output(&[0x1a, 0x04]);
        assert_eq!(read_status(&mut r)[3], 0x20 | 0x04 | 0x08);
        // Clearing one enable clears its bit.
        r.output(&[0x13, 0x00]);
        assert_eq!(read_status(&mut r)[3], 0x20 | 0x04);
        // Status carries the current buttons once a data report was built.
        r.output(&[0x12, 0x04, 0x30]);
        r.input(with_buttons(buttons::A));
        assert_eq!(read_status(&mut r)[1..3], [0x00, BTN_A]);
    }

    fn read_status(r: &mut Remote) -> [u8; 7] {
        let replies = r.output(&[0x15, 0x00]);
        assert_eq!(replies.len(), 1);
        replies[0].as_slice().try_into().unwrap()
    }

    #[test]
    fn pad_buttons_map_to_core_button_bits() {
        let mut r = Remote::default();
        assert!(r.output(&[0x12, 0x04, 0x30]).is_empty());
        let all = buttons::LEFT
            | buttons::RIGHT
            | buttons::DOWN
            | buttons::UP
            | buttons::START
            | buttons::X
            | buttons::Y
            | buttons::A
            | buttons::B
            | buttons::Z
            | buttons::L;
        assert_eq!(r.input(with_buttons(all)), Some(vec![0x30, 0x1f, 0x9f]));
        assert_eq!(r.input(Pad::default()), Some(vec![0x30, 0x00, 0x00]));
        // Half-pressed analog triggers act as the digital buttons.
        let triggers = Pad {
            triggers: [0x80, 0x7f],
            ..Pad::default()
        };
        assert_eq!(r.input(triggers), Some(vec![0x30, 0x00, BTN_MINUS]));
        let triggers = Pad {
            triggers: [0x00, 0x80],
            ..Pad::default()
        };
        assert_eq!(r.input(triggers), Some(vec![0x30, 0x00, BTN_B]));
    }

    #[test]
    fn data_reports_follow_the_continuous_flag() {
        let mut r = Remote::default();
        // Power-up mode 0x30 reports only when the data changes.
        assert_eq!(r.input(Pad::default()), Some(vec![0x30, 0x00, 0x00]));
        assert_eq!(r.input(Pad::default()), None);
        assert_eq!(
            r.input(with_buttons(buttons::A)),
            Some(vec![0x30, 0x00, BTN_A])
        );
        assert_eq!(r.input(with_buttons(buttons::A)), None);
        // Continuous reporting repeats the same state.
        assert!(r.output(&[0x12, 0x04, 0x30]).is_empty());
        assert_eq!(r.input(Pad::default()), Some(vec![0x30, 0x00, 0x00]));
        assert_eq!(r.input(Pad::default()), Some(vec![0x30, 0x00, 0x00]));
        // A mode change starts the new mode over.
        assert!(r.output(&[0x12, 0x00, 0x30]).is_empty());
        assert_eq!(r.input(Pad::default()), Some(vec![0x30, 0x00, 0x00]));
        assert_eq!(r.input(Pad::default()), None);
    }

    #[test]
    fn mode_reports_have_the_documented_sizes() {
        let mut r = Remote::default();
        for (mode, len) in [
            (0x30, 3),
            (0x31, 6),
            (0x32, 11),
            (0x33, 18),
            (0x34, 22),
            (0x35, 22),
            (0x36, 22),
            (0x37, 22),
            (0x3d, 22),
            (0x3e, 22),
            (0x3f, 22),
        ] {
            assert!(r.output(&[0x12, 0x04, mode]).is_empty());
            let report = r.input(Pad::default()).expect("continuous mode reports");
            assert_eq!(report[0], if mode == 0x3f { 0x3e } else { mode });
            assert_eq!(report.len(), len);
        }
        // 0x3d carries extension bytes only, all zero without an extension.
        assert!(r.output(&[0x12, 0x04, 0x3d]).is_empty());
        let mut expect = vec![0x3d];
        expect.resize(22, 0);
        assert_eq!(r.input(Pad::default()), Some(expect));
    }

    #[test]
    fn acknowledge_reports_results_only_when_requested() {
        let mut r = Remote::default();
        // Mode change with the acknowledge bit set.
        assert_eq!(
            r.output(&[0x12, 0x06, 0x31]),
            vec![vec![0x22, 0x00, 0x00, 0x12, OK]]
        );
        // An unsupported mode is refused and the old mode stays.
        assert_eq!(
            r.output(&[0x12, 0x06, 0x38]),
            vec![vec![0x22, 0x00, 0x00, 0x12, ERR]]
        );
        let report = r.input(Pad::default()).expect("continuous reporting");
        assert_eq!(report[0], 0x31);
        // A missing mode byte is a general error.
        assert_eq!(
            r.output(&[0x12, 0x02]),
            vec![vec![0x22, 0x00, 0x00, 0x12, ERR]]
        );
        // The acknowledge carries the current buttons.
        assert!(r.output(&[0x12, 0x00, 0x30]).is_empty());
        r.input(with_buttons(buttons::A));
        assert_eq!(
            r.output(&[0x11, 0x12]),
            vec![vec![0x22, 0x00, BTN_A, 0x11, OK]]
        );
        // Unknown report ids answer error 3 when an acknowledge is asked.
        assert_eq!(
            r.output(&[0x1f, 0x02]),
            vec![vec![0x22, 0x00, BTN_A, 0x1f, ERR]]
        );
        // Short or empty reports produce nothing.
        assert!(r.output(&[]).is_empty());
        assert!(r.output(&[0x11]).is_empty());
    }

    #[test]
    fn accelerometer_uses_the_eeprom_calibration() {
        let r = Remote::default();
        assert_eq!(r.accel(&Pad::default(), false, 0), [521, 521, 632]);
        // +-1 g on X from the C stick: the 1 g span is 106 counts.
        let tilt = Pad {
            c_stick: [255, 128],
            ..Pad::default()
        };
        assert_eq!(r.accel(&tilt, false, 0), [626, 521, 632]);
        let tilt = Pad {
            c_stick: [0, 0],
            ..Pad::default()
        };
        assert_eq!(r.accel(&tilt, false, 0), [415, 416, 632]);
        // The R trigger adds up to 1 g on Z.
        let shake = Pad {
            triggers: [0, 255],
            ..Pad::default()
        };
        assert_eq!(r.accel(&shake, false, 0)[2], 742);
        assert_eq!(r.accel(&shake, true, 0)[2], 632);
        // A shaking hand moves the remote with and without a Nunchuk.
        for nunchuk in [false, true] {
            assert_eq!(r.accel(&Pad::default(), nunchuk, 4), [823, 521, 948]);
        }
    }

    #[test]
    fn calibration_checksums_fall_back_to_the_copy_then_defaults() {
        let mut r = Remote::default();
        let copy = Cal::parse(&r.eeprom[0x20..0x2a]).unwrap();
        assert_eq!(r.calibration(), copy);
        // Corrupt the first copy: the duplicate at 0x20 still applies.
        r.eeprom[0x17] ^= 0x01;
        assert_eq!(r.calibration(), copy);
        // Corrupt the duplicate too: the fixed fallback applies.
        r.eeprom[0x21] ^= 0x01;
        assert_eq!(r.calibration(), Cal::FALLBACK);
        // A calibration written through report 0x16 takes effect at once.
        let mut block = [0x80u8, 0x80, 0x80, 0x00, 0x90, 0x90, 0x90, 0x00, 0x40, 0];
        block[9] = checksum(&block[..9]);
        assert_eq!(write_memory(&mut r, false, 0x16, &block, true).len(), 1);
        assert_eq!(r.accel(&Pad::default(), false, 0), [512, 512, 576]);
    }

    #[test]
    fn memory_writes_read_back_in_sixteen_byte_packets() {
        let mut r = Remote::default();
        let first: Vec<u8> = (0u8..16).collect();
        assert_eq!(
            write_memory(&mut r, false, 0, &first, true),
            vec![vec![0x22, 0x00, 0x00, 0x16, OK]]
        );
        assert_eq!(
            write_memory(&mut r, false, 0x10, &[16, 17, 18, 19], true),
            vec![vec![0x22, 0x00, 0x00, 0x16, OK]]
        );
        // Reading 20 bytes gives 16 then 4, with increasing addresses.
        let packets = read_memory(&mut r, false, 0, 20);
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0][..6], [0x21, 0x00, 0x00, 0xf0, 0x00, 0x00]);
        assert_eq!(packets[0][6..22], first[..]);
        assert_eq!(packets[1][..6], [0x21, 0x00, 0x00, 0x30, 0x00, 0x10]);
        assert_eq!(packets[1][6..10], [16, 17, 18, 19]);
        assert!(packets[1][10..22].iter().all(|&b| b == 0));
        // The factory accelerometer calibration reads back unchanged.
        let packets = read_memory(&mut r, false, 0x16, 10);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0][3], 0x90);
        assert_eq!(packets[0][6..16], FACTORY_CALIBRATION[0x16..0x20]);
        // Memory writes acknowledge even with bit 1 clear.
        assert_eq!(
            write_memory(&mut r, false, 0x20, &[0x55], false),
            vec![vec![0x22, 0, 0, 0x16, OK]]
        );
    }

    #[test]
    fn reads_report_error_nibbles_for_missing_memory_and_extension() {
        let mut r = Remote::default();
        // The EEPROM window ends at 0x16ff: 0x1700 answers error 8.
        let packets = read_memory(&mut r, false, 0x1700, 2);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0][3], NO_MEMORY);
        assert_eq!(packets[0][4..6], [0x17, 0x00]);
        assert!(packets[0][6..22].iter().all(|&b| b == 0));
        // A read that starts inside and crosses the end is cut short.
        let packets = read_memory(&mut r, false, 0x16f8, 16);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0][3], 0x70);
        assert_eq!(packets[0][4..6], [0x16, 0xf8]);
        assert!(packets[0][6..22].iter().all(|&b| b == 0));
        // Nothing is attached to the extension port: reads and writes
        // answer error 7, missing registers error 8.
        let packets = read_memory(&mut r, true, 0x00a4_00f0, 1);
        assert_eq!(packets[0][3], NO_EXTENSION);
        assert_eq!(
            write_memory(&mut r, true, 0x00a4_00f0, &[0x55], true),
            vec![vec![0x22, 0x00, 0x00, 0x16, NO_EXTENSION]]
        );
        let packets = read_memory(&mut r, true, 0x00b0_0034, 1);
        assert_eq!(packets[0][3], NO_MEMORY);
        assert_eq!(
            write_memory(&mut r, false, 0x1700, &[0x55], true),
            vec![vec![0x22, 0x00, 0x00, 0x16, NO_MEMORY]]
        );
        assert_eq!(
            write_memory(&mut r, true, 0x00c0_0000, &[0x55], true),
            vec![vec![0x22, 0x00, 0x00, 0x16, NO_MEMORY]]
        );
    }

    #[test]
    fn register_writes_echo_through_register_reads() {
        let mut r = Remote::default();
        assert_eq!(
            write_memory(&mut r, true, 0x00b0_0000, &WII_LEVEL_3, false),
            vec![vec![0x22, 0, 0, 0x16, OK]]
        );
        let packets = read_memory(&mut r, true, 0x00b0_0000, 9);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0][3], 0x80);
        assert_eq!(packets[0][6..15], WII_LEVEL_3[..]);
        assert_eq!(
            write_memory(
                &mut r,
                true,
                0x00a2_0001,
                &[0x00, 0x40, 0x70, 0x17, 0x60],
                false
            ),
            vec![vec![0x22, 0, 0, 0x16, OK]]
        );
        let packets = read_memory(&mut r, true, 0x00a2_0001, 5);
        assert_eq!(packets[0][6..11], [0x00, 0x40, 0x70, 0x17, 0x60]);
        // Peripheral mirroring ignores the low bit of the top byte.
        let packets = read_memory(&mut r, true, 0x00b1_0000, 9);
        assert_eq!(packets[0][6..15], WII_LEVEL_3[..]);
    }

    #[test]
    fn ir_data_appears_only_after_the_camera_setup() {
        let mut r = Remote::default();
        assert!(r.output(&[0x12, 0x04, 0x33]).is_empty());
        // Mode 0x33 expects the 12-byte extended format: all slots empty.
        let report = r.input(Pad::default()).unwrap();
        assert_eq!(report.len(), 18);
        assert!(report[6..].iter().all(|&b| b == 0xff));
        // Both enables alone are not enough.
        r.output(&[0x13, 0x04]);
        r.output(&[0x1a, 0x04]);
        assert!(
            r.input(Pad::default()).unwrap()[6..]
                .iter()
                .all(|&b| b == 0xff)
        );
        // The documented setup with camera mode 3 (extended) tracks the bar:
        // two dots 200 subpixels apart around the centred pointer (512, 384).
        enable_ir(&mut r, 3);
        let report = r.input(Pad::default()).unwrap();
        assert_eq!(report.len(), 18);
        assert_eq!(
            report[6..],
            [
                0x9c, 0x80, 0x55, 0x64, 0x80, 0x65, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff
            ]
        );
        // One dot stays in view at the edge, none far beside it.
        for (x, seen) in [(1100, true), (1124, false), (-100, true), (-101, false)] {
            let dots = r.ir([x, 384]);
            assert_eq!(dots.is_some(), seen, "{x}");
        }
        // Turning an enable off empties the slots again.
        r.output(&[0x1a, 0x00]);
        assert!(
            r.input(Pad::default()).unwrap()[6..]
                .iter()
                .all(|&b| b == 0xff)
        );
    }

    #[test]
    fn ir_basic_and_full_formats_follow_the_stick() {
        let mut r = Remote::default();
        enable_ir(&mut r, 1);
        assert!(r.output(&[0x12, 0x04, 0x36]).is_empty());
        // Stick far left: pointer (0, 384), dots clamp to x = 0 and 100.
        let moved = Pad {
            stick: [0, 128],
            ..Pad::default()
        };
        let report = r.input(moved).unwrap();
        assert_eq!(report.len(), 22);
        assert_eq!(report[3..8], [0x00, 0x80, 0x44, 0x64, 0x80]);
        assert!(report[8..13].iter().all(|&b| b == 0xff));
        assert!(report[13..22].iter().all(|&b| b == 0));

        // Full format in the interleaved mode: objects 1 and 2 in the 0x3e
        // half with their bounding boxes, objects 3 and 4 empty in 0x3f.
        let mut r = Remote::default();
        enable_ir(&mut r, 5);
        assert!(r.output(&[0x12, 0x00, 0x3e]).is_empty());
        let first = r.input(Pad::default()).unwrap();
        assert_eq!(first[0], 0x3e);
        assert_eq!(first.len(), 22);
        assert_eq!(first[4..13], [0x9c, 0x80, 0x55, 49, 46, 53, 50, 0, 0xff]);
        assert_eq!(first[13..22], [0x64, 0x80, 0x65, 74, 46, 78, 50, 0, 0xff]);
        let second = r.input(Pad::default()).unwrap();
        assert_eq!(second[0], 0x3f);
        assert_eq!(second.len(), 22);
        assert!(second[4..].iter().all(|&b| b == 0xff));
        assert_eq!(r.input(Pad::default()), None);
    }

    #[test]
    fn register_writes_always_acknowledge() {
        let mut r = Remote::default();
        assert_eq!(
            r.output(&[0x16, 4, 0xb0, 0, 0x30, 1, 1]),
            vec![vec![0x22, 0, 0, 0x16, 0]]
        );
    }
    #[test]
    fn interleaved_reports_alternate_and_pack_the_z_axis() {
        let mut r = Remote::default();
        assert!(r.output(&[0x12, 0x00, 0x3e]).is_empty());
        // At rest Z is 632 (0x278), its report byte 0x9e: the 0x3e half
        // carries bits 7:4 in the button bytes, the 0x3f half bits 3:0.
        let first = r.input(Pad::default()).unwrap();
        assert_eq!(first[..4], [0x3e, 0x20, 0x40, 0x82]);
        let second = r.input(Pad::default()).unwrap();
        assert_eq!(second[..4], [0x3f, 0x40, 0x60, 0x82]);
        // Unchanged data: nothing more is due.
        assert_eq!(r.input(Pad::default()), None);
        // In continuous mode both halves repeat alternately.
        assert!(r.output(&[0x12, 0x04, 0x3e]).is_empty());
        let ids: Vec<u8> = (0..4)
            .map(|_| r.input(Pad::default()).unwrap()[0])
            .collect();
        assert_eq!(ids, [0x3e, 0x3f, 0x3e, 0x3f]);
    }

    #[test]
    fn speaker_and_rumble_reports_are_accepted() {
        let mut r = Remote::default();
        assert!(r.output(&[0x10, 0x01]).is_empty());
        assert!(r.output(&[0x14, 0x04]).is_empty());
        assert!(r.output(&[0x19, 0x04]).is_empty());
        let mut data = vec![0x18, 0x02 | (4 << 3), 1, 2, 3, 4];
        data.resize(22, 0);
        assert_eq!(r.output(&data), vec![vec![0x22, 0x00, 0x00, 0x18, OK]]);
        assert_eq!(
            r.output(&[0x19, 0x06]),
            vec![vec![0x22, 0x00, 0x00, 0x19, OK]]
        );
    }
}
