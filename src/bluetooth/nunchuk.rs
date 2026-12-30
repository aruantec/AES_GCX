//! Synthetic Nunchuk behind the Wii Remote's extension registers, written
//! from https://wiibrew.org/wiki/Wiimote/Extension_Controllers and its page
//! on the Nunchuk.
//!
//! Assumptions, not measurements of hardware:
//! - The 16 calibration bytes at 0x20 (copy at 0x30) hold the accelerometer's
//!   zero and 1 g values as in the remote's own block, then maximum, minimum
//!   and center per stick axis, and two sums seeded with 0x55 and 0xaa. The
//!   order is that of https://raw.org/software/drivers/nintendo-nunchuk-driver/
//! - The stick covers 35..=228 by 27..=220 around 128. The Nunchuk itself
//!   rests level: 1 g on Z.
//! - Public documents give the two tables of an encrypted session only for a
//!   key of zeros, where every entry is 0x97. For another key the Nunchuk
//!   uses the tables which the host itself derived. Black-box measurements
//!   of three retail titles found one copy of the key in guest memory with
//!   eight added and eight XORed bytes right behind it. They are the only
//!   neighbors that decode the calibration block as sent, and the host keeps
//!   its decoded copy next to them. No derivation is implemented here.
use super::hid::ANALOG_PRESS;
use crate::{Pad, buttons};

/// Register bytes, then the connection, the mute flag, the shake phase and
/// the session with its tables.
pub(super) const LEN: usize = 256 + 4 + 16;
/// Fills the storage of a state without an extension.
pub(super) const ABSENT: u8 = 0;
const CONNECTED: usize = 256;
const MUTED: usize = 257;
const PHASE: usize = 258;
const SESSION: usize = 259;
/// Bytes the host adds, then those it XORs before.
const TABLES: usize = 260;
const PLUGGED: u8 = 1;

const DATA: usize = 0x08;
const CALIBRATION: usize = 0x20;
const KEY: usize = 0x40;
const CIPHER: usize = 0xf0;
const ID: usize = 0xfa;
const PLAIN: u8 = 0x55;
/// Every table entry of the all-zero key.
const TABLE: u8 = 0x97;
/// Values of the session byte.
const READY: u8 = 0;
const WANTED: u8 = 1;
/// Accelerometer at 0 g and the difference to 1 g, in 10-bit counts.
const ZERO: u16 = 512;
const GRAVITY: u16 = 204;
/// Smallest, resting and largest stick values.
const STICK: [[u8; 3]; 2] = [[35, 128, 228], [27, 128, 220]];

pub(super) struct Nunchuk<'a>(pub &'a mut [u8]);

impl Nunchuk<'_> {
    /// Plug the Nunchuk in or out. Returns whether that changed anything.
    pub fn plug(&mut self, wanted: bool) -> bool {
        if wanted == self.connected() {
            return false;
        }
        self.0.fill(0);
        if !wanted {
            return true;
        }
        self.0[CONNECTED] = PLUGGED;
        self.0[TABLES..].fill(TABLE);
        self.0[ID..ID + 6].copy_from_slice(&[0, 0, 0xa4, 0x20, 0, 0]);
        let (zero, one) = ((ZERO >> 2) as u8, ((ZERO + GRAVITY) >> 2) as u8);
        let mut block = [
            zero, zero, zero, 0, one, one, one, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        for (axis, [low, center, high]) in STICK.into_iter().enumerate() {
            block[8 + axis * 3..11 + axis * 3].copy_from_slice(&[high, low, center]);
        }
        let sum = block.iter().fold(0u8, |sum, &b| sum.wrapping_add(b));
        block[14] = sum.wrapping_add(0x55);
        block[15] = sum.wrapping_add(0xaa);
        self.0[CALIBRATION..CALIBRATION + 16].copy_from_slice(&block);
        self.0[CALIBRATION + 16..CALIBRATION + 32].copy_from_slice(&block);
        self.sample(&Pad::default());
        true
    }
    pub fn connected(&self) -> bool {
        self.0[CONNECTED] == PLUGGED
    }
    pub fn mute(&mut self) {
        self.0[MUTED] = 1;
    }
    pub fn muted(&self) -> bool {
        self.0[MUTED] != 0
    }
    pub fn resume(&mut self) {
        self.0[MUTED] = 0;
    }
    /// Take one field's input and return the phase of the shaking hand. Z shakes
    /// with a Nunchuk. Without one Z is taken, but C is free.
    pub fn update(&mut self, pad: &Pad) -> usize {
        let button = if self.connected() {
            self.sample(pad);
            buttons::Z
        } else {
            buttons::C
        };
        let phase = &mut self.0[PHASE];
        *phase = if pad.buttons & button != 0 {
            *phase % 20 + 1
        } else {
            0
        };
        usize::from(*phase)
    }
    fn sample(&mut self, pad: &Pad) {
        let axis = |i: usize| {
            let [low, center, high] = STICK[i].map(i32::from);
            let v = i32::from(pad.stick[i]) - 128;
            let value = if v < 0 {
                center + v * (center - low) / 128
            } else {
                center + v * (high - center) / 127
            };
            value as u8
        };
        let mut released = 3;
        if pad.buttons & buttons::C != 0 {
            released &= !2;
        }
        if pad.buttons & buttons::L != 0 || pad.triggers[0] >= ANALOG_PRESS {
            released &= !1;
        }
        let accel = [ZERO, ZERO, ZERO + GRAVITY];
        let low = accel
            .iter()
            .enumerate()
            .fold(0, |bits, (i, a)| bits | (a & 3) << (2 + 2 * i));
        let [x, y, z] = accel.map(|a| (a >> 2) as u8);
        self.0[DATA..DATA + 6].copy_from_slice(&[axis(0), axis(1), x, y, z, low as u8 | released]);
    }
    /// The host decodes a byte as (byte ^ xor[at % 8]) + add[at % 8].
    fn encode(&self, at: usize, plain: u8) -> u8 {
        if self.0[CIPHER] == PLAIN {
            return plain;
        }
        let i = TABLES + at % 8;
        plain.wrapping_sub(self.0[i]) ^ self.0[i + 8]
    }
    /// The key of a new session whose tables are not known yet.
    pub fn wanted(&self) -> Option<[u8; 16]> {
        (self.0[SESSION] == WANTED).then(|| self.0[KEY..KEY + 16].try_into().unwrap())
    }
    pub fn begin_session(&mut self, tables: &[u8; 16]) {
        self.0[SESSION] = READY;
        self.0[TABLES..].copy_from_slice(tables);
    }
    /// Registers repeat every 256 bytes.
    pub fn read(&self, at: usize, out: &mut [u8]) {
        for (i, byte) in out.iter_mut().enumerate() {
            let plain = self.0[(at + i) & 255];
            *byte = self.encode(at + i, plain);
        }
        if crate::wii::trace_ipc() {
            eprintln!("nunchuk: read {at:04x} {out:02x?}");
        }
    }
    pub fn write(&mut self, at: usize, bytes: &[u8]) {
        if crate::wii::trace_ipc() {
            eprintln!("nunchuk: write {at:04x} {bytes:02x?}");
        }
        for (i, &byte) in bytes.iter().enumerate() {
            let at = (at + i) & 255;
            // The controller's own data and identity stay as they are.
            if (KEY..ID).contains(&at) {
                self.0[at] = byte;
            }
            // The last key byte starts the session. A host which only
            // clears the first one relies on the key of zeros.
            if at == KEY + 15 || at == KEY && bytes.len() == 1 {
                let zero = self.0[KEY..KEY + 16] == [0; 16];
                self.0[SESSION] = if zero { READY } else { WANTED };
                self.0[TABLES..].fill(TABLE);
            }
        }
    }
    /// The bytes data reports carry. Unused ones are zero.
    pub fn stream(&self) -> [u8; 21] {
        let mut out = [0; 21];
        if self.connected() {
            for (i, byte) in out[..6].iter_mut().enumerate() {
                let plain = self.0[DATA + i];
                *byte = self.encode(DATA + i, plain);
            }
        }
        out
    }
}

/// The session tables the host keeps behind its copy of the key.
pub(super) fn tables(key: &[u8; 16], banks: [&[u8]; 2]) -> Option<[u8; 16]> {
    let [first, rest @ ..] = key.as_chunks::<4>().0 else {
        return None;
    };
    banks.into_iter().find_map(|bank| {
        let words = bank.as_chunks::<4>().0;
        words.iter().enumerate().find_map(|(i, word)| {
            let after: &[u8; 16] = words.get(i + 4..i + 8)?.as_flattened().try_into().ok()?;
            (word == first && words[i + 1..i + 4] == *rest && *after != [0; 16]).then_some(*after)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(tables: &[u8; 16], at: usize, bytes: &[u8]) -> Vec<u8> {
        let decode = |(i, b): (usize, &u8)| {
            let i = (at + i) % 8;
            (b ^ tables[8 + i]).wrapping_add(tables[i])
        };
        bytes.iter().enumerate().map(decode).collect()
    }

    fn plain(n: &mut Nunchuk) {
        n.write(0xf0, &[0x55]);
        n.write(0xfb, &[0]);
    }

    #[test]
    fn identity_and_calibration_read_plain_after_the_new_setup() {
        let mut bytes = vec![ABSENT; LEN];
        let mut n = Nunchuk(&mut bytes);
        assert!(n.plug(true));
        plain(&mut n);
        let mut id = [0; 6];
        // Any page of the register space shows the same bytes.
        for page in [0, 0x100, 0xff00] {
            n.read(page + 0xfa, &mut id);
            assert_eq!(id, [0, 0, 0xa4, 0x20, 0, 0]);
        }
        let (mut block, mut copy) = ([0; 16], [0; 16]);
        n.read(0x20, &mut block);
        n.read(0x30, &mut copy);
        assert_eq!(block, copy);
        assert_eq!(block[8..14], [228, 35, 128, 220, 27, 128]);
        let sum = block[..14].iter().fold(0u8, |s, &b| s.wrapping_add(b));
        assert_eq!(
            block[14..],
            [sum.wrapping_add(0x55), sum.wrapping_add(0xaa)]
        );
    }

    #[test]
    fn stick_and_buttons_follow_the_pad() {
        let mut bytes = vec![ABSENT; LEN];
        let mut n = Nunchuk(&mut bytes);
        assert!(n.plug(true));
        plain(&mut n);
        let mut data = |pad: Pad| {
            n.update(&pad);
            let out = n.stream();
            assert_eq!(out[6..], [0; 15]);
            // Level: no acceleration on X and Y, 1 g on Z.
            assert_eq!(out[2..5], [128, 128, 179]);
            (out[0], out[1], out[5] & 3)
        };
        assert_eq!(data(Pad::default()), (128, 128, 3));
        let pad = |stick, buttons, triggers| Pad {
            stick,
            buttons,
            triggers,
            ..Pad::default()
        };
        assert_eq!(data(pad([0, 0], buttons::C, [0; 2])), (35, 27, 1));
        assert_eq!(data(pad([255; 2], buttons::L, [0; 2])), (228, 220, 2));
        assert_eq!(data(pad([128; 2], 0, [128, 0])), (128, 128, 2));
    }

    #[test]
    fn sessions_encode_with_the_tables_of_the_host() {
        let mut bytes = vec![ABSENT; LEN];
        let mut n = Nunchuk(&mut bytes);
        assert!(n.plug(true));
        plain(&mut n);
        let mut block = [0; 16];
        n.read(0x20, &mut block);
        // A key of zeros has documented tables and needs no search.
        n.write(0xf0, &[0xaa]);
        n.write(0x40, &[0; 6]);
        n.write(0x46, &[0; 6]);
        assert_eq!(n.wanted(), None);
        n.write(0x4c, &[0; 4]);
        assert_eq!(n.wanted(), None);
        let mut sent = [0; 16];
        n.read(0x20, &mut sent);
        assert_eq!(decode(&[TABLE; 16], 0x20, &sent), block);

        let key: [u8; 16] = std::array::from_fn(|i| i as u8 * 7 + 1);
        n.write(0x40, &key[..6]);
        n.write(0x46, &key[6..12]);
        n.write(0x4c, &key[12..]);
        assert_eq!(n.wanted(), Some(key));
        let host: [u8; 16] = std::array::from_fn(|i| i as u8 * 29 ^ 0x5a);
        let mut memory = vec![0; 256];
        // A copy without anything behind it does not count.
        memory[32..48].copy_from_slice(&key);
        assert_eq!(tables(&key, [&memory, &[]]), None);
        memory[100..116].copy_from_slice(&key);
        memory[116..132].copy_from_slice(&host);
        assert_eq!(tables(&key, [&memory, &[]]), Some(host));
        assert_eq!(tables(&key, [&[], &memory]), Some(host));
        n.begin_session(&host);
        assert_eq!(n.wanted(), None);
        for at in [0x20, 0x25] {
            let mut sent = [0; 11];
            n.read(at, &mut sent);
            assert_eq!(decode(&host, at, &sent), block[at - 0x20..at - 0x20 + 11]);
        }
        let pad = Pad {
            stick: [0, 255],
            ..Pad::default()
        };
        n.update(&pad);
        assert_eq!(decode(&host, 8, &n.stream()[..6])[..2], [35, 220]);
    }

    #[test]
    fn plugging_reports_changes_once_and_clears_the_session() {
        let mut bytes = vec![ABSENT; LEN];
        let mut n = Nunchuk(&mut bytes);
        assert!(!n.plug(false) && n.update(&Pad::default()) == 0);
        assert_eq!(n.stream(), [0; 21]);
        assert!(n.plug(true) && !n.plug(true) && n.connected());
        n.write(0x4c, &[1, 2, 3, 4]);
        assert!(n.wanted().is_some());
        n.mute();
        assert!(n.muted());
        n.resume();
        assert!(!n.muted());
        assert!(n.plug(false) && !n.connected() && n.wanted().is_none());
    }

    #[test]
    fn shaking_repeats_until_the_button_is_released() {
        let mut bytes = vec![ABSENT; LEN];
        let mut n = Nunchuk(&mut bytes);
        for (nunchuk, button, other) in [
            (false, buttons::C, buttons::Z),
            (true, buttons::Z, buttons::C),
        ] {
            assert_eq!(n.plug(nunchuk), nunchuk);
            let press = |buttons| Pad {
                buttons,
                ..Pad::default()
            };
            let phases: Vec<usize> = (0..22).map(|_| n.update(&press(button))).collect();
            assert!(phases[..20].iter().copied().eq(1..=20));
            assert_eq!(phases[20..], [1, 2]);
            assert_eq!(n.update(&press(other)), 0);
        }
    }
}
