//! Slot A and B flash protocol. Only the machine's private image can be changed.
//! Command lengths and address fields follow YAGCD 10.7.
use crate::GameCube;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Slot {
    A,
    B,
}

pub(crate) const MIN: usize = 512 * 1024;
pub(crate) const MAX: usize = 16 * 1024 * 1024;
pub(crate) fn valid_size(n: usize) -> bool {
    (MIN..=MAX).contains(&n) && n.is_power_of_two()
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Card {
    pub image: Vec<u8>,
    header: [u8; 5],
    count: u32,
    interrupts: bool,
}

impl GameCube {
    /// Insert a copy of a raw 4 to 128 Mbit flash image in Slot A.
    /// Hosts own persistence. Save states include the inserted card.
    pub fn mount_card(&mut self, image: &[u8]) -> Result<(), String> {
        self.mount_card_in(Slot::A, image)
    }
    pub fn mount_card_in(&mut self, slot: Slot, image: &[u8]) -> Result<(), String> {
        if !valid_size(image.len()) {
            return Err("Expected a raw 4/8/16/32/64/128 Mbit card".into());
        }
        if self.card_in(slot).is_some() {
            return Err(format!("Slot {slot:?} is occupied"));
        }
        self.state.bus.change_card(
            slot,
            Some(Card {
                image: image.to_vec(),
                header: [0; 5],
                count: 0,
                interrupts: false,
            }),
        );
        Ok(())
    }
    pub fn memory_card(&self) -> Option<&[u8]> {
        self.card_in(Slot::A)
    }
    pub fn card_in(&self, slot: Slot) -> Option<&[u8]> {
        self.state.bus.cards[slot as usize]
            .as_ref()
            .map(|c| c.image.as_slice())
    }
    pub fn eject_card(&mut self) -> Option<Vec<u8>> {
        self.eject_card_in(Slot::A)
    }
    pub fn eject_card_in(&mut self, slot: Slot) -> Option<Vec<u8>> {
        let card = self.state.bus.cards[slot as usize].take()?;
        self.state.bus.change_card(slot, None);
        Some(card.image)
    }
}

impl Card {
    // Chip select frames a transaction, including all immediate and DMA parts.
    pub fn deselect(&mut self) -> bool {
        let n = std::mem::take(&mut self.count);
        let done = match (self.header[0], n) {
            (0xf1, 3) => {
                let start = self.offset() & !8191;
                self.image[start..start + 8192].fill(0xff);
                true
            }
            (0xf4, 3) if self.header[1..3] == [0, 0] => {
                self.image.fill(0xff);
                true
            }
            (0xf2, 6..) => true,
            _ => false,
        };
        self.header.fill(0);
        done && self.interrupts
    }
    fn offset(&self) -> usize {
        let [_, a, b, c, d] = self.header.map(usize::from);
        (a << 17 | b << 9 | (c & 3) << 7 | d & 127) & (self.image.len() - 1)
    }
    pub fn transfer(&mut self, buf: &mut [u8], mode: u32) {
        let size = (self.image.len() >> 17) as u32;
        for byte in buf {
            let n = self.count as usize;
            self.count = self.count.saturating_add(1);
            let input = if mode == 0 { 0 } else { *byte };
            if n < 5 {
                self.header[n] = input;
            }
            let out = match (self.header[0], n) {
                (0, 2..=5) => size.to_be_bytes()[n - 2],
                (0x85, 2..=3) => size.to_be_bytes()[n],
                (0x83, 2..) => 0x41, // Already unlocked and ready.
                (0x81, 1) => {
                    self.interrupts = input & 1 != 0;
                    0xff
                }
                (0x52, 9..=520) => {
                    let base = self.offset();
                    self.image[(base & !511) | ((base + n - 9) & 511)]
                }
                (0xf2, 5..=132) if mode != 0 => {
                    let base = self.offset();
                    self.image[(base & !127) | ((base + n - 5) & 127)] &= input;
                    0xff
                }
                _ => 0xff,
            };
            if mode != 4 {
                *byte = out;
            }
        }
    }
}
