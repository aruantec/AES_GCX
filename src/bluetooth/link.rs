//! Bluetooth Core spec Vol 3 Part A, basic mode and signalling channel.
//! A single ACL handle carries HID control (PSM 17) and interrupt (19).
//! Local channel IDs belong to the virtual remote. Peer IDs come from IOS.
use super::hid::Remote;
use std::collections::VecDeque;
const BASE: u16 = 0x40;

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(super) struct Link {
    peer: [u16; 2],
    request: [u8; 2],
    inbound: [bool; 2],
    outbound: [bool; 2],
    next: u8,
    pub(super) packets: VecDeque<Vec<u8>>,
    partial: Vec<u8>,
    device: Remote,
}
fn le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}
fn channel(cid: u16) -> Option<usize> {
    match cid {
        BASE => Some(0),
        0x41 => Some(1),
        _ => None,
    }
}
impl Link {
    fn queue(&mut self, cid: u16, body: &[u8]) {
        if self.packets.len() >= 64 || body.len() > 335 {
            return;
        }
        let mut p = Vec::with_capacity(body.len() + 8);
        p.extend(0x2001u16.to_le_bytes());
        p.extend((body.len() as u16 + 4).to_le_bytes());
        p.extend((body.len() as u16).to_le_bytes());
        p.extend(cid.to_le_bytes());
        p.extend(body);
        self.packets.push_back(p);
    }
    fn signal(&mut self, code: u8, id: u8, words: &[u16]) {
        let mut bytes = vec![code, id];
        bytes.extend((words.len() as u16 * 2).to_le_bytes());
        for v in words {
            bytes.extend(v.to_le_bytes());
        }
        self.queue(1, &bytes);
    }
    fn new_id(&mut self) -> u8 {
        self.next = self.next.wrapping_add(1).max(1);
        self.next
    }
    fn configure(&mut self, i: usize, peer: u16) {
        self.peer[i] = peer;
        let id = self.new_id();
        self.signal(4, id, &[peer, 0, 0x0201, 185]);
    }
    pub(super) fn valid(&self) -> bool {
        self.device.valid()
            && self.partial.len() <= 1024
            && self.packets.len() <= 4096
            && self.packets.iter().all(|p| p.len() <= 2048)
    }
    fn ready(&self, i: usize) -> bool {
        self.peer[i] != 0 && self.inbound[i] && self.outbound[i]
    }
    /// Look for the tables of a new Nunchuk session once the host has sent its
    /// key. They only have to exist before the first encrypted answer.
    pub(super) fn find_session(&mut self, banks: [&[u8]; 2]) {
        if let Some(key) = self.device.wants_session()
            && let Some(tables) = super::nunchuk::tables(&key, banks)
        {
            self.device.begin_session(&tables);
        }
    }
    pub(super) fn tick(&mut self, input: super::Input) {
        for i in 0..2 {
            if self.ready(i) {
                continue;
            }
            self.device.attach(input.nunchuk);
            if self.peer[i] == 0 && self.request[i] == 0 {
                let id = self.new_id();
                self.request[i] = id;
                self.signal(2, id, &[0x11 + i as u16 * 2, BASE + i as u16]);
            }
            return;
        }
        // Never build a backlog of old input while IOS isn't polling.
        if self.packets.is_empty()
            && let Some(data) = self.device.input(input)
        {
            self.report(data);
        }
    }
    fn report(&mut self, mut data: Vec<u8>) {
        if self.peer[1] != 0 {
            data.insert(0, 0xa1);
            self.queue(self.peer[1], &data);
        }
    }
    fn control(&mut self, code: u8, id: u8, b: &[u8]) {
        match code {
            2 if b.len() >= 4 => {
                let peer = le(&b[2..]);
                let i = match le(b) {
                    0x11 => 0,
                    0x13 => 1,
                    _ => {
                        self.signal(3, id, &[0, peer, 2, 0]);
                        return;
                    }
                };
                if peer < BASE {
                    self.signal(3, id, &[0, peer, 6, 0]);
                    return;
                }
                self.signal(3, id, &[BASE + i as u16, peer, 0, 0]);
                self.configure(i, peer);
            }
            3 if b.len() >= 8 => {
                let Some(i) = channel(le(&b[2..])) else {
                    return;
                };
                if self.request[i] == id && le(&b[4..]) == 0 && le(b) >= BASE {
                    self.configure(i, le(b));
                }
            }
            4 if b.len() >= 4 => {
                let Some(i) = channel(le(b)) else {
                    return;
                };
                if self.peer[i] != 0 {
                    self.signal(5, id, &[self.peer[i], 0, 0]);
                    self.inbound[i] = true;
                }
            }
            5 if b.len() >= 6 => {
                if let Some(i) = channel(le(b))
                    && le(&b[4..]) == 0
                {
                    self.outbound[i] = true;
                }
            }
            6 if b.len() >= 4 => {
                self.signal(7, id, &[le(b), le(&b[2..])]);
                if let Some(i) = channel(le(b)) {
                    self.inbound[i] = false;
                    self.outbound[i] = false;
                    self.peer[i] = 0;
                }
            }
            8 => {
                let mut data = vec![9, id];
                data.extend((b.len() as u16).to_le_bytes());
                data.extend(b);
                self.queue(1, &data);
            }
            10 if b.len() >= 2 => {
                if le(b) == 2 {
                    self.signal(11, id, &[2, 0, 0, 0]);
                } else {
                    self.signal(11, id, &[le(b), 1]);
                }
            }
            1 | 7 | 9 | 11 => {}
            _ => self.signal(1, id, &[0]),
        }
    }
    pub(super) fn receive(&mut self, packet: &[u8]) {
        if packet.len() < 4
            || le(packet) & 0xfff != 1
            || le(&packet[2..]) as usize != packet.len() - 4
        {
            return;
        }
        if le(packet) & 0x3000 != 0x1000 {
            self.partial.clear();
        }
        if self.partial.len() + packet.len() - 4 > 1024 {
            self.partial.clear();
            return;
        }
        self.partial.extend(&packet[4..]);
        if self.partial.len() < 4 || self.partial.len() < le(&self.partial) as usize + 4 {
            return;
        }
        let msg = std::mem::take(&mut self.partial);
        if msg.len() != le(&msg) as usize + 4 {
            return;
        }
        let cid = le(&msg[2..]);
        let mut b = &msg[4..];
        if crate::wii::trace_ipc() {
            eprintln!("l2cap {cid:04x} {:02x?}", &b[..b.len().min(24)]);
        }
        if cid == 1 {
            while b.len() >= 4 {
                let end = 4 + le(&b[2..]) as usize;
                if end > b.len() {
                    break;
                }
                self.control(b[0], b[1], &b[4..end]);
                b = &b[end..];
            }
        } else if let Some(i) = channel(cid)
            && self.peer[i] != 0
            && b.len() >= 2
            && matches!(b[0], 0x52 | 0xa2)
        {
            if b[0] == 0x52 {
                self.queue(self.peer[0], &[0]);
            }
            for data in self.device.output(&b[1..]) {
                self.report(data);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn send(l: &mut Link, code: u8, id: u8, words: &[u16]) {
        let mut peer = Link::default();
        peer.signal(code, id, words);
        l.receive(&peer.packets.pop_front().unwrap());
    }
    #[test]
    fn channels_use_distinct_peer_ids_and_require_configuration() {
        let mut l = Link::default();
        for i in 0..2u16 {
            l.tick(crate::Pad::default().into());
            let request = l.packets.pop_front().unwrap();
            assert_eq!(request[8], 2);
            assert_eq!(le(&request[12..]), 17 + 2 * i);
            let remote = BASE + i;
            let peer = 0x70 + i;
            send(&mut l, 3, request[9], &[peer, remote, 0, 0]);
            let config = l.packets.pop_front().unwrap();
            assert_eq!(config[8], 4);
            assert_eq!(le(&config[12..]), peer);
            send(&mut l, 4, 0x33, &[remote, 0]);
            let ack = l.packets.pop_front().unwrap();
            assert_eq!(&ack[8..14], &[5, 0x33, 6, 0, peer as u8, 0]);
            assert!(!l.ready(i as usize));
            send(&mut l, 5, config[9], &[remote, 0, 0]);
            assert!(l.ready(i as usize));
        }
        l.report(vec![0x30, 0, 8]);
        let report = l.packets.pop_front().unwrap();
        assert_eq!(&report[6..], &[0x71, 0, 0xa1, 0x30, 0, 8]);
        send(&mut l, 6, 7, &[0x41, 0x71]);
        assert!(!l.ready(1));
    }
    #[test]
    fn acl_fragmentation_and_bad_lengths() {
        let mut l = Link::default();
        l.receive(&[1, 32, 8, 0, 8, 0, 1, 0, 2, 1, 4, 0]);
        assert!(l.packets.is_empty());
        l.receive(&[1, 16, 4, 0, 17, 0, 0x69, 0]);
        assert_eq!(l.peer[0], 0x69);
        assert_eq!(l.packets.len(), 2);
        l.receive(&[1, 32, 5, 0, 4, 0, 1, 0]);
        l.receive(&[1, 32, 8, 0, 4, 0, 1, 0, 4, 1, 50, 0]);
        assert_eq!(l.packets.len(), 2);
    }
}
