//! Bluetooth host controller behind /dev/usb/oh1/57e/305, one virtual
//! Wii Remote connected by the guest Bluetooth stack.
//! IOS USB requests: https://wiibrew.org/wiki//dev/usb/oh1 (ioctlv 0 control
//! with six input vectors and the data vector; 1 bulk and 2 interrupt with
//! endpoint, big-endian length and data; the result is the byte count).
//! HCI over USB follows the Bluetooth Core Specification's USB transport:
//! commands are class control transfers (bmRequestType 0x20) on endpoint 0,
//! events arrive on interrupt IN 0x81, ACL data uses bulk OUT 0x02 and bulk
//! IN 0x82. Command and event layouts follow the specification's HCI
//! functional chapter.
//! Assumptions not stated on the wiibrew pages: reads stay pending until
//! data exists and complete in request order; the controller identity
//! (address, version, buffer sizes, features, name) is synthetic; an
//! unknown command completes with status 0 and no return parameters;
//! paging a device fails with a page timeout and an inquiry finds nothing;
//! ACL data sent without a connection is discarded. Pending reads are not
//! part of save states.
mod hid;
mod link;
mod nunchuk;
use crate::wii::bank;
pub(crate) use hid::Input;
use std::collections::VecDeque;

/// Synthetic controller address, in HCI (little-endian) byte order.
const BD_ADDR: [u8; 6] = [0x01, 0x00, 0x5e, 0xa5, 0x0a, 0x00];
pub(crate) const REMOTE: [u8; 6] = [0x01, 0x04, 0x47, 0x9e, 0x1e, 0x00];
pub(crate) const NAME: &[u8] = b"Nintendo RVL-CNT-01";
const EVENTS: u8 = 0x81;
const ACL_OUT: u8 = 0x02;
const ACL_IN: u8 = 0x82;

/// A device read waiting for data: request address, buffer and its length.
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
struct Read {
    at: u32,
    buf: u32,
    len: u32,
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct Controller {
    events: VecDeque<Vec<u8>>,
    reads: VecDeque<Read>,
    acl: VecDeque<Read>,
    scan: u8,
    offered: bool,
    connected: bool,
    ticks: u16,
    link: link::Link,
}

fn word(b: &[u8], i: usize) -> u32 {
    u32::from_be_bytes(b[4 * i..4 * i + 4].try_into().unwrap())
}

impl Controller {
    pub(crate) fn active(&self) -> bool {
        self.scan != 0
            || self.connected
            || self.offered
            || !self.events.is_empty()
            || !self.reads.is_empty()
            || !self.acl.is_empty()
    }
    pub(crate) fn valid(&self) -> bool {
        self.link.valid()
            && self.events.len() <= 4096
            && self.reads.len() <= 4096
            && self.acl.len() <= 4096
            && self.events.iter().all(|p| p.len() <= 258)
    }
    pub(crate) fn tick(
        &mut self,
        input: Option<Input>,
        ram: &mut [u8],
        mem: &mut [u8],
        done: &mut VecDeque<(u32, i32)>,
    ) {
        if self.scan & 2 != 0 && input.is_some() && !self.offered && !self.connected {
            self.ticks = self.ticks.saturating_add(1);
            if self.ticks >= 10 {
                self.offered = true;
                let mut request = vec![4, 10];
                request.extend(REMOTE);
                request.extend([4, 0x25, 0, 1]);
                self.events.push_back(request);
            }
        }
        if self.connected
            && let Some(input) = input
        {
            self.link.tick(input);
        }
        self.pump(ram, mem, done);
    }
    /// One IOS request on the device. Reads answer later through `done`
    /// (request address and result) and return `PENDING` here.
    pub(crate) fn request(
        &mut self,
        at: u32,
        words: [u32; 8],
        ram: &mut [u8],
        mem: &mut [u8],
        done: &mut VecDeque<(u32, i32)>,
    ) -> Result<i32, i32> {
        let [op, _, _, ioctl, ins, ios, argv, _] = words;
        if op != 7 {
            return Err(-4);
        }
        let count = (ins + ios) as usize;
        let expected = if ioctl == 0 { (6, 1) } else { (2, 1) };
        if ioctl > 2 || (ins, ios) != expected {
            return Err(-4);
        }
        let table = bank(ram, mem, argv, 8 * count).ok_or(-4)?.to_vec();
        let vector = |i: usize| (word(&table, 2 * i), word(&table, 2 * i + 1));
        let byte = |ram: &mut [u8], mem: &mut [u8], i: usize| {
            bank(ram, mem, vector(i).0, 1).map(|b| b[0]).ok_or(-4)
        };
        let result = if ioctl == 0 {
            let kind = byte(ram, mem, 0)?;
            let (data, len) = vector(6);
            let packet = bank(ram, mem, data, len as usize).ok_or(-4)?;
            if kind & 0x80 != 0 {
                // Device-to-host control reads (descriptors) return zeros.
                packet.fill(0);
            } else if kind == 0x20 {
                let packet = packet.to_vec();
                self.command(&packet);
            }
            Ok(len as i32)
        } else {
            let endpoint = byte(ram, mem, 0)?;
            let (data, len) = vector(2);
            if bank(ram, mem, data, len as usize).is_none() {
                return Err(-4);
            }
            let read = Read { at, buf: data, len };
            match (ioctl, endpoint) {
                (2, EVENTS) => {
                    self.reads.push_back(read);
                    Err(crate::storage::PENDING)
                }
                (1, ACL_IN) => {
                    self.acl.push_back(read);
                    Err(crate::storage::PENDING)
                }
                (1, ACL_OUT) => {
                    self.link.find_session([ram, mem]);
                    let packet = bank(ram, mem, data, len as usize).ok_or(-4)?;
                    if self.connected && packet.len() >= 4 {
                        self.link.receive(packet);
                        self.events.push_back(vec![0x13, 5, 1, 1, 0, 1, 0]);
                    }
                    Ok(len as i32)
                }
                _ => Err(-4),
            }
        };
        self.pump(ram, mem, done);
        result
    }
    /// Hand queued events to waiting interrupt reads.
    fn pump(&mut self, ram: &mut [u8], mem: &mut [u8], done: &mut VecDeque<(u32, i32)>) {
        for (queue, waiting) in [
            (&mut self.events, &mut self.reads),
            (&mut self.link.packets, &mut self.acl),
        ] {
            while !queue.is_empty()
                && let Some(read) = waiting.pop_front()
            {
                let event = queue.pop_front().unwrap();
                let n = event.len().min(read.len as usize);
                let rc = match bank(ram, mem, read.buf, n) {
                    Some(buf) => {
                        buf.copy_from_slice(&event[..n]);
                        n as i32
                    }
                    None => -4,
                };
                done.push_back((read.at, rc));
            }
        }
    }
    /// Execute one HCI command packet: opcode (little-endian), parameter
    /// length, parameters.
    fn command(&mut self, packet: &[u8]) {
        if packet.len() < 3 {
            return;
        }
        let (lo, hi) = (packet[0], packet[1]);
        let opcode = u16::from_le_bytes([lo, hi]);
        let params = &packet[3..];
        if crate::wii::trace_ipc() {
            eprintln!("hci command {opcode:#06x} {params:02x?}");
        }
        // Command Complete: event 0x0e, one command credit, opcode, status
        // and return parameters.
        let complete = |ret: &[u8]| {
            let mut e = vec![0x0e, 4 + ret.len() as u8, 1, lo, hi, 0];
            e.extend_from_slice(ret);
            e
        };
        // Command Status: event 0x0f, status 0, one credit, opcode.
        let status = vec![0x0f, 4, 0, 1, lo, hi];
        match opcode {
            0x0c03 => {
                self.scan = 0;
                self.offered = false;
                self.connected = false;
                self.ticks = 0;
                self.link = link::Link::default();
                self.events.clear();
                self.events.push_back(complete(&[]));
            }
            0x0409 | 0x0405 if params.get(..6) == Some(&REMOTE) => {
                self.events.push_back(status);
                self.connected = true;
                // Wait for the host to finish processing the connection event.
                self.ticks = 0;
                if opcode == 0x0409 && params.get(6) == Some(&0) {
                    let mut e = vec![0x12, 8, 0];
                    e.extend(REMOTE);
                    e.push(0);
                    self.events.push_back(e);
                }
                let mut e = vec![3, 11, 0, 1, 0];
                e.extend(REMOTE);
                e.extend([1, 0]);
                self.events.push_back(e);
            }
            0x0406 | 0x040a => {
                self.events.push_back(status);
                if self.connected {
                    self.events.push_back(vec![5, 4, 0, 1, 0, 0x16]);
                }
                self.connected = false;
                self.link = link::Link::default();
                self.offered = false;
                self.ticks = 0;
            }
            0x0419 => {
                self.events.push_back(status);
                let mut e = vec![7, 255, 0];
                e.extend(REMOTE);
                e.extend(NAME);
                e.resize(257, 0);
                self.events.push_back(e);
            }
            0x041b | 0x041d | 0x041f | 0x080b | 0x0803 | 0x0804 | 0x0411 => {
                self.events.push_back(status);
                self.events.push_back(match opcode {
                    0x041b => vec![0x0b, 11, 0, 1, 0, 0xbc, 2, 4, 0x38, 8, 0, 0, 0],
                    0x041d => vec![0x0c, 8, 0, 1, 0, 3, 15, 0, 0, 0],
                    0x041f => vec![0x1c, 5, 0, 1, 0, 0, 0],
                    0x080b => {
                        let mut e = vec![0x12, 8, 0];
                        e.extend(REMOTE);
                        e.push(0);
                        e
                    }
                    0x0411 => vec![6, 3, 0, 1, 0],
                    _ => vec![0x14, 6, 0, 1, 0, if opcode == 0x0803 { 2 } else { 0 }, 8, 0],
                });
            }
            0x040f => {
                self.events.push_back(status);
                self.events.push_back(vec![0x1d, 5, 0, 1, 0, 0x18, 0xcc]);
            }
            0x0809 => self.events.push_back(complete(&[1, 0, 0])),
            0x080d | 0x0c37 | 0x0c28 => self.events.push_back(complete(&[1, 0])),
            // Inquiry: nothing answers.
            0x0401 => {
                self.events.push_back(status);
                self.events.push_back(vec![0x01, 1, 0]);
            }
            // Create Connection: Connection Complete with a page timeout.
            0x0405 => {
                self.events.push_back(status);
                let mut e = vec![0x03, 11, 0x04, 0, 0];
                e.extend_from_slice(params.get(..6).unwrap_or(&[0; 6]));
                e.extend_from_slice(&[1, 0]);
                self.events.push_back(e);
            }
            // Read Local Version Information: HCI and LMP version 2.0.
            0x1001 => self
                .events
                .push_back(complete(&[3, 0, 0, 3, 0xff, 0xff, 0, 0])),
            // Read Local Supported Features.
            0x1003 => self
                .events
                .push_back(complete(&[0xff, 0xff, 0x8d, 0xfe, 0x9b, 0xf9, 0, 0x80])),
            // Read Buffer Size: ACL 339 bytes x 10, SCO 64 bytes x 0.
            0x1005 => self
                .events
                .push_back(complete(&[0x53, 0x01, 64, 10, 0, 0, 0])),
            // Read BD_ADDR.
            0x1009 => self.events.push_back(complete(&BD_ADDR)),
            // The one virtual device also appears in the controller's list
            // of registered remotes. There is no physical radio or pairing
            // material: this is a synthetic record local to the emulated bus.
            0x0c0d => {
                let found = params.get(6) == Some(&1) || params.get(..6) == Some(&REMOTE);
                if found {
                    let mut e = vec![0x15, 23, 1];
                    e.extend(REMOTE);
                    e.resize(25, 0);
                    self.events.push_back(e);
                }
                self.events
                    .push_back(complete(&[10, 0, u8::from(found), 0]));
            }
            // Write Stored Link Key: none written.
            0x0c11 => self.events.push_back(complete(&[0])),
            // Delete Stored Link Key: none deleted.
            0x0c12 => self.events.push_back(complete(&[0, 0])),
            // Read Local Name.
            0x0c14 => {
                let mut name = [0u8; 248];
                name[..7].copy_from_slice(b"AES GCX");
                self.events.push_back(complete(&name));
            }
            // Read and Write Scan Enable.
            0x0c19 => self.events.push_back(complete(&[self.scan])),
            0x0c1a => {
                self.scan = params.first().copied().unwrap_or(0);
                self.events.push_back(complete(&[]));
            }
            // Read Class of Device.
            0x0c23 => self.events.push_back(complete(&[0, 0x04, 0x48])),
            _ => self.events.push_back(complete(&[])),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Guest RAM with a vector table at 0x100 and buffers from 0x200.
    fn ioctlv(
        c: &mut Controller,
        ram: &mut [u8],
        at: u32,
        ioctl: u32,
        vectors: &[(u32, &[u8])],
        io: (u32, u32),
        done: &mut VecDeque<(u32, i32)>,
    ) -> Result<i32, i32> {
        let mut table = Vec::new();
        for &(ptr, bytes) in vectors {
            ram[ptr as usize..ptr as usize + bytes.len()].copy_from_slice(bytes);
            table.extend(ptr.to_be_bytes());
            table.extend((bytes.len() as u32).to_be_bytes());
        }
        table.extend(io.0.to_be_bytes());
        table.extend(io.1.to_be_bytes());
        ram[0x100..0x100 + table.len()].copy_from_slice(&table);
        let words = [7, 0, 0, ioctl, vectors.len() as u32, 1, 0x100, 0];
        c.request(at, words, ram, &mut [], done)
    }
    fn hci(
        c: &mut Controller,
        ram: &mut [u8],
        packet: &[u8],
        done: &mut VecDeque<(u32, i32)>,
    ) -> Result<i32, i32> {
        ram[0x800..0x800 + packet.len()].copy_from_slice(packet);
        let len = (packet.len() as u16).to_le_bytes();
        let vectors: [(u32, &[u8]); 6] = [
            (0x200, &[0x20]),
            (0x210, &[0]),
            (0x220, &[0, 0]),
            (0x230, &[0, 0]),
            (0x240, &len),
            (0x250, &[0]),
        ];
        ioctlv(
            c,
            ram,
            0x40,
            0,
            &vectors,
            (0x800, packet.len() as u32),
            done,
        )
    }
    fn read_event(
        c: &mut Controller,
        ram: &mut [u8],
        at: u32,
        buf: u32,
        done: &mut VecDeque<(u32, i32)>,
    ) -> Result<i32, i32> {
        let vectors: [(u32, &[u8]); 2] = [(0x300, &[EVENTS]), (0x310, &[0, 0xff])];
        ioctlv(c, ram, at, 2, &vectors, (buf, 0xff), done)
    }

    #[test]
    fn a_remote_reports_twice_per_field() {
        let mut bus = crate::Bus::new();
        bus.enable_wii();
        bus.pads[0] = Some(crate::Pad::default());
        let field = |bus: &mut crate::Bus| {
            for line in 0..bus.lines() {
                bus.scan(line);
            }
            bus.wii.as_ref().unwrap().storage.bt.ticks
        };
        // Nothing listens before the scan starts.
        assert_eq!(field(&mut bus), 0);
        bus.wii.as_mut().unwrap().storage.bt.scan = 2;
        assert_eq!(field(&mut bus), 2);
        assert_eq!(field(&mut bus), 4);
    }

    #[test]
    fn hci_commands_complete_through_pending_event_reads() {
        let mut c = Controller::default();
        let mut ram = vec![0u8; 0x4000];
        let mut done = VecDeque::new();
        // The read waits until an event exists.
        assert_eq!(
            read_event(&mut c, &mut ram, 0x80, 0x1000, &mut done),
            Err(crate::storage::PENDING)
        );
        assert!(done.is_empty());
        // Reset: the control transfer returns its length and completes the read.
        assert_eq!(hci(&mut c, &mut ram, &[0x03, 0x0c, 0], &mut done), Ok(3));
        assert_eq!(done.pop_front(), Some((0x80, 6)));
        assert_eq!(ram[0x1000..0x1006], [0x0e, 4, 1, 0x03, 0x0c, 0]);
        // Read BD_ADDR queues its event for the next read.
        assert_eq!(hci(&mut c, &mut ram, &[0x09, 0x10, 0], &mut done), Ok(3));
        assert!(done.is_empty());
        assert_eq!(
            read_event(&mut c, &mut ram, 0xa0, 0x1100, &mut done),
            Err(crate::storage::PENDING)
        );
        assert_eq!(done.pop_front(), Some((0xa0, 12)));
        assert_eq!(ram[0x1100..0x1106], [0x0e, 10, 1, 0x09, 0x10, 0]);
        assert_eq!(ram[0x1106..0x110c], BD_ADDR);
        // Write then read scan enable.
        hci(&mut c, &mut ram, &[0x1a, 0x0c, 1, 3], &mut done).unwrap();
        hci(&mut c, &mut ram, &[0x19, 0x0c, 0], &mut done).unwrap();
        for at in [0xc0, 0xe0] {
            read_event(&mut c, &mut ram, at, 0x1200, &mut done).unwrap_err();
        }
        assert_eq!(done.len(), 2);
        assert_eq!(ram[0x1200..0x1207], [0x0e, 5, 1, 0x19, 0x0c, 0, 3]);
        // Inquiry: command status, then inquiry complete.
        done.clear();
        hci(
            &mut c,
            &mut ram,
            &[0x01, 0x04, 5, 0x33, 0x8b, 0x9e, 8, 0],
            &mut done,
        )
        .unwrap();
        read_event(&mut c, &mut ram, 0x80, 0x1300, &mut done).unwrap_err();
        read_event(&mut c, &mut ram, 0x84, 0x1400, &mut done).unwrap_err();
        assert_eq!(done, [(0x80, 6), (0x84, 3)]);
        assert_eq!(ram[0x1300..0x1306], [0x0f, 4, 0, 1, 0x01, 0x04]);
        assert_eq!(ram[0x1400..0x1403], [0x01, 1, 0]);
    }

    #[test]
    fn acl_reads_wait_and_unknown_requests_fail() {
        let mut c = Controller::default();
        let mut ram = vec![0u8; 0x4000];
        let mut done = VecDeque::new();
        let acl_in: [(u32, &[u8]); 2] = [(0x300, &[ACL_IN]), (0x310, &[0, 0x40])];
        assert_eq!(
            ioctlv(
                &mut c,
                &mut ram,
                0x80,
                1,
                &acl_in,
                (0x1000, 0x40),
                &mut done
            ),
            Err(crate::storage::PENDING)
        );
        let acl_out: [(u32, &[u8]); 2] = [(0x300, &[ACL_OUT]), (0x310, &[0, 0x10])];
        assert_eq!(
            ioctlv(
                &mut c,
                &mut ram,
                0x90,
                1,
                &acl_out,
                (0x1000, 0x10),
                &mut done
            ),
            Ok(0x10)
        );
        assert!(done.is_empty());
        assert_eq!(
            c.request(0, [6, 0, 0, 0, 0, 0, 0, 0], &mut ram, &mut [], &mut done),
            Err(-4)
        );
        let bad: [(u32, &[u8]); 2] = [(0x300, &[0x05]), (0x310, &[0, 0x10])];
        assert_eq!(
            ioctlv(&mut c, &mut ram, 0x90, 2, &bad, (0x1000, 0x10), &mut done),
            Err(-4)
        );
    }
}
