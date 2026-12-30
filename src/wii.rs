//! Direct Broadway execution and Hollywood IPC. Requests complete at once,
//! except device reads that wait for data; those replies are delivered one
//! at a time whenever no other reply is outstanding.
//! https://wiibrew.org/wiki/Memory_Map and /wiki/Hardware/IPC
use crate::{Bus, GameCube, RAM, storage::Storage};
use serde::{Deserialize, Serialize};
mod aes;
#[cfg(test)]
pub(crate) use aes::cbc_encrypt;
pub(crate) use aes::{Aes128, cbc_decrypt};
pub(crate) const MEM2: usize = 64 << 20;

#[derive(Serialize, Deserialize)]
pub(crate) struct Wii {
    pub mem2: crate::space::Ram,
    pub storage: Storage,
    #[serde(skip)]
    pointer: Option<[i32; 2]>,
    #[serde(skip)]
    pub nunchuk: bool,
    pub(crate) message: u32,
    reply: u32,
    ctrl: u32,
    flags: u32,
    mask: u32,
}
impl GameCube {
    /// Override only the remote IR source, leaving sticks and accelerometer
    /// controls unchanged. The axes are those of the sensor bar's picture,
    /// centered at 128 with +Y up.
    pub fn set_wii_pointer(&mut self, pos: Option<[u8; 2]>) {
        if let Some(w) = &mut self.state.bus.wii {
            w.pointer = pos.map(camera);
        }
    }
    /// Plug a Nunchuk into the remote or pull it out. With one the main stick
    /// moves and the C stick points; see `bluetooth/hid.rs`. The host chooses
    /// this for every session, states don't record it.
    pub fn set_wii_nunchuk(&mut self, on: bool) {
        if let Some(w) = &mut self.state.bus.wii {
            w.nunchuk = on;
        }
    }
    /// Point the remote at a place in the picture, from (0, 0) at the top
    /// left to (1, 1) at the bottom right. `None` returns to the stick. From a
    /// place far beside the picture the remote does not see the sensor bar.
    pub fn set_wii_aim(&mut self, place: Option<[f32; 2]>) {
        if let Some(w) = &mut self.state.bus.wii {
            w.pointer = place.map(aim);
        }
    }
    pub fn is_wii(&self) -> bool {
        self.state.bus.wii.is_some()
    }
    pub fn mem2(&self) -> Option<&[u8]> {
        self.state.bus.wii.as_ref().map(|w| &w.mem2[..])
    }
}
/// The subpixel for a position centered at 128 with +Y up.
pub(crate) fn camera([x, y]: [u8; 2]) -> [i32; 2] {
    [
        512 + (i32::from(x) - 128) * 4,
        384 - (i32::from(y) - 128) * 3,
    ]
}
/// Where the camera sees the sensor bar when the remote points at this place
/// of the picture. Pointing right moves the bar left. The range is measured
/// against the HOME menu of a 4:3 picture.
fn aim([x, y]: [f32; 2]) -> [i32; 2] {
    [
        (548. + (0.5 - x) * 448.).round() as i32,
        (300. - (0.5 - y) * 444.).round() as i32,
    ]
}
/// Without a Nunchuk the main stick moves the sensor bar's picture. With one
/// the C stick covers the whole screen, unless it tilts the remote.
fn stick_aim(pad: &crate::Pad, nunchuk: bool) -> [i32; 2] {
    if !nunchuk {
        return camera(pad.stick);
    }
    if pad.buttons & crate::buttons::TILT != 0 {
        return aim([0.5; 2]);
    }
    let axis = |v: u8| (f32::from(v) - 128.) / 254.;
    aim([0.5 + axis(pad.c_stick[0]), 0.5 - axis(pad.c_stick[1])])
}
#[test]
fn the_nunchuk_moves_pointing_to_the_other_stick() {
    let pad = |stick, c_stick| crate::Pad {
        stick,
        c_stick,
        ..Default::default()
    };
    let right = pad([128; 2], [255, 128]);
    let left = pad([0, 128], [128; 2]);
    // Without one the main stick keeps its exact mapping.
    assert_eq!(stick_aim(&right, false), [512, 384]);
    assert_eq!(stick_aim(&left, false), [0, 384]);
    // With one the C stick reaches both edges of the picture.
    assert_eq!(stick_aim(&left, true), aim([0.5, 0.5]));
    assert_eq!(stick_aim(&right, true), aim([1., 0.5]));
    assert_eq!(stick_aim(&pad([128; 2], [128, 255]), true), aim([0.5, 0.]));
    // A place in the picture is as exact as the camera, four times finer
    // than a position in bytes.
    assert_eq!(aim([0.5; 2]), camera([137, 156]));
    assert_eq!(aim([1., 0.]), camera([81, 230]));
    let steps = |n: i32| aim([0.5 + n as f32 / 448., 0.5])[0];
    assert!((0..200).all(|n| steps(n) - steps(n + 1) == 1));
    // The camera sees the bar move against the remote.
    assert!(aim([1., 0.5])[0] < aim([0., 0.5])[0]);
    assert!(aim([0.5, 0.])[1] < aim([0.5, 1.])[1]);
    let tilted = crate::Pad {
        buttons: crate::buttons::TILT,
        ..right
    };
    assert_eq!(stick_aim(&tilted, true), aim([0.5, 0.5]));
}
impl Bus {
    pub fn enable_wii(&mut self) {
        self.wii = Some(Box::new(Wii {
            mem2: crate::space::Ram::new(MEM2),
            pointer: None,
            nunchuk: false,
            storage: Storage::default(),
            message: 0,
            reply: 0,
            ctrl: 0,
            flags: 0,
            mask: 0,
        }));
        for (addr, v) in [
            (0xf8, 243_000_000),
            (0xfc, 729_000_000),
            (0x3100, RAM as u32),
            (0x3104, RAM as u32),
            (0x3110, 0x81800000),
            (0x3118, MEM2 as u32),
            (0x311c, MEM2 as u32),
            (0x3120, 0x93400000),
            (0x3124, 0x90000800),
            (0x3128, 0x933e0000),
            (0x3130, 0x933e0000),
            (0x3134, 0x93400000),
            (0x3138, 0x11),
        ] {
            self.put(addr, v);
        }
    }
    /// IOS runs on the host. Keep 8 MiB of the 64 MiB second bank
    /// reserved and place the 128 KiB IPC area immediately below it.
    /// The launch-time arena and IPC boundaries must move together.
    pub(crate) fn configure_disc_arena(&mut self) {
        const END: u32 = 0x9000_0000 + MEM2 as u32 - (8 << 20);
        const IPC: u32 = END - 0x20000;
        for (addr, value) in [(0x3120, END), (0x3128, IPC), (0x3130, IPC), (0x3134, END)] {
            self.put(addr, value);
        }
    }

    pub fn boot_identity(&self) -> u32 {
        let mut h = crc32fast::Hasher::new();
        h.update(&self.ram);
        if let Some(w) = &self.wii {
            h.update(b"Wii");
            h.update(&w.mem2);
        }
        h.finalize()
    }
    #[inline]
    pub fn mem2_offset(&self, a: u32, n: usize) -> Option<usize> {
        if self.wii.is_none() || a >> 30 == 1 {
            return None;
        }
        let at = (a & 0x3fff_ffff).checked_sub(0x10000000)? as usize;
        (at.checked_add(n)? <= MEM2).then_some(at)
    }
    pub fn bank_mut(&mut self, p: usize, len: usize) -> Option<&mut [u8]> {
        bank(
            &mut self.ram,
            self.wii.as_mut().map_or(&mut [], |w| &mut w.mem2[..]),
            p as u32,
            len,
        )
    }
}
#[test]
fn disc_arena_ends_at_the_ipc_pool() {
    let mut b = Bus::new();
    b.enable_wii();
    b.configure_disc_arena();
    let end = b.read(0x3120, 4);
    let ipc = b.read(0x3130, 4);
    assert_eq!(b.read(0x3128, 4), ipc);
    assert_eq!(b.read(0x3134, 4), end);
    assert_eq!(end - ipc, 0x20000);
    assert_eq!(b.mem2_offset(ipc, 0x20000), Some((56 << 20) - 0x20000));
    assert!(end < 0x90000000 + MEM2 as u32);
}

/// GCX_TRACE_IPC: print every IOS request (open paths, other requests with
/// their raw argument words) and its result to stderr.
pub(crate) fn trace_ipc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GCX_TRACE_IPC").is_some())
}
/// Both memory banks as the graphics unit addresses them; MEM2 is empty on
/// a GameCube.
pub(crate) fn banks<'a>(
    ram: &'a mut [u8],
    wii: &'a mut Option<Box<Wii>>,
) -> crate::mem::MemMut<'a> {
    let mem2 = wii
        .as_deref_mut()
        .map_or(Default::default(), |w| &mut w.mem2[..]);
    crate::mem::MemMut::new(ram, mem2)
}
pub(crate) fn bank<'a>(
    ram: &'a mut [u8],
    mem: &'a mut [u8],
    addr: u32,
    len: usize,
) -> Option<&'a mut [u8]> {
    if addr >> 30 == 1 {
        return None;
    }
    let p = (addr & 0x3fffffff) as usize;
    let (slice, offset) = if p >= 0x10000000 {
        (mem, p - 0x10000000)
    } else {
        (ram, p)
    };
    let bytes = slice.get_mut(offset..offset.checked_add(len)?)?;
    // Most callers write there.
    crate::space::touched(bytes);
    Some(bytes)
}
impl Wii {
    pub fn valid(&self) -> bool {
        self.mem2.len() == MEM2 && self.storage.valid() && self.ctrl & !0x36 == 0
    }
    pub fn irq(&self) -> bool {
        self.flags & self.mask & (1 << 30) != 0
    }
    pub fn read_reg(&self, p: usize) -> Option<u32> {
        Some(match p {
            0x0d000000 => self.message,
            0x0d000004 => self.ctrl,
            0x0d000008 => self.reply,
            0x0d000030 => self.flags,
            0x0d000034 => self.mask,
            _ => return None,
        })
    }
    pub fn write_reg(
        &mut self,
        p: usize,
        value: u32,
        ram: &mut [u8],
        disc: Option<&mut Partition>,
    ) -> bool {
        match p {
            0x0d000000 => self.message = value,
            0x0d000004 => {
                self.ctrl = (self.ctrl & !value & 6) | (value & 0x30);
                // The PPC may post a request while the previous reply is
                // still visible. Only an outstanding acknowledgement blocks it.
                if value & 1 != 0 && self.ctrl & 2 == 0 {
                    self.ctrl |= 2;
                    let a = self.message;
                    if a & 3 == 0
                        && let Some(buf) = bank(ram, &mut self.mem2, a, 32)
                    {
                        let mut words = [0; 8];
                        for (dst, src) in words.iter_mut().zip(buf.chunks_exact(4)) {
                            *dst = u32::from_be_bytes(src.try_into().unwrap());
                        }
                        let path = (trace_ipc() && words[0] == 1)
                            .then(|| bank(ram, &mut self.mem2, words[3], 64))
                            .flatten()
                            .map(|b| {
                                let n = b.iter().position(|&c| c == 0).unwrap_or(b.len());
                                String::from_utf8_lossy(&b[..n]).into_owned()
                            });
                        let rc = self
                            .storage
                            .command(a, words, ram, &mut self.mem2, disc)
                            .unwrap_or_else(|e| e);
                        if trace_ipc() {
                            let [op, _, fd, a, b, c, d, e] = words;
                            let rc = if rc == crate::storage::PENDING {
                                "pending".to_string()
                            } else {
                                rc.to_string()
                            };
                            match path {
                                Some(path) => eprintln!("ipc open {path:?} mode {b} -> {rc}"),
                                None => eprintln!(
                                    "ipc op {op} fd {fd} {a:#x} {b:#x} {c:#x} {d:#x} {e:#x} -> {rc}"
                                ),
                            }
                        }
                        // A pending request is acknowledged only. Pending
                        // requests are not saved in states.
                        if rc != crate::storage::PENDING {
                            if self.ctrl & 4 == 0 {
                                self.storage.done.push_front((a, rc));
                            } else {
                                self.storage.done.push_back((a, rc));
                            }
                        }
                    }
                }
            }
            0x0d000030 => self.flags &= !value,
            0x0d000034 => self.mask = value,
            _ => return false,
        }
        self.dispatch_reply(ram);
        true
    }
    pub(crate) fn update_remote(&mut self, ram: &mut [u8], pad: Option<crate::Pad>) {
        let input = pad.map(|pad| crate::bluetooth::Input {
            pad,
            aim: self
                .pointer
                .unwrap_or_else(|| stick_aim(&pad, self.nunchuk)),
            nunchuk: self.nunchuk,
        });
        self.storage
            .bt
            .tick(input, ram, &mut self.mem2, &mut self.storage.done);
        if !self.storage.done.is_empty() {
            self.dispatch_reply(ram);
        }
    }
    /// See `Storage`.
    pub fn drive_work(&mut self, ram: &mut [u8]) -> Option<(u64, usize)> {
        self.storage.drive_work(ram, &mut self.mem2)
    }
    pub fn finish_read(&mut self, ram: &mut [u8], disc: Option<&mut Partition>) {
        self.storage.finish_read(ram, &mut self.mem2, disc);
        self.dispatch_reply(ram);
    }
    fn dispatch_reply(&mut self, ram: &mut [u8]) {
        // A later completion waits until the guest has taken the last reply.
        let done = &mut self.storage.done;
        let ready = done.iter().position(|d| d.1 != crate::storage::PENDING);
        if self.ctrl & 4 == 0
            && let Some((at, rc)) = ready.and_then(|i| done.remove(i))
            && let Some(buf) = bank(ram, &mut self.mem2, at, 32)
        {
            let op = buf[..4].to_vec();
            buf[..4].copy_from_slice(&8u32.to_be_bytes());
            buf[4..8].copy_from_slice(&rc.to_be_bytes());
            buf[8..12].copy_from_slice(&op);
            self.reply = at;
            self.ctrl |= 4;
            if trace_ipc() {
                eprintln!("ipc reply {at:#x} -> {rc}");
            }
        }
        if self.ctrl & 0x14 == 0x14 || self.ctrl & 0x22 == 0x22 {
            self.flags |= 1 << 30
        }
    }
}

// Plain and encrypted partition layout, ticket and cluster IV:
// https://wiibrew.org/wiki/Wii_disc and https://wiibrew.org/wiki/Ticket
const TICKET_LEN: usize = 0x2a4;
const TICKET_KEY: usize = 0x1bf;
const TICKET_TITLE_ID: usize = 0x1dc;
const DISC_CLUSTER: usize = 0x8000;
const HASH_LEN: usize = 0x400;
const DATA_CLUSTER: usize = DISC_CLUSTER - HASH_LEN;
const CLUSTER_IV: usize = 0x3d0;
const WII_MAGIC: u32 = 0x5d1c_9ea3;
const WII_KEY_ENV: &str = "GCX_WII_KEY";

/// Largest TMD kept: the 0x1e4-byte header and 512 content records.
const TMD_MAX: usize = 0x1e4 + 512 * 36;

/// A contiguous data partition. All addresses below are byte offsets.
pub(crate) struct Partition {
    id: [u8; 32],
    pub(crate) partition_word: u32,
    data: crate::reader::Reader<Data>,
    /// Partition ticket (0x2a4 bytes) and TMD as stored on the disc, for
    /// the ES title queries. The ticket's title key stays encrypted.
    ticket: Vec<u8>,
    tmd: Vec<u8>,
}

/// What the thread for the disc needs.
struct Data {
    disc: crate::WiiDisc,
    start: u64,
    size: u64,
    encryption: Option<Encryption>,
}

/// Cluster data of an encrypted partition, decrypted one cluster at a time.
/// Key material stays in memory and is never logged or serialized.
struct Encryption {
    key: aes::Aes128,
    cluster: Option<(u64, Box<[u8]>)>,
}

impl Partition {
    pub fn id(&self) -> &[u8] {
        &self.id
    }
    /// Title ID from the partition ticket.
    pub fn title_id(&self) -> u64 {
        u64::from_be_bytes(
            self.ticket[TICKET_TITLE_ID..TICKET_TITLE_ID + 8]
                .try_into()
                .unwrap(),
        )
    }
    pub fn ticket(&self) -> &[u8] {
        &self.ticket
    }
    /// Unencrypted disc bytes outside the partition, limited to the ranges
    /// /dev/di UnencryptedRead allows: the disc header area below 0x50000
    /// and 0x20 bytes at 0x118280000 and 0x1fb500000.
    pub fn read_raw(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), u32> {
        let end = offset.checked_add(buf.len() as u64).ok_or(0u32)?;
        let allowed =
            end <= 0x50000 || [0x1_1828_0000, 0x1_fb50_0000].contains(&offset) && buf.len() <= 0x20;
        // IOS range validation is separate from the drive's SCSI sense code.
        if !allowed {
            return Err(0);
        }
        let mut data = self.data.source();
        if end > data.disc.size() {
            return Err(0x052100);
        }
        data.disc.read_at(offset, buf).map_err(|_| 0x031100)
    }
    pub fn tmd(&self) -> &[u8] {
        &self.tmd
    }
    pub fn read(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
        self.data.read(offset, buf)
    }
    /// The guest has started a read.
    pub fn expect(&mut self, offset: u64, len: usize) {
        self.data.expect(offset, len)
    }
    // https://wiibrew.org/wiki/Wiidisc
    /// `keys` are host-supplied common key candidates. When empty the file
    /// named by GCX_WII_KEY is used.
    pub fn open(mut disc: crate::WiiDisc, keys: &[[u8; 16]]) -> Result<Self, String> {
        let encrypted = disc.header()[0x61] == 0;
        if !encrypted && disc.header()[0x60] == 0 {
            return Err("Only plain contiguous Wii partition data is supported".into());
        }
        let field =
            |buf: &[u8], off| u32::from_be_bytes(buf[off..off + 4].try_into().unwrap()) as u64;
        let mut table = [0; 32];
        disc.read_at(0x40000, &mut table)?;
        for group in table.chunks_exact(8) {
            let count = field(group, 0);
            if count > 128 {
                return Err("Invalid Wii partition count".into());
            }
            for i in 0..count {
                let mut entry = [0; 8];
                disc.read_at(4 * field(group, 4) + i * 8, &mut entry)?;
                if field(&entry, 4) != 0 {
                    continue;
                }
                let base = field(&entry, 0) * 4;
                // Partition header: ticket, TMD size and offset (in words),
                // then the data offset and size at 0x2b8.
                let mut head = vec![0; 0x2c0];
                disc.read_at(base, &mut head)?;
                let start = base + field(&head, 0x2b8) * 4;
                let size = field(&head, 0x2bc) * 4;
                if start < base + 0x2c0 || size < 0x2440 || start + size > disc.size() {
                    return Err("Invalid Wii data extent".into());
                }
                // Homebrew images may carry no TMD (size 0); the ES title
                // queries then report it missing.
                let tmd_len = field(&head, 0x2a4) as usize;
                let tmd_at = base + field(&head, 0x2a8) * 4;
                if tmd_len != 0
                    && (!(0x1e4..=TMD_MAX).contains(&tmd_len)
                        || tmd_at + tmd_len as u64 > disc.size())
                {
                    return Err("Invalid Wii partition TMD".into());
                }
                let mut tmd = vec![0; tmd_len];
                if tmd_len != 0 {
                    disc.read_at(tmd_at, &mut tmd)?;
                }
                head.truncate(TICKET_LEN);
                let id = disc.header()[..32].try_into().unwrap();
                let mut data = Data {
                    disc,
                    start,
                    size,
                    encryption: None,
                };
                if encrypted {
                    data.unlock(keys, &head)?;
                }
                return Ok(Self {
                    id,
                    partition_word: (base / 4) as u32,
                    data: crate::reader::Reader::new(data),
                    ticket: head,
                    tmd,
                });
            }
        }
        Err("Missing Wii game partition".into())
    }
}

impl crate::reader::Source for Data {
    fn size(&self) -> u64 {
        self.size
    }
    fn read(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
        if offset
            .checked_add(buf.len() as u64)
            .is_none_or(|end| end > self.size)
        {
            return Err("Read outside Wii partition".into());
        }
        if self.encryption.is_none() {
            return self.disc.read_at(self.start + offset, buf);
        }
        let mut done = 0;
        while done < buf.len() {
            let position = offset + done as u64;
            let cluster = position / DATA_CLUSTER as u64;
            let within = (position % DATA_CLUSTER as u64) as usize;
            let count = (DATA_CLUSTER - within).min(buf.len() - done);
            self.load_cluster(cluster)?;
            let (_, data) = self
                .encryption
                .as_ref()
                .and_then(|encryption| encryption.cluster.as_ref())
                .ok_or("Wii cluster was not decrypted")?;
            buf[done..done + count].copy_from_slice(&data[within..within + count]);
            done += count;
        }
        Ok(())
    }
}
impl Data {
    fn load_cluster(&mut self, cluster: u64) -> Result<(), String> {
        let Some(encryption) = self.encryption.as_mut() else {
            return Ok(());
        };
        if encryption
            .cluster
            .as_ref()
            .is_some_and(|(cached, _)| *cached == cluster)
        {
            return Ok(());
        }
        let at = cluster
            .checked_mul(DISC_CLUSTER as u64)
            .and_then(|delta| self.start.checked_add(delta))
            .ok_or("Wii cluster offset overflow")?;
        let mut raw = vec![0u8; DISC_CLUSTER];
        self.disc.read_at(at, &mut raw)?;
        let iv: [u8; 16] = raw[CLUSTER_IV..CLUSTER_IV + 16].try_into().unwrap();
        aes::cbc_decrypt(&encryption.key, &iv, &mut raw[HASH_LEN..]);
        encryption.cluster = Some((cluster, raw[HASH_LEN..].to_vec().into_boxed_slice()));
        Ok(())
    }
    /// Unlocks a retail partition with a host-supplied common-key candidate
    /// or one from the file named by GCX_WII_KEY: the candidate decrypts the
    /// ticket title key, and the title key must decrypt the Wii magic and
    /// disc ID at the start of cluster 0. Key material is never logged,
    /// printed or serialized.
    fn unlock(&mut self, keys: &[[u8; 16]], ticket: &[u8]) -> Result<(), String> {
        let disc = &mut self.disc;
        let name = String::from_utf8_lossy(&disc.header()[..6]).into_owned();
        let unavailable = |reason: &str| {
            format!(
                "Wii disc {name} recognized. Encrypted partition: {reason} \
                 Enter the Wii common key in the settings or set GCX_WII_KEY to a key \
                 file holding it, or use a Wii homebrew DOL or a plain homebrew disc."
            )
        };
        let title_id: [u8; 8] = ticket[TICKET_TITLE_ID..TICKET_TITLE_ID + 8]
            .try_into()
            .unwrap();
        let encrypted_title_key: [u8; 16] = ticket[TICKET_KEY..TICKET_KEY + 16].try_into().unwrap();
        let mut title_iv = [0u8; 16];
        title_iv[..8].copy_from_slice(&title_id);
        let candidates = if keys.is_empty() {
            let Some(path) = std::env::var_os(WII_KEY_ENV) else {
                return Err(unavailable("no Wii common key is set."));
            };
            match std::fs::read(&path) {
                Ok(bytes) => key_candidates(&bytes),
                Err(e) => {
                    return Err(unavailable(&format!(
                        "the GCX_WII_KEY file could not be read ({e})."
                    )));
                }
            }
        } else {
            keys.to_vec()
        };
        if candidates.is_empty() {
            return Err(unavailable("the GCX_WII_KEY file holds no candidate key."));
        }
        let mut head = vec![0u8; HASH_LEN + 2 * 0x400];
        disc.read_at(self.start, &mut head)?;
        let cluster_iv: [u8; 16] = head[CLUSTER_IV..CLUSTER_IV + 16].try_into().unwrap();
        let ciphertext = head[HASH_LEN..].to_vec();
        let outer: [u8; 4] = disc.header()[..4].try_into().unwrap();
        for candidate in &candidates {
            let mut title_key = encrypted_title_key;
            aes::cbc_decrypt(&aes::Aes128::new(candidate), &title_iv, &mut title_key);
            let key = aes::Aes128::new(&title_key);
            let mut check = ciphertext.clone();
            aes::cbc_decrypt(&key, &cluster_iv, &mut check);
            let magic = u32::from_be_bytes(check[0x18..0x1c].try_into().unwrap());
            if magic == WII_MAGIC && check[..4] == outer {
                self.size = self.size / DISC_CLUSTER as u64 * DATA_CLUSTER as u64;
                self.encryption = Some(Encryption { key, cluster: None });
                return Ok(());
            }
        }
        Err(unavailable("no common key candidate unlocks it."))
    }
}

/// Candidate common keys from a GCX_WII_KEY file: exactly 16 bytes are one
/// raw key, otherwise every standalone 32-hex-digit token outside '#'
/// comments is a candidate.
pub(crate) fn key_candidates(bytes: &[u8]) -> Vec<[u8; 16]> {
    if let Ok(raw) = <[u8; 16]>::try_from(bytes) {
        return vec![raw];
    }
    let text = String::from_utf8_lossy(bytes);
    let mut keys: Vec<[u8; 16]> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or_default();
        for token in line.split(|c: char| !c.is_ascii_alphanumeric()) {
            if token.len() != 32 || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
                continue;
            }
            let mut key = [0u8; 16];
            for (i, pair) in token.as_bytes().chunks_exact(2).enumerate() {
                key[i] = hex_digit(pair[0]) << 4 | hex_digit(pair[1]);
            }
            if seen.insert(key) {
                keys.push(key);
            }
        }
    }
    keys
}

fn hex_digit(byte: u8) -> u8 {
    match byte {
        b'0'..=b'9' => byte - b'0',
        b'a'..=b'f' => byte - b'a' + 10,
        _ => byte - b'A' + 10,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let dir = std::env::temp_dir().join(format!(
                "gcx-wii-{}-{tag}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn write(&self, name: &str, bytes: &[u8]) -> std::path::PathBuf {
            let path = self.0.join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    // Synthetic test-only keys. Neither is a real console key.
    const COMMON: [u8; 16] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
        0x0f,
    ];
    const TITLE: [u8; 16] = [
        0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e,
        0x1f,
    ];
    const TITLE_ID: [u8; 8] = *b"TESTID01";
    const DISC_ID: [u8; 4] = *b"ZTST";
    const BASE: usize = 0x50000;
    const DATA: usize = 0x58000;
    const CLUSTERS: usize = 3;

    fn pattern(offset: u64) -> u8 {
        ((offset.wrapping_mul(0x9E37_79B9) >> 11) ^ offset) as u8
    }

    /// Small encrypted retail-style image: outer header with the encrypted
    /// partition flag, ticket, partition table and `CLUSTERS` encrypted
    /// clusters. Returns the image and the expected decrypted partition bytes.
    fn encrypted_image() -> (Vec<u8>, Vec<u8>) {
        let logical = CLUSTERS * DATA_CLUSTER;
        let mut plain: Vec<u8> = (0..logical as u64).map(pattern).collect();
        plain[..4].copy_from_slice(&DISC_ID);
        plain[0x18..0x1c].copy_from_slice(&WII_MAGIC.to_be_bytes());
        let mut image = vec![0u8; DATA + CLUSTERS * DISC_CLUSTER];
        image[..6].copy_from_slice(b"ZTST01");
        image[0x18..0x1c].copy_from_slice(&WII_MAGIC.to_be_bytes());
        image[0x20..0x2e].copy_from_slice(b"SYNTHETIC DISC");
        image[0x40000..0x40004].copy_from_slice(&1u32.to_be_bytes());
        image[0x40004..0x40008].copy_from_slice(&(0x40020u32 / 4).to_be_bytes());
        image[0x40020..0x40024].copy_from_slice(&(BASE as u32 / 4).to_be_bytes());
        // Ticket: title key encrypted by the common key with the title ID as IV.
        let mut iv = [0u8; 16];
        iv[..8].copy_from_slice(&TITLE_ID);
        let mut title_key = TITLE;
        aes::cbc_encrypt(&aes::Aes128::new(&COMMON), &iv, &mut title_key);
        image[BASE + TICKET_KEY..BASE + TICKET_KEY + 16].copy_from_slice(&title_key);
        image[BASE + TICKET_TITLE_ID..BASE + TICKET_TITLE_ID + 8].copy_from_slice(&TITLE_ID);
        // TMD with one content record, 0x400 bytes into the partition.
        let tmd = BASE + 0x400;
        image[BASE + 0x2a4..BASE + 0x2a8].copy_from_slice(&(0x1e4u32 + 36).to_be_bytes());
        image[BASE + 0x2a8..BASE + 0x2ac].copy_from_slice(&(0x400u32 / 4).to_be_bytes());
        image[tmd + 0x18c..tmd + 0x194].copy_from_slice(&TITLE_ID);
        image[tmd + 0x1de..tmd + 0x1e0].copy_from_slice(&1u16.to_be_bytes());
        // Data offset and size are word counts from the partition start.
        image[BASE + 0x2b8..BASE + 0x2bc]
            .copy_from_slice(&((DATA - BASE) as u32 / 4).to_be_bytes());
        image[BASE + 0x2bc..BASE + 0x2c0]
            .copy_from_slice(&(CLUSTERS as u32 * DISC_CLUSTER as u32 / 4).to_be_bytes());
        let cipher = aes::Aes128::new(&TITLE);
        for cluster in 0..CLUSTERS {
            let mut raw = vec![0u8; DISC_CLUSTER];
            for (i, byte) in raw[..HASH_LEN].iter_mut().enumerate() {
                *byte = pattern(0x1000_0000 + cluster as u64 * 0x8000 + i as u64);
            }
            let cluster_iv: [u8; 16] = raw[CLUSTER_IV..CLUSTER_IV + 16].try_into().unwrap();
            raw[HASH_LEN..]
                .copy_from_slice(&plain[cluster * DATA_CLUSTER..(cluster + 1) * DATA_CLUSTER]);
            aes::cbc_encrypt(&cipher, &cluster_iv, &mut raw[HASH_LEN..]);
            let at = DATA + cluster * DISC_CLUSTER;
            image[at..at + DISC_CLUSTER].copy_from_slice(&raw);
        }
        (image, plain)
    }

    // The STM event hook is acknowledged but stays without a reply.
    #[test]
    fn pending_request_is_acknowledged_without_reply() {
        let mut wii = Wii {
            pointer: None,
            nunchuk: false,
            mem2: crate::space::Ram::new(MEM2),
            storage: Storage::default(),
            message: 0,
            reply: 0,
            ctrl: 0,
            flags: 0,
            mask: 0,
        };
        let mut ram = vec![0u8; 0x4000];
        let put = |ram: &mut [u8], at: usize, words: &[u32]| {
            for (i, w) in words.iter().enumerate() {
                ram[at + 4 * i..at + 4 * i + 4].copy_from_slice(&w.to_be_bytes());
            }
        };
        ram[0x1100..0x1112].copy_from_slice(b"/dev/stm/eventhook");
        put(&mut ram, 0x1000, &[1, 0, 0, 0x1100, 0, 0, 0, 0]);
        let send = |wii: &mut Wii, ram: &mut [u8], at: u32| {
            wii.write_reg(0x0d000000, at, ram, None);
            wii.write_reg(0x0d000004, 1, ram, None);
        };
        send(&mut wii, &mut ram, 0x1000);
        assert_eq!(wii.ctrl & 6, 6);
        assert_eq!(wii.reply, 0x1000);
        let fd = u32::from_be_bytes(ram[0x1004..0x1008].try_into().unwrap());
        // Acknowledge both, then register the event hook.
        wii.write_reg(0x0d000004, 6, &mut ram, None);
        put(&mut ram, 0x1040, &[6, 0, fd, 0x1000, 0, 0, 0x1200, 0x20]);
        send(&mut wii, &mut ram, 0x1040);
        assert_eq!(wii.ctrl & 6, 2, "acknowledged, no reply");
        assert_eq!(wii.reply, 0x1000);
        assert_eq!(ram[0x1040..0x1044], 6u32.to_be_bytes());

        // A Bluetooth event read waits; an HCI Reset answers at once and
        // the read's reply follows after the guest takes that one.
        wii.write_reg(0x0d000004, 6, &mut ram, None);
        ram[0x1100..0x1114].copy_from_slice(b"/dev/usb/oh1/57e/305");
        put(&mut ram, 0x1080, &[1, 0, 0, 0x1100, 0, 0, 0, 0]);
        send(&mut wii, &mut ram, 0x1080);
        let bt = u32::from_be_bytes(ram[0x1084..0x1088].try_into().unwrap());
        wii.write_reg(0x0d000004, 6, &mut ram, None);
        // Interrupt read: endpoint 0x81, big-endian length 0x40, buffer.
        ram[0x1300] = 0x81;
        ram[0x1310..0x1312].copy_from_slice(&[0, 0x40]);
        put(&mut ram, 0x1200, &[0x1300, 1, 0x1310, 2, 0x2000, 0x40]);
        put(&mut ram, 0x10c0, &[7, 0, bt, 2, 2, 1, 0x1200, 0]);
        send(&mut wii, &mut ram, 0x10c0);
        assert_eq!(wii.ctrl & 6, 2);
        wii.write_reg(0x0d000004, 2, &mut ram, None);
        // Control transfer carrying HCI Reset (03 0c 00).
        ram[0x1400] = 0x20;
        ram[0x1440..0x1442].copy_from_slice(&3u16.to_le_bytes());
        ram[0x1480..0x1483].copy_from_slice(&[0x03, 0x0c, 0]);
        put(
            &mut ram,
            0x1240,
            &[
                0x1400, 1, 0x1410, 1, 0x1420, 2, 0x1430, 2, 0x1440, 2, 0x1450, 1, 0x1480, 3,
            ],
        );
        put(&mut ram, 0x1100, &[7, 0, bt, 0, 6, 1, 0x1240, 0]);
        send(&mut wii, &mut ram, 0x1100);
        assert_eq!((wii.reply, wii.ctrl & 6), (0x1100, 6));
        assert_eq!(ram[0x1104..0x1108], 3u32.to_be_bytes());
        wii.write_reg(0x0d000004, 6, &mut ram, None);
        assert_eq!((wii.reply, wii.ctrl & 6), (0x10c0, 4));
        assert_eq!(ram[0x10c0..0x10cc], [0, 0, 0, 8, 0, 0, 0, 6, 0, 0, 0, 7]);
        assert_eq!(ram[0x2000..0x2006], [0x0e, 4, 1, 0x03, 0x0c, 0]);
        // A new control transfer overlaps the unconsumed event.
        put(&mut ram, 0x1140, &[7, 0, bt, 0, 6, 1, 0x1240, 0]);
        send(&mut wii, &mut ram, 0x1140);
        assert_eq!((wii.reply, wii.ctrl & 6), (0x10c0, 6));
        wii.write_reg(0x0d000004, 6, &mut ram, None);
        assert_eq!((wii.reply, wii.ctrl & 6), (0x1140, 4));
        assert_eq!(ram[0x1144..0x1148], 3u32.to_be_bytes());
    }

    #[test]
    fn key_file_candidates() {
        assert_eq!(key_candidates(&COMMON), vec![COMMON]);
        let text = b"# synthetic keys\n\
            first = 101112131415161718191a1b1c1d1e1f  # ignored tail\n\
            second 000102030405060708090A0B0C0D0E0F\n\
            second 000102030405060708090a0b0c0d0e0f\n\
            0x101112131415161718191a1b1c1d1e1f\n\
            nothex 101112131415161718191a1b1c1d1e1g\n\
            long 101112131415161718191a1b1c1d1e1f00\n\
            # 202122232425262728292a2b2c2d2e2f\n";
        assert_eq!(key_candidates(text), vec![TITLE, COMMON]);
        assert!(key_candidates(b"# 000102030405060708090a0b0c0d0e0f\n").is_empty());
        assert!(key_candidates(b"no keys here").is_empty());
    }

    #[test]
    fn the_drive_answers_in_order_and_after_its_time() {
        let dir = TempDir::new("drive");
        let (image, plain) = encrypted_image();
        let path = dir.write("drive.iso", &image);
        let open = || Partition::open(crate::WiiDisc::open(&path).unwrap(), &[COMMON]).unwrap();
        let mut m = crate::GameCube::new();
        m.state.bus.enable_wii();
        m.state.bus.wii_disc = Some(open());
        fn send(b: &mut crate::bus::Bus, at: u32, words: [u32; 8]) {
            for (i, w) in words.iter().enumerate() {
                b.write(0x9000_0000 + at + 4 * i as u32, 4, *w)
            }
            b.write(0xcd00_0034, 4, 1 << 30);
            b.write(0xcd00_0000, 4, 0x1000_0000 + at);
            b.write(0xcd00_0004, 4, 0x31);
            // It has been taken.
            assert_ne!(b.read(0xcd00_0004, 4) & 2, 0);
            b.write(0xcd00_0004, 4, 0x32);
        }
        /// The request that is answered now and its result.
        fn answer(b: &mut crate::bus::Bus) -> Option<(u32, i32)> {
            (b.read(0xcd00_0004, 4) & 4 != 0).then(|| {
                let at = b.read(0xcd00_0008, 4);
                b.write(0xcd00_0004, 4, 0x34);
                let result = b.read(at + 0x8000_0004, 4) as i32;
                (at - 0x1000_0000, result)
            })
        }
        let b = &mut m.state.bus;
        for (i, c) in b"/dev/di\0".iter().enumerate() {
            b.write(0x9000_1f00 + i as u32, 1, u32::from(*c));
        }
        send(b, 0x1000, [1, 0, 0, 0x1000_1f00, 0, 0, 0, 0]);
        let (_, drive) = answer(b).unwrap();
        // Two reads and a question to the drive.
        let read = |b: &mut crate::bus::Bus, i: u32, place: u32, len: u32| {
            let command = 0x1000_2000 + 32 * i;
            for (at, word) in [(0, 0x7100_0000), (4, len), (8, place / 4)] {
                b.write(0x8000_0000 + command + at, 4, word);
            }
            let out = 0x1010_0000 + i * 0x1_0000;
            send(
                b,
                0x1100 + 32 * i,
                [6, 0, drive as u32, 0x71, command, 32, out, len],
            );
        };
        read(b, 0, 0x7000, 0x2000);
        read(b, 1, 0x100, 0x40);
        send(b, 0x1140, [6, 0, drive as u32, 0x88, 0, 0, 0x1000_3000, 32]);
        assert_eq!(answer(b), None);
        assert_eq!(b.read(0x9010_0000, 4), 0);
        // Files that are not on the disc do not have to wait.
        send(b, 0x1160, [1, 0, 0, 0x1000_2000, 0, 0, 0, 0]);
        assert_eq!(answer(b).unwrap().0, 0x1160);
        // A state in between.
        let state = m.save_state();
        for _ in 0..2 {
            let b = &mut m.state.bus;
            for (at, place, len) in [(0x1100, 0x7000, 0x2000), (0x1120, 0x100, 0x40)] {
                let start = b.cycles;
                b.cycles = b.di_due - 1;
                b.tick();
                assert_eq!(answer(b), None);
                b.cycles += 1;
                assert!(b.cycles - start > 729_000_000 / 5000);
                b.tick();
                assert_eq!(answer(b), Some((at, 1)));
                let out = 0x9010_0000 + (at - 0x1100) / 32 * 0x1_0000;
                for i in 0..len {
                    let right = u32::from(plain[(place + i) as usize]);
                    assert_eq!(b.read(out + i, 1), right);
                }
                assert_eq!(b.read(out + len, 4), 0);
            }
            b.cycles = b.di_due;
            b.tick();
            assert_eq!(answer(b), Some((0x1140, 1)));
            assert_eq!(b.read(0x9000_3000, 4), 2);
            assert_eq!(b.di_due, u64::MAX);
            m.load_state(&state).unwrap();
        }
    }

    // The only test that touches GCX_WII_KEY, so no other test observes it.
    #[test]
    fn encrypted_partition_unlocks_and_reads() {
        let dir = TempDir::new("enc");
        let (image, plain) = encrypted_image();
        let disc_path = dir.write("enc.iso", &image);
        let open =
            |path: &std::path::Path| Partition::open(crate::WiiDisc::open(path).unwrap(), &[]);

        // Without GCX_WII_KEY the encrypted-disc error still names encryption.
        unsafe { std::env::remove_var(WII_KEY_ENV) };
        let err = open(&disc_path).err().unwrap();
        assert!(err.contains("Encrypted"), "{err}");

        // Host-supplied candidates work without GCX_WII_KEY and take its place.
        let with =
            |keys: &[[u8; 16]]| Partition::open(crate::WiiDisc::open(&disc_path).unwrap(), keys);
        assert_eq!(with(&[COMMON]).unwrap().id(), &image[..32]);
        assert!(with(&[TITLE]).err().unwrap().contains("Encrypted"));
        let typed = key_candidates(b" 000102030405060708090a0b0c0d0e0f ");
        assert_eq!(with(&typed).unwrap().id(), &image[..32]);

        // An unmatched candidate is rejected.
        let wrong = dir.write("wrong.key", &TITLE);
        unsafe { std::env::set_var(WII_KEY_ENV, &wrong) };
        let err = open(&disc_path).err().unwrap();
        assert!(err.contains("Encrypted"), "{err}");

        // A raw 16-byte key file unlocks the partition.
        let raw = dir.write("raw.key", &COMMON);
        unsafe { std::env::set_var(WII_KEY_ENV, &raw) };
        let mut part = open(&disc_path).unwrap();
        assert_eq!(part.id(), &image[..32]);
        // The ticket and TMD are kept for the ES title queries.
        assert_eq!(part.title_id(), u64::from_be_bytes(TITLE_ID));
        assert_eq!(part.ticket(), &image[BASE..BASE + TICKET_LEN]);
        assert_eq!(part.tmd(), &image[BASE + 0x400..BASE + 0x400 + 0x1e4 + 36]);
        let logical = CLUSTERS * DATA_CLUSTER;
        let mut whole = vec![0u8; logical];
        part.read(0, &mut whole).unwrap();
        assert_eq!(whole, plain);
        assert!(part.read(logical as u64 - 1, &mut [0u8; 1]).is_ok());
        assert!(part.read(logical as u64, &mut [0u8; 1]).is_err());
        assert!(part.read(logical as u64 - 1, &mut [0u8; 2]).is_err());
        assert!(part.read(0, &mut vec![0u8; logical + 1]).is_err());

        // Spans crossing one and two cluster boundaries, and the first
        // cluster again after the cache moved on.
        for (at, len) in [
            (DATA_CLUSTER - 5, 0x20),
            (2 * DATA_CLUSTER - 3, 0x20),
            (DATA_CLUSTER + 7, 0x30),
            (5, 3),
            (2 * DATA_CLUSTER, DATA_CLUSTER),
        ] {
            let mut buf = vec![0u8; len];
            part.read(at as u64, &mut buf).unwrap();
            assert_eq!(buf, plain[at..at + len], "span {at:#x}+{len:#x}");
        }
        let (mut second, mut first) = ([0u8; 4], [0u8; 4]);
        part.read(DATA_CLUSTER as u64 + 1, &mut second).unwrap();
        part.read(1, &mut first).unwrap();
        assert_eq!(second, plain[DATA_CLUSTER + 1..DATA_CLUSTER + 5]);
        assert_eq!(first, plain[1..5]);

        // Hex text: a wrong token first, the matching key later; comments and
        // non-standalone tokens are ignored.
        let hex = dir.write(
            "hex.key",
            b"# synthetic candidates only\n\
              wrong = 101112131415161718191a1b1c1d1e1f\n\
              right = 000102030405060708090A0B0C0D0E0F # common key\n\
              long  000102030405060708090a0b0c0d0e0f00\n\
              # 202122232425262728292a2b2c2d2e2f\n",
        );
        unsafe { std::env::set_var(WII_KEY_ENV, &hex) };
        let mut part = open(&disc_path).unwrap();
        let mut buf = vec![0u8; 0x40];
        part.read((DATA_CLUSTER - 8) as u64, &mut buf).unwrap();
        assert_eq!(buf, plain[DATA_CLUSTER - 8..DATA_CLUSTER + 0x38]);
        unsafe { std::env::remove_var(WII_KEY_ENV) };
    }
}
