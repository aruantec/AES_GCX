//! Private per-machine IOS storage. Guest names never become host paths.
//! Command layouts: https://wiibrew.org/wiki//dev/fs and /wiki//dev/sdio
use crate::{GameCube, wii::bank};
use bincode::Options;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
const MAX_NAND: usize = 16 << 20;
const MAX_SD: usize = 64 << 20;
const MAX_FILES: usize = 1024;
const CLUSTER: usize = 0x4000;
// The default SYSCONF entry points are public for the boot integration that
// will call them; until then only the tests use them.
const SYSCONF: &str = "/shared2/sys/SYSCONF";
const SYSCONF_LEN: usize = CLUSTER;
const SYSCONF_LOOKUP: usize = 0x3fae;
const SYSCONF_END: usize = 0x3ffc;
type Reply = Result<i32, i32>;
#[derive(Serialize, Deserialize)]
struct Handle {
    name: String,
    mode: u32,
    pos: usize,
}
#[derive(Default, Serialize, Deserialize)]
pub(crate) struct Storage {
    files: BTreeMap<String, Vec<u8>>,
    handles: [Option<Handle>; 16],
    pub(crate) sd: Vec<u8>,
    /// Title ID of the booted disc, whose data directory must exist. Not
    /// part of states or save archives.
    #[serde(skip)]
    pub(crate) title: Option<u64>,
    // Guest boot keeps the mounted volume outside the emulated machine.
    // Save exports must never persist the temporary session.
    #[serde(skip)]
    pub(crate) mounted: Option<BTreeMap<String, Vec<u8>>>,
    /// Bluetooth controller and the requests it completed later (request
    /// address, result), delivered by the IPC layer. Not part of states.
    #[serde(skip)]
    pub(crate) bt: crate::bluetooth::Controller,
    /// Requests that wait for a change of the SD slot: 1 for a card that comes and 2 for
    /// one that goes. Not part of states.
    #[serde(skip)]
    slot: Vec<(u32, u32)>,
    #[serde(skip)]
    drive_error: u32,
    #[serde(skip)]
    rtc: u64,
    #[serde(skip)]
    utc: Option<u64>,
    #[serde(skip)]
    pub(crate) done: std::collections::VecDeque<(u32, i32)>,
}
fn valid_name(s: &str) -> bool {
    s.len() < 64
        && s.starts_with('/')
        && !s.contains(['\0', '\\'])
        && s[1..].split('/').all(|c| !matches!(c, "" | "." | ".."))
}
fn name(buf: &[u8]) -> Result<String, i32> {
    let n = buf.iter().position(|&b| b == 0).ok_or(-101)?;
    let s = std::str::from_utf8(&buf[..n]).map_err(|_| -101)?;
    if !valid_name(s) {
        return Err(-101);
    }
    Ok(s.into())
}
fn regular_name(buf: &[u8]) -> Result<String, i32> {
    let path = name(buf)?;
    if path.starts_with("/dev/") {
        return Err(-102);
    }
    Ok(path)
}
// Directory lookups also accept the root path "/".
fn dir_name(buf: &[u8]) -> Result<String, i32> {
    let n = buf.iter().position(|&b| b == 0).ok_or(-101)?;
    let s = std::str::from_utf8(&buf[..n]).map_err(|_| -101)?;
    if s != "/" && !valid_name(s) {
        return Err(-101);
    }
    if s.starts_with("/dev/") {
        return Err(-102);
    }
    Ok(s.into())
}
// Directories are explicit entries named with a trailing slash and no data,
// so older save archives and states, which never hold such keys, still load.
// A directory also exists whenever any entry lies below its path.
fn dir_key(path: &str) -> String {
    format!("{path}/")
}
fn is_marker(key: &str) -> bool {
    key.len() > 1 && key.ends_with('/')
}
fn below(key: &str, path: &str) -> bool {
    path == "/"
        || key.len() > path.len() && key.starts_with(path) && key.as_bytes()[path.len()] == b'/'
}
// Strict parent prefixes of a file or directory path.
fn ancestors(path: &str) -> impl Iterator<Item = &str> {
    path.char_indices()
        .skip(1)
        .filter(|&(_, c)| c == '/')
        .map(|(i, _)| &path[..i])
}
fn valid_entry(key: &str) -> bool {
    let path = if is_marker(key) {
        &key[..key.len() - 1]
    } else {
        key
    };
    valid_name(path) && !path.starts_with("/dev/")
}
fn files_valid(files: &BTreeMap<String, Vec<u8>>) -> bool {
    files.len() <= MAX_FILES
        && files
            .iter()
            .all(|(key, data)| valid_entry(key) && (!is_marker(key) || data.is_empty()))
        && files.values().map(Vec::len).sum::<usize>() <= MAX_NAND
        && files.iter().all(|(key, _)| {
            let path = if is_marker(key) {
                &key[..key.len() - 1]
            } else {
                key
            };
            !(is_marker(key) && files.contains_key(path))
                && !ancestors(path).any(|parent| files.contains_key(parent))
        })
}
fn sd_valid(n: usize) -> bool {
    n > 0 && n <= MAX_SD && n.is_multiple_of(512)
}
fn word(buf: &[u8], i: usize) -> u32 {
    u32::from_be_bytes(buf[4 * i..4 * i + 4].try_into().unwrap())
}
impl GameCube {
    fn storage_mut(&mut self) -> Result<&mut Storage, String> {
        self.state
            .bus
            .wii
            .as_mut()
            .map(|w| &mut w.storage)
            .ok_or_else(|| "Wii mode required".into())
    }
    /// Export the private Wii file store. It is not a raw NAND dump.
    pub fn wii_saves(&self) -> Option<Vec<u8>> {
        let store = &self.state.bus.wii.as_ref()?.storage;
        let files = store.mounted.as_ref().unwrap_or(&store.files);
        let mut bytes = b"GCXWFS01".to_vec();
        bincode::serialize_into(&mut bytes, files).ok()?;
        bytes.extend(crc32fast::hash(&bytes).to_le_bytes());
        Some(bytes)
    }
    pub fn load_wii_saves(&mut self, data: &[u8]) -> Result<(), String> {
        let region = sysconf_region(self.state.bus.ram[3]);
        let store = self.storage_mut()?;
        if store.mounted.is_some() {
            return Err("Restart Wii before replacing a guest session's save volume".into());
        }
        if store.handles.iter().any(Option::is_some) {
            return Err("Close IOS files first".into());
        }
        if !(20..=MAX_NAND + 131072).contains(&data.len())
            || &data[..8] != b"GCXWFS01"
            || crc32fast::hash(&data[..data.len() - 4]).to_le_bytes() != data[data.len() - 4..]
        {
            return Err("Invalid Wii save archive".into());
        }
        let files = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(data.len() as u64)
            .reject_trailing_bytes()
            .deserialize(&data[8..data.len() - 4])
            .map_err(|e| e.to_string())?;
        if !files_valid(&files) {
            return Err("Invalid Wii save entries".into());
        }
        store.files = files;
        // Archives written before SYSCONF existed lack it; games read it.
        store.ensure_sysconf(region, true);
        if let Some(file) = store.files.get_mut(SYSCONF) {
            register_missing_remote(file);
        }
        store.ensure_setting(region);
        if let Some(id) = store.title {
            store.ensure_title_data(id);
        }
        Ok(())
    }
    /// Mount a private copy of a sector-aligned raw SD card.
    pub fn mount_sd(&mut self, image: &[u8]) -> Result<(), String> {
        let s = self.storage_mut()?;
        if !s.sd.is_empty() {
            return Err("SD slot occupied".into());
        }
        if !sd_valid(image.len()) {
            return Err("Expected 512-byte sectors up to 64 MiB".into());
        }
        s.sd = image.to_vec();
        s.slot_changed(1);
        Ok(())
    }
    pub fn sd_card(&self) -> Option<&[u8]> {
        let data = &self.state.bus.wii.as_ref()?.storage.sd;
        (!data.is_empty()).then_some(data.as_slice())
    }
    pub fn eject_sd(&mut self) -> Option<Vec<u8>> {
        let s = self.storage_mut().ok()?;
        if s.sd.is_empty() {
            return None;
        }
        s.slot_changed(2);
        Some(std::mem::take(&mut s.sd))
    }
}
const DI: &str = "/dev/di";
const FS: &str = "/dev/fs";
const SD: &str = "/dev/sdio/slot0";
/// The same page lists a second slot. It never has a card here.
const SECOND_SD: &str = "/dev/sdio/slot1";
const ES: &str = "/dev/es";
const STM: &str = "/dev/stm/immediate";
const STM_EVENTS: &str = "/dev/stm/eventhook";
const OFFLINE_ID: u64 = 1_000_000_000_000_001;
const KD_TIME: &str = "/dev/net/kd/time";
const KD: &str = "/dev/net/kd/request";
const BT: &str = "/dev/usb/oh1/57e/305";
fn device(path: &str) -> bool {
    matches!(
        path,
        FS | SD | SECOND_SD | DI | ES | STM | STM_EVENTS | BT | KD | KD_TIME
    )
}
/// A request IOS acknowledges but does not complete yet (the STM event
/// hook, Bluetooth reads). The IPC layer sends no reply for it now.
pub(crate) const PENDING: i32 = i32::MIN;
impl Storage {
    /// Start a temporary session without the title's save directory.
    /// Keep the system files, but isolate any writes until shutdown.
    pub(crate) fn guest_boot(&mut self) {
        if self.mounted.is_some() {
            return;
        }
        let Some(id) = self.title else { return };
        let path = data_dir(id);
        if self.handle_inside(&path) {
            return;
        }
        let scratch = self
            .files
            .iter()
            .filter(|(k, _)| !below(k, &path) && k.as_str() != path)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        self.mounted = Some(std::mem::replace(&mut self.files, scratch));
    }

    pub(crate) fn restore_guest(&mut self, live: &mut Self) {
        self.mounted = Some(
            live.mounted
                .take()
                .unwrap_or_else(|| std::mem::take(&mut live.files)),
        );
        std::mem::swap(&mut self.sd, &mut live.sd);
    }

    // Keep the new machine's open descriptors only if they still resolve.
    pub(crate) fn keep_media(&mut self, live: &mut Self) -> Result<(), String> {
        std::mem::swap(&mut self.files, &mut live.files);
        if !self.valid() {
            std::mem::swap(&mut self.files, &mut live.files);
            return Err("Saved Wii file handles no longer match current files".into());
        }
        std::mem::swap(&mut self.sd, &mut live.sd);
        Ok(())
    }

    fn is_file(&self, path: &str) -> bool {
        self.files.contains_key(path) && !is_marker(path)
    }
    fn is_dir(&self, path: &str) -> bool {
        path == "/" || self.files.keys().any(|key| below(key, path))
    }
    fn exists(&self, path: &str) -> bool {
        self.is_file(path) || self.is_dir(path)
    }
    // A path below a regular file cannot exist.
    fn blocked(&self, path: &str) -> bool {
        ancestors(path).any(|parent| self.files.contains_key(parent))
    }
    // Sorted direct children: files and directory names, explicit or implicit.
    fn children(&self, path: &str) -> Vec<String> {
        let cut = if path == "/" { 1 } else { path.len() + 1 };
        let mut names = std::collections::BTreeSet::new();
        for key in self.files.keys() {
            if !below(key, path) {
                continue;
            }
            let rest = &key[cut..];
            if let Some(name) = rest.split('/').next()
                && !name.is_empty()
            {
                names.insert(name.to_string());
            }
        }
        names.into_iter().collect()
    }
    // Clusters and inodes of a file or of a directory's whole subtree.
    // Clusters count the started 0x4000-byte blocks of each file; inodes
    // count every file and every directory, the subtree root included.
    fn usage(&self, path: &str) -> (u32, u32) {
        if self.is_file(path) {
            let len = self.files.get(path).map_or(0, Vec::len);
            return (len.div_ceil(CLUSTER) as u32, 1);
        }
        let cut = if path == "/" { 1 } else { path.len() + 1 };
        let mut clusters = 0usize;
        let mut inodes = 1usize;
        let mut dirs = std::collections::BTreeSet::new();
        for (key, data) in &self.files {
            if !below(key, path) {
                continue;
            }
            if is_marker(key) {
                if key.len() > cut {
                    dirs.insert(key.as_str());
                }
                continue;
            }
            clusters += data.len().div_ceil(CLUSTER);
            inodes += 1;
            let rest = &key[cut..];
            for (i, c) in rest.char_indices() {
                if c == '/' {
                    dirs.insert(&key[..cut + i + 1]);
                }
            }
        }
        (clusters as u32, (inodes + dirs.len()) as u32)
    }
    fn handle_inside(&self, path: &str) -> bool {
        self.handles
            .iter()
            .flatten()
            .any(|h| h.name == path || below(&h.name, path))
    }
    fn remove_subtree(&mut self, path: &str) {
        self.files.retain(|key, _| !below(key, path));
    }
    /// Create /shared2/sys/SYSCONF with default values when the store has no
    /// entry there. Returns true when a new file was written.
    /// https://wiibrew.org/wiki//shared2/sys/SYSCONF
    pub(crate) fn ensure_sysconf(&mut self, region: SysconfRegion, hz60: bool) -> bool {
        if self.exists(SYSCONF) || self.blocked(SYSCONF) {
            return false;
        }
        let used: usize = self.files.values().map(Vec::len).sum();
        if self.files.len() >= MAX_FILES || used + SYSCONF_LEN > MAX_NAND {
            return false;
        }
        self.files
            .insert(SYSCONF.to_string(), sysconf_image(region, hz60));
        true
    }

    pub fn valid(&self) -> bool {
        files_valid(&self.files)
            && (self.sd.is_empty() || sd_valid(self.sd.len()))
            && self.handles.iter().flatten().all(|h| {
                h.mode <= 3
                    && if device(&h.name) {
                        h.pos == 0
                    } else {
                        self.files.get(&h.name).is_some_and(|f| h.pos <= f.len())
                    }
            })
    }
    /// Place and size of the first read that the drive has to do. Other requests have no
    /// size.
    pub fn drive_work(&self, ram: &mut [u8], mem: &mut [u8]) -> Option<(u64, usize)> {
        let (at, _) = self.done.iter().find(|d| d.1 == PENDING)?;
        let words = request(ram, mem, *at)?;
        let read = words[0] == 6 && words[3] == 0x71;
        let place = di_place(words, ram, mem).filter(|_| read);
        Some(place.map_or((0, 0), |[len, at]| {
            (u64::from(at) * 4, len.min(words[7]) as usize)
        }))
    }
    /// The drive is done with its first request.
    pub fn finish_read(
        &mut self,
        ram: &mut [u8],
        mem: &mut [u8],
        disc: Option<&mut crate::wii::Partition>,
    ) {
        let Some(i) = self.done.iter().position(|d| d.1 == PENDING) else {
            return;
        };
        let Some((at, _)) = self.done.remove(i) else {
            return;
        };
        let result = request(ram, mem, at).ok_or(-4);
        let result =
            result.and_then(|words| di_request(words, ram, mem, disc, &mut self.drive_error));
        self.done.push_back((at, result.unwrap_or_else(|e| e)));
    }
    /// One IPC request read from guest address `at`.
    pub fn command(
        &mut self,
        at: u32,
        words: [u32; 8],
        ram: &mut [u8],
        mem: &mut [u8],
        mut disc: Option<&mut crate::wii::Partition>,
    ) -> Reply {
        let [op, _, fd, a, b, c, d, e] = words;
        if op == 1 {
            let path = name(bank(ram, mem, a, 64).ok_or(-101)?)?;
            // Assumption: an unknown device is IPC ENOENT (-6), an unknown
            // file the FS error -106.
            if path.starts_with("/dev/") && !device(&path) {
                return Err(-6);
            }
            if !device(&path) && !self.files.contains_key(&path) {
                return Err(-106);
            }
            if b > 3 {
                return Err(-101);
            }
            let slot = self.handles.iter().position(Option::is_none).ok_or(-109)?;
            self.handles[slot] = Some(Handle {
                name: path,
                mode: b,
                pos: 0,
            });
            return Ok(slot as i32);
        }
        let slot = self.handles.get_mut(fd as usize).ok_or(-101)?;
        let h = slot.as_mut().ok_or(-101)?;
        if op == 2 {
            *slot = None;
            return Ok(0);
        }
        if h.name == DI {
            // The drive takes its time for a read, and what comes next has to wait.
            let read = op == 6 && a == 0x71;
            if let Some(disc) = disc.as_deref_mut()
                && (read || self.done.iter().any(|d| d.1 == PENDING))
            {
                if let (true, Some([len, at])) = (read, di_place(words, ram, mem)) {
                    disc.expect(u64::from(at) * 4, len.min(e) as usize);
                }
                self.done.push_back((at, PENDING));
                return Err(PENDING);
            }
            return di_request(words, ram, mem, disc, &mut self.drive_error);
        }
        if h.name == SD || h.name == SECOND_SD {
            let second = h.name == SECOND_SD;
            return self.sd_command(at, second, words, ram, mem);
        }
        if h.name == ES {
            let title = disc.as_deref().map(|d| Title {
                id: d.title_id(),
                ticket: d.ticket(),
                tmd: d.tmd(),
            });
            return self.es_request(words, ram, mem, title);
        }
        // WiiBrew /dev/net/kd/request. Offline WiiConnect24 scheduler:
        // no jobs are pending, so suspend, resume and cleanup finish locally.
        if h.name == KD_TIME {
            // WiiBrew /dev/net/kd/time. No network sync. The RTC and UTC
            // values are supplied by the guest and start unsynchronised.
            if op != 6 || d == 0 || d & 3 != 0 || e < 4 {
                return Err(-4);
            }
            let mut answer = [0u8; 12];
            let n = match a {
                0x17 | 0x15 if b != 0 && b & 3 == 0 && c >= if a == 0x17 { 8 } else { 12 } => {
                    let value =
                        u64::from_be_bytes(bank(ram, mem, b, 8).ok_or(-4)?[..].try_into().unwrap());
                    bank(ram, mem, d, 4).ok_or(-4)?;
                    if a == 0x17 {
                        self.rtc = value >> 32;
                    } else if (0x30df3b00..=0xdfaef080).contains(&value) {
                        self.utc = Some(value);
                    } else {
                        answer[..4].copy_from_slice(&(-3i32).to_be_bytes());
                    }
                    4
                }
                0x14 | 0x18 if e >= 12 => {
                    if let Some(t) = self.utc {
                        let time = if a == 0x14 {
                            t
                        } else {
                            t.wrapping_sub(self.rtc)
                        };
                        answer[4..].copy_from_slice(&time.to_be_bytes());
                    } else if a == 0x18 {
                        return Err(-30);
                    } else {
                        answer[..4].copy_from_slice(&(-30i32).to_be_bytes());
                    }
                    12
                }
                0x16 => return Err(-9),
                _ => return Err(-4),
            };
            bank(ram, mem, d, n)
                .ok_or(-4)?
                .copy_from_slice(&answer[..n]);
            return Ok(0);
        }
        if h.name == KD {
            if op == 6 && a == 0xf && e >= 16 {
                let dst = bank(ram, mem, d, 16).ok_or(-4)?;
                dst[..4].fill(0);
                dst[4..12].copy_from_slice(&OFFLINE_ID.to_be_bytes());
                dst[12..].copy_from_slice(&1u32.to_be_bytes());
                return Ok(0);
            }
            if op != 6 || !matches!(a, 1..=3 | 7 | 9 | 0x28) || e < 4 {
                return Err(-4);
            }
            bank(ram, mem, d, e as usize).ok_or(-4)?.fill(0);
            return Ok(0);
        }
        if h.name == BT {
            return self.bt.request(at, words, ram, mem, &mut self.done);
        }
        if h.name == STM || h.name == STM_EVENTS {
            let events = h.name == STM_EVENTS;
            return stm_request(events, words, ram, mem);
        }
        if h.name == FS {
            return self.fs_request(words, ram, mem);
        }
        let file = self.files.get(&h.name).ok_or(-106)?;
        match op {
            3 if h.mode & 1 != 0 => {
                let n = (b as usize).min(file.len() - h.pos);
                bank(ram, mem, a, n)
                    .ok_or(-101)?
                    .copy_from_slice(&file[h.pos..h.pos + n]);
                h.pos += n;
                Ok(n as i32)
            }
            4 if h.mode & 2 != 0 => {
                let end = h.pos.checked_add(b as usize).ok_or(-108)?;
                if end > MAX_NAND
                    || end > file.len()
                        && self.files.values().map(Vec::len).sum::<usize>() + end - file.len()
                            > MAX_NAND
                {
                    return Err(-108);
                }
                let bytes = bank(ram, mem, a, b as usize).ok_or(-101)?;
                let file = self.files.get_mut(&h.name).unwrap();
                file.resize(end.max(file.len()), 0);
                file[h.pos..end].copy_from_slice(bytes);
                h.pos = end;
                Ok(b as i32)
            }
            5 => {
                let base = match b {
                    0 => 0,
                    1 => h.pos,
                    2 => file.len(),
                    _ => return Err(-101),
                };
                let new = base
                    .checked_add_signed(a as i32 as isize)
                    .filter(|n| *n <= file.len())
                    .ok_or(-101)?;
                h.pos = new;
                Ok(new as i32)
            }
            6 if a == 11 && e >= 8 => {
                let out = bank(ram, mem, d, 8).ok_or(-101)?;
                out[..4].copy_from_slice(&(file.len() as u32).to_be_bytes());
                out[4..].copy_from_slice(&(h.pos as u32).to_be_bytes());
                Ok(0)
            }
            _ => Err(-101),
        }
    }
    /// /dev/fs requests. Op 6 ioctl: 2 GetStats, 3 CreateDir, 5 SetAttr,
    /// 6 GetAttr, 7 Delete, 8 Rename, 9 CreateFile. Op 7 ioctlv: 4 ReadDir,
    /// 0xC GetUsage. https://wiibrew.org/wiki//dev/fs
    /// Assumptions the page does not state: directory entries are stored with
    /// a trailing slash and no data; SetAttr accepts an existing target
    /// without storing attributes; GetUsage counts one cluster per started
    /// 0x4000 bytes of each file and one inode per file or directory of the
    /// subtree, its root included; ReadDir returns sorted direct child names,
    /// truncates names past 12 bytes and reports the number of names it wrote;
    /// GetStats counts the stored entries against MAX_FILES and MAX_NAND.
    fn fs_request(&mut self, words: [u32; 8], ram: &mut [u8], mem: &mut [u8]) -> Reply {
        let [op, _, _, ioctl, b, c, d, e] = words;
        match op {
            6 => self.fs_ioctl(ioctl, b, c, d, e, ram, mem),
            7 => self.fs_ioctlv(ioctl, b, c, d, ram, mem),
            _ => Err(-101),
        }
    }
    fn fs_ioctl(
        &mut self,
        ioctl: u32,
        input: u32,
        len: u32,
        output: u32,
        out_len: u32,
        ram: &mut [u8],
        mem: &mut [u8],
    ) -> Reply {
        match ioctl {
            2 => {
                if out_len < 0x1c {
                    return Err(-101);
                }
                let total = (MAX_NAND / CLUSTER) as u64;
                let used: u64 = self
                    .files
                    .values()
                    .map(|f| f.len().div_ceil(CLUSTER) as u64)
                    .sum();
                let inodes = self.files.len() as u64;
                let stats = [
                    CLUSTER as u32,
                    total.saturating_sub(used) as u32,
                    used as u32,
                    0,
                    0,
                    (MAX_FILES as u64).saturating_sub(inodes) as u32,
                    inodes as u32,
                ];
                let out = bank(ram, mem, output, 0x1c).ok_or(-101)?;
                for (i, v) in stats.into_iter().enumerate() {
                    out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
                }
                Ok(0)
            }
            3 | 5 | 9 => {
                if len < 74 {
                    return Err(-101);
                }
                let buf = bank(ram, mem, input, 74).ok_or(-101)?;
                if ioctl == 5 {
                    let path = dir_name(&buf[6..70])?;
                    return if self.exists(&path) { Ok(0) } else { Err(-106) };
                }
                let path = regular_name(&buf[6..70])?;
                if self.exists(&path) {
                    return Err(-105);
                }
                if self.blocked(&path) {
                    return Err(-101);
                }
                if self.files.len() >= MAX_FILES {
                    return Err(-107);
                }
                if ioctl == 3 {
                    self.files.insert(dir_key(&path), Vec::new());
                } else {
                    self.files.insert(path, vec![]);
                }
                Ok(0)
            }
            6 => {
                if len < 64 || out_len < 74 {
                    return Err(-101);
                }
                let buf = bank(ram, mem, input, 64).ok_or(-101)?;
                let path = dir_name(buf)?;
                if !self.exists(&path) {
                    return Err(-106);
                }
                let out = bank(ram, mem, output, 74).ok_or(-101)?;
                out.fill(0);
                out[6..6 + path.len()].copy_from_slice(path.as_bytes());
                // Owner 0, group 0, 3/3/3 permissions, attributes 0.
                out[70..73].fill(3);
                Ok(0)
            }
            7 => {
                if len < 64 {
                    return Err(-101);
                }
                let buf = bank(ram, mem, input, 64).ok_or(-101)?;
                let path = regular_name(buf)?;
                if self.is_file(&path) {
                    if self.is_open(&path) {
                        return Err(-111);
                    }
                    self.files.remove(&path);
                    return Ok(0);
                }
                if self.is_dir(&path) {
                    if self.handle_inside(&path) {
                        return Err(-111);
                    }
                    self.remove_subtree(&path);
                    return Ok(0);
                }
                Err(-106)
            }
            8 => {
                if len < 128 {
                    return Err(-101);
                }
                let buf = bank(ram, mem, input, 128).ok_or(-101)?;
                let from = regular_name(&buf[..64])?;
                let to = regular_name(&buf[64..128])?;
                if !self.exists(&from) {
                    return Err(-106);
                }
                if from == to {
                    return Ok(0);
                }
                // NAND safe writes close both files before renaming the
                // temporary file over the original. Validate both paths
                // before changing either entry; never replace a directory.
                if self.is_dir(&to) || (self.is_dir(&from) && self.is_file(&to)) {
                    return Err(-105);
                }
                if self.blocked(&to) || below(&to, &from) {
                    return Err(-101);
                }
                if self.is_file(&from) {
                    if self.is_open(&from) || self.is_open(&to) {
                        return Err(-118);
                    }
                    let data = self.files.remove(&from).ok_or(-106)?;
                    self.files.insert(to, data);
                    return Ok(0);
                }
                if self.handle_inside(&from) {
                    return Err(-118);
                }
                let moved: Vec<(String, Vec<u8>)> = self
                    .files
                    .iter()
                    .filter(|(key, _)| below(key, &from))
                    .map(|(key, data)| (format!("{to}{}", &key[from.len()..]), data.clone()))
                    .collect();
                self.files.retain(|key, _| !below(key, &from));
                for (key, data) in moved {
                    self.files.insert(key, data);
                }
                Ok(0)
            }
            _ => Err(-101),
        }
    }
    fn is_open(&self, path: &str) -> bool {
        self.handles.iter().flatten().any(|h| h.name == path)
    }
    fn fs_ioctlv(
        &mut self,
        ioctl: u32,
        in_count: u32,
        io_count: u32,
        argv: u32,
        ram: &mut [u8],
        mem: &mut [u8],
    ) -> Reply {
        let count = (in_count + io_count) as usize;
        if count == 0 || count > 4 {
            return Err(-101);
        }
        let mut vectors = [(0u32, 0u32); 4];
        for (i, slot) in vectors.iter_mut().enumerate().take(count) {
            let at = argv.checked_add(8 * i as u32).ok_or(-101)?;
            let v = bank(ram, mem, at, 8).ok_or(-101)?;
            *slot = (word(v, 0), word(v, 1));
        }
        match ioctl {
            4 => self.fs_readdir(vectors, in_count, io_count, ram, mem),
            0xc => self.fs_get_usage(vectors, in_count, io_count, ram, mem),
            _ => Err(-101),
        }
    }
    fn fs_readdir(
        &self,
        vectors: [(u32, u32); 4],
        in_count: u32,
        io_count: u32,
        ram: &mut [u8],
        mem: &mut [u8],
    ) -> Reply {
        let (path_ptr, path_len) = vectors[0];
        if path_len < 64 {
            return Err(-101);
        }
        let path = dir_name(bank(ram, mem, path_ptr, 64).ok_or(-101)?)?;
        if crate::wii::trace_ipc() {
            eprintln!("fs directory {path}");
        }
        // ReadDir also probes the type of a path. A file exists but
        // is not a valid directory (EINVAL), distinct from ENOENT.
        if !self.is_dir(&path) {
            return Err(if self.is_file(&path) { -101 } else { -106 });
        }
        let names = self.children(&path);
        match (in_count, io_count) {
            (1, 1) => {
                let (out, out_len) = vectors[1];
                if out_len < 4 {
                    return Err(-101);
                }
                let buf = bank(ram, mem, out, 4).ok_or(-101)?;
                buf.copy_from_slice(&(names.len() as u32).to_be_bytes());
                Ok(0)
            }
            (2, 2) => {
                let (max_ptr, max_len) = vectors[1];
                if max_len < 4 {
                    return Err(-101);
                }
                let max = word(bank(ram, mem, max_ptr, 4).ok_or(-101)?, 0) as usize;
                let (out, out_len) = vectors[2];
                let (count_ptr, count_len) = vectors[3];
                if count_len < 4 {
                    return Err(-101);
                }
                let count = names.len().min(max).min(out_len as usize / 13);
                let buf = bank(ram, mem, out, count * 13).ok_or(-101)?;
                buf.fill(0);
                for (slot, name) in buf.chunks_exact_mut(13).zip(&names) {
                    let len = name.len().min(12);
                    slot[..len].copy_from_slice(&name.as_bytes()[..len]);
                }
                let n = bank(ram, mem, count_ptr, 4).ok_or(-101)?;
                n.copy_from_slice(&(count as u32).to_be_bytes());
                Ok(0)
            }
            _ => Err(-101),
        }
    }
    fn fs_get_usage(
        &self,
        vectors: [(u32, u32); 4],
        in_count: u32,
        io_count: u32,
        ram: &mut [u8],
        mem: &mut [u8],
    ) -> Reply {
        if in_count != 1 || io_count != 2 {
            return Err(-101);
        }
        let (path_ptr, path_len) = vectors[0];
        if path_len < 64 {
            return Err(-101);
        }
        let path = dir_name(bank(ram, mem, path_ptr, 64).ok_or(-101)?)?;
        if crate::wii::trace_ipc() {
            eprintln!("fs directory {path}");
        }
        if !self.exists(&path) {
            return Err(-106);
        }
        let (clusters, inodes) = self.usage(&path);
        for (i, value) in [clusters, inodes].into_iter().enumerate() {
            let (out, out_len) = vectors[1 + i];
            if out_len < 4 {
                return Err(-101);
            }
            let buf = bank(ram, mem, out, 4).ok_or(-101)?;
            buf.copy_from_slice(&value.to_be_bytes());
        }
        Ok(0)
    }
    /// Answers those who wait for this change of the slot.
    fn slot_changed(&mut self, event: u32) {
        let done = &mut self.done;
        self.slot.retain(|&(at, wanted)| {
            if wanted == event {
                done.push_back((at, 0))
            }
            wanted != event
        });
    }
    /// Assumptions the page does not state: a request for a state that the slot has already
    /// is answered at once, and a cancelled one with the error of a closed file.
    fn sd_command(
        &mut self,
        at: u32,
        second: bool,
        words: [u32; 8],
        ram: &mut [u8],
        mem: &mut [u8],
    ) -> Reply {
        let [op, _, _, io, b, c, d, e] = words;
        let (input, size, out, len) = match op {
            6 => (b, c, d, e),
            7 if io == 7 && b == 2 && c == 1 => {
                let vecs = bank(ram, mem, d, 24).ok_or(-101)?;
                (word(vecs, 0), word(vecs, 1), word(vecs, 4), word(vecs, 5))
            }
            _ => return Err(-101),
        };
        let inserted = !self.sd.is_empty() && !second;
        // Those who wait at the second slot are never called.
        let waits = |event: u32| event | u32::from(second) << 8;
        if crate::wii::trace_ipc() && io == 7 {
            let p = bank(ram, mem, input, 36).ok_or(-101)?;
            eprintln!(
                "sd command {:x?}",
                [0, 1, 2, 3, 4, 5, 6].map(|i| word(p, i))
            );
        }
        if io == 6 {
            return Ok(0);
        }
        if len < 4 || bank(ram, mem, out, len as usize).is_none() {
            return Err(-101);
        }
        let reply: u32 = match io {
            11 => {
                if inserted {
                    0x10001
                } else {
                    2
                }
            }
            4 if inserted => 0x10000,
            7 if size >= 36 => {
                let p = bank(ram, mem, input, 36).ok_or(-101)?;
                let cmd = word(p, 0);
                match cmd {
                    0x40 if matches!(word(p, 3), 1 | 2) => {
                        let event = word(p, 3);
                        if (event == 1) != inserted {
                            self.slot.push((at, waits(event)));
                            return Err(PENDING);
                        }
                        event
                    }
                    0x41 => {
                        let event = waits(word(p, 3));
                        let (gone, left) = self.slot.iter().partition(|w| w.1 == event);
                        self.slot = left;
                        let gone: Vec<(u32, u32)> = gone;
                        self.done.extend(gone.into_iter().map(|w| (w.0, -101)));
                        0
                    }
                    _ if !inserted => return Err(-101),
                    7 | 13 | 16 => 0x900,
                    17 | 18 | 24 | 25 => {
                        let start = word(p, 3) as usize;
                        let blocks = word(p, 4) as usize;
                        if !start.is_multiple_of(512)
                            || blocks == 0
                            || word(p, 5) != 512
                            || matches!(cmd, 17 | 24) && blocks != 1
                        {
                            return Err(-101);
                        }
                        let n = blocks.checked_mul(512).ok_or(-101)?;
                        let data = self
                            .sd
                            .get_mut(start..start.checked_add(n).ok_or(-101)?)
                            .ok_or(-101)?;
                        let ptr = word(p, 6);
                        let buf = bank(ram, mem, ptr, n).ok_or(-101)?;
                        if cmd < 20 {
                            buf.copy_from_slice(data)
                        } else {
                            data.copy_from_slice(buf)
                        }
                        0x900
                    }
                    _ => return Err(-101),
                }
            }
            _ => return Err(-101),
        };
        let bytes = bank(ram, mem, out, len.min(16) as usize).unwrap();
        bytes.fill(0);
        bytes[..4].copy_from_slice(&reply.to_be_bytes());
        Ok(0)
    }
    /// /dev/es for the running disc title. Op 7 ioctlv only; its vectors are
    /// (address, length) pairs, inputs first. https://wiibrew.org/wiki//dev/es
    /// Views follow libogc's public es.h: a ticket view is a zero u32 and
    /// ticket bytes 0x1d0..0x2a4; a TMD view is version, three zero bytes,
    /// system version, title ID, title type, group ID, the 0x3e bytes from
    /// TMD 0x19a, title version and content count, then 16 bytes per content
    /// (ID, index, type, size). Assumptions the pages do not state: the
    /// device ID is the fixed synthetic ES_DEVICE_ID; boot2 version 4; no
    /// shared contents; GetConsumption reports no limits; DiVerify accepts
    /// the disc title without checking signatures and creates its data
    /// directory; titles other than the disc's are unknown (-106, or -1028
    /// for tickets); a missing TMD is -106.
    fn es_request(
        &mut self,
        words: [u32; 8],
        ram: &mut [u8],
        mem: &mut [u8],
        disc: Option<Title>,
    ) -> Reply {
        let [op, _, _, ioctl, ins, ios, argv, _] = words;
        if op != 7 {
            return Err(-4);
        }
        let count = (ins + ios) as usize;
        if count > 8 {
            return Err(-1017);
        }
        let mut v = [(0u32, 0u32); 8];
        for (i, slot) in v.iter_mut().enumerate().take(count) {
            let at = argv.checked_add(8 * i as u32).ok_or(-1017)?;
            let entry = bank(ram, mem, at, 8).ok_or(-1017)?;
            *slot = (word(entry, 0), word(entry, 1));
        }
        let shape = |i, o| {
            if (ins, ios) == (i, o) {
                Ok(())
            } else {
                Err(-1017)
            }
        };
        // Input vector `i` (at least `len` bytes) and output vector `o`.
        let input = |ram: &mut [u8], mem: &mut [u8], i: usize, len: usize| {
            let (at, n) = v[i];
            if (n as usize) < len {
                return Err(-1017);
            }
            bank(ram, mem, at, n as usize)
                .map(|b| b.to_vec())
                .ok_or(-1017)
        };
        let output = |ram: &mut [u8], mem: &mut [u8], o: usize, bytes: &[u8]| {
            let (at, n) = v[ins as usize + o];
            if (n as usize) < bytes.len() {
                return Err(-1017);
            }
            bank(ram, mem, at, bytes.len())
                .ok_or(-1017)?
                .copy_from_slice(bytes);
            Ok(0)
        };
        let u64_at = |b: &[u8], at: usize| u64::from_be_bytes(b[at..at + 8].try_into().unwrap());
        let title = disc.map(|d| d.id);
        // The disc TMD for `id`, when `id` is the disc title.
        let tmd_of = |id: u64| match disc {
            Some(d) if Some(id) == title && !d.tmd.is_empty() => Ok(d.tmd),
            _ => Err(-106),
        };
        match ioctl {
            // GetDeviceID
            0x07 => {
                shape(0, 1)?;
                output(ram, mem, 0, &ES_DEVICE_ID.to_be_bytes())
            }
            // GetNumOwnedTitles and GetTitlesCount
            0x0c | 0x0e => {
                shape(0, 1)?;
                output(ram, mem, 0, &u32::from(title.is_some()).to_be_bytes())
            }
            // GetOwnedTitles and GetTitles
            0x0d | 0x0f => {
                shape(1, 1)?;
                let n = word(&input(ram, mem, 0, 4)?, 0) as usize;
                let list: Vec<u8> = title
                    .into_iter()
                    .take(n)
                    .flat_map(u64::to_be_bytes)
                    .collect();
                output(ram, mem, 0, &list)
            }
            // GetTitleContentsCount and GetTitleContent
            0x10 | 0x11 => {
                shape(if ioctl == 0x10 { 1 } else { 2 }, 1)?;
                let args = input(ram, mem, 0, 8)?;
                let tmd = tmd_of(u64_at(&args, 0))?;
                let contents = tmd_contents(tmd);
                if ioctl == 0x10 {
                    return output(ram, mem, 0, &(contents.len() as u32).to_be_bytes());
                }
                let n = word(&input(ram, mem, 1, 4)?, 0) as usize;
                let ids: Vec<u8> = contents
                    .iter()
                    .take(n)
                    .flat_map(|c| c[..4].to_vec())
                    .collect();
                output(ram, mem, 0, &ids)
            }
            // GetNumTicketViews
            0x12 => {
                shape(1, 1)?;
                let id = u64_at(&input(ram, mem, 0, 8)?, 0);
                // A running disc with an installable channel (00010004)
                // does not imply the channel is installed in NAND.
                let installed = Some(id) == title && id >> 32 != 0x00010004;
                output(ram, mem, 0, &u32::from(installed).to_be_bytes())
            }
            // GetTicketViews
            0x13 => {
                shape(2, 1)?;
                let id = u64_at(&input(ram, mem, 0, 8)?, 0);
                let n = word(&input(ram, mem, 1, 4)?, 0);
                let disc = disc.filter(|_| Some(id) == title).ok_or(-1028)?;
                if n == 0 {
                    return Ok(0);
                }
                output(ram, mem, 0, &ticket_view(disc.ticket))
            }
            // DIGetTicketView: the given ticket, or the disc ticket.
            0x1b => {
                shape(1, 1)?;
                let given = input(ram, mem, 0, 0)?;
                let ticket = if given.len() >= 0x2a4 {
                    given
                } else {
                    disc.ok_or(-1028)?.ticket.to_vec()
                };
                output(ram, mem, 0, &ticket_view(&ticket))
            }
            // GetTMDViewSize and GetTMDView
            0x14 | 0x15 => {
                shape(if ioctl == 0x14 { 1 } else { 2 }, 1)?;
                let id = u64_at(&input(ram, mem, 0, 8)?, 0);
                let view = tmd_view(tmd_of(id)?);
                if ioctl == 0x14 {
                    return output(ram, mem, 0, &(view.len() as u32).to_be_bytes());
                }
                output(ram, mem, 0, &view)
            }
            // DIGetTMDViewSize and DIGetTMDView of a TMD passed in.
            0x19 | 0x1a => {
                shape(if ioctl == 0x19 { 1 } else { 2 }, 1)?;
                let tmd = input(ram, mem, 0, 0x1e4)?;
                let declared = u16::from_be_bytes([tmd[0x1de], tmd[0x1df]]) as usize;
                if 0x1e4 + declared * 36 > tmd.len() {
                    return Err(-1017);
                }
                let view = tmd_view(&tmd);
                if ioctl == 0x19 {
                    return output(ram, mem, 0, &(view.len() as u32).to_be_bytes());
                }
                output(ram, mem, 0, &view)
            }
            // GetConsumption: no limits.
            0x16 => {
                shape(1, 2)?;
                let (at, n) = v[1];
                bank(ram, mem, at, n as usize).ok_or(-1017)?.fill(0);
                output(ram, mem, 1, &0u32.to_be_bytes())
            }
            // DiVerify
            0x1c => {
                shape(4, 2)?;
                let id = title.ok_or(-1017)?;
                self.ensure_title_data(id);
                Ok(0)
            }
            // GetDataDir
            0x1d => {
                shape(1, 1)?;
                let id = u64_at(&input(ram, mem, 0, 8)?, 0);
                let mut path = data_dir(id).into_bytes();
                path.push(0);
                output(ram, mem, 0, &path)
            }
            // GetTitleID
            0x20 => {
                shape(0, 1)?;
                output(ram, mem, 0, &title.ok_or(-1017)?.to_be_bytes())
            }
            // GetBoot2Version
            0x2e => {
                shape(0, 1)?;
                output(ram, mem, 0, &4u32.to_be_bytes())
            }
            // GetStoredTMDSize and GetStoredTMD
            0x34 | 0x35 => {
                shape(if ioctl == 0x34 { 1 } else { 2 }, 1)?;
                let id = u64_at(&input(ram, mem, 0, 8)?, 0);
                let tmd = tmd_of(id)?;
                if ioctl == 0x34 {
                    return output(ram, mem, 0, &(tmd.len() as u32).to_be_bytes());
                }
                output(ram, mem, 0, tmd)
            }
            // GetSharedContentCount
            0x36 => {
                shape(0, 1)?;
                output(ram, mem, 0, &0u32.to_be_bytes())
            }
            // GetDiTmdSize and GetDiTmd
            0x39 | 0x3a => {
                shape(if ioctl == 0x39 { 0 } else { 1 }, 1)?;
                let tmd = tmd_of(title.ok_or(-1017)?)?;
                if ioctl == 0x39 {
                    return output(ram, mem, 0, &(tmd.len() as u32).to_be_bytes());
                }
                output(ram, mem, 0, tmd)
            }
            _ => Err(-1017),
        }
    }
    /// Create the System Menu's setting.txt with region defaults when the
    /// store has no entry there. Returns true when a new file was written.
    pub(crate) fn ensure_setting(&mut self, region: SysconfRegion) -> bool {
        // An offline identity only. No mail servers or network endpoints.
        for path in ["/shared2/wc24/nwc24msg.cfg", "/shared2/wc24/nwc24msg.cbk"] {
            if !self.exists(path)
                && !self.blocked(path)
                && self.files.len() < MAX_FILES
                && self.files.values().map(Vec::len).sum::<usize>() + 1024 <= MAX_NAND
            {
                let mut cfg = vec![0u8; 1024];
                cfg[..4].copy_from_slice(b"WcCf");
                cfg[4..8].copy_from_slice(&8u32.to_be_bytes());
                cfg[8..16].copy_from_slice(&OFFLINE_ID.to_be_bytes());
                cfg[20..24].copy_from_slice(&1u32.to_be_bytes());
                cfg[24..32].copy_from_slice(b"@invalid");
                let sum = cfg.chunks_exact(4).fold(0u32, |v, w| {
                    v.wrapping_add(u32::from_be_bytes(w.try_into().unwrap()))
                });
                cfg[1020..].copy_from_slice(&sum.to_be_bytes());
                self.files.insert(path.into(), cfg);
            }
        }
        if self.exists(SETTING) || self.blocked(SETTING) {
            return false;
        }
        let used: usize = self.files.values().map(Vec::len).sum();
        if self.files.len() >= MAX_FILES || used + SETTING_LEN > MAX_NAND {
            return false;
        }
        self.files
            .insert(SETTING.to_string(), setting_image(region));
        true
    }
    /// Create the title's data directory when it is missing.
    pub(crate) fn ensure_title_data(&mut self, id: u64) -> bool {
        let path = data_dir(id);
        if self.exists(&path) || self.blocked(&path) || self.files.len() >= MAX_FILES {
            return false;
        }
        self.files.insert(dir_key(&path), Vec::new());
        true
    }
}
/// The disc title as ES reports it: ID, ticket and TMD (possibly empty).
#[derive(Clone, Copy)]
pub(crate) struct Title<'a> {
    pub id: u64,
    pub ticket: &'a [u8],
    pub tmd: &'a [u8],
}
const SETTING: &str = "/title/00000001/00000002/data/setting.txt";
const SETTING_LEN: usize = 256;
/// System Menu settings that SDK titles read for the console region.
/// https://wiibrew.org/wiki//title/00000001/00000002/data/setting.txt
/// KEY=value lines over 256 bytes, each byte XORed with the low byte of a
/// key that starts at 0x73b5dbfa and rotates left by one bit per byte.
/// Assumptions the page does not state: CRLF line ends; zero padding before
/// the XOR; AREA EUR, USA or JPN; CODE LEH or LU (the page's examples), LJ
/// for Japan; the page's dummy serial 98765432.
fn setting_image(region: SysconfRegion) -> Vec<u8> {
    let (area, code, video, game) = match region {
        SysconfRegion::Pal => ("EUR", "LEH", "PAL", "EU"),
        SysconfRegion::Ntsc => ("USA", "LU", "NTSC", "US"),
        SysconfRegion::Jpn => ("JPN", "LJ", "NTSC", "JP"),
    };
    let text = format!(
        "AREA={area}\r\nMODEL=RVL-001\r\nDVD=0\r\nMPCH=0x7FFE\r\nCODE={code}\r\n\
         SERNO=98765432\r\nVIDEO={video}\r\nGAME={game}\r\n"
    );
    let mut data = text.into_bytes();
    data.resize(SETTING_LEN, 0);
    setting_cipher(&mut data);
    data
}
/// The setting.txt XOR stream; applying it twice restores the text.
fn setting_cipher(data: &mut [u8]) {
    let mut key = 0x73b5_dbfau32;
    for byte in data {
        *byte ^= key as u8;
        key = key.rotate_left(1);
    }
}
/// Synthetic console ID reported by ES GetDeviceID.
const ES_DEVICE_ID: u32 = 0x0a5e_0001;
fn data_dir(id: u64) -> String {
    format!("/title/{:08x}/{:08x}/data", id >> 32, id as u32)
}
fn ticket_view(ticket: &[u8]) -> Vec<u8> {
    let mut view = vec![0; 4];
    view.extend_from_slice(&ticket[0x1d0..0x2a4]);
    view
}
/// Content records of a TMD (36 bytes each, from 0x1e4), as many as fit.
fn tmd_contents(tmd: &[u8]) -> Vec<&[u8]> {
    let n = u16::from_be_bytes([tmd[0x1de], tmd[0x1df]]) as usize;
    tmd[0x1e4..].chunks_exact(36).take(n).collect()
}
fn tmd_view(tmd: &[u8]) -> Vec<u8> {
    let contents = tmd_contents(tmd);
    let mut view = vec![tmd[0x180], 0, 0, 0];
    view.extend_from_slice(&tmd[0x184..0x19a]);
    view.extend_from_slice(&tmd[0x19a..0x1d8]);
    view.extend_from_slice(&tmd[0x1dc..0x1de]);
    view.extend_from_slice(&(contents.len() as u16).to_be_bytes());
    for c in contents {
        view.extend_from_slice(&c[..16]);
    }
    view
}
/// /dev/di for the partition selected at boot. https://wiibrew.org/wiki//dev/di
/// Ioctl (op 6): the ioctl number is the command, its arguments are words
/// at input offsets 4 and 8. Results: 1 success, 2 drive error, 0x20 short
/// buffer or refused range, 0x80 bad argument or unlisted command. Ioctlv
/// 0x8b OpenPartition reports the boot partition and its TMD. Assumptions
/// the page does not state: Inquiry returns zeros with revision 2 and a
/// drive date; the cover is closed with a disc inserted (GetCoverStatus 2,
/// cover register 0); the status and control registers read
/// 0; Reset, NotifyReset, Seek, StopMotor, AudioBufferConfig, ClosePartition
/// and the cover interrupt commands succeed without effect; requests other
/// than ioctl and ioctlv are -101.
fn di_request(
    words: [u32; 8],
    ram: &mut [u8],
    mem: &mut [u8],
    disc: Option<&mut crate::wii::Partition>,
    drive_error: &mut u32,
) -> Reply {
    let [op, _, _, ioctl, input, in_len, out, out_len] = words;
    if op == 7 {
        return di_open_partition(words, ram, mem, disc.as_deref());
    }
    if op != 6 {
        return Err(-101);
    }
    let args = if in_len >= 12 {
        let p = bank(ram, mem, input, 12).ok_or(-101)?;
        [word(p, 1), word(p, 2)]
    } else {
        [0, 0]
    };
    // A null IOS output vector is not a request to DMA into the
    // interrupt vectors at the start of MEM1. Reject nonempty reads
    // before acquiring a partition or touching the destination.
    if matches!(ioctl, 0x71 | 0x8d) && args[0] != 0 && out == 0 {
        return Ok(0x20);
    }
    // Write a result word or block when the output holds it.
    let reply = |ram: &mut [u8], mem: &mut [u8], bytes: &[u8]| {
        if (out_len as usize) < bytes.len() {
            return Ok(0x20);
        }
        bank(ram, mem, out, bytes.len())
            .ok_or(-101)?
            .copy_from_slice(bytes);
        Ok(1)
    };
    match ioctl {
        // Inquiry: revision, device code and drive date (YAGCD 5.7.3.1).
        0x12 => {
            let mut info = [0u8; 0x20];
            info[..2].copy_from_slice(&2u16.to_be_bytes());
            info[4..8].copy_from_slice(&0x2008_0714u32.to_be_bytes());
            reply(ram, mem, &info)
        }
        0x70 => {
            let disc = disc.ok_or(-106)?;
            let id = disc.id().to_vec();
            reply(ram, mem, &id)
        }
        0x71 => {
            let disc = disc.ok_or(-106)?;
            let [len, at] = args;
            if len > out_len {
                return Ok(0x20);
            }
            let buf = bank(ram, mem, out, len as usize).ok_or(-101)?;
            Ok(if disc.read(u64::from(at) * 4, buf).is_ok() {
                1
            } else {
                0x20
            })
        }
        0x8d => {
            let disc = disc.ok_or(-106)?;
            let [len, at] = args;
            if crate::wii::trace_ipc() {
                eprintln!(
                    "di raw offset {:#x} len {len} out {out_len}",
                    u64::from(at) * 4
                );
            }
            if !len.is_multiple_of(32) {
                return Ok(0x80);
            }
            if len > out_len {
                return Ok(0x20);
            }
            let buf = bank(ram, mem, out, len as usize).ok_or(-101)?;
            // WiiBrew /dev/di: a device failure returns 2, with
            // additional sense information available via RequestError.
            match disc.read_raw(u64::from(at) * 4, buf) {
                Ok(()) => {
                    *drive_error = 0;
                    Ok(1)
                }
                Err(0) => Ok(0x20),
                Err(sense) => {
                    *drive_error = sense;
                    Ok(2)
                }
            }
        }
        // ReportKey is a DVD command accepted by IOS but unsupported
        // by this drive. No DVD authentication or key data is provided.
        0xa4 => {
            *drive_error = 0x052000;
            Ok(2)
        }
        0xe0 => reply(ram, mem, &drive_error.to_be_bytes()),
        // GetCoverRegister, GetStatusRegister, GetControlRegister.
        0x7a | 0x95 | 0x96 => reply(ram, mem, &0u32.to_be_bytes()),
        // GetCoverStatus: disc inserted.
        0x88 => reply(ram, mem, &2u32.to_be_bytes()),
        0x7e | 0x85..=0x87 | 0x89 | 0x8a | 0x8c | 0xab | 0xe3 | 0xe4 => Ok(1),
        _ => Ok(0x80),
    }
}
/// The words of a request.
fn request(ram: &mut [u8], mem: &mut [u8], at: u32) -> Option<[u32; 8]> {
    let bytes = bank(ram, mem, at, 32)?;
    Some(std::array::from_fn(|i| word(bytes, i)))
}
/// Size and place of a read, which follow the command.
fn di_place(words: [u32; 8], ram: &mut [u8], mem: &mut [u8]) -> Option<[u32; 2]> {
    let bytes = bank(ram, mem, words[4], 12).filter(|_| words[5] >= 12)?;
    Some([word(bytes, 1), word(bytes, 2)])
}
/// DI ioctlv 0x8b OpenPartition: command, ticket and certificates in, the
/// TMD (0x49e4 bytes) and the ES error word out.
fn di_open_partition(
    words: [u32; 8],
    ram: &mut [u8],
    mem: &mut [u8],
    disc: Option<&crate::wii::Partition>,
) -> Reply {
    let [_, _, _, ioctl, ins, ios, argv, _] = words;
    if ioctl != 0x8b || (ins, ios) != (3, 2) {
        return Ok(0x80);
    }
    let disc = disc.ok_or(-106)?;
    let table = bank(ram, mem, argv, 40).ok_or(-101)?.to_vec();
    let (tmd_at, tmd_len) = (word(&table, 6), word(&table, 7) as usize);
    let (err_at, err_len) = (word(&table, 8), word(&table, 9));
    if tmd_len < disc.tmd().len() || err_len < 4 {
        return Ok(0x20);
    }
    let tmd = bank(ram, mem, tmd_at, tmd_len).ok_or(-101)?;
    tmd.fill(0);
    tmd[..disc.tmd().len()].copy_from_slice(disc.tmd());
    bank(ram, mem, err_at, 4).ok_or(-101)?.fill(0);
    Ok(1)
}
/// /dev/stm. Immediate ioctls (op 6) for power and LED control complete
/// with 0 and a zeroed output; the event hook (0x1000) stays pending until
/// a power or reset event, which this core never raises. Numbers follow
/// libogc's public stm.c. Assumption: other ioctls are -4.
fn stm_request(events: bool, words: [u32; 8], ram: &mut [u8], mem: &mut [u8]) -> Reply {
    let [op, _, _, ioctl, _, _, out, len] = words;
    if op != 6 {
        return Err(-4);
    }
    if events {
        return if ioctl == 0x1000 {
            Err(PENDING)
        } else {
            Err(-4)
        };
    }
    match ioctl {
        0x2001 | 0x2003 | 0x3001 | 0x3002 | 0x4001 | 0x5001 | 0x6001 | 0x6002 | 0x7001 => {
            if len != 0 {
                bank(ram, mem, out, len as usize).ok_or(-4)?.fill(0);
            }
            Ok(0)
        }
        _ => Err(-4),
    }
}
/// Region used for the SYSCONF defaults (DEV.VIM, DEV.CTC, IPL.LNG).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SysconfRegion {
    Pal,
    Ntsc,
    Jpn,
}

/// SYSCONF region from the disc ID region character (the fourth ID byte).
pub(crate) fn sysconf_region(code: u8) -> SysconfRegion {
    match code {
        b'J' | b'K' | b'W' => SysconfRegion::Jpn,
        b'P' | b'D' | b'F' | b'I' | b'S' | b'X' | b'Y' | b'U' | b'H' | b'L' | b'M' => {
            SysconfRegion::Pal
        }
        _ => SysconfRegion::Ntsc,
    }
}

// One SYSCONF item payload for the array types: the leading length is stored
// minus one, as the page describes.
fn sysconf_array(big: bool, len: usize) -> Vec<u8> {
    let mut data = vec![0u8; len];
    if big {
        data[..2].copy_from_slice(&((len - 3) as u16).to_be_bytes());
    } else {
        data[0] = (len - 2) as u8;
    }
    data
}

fn remote_record() -> Vec<u8> {
    // libogc gc/ogc/conf.h conf_pads: one count, ten registered
    // records and four active slots followed by two extra records.
    let mut pads = sysconf_array(true, 0x463);
    pads[2] = 1;
    for i in [3, 3 + 10 * 70] {
        let mut addr = crate::bluetooth::REMOTE;
        addr.reverse();
        pads[i..i + 6].copy_from_slice(&addr);
        let name = crate::bluetooth::NAME;
        pads[i + 6..i + 6 + name.len()].copy_from_slice(name);
    }
    pads
}

// Earlier AruanGCX save archives have an empty controller table. Fill
// only that exact record, preserving other settings and existing pairings.
fn register_missing_remote(file: &mut [u8]) {
    if file.len() != SYSCONF_LEN || !file.starts_with(b"SCv0") || !file.ends_with(b"SCed") {
        return;
    }
    let offset = |i: usize| u16::from_be_bytes([file[i], file[i + 1]]) as usize;
    let end = 6 + 2 * offset(4);
    if end + 2 > SYSCONF_LOOKUP {
        return;
    }
    for slot in (6..end).step_by(2) {
        let start = offset(slot);
        let stop = offset(slot + 2);
        if start < end + 2 || stop > SYSCONF_LOOKUP || stop != start + 8 + 0x463 {
            continue;
        }
        if file[start..stop].starts_with(b"\x26BT.DINF\x04\x60")
            && file[start + 10..stop].iter().all(|v| *v == 0)
        {
            file[start + 8..stop].copy_from_slice(&remote_record());
            return;
        }
    }
}

// A fresh 0x4000-byte /shared2/sys/SYSCONF image. The lookup table at 0x3FAE
// stays zeroed: the page says a zero entry falls back to searching by name.
fn sysconf_image(region: SysconfRegion, hz60: bool) -> Vec<u8> {
    const BIG: u32 = 1;
    const SMALL: u32 = 2;
    const BYTE: u32 = 3;
    const LONG: u32 = 5;
    const LONGLONG: u32 = 6;
    const BOOL: u32 = 7;
    let long = |v: u32| v.to_be_bytes().to_vec();
    // IPL.PC is off: enabled 0, organization 0, highest rating 0x14 (20
    // years, no restriction), no PIN or secret answer.
    let mut parental = sysconf_array(false, 0x4b);
    parental[3] = 0x14;
    let items: Vec<(&str, u32, Vec<u8>)> = vec![
        ("BT.BAR", BYTE, vec![0]),
        ("BT.CDIF", BIG, sysconf_array(true, 0x207)),
        ("BT.DINF", BIG, remote_record()),
        ("BT.MOT", BYTE, vec![1]),
        ("BT.SENS", LONG, long(3)),
        ("BT.SPKV", BYTE, vec![0x58]),
        ("IPL.AR", BYTE, vec![0]),
        ("IPL.CB", LONG, long(0)),
        ("IPL.CD", BOOL, vec![1]),
        ("IPL.CD2", BOOL, vec![0]),
        ("IPL.DH", BYTE, vec![0]),
        ("IPL.E60", BYTE, vec![u8::from(hz60)]),
        ("IPL.EULA", BOOL, vec![1]),
        ("IPL.FRC", LONG, long(48)),
        ("IPL.INC", LONG, long(0)),
        ("IPL.IDL", SMALL, sysconf_array(false, 0x03)),
        (
            "IPL.LNG",
            BYTE,
            vec![u8::from(region != SysconfRegion::Jpn)],
        ),
        ("IPL.NIK", SMALL, sysconf_array(false, 0x17)),
        ("IPL.PC", SMALL, parental),
        ("IPL.PGS", BYTE, vec![0]),
        ("IPL.SADR", BIG, sysconf_array(true, 0x100a)),
        ("IPL.SND", BYTE, vec![1]),
        ("IPL.SSV", BYTE, vec![0]),
        ("IPL.TID", LONGLONG, vec![0; 8]),
        ("IPL.UPT", BYTE, vec![0]),
        ("DEV.BTM", BYTE, vec![0]),
        (
            "DEV.CTC",
            BYTE,
            vec![match region {
                SysconfRegion::Pal => 2,
                SysconfRegion::Ntsc => 1,
                SysconfRegion::Jpn => 0,
            }],
        ),
        ("DEV.DSM", BYTE, vec![0]),
        (
            "DEV.VIM",
            BYTE,
            vec![u8::from(region == SysconfRegion::Pal)],
        ),
        ("MPLS.MOVIE", BOOL, vec![1]),
        ("NET.CTPC", LONG, long(0)),
        ("NET.WCFG", LONG, long(0)),
        ("WWW.RST", BOOL, vec![0]),
    ];
    let count = items.len() as u16;
    let mut file = vec![0u8; SYSCONF_LEN];
    file[..4].copy_from_slice(b"SCv0");
    file[4..6].copy_from_slice(&count.to_be_bytes());
    let table = 6usize;
    let end_at = table + 2 * count as usize;
    let mut at = end_at + 2;
    for (i, (name, kind, data)) in items.iter().enumerate() {
        let slot = table + 2 * i;
        file[slot..slot + 2].copy_from_slice(&(at as u16).to_be_bytes());
        file[at] = ((kind << 5) | (name.len() as u32 - 1)) as u8;
        at += 1;
        file[at..at + name.len()].copy_from_slice(name.as_bytes());
        at += name.len();
        file[at..at + data.len()].copy_from_slice(data);
        at += data.len();
    }
    file[end_at..end_at + 2].copy_from_slice(&(at as u16).to_be_bytes());
    assert!(at <= SYSCONF_LOOKUP);
    file[SYSCONF_END..SYSCONF_END + 4].copy_from_slice(b"SCed");
    file
}

#[cfg(test)]
mod tests {
    use super::*;
    const INPUT: u32 = 0x8000_1000;
    const DATA: u32 = 0x8000_2000;
    const VECS: u32 = 0x8000_3F00;
    fn field(path: &str) -> [u8; 64] {
        let mut f = [0u8; 64];
        f[..path.len()].copy_from_slice(path.as_bytes());
        f
    }
    struct Guest {
        store: Storage,
        ram: Vec<u8>,
        fs: u32,
    }
    impl Guest {
        fn new() -> Self {
            let mut g = Self {
                store: Storage::default(),
                ram: vec![0; 0x4000],
                fs: 0,
            };
            g.fs = g.open(FS, 0).unwrap() as u32;
            g
        }
        fn call(&mut self, words: [u32; 8]) -> Reply {
            let reply = self.store.command(0, words, &mut self.ram, &mut [], None);
            assert!(self.store.valid());
            reply
        }
        fn put(&mut self, at: u32, bytes: &[u8]) {
            let p = (at & 0x3FFF_FFFF) as usize;
            self.ram[p..p + bytes.len()].copy_from_slice(bytes);
        }
        fn open(&mut self, path: &str, mode: u32) -> Reply {
            self.put(INPUT, &field(path));
            self.call([1, 0, 0, INPUT, mode, 0, 0, 0])
        }
        fn ioctl(&mut self, ioctl: u32, input: &[u8]) -> Reply {
            self.put(INPUT, input);
            let words = [6, 0, self.fs, ioctl, INPUT, input.len() as u32, 0, 0];
            self.call(words)
        }
        fn create(&mut self, path: &str) -> Reply {
            let mut input = [0u8; 74];
            input[6..70].copy_from_slice(&field(path));
            self.ioctl(9, &input)
        }
        fn delete(&mut self, path: &str) -> Reply {
            self.ioctl(7, &field(path))
        }
        fn rename(&mut self, from: &str, to: &str) -> Reply {
            let mut input = [0u8; 128];
            input[..64].copy_from_slice(&field(from));
            input[64..].copy_from_slice(&field(to));
            self.ioctl(8, &input)
        }
        fn create_dir(&mut self, path: &str) -> Reply {
            let mut input = [0u8; 74];
            input[6..70].copy_from_slice(&field(path));
            self.ioctl(3, &input)
        }
        fn ioctl_io(&mut self, ioctl: u32, input: &[u8], out: usize) -> (Reply, Vec<u8>) {
            self.put(INPUT, input);
            self.put(DATA, &vec![0xEE; out.max(1)]);
            let ptr = if input.is_empty() { 0 } else { INPUT };
            let r = self.call([
                6,
                0,
                self.fs,
                ioctl,
                ptr,
                input.len() as u32,
                DATA,
                out as u32,
            ]);
            let p = (DATA & 0x3FFF_FFFF) as usize;
            (r, self.ram[p..p + out].to_vec())
        }
        fn get_attr(&mut self, path: &str) -> (Reply, Vec<u8>) {
            self.ioctl_io(6, &field(path), 74)
        }
        fn ioctlv(
            &mut self,
            ioctl: u32,
            inputs: &[&[u8]],
            io_lens: &[usize],
        ) -> (Reply, Vec<Vec<u8>>) {
            let mut table = Vec::new();
            for (i, bytes) in inputs.iter().enumerate() {
                let ptr = INPUT + 0x200 + i as u32 * 0x80;
                self.put(ptr, bytes);
                table.extend(ptr.to_be_bytes());
                table.extend((bytes.len() as u32).to_be_bytes());
            }
            let mut outs = Vec::new();
            for (i, &len) in io_lens.iter().enumerate() {
                let ptr = DATA + 0x400 + i as u32 * 0x400;
                self.put(ptr, &vec![0xEE; len.max(1)]);
                table.extend(ptr.to_be_bytes());
                table.extend((len as u32).to_be_bytes());
                outs.push((ptr, len));
            }
            self.put(VECS, &table);
            let r = self.call([
                7,
                0,
                self.fs,
                ioctl,
                inputs.len() as u32,
                io_lens.len() as u32,
                VECS,
                0,
            ]);
            let out = outs
                .iter()
                .map(|&(ptr, len)| {
                    let p = (ptr & 0x3FFF_FFFF) as usize;
                    self.ram[p..p + len].to_vec()
                })
                .collect();
            (r, out)
        }
        fn write(&mut self, fd: i32, bytes: &[u8]) {
            self.put(DATA, bytes);
            let n = bytes.len() as u32;
            assert_eq!(self.call([4, 0, fd as u32, DATA, n, 0, 0, 0]), Ok(n as i32));
        }
        fn read_all(&mut self, path: &str) -> Vec<u8> {
            self.put(DATA, &[0xEE; 0x100]);
            let fd = self.open(path, 1).unwrap();
            let n = self.call([3, 0, fd as u32, DATA, 0x100, 0, 0, 0]).unwrap() as usize;
            self.close(fd);
            let p = (DATA & 0x3FFF_FFFF) as usize;
            self.ram[p..p + n].to_vec()
        }
        fn close(&mut self, fd: i32) {
            assert_eq!(self.call([2, 0, fd as u32, 0, 0, 0, 0, 0]), Ok(0));
        }
        fn saved(&mut self, path: &str, bytes: &[u8]) {
            assert_eq!(self.create(path), Ok(0));
            let fd = self.open(path, 2).unwrap();
            self.write(fd, bytes);
            self.close(fd);
        }
    }

    const TID: u64 = 0x0001_0000_5a54_5354; // 00010000 "ZTST", synthetic
    // Synthetic ticket and a TMD with two contents.
    fn title_fixture() -> (Vec<u8>, Vec<u8>) {
        let mut ticket: Vec<u8> = (0..0x2a4).map(|i| (i * 7) as u8).collect();
        ticket[0x1dc..0x1e4].copy_from_slice(&TID.to_be_bytes());
        let mut tmd: Vec<u8> = (0..0x1e4 + 2 * 36).map(|i| (i * 13) as u8).collect();
        tmd[0x180] = 1;
        tmd[0x184..0x18c].copy_from_slice(&0x1_0000_0024u64.to_be_bytes());
        tmd[0x18c..0x194].copy_from_slice(&TID.to_be_bytes());
        tmd[0x194..0x198].copy_from_slice(&1u32.to_be_bytes());
        tmd[0x198..0x19a].copy_from_slice(&0x3031u16.to_be_bytes());
        tmd[0x1dc..0x1de].copy_from_slice(&2u16.to_be_bytes());
        tmd[0x1de..0x1e0].copy_from_slice(&2u16.to_be_bytes());
        for (i, (id, kind, size)) in [(0x10u32, 1u16, 0x1234u64), (0x11, 0x8001, 0x5678)]
            .into_iter()
            .enumerate()
        {
            let c = 0x1e4 + i * 36;
            tmd[c..c + 4].copy_from_slice(&id.to_be_bytes());
            tmd[c + 4..c + 6].copy_from_slice(&(i as u16).to_be_bytes());
            tmd[c + 6..c + 8].copy_from_slice(&kind.to_be_bytes());
            tmd[c + 8..c + 16].copy_from_slice(&size.to_be_bytes());
        }
        (ticket, tmd)
    }
    impl Guest {
        // ES ioctlv through the IPC words, with the disc title given.
        fn es(
            &mut self,
            fd: i32,
            title: Option<Title>,
            ioctl: u32,
            inputs: &[&[u8]],
            io_lens: &[usize],
        ) -> (Reply, Vec<Vec<u8>>) {
            let mut table = Vec::new();
            for (i, bytes) in inputs.iter().enumerate() {
                let ptr = INPUT + 0x200 + i as u32 * 0x400;
                self.put(ptr, bytes);
                table.extend(ptr.to_be_bytes());
                table.extend((bytes.len() as u32).to_be_bytes());
            }
            let mut outs = Vec::new();
            for (i, &len) in io_lens.iter().enumerate() {
                let ptr = DATA + 0x400 + i as u32 * 0x400;
                self.put(ptr, &vec![0xEE; len.max(1)]);
                table.extend(ptr.to_be_bytes());
                table.extend((len as u32).to_be_bytes());
                outs.push((ptr, len));
            }
            self.put(VECS, &table);
            let words = [
                7,
                0,
                fd as u32,
                ioctl,
                inputs.len() as u32,
                io_lens.len() as u32,
                VECS,
                0,
            ];
            let r = self.store.es_request(words, &mut self.ram, &mut [], title);
            assert!(self.store.valid());
            let out = outs
                .iter()
                .map(|&(ptr, len)| {
                    let p = (ptr & 0x3FFF_FFFF) as usize;
                    self.ram[p..p + len].to_vec()
                })
                .collect();
            (r, out)
        }
    }

    #[test]
    fn a_wait_for_the_card_slot_ends_with_the_card_or_when_it_is_cancelled() {
        let mut g = Guest::new();
        let fd = g.open("/dev/sdio/slot0", 0).unwrap() as u32;
        let request = |g: &mut Guest, at: u32, command: u32, event: u32| {
            let words = [command, 0, 0, event, 0, 0, 0, 0, 0];
            g.put(INPUT, &words.map(u32::to_be_bytes).concat());
            let words = [6, 0, fd, 7, INPUT, 36, DATA, 16];
            g.store.command(at, words, &mut g.ram, &mut [], None)
        };
        // There is no card, so its removal is over and its insertion is to come.
        assert_eq!(request(&mut g, 0x20, 0x40, 2), Ok(0));
        assert_eq!(request(&mut g, 0x40, 0x40, 1), Err(PENDING));
        assert!(g.store.done.is_empty());
        assert_eq!(request(&mut g, 0x60, 0x41, 1), Ok(0));
        assert_eq!(g.store.done.pop_front(), Some((0x40, -101)));
        assert_eq!(request(&mut g, 0x80, 0x40, 1), Err(PENDING));
        g.store.slot_changed(2);
        assert!(g.store.done.is_empty());
        g.store.slot_changed(1);
        assert_eq!(g.store.done.pop_front(), Some((0x80, 0)));
        assert!(g.store.done.is_empty() && g.store.slot.is_empty());
        // The second slot is there, but nothing ever happens to it.
        let fd = g.open("/dev/sdio/slot1", 0).unwrap() as u32;
        g.put(
            INPUT,
            &[0x40, 0, 0, 1, 0, 0, 0, 0, 0]
                .map(u32::to_be_bytes)
                .concat(),
        );
        let words = [6, 0, fd, 7, INPUT, 36, DATA, 16];
        let reply = g.store.command(0xa0, words, &mut g.ram, &mut [], None);
        assert_eq!(reply, Err(PENDING));
        g.store.slot_changed(1);
        assert!(g.store.done.is_empty() && g.store.slot.len() == 1);
    }
    #[test]
    fn setting_txt_holds_region_lines_under_the_xor_stream() {
        let mut store = Storage::default();
        assert!(store.ensure_setting(SysconfRegion::Pal));
        assert!(!store.ensure_setting(SysconfRegion::Ntsc));
        let mut data = store.files[SETTING].clone();
        assert_eq!(data.len(), 256);
        // The first byte is XORed with 0xfa, the next with 0xf4.
        assert_eq!(data[..2], [b'A' ^ 0xfa, b'R' ^ 0xf4]);
        setting_cipher(&mut data);
        let text = String::from_utf8(data).unwrap();
        let text = text.trim_end_matches('\0');
        assert_eq!(
            text,
            "AREA=EUR\r\nMODEL=RVL-001\r\nDVD=0\r\nMPCH=0x7FFE\r\nCODE=LEH\r\n\
             SERNO=98765432\r\nVIDEO=PAL\r\nGAME=EU\r\n"
        );
        let mut usa = setting_image(SysconfRegion::Ntsc);
        setting_cipher(&mut usa);
        let usa = String::from_utf8(usa).unwrap();
        assert!(usa.starts_with("AREA=USA\r\n") && usa.contains("VIDEO=NTSC\r\nGAME=US\r\n"));
    }

    #[test]
    fn di_rejects_nonempty_reads_to_null_before_dma() {
        let mut g = Guest::new();
        let di = g.open(DI, 0).unwrap() as u32;
        g.put(0x500, &[0x5a; 32]);
        for cmd in [0x71, 0x8d] {
            g.put(INPUT, &[cmd as u8, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0]);
            assert_eq!(g.call([6, 0, di, cmd, INPUT, 0x20, 0, 0x80000]), Ok(0x20));
            assert_eq!(&g.ram[0x500..0x520], &[0x5a; 32]);
        }
    }

    #[test]
    fn di_answers_drive_queries_without_a_disc() {
        let mut g = Guest::new();
        let di = g.open(DI, 0).unwrap() as u32;
        let mut cmd = [0u8; 0x20];
        cmd[0] = 0x12;
        g.put(INPUT, &cmd);
        g.put(DATA, &[0xEE; 0x20]);
        assert_eq!(g.call([6, 0, di, 0x12, INPUT, 0x20, DATA, 0x20]), Ok(1));
        assert_eq!(g.ram[0x2000..0x2002], [0, 2]);
        assert!(g.ram[0x2008..0x2020].iter().all(|&b| b == 0));
        assert_eq!(g.call([6, 0, di, 0x12, INPUT, 0x20, DATA, 0x1c]), Ok(0x20));
        assert_eq!(g.call([6, 0, di, 0x86, INPUT, 0x20, 0, 0]), Ok(1));
        assert_eq!(g.call([6, 0, di, 0x88, INPUT, 0x20, DATA, 4]), Ok(1));
        assert_eq!(g.ram[0x2000..0x2004], 2u32.to_be_bytes());
        g.put(DATA, &[0xEE; 4]);
        assert_eq!(g.call([6, 0, di, 0xe0, INPUT, 0x20, DATA, 4]), Ok(1));
        assert_eq!(g.ram[0x2000..0x2004], [0; 4]);
        assert_eq!(g.call([6, 0, di, 0xa4, INPUT, 0x20, DATA, 0x20]), Ok(2));
        assert_eq!(g.call([6, 0, di, 0xe0, INPUT, 0x20, DATA, 4]), Ok(1));
        assert_eq!(g.ram[0x2000..0x2004], 0x052000u32.to_be_bytes());
        assert_eq!(g.call([6, 0, di, 0x42, INPUT, 0x20, DATA, 4]), Ok(0x80));
        assert_eq!(g.call([6, 0, di, 0x70, INPUT, 0x20, DATA, 0x20]), Err(-106));
        assert_eq!(g.call([7, 0, di, 0x90, 1, 0, VECS, 0]), Ok(0x80));
        assert_eq!(g.call([3, 0, di, DATA, 4, 0, 0, 0]), Err(-101));
        g.close(di as i32);
    }

    #[test]
    fn es_and_stm_open_and_reject_unknown_devices() {
        let mut g = Guest::new();
        assert_eq!(g.open("/dev/nothing", 0), Err(-6));
        assert_eq!(g.open("/nothing", 0), Err(-106));
        let es = g.open(ES, 0).unwrap();
        // Through the IPC words, without a disc title.
        g.put(VECS, &[0x80, 0, 0x2f, 0, 0, 0, 0, 4]);
        let words = [7, 0, es as u32, 0x07, 0, 1, VECS, 0];
        assert_eq!(g.call(words), Ok(0));
        assert_eq!(g.ram[0x2f00..0x2f04], ES_DEVICE_ID.to_be_bytes());
        assert_eq!(g.call([7, 0, es as u32, 0x20, 0, 1, VECS, 0]), Err(-1017));
        assert_eq!(g.call([7, 0, es as u32, 0x00, 0, 1, VECS, 0]), Err(-1017));
        assert_eq!(g.call([3, 0, es as u32, DATA, 4, 0, 0, 0]), Err(-4));
        assert_eq!(g.call([6, 0, es as u32, 0x07, 0, 0, DATA, 4]), Err(-4));
        g.close(es);

        let stm = g.open(STM, 0).unwrap();
        let hook = g.open(STM_EVENTS, 0).unwrap();
        g.put(DATA, &[0xEE; 0x20]);
        assert_eq!(
            g.call([6, 0, stm as u32, 0x5001, INPUT, 0x20, DATA, 0x20]),
            Ok(0)
        );
        assert!(g.ram[0x2000..0x2020].iter().all(|&b| b == 0));
        assert_eq!(
            g.call([6, 0, stm as u32, 0x9999, INPUT, 0x20, DATA, 0x20]),
            Err(-4)
        );
        assert_eq!(
            g.call([6, 0, hook as u32, 0x1000, INPUT, 0x20, DATA, 0x20]),
            Err(PENDING)
        );
        assert_eq!(g.call([6, 0, hook as u32, 0x2001, 0, 0, 0, 0]), Err(-4));
        g.close(stm);
        g.close(hook);
    }

    #[test]
    fn es_reports_the_disc_title() {
        let mut g = Guest::new();
        let es = g.open(ES, 0).unwrap();
        let (ticket, tmd) = title_fixture();
        let t = Some(Title {
            id: TID,
            ticket: &ticket,
            tmd: &tmd,
        });
        let id = TID.to_be_bytes();
        let other = 0x0001_0000_4142_4344u64.to_be_bytes();
        let be32 = |v: u32| v.to_be_bytes().to_vec();

        assert_eq!(g.es(es, t, 0x20, &[], &[8]), (Ok(0), vec![id.to_vec()]));
        let (r, out) = g.es(es, t, 0x1d, &[&id], &[30]);
        assert_eq!(r, Ok(0));
        assert_eq!(out[0], b"/title/00010000/5a545354/data\0");
        assert_eq!(g.es(es, t, 0x1d, &[&id], &[29]).0, Err(-1017));

        // Tickets: one view of 0xd8 bytes for the disc title only.
        assert_eq!(g.es(es, t, 0x12, &[&id], &[4]).1[0], be32(1));
        assert_eq!(g.es(es, t, 0x12, &[&other], &[4]).1[0], be32(0));
        let mut view = vec![0; 4];
        view.extend_from_slice(&ticket[0x1d0..0x2a4]);
        let (r, out) = g.es(es, t, 0x13, &[&id, &be32(1)], &[0xd8]);
        assert_eq!((r, &out[0]), (Ok(0), &view));
        assert_eq!(
            g.es(es, t, 0x13, &[&other, &be32(1)], &[0xd8]).0,
            Err(-1028)
        );
        assert_eq!(g.es(es, t, 0x1b, &[&[]], &[0xd8]).1[0], view);
        assert_eq!(g.es(es, t, 0x1b, &[&ticket], &[0xd8]).1[0], view);

        // TMD view: 0x5c header bytes and 16 bytes per content.
        let (r, out) = g.es(es, t, 0x14, &[&id], &[4]);
        assert_eq!((r, &out[0]), (Ok(0), &be32(0x5c + 32)));
        let (r, out) = g.es(es, t, 0x15, &[&id, &be32(0x7c)], &[0x7c]);
        assert_eq!(r, Ok(0));
        let v = &out[0];
        assert_eq!(v[..4], [1, 0, 0, 0]);
        assert_eq!(v[4..0x1a], tmd[0x184..0x19a]);
        assert_eq!(v[0x18..0x1a], [0x30, 0x31]);
        assert_eq!(v[0x1a..0x58], tmd[0x19a..0x1d8]);
        assert_eq!(v[0x58..0x5c], [0, 2, 0, 2]);
        assert_eq!(v[0x5c..0x6c], tmd[0x1e4..0x1f4]);
        assert_eq!(v[0x6c..0x7c], tmd[0x208..0x218]);
        assert_eq!(v.len(), 0x7c);
        assert_eq!(g.es(es, t, 0x14, &[&other], &[4]).0, Err(-106));
        assert_eq!(
            g.es(es, t, 0x15, &[&id, &be32(0x7c)], &[0x7b]).0,
            Err(-1017)
        );
        // The same view from a TMD passed in.
        assert_eq!(g.es(es, None, 0x19, &[&tmd], &[4]).1[0], be32(0x7c));
        assert_eq!(&g.es(es, None, 0x1a, &[&tmd, &be32(0x7c)], &[0x7c]).1[0], v);
        assert_eq!(
            g.es(es, None, 0x19, &[&tmd[..0x1e4 + 36]], &[4]).0,
            Err(-1017)
        );

        // Stored and disc TMDs, title lists and contents.
        let n = tmd.len();
        assert_eq!(g.es(es, t, 0x34, &[&id], &[4]).1[0], be32(n as u32));
        assert_eq!(g.es(es, t, 0x35, &[&id, &be32(n as u32)], &[n]).1[0], tmd);
        assert_eq!(g.es(es, t, 0x34, &[&other], &[4]).0, Err(-106));
        assert_eq!(g.es(es, t, 0x39, &[], &[4]).1[0], be32(n as u32));
        assert_eq!(g.es(es, t, 0x3a, &[&be32(n as u32)], &[n]).1[0], tmd);
        assert_eq!(g.es(es, t, 0x0e, &[], &[4]).1[0], be32(1));
        assert_eq!(g.es(es, None, 0x0e, &[], &[4]).1[0], be32(0));
        assert_eq!(g.es(es, t, 0x0f, &[&be32(1)], &[8]).1[0], id);
        assert_eq!(g.es(es, t, 0x10, &[&id], &[4]).1[0], be32(2));
        let ids = [be32(0x10), be32(0x11)].concat();
        assert_eq!(g.es(es, t, 0x11, &[&id, &be32(2)], &[8]).1[0], ids);
        let (r, out) = g.es(es, t, 0x16, &[&id], &[8, 4]);
        assert_eq!((r, out), (Ok(0), vec![vec![0; 8], be32(0)]));
        assert_eq!(g.es(es, t, 0x2e, &[], &[4]).1[0], be32(4));
        assert_eq!(g.es(es, t, 0x36, &[], &[4]).1[0], be32(0));
        // Wrong vector counts are invalid arguments.
        assert_eq!(g.es(es, t, 0x20, &[&id], &[8]).0, Err(-1017));

        // DiVerify accepts the disc title and creates its data directory.
        let dir = "/title/00010000/5a545354/data";
        assert!(!g.store.is_dir(dir));
        let (r, _) = g.es(es, t, 0x1c, &[&[], &[], &ticket, &tmd], &[4, 20]);
        assert_eq!(r, Ok(0));
        assert!(g.store.is_dir(dir));
        assert!(!g.store.ensure_title_data(TID));
        g.close(es);
    }

    #[test]
    fn delete_removes_closed_files_and_refuses_open_ones() {
        let mut g = Guest::new();
        g.saved("/title/save/a.bin", b"first save");
        let fd = g.open("/title/save/a.bin", 3).unwrap();
        assert_eq!(g.delete("/title/save/a.bin"), Err(-111));
        assert_eq!(g.read_all("/title/save/a.bin"), b"first save");
        g.write(fd, b"FIRST");
        g.close(fd);
        assert_eq!(g.read_all("/title/save/a.bin"), b"FIRST save");
        assert_eq!(g.delete("/title/save/a.bin"), Ok(0));
        assert_eq!(g.open("/title/save/a.bin", 1), Err(-106));
        assert_eq!(g.delete("/title/save/a.bin"), Err(-106));
        assert!(g.store.files.is_empty());

        // A recreated name starts empty with fresh handles.
        g.saved("/title/save/a.bin", b"x");
        assert_eq!(g.read_all("/title/save/a.bin"), b"x");
    }

    #[test]
    fn rename_moves_contents_without_touching_open_handles() {
        let mut g = Guest::new();
        g.saved("/save/old.dat", b"payload");
        g.saved("/save/keep.dat", b"other");
        assert_eq!(g.rename("/save/old.dat", "/save/new.dat"), Ok(0));
        assert_eq!(g.open("/save/old.dat", 1), Err(-106));
        assert_eq!(g.read_all("/save/new.dat"), b"payload");
        assert_eq!(g.rename("/save/new.dat", "/save/new.dat"), Ok(0));
        let held = g.open("/save/keep.dat", 1).unwrap();
        assert_eq!(g.rename("/save/new.dat", "/save/keep.dat"), Err(-118));
        g.close(held);
        assert_eq!(g.read_all("/save/keep.dat"), b"other");
        assert_eq!(g.rename("/save/missing", "/save/x"), Err(-106));

        let fd = g.open("/save/new.dat", 1).unwrap();
        assert_eq!(g.rename("/save/new.dat", "/save/moved.dat"), Err(-118));
        let n = g.call([3, 0, fd as u32, DATA, 3, 0, 0, 0]);
        assert_eq!(n, Ok(3));
        g.close(fd);
        assert_eq!(g.rename("/save/new.dat", "/other/moved.dat"), Ok(0));
        assert_eq!(g.read_all("/other/moved.dat"), b"payload");
        assert_eq!(g.store.files.len(), 2);
        assert_eq!(g.store.files.values().map(Vec::len).sum::<usize>(), 12);
    }

    #[test]
    fn closed_staging_file_atomically_replaces_an_existing_save() {
        let mut g = Guest::new();
        g.saved("/data/save", b"old");
        g.saved("/tmp/write", b"complete");
        assert_eq!(g.rename("/tmp/write", "/data"), Err(-105));
        assert_eq!(g.rename("/tmp", "/data/save"), Err(-105));
        assert_eq!(g.read_all("/data/save"), b"old");
        assert_eq!(g.read_all("/tmp/write"), b"complete");
        assert_eq!(g.rename("/tmp/write", "/data/save"), Ok(0));
        assert_eq!(g.open("/tmp/write", 1), Err(-106));
        assert_eq!(g.read_all("/data/save"), b"complete");
        assert_eq!(g.store.files.len(), 1);
    }

    #[test]
    fn rewind_preserves_live_files_and_sd_or_fails_without_writes() {
        let mut old = Guest::new();
        old.saved("/a", b"earlier");
        let fd = old.open("/a", 1).unwrap();
        let mut live = Guest::new();
        live.saved("/b", b"later");
        live.store.sd = vec![3; 512];
        assert!(old.store.keep_media(&mut live.store).is_err());
        assert_eq!(live.read_all("/b"), b"later");
        old.close(fd);
        old.store.keep_media(&mut live.store).unwrap();
        assert_eq!(old.read_all("/b"), b"later");
        assert_eq!(old.store.sd, vec![3; 512]);
    }

    #[test]
    fn fs_ioctls_reject_device_and_malformed_requests() {
        let mut g = Guest::new();
        g.saved("/a", b"1");
        assert_eq!(g.delete("/dev/fs"), Err(-102));
        assert_eq!(g.rename("/a", "/dev/x"), Err(-102));
        assert_eq!(g.rename("/dev/fs", "/b"), Err(-102));
        assert_eq!(g.delete("relative"), Err(-101));
        assert_eq!(g.delete("/a/../a"), Err(-101));
        assert_eq!(g.ioctl(7, &field("/a")[..63]), Err(-101));
        assert_eq!(g.ioctl(8, &[0; 127]), Err(-101));
        assert_eq!(g.ioctl(3, &[0; 74]), Err(-101));
        let fs = g.fs;
        assert_eq!(g.call([3, 0, fs, DATA, 4, 0, 0, 0]), Err(-101));
        // A path filling all 64 bytes has no terminator.
        assert_eq!(g.delete(&"/".repeat(64)), Err(-101));
        assert_eq!(g.read_all("/a"), b"1");
    }

    // Test decoder for the SYSCONF image: walks the item offset table and
    // returns name -> (type, stored data, array length prefixes included).
    fn decode_sysconf(bytes: &[u8]) -> BTreeMap<String, (u32, Vec<u8>)> {
        assert_eq!(bytes.len(), 0x4000);
        assert_eq!(&bytes[..4], b"SCv0");
        assert_eq!(&bytes[0x3ffc..], b"SCed");
        assert!(bytes[0x3fae..0x3ffc].iter().all(|&b| b == 0));
        let count = usize::from(u16::from_be_bytes([bytes[4], bytes[5]]));
        let end_at = 6 + 2 * count;
        let end = usize::from(u16::from_be_bytes([bytes[end_at], bytes[end_at + 1]]));
        let mut items = BTreeMap::new();
        let mut previous = end_at + 2;
        for i in 0..count {
            let slot = 6 + 2 * i;
            let at = usize::from(u16::from_be_bytes([bytes[slot], bytes[slot + 1]]));
            assert_eq!(at, previous, "items must be contiguous");
            let header = bytes[at];
            let kind = u32::from(header >> 5);
            let n = usize::from(header & 31) + 1;
            let name = std::str::from_utf8(&bytes[at + 1..at + 1 + n]).unwrap();
            let p = at + 1 + n;
            let len = match kind {
                1 => 2 + usize::from(u16::from_be_bytes([bytes[p], bytes[p + 1]])) + 1,
                2 => 1 + usize::from(bytes[p]) + 1,
                3 | 7 => 1,
                4 => 2,
                5 => 4,
                6 => 8,
                other => panic!("unknown item type {other}"),
            };
            let data = bytes[p..p + len].to_vec();
            assert!(items.insert(name.to_string(), (kind, data)).is_none());
            previous = p + len;
        }
        assert_eq!(previous, end, "end offset must follow the last item");
        assert!(end <= 0x3fae);
        items
    }
    const SYSCONF_ITEMS: usize = 33;

    #[test]
    fn directories_are_explicit_and_implicit() {
        let mut g = Guest::new();
        assert_eq!(g.create_dir("/save"), Ok(0));
        assert_eq!(g.create_dir("/save"), Err(-105));
        assert_eq!(g.create_dir("/save/sub"), Ok(0));
        assert_eq!(g.create("/save/data.bin"), Ok(0));
        // A file or directory at an existing name is rejected in both ways.
        assert_eq!(g.create_dir("/save/data.bin"), Err(-105));
        assert_eq!(g.create("/save"), Err(-105));
        // Implicit directories exist without a stored marker.
        assert_eq!(g.create("/implicit/x.bin"), Ok(0));
        assert_eq!(g.get_attr("/implicit").0, Ok(0));
        assert_eq!(g.get_attr("/save").0, Ok(0));
        assert_eq!(g.get_attr("/save/missing").0, Err(-106));
        assert_eq!(g.get_attr("/").0, Ok(0));
        // A regular file cannot be a parent.
        assert_eq!(g.create("/save/data.bin/x"), Err(-101));
        assert_eq!(g.create_dir("/save/data.bin/x"), Err(-101));
        // GetAttr returns the CreateDir layout: owner 0, group 0, the path,
        // 3/3/3 permissions and attributes 0.
        let (r, attr) = g.get_attr("/save/data.bin");
        assert_eq!(r, Ok(0));
        assert_eq!(&attr[..6], &[0; 6]);
        assert_eq!(&attr[6..20], b"/save/data.bin");
        assert!(attr[20..70].iter().all(|&b| b == 0));
        assert_eq!(&attr[70..], &[3, 3, 3, 0]);
        // SetAttr accepts existing targets only.
        let mut set = [0u8; 74];
        set[6..12].copy_from_slice(b"/save\0");
        assert_eq!(g.ioctl(5, &set), Ok(0));
        set[6..12].copy_from_slice(b"/gone\0");
        assert_eq!(g.ioctl(5, &set), Err(-106));
        assert!(g.store.files.contains_key("/save/"));
        assert!(g.store.files.contains_key("/save/sub/"));
        assert!(!g.store.files.contains_key("/implicit/"));
    }

    #[test]
    fn readdir_lists_direct_children_and_counts() {
        let mut g = Guest::new();
        assert_eq!(g.create_dir("/dir"), Ok(0));
        assert_eq!(g.create_dir("/dir/sub"), Ok(0));
        assert_eq!(g.create("/dir/b.bin"), Ok(0));
        assert_eq!(g.create("/dir/a.bin"), Ok(0));
        assert_eq!(g.create("/dir/sub/deep"), Ok(0));
        assert_eq!(g.create("/other"), Ok(0));
        let path = field("/dir");
        // One path in, one entry count out.
        let (r, out) = g.ioctlv(4, &[&path], &[4]);
        assert_eq!(r, Ok(0));
        assert_eq!(out[0], 3u32.to_be_bytes());
        // Two ins (path, max) and two outs (names, count).
        let max = 2u32.to_be_bytes();
        let (r, out) = g.ioctlv(4, &[&path, &max], &[26, 4]);
        assert_eq!(r, Ok(0));
        assert_eq!(out[1], 2u32.to_be_bytes());
        assert_eq!(&out[0][..13], b"a.bin\0\0\0\0\0\0\0\0");
        assert_eq!(&out[0][13..], b"b.bin\0\0\0\0\0\0\0\0");
        // A larger limit reports every child; the names buffer also caps it.
        let max = 8u32.to_be_bytes();
        let (r, out) = g.ioctlv(4, &[&path, &max], &[13 * 8, 4]);
        assert_eq!(r, Ok(0));
        assert_eq!(out[1], 3u32.to_be_bytes());
        assert_eq!(&out[0][26..39], b"sub\0\0\0\0\0\0\0\0\0\0");
        let (r, out) = g.ioctlv(4, &[&path, &max], &[13, 4]);
        assert_eq!(r, Ok(0));
        assert_eq!(out[1], 1u32.to_be_bytes());
        // The root lists its top-level entries.
        let root = field("/");
        let (r, out) = g.ioctlv(4, &[&root], &[4]);
        assert_eq!(r, Ok(0));
        assert_eq!(out[0], 2u32.to_be_bytes());
        // Files and missing paths are not directories; wrong shapes fail.
        let file = field("/other");
        assert_eq!(g.ioctlv(4, &[&file], &[4]).0, Err(-101));
        let missing = field("/none");
        assert_eq!(g.ioctlv(4, &[&missing], &[4]).0, Err(-106));
        assert_eq!(g.ioctlv(4, &[&path, &max], &[4]).0, Err(-101));
    }

    #[test]
    fn directory_delete_and_rename_move_subtrees() {
        let mut g = Guest::new();
        assert_eq!(g.create_dir("/d"), Ok(0));
        assert_eq!(g.create_dir("/d/s"), Ok(0));
        g.saved("/d/a", b"alpha");
        g.saved("/d/s/b", b"beta");
        // A handle anywhere in the subtree blocks delete and rename.
        let fd = g.open("/d/s/b", 1).unwrap();
        assert_eq!(g.delete("/d"), Err(-111));
        assert_eq!(g.rename("/d", "/e"), Err(-118));
        g.close(fd);
        assert_eq!(g.rename("/d", "/e"), Ok(0));
        assert_eq!(g.open("/d/a", 1), Err(-106));
        assert_eq!(g.get_attr("/d").0, Err(-106));
        assert_eq!(g.get_attr("/e/s").0, Ok(0));
        assert_eq!(g.read_all("/e/a"), b"alpha");
        assert_eq!(g.read_all("/e/s/b"), b"beta");
        assert_eq!(g.rename("/e", "/e/inside"), Err(-101));
        assert_eq!(g.rename("/e", "/e"), Ok(0));
        assert_eq!(g.rename("/e", "/x"), Ok(0));
        g.saved("/y", b"y");
        assert_eq!(g.rename("/x", "/y"), Err(-105));
        assert_eq!(g.rename("/x", "/y/z"), Err(-101));
        assert_eq!(g.delete("/x"), Ok(0));
        assert!(g.store.files.contains_key("/y"));
        assert!(!g.store.files.keys().any(|k| k.starts_with("/x/")));
        assert_eq!(g.delete("/x"), Err(-106));
        // Deleting a file removes only that entry; its parent stays.
        assert_eq!(g.delete("/y"), Ok(0));
        assert!(!g.store.files.contains_key("/y"));
        assert!(g.store.files.is_empty());
    }

    #[test]
    fn stats_and_usage_report_clusters_and_inodes() {
        let mut g = Guest::new();
        let (r, stats) = g.ioctl_io(2, &[], 0x1c);
        assert_eq!(r, Ok(0));
        let words = |b: &[u8]| -> Vec<u32> {
            b.chunks_exact(4)
                .map(|c| u32::from_be_bytes(c.try_into().unwrap()))
                .collect()
        };
        assert_eq!(words(&stats), vec![0x4000, 1024, 0, 0, 0, 1024, 0]);
        assert_eq!(g.create_dir("/d"), Ok(0));
        g.saved("/d/empty", b"");
        g.saved("/small", b"12345");
        assert_eq!(g.create("/big"), Ok(0));
        let fd = g.open("/big", 2).unwrap();
        for n in [0x2000usize, 0x2000, 1] {
            g.write(fd, &vec![0x5a; n]);
        }
        g.close(fd);
        let (r, stats) = g.ioctl_io(2, &[], 0x1c);
        assert_eq!(r, Ok(0));
        // /big takes 2 clusters, /small 1, /d/empty 0; 4 entries in total.
        assert_eq!(words(&stats), vec![0x4000, 1021, 3, 0, 0, 1020, 4]);
        let root = field("/");
        let (r, out) = g.ioctlv(0xc, &[&root], &[4, 4]);
        assert_eq!(r, Ok(0));
        assert_eq!(out[0], 3u32.to_be_bytes());
        // The root, /d and the three files.
        assert_eq!(out[1], 5u32.to_be_bytes());
        let dir = field("/d");
        let (r, out) = g.ioctlv(0xc, &[&dir], &[4, 4]);
        assert_eq!(r, Ok(0));
        assert_eq!(out[0], 0u32.to_be_bytes());
        assert_eq!(out[1], 2u32.to_be_bytes());
        let big = field("/big");
        let (r, out) = g.ioctlv(0xc, &[&big], &[4, 4]);
        assert_eq!(r, Ok(0));
        assert_eq!(out[0], 2u32.to_be_bytes());
        assert_eq!(out[1], 1u32.to_be_bytes());
        let missing = field("/none");
        assert_eq!(g.ioctlv(0xc, &[&missing], &[4, 4]).0, Err(-106));
        assert_eq!(g.ioctlv(0xc, &[&root], &[4]).0, Err(-101));
    }

    #[test]
    fn guest_session_never_exports_temporary_writes() {
        let mut machine = GameCube::new();
        machine.state.bus.enable_wii();
        let store = machine.storage_mut().unwrap();
        store.title = Some(TID);
        store.ensure_title_data(TID);
        let path = format!("{}/save", data_dir(TID));
        store.files.insert(path.clone(), vec![1, 2, 3]);
        store.files.insert("/shared2/file".into(), vec![5]);
        let before = machine.wii_saves().unwrap();
        let store = machine.storage_mut().unwrap();
        store.guest_boot();
        assert!(!store.exists(&data_dir(TID)));
        assert_eq!(store.files["/shared2/file"], [5]);
        store.files.insert(path, vec![4]);
        store.guest_boot();
        assert_eq!(machine.wii_saves().unwrap(), before);
        assert!(machine.load_wii_saves(&before).is_err());
        let guest = machine.save_state();
        let mut other = GameCube::new();
        other.state.bus.enable_wii();
        let store = other.storage_mut().unwrap();
        store.title = Some(TID);
        store
            .files
            .insert(format!("{}/save", data_dir(TID)), vec![9, 8, 7]);
        let live = other.wii_saves().unwrap();
        other.load_state(&guest).unwrap();
        other.storage_mut().unwrap().files.clear();
        assert_eq!(other.wii_saves().unwrap(), live);
        other.load_state_keep_saves(&guest).unwrap();
        assert_eq!(other.wii_saves().unwrap(), live);
    }
    #[test]
    fn offline_time_reports_unsynced_then_guest_time() {
        let mut g = Guest::new();
        let fd = g.open(KD_TIME, 0).unwrap() as u32;
        assert_eq!(g.call([6, 0, fd, 0x14, 0, 0, DATA, 12]), Ok(0));
        assert_eq!(&g.ram[0x2000..0x2004], &(-30i32).to_be_bytes());
        g.put(INPUT, &0x40000000u64.to_be_bytes());
        assert_eq!(g.call([6, 0, fd, 0x15, INPUT, 8, DATA, 4]), Err(-4));
        assert_eq!(g.call([6, 0, fd, 0x15, INPUT, 12, DATA, 4]), Ok(0));
        assert_eq!(g.call([6, 0, fd, 0x14, 0, 0, DATA, 12]), Ok(0));
        assert_eq!(&g.ram[0x2004..0x200c], &0x40000000u64.to_be_bytes());
    }
    #[test]
    fn offline_scheduler_can_pause_and_resume() {
        let mut g = Guest::new();
        let fd = g.open(KD, 0).unwrap();
        for ioctl in [1, 2, 3] {
            g.ram[0x2000..0x2004].fill(0xff);
            assert_eq!(g.call([6, 0, fd as u32, ioctl, 0, 0, DATA, 4]), Ok(0));
            assert_eq!(&g.ram[0x2000..0x2004], &[0; 4]);
        }
        assert!(g.call([6, 0, fd as u32, 0xb, 0, 0, DATA, 8]).is_err());
    }
    #[test]
    fn only_empty_controller_tables_are_upgraded() {
        let mut file = sysconf_image(SysconfRegion::Pal, false);
        let expected = file.clone();
        let start = file.windows(7).position(|w| w == b"BT.DINF").unwrap() + 9;
        file[start..start + 0x461].fill(0);
        register_missing_remote(&mut file);
        assert_eq!(file, expected);
        file[start + 1] = 0xff;
        let paired = file.clone();
        register_missing_remote(&mut file);
        assert_eq!(file, paired);
        register_missing_remote(&mut file[..100]);
    }
    #[test]
    fn sysconf_round_trip_and_region_defaults() {
        let mut store = Storage::default();
        assert!(store.ensure_sysconf(SysconfRegion::Pal, true));
        assert!(!store.ensure_sysconf(SysconfRegion::Ntsc, false));
        assert!(store.valid());
        let image = store.files.get(SYSCONF).unwrap().clone();
        let items = decode_sysconf(&image);
        assert_eq!(items.len(), SYSCONF_ITEMS);
        let get = |name: &str| items.get(name).unwrap_or_else(|| panic!("missing {name}"));
        let byte = |name: &str| get(name).1[0];
        let long = |name: &str| u32::from_be_bytes(get(name).1.as_slice().try_into().unwrap());
        for name in [
            "BT.BAR", "BT.MOT", "BT.SPKV", "IPL.AR", "IPL.DH", "IPL.E60", "IPL.LNG", "IPL.PGS",
            "IPL.SND", "IPL.SSV", "IPL.UPT", "DEV.BTM", "DEV.CTC", "DEV.DSM", "DEV.VIM",
        ] {
            assert_eq!(get(name).0, 3, "{name} type");
        }
        for name in ["IPL.CD", "IPL.CD2", "IPL.EULA", "MPLS.MOVIE", "WWW.RST"] {
            assert_eq!(get(name).0, 7, "{name} type");
        }
        for name in [
            "BT.SENS", "IPL.CB", "IPL.FRC", "IPL.INC", "NET.CTPC", "NET.WCFG",
        ] {
            assert_eq!(get(name).0, 5, "{name} type");
        }
        assert_eq!(get("IPL.TID").0, 6);
        assert_eq!(get("IPL.TID").1, vec![0; 8]);
        for name in ["BT.CDIF", "BT.DINF", "IPL.SADR"] {
            assert_eq!(get(name).0, 1, "{name} type");
        }
        for name in ["IPL.IDL", "IPL.NIK", "IPL.PC"] {
            assert_eq!(get(name).0, 2, "{name} type");
        }
        assert_eq!(byte("BT.BAR"), 0);
        assert_eq!(byte("BT.MOT"), 1);
        assert_eq!(byte("BT.SPKV"), 0x58);
        assert_eq!(long("BT.SENS"), 3);
        assert_eq!(byte("IPL.AR"), 0);
        assert_eq!(long("IPL.CB"), 0);
        assert_eq!(byte("IPL.CD"), 1);
        assert_eq!(byte("IPL.CD2"), 0);
        assert_eq!(byte("IPL.DH"), 0);
        assert_eq!(byte("IPL.E60"), 1);
        assert_eq!(byte("IPL.EULA"), 1);
        assert_eq!(long("IPL.FRC"), 48);
        assert_eq!(long("IPL.INC"), 0);
        assert_eq!(byte("IPL.LNG"), 1);
        assert_eq!(byte("IPL.PGS"), 0);
        assert_eq!(byte("IPL.SND"), 1);
        assert_eq!(byte("IPL.SSV"), 0);
        assert_eq!(byte("IPL.UPT"), 0);
        assert_eq!(byte("DEV.BTM"), 0);
        assert_eq!(byte("DEV.CTC"), 2);
        assert_eq!(byte("DEV.DSM"), 0);
        assert_eq!(byte("DEV.VIM"), 1);
        assert_eq!(byte("MPLS.MOVIE"), 1);
        assert_eq!(long("NET.CTPC"), 0);
        assert_eq!(long("NET.WCFG"), 0);
        assert_eq!(byte("WWW.RST"), 0);
        // Arrays carry a length-minus-one prefix.
        for (name, prefix, len) in [("BT.CDIF", 0x204u16, 0x207), ("BT.DINF", 0x460, 0x463)] {
            let data = &get(name).1;
            assert_eq!(data.len(), len, "{name} length");
            assert_eq!(&data[..2], &prefix.to_be_bytes(), "{name} prefix");
            if name == "BT.DINF" {
                assert_eq!(data[2], 1);
                assert_eq!(&data[3..73], &data[703..773]);
                assert_eq!(&data[9..28], b"Nintendo RVL-CNT-01");
                assert!(data[73..703].iter().all(|&b| b == 0));
            } else {
                assert!(data[2..].iter().all(|&b| b == 0), "{name} payload");
            }
        }
        let sadr = &get("IPL.SADR").1;
        assert_eq!(sadr.len(), 0x100a);
        assert_eq!(&sadr[..2], &0x1007u16.to_be_bytes());
        assert!(sadr[2..].iter().all(|&b| b == 0));
        assert_eq!(get("IPL.IDL").1, vec![1, 0, 0]);
        let mut nik = vec![0u8; 0x16];
        nik.insert(0, 0x15);
        assert_eq!(get("IPL.NIK").1, nik);
        let pc = &get("IPL.PC").1;
        assert_eq!(pc.len(), 0x4b);
        assert_eq!(pc[0], 0x49);
        assert_eq!(pc[1], 0);
        assert_eq!(pc[2], 0);
        assert_eq!(pc[3], 0x14);
        assert!(pc[4..].iter().all(|&b| b == 0));
        // Other regions and the 60 Hz flag.
        for (region, lng, ctc, vim) in [
            (SysconfRegion::Ntsc, 1, 1, 0),
            (SysconfRegion::Jpn, 0, 0, 0),
        ] {
            let items = decode_sysconf(&sysconf_image(region, false));
            assert_eq!(items["IPL.LNG"].1, vec![lng]);
            assert_eq!(items["DEV.CTC"].1, vec![ctc]);
            assert_eq!(items["DEV.VIM"].1, vec![vim]);
            assert_eq!(items["IPL.E60"].1, vec![0]);
        }
        // The guest reads it through /dev/fs as an ordinary file.
        let mut g = Guest::new();
        assert!(g.store.ensure_sysconf(SysconfRegion::Ntsc, true));
        let fd = g.open(SYSCONF, 1).unwrap();
        let mut got = Vec::new();
        loop {
            let n = g.call([3, 0, fd as u32, DATA, 0x2000, 0, 0, 0]).unwrap() as usize;
            if n == 0 {
                break;
            }
            let p = (DATA & 0x3FFF_FFFF) as usize;
            got.extend_from_slice(&g.ram[p..p + n]);
        }
        g.close(fd);
        assert_eq!(got.len(), 0x4000);
        assert_eq!(got, g.store.files[SYSCONF]);
        assert_eq!(g.get_attr(SYSCONF).0, Ok(0));
        let shared = field("/shared2");
        let (r, out) = g.ioctlv(4, &[&shared], &[4]);
        assert_eq!(r, Ok(0));
        assert_eq!(out[0], 1u32.to_be_bytes());
        let sys = field("/shared2/sys");
        let (r, out) = g.ioctlv(0xc, &[&sys], &[4, 4]);
        assert_eq!(r, Ok(0));
        assert_eq!(out[0], 1u32.to_be_bytes());
        // The directory itself and SYSCONF.
        assert_eq!(out[1], 2u32.to_be_bytes());
    }

    #[test]
    fn save_archives_without_directories_still_validate() {
        // Older GCXWFS01 stores hold plain file names only.
        let mut old: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        old.insert("/title/save/a.bin".into(), b"old".to_vec());
        old.insert("/tmp/data.bin".into(), vec![1, 2, 3]);
        assert!(files_valid(&old));
        // Markers mix with plain files and survive the archive encoding.
        let mut mixed = old.clone();
        mixed.insert("/title/".into(), Vec::new());
        mixed.insert("/title/save/".into(), Vec::new());
        assert!(files_valid(&mixed));
        let mut bytes = Vec::new();
        bincode::serialize_into(&mut bytes, &mixed).unwrap();
        let back: BTreeMap<String, Vec<u8>> = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(bytes.len() as u64)
            .reject_trailing_bytes()
            .deserialize(&bytes)
            .unwrap();
        assert_eq!(back, mixed);
        // Markers carry no data, cannot sit on a file name and no entry may
        // live below a regular file.
        let mut marker_with_data = mixed.clone();
        marker_with_data.insert("/title/".into(), vec![1]);
        assert!(!files_valid(&marker_with_data));
        let mut file_and_dir = mixed.clone();
        file_and_dir.insert("/tmp".into(), Vec::new());
        assert!(!files_valid(&file_and_dir));
        let mut below_file = mixed.clone();
        below_file.insert("/tmp/data.bin/x".into(), Vec::new());
        assert!(!files_valid(&below_file));
        let mut device = mixed.clone();
        device.insert("/dev/fs/".into(), Vec::new());
        assert!(!files_valid(&device));
    }
}
