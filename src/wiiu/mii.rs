//! The data of the console that titles build Miis from, title 0005001B-10056000. Their Mii
//! library loads one of four files and does not start without it.
//!
//! The core has no such data. It supplies a file of its own with a valid header and a
//! directory in which every part is empty, so that the library starts and titles run, but
//! Miis have no shapes. The owner of a console can supply a folder with the real files.
//!
//! Known about the header, all big-endian, from the public description of the format (the
//! identifier, a version, the size of all unpacked parts, directories with fixed slots) and
//! from what the library reads of a synthetic file: +0 `FFRA`, +4 the version 0x00070000,
//! +0xc the size of the memory for the unpacked parts. It copies the first 0x4a00 bytes to
//! that memory, which therefore has to be at least as large. From +0x14 on are the
//! directories. Their entries have 16 bytes with the size of the part at +4, 0 if there is
//! none. The use of the other fields is not known.
use std::path::Path;
use std::sync::Arc;

pub(super) const TITLE: u64 = 0x0005_001b_1005_6000;
/// Data of other titles as titles see it, below /vol.
const SHARED: &str = "shared";
/// Mii Maker for the three regions. The Mii library reads the Miis that it has saved, or
/// writes an empty list. It does not start if it can do neither.
pub(super) const MAKER: [u64; 3] = [
    0x0005_0010_1004_a000,
    0x0005_0010_1004_a100,
    0x0005_0010_1004_a200,
];
const NAMES: [&str; 4] = [
    "FFLResHigh.dat",
    "FFLResHighLG.dat",
    "FFLResMiddle.dat",
    "FFLResMiddleLG.dat",
];
const MAGIC: &[u8; 4] = b"FFRA";
const HEADER: usize = 0x4a00;
/// More than twice the largest file.
const LIMIT: u64 = 16 << 20;

/// The path of a file of the title for a guest. That it is there is not implied.
pub(super) fn path(name: &str) -> String {
    let name = name.trim_start_matches('/');
    format!("/vol/{SHARED}/{TITLE:016x}/{name}")
}

fn own() -> Arc<[u8]> {
    let mut file = vec![0; HEADER];
    file[..4].copy_from_slice(MAGIC);
    file[4..8].copy_from_slice(&0x0007_0000u32.to_be_bytes());
    file[0xc..0x10].copy_from_slice(&(HEADER as u32).to_be_bytes());
    file.into()
}

fn load(file: &Path) -> Option<Arc<[u8]>> {
    let size = file.metadata().ok().filter(|m| m.is_file())?.len();
    if !(HEADER as u64..=LIMIT).contains(&size) {
        return None;
    }
    let data = std::fs::read(file).ok()?;
    data.starts_with(MAGIC).then(|| data.into())
}

/// Number of usable files with Mii data in a folder, for a settings page. There are four,
/// and each title uses one of them.
pub fn mii_files(dir: &Path) -> usize {
    let usable = |n: &&&str| load(&dir.join(n)).is_some();
    NAMES.iter().filter(usable).count()
}

pub(super) struct Files([Arc<[u8]>; 4]);
impl Default for Files {
    fn default() -> Self {
        let own = own();
        Self(std::array::from_fn(|_| own.clone()))
    }
}
impl Files {
    /// The usable files of a folder. The others stay the ones of the core.
    pub fn from(dir: &Path) -> Self {
        let mut files = Self::default();
        for (file, name) in files.0.iter_mut().zip(NAMES) {
            if let Some(data) = load(&dir.join(name)) {
                *file = data;
            }
        }
        files
    }
    /// The file with a clean path below /vol.
    pub fn find(&self, path: &str) -> Option<Arc<[u8]>> {
        let (title, name) = path
            .strip_prefix(SHARED)?
            .strip_prefix('/')?
            .split_once('/')?;
        if u64::from_str_radix(title, 16) != Ok(TITLE) {
            return None;
        }
        let i = NAMES.iter().position(|n| n.eq_ignore_ascii_case(name))?;
        Some(self.0[i].clone())
    }
}
