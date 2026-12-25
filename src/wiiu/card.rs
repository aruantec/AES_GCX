//! The SD card: a folder of the host that titles mount as `/vol/external01`.
//!
//! References: FSMount, FSGetMountSource and FSUnmount in the WUT header
//! coreinit/filesystem.h.
//!
//! Assumptions:
//! - A card belongs to the owner and not to the console, so its files are not in a save
//!   state and changes reach the folder at once.
//! - Names keep their case but do not distinguish it, as on a FAT volume.
//! - The card has 32 GB, and the space of its files is not subtracted.
//! - Entries of the host that are links do not exist for the guest.
use super::content::clean;
use super::save::{Detail, MODE, Refused};
use std::collections::BTreeMap;
use std::fs;
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Where the card is in the file system of the console.
pub(super) const MOUNT: &str = "/vol/external01";
pub(super) const SPACE: u64 = 32 << 30;
/// Largest file of a FAT volume.
const LARGEST: u64 = u32::MAX as u64;

#[derive(Default)]
pub(super) struct Card {
    root: Option<PathBuf>,
    /// Files that are open on the host. Opened again when needed.
    open: BTreeMap<u32, fs::File>,
}

/// The path below the card. None for all other volumes.
pub(super) fn below(path: &str) -> Option<&str> {
    let rest = path.strip_prefix(MOUNT)?;
    (rest.is_empty() || rest.starts_with('/')).then(|| rest.trim_start_matches('/'))
}

/// False for names that Windows takes for a device or changes.
fn plain(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or_default();
    let stem = stem.trim_end().to_ascii_uppercase();
    let numbered = |front: &str| {
        let rest = stem.strip_prefix(front);
        rest.is_some_and(|r| r.chars().count() == 1)
    };
    !(name.ends_with(['.', ' '])
        || name.contains(|c: char| c.is_control() || "<>\"|?*\\:".contains(c))
        || ["CON", "PRN", "AUX", "NUL"].contains(&stem.as_str())
        || numbered("COM")
        || numbered("LPT"))
}

fn refused(e: std::io::Error) -> Refused {
    match e.kind() {
        ErrorKind::NotFound => Refused::Missing,
        ErrorKind::AlreadyExists => Refused::Exists,
        ErrorKind::DirectoryNotEmpty => Refused::NotEmpty,
        ErrorKind::NotADirectory => Refused::NotDirectory,
        _ => Refused::Full,
    }
}

impl Card {
    pub fn set(&mut self, dir: PathBuf) -> Result<(), String> {
        fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        self.open.clear();
        self.root = Some(dir);
        Ok(())
    }
    /// The same card for a console with other open files.
    pub fn closed(mut self) -> Self {
        self.open.clear();
        self
    }
    pub fn present(&self) -> bool {
        self.root.is_some()
    }

    /// The path on the host, with the case of the entries that exist. The last name may be
    /// a new one.
    fn host(&self, path: &str) -> Result<PathBuf, Refused> {
        let mut out = self.root.clone().ok_or(Refused::Missing)?;
        let path = clean(path).ok_or(Refused::Missing)?;
        let mut names = path.split('/').filter(|n| !n.is_empty()).peekable();
        while let Some(name) = names.next() {
            if !plain(name) {
                return Err(Refused::Missing);
            }
            let list = fs::read_dir(&out).map_err(refused)?;
            let same = |e: &fs::DirEntry| {
                let own = e.file_name();
                own.to_str().is_some_and(|n| n.eq_ignore_ascii_case(name))
            };
            match list.flatten().find(same) {
                Some(e) => {
                    let kind = e.file_type().map_err(refused)?;
                    if kind.is_symlink() {
                        return Err(Refused::Missing);
                    }
                    out = e.path();
                    if names.peek().is_some() && !kind.is_dir() {
                        return Err(Refused::NotDirectory);
                    }
                }
                None if names.peek().is_none() => out.push(name),
                None => return Err(Refused::Missing),
            }
        }
        Ok(out)
    }

    pub fn detail(&self, path: &str) -> Option<Detail> {
        describe(&self.host(path).ok()?)
    }
    pub fn list(&self, path: &str) -> Option<Vec<(String, Detail)>> {
        let list = fs::read_dir(self.host(path).ok()?).ok()?;
        let entry = |e: fs::DirEntry| {
            let name = e.file_name().into_string().ok().filter(|n| plain(n))?;
            Some((name, describe(&e.path())?))
        };
        let mut list: Vec<_> = list.flatten().filter_map(entry).collect();
        list.sort_by(|a, b| a.0.cmp(&b.0));
        Some(list)
    }
    pub fn make_dir(&self, path: &str) -> Result<(), Refused> {
        fs::create_dir(self.host(path)?).map_err(refused)
    }
    pub fn remove(&self, path: &str) -> Result<(), Refused> {
        let host = self.host(path)?;
        if self.root.as_ref() == Some(&host) {
            return Err(Refused::NotEmpty);
        }
        match describe(&host) {
            Some(info) if info.dir => fs::remove_dir(host).map_err(refused),
            Some(_) => fs::remove_file(host).map_err(refused),
            None => Err(Refused::Missing),
        }
    }
    pub fn rename(&self, from: &str, to: &str) -> Result<(), Refused> {
        let (from, to) = (self.host(from)?, self.host(to)?);
        if self.root.as_ref() == Some(&from) {
            return Err(Refused::NotEmpty);
        }
        if describe(&from).is_none() {
            return Err(Refused::Missing);
        }
        if describe(&to).is_some() && from != to {
            return Err(Refused::Exists);
        }
        fs::rename(from, to).map_err(refused)
    }

    /// Makes an empty file, or empties the one that exists.
    pub fn create(&self, path: &str) -> Result<(), Refused> {
        fs::File::create(self.host(path)?)
            .map(drop)
            .map_err(refused)
    }
    pub fn close(&mut self, id: u32) {
        self.open.remove(&id);
    }
    fn file(&mut self, id: u32, path: &str) -> Result<&mut fs::File, Refused> {
        if !self.open.contains_key(&id) {
            let host = self.host(path)?;
            describe(&host)
                .filter(|info| !info.dir)
                .ok_or(Refused::Missing)?;
            // A folder without the right to write still can be read.
            let both = fs::File::options().read(true).write(true).open(&host);
            let file = both.or_else(|_| fs::File::open(&host)).map_err(refused)?;
            self.open.insert(id, file);
        }
        self.open.get_mut(&id).ok_or(Refused::Missing)
    }
    pub fn length(&mut self, id: u32, path: &str) -> u64 {
        let info = self.file(id, path).ok().and_then(|f| f.metadata().ok());
        info.map_or(0, |m| m.len())
    }
    /// Number of bytes that the file has from there on, at most those of `out`.
    pub fn read(&mut self, id: u32, path: &str, at: u64, out: &mut [u8]) -> Result<usize, Refused> {
        let file = self.file(id, path)?;
        file.seek(SeekFrom::Start(at)).map_err(refused)?;
        let mut done = 0;
        while done < out.len() {
            match file.read(&mut out[done..]).map_err(refused)? {
                0 => break,
                n => done += n,
            }
        }
        Ok(done)
    }
    pub fn write(&mut self, id: u32, path: &str, at: u64, data: &[u8]) -> Result<(), Refused> {
        if at + data.len() as u64 > LARGEST {
            return Err(Refused::Full);
        }
        let file = self.file(id, path)?;
        file.seek(SeekFrom::Start(at)).map_err(refused)?;
        file.write_all(data).map_err(refused)
    }
    pub fn truncate(&mut self, id: u32, path: &str, size: u64) -> Result<(), Refused> {
        if size > LARGEST {
            return Err(Refused::Full);
        }
        self.file(id, path)?.set_len(size).map_err(refused)
    }
}

fn describe(host: &Path) -> Option<Detail> {
    let info = fs::symlink_metadata(host).ok()?;
    if info.is_symlink() {
        return None;
    }
    let size = if info.is_dir() { 0 } else { info.len() };
    let time = info.modified().ok().map_or(0, super::save::file_time);
    Some(Detail {
        dir: info.is_dir(),
        size,
        space: size,
        quota: None,
        mode: MODE,
        created: time,
        modified: time,
    })
}
