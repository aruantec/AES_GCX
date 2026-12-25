//! The save volume of a title.
//!
//! It lives in memory and in save states. With a directory of the host it is loaded once
//! and complete saves are written back.
//!
//! Each directory at the top is a quota: `common`, one for each account and one for each
//! temporary directory. What the application changes in a quota is provisional until it
//! flushes the quota. A rollback returns to the last flush. `undo` holds what the changed
//! entries were at that time.
//!
//! The host only gets the contents of a flushed quota. All its changes go there at once:
//! new contents and a list of the changes are written to a directory of their own first.
//! Only when everything is on the drive the changes are applied. After an interruption
//! the next start finishes them or, without a complete list, leaves the old save as it
//! was. A quota that the application never flushed counts as complete when all its files
//! are closed for some time.
//!
//! References: WUT headers coreinit/filesystem.h and nn/save/save.h, and the description
//! of meta.xml for the sizes of the quotas, https://wiiubrew.org/wiki/Meta.xml
//!
//! Assumptions:
//! - Only the bytes of files and the space that is reserved for them count. Without a
//!   size in meta.xml a quota has 64 MiB.
//! - A quota has at most FILES entries, and a name has to fit on the host.
//! - Names keep their case but do not distinguish it. `common` and the directories of the
//!   accounts always exist.
//! - A quota that was never flushed returns to its contents at the start.
//! - Modes and reserved space are not kept on the host. The time of a file is.
use super::content::Info;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Error, ErrorKind};
use std::path::{Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};

const QUOTA: u64 = 64 << 20;
/// Largest quota, and most that is read from the host for one.
const TOTAL: u64 = 512 << 20;
/// Most entries in a quota.
const FILES: usize = 4096;
/// Longest name that hosts can store, and most temporary directories at a time.
const NAME: usize = 255;
const TEMPORARIES: usize = 16;
/// FS_MAX_PATH of WUT.
const PATH: usize = 0x27f;
/// Start of the names of temporary directories. They never reach the host.
const VOLATILE: &str = "temp";
/// What Mii Maker saves for all titles. Each title has its own here, and it is not in the
/// list of the volume.
pub(super) const MII: &str = "mii";
/// Changes that are still collected, complete ones that are being applied, and those
/// that the last ones replace.
const NEW: &str = "gcx-save.new";
const LOG: &str = "gcx-save.log";
const OLD: &str = "gcx-save.old";
const INDEX: &str = "index";
/// Names of our own files on the host. The last one is from an earlier version.
const HELPERS: [&str; 4] = [NEW, LOG, OLD, "gcx-save.tmp"];
/// Rest without a change after which an unflushed quota counts as complete.
const REST: u64 = 2_000_000;
/// Microseconds from 1970 to 1980, the start of file times.
const EPOCH: u64 = 315_532_800_000_000;
/// Files are created for the owner and the group.
pub(super) const MODE: u32 = 0x660;

#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
struct Node {
    /// The path with the case it was created with.
    path: String,
    /// None for a directory.
    data: Option<Vec<u8>>,
    /// Space for the file, if it is more than its size.
    reserved: u64,
    mode: u32,
    /// Microseconds since 1980.
    created: u64,
    modified: u64,
}
impl Node {
    fn len(&self) -> u64 {
        self.data.as_ref().map_or(0, |d| d.len() as u64)
    }
    fn space(&self) -> u64 {
        self.len().max(self.reserved)
    }
    /// True if the host would store the same.
    fn same(&self, other: &Self) -> bool {
        self.path == other.path && self.modified == other.modified && self.data == other.data
    }
}

/// An entry before its first change since the last flush. None if there was none.
#[derive(Serialize, Deserialize)]
struct Before {
    node: Option<Node>,
    /// The host has other contents.
    #[serde(skip)]
    differs: bool,
}

/// What a directory or FSStat shows.
#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Debug)]
pub(super) struct Detail {
    pub dir: bool,
    pub size: u64,
    pub space: u64,
    pub quota: Option<u64>,
    pub mode: u32,
    pub created: u64,
    pub modified: u64,
}
impl From<Info> for Detail {
    /// A file of the title. It can only be read and has no time.
    fn from(info: Info) -> Self {
        Self {
            dir: info.dir,
            size: info.size,
            space: info.size,
            quota: None,
            mode: 0x444,
            created: 0,
            modified: 0,
        }
    }
}

/// One change of the host. The path has the names of the host.
#[derive(Serialize, Deserialize)]
struct Change {
    path: String,
    kind: Kind,
}
#[derive(Serialize, Deserialize)]
enum Kind {
    Directory,
    /// The number of the file with the new contents.
    File(u32),
    Gone,
}

#[derive(Default, Serialize, Deserialize)]
pub(super) struct Saves {
    /// By path in lower case, relative to the volume.
    nodes: BTreeMap<String, Node>,
    /// Bytes in each quota.
    used: BTreeMap<String, u64>,
    undo: BTreeMap<String, Before>,
    /// Quotas that the application has flushed.
    journaled: BTreeSet<String>,
    /// Sizes of the temporary directories.
    temporary: BTreeMap<u64, u64>,
    temporaries: u64,
    /// Microseconds since 1980 for new files.
    #[serde(skip)]
    pub time: u64,
    /// Quotas of the common directory and of each account.
    #[serde(skip)]
    limits: Option<[u64; 2]>,
    /// Paths that differ from the directory of the host.
    #[serde(skip)]
    changed: BTreeSet<String>,
    /// Names on the host by path in lower case. Hosts may distinguish the case.
    #[serde(skip)]
    names: BTreeMap<String, String>,
    #[serde(skip)]
    disk: Option<PathBuf>,
    /// Changes that are complete in LOG but not yet applied, with their paths.
    #[serde(skip)]
    log: Option<(BTreeSet<String>, Vec<Change>)>,
    /// Quotas that are complete but did not reach the host.
    #[serde(skip)]
    owed: BTreeSet<String>,
    /// Time of the last change of each quota since the start or the last state.
    #[serde(skip)]
    last: BTreeMap<String, u64>,
    /// Time of the last attempt to finish `log`.
    #[serde(skip)]
    retry: u64,
    #[serde(skip)]
    pub error: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Refused {
    Exists,
    Missing,
    NotEmpty,
    NotDirectory,
    Full,
}

fn key(path: &str) -> String {
    path.to_ascii_lowercase()
}
fn parent(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |p| p.0)
}
/// The quota of a path.
pub(super) fn root(path: &str) -> &str {
    path.split('/').next().unwrap_or_default()
}
/// True for paths in a temporary directory.
pub(super) fn volatile(path: &str) -> bool {
    path.get(..VOLATILE.len())
        .is_some_and(|p| p.eq_ignore_ascii_case(VOLATILE))
}
/// The path of a file of Mii Maker for a guest. The directories above it exist from then
/// on.
pub(super) fn mii_path(saves: &mut Saves, name: &str) -> Option<String> {
    let path = super::content::clean(&format!("{MII}/{name}"))?;
    if root(&path) != MII {
        return None;
    }
    for (i, _) in path.match_indices('/').skip(1) {
        match saves.make_dir(&path[..i]) {
            Ok(()) | Err(Refused::Exists) => {}
            Err(_) => return None,
        }
    }
    Some(format!("/vol/save/{path}"))
}
/// Name of a temporary directory in the volume.
pub(super) fn temporary(id: u64) -> String {
    format!("{VOLATILE}{id:08x}")
}
/// The common directory, those of the twelve accounts and the one for Miis.
fn permanent(root: &str) -> bool {
    root == "common"
        || root == MII
        || root
            .strip_prefix("8000000")
            .is_some_and(|n| matches!(n.as_bytes(), [b'1'..=b'9' | b'a'..=b'c']))
}

impl Saves {
    /// Sets the quotas of the common directory and of each account.
    pub fn limit(&mut self, limits: [Option<u64>; 2]) {
        self.limits = Some(limits.map(|l| l.unwrap_or(QUOTA).min(TOTAL)));
    }
    fn quota(&self, root: &str) -> u64 {
        if volatile(root) {
            let mut all = self.temporary.iter();
            return all
                .find(|(id, _)| temporary(**id) == root)
                .map_or(0, |(_, size)| *size);
        }
        if root == MII {
            return QUOTA;
        }
        let limits = self.limits.unwrap_or([QUOTA; 2]);
        limits[usize::from(root != "common")]
    }
    fn has_root(&self, root: &str) -> bool {
        if volatile(root) {
            self.temporary.keys().any(|id| temporary(*id) == root)
        } else {
            permanent(root)
        }
    }

    pub fn info(&self, path: &str) -> Option<Info> {
        self.detail(path).map(|d| Info {
            dir: d.dir,
            size: d.size,
        })
    }
    pub fn detail(&self, path: &str) -> Option<Detail> {
        let k = key(path);
        if let Some(node) = self.nodes.get(&k) {
            return Some(Detail {
                dir: node.data.is_none(),
                size: node.len(),
                space: node.space(),
                quota: None,
                mode: node.mode,
                created: node.created,
                modified: node.modified,
            });
        }
        // The volume and its quotas.
        (k.is_empty() || self.has_root(&k)).then(|| Detail {
            dir: true,
            size: 0,
            space: 0,
            quota: (!k.is_empty()).then(|| self.quota(&k)),
            mode: MODE,
            created: 0,
            modified: 0,
        })
    }
    fn is_dir(&self, path: &str) -> bool {
        self.info(path).is_some_and(|i| i.dir)
    }
    pub fn data(&self, path: &str) -> Option<&[u8]> {
        self.nodes.get(&key(path))?.data.as_deref()
    }
    /// Free space of the quota that holds this path.
    pub fn free(&self, path: &str) -> u64 {
        let root = key(root(path));
        let used = self.used.get(&root).copied().unwrap_or_default();
        self.quota(&root).saturating_sub(used)
    }
    pub fn list(&self, path: &str) -> Option<Vec<(String, Detail)>> {
        if !self.is_dir(path) {
            return None;
        }
        if path.is_empty() {
            let names = ["common", "80000001"].map(|n| (n.to_owned(), self.detail(n)));
            return names.into_iter().map(|(n, d)| Some((n, d?))).collect();
        }
        let front = key(path) + "/";
        let below = self.nodes.range(front.clone()..);
        Some(
            below
                .take_while(|(k, _)| k.starts_with(&front))
                .filter(|(k, _)| !k[front.len()..].contains('/'))
                .filter_map(|(k, n)| {
                    let name = n.path.rsplit('/').next()?.to_owned();
                    Some((name, self.detail(k)?))
                })
                .collect(),
        )
    }

    /// Number of entries in a quota.
    fn entries(&self, root: &str) -> usize {
        let front = format!("{root}/");
        let below = self.nodes.range(front.clone()..);
        below.take_while(|(k, _)| k.starts_with(&front)).count()
    }
    /// Has to come before each change of the entry `k`.
    fn touch(&mut self, k: &str) {
        if volatile(k) {
            return;
        }
        if !self.undo.contains_key(k) {
            let before = Before {
                node: self.nodes.get(k).cloned(),
                differs: self.changed.contains(k),
            };
            self.undo.insert(k.to_owned(), before);
        }
        let root = root(k);
        self.owed.remove(root);
        self.last.insert(root.to_owned(), self.time);
        if self.disk.is_some() && !self.changed.contains(k) {
            self.changed.insert(k.to_owned());
        }
    }
    /// Changes the space that a quota uses. False if it is full.
    fn book(&mut self, k: &str, old: u64, new: u64) -> bool {
        if new > old && new - old > self.free(k) {
            return false;
        }
        let used = self.used.entry(root(k).to_owned()).or_default();
        *used = *used - old + new;
        true
    }
    fn insert(&mut self, path: &str, data: Option<Vec<u8>>) -> Result<(), Refused> {
        match self.info(parent(path)) {
            Some(info) if info.dir => {}
            Some(_) => return Err(Refused::NotDirectory),
            None => return Err(Refused::Missing),
        }
        if !path.contains('/') {
            return Err(Refused::Missing);
        }
        if self.entries(&key(root(path))) >= FILES || path.len() > PATH || too_long(path) {
            return Err(Refused::Full);
        }
        let node = Node {
            path: path.to_owned(),
            data,
            reserved: 0,
            mode: MODE,
            created: self.time,
            modified: self.time,
        };
        self.touch(&key(path));
        self.nodes.insert(key(path), node);
        Ok(())
    }
    pub fn make_dir(&mut self, path: &str) -> Result<(), Refused> {
        if self.info(path).is_some() {
            return Err(Refused::Exists);
        }
        self.insert(path, None)
    }
    /// Creates an empty file, or empties the one that exists.
    pub fn create(&mut self, path: &str) -> Result<(), Refused> {
        if self.data(path).is_some() {
            self.truncate(path, 0)
        } else if self.info(path).is_some() {
            Err(Refused::Exists)
        } else {
            self.insert(path, Some(Vec::new()))
        }
    }
    fn change(
        &mut self,
        path: &str,
        size: impl FnOnce(&Node) -> [u64; 2],
    ) -> Result<&mut Node, Refused> {
        let k = key(path);
        let node = self.nodes.get(&k).filter(|n| n.data.is_some());
        let node = node.ok_or(Refused::Missing)?;
        let old = node.space();
        let [len, reserved] = size(node);
        if !self.book(&k, old, len.max(reserved)) {
            return Err(Refused::Full);
        }
        self.touch(&k);
        let node = self.nodes.get_mut(&k).ok_or(Refused::Missing)?;
        if let Some(data) = &mut node.data {
            data.resize(len as usize, 0);
        }
        node.reserved = reserved;
        node.modified = self.time;
        Ok(node)
    }
    /// Sets the size of a file and gives back the space that was reserved for it.
    pub fn truncate(&mut self, path: &str, len: u64) -> Result<(), Refused> {
        self.change(path, |_| [len, 0]).map(|_| ())
    }
    /// Reserves space behind that of the file. Its size stays the same.
    pub fn reserve(&mut self, path: &str, more: u64) -> Result<(), Refused> {
        self.change(path, |n| [n.len(), n.space().saturating_add(more)])
            .map(|_| ())
    }
    /// Space for new bytes. The file grows as needed.
    pub fn range(&mut self, path: &str, at: u64, len: usize) -> Result<&mut [u8], Refused> {
        let end = at.checked_add(len as u64).ok_or(Refused::Full)?;
        let node = self.change(path, |n| [n.len().max(end), n.reserved])?;
        let data = node.data.as_mut().ok_or(Refused::Missing)?;
        Ok(&mut data[at as usize..end as usize])
    }
    pub fn set_mode(&mut self, path: &str, mode: u32, mask: u32) -> bool {
        let k = key(path);
        if !self.nodes.contains_key(&k) {
            return self.has_root(&k);
        }
        self.touch(&k);
        if let Some(node) = self.nodes.get_mut(&k) {
            node.mode = node.mode & !mask | mode & mask;
        }
        true
    }
    pub fn remove(&mut self, path: &str) -> Result<(), Refused> {
        let k = key(path);
        let Some(node) = self.nodes.get(&k) else {
            // A quota itself stays.
            let root = self.info(path).is_some();
            return Err(if root {
                Refused::NotEmpty
            } else {
                Refused::Missing
            });
        };
        let space = node.space();
        if node.data.is_none() && self.list(path).is_some_and(|l| !l.is_empty()) {
            return Err(Refused::NotEmpty);
        }
        self.book(&k, space, 0);
        self.touch(&k);
        self.nodes.remove(&k);
        Ok(())
    }
    /// Moves a file or a directory with all it holds.
    pub fn rename(&mut self, from: &str, to: &str) -> Result<(), Refused> {
        let (old, new) = (key(from), key(to));
        if !self.nodes.contains_key(&old) || !self.is_dir(parent(to)) || !new.contains('/') {
            return Err(Refused::Missing);
        }
        if (self.info(to).is_some() && old != new) || new.starts_with(&format!("{old}/")) {
            return Err(Refused::Exists);
        }
        let front = format!("{old}/");
        let moved: Vec<_> = self
            .nodes
            .keys()
            .filter(|k| **k == old || k.starts_with(&front))
            .cloned()
            .collect();
        if moved.iter().any(|k| k.len() - old.len() + to.len() > PATH) || too_long(to) {
            return Err(Refused::Full);
        }
        let space: u64 = moved.iter().map(|k| self.nodes[k].space()).sum();
        if root(&old) != root(&new) {
            if self.entries(root(&new)) + moved.len() > FILES || !self.book(&new, 0, space) {
                return Err(Refused::Full);
            }
            self.book(&old, space, 0);
        }
        for k in moved {
            self.touch(&k);
            let Some(mut node) = self.nodes.remove(&k) else {
                continue;
            };
            node.path = format!("{to}{}", &node.path[from.len()..]);
            let k = key(&node.path);
            self.touch(&k);
            self.nodes.insert(k, node);
        }
        Ok(())
    }

    /// Makes a temporary directory of this size. None if there are too many.
    pub fn add_temporary(&mut self, size: u64) -> Option<u64> {
        if self.temporary.len() >= TEMPORARIES {
            return None;
        }
        self.temporaries += 1;
        self.temporary.insert(self.temporaries, size.min(TOTAL));
        Some(self.temporaries)
    }
    pub fn has_temporary(&self, id: u64) -> bool {
        self.temporary.contains_key(&id)
    }
    /// Removes a temporary directory with its contents.
    pub fn drop_temporary(&mut self, id: u64) -> bool {
        let root = temporary(id);
        self.nodes.retain(|k, _| self::root(k) != root);
        self.used.remove(&root);
        self.temporary.remove(&id).is_some()
    }

    /// The contents of a quota are complete, or those of all without a name.
    pub fn flush_quota(&mut self, quota: Option<&str>) {
        let roots: BTreeSet<_> = match quota {
            Some(quota) => [key(quota)].into(),
            // What a restored state changed is complete as well.
            None => {
                let all = self.undo.keys().chain(&self.changed);
                all.map(|k| root(k).to_owned()).collect()
            }
        };
        let roots: BTreeSet<_> = roots.into_iter().filter(|r| !volatile(r)).collect();
        self.undo.retain(|k, _| !roots.contains(root(k)));
        self.journaled.extend(roots.iter().cloned());
        self.commit(&roots);
    }
    /// Returns to the contents of the last flush.
    pub fn roll_back(&mut self, quota: &str) {
        let quota = key(quota);
        let (back, stay) = std::mem::take(&mut self.undo)
            .into_iter()
            .partition(|(k, _)| root(k) == quota);
        self.undo = stay;
        for (k, before) in BTreeMap::from(back) {
            let equal = match (&before.node, self.nodes.get(&k)) {
                (Some(a), Some(b)) => a.same(b),
                (None, None) => true,
                _ => false,
            };
            if !before.differs {
                self.changed.remove(&k);
            } else if !equal && self.disk.is_some() {
                self.changed.insert(k.clone());
            }
            match before.node {
                Some(node) => self.nodes.insert(k, node),
                None => self.nodes.remove(&k),
            };
        }
        let nodes = self.nodes.iter().filter(|(k, _)| root(k) == quota);
        let used = nodes.map(|(_, n)| n.space()).sum();
        self.used.insert(quota.clone(), used);
        // A restored state alone does not replace what the host has.
        if self.last.contains_key(&quota) {
            self.commit(&[quota].into());
        }
    }
    /// True if something may have yet to reach the host.
    pub fn waiting(&self) -> bool {
        self.log.is_some() || !self.last.is_empty() && !self.changed.is_empty()
    }
    /// Gives complete quotas that were never flushed to the host. `busy` are those with a
    /// half-written file. Call it from time to time.
    pub fn settle(&mut self, busy: &BTreeSet<String>) {
        let time = self.time;
        self.store(busy, |t| time.saturating_sub(*t) >= REST);
    }
    /// The same at the end, without the rest.
    pub fn finish(&mut self, busy: &BTreeSet<String>) {
        self.store(busy, |_| true);
    }
    fn store(&mut self, busy: &BTreeSet<String>, rest: impl Fn(&u64) -> bool) {
        let ready = |root: &String| {
            let quiet = self.last.get(root).is_some_and(&rest);
            quiet && !busy.contains(root)
        };
        let roots: BTreeSet<_> = self.changed.iter().map(|k| root(k).to_owned()).collect();
        let roots: BTreeSet<_> = roots
            .into_iter()
            .filter(|r| (self.owed.contains(r) || !self.journaled.contains(r)) && ready(r))
            .collect();
        let late = self.log.is_some() && rest(&self.retry);
        if !roots.is_empty() || late {
            // The next try has to wait as well.
            self.retry = self.time;
            for t in self.last.values_mut() {
                *t = (*t).max(self.time);
            }
            self.commit(&roots);
        }
    }

    /// Takes the contents of a directory of the host and uses it from now on.
    pub fn load(&mut self, dir: &Path) -> Result<(), String> {
        let failed = |e: Error| format!("Cannot read the Wii U save folder: {e}");
        let disk = std::path::absolute(dir).map_err(failed)?;
        recover(&disk).map_err(|e| format!("Cannot finish the last Wii U save: {e}"))?;
        let mut new = Self {
            disk: Some(disk),
            limits: self.limits,
            time: self.time,
            ..Self::default()
        };
        // Only a folder that does not exist counts as empty. Others may hold saves.
        match dir.read_dir() {
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(failed(e)),
            Ok(list) => new.load_dir(list, "").map_err(failed)?,
        }
        *self = new;
        Ok(())
    }
    fn load_dir(&mut self, list: std::fs::ReadDir, front: &str) -> std::io::Result<()> {
        let too_large = || Error::other("it exceeds the size of a save volume");
        let mut list = list.collect::<Result<Vec<_>, _>>()?;
        list.sort_unstable_by_key(|e| e.file_name());
        for entry in list {
            let kind = entry.file_type()?;
            let host = entry.file_name();
            let Some((host, name)) = host.to_str().and_then(|h| Some((h, guest_name(h)?))) else {
                continue;
            };
            // Links could lead out of the folder. What is outside the quotas does not
            // belong to the volume.
            if !(kind.is_dir() || kind.is_file() && !front.is_empty()) {
                continue;
            }
            let path = format!("{front}{name}");
            let k = key(&path);
            if front.is_empty() && !permanent(&k) {
                continue;
            }
            // The host may have names that only differ in case.
            if self.names.contains_key(&k) {
                continue;
            }
            self.names.insert(k.clone(), host.to_owned());
            // The quotas exist without an entry.
            if !front.is_empty() {
                let own = root(&k);
                if self.entries(own) >= FILES || path.len() > PATH {
                    return Err(too_large());
                }
                let mut node = Node {
                    path: path.clone(),
                    data: None,
                    reserved: 0,
                    mode: MODE,
                    created: 0,
                    modified: 0,
                };
                if !kind.is_dir() {
                    let info = entry.metadata()?;
                    let used = self.used.get(own).copied().unwrap_or_default();
                    if info.len() > TOTAL.saturating_sub(used) {
                        return Err(too_large());
                    }
                    let time = info.modified()?.duration_since(UNIX_EPOCH);
                    node.modified = time
                        .map_or(0, |t| t.as_micros() as u64)
                        .saturating_sub(EPOCH);
                    node.created = node.modified;
                    let data = std::fs::read(entry.path())?;
                    // Saves that are larger than the quota can be read but not grow.
                    *self.used.entry(own.to_owned()).or_default() += data.len() as u64;
                    node.data = Some(data);
                }
                self.nodes.insert(k, node);
            }
            if kind.is_dir() {
                self.load_dir(entry.path().read_dir()?, &format!("{path}/"))?;
            }
        }
        Ok(())
    }

    /// Keeps the directory of the host for the contents of a restored state. Differences
    /// go there with the next change of the application.
    pub fn resume(&mut self, before: &mut Self) {
        self.disk = before.disk.take();
        self.limits = before.limits;
        self.time = before.time;
        self.names = std::mem::take(&mut before.names);
        self.changed = std::mem::take(&mut before.changed);
        self.log = before.log.take();
        self.error = before.error.take();
        self.last.clear();
        self.retry = 0;
        self.owed.clear();
        for (k, node) in &self.nodes {
            if !volatile(k) && !before.nodes.get(k).is_some_and(|n| n.same(node)) {
                self.changed.insert(k.clone());
            }
        }
        for k in before.nodes.keys() {
            if !volatile(k) && !self.nodes.contains_key(k) {
                self.changed.insert(k.clone());
            }
        }
        for before in self.undo.values_mut() {
            before.differs = true;
        }
    }

    /// True if a state from outside is what the calls of this file could have made. No
    /// path may lead to the folder of the host itself.
    pub fn valid(&self) -> bool {
        let mut used = BTreeMap::<&str, u64>::new();
        let mut entries = BTreeMap::<&str, usize>::new();
        for (k, node) in &self.nodes {
            let sum = used.entry(root(k)).or_default();
            *sum = sum.saturating_add(node.space());
            *entries.entry(root(k)).or_default() += 1;
        }
        let temporary = |(id, size): (&u64, &u64)| *id <= self.temporaries && *size <= TOTAL;
        let clean = |k: &str, path: &str| {
            k == key(path)
                && k.len() <= PATH
                && super::content::clean(path).as_deref() == Some(path)
                && k.contains('/')
        };
        used.iter()
            .all(|(k, sum)| self.used.get(*k).copied().unwrap_or_default() == *sum)
            && self
                .used
                .iter()
                .all(|(k, u)| used.contains_key(&**k) || *u == 0)
            && entries.values().all(|n| *n <= FILES)
            && self.temporaries < u64::MAX
            && self.temporary.len() <= TEMPORARIES
            && self.temporary.iter().all(temporary)
            && self
                .nodes
                .iter()
                .all(|(k, n)| clean(k, &n.path) && self.is_dir(parent(k)))
            && self.undo.iter().all(|(k, b)| match &b.node {
                Some(node) => clean(k, &node.path) && permanent(root(k)),
                None => clean(k, k) && permanent(root(k)),
            })
    }

    /// Path on the host for a path in lower case.
    fn relative(&self, k: &str) -> String {
        let mut path = String::new();
        for i in k.match_indices('/').map(|(i, _)| i).chain([k.len()]) {
            let k = &k[..i];
            if !path.is_empty() {
                path.push('/');
            }
            match self.names.get(k) {
                Some(name) => path.push_str(name),
                None => {
                    let own = self.nodes.get(k).map_or(k, |n| &n.path);
                    path.push_str(&host_name(own.rsplit('/').next().unwrap_or_default()));
                }
            }
        }
        path
    }
    /// Writes all changes of these quotas to the host. A failure is kept in `error` and
    /// tried again the next time.
    fn commit(&mut self, roots: &BTreeSet<String>) {
        let Some(disk) = self.disk.clone() else {
            return;
        };
        self.error = None;
        self.apply(&disk);
        // A new list takes the place of one that is not finished, so it has to have the
        // same contents for its paths or later complete ones.
        let mut old = self.log.iter().flat_map(|(keys, _)| keys);
        if !old.all(|k| roots.contains(root(k)) || !self.changed.contains(k)) {
            let late = self.changed.iter().map(|k| root(k));
            let late: Vec<_> = late.filter(|r| roots.contains(*r)).collect();
            self.owed.extend(late.into_iter().map(str::to_owned));
            return;
        }
        let mut keys: BTreeSet<_> = self.changed.iter().cloned().collect();
        keys.retain(|k| roots.contains(root(k)));
        if keys.is_empty() {
            return;
        }
        if let Some((old, _)) = &self.log {
            keys.extend(old.iter().cloned());
        }
        match self.stage(&disk, &keys) {
            Ok(changes) => {
                self.owed.retain(|r| !roots.contains(r));
                self.changed.retain(|k| !keys.contains(k));
                // The host no longer has what the quota was at its last flush.
                for k in &keys {
                    if let Some(before) = self.undo.get_mut(k) {
                        before.differs = true;
                    }
                }
                self.log = Some((keys, changes));
                self.error = None;
                self.apply(&disk);
            }
            Err(e) => {
                let _ = discard(&disk.join(NEW));
                self.owed.extend(roots.iter().cloned());
                self.fail(e);
            }
        }
    }
    fn fail(&mut self, e: Error) {
        self.error = Some(format!("Cannot write the Wii U save folder: {e}"));
    }
    /// Collects the changes in a directory and makes it valid as the last step.
    fn stage(&self, disk: &Path, keys: &BTreeSet<String>) -> std::io::Result<Vec<Change>> {
        std::fs::create_dir_all(disk)?;
        let [new, log, old] = [NEW, LOG, OLD].map(|n| disk.join(n));
        discard(&new)?;
        std::fs::create_dir(&new)?;
        let mut changes = Vec::new();
        for k in keys {
            let path = self.relative(k);
            let kind = match self.nodes.get(k) {
                Some(node) => match &node.data {
                    Some(data) => {
                        let number = changes.len() as u32;
                        let time = Duration::from_micros(node.modified.saturating_add(EPOCH));
                        write(&new.join(number.to_string()), data, Some(time))?;
                        Kind::File(number)
                    }
                    None => Kind::Directory,
                },
                // What never reached the host is not there.
                None if self.names.contains_key(k)
                    || self.log.as_ref().is_some_and(|(old, _)| old.contains(k)) =>
                {
                    Kind::Gone
                }
                None => continue,
            };
            changes.push(Change { path, kind });
        }
        let mut index = bincode::serialize(&changes).map_err(Error::other)?;
        index.extend(crc32fast::hash(&index).to_le_bytes());
        write(&new.join(INDEX), &index, None)?;
        settle_names(&new);
        // The list before this one stays whole until the new one has its name.
        discard(&old)?;
        let replaces = log.symlink_metadata().is_ok();
        if replaces {
            std::fs::rename(&log, &old)?;
        }
        if let Err(e) = std::fs::rename(&new, &log) {
            if replaces {
                // `apply` tries this again.
                let _ = std::fs::rename(&old, &log);
            }
            return Err(e);
        }
        settle_names(disk);
        Ok(changes)
    }
    /// Finishes the changes that are complete.
    fn apply(&mut self, disk: &Path) {
        let Some((_, changes)) = &self.log else {
            return;
        };
        if let Err(e) = apply(disk, changes) {
            return self.fail(e);
        }
        let (_, changes) = self.log.take().unwrap_or_default();
        for change in changes {
            let Some(k) = guest_path(&change.path) else {
                continue;
            };
            let name = change.path.rsplit('/').next().unwrap_or_default();
            match change.kind {
                Kind::Gone => self.names.remove(&k),
                _ => self.names.insert(k, name.to_owned()),
            };
        }
    }
}

/// The path in lower case in the volume for a path on the host.
fn guest_path(path: &str) -> Option<String> {
    let part = |p: &str| guest_name(p).filter(|n| !n.is_empty());
    let parts: Option<Vec<_>> = path.split('/').map(part).collect();
    Some(key(&parts?.join("/")))
}
/// Reads a list of changes. None if it is not complete.
fn read_index(dir: &Path) -> Option<Vec<Change>> {
    let index = std::fs::read(dir.join(INDEX)).ok()?;
    let (body, check) = index.split_at_checked(index.len().checked_sub(4)?)?;
    if crc32fast::hash(body).to_le_bytes() != check {
        return None;
    }
    let changes: Vec<Change> = bincode::deserialize(body).ok()?;
    let fits =
        |c: &Change| guest_path(&c.path).is_some_and(|k| permanent(root(&k)) && k.contains('/'));
    changes.iter().all(fits).then_some(changes)
}
/// Finishes the changes of the last session, or drops those that are not complete.
fn recover(disk: &Path) -> std::io::Result<()> {
    let all = [NEW, LOG, OLD].map(|n| disk.join(n));
    let complete = |dir: &&PathBuf| real(dir) && read_index(dir).is_some();
    let latest = all.iter().find(complete);
    let log = &all[1];
    for dir in all.iter().filter(|d| Some(*d) != latest) {
        // A later list covers the others.
        discard(dir)?;
    }
    let Some(latest) = latest else {
        return Ok(());
    };
    if latest != log {
        std::fs::rename(latest, log)?;
    }
    apply(disk, &read_index(log).unwrap_or_default())
}
/// True for a directory that is no link.
fn real(dir: &Path) -> bool {
    dir.symlink_metadata().is_ok_and(|m| m.is_dir())
}
/// Applies complete changes. It can be repeated after an interruption.
fn apply(disk: &Path, changes: &[Change]) -> std::io::Result<()> {
    let [new, log, old] = [NEW, LOG, OLD].map(|n| disk.join(n));
    if !log.join(INDEX).exists() {
        if !old.join(INDEX).exists() {
            // Everything arrived, only the rest of the directory is left.
            return discard(&log);
        }
        discard(&log)?;
        std::fs::rename(&old, &log)?;
    }
    let mut result = Ok(());
    let mut keep = |r: std::io::Result<()>| {
        if r.is_err() && result.is_ok() {
            result = r;
        }
    };
    // Directories arrive before their contents. A file that takes the place of a directory
    // has to wait until that is empty.
    let mut waiting = Vec::new();
    let mut dirs = BTreeSet::new();
    for change in changes {
        let path = match locate(disk, &change.path) {
            Ok(path) => path,
            Err(e) => {
                keep(Err(e));
                continue;
            }
        };
        dirs.extend(path.parent().map(Path::to_owned));
        match change.kind {
            Kind::Directory => keep(make_dir(&path)),
            Kind::File(number) => {
                let staged = log.join(number.to_string());
                // Without its contents it arrived before.
                if !staged.exists() {
                } else if path.is_dir() {
                    waiting.push((staged, path));
                } else {
                    keep(place(&staged, &path));
                }
            }
            Kind::Gone => {}
        }
    }
    // Without the new files the old ones may be the only copy in their place.
    result?;
    for change in changes.iter().rev() {
        if matches!(change.kind, Kind::Gone) {
            erase(&locate(disk, &change.path)?)?;
        }
    }
    for (staged, path) in waiting {
        std::fs::remove_dir(&path)?;
        place(&staged, &path)?;
    }
    dirs.iter().for_each(|d| settle_names(d));
    // This list goes last. Another one would count without it.
    discard(&new)?;
    discard(&old)?;
    discard(&log)
}
/// Where a path of the host is. Links on the way could lead out of the folder and are
/// refused.
fn locate(disk: &Path, relative: &str) -> std::io::Result<PathBuf> {
    let mut path = disk.to_owned();
    for part in relative.split('/') {
        path.push(part);
        if path.symlink_metadata().is_ok_and(|m| m.is_symlink()) {
            return Err(Error::other("a link is in the folder"));
        }
    }
    Ok(path)
}
fn make_dir(path: &Path) -> std::io::Result<()> {
    if path.symlink_metadata().is_ok_and(|m| !m.is_dir()) {
        std::fs::remove_file(path)?;
    }
    std::fs::create_dir_all(path)
}
fn place(staged: &Path, path: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(path.parent().unwrap_or(path))?;
    std::fs::rename(staged, path)
}
/// The new contents have to be on the drive before the next step.
fn write(path: &Path, data: &[u8], time: Option<Duration>) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = std::fs::File::create_new(path)?;
    file.write_all(data)?;
    if let Some(time) = time.and_then(|t| UNIX_EPOCH.checked_add(t)) {
        // Not all hosts keep times.
        let _ = file.set_modified(time);
    }
    file.sync_all()
}
/// Puts the names of a directory on the drive where the host does not do so by itself.
fn settle_names(dir: &Path) {
    #[cfg(unix)]
    let _ = std::fs::File::open(dir).and_then(|d| d.sync_all());
    #[cfg(not(unix))]
    let _ = dir;
}
fn erase(path: &Path) -> std::io::Result<()> {
    let result = match path.symlink_metadata() {
        Ok(m) if m.is_dir() => match std::fs::remove_dir(path) {
            // It has something that does not belong to the volume.
            Err(e) if e.kind() == ErrorKind::DirectoryNotEmpty => Ok(()),
            other => other,
        },
        Ok(_) => std::fs::remove_file(path),
        Err(e) => Err(e),
    };
    missing_is_fine(result)
}
/// Removes a list of changes with its contents. A list without some of its contents would
/// look as if they had arrived, so the index has to go first.
fn discard(dir: &Path) -> std::io::Result<()> {
    if real(dir) {
        missing_is_fine(std::fs::remove_file(dir.join(INDEX)))?;
    }
    clear(dir)
}
/// Removes one of our own directories. A link with its name is not followed.
fn clear(path: &Path) -> std::io::Result<()> {
    let result = match path.symlink_metadata() {
        Ok(m) if m.is_symlink() => {
            std::fs::remove_dir(path).or_else(|_| std::fs::remove_file(path))
        }
        Ok(m) if m.is_dir() => std::fs::remove_dir_all(path),
        Ok(_) => std::fs::remove_file(path),
        Err(e) => Err(e),
    };
    missing_is_fine(result)
}
fn missing_is_fine(result: std::io::Result<()>) -> std::io::Result<()> {
    match result {
        Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => Ok(()),
        other => other,
    }
}

/// A name every host can store. Other characters become `%` and two digits, also those
/// that would make two names of the volume one on a host: letters outside ASCII that have
/// a lower case and `~` of short names.
fn host_name(name: &str) -> String {
    use std::fmt::Write;
    let stem = key(name.split('.').next().unwrap_or_default().trim_end());
    let device = ["con", "prn", "aux", "nul", "conin$", "conout$"].contains(&stem.as_str())
        || ["com", "lpt"].iter().any(|p| {
            stem.strip_prefix(p)
                .is_some_and(|rest| rest.chars().count() == 1)
        });
    let reserved = device || helper(name);
    let mut out = String::new();
    for (i, c) in name.char_indices() {
        let last = i + c.len_utf8() == name.len();
        let special = "%<>\"|?*\\:~".contains(c)
            || c.is_control()
            || (last && ". ".contains(c))
            || (!c.is_ascii() && !c.to_lowercase().eq([c]));
        if special || (i == 0 && reserved) {
            for b in c.encode_utf8(&mut [0; 4]).bytes() {
                let _ = write!(out, "%{b:02x}");
            }
        } else {
            out.push(c);
        }
    }
    out
}
/// The time of a file of the host in microseconds since 1980.
pub(super) fn file_time(time: std::time::SystemTime) -> u64 {
    let time = time.duration_since(UNIX_EPOCH).unwrap_or_default();
    (time.as_micros() as u64).saturating_sub(EPOCH)
}
/// True if no host could store the last name of a path.
fn too_long(path: &str) -> bool {
    host_name(path.rsplit('/').next().unwrap_or_default()).len() > NAME
}
/// The reverse of `host_name`. None for a name the volume cannot have.
fn guest_name(name: &str) -> Option<String> {
    if helper(name) {
        return None;
    }
    let mut out = Vec::new();
    let mut rest = name.bytes();
    while let Some(b) = rest.next() {
        if b == b'%' {
            let digits = [rest.next()?, rest.next()?];
            out.push(u8::from_str_radix(std::str::from_utf8(&digits).ok()?, 16).ok()?);
        } else {
            out.push(b);
        }
    }
    let name = String::from_utf8(out).ok()?;
    (!name.contains('/') && super::content::clean(&name).as_ref() == Some(&name)).then_some(name)
}

/// True for the names of our own files on the host.
fn helper(name: &str) -> bool {
    HELPERS.iter().any(|h| name.eq_ignore_ascii_case(h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_survive_the_host() {
        for name in [
            "a.bin",
            "CON",
            "nul.txt",
            "com1",
            "a?b*",
            "end.",
            "100%",
            "x y",
            "\u{e9}t\u{e9}",
            "\u{c9}T\u{c9}",
            "conin$",
            "Com\u{b9}.x",
            "LONGFI~1.TXT",
            NEW,
            LOG,
            "GCX-Save.tmp",
        ] {
            let host = host_name(name);
            assert_eq!(guest_name(&host).as_deref(), Some(name), "{host}");
            assert!(!host.contains(['?', '*', '~']) && !host.ends_with('.'));
            assert!(!["con", "conin$", NEW, LOG].contains(&&*host.to_ascii_lowercase()));
        }
        // Hosts do not distinguish these names.
        assert_ne!(host_name("\u{c9}").to_lowercase(), host_name("\u{e9}"));
        assert_eq!(guest_name("%2e%2e"), None);
        assert_eq!(guest_name("a%2fb"), None);
        assert_eq!(guest_name("%zz"), None);
    }

    struct Temp(PathBuf);
    impl Temp {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("gcxu-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir(&dir).unwrap();
            Self(dir)
        }
        /// All files and directories below.
        fn list(&self) -> Vec<String> {
            fn walk(dir: &Path, front: &str, out: &mut Vec<String>) {
                for e in dir.read_dir().unwrap().flatten() {
                    let name = format!("{front}{}", e.file_name().to_str().unwrap());
                    if e.file_type().unwrap().is_dir() {
                        walk(&e.path(), &format!("{name}/"), out);
                    }
                    out.push(name);
                }
            }
            let mut out = Vec::new();
            walk(&self.0, "", &mut out);
            out.sort();
            out
        }
        fn read(&self, name: &str) -> Option<Vec<u8>> {
            std::fs::read(self.0.join(name)).ok()
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn put(s: &mut Saves, path: &str, data: &[u8]) {
        assert_eq!(s.create(path), Ok(()), "{path}");
        s.range(path, 0, data.len()).unwrap().copy_from_slice(data);
    }
    fn opened(dir: &Path) -> Saves {
        let mut s = Saves::default();
        s.load(dir).unwrap();
        s
    }
    fn flush(s: &mut Saves) {
        s.flush_quota(None);
    }

    #[test]
    fn temporary_files_stay_off_the_host() {
        let dir = Temp::new("temp");
        let mut s = opened(&dir.0);
        assert_eq!(s.make_dir("temp00000001/a"), Err(Refused::Missing));
        let [a, b] = [100, 10].map(|size| s.add_temporary(size).unwrap());
        let [first, second] = [a, b].map(|id| format!("{}/x", temporary(id)));
        put(&mut s, &first, &[1; 100]);
        assert_eq!(s.free(&first), 0);
        assert_eq!(s.range(&second, 0, 1).err(), Some(Refused::Missing));
        assert_eq!(s.create(&second), Ok(()));
        assert_eq!(s.range(&second, 0, 11).err(), Some(Refused::Full));
        put(&mut s, "common/a.bin", b"1");
        flush(&mut s);
        assert_eq!(s.error, None);
        assert_eq!(dir.list(), ["common", "common/a.bin"]);
        assert!(s.valid() && s.drop_temporary(a) && !s.drop_temporary(a));
        assert!(s.valid() && s.data(&first).is_none() && s.data(&second).is_some());
        std::fs::create_dir(dir.0.join("temp00000001")).unwrap();
        std::fs::write(dir.0.join(&first), b"x").unwrap();
        let again = opened(&dir.0);
        assert!(again.data(&first).is_none() && again.data("common/a.bin").is_some());
    }

    #[test]
    fn a_tree_of_files_goes_to_the_host_and_back() {
        let dir = Temp::new("tree");
        let mut s = opened(&dir.0.join("save"));
        assert_eq!(s.make_dir("common/A"), Ok(()));
        s.time = 1_120_000_000_000_000;
        assert_eq!(s.create("common/a/One.bin"), Ok(()));
        assert_eq!(s.create("common/b/x"), Err(Refused::Missing));
        assert_eq!(s.create("common/a/one.bin/x"), Err(Refused::NotDirectory));
        assert_eq!(s.create("other/x"), Err(Refused::Missing));
        let part = s.range("common/A/one.BIN", 2, 3).unwrap();
        part.copy_from_slice(b"abc");
        assert!(dir.list().is_empty());
        flush(&mut s);
        assert_eq!(s.error, None);
        assert_eq!(dir.read("save/common/A/One.bin").unwrap(), b"\0\0abc");

        // An older state with other contents replaces them with its next flush.
        let mut old = Saves::default();
        assert_eq!(old.make_dir("common/A"), Ok(()));
        assert_eq!(old.create("common/A/Two"), Ok(()));
        old.resume(&mut s);
        old.finish(&BTreeSet::new());
        assert!(dir.read("save/common/A/One.bin").is_some());
        flush(&mut old);
        assert!(dir.read("save/common/A/One.bin").is_none());
        assert!(dir.read("save/common/A/Two").is_some());
        assert_eq!(old.remove("common/A"), Err(Refused::NotEmpty));
        assert_eq!(old.remove("common"), Err(Refused::NotEmpty));
        assert_eq!(old.rename("common/A", "common/B"), Ok(()));
        put(&mut old, "common/b/two", b"time");
        flush(&mut old);
        let list = ["save", "save/common", "save/common/B", "save/common/B/Two"];
        assert_eq!(dir.list(), list);

        let again = opened(&dir.0.join("save"));
        assert!(again.valid());
        assert_eq!(again.data("common/b/two"), Some(&b"time"[..]));
        let time = again.detail("common/b/two").unwrap().modified;
        assert_eq!(time, 1_120_000_000_000_000);
    }

    #[test]
    fn quotas_are_separate_and_count_reserved_space() {
        let mut s = Saves::default();
        s.limit([Some(100), None]);
        assert_eq!(s.free("80000001/a"), QUOTA);
        put(&mut s, "common/a", &[1; 60]);
        assert_eq!(s.free("common"), 40);
        assert_eq!(s.reserve("common/a", 41), Err(Refused::Full));
        assert_eq!(s.reserve("common/a", 30), Ok(()));
        let detail = s.detail("common/a").unwrap();
        assert_eq!((detail.size, detail.space, s.free("common")), (60, 90, 10));
        // The reserved space is used first.
        assert!(s.range("common/a", 60, 40).is_ok() && s.free("common") == 0);
        assert_eq!(s.range("common/a", 100, 1).err(), Some(Refused::Full));
        put(&mut s, "80000001/b", &[2; 101]);
        assert_eq!(s.rename("80000001/b", "common/b"), Err(Refused::Full));
        assert_eq!(s.truncate("common/a", 5), Ok(()));
        assert_eq!(s.free("common"), 95);
        assert_eq!(s.rename("common/a", "80000001/a"), Ok(()));
        assert_eq!(s.free("common"), 100);
        assert_eq!(s.detail("common").unwrap().quota, Some(100));
        assert!(s.valid());

        // A folder that is larger than the quota can be used but does not grow.
        let dir = Temp::new("quota");
        std::fs::create_dir(dir.0.join("common")).unwrap();
        std::fs::write(dir.0.join("common/large"), [3; 150]).unwrap();
        s.load(&dir.0).unwrap();
        assert!(s.valid() && s.free("common") == 0);
        assert!(s.range("common/large", 0, 150).is_ok());
        assert_eq!(s.range("common/large", 0, 151).err(), Some(Refused::Full));
    }

    #[test]
    fn a_rollback_returns_to_the_last_flush() {
        let dir = Temp::new("rollback");
        let mut s = opened(&dir.0);
        put(&mut s, "common/a", b"first");
        put(&mut s, "80000001/z", b"other");
        assert_eq!(s.make_dir("common/d"), Ok(()));
        put(&mut s, "common/d/x", b"deep");
        flush(&mut s);
        let before = dir.list();
        s.reserve("common/a", 7).unwrap();
        put(&mut s, "common/a", b"second");
        put(&mut s, "common/new", b"n");
        put(&mut s, "80000001/z", b"stays");
        assert_eq!(s.rename("common/d", "common/e"), Ok(()));
        // Nothing of this is on the host, not even at the end of the session.
        s.finish(&BTreeSet::new());
        assert_eq!(
            (dir.list(), dir.read("common/a").unwrap()),
            (before.clone(), b"first".into())
        );
        s.roll_back("Common");
        assert!(s.valid());
        assert_eq!(s.data("common/a"), Some(&b"first"[..]));
        assert_eq!(s.data("common/d/x"), Some(&b"deep"[..]));
        assert!(s.info("common/new").is_none() && s.info("common/e").is_none());
        assert_eq!(s.free("common"), QUOTA - 9);
        assert_eq!(s.data("80000001/z"), Some(&b"stays"[..]));
        assert!(s.changed.iter().all(|k| k.starts_with("8")));
        assert_eq!(
            (dir.list(), dir.read("common/a").unwrap()),
            (before, b"first".into())
        );
        flush(&mut s);
        assert_eq!(dir.read("80000001/z").unwrap(), b"stays");
    }

    #[test]
    fn unflushed_quotas_are_stored_after_a_rest() {
        let dir = Temp::new("rest");
        let mut s = opened(&dir.0);
        s.time = 1000;
        put(&mut s, "common/a", b"1");
        s.time += REST - 1;
        s.settle(&BTreeSet::new());
        s.time += 1;
        s.settle(&["common".to_owned()].into());
        assert!(dir.list().is_empty());
        s.settle(&BTreeSet::new());
        assert_eq!(dir.read("common/a").unwrap(), b"1");
        // The rollback of what the host already has.
        s.roll_back("common");
        assert!(s.data("common/a").is_none());
        assert_eq!((dir.list(), s.error), (vec!["common".to_owned()], None));
    }

    #[test]
    fn an_interrupted_save_is_finished_or_dropped() {
        let dir = Temp::new("interrupted");
        let mut s = opened(&dir.0);
        put(&mut s, "common/a", b"old a");
        put(&mut s, "common/b", b"old b");
        flush(&mut s);
        let old = dir.list();
        let folder = dir.0.clone();
        let keys = |names: &[&str]| names.iter().map(|n| format!("common/{n}")).collect();

        // The list of changes is damaged or missing: nothing of it counts.
        put(&mut s, "common/a", b"new a");
        put(&mut s, "common/c", b"new c");
        s.remove("common/b").unwrap();
        s.names.insert("common/b".into(), "b".into());
        let changes = s.stage(&folder, &keys(&["a", "b", "c"])).unwrap();
        assert_eq!(changes.len(), 3);
        let index = folder.join(LOG).join(INDEX);
        let good = std::fs::read(&index).unwrap();
        for cut in [0, 3, good.len() / 2, good.len() - 1] {
            std::fs::write(&index, &good[..cut]).unwrap();
            std::fs::rename(folder.join(LOG), folder.join(NEW)).unwrap();
            std::fs::create_dir(folder.join(LOG)).unwrap();
            let again = opened(&folder);
            assert_eq!(again.data("common/a"), Some(&b"old a"[..]));
            assert_eq!(dir.list(), old);
            s.stage(&folder, &keys(&["a", "b", "c"])).unwrap();
        }
        // The same with a list that leads elsewhere.
        for path in ["../x", "common/../../x", "x/y", "common", "common//x"] {
            let bad = Change {
                path: path.to_owned(),
                kind: Kind::Gone,
            };
            let mut index = bincode::serialize(&[bad][..]).unwrap();
            index.extend(crc32fast::hash(&index).to_le_bytes());
            std::fs::create_dir(folder.join(NEW)).unwrap();
            std::fs::write(folder.join(NEW).join(INDEX), index).unwrap();
            assert!(read_index(&folder.join(NEW)).is_none(), "{path}");
            clear(&folder.join(NEW)).unwrap();
        }
        // It is complete, and one file has already arrived.
        for from in [LOG, NEW] {
            s.stage(&folder, &keys(&["a", "b", "c"])).unwrap();
            std::fs::rename(folder.join(LOG).join("0"), folder.join("common/a")).unwrap();
            if from == NEW {
                std::fs::rename(folder.join(LOG), folder.join(NEW)).unwrap();
                std::fs::create_dir(folder.join(LOG)).unwrap();
            }
            let again = opened(&folder);
            assert_eq!(again.data("common/a"), Some(&b"new a"[..]));
            assert_eq!(again.data("common/c"), Some(&b"new c"[..]));
            assert_eq!(dir.list(), ["common", "common/a", "common/c"]);
            std::fs::write(folder.join("common/b"), b"old b").unwrap();
        }
    }

    #[test]
    fn old_files_stay_until_the_new_ones_arrived() {
        let dir = Temp::new("order");
        let mut s = opened(&dir.0);
        put(&mut s, "common/new", b"data");
        flush(&mut s);
        // Something the save volume did not make is in the way of the new name.
        std::fs::create_dir_all(dir.0.join("common/save/other")).unwrap();
        assert_eq!(s.rename("common/new", "common/save"), Ok(()));
        flush(&mut s);
        assert!(s.error.is_some());
        // The new contents are safe, also in the next session.
        assert_eq!(dir.read(&format!("{LOG}/1")).unwrap(), b"data");
        assert!(Saves::default().load(&dir.0).is_err());
        // Another quota does not have to wait for it.
        put(&mut s, "80000001/a", b"1");
        s.flush_quota(Some("80000001"));
        assert!(s.error.is_some());
        assert_eq!(dir.read("80000001/a").unwrap(), b"1");
        // It has to if this one has changed since then.
        put(&mut s, "common/save", b"later");
        put(&mut s, "80000001/a", b"2");
        s.flush_quota(Some("80000001"));
        assert_eq!(dir.read("80000001/a").unwrap(), b"1");
        s.roll_back("common");
        std::fs::remove_dir(dir.0.join("common/save/other")).unwrap();
        s.finish(&BTreeSet::new());
        assert_eq!(s.error, None);
        assert_eq!(
            dir.list(),
            ["80000001", "80000001/a", "common", "common/save"]
        );
        assert_eq!(dir.read("80000001/a").unwrap(), b"2");
        assert_eq!(dir.read("common/save").unwrap(), b"data");

        // A file in the place of a directory with contents, and the reverse.
        assert_eq!(s.make_dir("common/d"), Ok(()));
        put(&mut s, "common/d/x", b"1");
        flush(&mut s);
        assert_eq!(s.remove("common/d/x"), Ok(()));
        assert_eq!(s.remove("common/d"), Ok(()));
        put(&mut s, "common/d", b"2");
        flush(&mut s);
        assert_eq!(s.error, None);
        assert_eq!(dir.read("common/d").unwrap(), b"2");
        assert_eq!(s.remove("common/d"), Ok(()));
        assert_eq!(s.make_dir("common/d"), Ok(()));
        put(&mut s, "common/d/y", b"3");
        flush(&mut s);
        assert_eq!(s.error, None);
        let list = ["common", "common/d", "common/d/y", "common/save"];
        assert_eq!(dir.list()[2..], list);
    }

    /// Another program holds a file of the list that a later one replaces.
    #[cfg(windows)]
    #[test]
    fn a_list_in_use_is_not_lost() {
        use std::os::windows::fs::OpenOptionsExt;
        let dir = Temp::new("in-use");
        let mut s = opened(&dir.0);
        put(&mut s, "common/source", b"old");
        flush(&mut s);
        for name in ["m", "n"] {
            std::fs::create_dir_all(dir.0.join("common").join(name).join("other")).unwrap();
        }
        assert_eq!(s.rename("common/source", "common/m"), Ok(()));
        put(&mut s, "common/n", b"n");
        flush(&mut s);
        assert!(s.error.is_some());
        let held = dir.0.join(LOG).join("1");
        assert_eq!(std::fs::read(&held).unwrap(), b"n");
        let mut options = std::fs::OpenOptions::new();
        let held = options.read(true).share_mode(1).open(held).unwrap();
        put(&mut s, "common/q", b"q");
        flush(&mut s);
        assert!(s.error.is_some());
        assert_eq!(dir.read(&format!("{LOG}/0")).unwrap(), b"old");
        drop(held);
        for name in ["m", "n"] {
            std::fs::remove_dir(dir.0.join("common").join(name).join("other")).unwrap();
        }
        s.finish(&BTreeSet::new());
        assert_eq!(s.error, None);
        for (name, data) in [("m", "old"), ("n", "n"), ("q", "q")] {
            let own = dir.read(&format!("common/{name}"));
            assert_eq!(own.as_deref(), Some(data.as_bytes()), "{name}");
        }
        assert_eq!(dir.list().len(), 4);
    }

    #[test]
    fn a_replaced_list_counts_until_the_new_one_has_its_name() {
        let dir = Temp::new("replaced");
        let mut s = opened(&dir.0);
        put(&mut s, "common/a", b"1");
        flush(&mut s);
        let keys: BTreeSet<_> = ["common/a".to_owned()].into();
        let [new, log, old] = [NEW, LOG, OLD].map(|n| dir.0.join(n));
        let hold = dir.0.join("hold");
        for (data, place, expected) in [
            // Between the two renames, and after both.
            (["2", "3"], &new, "3"),
            (["4", "5"], &log, "5"),
        ] {
            for (data, place) in data.iter().zip([&hold, place]) {
                put(&mut s, "common/a", data.as_bytes());
                s.stage(&dir.0, &keys).unwrap();
                if place != &log {
                    std::fs::rename(&log, place).unwrap();
                }
            }
            std::fs::rename(&hold, &old).unwrap();
            let again = opened(&dir.0);
            assert_eq!(again.data("common/a"), Some(expected.as_bytes()));
            assert_eq!(dir.list(), ["common", "common/a"]);
        }
        // The new one is not complete.
        put(&mut s, "common/a", b"6");
        s.stage(&dir.0, &keys).unwrap();
        std::fs::rename(&log, &old).unwrap();
        std::fs::create_dir(&new).unwrap();
        assert_eq!(opened(&dir.0).data("common/a"), Some(&b"6"[..]));
        assert_eq!(dir.list(), ["common", "common/a"]);
    }

    #[test]
    fn foreign_files_do_not_block_the_save_folder() {
        let dir = Temp::new("foreign");
        let mut s = opened(&dir.0);
        assert_eq!(s.make_dir("common/d"), Ok(()));
        put(&mut s, "common/d/x", b"1");
        flush(&mut s);
        // No name of the volume, so the application cannot see it.
        std::fs::write(dir.0.join("common/d/%zz"), b"mine").unwrap();
        assert_eq!(s.remove("common/d/x"), Ok(()));
        assert_eq!(s.remove("common/d"), Ok(()));
        flush(&mut s);
        assert_eq!(s.error, None);
        assert_eq!(dir.list(), ["common", "common/d", "common/d/%zz"]);
        assert!(opened(&dir.0).valid());
    }

    #[test]
    fn each_quota_has_its_own_limits() {
        let dir = Temp::new("each");
        std::fs::create_dir_all(dir.0.join("80000001")).unwrap();
        std::fs::write(dir.0.join("80000001/x"), b"1").unwrap();
        // The common directory may be full without a loss of the others.
        let mut s = Saves::default();
        s.used.insert("common".into(), TOTAL);
        for i in 0..FILES {
            assert_eq!(s.create(&format!("common/{i}")), Ok(()));
        }
        assert_eq!(s.create("common/more"), Err(Refused::Full));
        s.load_dir(dir.0.read_dir().unwrap(), "").unwrap();
        assert_eq!(s.data("80000001/x"), Some(&b"1"[..]));
        assert_eq!(s.rename("80000001/x", "common/x"), Err(Refused::Full));
        s.used.insert("80000001".into(), TOTAL);
        s.names.clear();
        assert!(s.load_dir(dir.0.read_dir().unwrap(), "").is_err());

        // More files than fit in one quota, after a rollback.
        let mut s = Saves::default();
        for i in 0..FILES {
            assert_eq!(s.create(&format!("common/{i}")), Ok(()));
        }
        s.flush_quota(Some("common"));
        for i in 0..FILES {
            assert_eq!(s.remove(&format!("common/{i}")), Ok(()));
            assert_eq!(s.create(&format!("80000001/{i}")), Ok(()));
        }
        s.roll_back("common");
        assert!(s.valid() && s.nodes.len() == 2 * FILES);

        for _ in 0..TEMPORARIES {
            assert!(s.add_temporary(1).is_some());
        }
        assert_eq!(s.add_temporary(1), None);
        assert!(s.valid());
        s.temporary.insert(1, u64::MAX);
        assert!(!s.valid());
    }

    #[test]
    fn a_state_reaches_the_host_only_after_a_change() {
        let dir = Temp::new("state");
        let mut s = opened(&dir.0);
        s.time = 100 * REST;
        put(&mut s, "common/save", b"host");
        // This cannot arrive yet.
        std::fs::create_dir_all(dir.0.join("common/save/other")).unwrap();
        flush(&mut s);
        assert!(s.error.is_some());
        let mut old = Saves::default();
        put(&mut old, "common/save", b"state");
        old.resume(&mut s);
        std::fs::remove_dir(dir.0.join("common/save/other")).unwrap();
        // The clock of the state is behind. The rest of the last list still arrives.
        old.time = 10 * REST;
        assert!(old.waiting());
        old.settle(&BTreeSet::new());
        assert_eq!(old.error, None);
        for _ in 0..3 {
            old.time += REST;
            old.settle(&BTreeSet::new());
            assert_eq!(dir.read("common/save").unwrap(), b"host");
        }
        assert!(!old.waiting());
        flush(&mut old);
        assert_eq!(dir.read("common/save").unwrap(), b"state");
    }

    #[test]
    fn case_of_the_host_is_kept() {
        let dir = Temp::new("case");
        std::fs::create_dir_all(dir.0.join("Common/Dir")).unwrap();
        std::fs::write(dir.0.join("Common/Dir/One.bin"), b"1").unwrap();
        let mut s = opened(&dir.0);
        put(&mut s, "common/dir/ONE.BIN", b"22");
        let moved = s.rename("common/dir/one.bin", "common/DIR/oNE.bin");
        assert_eq!(moved, Ok(()));
        put(&mut s, "common/dir/Two", b"2");
        flush(&mut s);
        assert_eq!(s.error, None);
        let all = [
            "Common",
            "Common/Dir",
            "Common/Dir/One.bin",
            "Common/Dir/Two",
        ];
        assert_eq!(dir.list(), all);
        assert_eq!(dir.read(all[2]).unwrap(), b"22");
        // Also after a state that knows the names of the application only.
        let mut old = Saves::default();
        assert_eq!(old.make_dir("common/dir"), Ok(()));
        old.resume(&mut s);
        flush(&mut old);
        assert_eq!(old.error, None);
        assert_eq!(dir.list(), all[..2]);
    }

    #[test]
    fn what_was_stored_can_be_loaded() {
        let dir = Temp::new("limits");
        let mut s = opened(&dir.0);
        // Names of the host helper files, too.
        put(&mut s, &format!("common/{LOG}"), b"mine");
        let long = format!("common/{}", "a".repeat(200));
        assert_eq!(s.make_dir(&long), Ok(()));
        let deep = format!("{long}/{}", "b".repeat(200));
        assert_eq!(s.make_dir(&deep), Ok(()));
        // A host needs three characters for each of these.
        let special = format!("common/{}", "?".repeat(90));
        assert_eq!(s.create(&special), Err(Refused::Full));
        let to = format!("common/{}", "n".repeat(256));
        assert_eq!(s.create(&to), Err(Refused::Full));
        assert_eq!(s.rename(&long, &to), Err(Refused::Full));
        let more = format!("{deep}/{}", "c".repeat(240));
        assert_eq!(s.create(&more), Err(Refused::Full));
        let to = format!("common/{}", "d".repeat(250));
        assert_eq!(s.make_dir(&format!("{deep}/{}", "e".repeat(200))), Ok(()));
        assert_eq!(s.rename(&long, &to), Err(Refused::Full));
        assert!(s.valid());
        flush(&mut s);
        assert_eq!(s.error, None);
        for i in s.nodes.len()..FILES {
            assert_eq!(s.create(&format!("common/{i}")), Ok(()));
        }
        assert_eq!(s.create("common/more"), Err(Refused::Full));
        let again = opened(&dir.0);
        let mine = again.data(&format!("common/{LOG}"));
        assert_eq!(mine, Some(&b"mine"[..]));
        assert!(again.valid() && again.info(&deep).is_some());

        // A folder that cannot be read is not an empty one.
        std::fs::write(dir.0.join("file"), b"").unwrap();
        assert!(Saves::default().load(&dir.0.join("file")).is_err());
    }

    #[test]
    fn states_cannot_name_other_places() {
        for path in ["", "common", "../x", "common/../../x", "common/a/b", "c:/x"] {
            let node = || Node {
                path: path.to_owned(),
                data: Some(Vec::new()),
                reserved: 0,
                mode: MODE,
                created: 0,
                modified: 0,
            };
            let mut s = Saves::default();
            s.nodes.insert(key(path), node());
            assert!(!s.valid(), "{path:?}");
            let before = Before {
                node: Some(node()),
                differs: false,
            };
            let mut s = Saves::default();
            s.undo.insert(key(path), before);
            assert_eq!(s.valid(), path == "common/a/b", "{path:?}");
        }
    }

    #[test]
    fn links_are_not_followed() {
        let dir = Temp::new("links");
        let outside = Temp::new("outside");
        std::fs::create_dir(dir.0.join("common")).unwrap();
        for name in ["common/d", NEW] {
            #[cfg(unix)]
            std::os::unix::fs::symlink(&outside.0, dir.0.join(name)).unwrap();
            #[cfg(windows)]
            {
                // A junction needs no privilege.
                let made = std::process::Command::new("cmd")
                    .args(["/c", "mklink", "/J"])
                    .args([&dir.0.join(name.replace('/', "\\")), &outside.0])
                    .output();
                assert!(made.unwrap().status.success());
            }
        }
        std::fs::write(outside.0.join("keep"), b"").unwrap();
        let mut s = opened(&dir.0);
        assert!(s.info("common/d").is_none());
        assert_eq!(s.make_dir("common/d"), Ok(()));
        put(&mut s, "common/d/y", b"2");
        put(&mut s, "80000001/x", b"1");
        flush(&mut s);
        assert!(s.error.is_some());
        assert_eq!(outside.list(), ["keep"]);
        assert!(dir.0.join("80000001/x").exists());
    }
}
