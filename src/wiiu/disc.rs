//! Encrypted titles of the owner: disc images and downloaded packages, read on demand.
//!
//! References: https://www.wiiubrew.org/wiki/FST (file table),
//! https://www.wiiubrew.org/wiki/Title_metadata (TMD),
//! https://wiibrew.org/wiki/Ticket (title id and title key) and FIPS-197 / SP 800-38A
//! for AES-128 CBC. No key is part of this file. All keys come from the owner.
//!
//! No public page describes the following. These are assumptions, checked by reading a
//! retail image:
//! - The disc has sectors of 32 KiB. Sector 3 is a table of partitions, encrypted with
//!   the disc key: a magic number, the number of partitions at 0x1c, and from 0x800 on
//!   128 bytes for each one with its name and at 0x20 its first sector.
//! - A partition starts with one sector of plain header: a magic number, the size of the
//!   header at 4 and the size of the file table at 0x14. The table follows.
//! - The partition "SI" uses the disc key and holds title.tik of the others. "GM" and the
//!   title id name the partition of an application, which uses its title key.
//! - Byte 0x14 of a cluster in the file table tells how it is encrypted: 0 each file by
//!   itself with its position divided by 64 KiB as the last eight bytes of the vector,
//!   1 the whole cluster with its number as the first two bytes of the vector, 2 in
//!   blocks of 64 KiB, each with 1 KiB of hashes in front.
//! - The first hashes of such a block are SHA-1 of 16 blocks. The one that belongs to
//!   the block is the vector of its data, the vector of the hashes is zero.
//! - Flag 4 of a file means that its position is in bytes.
//! - WUX is a little-endian header with "WUX0", a second magic number, the sector size at
//!   8 and the size of the image at 16, then at 32 one 32-bit number of a stored sector for
//!   each sector of the image, then, aligned to a sector, the stored sectors.
use super::content::{Info, clean, read_at};
use crate::wii::{Aes128, cbc_decrypt, key_candidates};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::{Arc, Mutex};

const SECTOR: u64 = 0x8000;
const TABLE: u64 = 3 * SECTOR;
const TABLE_MAGIC: u32 = 0xcca6_e67b;
const PARTITION_MAGIC: u32 = 0xcc93_a4f5;
const FST_MAGIC: u32 = 0x4653_5400;
const FST_LIMIT: u64 = 64 << 20;
const BLOCK: usize = 0x10000;
const HASHES: usize = 0x400;
/// Decrypted blocks that stay in memory, 8 MiB.
const CACHED: usize = 128;
const KEY_FILE_LIMIT: u64 = 16 << 20;
/// Longest path in a file table and the memory for all of them. Both are far above what
/// a title has and keep a damaged table from filling the memory.
const PATH: usize = 1024;
const PATHS: usize = 256 << 20;
/// Tickets read from a disc.
const TICKETS: usize = 256;
/// End of the largest cluster.
const CLUSTER_LIMIT: u64 = 1 << 40;

fn be32(d: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(d[at..at + 4].try_into().unwrap())
}
fn be16(d: &[u8], at: usize) -> u16 {
    u16::from_be_bytes(d[at..at + 2].try_into().unwrap())
}
/// A name of at most 255 bytes. One byte more shows that it is longer.
fn text(d: &[u8]) -> &[u8] {
    let d = &d[..d.len().min(256)];
    d.split(|b| *b == 0).next().unwrap_or_default()
}

/// The bytes of a disc, whatever file holds them.
enum Image {
    Parts(Vec<(File, u64)>),
    Dedup {
        file: File,
        table: Vec<u32>,
        sector: u64,
        data: u64,
        size: u64,
    },
}

impl Image {
    fn open(path: &Path) -> Result<Self, String> {
        let failed = |e: std::io::Error| format!("Cannot read the Wii U disc image: {e}");
        let file = File::open(path).map_err(failed)?;
        let len = file.metadata().map_err(failed)?.len();
        let mut head = [0; 32];
        let n = read_at(&file, 0, &mut head).map_err(failed)?;
        let le = |at: usize| u32::from_le_bytes(head[at..at + 4].try_into().unwrap());
        if n == 32 && &head[..4] == b"WUX0" && le(4) == 0x1099_d02e {
            let sector = u64::from(le(8));
            let size = u64::from(le(16)) | u64::from(le(20)) << 32;
            if !sector.is_power_of_two() || !(0x100..=1 << 24).contains(&sector) {
                return Err("The WUX image has an invalid sector size".into());
            }
            let count = size.div_ceil(sector);
            if size > 64 << 30 || 32 + count * 4 > len {
                return Err("The WUX image is damaged or incomplete".into());
            }
            let mut raw = vec![0; count as usize * 4];
            if read_at(&file, 32, &mut raw).map_err(failed)? != raw.len() {
                return Err("The WUX image is damaged or incomplete".into());
            }
            return Ok(Self::Dedup {
                file,
                table: raw
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .collect(),
                sector,
                data: (32 + count * 4).next_multiple_of(sector),
                size,
            });
        }
        let mut parts = vec![(file, len)];
        // Images on file systems with small files are split into numbered parts.
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && let Some((front, "1", back)) = name
                .rfind("part")
                .map(|i| i + 4)
                .and_then(|i| Some((&name[..i], name.get(i..i + 1)?, name.get(i + 1..)?)))
            && back.starts_with('.')
        {
            for i in 2..100 {
                let Ok(file) = File::open(path.with_file_name(format!("{front}{i}{back}"))) else {
                    break;
                };
                let len = file.metadata().map_err(failed)?.len();
                parts.push((file, len));
            }
        }
        Ok(Self::Parts(parts))
    }

    fn read(&self, mut at: u64, mut out: &mut [u8]) -> Result<(), String> {
        let failed = |e: std::io::Error| format!("Cannot read the Wii U disc image: {e}");
        const SHORT: &str = "The Wii U disc image ends too early";
        match self {
            Self::Parts(parts) => {
                for (file, len) in parts {
                    if at >= *len {
                        at -= len;
                        continue;
                    }
                    let n = (len - at).min(out.len() as u64) as usize;
                    let (now, rest) = out.split_at_mut(n);
                    if read_at(file, at, now).map_err(failed)? != n {
                        return Err(SHORT.into());
                    }
                    out = rest;
                    at = 0;
                    if out.is_empty() {
                        break;
                    }
                }
            }
            Self::Dedup {
                file,
                table,
                sector,
                data,
                size,
            } => {
                if at.checked_add(out.len() as u64).is_none_or(|e| e > *size) {
                    return Err(SHORT.into());
                }
                while !out.is_empty() {
                    let first = (at / sector) as usize;
                    let skip = at % sector;
                    let mut n = sector - skip;
                    let mut next = 1;
                    // Neighbours in the image are mostly neighbours in the file.
                    while n < out.len() as u64
                        && table[first + next] as u64 == u64::from(table[first]) + next as u64
                    {
                        n += sector;
                        next += 1;
                    }
                    let n = n.min(out.len() as u64) as usize;
                    let (now, rest) = out.split_at_mut(n);
                    let from = data + u64::from(table[first]) * sector + skip;
                    if read_at(file, from, now).map_err(failed)? != n {
                        return Err(SHORT.into());
                    }
                    out = rest;
                    at += n as u64;
                }
            }
        }
        if out.is_empty() {
            Ok(())
        } else {
            Err(SHORT.into())
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Files,
    Whole,
    Hashed,
}

/// Where the encrypted bytes of a cluster are.
enum Place {
    Disc(Arc<Image>, u64),
    File(File),
    Missing,
}
struct Cluster {
    place: Place,
    mode: Mode,
    index: u16,
}
impl Cluster {
    fn read(&self, at: u64, out: &mut [u8]) -> Result<(), String> {
        match &self.place {
            Place::Disc(image, base) => image.read(base + at, out),
            Place::File(file) => match read_at(file, at, out).map_err(|e| e.to_string())? {
                n if n == out.len() => Ok(()),
                _ => Err("A content file of the Wii U title is incomplete".into()),
            },
            Place::Missing => Err("A content file of the Wii U title is missing".into()),
        }
    }
    /// The vector of data that starts at `at`.
    fn vector(&self, base: u64, at: u64) -> Result<[u8; 16], String> {
        let mut iv = [0; 16];
        if at != base {
            self.read(at - 16, &mut iv)?;
        } else if self.mode == Mode::Files {
            iv[8..].copy_from_slice(&(at >> 16).to_be_bytes());
        } else {
            iv[..2].copy_from_slice(&self.index.to_be_bytes());
        }
        Ok(iv)
    }
}

struct Node {
    name: String,
    dir: bool,
    at: u64,
    size: u32,
    cluster: u16,
    children: Vec<u32>,
}

type Block = (u16, u64, u64);
#[derive(Default)]
struct Cache {
    blocks: HashMap<Block, (u64, Arc<[u8]>)>,
    clock: u64,
}

/// A decrypted view of the files of one title.
pub(super) struct Volume {
    key: Aes128,
    clusters: Vec<Cluster>,
    nodes: Vec<Node>,
    paths: HashMap<String, u32>,
    cache: Mutex<Cache>,
}

/// Header fields of a file table: offset factor and number of clusters.
fn fst_header(d: &[u8]) -> Option<(u64, usize)> {
    let count = be32(d, 8) as usize;
    (be32(d, 0) == FST_MAGIC && count <= 0x10000 && be32(d, 4) != 0)
        .then(|| (u64::from(be32(d, 4)), count))
}

impl Volume {
    /// `place` gives the data of a cluster from its number and first sector.
    fn new(
        key: Aes128,
        fst: &[u8],
        mut place: impl FnMut(usize, u32) -> (Place, Option<Mode>),
    ) -> Result<Self, String> {
        const BAD: &str = "The file table of the Wii U title is damaged";
        if fst.len() < 0x20 {
            return Err(BAD.into());
        }
        let (factor, count) = fst_header(fst).ok_or(BAD)?;
        let entries = 0x20 + count * 0x20;
        if fst.len() < entries + 16 {
            return Err(BAD.into());
        }
        let mut clusters = Vec::with_capacity(count);
        for (i, d) in fst[0x20..entries].chunks_exact(0x20).enumerate() {
            let (place, mode) = place(i, be32(d, 0));
            let mode = mode.unwrap_or(match d[0x14] {
                0 => Mode::Files,
                1 => Mode::Whole,
                _ => Mode::Hashed,
            });
            clusters.push(Cluster {
                place,
                mode,
                index: i as u16,
            });
        }
        let total = be32(fst, entries + 8) as usize;
        let names = entries + total.checked_mul(16).ok_or(BAD)?;
        if total == 0 || names > fst.len() || fst[entries] & 1 == 0 {
            return Err(BAD.into());
        }
        let mut nodes = vec![Node {
            name: String::new(),
            dir: true,
            at: 0,
            size: 0,
            cluster: 0,
            children: Vec::new(),
        }];
        let mut paths = HashMap::from([(String::new(), 0)]);
        let mut used = 0;
        // Open directories: end of their entries, node and path.
        let mut stack = vec![(total, 0u32, String::new())];
        for i in 1..total {
            let d = &fst[entries + i * 16..][..16];
            while stack.last().is_some_and(|s| i >= s.0) {
                stack.pop();
            }
            let (end, parent, front) = stack.last().ok_or(BAD)?;
            let (end, parent) = (*end, *parent);
            let name = fst
                .get(names + (be32(d, 0) & 0xff_ffff) as usize..)
                .ok_or(BAD)?;
            let name = String::from_utf8_lossy(text(name)).into_owned();
            let dir = d[0] & 1 != 0;
            // Names that `clean` changes could never be found.
            let usable =
                !name.is_empty() && !name.contains('/') && clean(&name) == Some(name.clone());
            let path = format!("{front}{}", name.to_ascii_lowercase());
            used += path.len();
            if path.len() > PATH || used > PATHS {
                return Err(BAD.into());
            }
            let id = nodes.len() as u32;
            if dir {
                let last = be32(d, 8) as usize;
                if last <= i || last > end || !usable {
                    return Err(BAD.into());
                }
                stack.push((last, id, format!("{path}/")));
            } else if d[0] & 0x80 != 0 || !usable {
                continue;
            }
            let cluster = be16(d, 14);
            if !dir && usize::from(cluster) >= clusters.len() {
                return Err(BAD.into());
            }
            let scale = if be16(d, 12) & 4 != 0 { 1 } else { factor };
            nodes.push(Node {
                name,
                dir,
                at: u64::from(be32(d, 4)) * scale,
                size: be32(d, 8),
                cluster,
                children: Vec::new(),
            });
            nodes[parent as usize].children.push(id);
            paths.insert(path, id);
        }
        Ok(Self {
            key,
            clusters,
            nodes,
            paths,
            cache: Mutex::default(),
        })
    }

    pub fn find(&self, path: &str) -> Option<u32> {
        self.paths.get(&path.to_ascii_lowercase()).copied()
    }
    pub fn info(&self, node: u32) -> Option<Info> {
        let n = self.nodes.get(node as usize)?;
        Some(Info {
            dir: n.dir,
            size: if n.dir { 0 } else { n.size.into() },
        })
    }
    pub fn name(&self, node: u32) -> &str {
        &self.nodes[node as usize].name
    }
    pub fn children(&self, node: u32) -> Option<&[u32]> {
        let n = self.nodes.get(node as usize)?;
        n.dir.then_some(&n.children)
    }

    /// Fills `out` from `at` on, less at the end of the file.
    pub fn read(&self, node: u32, at: u64, out: &mut [u8]) -> Result<usize, String> {
        let n = self.nodes.get(node as usize).ok_or("invalid file")?;
        let size = u64::from(n.size);
        let total = size.saturating_sub(at).min(out.len() as u64) as usize;
        if n.dir || total == 0 {
            return Ok(0);
        }
        if n.at + size > CLUSTER_LIMIT {
            return Err("A file of the Wii U title has an invalid position".into());
        }
        let cluster = &self.clusters[usize::from(n.cluster)];
        let step = match cluster.mode {
            Mode::Hashed => BLOCK - HASHES,
            _ => BLOCK,
        } as u64;
        // Positions count from the file or from the cluster.
        let (base, start) = match cluster.mode {
            Mode::Files => (n.at, at),
            _ => (0, n.at + at),
        };
        // Only the last block of a file or cluster can be shorter.
        let end = match cluster.mode {
            Mode::Files => size,
            _ => n.at + size,
        };
        let mut done = 0;
        while done < total {
            let pos = start + done as u64;
            let (index, skip) = (pos / step, (pos % step) as usize);
            let count = (total - done).min(step as usize - skip);
            let out = &mut out[done..done + count];
            let need = (end - index * step).min(step) as usize;
            let block = self.block(n.cluster, base, index, need)?;
            out.copy_from_slice(&block[skip..skip + count]);
            done += count;
        }
        Ok(total)
    }

    /// A decrypted block with at least `need` bytes.
    fn block(&self, cluster: u16, base: u64, index: u64, need: usize) -> Result<Arc<[u8]>, String> {
        let id = (cluster, base, index);
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.clock += 1;
        let clock = cache.clock;
        if let Some((used, data)) = cache.blocks.get_mut(&id)
            && data.len() >= need
        {
            *used = clock;
            return Ok(data.clone());
        }
        let c = &self.clusters[usize::from(cluster)];
        let data: Arc<[u8]> = if c.mode == Mode::Hashed {
            let mut raw = vec![0; BLOCK];
            c.read(index * BLOCK as u64, &mut raw)?;
            let (hashes, data) = raw.split_at_mut(HASHES);
            cbc_decrypt(&self.key, &[0; 16], hashes);
            let own = (index % 16) as usize * 20;
            let iv = hashes[own..own + 16].try_into().unwrap();
            cbc_decrypt(&self.key, &iv, data);
            Arc::from(&*data)
        } else {
            let at = base + index * BLOCK as u64;
            let mut data = vec![0; need.next_multiple_of(16)];
            c.read(at, &mut data)?;
            cbc_decrypt(&self.key, &c.vector(base, at)?, &mut data);
            data.into()
        };
        if cache.blocks.len() >= CACHED
            && let Some(old) = cache.blocks.iter().min_by_key(|b| b.1.0).map(|b| *b.0)
        {
            cache.blocks.remove(&old);
        }
        cache.blocks.insert(id, (clock, data.clone()));
        Ok(data)
    }

    /// The first bytes of a file.
    fn front(&self, path: &str, len: usize) -> Option<Vec<u8>> {
        let mut data = vec![0; len];
        let n = self.read(self.find(path)?, 0, &mut data).ok()?;
        data.truncate(n);
        Some(data)
    }
}

/// Title id and encrypted title key of a ticket.
fn ticket(d: &[u8]) -> Option<(u64, [u8; 16])> {
    let key = d.get(0x1bf..0x1cf)?.try_into().unwrap();
    let id = u64::from_be_bytes(d.get(0x1dc..0x1e4)?.try_into().unwrap());
    Some((id, key))
}

fn decrypts(key: &Aes128, block: &[u8; 16], good: impl Fn(&[u8]) -> bool) -> bool {
    let mut d = *block;
    cbc_decrypt(key, &[0; 16], &mut d);
    good(&d)
}

/// Tries the keys of the owner as the common key and as the title key itself. `start`
/// is the beginning of the encrypted file table.
fn title_key(
    keys: &[[u8; 16]],
    &(id, wrapped): &(u64, [u8; 16]),
    start: &[u8; 16],
) -> Option<Aes128> {
    let is_table = |d: &[u8]| fst_header(d).is_some();
    let mut iv = [0; 16];
    iv[..8].copy_from_slice(&id.to_be_bytes());
    keys.iter().find_map(|key| {
        let direct = Aes128::new(key);
        let mut title = wrapped;
        cbc_decrypt(&direct, &iv, &mut title);
        [Aes128::new(&title), direct]
            .into_iter()
            .find(|key| decrypts(key, start, is_table))
    })
}

fn no_common_key(count: usize) -> String {
    match count {
        0 => NO_KEYS.into(),
        1 => "The console common key is missing: the only key given does not open the title".into(),
        n => format!("The console common key is missing: none of the {n} keys opens the title"),
    }
}
const NO_KEYS: &str = "This Wii U title is encrypted and no key file was given";

/// Keys of the owner: those handed over and a key file next to the image.
fn owner_keys(source: &[u8], near: &[std::path::PathBuf]) -> Vec<[u8; 16]> {
    let mut keys = Vec::new();
    for path in near {
        if path
            .metadata()
            .is_ok_and(|m| m.is_file() && m.len() <= KEY_FILE_LIMIT)
            && let Ok(data) = std::fs::read(path)
        {
            keys.extend(key_candidates(&data));
        }
    }
    keys.extend(key_candidates(source));
    keys
}

struct Partition {
    name: String,
    start: u64,
}

fn partitions(table: &[u8]) -> Option<Vec<Partition>> {
    if be32(table, 0) != TABLE_MAGIC {
        return None;
    }
    let count = be32(table, 0x1c) as usize;
    let list = table.get(0x800..0x800 + count.checked_mul(0x80)?)?;
    Some(
        list.chunks_exact(0x80)
            .map(|d| Partition {
                name: String::from_utf8_lossy(text(&d[..0x20])).into_owned(),
                start: u64::from(be32(d, 0x20)) * SECTOR,
            })
            .collect(),
    )
}

/// Position and size of the file table of a partition.
fn partition_table(image: &Image, p: &Partition) -> Result<(u64, usize), String> {
    let mut head = [0; 0x20];
    image.read(p.start, &mut head)?;
    let size = u64::from(be32(&head, 0x14));
    if be32(&head, 0) != PARTITION_MAGIC || !(0x40..=FST_LIMIT).contains(&size) {
        return Err(format!("Partition {} of the Wii U disc is damaged", p.name));
    }
    Ok((p.start + u64::from(be32(&head, 4)), size as usize))
}

fn open_partition(
    image: &Arc<Image>,
    p: &Partition,
    find: impl FnOnce(&[u8; 16]) -> Option<Aes128>,
) -> Result<Option<Volume>, String> {
    let (at, size) = partition_table(image, p)?;
    let mut fst = vec![0; size.next_multiple_of(16)];
    image.read(at, &mut fst)?;
    let Some(key) = find(fst[..16].try_into().unwrap()) else {
        return Ok(None);
    };
    cbc_decrypt(&key, &[0; 16], &mut fst);
    Volume::new(key, &fst, |_, sector| {
        let base = p.start + u64::from(sector) * SECTOR;
        (Place::Disc(image.clone(), base), None)
    })
    .map(Some)
}

/// Partitions with a title that can be started, games in front of demos and others. An
/// update or additional content is a title of its own that does not run alone.
fn applications(list: &[Partition]) -> Vec<(u64, &Partition)> {
    let mut found: Vec<_> = list
        .iter()
        .filter(|p| p.name.starts_with("GM"))
        .filter_map(|p| Some((u64::from_str_radix(p.name.get(2..18)?, 16).ok()?, p)))
        .filter(|(id, _)| !matches!(id >> 32, 0x0005_000c | 0x0005_000e))
        .collect();
    found.sort_by_key(|(id, _)| id >> 32 != 0x0005_0000);
    found
}

/// Opens the application on a disc image.
pub(super) fn open_image(path: &Path, source: &[u8]) -> Result<Volume, String> {
    let image = Arc::new(Image::open(path)?);
    let mut table = vec![0; SECTOR as usize];
    image
        .read(TABLE, &mut table)
        .map_err(|_| "This file is not a Wii U disc image")?;
    let near = [path.with_extension("key"), path.with_file_name("game.key")];
    let keys = owner_keys(source, &near);
    if keys.is_empty() {
        return Err(NO_KEYS.into());
    }
    let start: [u8; 16] = table[..16].try_into().unwrap();
    let disc = keys
        .iter()
        .find(|key| decrypts(&Aes128::new(key), &start, |d| be32(d, 0) == TABLE_MAGIC))
        .ok_or_else(|| match keys.len() {
            1 => "The key does not fit this Wii U disc".to_owned(),
            n => format!("None of the {n} keys fits this Wii U disc"),
        })?;
    cbc_decrypt(&Aes128::new(disc), &[0; 16], &mut table);
    let list = partitions(&table).ok_or("The partition table of the Wii U disc is damaged")?;

    let system = list
        .iter()
        .find(|p| p.name.starts_with("SI"))
        .ok_or("The Wii U disc has no system partition")?;
    let system = open_partition(&image, system, |_| Some(Aes128::new(disc)))?
        .ok_or("The Wii U disc has no system partition")?;
    let mut paths: Vec<_> = system.paths.keys().collect();
    paths.retain(|p| p.ends_with("title.tik"));
    paths.sort_unstable();
    let tickets: Vec<_> = paths
        .into_iter()
        .take(TICKETS)
        .filter_map(|path| ticket(&system.front(path, 0x200)?))
        .collect();
    let mut error = "The Wii U disc has no application".to_owned();
    for (id, p) in applications(&list) {
        if !tickets.iter().any(|t| t.0 == id) {
            error = "The Wii U disc has no ticket for its application".into();
            continue;
        }
        let find = |start: &[u8; 16]| {
            let mut own = tickets.iter().filter(|t| t.0 == id);
            own.find_map(|t| title_key(&keys, t, start))
        };
        match open_partition(&image, p, find) {
            Ok(Some(volume)) if volume.find("code").is_some() => return Ok(volume),
            Ok(Some(_)) => {}
            // The disc key was one of the candidates and cannot be this one.
            Ok(None) => error = no_common_key(keys.len()),
            // Another partition may be complete.
            Err(e) => error = e,
        }
    }
    Err(error)
}

/// Opens a folder with title.tik, title.tmd and the encrypted contents.
pub(super) fn open_package(dir: &Path, source: &[u8]) -> Result<Volume, String> {
    let read = |name: &str| {
        let path = dir.join(name);
        match path.metadata() {
            Ok(m) if m.len() <= 4 << 20 => std::fs::read(path).map_err(|e| e.to_string()),
            Ok(_) => Err("size".into()),
            Err(e) => Err(e.to_string()),
        }
        .map_err(|e| format!("Cannot read {name} of the Wii U title: {e}"))
    };
    let (tmd, tik) = (read("title.tmd")?, read("title.tik")?);
    let ticket = ticket(&tik).ok_or("title.tik of the Wii U title is damaged")?;
    const BAD: &str = "title.tmd of the Wii U title is damaged";
    let count = usize::from(be16(tmd.get(..0x1e4).ok_or(BAD)?, 0x1de));
    let records = tmd.get(0xb04..0xb04 + count * 0x30).ok_or(BAD)?;
    let mut contents = HashMap::new();
    for d in records.chunks_exact(0x30) {
        contents.insert(be16(d, 4), (be32(d, 0), be16(d, 6)));
    }
    let open = |index: u16| -> Option<(File, u16)> {
        let (id, kind) = *contents.get(&index)?;
        let file = File::open(dir.join(format!("{id:08x}.app"))).ok()?;
        Some((file, kind))
    };
    let (table, _) = open(0).ok_or("The Wii U title has no file table")?;
    let size = table.metadata().map_err(|e| e.to_string())?.len();
    if !(0x40..=FST_LIMIT).contains(&size) {
        return Err("The file table of the Wii U title is damaged".into());
    }
    let mut fst = vec![0; size as usize & !15];
    read_at(&table, 0, &mut fst).map_err(|e| e.to_string())?;
    let keys = owner_keys(source, &[dir.join("title.key")]);
    let key = title_key(&keys, &ticket, fst[..16].try_into().unwrap())
        .ok_or_else(|| no_common_key(keys.len()))?;
    cbc_decrypt(&key, &[0; 16], &mut fst);
    Volume::new(key, &fst, |i, _| match open(i as u16) {
        Some((file, kind)) => {
            let mode = if kind & 2 != 0 {
                Mode::Hashed
            } else {
                Mode::Whole
            };
            (Place::File(file), Some(mode))
        }
        None => (Place::Missing, None),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wii::cbc_encrypt;
    use crate::wiiu::content::{Title, title_info};
    use std::path::PathBuf;

    // Made-up keys.
    const DISC: [u8; 16] = *b"synthetic disc 1";
    const COMMON: [u8; 16] = *b"synthetic shared";
    const TITLE: [u8; 16] = *b"synthetic title.";
    const ID: u64 = 0x0005_0000_1234_5678;

    /// SHA-1 of FIPS 180-4.
    fn sha1(data: &[u8]) -> [u8; 20] {
        let mut h = [
            0x6745_2301u32,
            0xefcd_ab89,
            0x98ba_dcfe,
            0x1032_5476,
            0xc3d2_e1f0,
        ];
        let mut msg = data.to_vec();
        msg.push(0x80);
        msg.resize((msg.len() + 8).next_multiple_of(64) - 8, 0);
        msg.extend((data.len() as u64 * 8).to_be_bytes());
        for chunk in msg.chunks_exact(64) {
            let mut w = [0; 80];
            for i in 0..80 {
                w[i] = if i < 16 {
                    be32(chunk, i * 4)
                } else {
                    (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1)
                };
            }
            let [mut a, mut b, mut c, mut d, mut e] = h;
            for (i, w) in w.into_iter().enumerate() {
                let (f, k) = match i / 20 {
                    0 => (b & c | !b & d, 0x5a82_7999),
                    1 => (b ^ c ^ d, 0x6ed9_eba1),
                    2 => (b & c | b & d | c & d, 0x8f1b_bcdc),
                    _ => (b ^ c ^ d, 0xca62_c1d6u32),
                };
                let next = a
                    .rotate_left(5)
                    .wrapping_add(f)
                    .wrapping_add(e)
                    .wrapping_add(k)
                    .wrapping_add(w);
                (e, d, c, b, a) = (d, c, b.rotate_left(30), a, next);
            }
            for (h, v) in h.iter_mut().zip([a, b, c, d, e]) {
                *h = h.wrapping_add(v);
            }
        }
        let mut out = [0; 20];
        for (o, h) in out.chunks_exact_mut(4).zip(h) {
            o.copy_from_slice(&h.to_be_bytes());
        }
        out
    }

    fn put(d: &mut [u8], at: usize, v: u32) {
        d[at..at + 4].copy_from_slice(&v.to_be_bytes());
    }
    fn encrypt(key: &[u8; 16], iv: [u8; 16], data: &mut Vec<u8>) {
        data.resize(data.len().next_multiple_of(16), 0);
        cbc_encrypt(&Aes128::new(key), &iv, data);
    }

    /// Entries: name, end of the directory or 0 for a file, position, size, cluster.
    fn fst(clusters: &[(u32, u8)], files: &[(&str, u32, u32, u32, u16)]) -> Vec<u8> {
        let mut d = vec![0; 0x20 + clusters.len() * 0x20];
        put(&mut d, 0, FST_MAGIC);
        put(&mut d, 4, 0x20);
        put(&mut d, 8, clusters.len() as u32);
        for (i, (sector, mode)) in clusters.iter().enumerate() {
            put(&mut d, 0x20 + i * 0x20, *sector);
            d[0x34 + i * 0x20] = *mode;
        }
        let mut names = vec![0];
        let mut entry = |kind: u32, a: u32, b: u32, cluster: u16| {
            d.extend(kind.to_be_bytes());
            d.extend(a.to_be_bytes());
            d.extend(b.to_be_bytes());
            d.extend(u32::from(cluster).to_be_bytes());
        };
        entry(1 << 24, 0, files.len() as u32 + 1, 0);
        for &(name, end, at, size, cluster) in files {
            let kind = names.len() as u32 | u32::from(end != 0) << 24;
            names.extend(name.as_bytes());
            names.push(0);
            entry(kind, at / 0x20, if end != 0 { end } else { size }, cluster);
        }
        d.extend(names);
        d
    }

    fn pattern(len: usize, seed: u32) -> Vec<u8> {
        (0..len as u32)
            .map(|i| (i.wrapping_mul(seed) >> 7) as u8 ^ i as u8)
            .collect()
    }

    fn hashed(data: &[u8], key: &[u8; 16]) -> Vec<u8> {
        let blocks: Vec<_> = data
            .chunks(BLOCK - HASHES)
            .map(|c| {
                let mut c = c.to_vec();
                c.resize(BLOCK - HASHES, 0);
                c
            })
            .collect();
        let mut out = Vec::new();
        for (i, block) in blocks.iter().enumerate() {
            let mut hashes = Vec::new();
            for other in blocks.iter().skip(i / 16 * 16).take(16) {
                hashes.extend(sha1(other));
            }
            hashes.resize(HASHES, 0);
            let iv = hashes[i % 16 * 20..][..16].try_into().unwrap();
            encrypt(key, [0; 16], &mut hashes);
            let mut block = block.clone();
            encrypt(key, iv, &mut block);
            out.extend(hashes);
            out.extend(block);
        }
        out
    }

    fn tik() -> Vec<u8> {
        let mut key = TITLE.to_vec();
        let mut iv = [0; 16];
        iv[..8].copy_from_slice(&ID.to_be_bytes());
        encrypt(&COMMON, iv, &mut key);
        let mut d = vec![0; 0x350];
        d[0x1bf..0x1cf].copy_from_slice(&key);
        d[0x1dc..0x1e4].copy_from_slice(&ID.to_be_bytes());
        d
    }

    const META: &str = "<menu><longname_en>Made up</longname_en><region>00000002</region></menu>";
    const BIG: usize = 17 * (BLOCK - HASHES) + 1234;

    /// Clusters of the application: whole and hashed, with the table in cluster 0.
    fn application() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let big = pattern(BIG, 77);
        let mut whole = b"program".to_vec();
        whole.resize(0x20, 0);
        whole.extend(META.as_bytes());
        whole.resize(0x12000, 0);
        whole.extend(pattern(0x9000, 5));
        let table = fst(
            &[(1, 1), (4, 1), (20, 2)],
            &[
                ("code", 3, 0, 0, 0),
                ("Main.rpx", 0, 0, 7, 1),
                ("meta", 5, 0, 0, 0),
                ("meta.xml", 0, 0x20, META.len() as u32, 1),
                ("content", 9, 0, 0, 0),
                ("Long.bin", 0, 0x12000, 0x9000, 1),
                ("Sub", 9, 0, 0, 0),
                ("Big.bin", 0, 0, BIG as u32, 2),
            ],
        );
        let mut iv = [0; 16];
        iv[1] = 1;
        encrypt(&TITLE, iv, &mut whole);
        (table, whole, hashed(&big, &TITLE))
    }

    fn disc() -> Vec<u8> {
        let sector = SECTOR as usize;
        let mut d = vec![0; 80 * sector];
        let mut table = vec![0; sector];
        put(&mut table, 0, TABLE_MAGIC);
        put(&mut table, 0x1c, 2);
        for (i, (name, at)) in [("SI", 5), (&*format!("GM{ID:016X}"), 10)]
            .into_iter()
            .enumerate()
        {
            table[0x800 + i * 0x80..][..name.len()].copy_from_slice(name.as_bytes());
            put(&mut table, 0x820 + i * 0x80, at);
        }
        encrypt(&DISC, [0; 16], &mut table);
        let mut place = |at: usize, data: &[u8]| {
            d[at * sector..][..data.len()].copy_from_slice(data);
        };
        place(3, &table);
        let (app, whole, hashed) = application();
        // The ticket lies behind 64 KiB, which its vector shows.
        let system = fst(
            &[(1, 0), (0, 0)],
            &[("01", 3, 0, 0, 0), ("title.tik", 0, 0x18000, 0x350, 1)],
        );
        for (at, mut table, key) in [(5, system, DISC), (10, app, TITLE)] {
            let mut head = vec![0; 0x20];
            put(&mut head, 0, PARTITION_MAGIC);
            put(&mut head, 4, 0x8000);
            put(&mut head, 0x14, table.len() as u32);
            encrypt(&key, [0; 16], &mut table);
            place(at, &head);
            place(at + 1, &table);
        }
        let mut ticket = tik();
        let mut iv = [0; 16];
        iv[15] = 1;
        encrypt(&DISC, iv, &mut ticket);
        place(8, &ticket);
        place(14, &whole);
        place(30, &hashed);
        d
    }

    fn wux(disc: &[u8]) -> Vec<u8> {
        let mut table = Vec::new();
        let mut stored: Vec<&[u8]> = Vec::new();
        for sector in disc.chunks(SECTOR as usize) {
            let i = stored.iter().position(|s| *s == sector).unwrap_or_else(|| {
                stored.push(sector);
                stored.len() - 1
            });
            table.extend((i as u32).to_le_bytes());
        }
        let mut d = b"WUX0".to_vec();
        d.extend(0x1099_d02eu32.to_le_bytes());
        d.extend((SECTOR as u32).to_le_bytes());
        d.extend([0; 4]);
        d.extend((disc.len() as u64).to_le_bytes());
        d.extend([0; 8]);
        d.extend(table);
        d.resize(d.len().next_multiple_of(SECTOR as usize), 0);
        d.extend(stored.concat());
        d
    }

    struct Temp(PathBuf);
    impl Temp {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("gcxu-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn hex(key: &[u8]) -> String {
        key.iter().map(|b| format!("{b:02x}")).collect()
    }
    fn key_file() -> String {
        format!("# all\n{} # disc\n{}\n", hex(&DISC), hex(&COMMON))
    }

    fn check(title: &Title) {
        assert_eq!(title.executable().unwrap(), "Main.rpx");
        assert_eq!(title.read_all("code/main.rpx", 100).unwrap(), b"program");
        assert_eq!(title.text("meta/meta.xml"), META);
        let long = pattern(0x9000, 5);
        assert!(title.read_all("content/long.bin", 1 << 20).unwrap() == long);
        let big = pattern(BIG, 77);
        let file = title.open_file("content/sub/big.bin").unwrap();
        for (at, len) in [
            (0, 100),
            (0xfbf0, 0x40),
            (0xfc00 * 15 + 9, 0x20000),
            (5, BIG),
        ] {
            let mut out = vec![0; len];
            let n = title.read(&file, at as u64, &mut out).unwrap();
            assert_eq!(n, len.min(BIG - at));
            assert!(out[..n] == big[at..at + n], "{at:x}");
        }
        assert_eq!(title.read(&file, BIG as u64 + 5, &mut [0; 4]).unwrap(), 0);
        let names: Vec<_> = title.list("content").unwrap().into_iter().collect();
        assert_eq!(names[0].0, "Long.bin");
        assert!(names[1].1.dir && names.len() == 2);
        assert!(title.info("content/none").is_none());
    }

    #[test]
    fn reads_images_in_every_container() {
        let dir = Temp::new("disc");
        let disc = disc();
        let raw = dir.0.join("a.wud");
        let packed = dir.0.join("a.wux");
        std::fs::write(&raw, &disc).unwrap();
        let wux = wux(&disc);
        assert!(wux.len() < disc.len());
        std::fs::write(&packed, wux).unwrap();
        let split = dir.0.join("split");
        std::fs::create_dir(&split).unwrap();
        for (i, part) in disc.chunks(0xc_1234).enumerate() {
            std::fs::write(split.join(format!("game_part{}.wud", i + 1)), part).unwrap();
        }
        let keys = key_file();
        for path in [&raw, &packed, &split] {
            check(&Title::open(path, keys.as_bytes()).unwrap());
        }
        let info = title_info(&packed, keys.as_bytes()).unwrap();
        assert_eq!((info.name.as_str(), info.region), ("Made up", 1));

        // The title key itself, and the disc key as a file next to the image.
        std::fs::write(dir.0.join("a.key"), DISC).unwrap();
        check(&Title::open(&raw, hex(&TITLE).as_bytes()).unwrap());
    }

    #[test]
    fn says_which_key_is_missing() {
        let dir = Temp::new("keys");
        let path = dir.0.join("b.wud");
        std::fs::write(&path, disc()).unwrap();
        let open = |keys: &[u8]| Title::open(&path, keys).err().unwrap();
        assert_eq!(open(b""), NO_KEYS);
        let other = format!("{}\n{}\n", hex(&TITLE), hex(&COMMON));
        assert_eq!(
            open(other.as_bytes()),
            "None of the 2 keys fits this Wii U disc"
        );
        assert!(open(&COMMON).contains("does not fit"));
        let missing = open(&DISC);
        assert!(missing.contains("common key is missing"), "{missing}");
        assert!(!missing.contains(&hex(&DISC)));
        std::fs::write(&path, b"short").unwrap();
        assert!(open(b"").contains("not a Wii U disc image"));
        // Many candidates are fast enough.
        let mut many: String = (0..30_000u32).map(|i| format!("{i:032x}\n")).collect();
        many += &key_file();
        assert_eq!(crate::wiiu::key_count(many.as_bytes()), 30_002);
        std::fs::write(&path, disc()).unwrap();
        check(&Title::open(&path, many.as_bytes()).unwrap());
    }

    #[test]
    fn reads_an_encrypted_package() {
        let dir = Temp::new("package");
        let (mut table, whole, hashed) = application();
        encrypt(&TITLE, [0; 16], &mut table);
        let mut tmd = vec![0; 0xb04];
        tmd[0x1df] = 3;
        for (i, (data, kind)) in [(table, 1u16), (whole, 1), (hashed, 3)].iter().enumerate() {
            let id = 0x30 + i as u32;
            std::fs::write(dir.0.join(format!("{id:08x}.app")), data).unwrap();
            tmd.extend(id.to_be_bytes());
            tmd.extend((i as u16).to_be_bytes());
            tmd.extend((kind | 0x2000).to_be_bytes());
            tmd.extend([0; 40]);
        }
        std::fs::write(dir.0.join("title.tmd"), tmd).unwrap();
        std::fs::write(dir.0.join("title.tik"), tik()).unwrap();
        check(&Title::open(&dir.0, &COMMON).unwrap());
        assert_eq!(Title::open(&dir.0, b"").err().unwrap(), NO_KEYS);
        std::fs::remove_file(dir.0.join("00000032.app")).unwrap();
        let title = Title::open(&dir.0, &COMMON).unwrap();
        let error = title.read_all("content/Sub/Big.bin", 1 << 24).unwrap_err();
        assert!(error.contains("missing"));
    }

    #[test]
    fn damaged_tables_are_refused() {
        let (table, ..) = application();
        let new =
            |d: &[u8]| Volume::new(Aes128::new(&TITLE), d, |_, _| (Place::Missing, None)).is_ok();
        assert!(new(&table));
        for len in 0..table.len() - 60 {
            assert!(!new(&table[..len]), "{len}");
        }
        for at in 0..table.len() {
            for v in [0xff, 0x80, 1, 0] {
                let mut bad = table.clone();
                bad[at] = v;
                new(&bad);
            }
        }
    }

    /// A table made by hand: kind, two words and cluster of each entry, and the names.
    fn raw_table(entries: &[[u32; 4]], names: &[u8]) -> Vec<u8> {
        let mut d = fst(&[(1, 0), (4, 1), (20, 2)], &[]);
        d.truncate(0x80);
        for v in entries.iter().flatten() {
            d.extend(v.to_be_bytes());
        }
        d.extend(names);
        d
    }

    #[test]
    fn large_tables_stay_bounded() {
        let new = |d: &[u8]| Volume::new(Aes128::new(&TITLE), d, |_, _| (Place::Missing, None));
        const DIR: u32 = 1 << 24;
        // Overlapping names without an end.
        let count = 100_000;
        let mut entries = vec![[0, 0, 0, 0]; count];
        entries[0] = [DIR, 0, count as u32, 0];
        let start = std::time::Instant::now();
        assert!(new(&raw_table(&entries, &[b'a'; 1 << 20])).is_ok());
        // Directories in each other.
        for entry in &mut entries {
            *entry = [DIR, 0, count as u32, 0];
        }
        assert!(new(&raw_table(&entries, b"name\0")).is_err());
        assert!(start.elapsed().as_secs() < 5, "{:?}", start.elapsed());
        // Directories that end before they start or behind the one they are in.
        for end in [0, 1, 4, u32::MAX] {
            let bad = [[DIR, 0, 3, 0], [DIR, 0, end, 0], [0, 0, 0, 0]];
            assert!(new(&raw_table(&bad, b"a\0")).is_err(), "{end}");
        }
        // More entries or clusters than the table has.
        for count in [0, 0x0fff_ffff, u32::MAX] {
            assert!(new(&raw_table(&[[DIR, 0, count, 0]], b"")).is_err());
        }
        let mut bad = raw_table(&[[DIR, 0, 1, 0]], b"\0");
        put(&mut bad, 8, 0x10000);
        assert!(new(&bad).is_err());
    }

    #[test]
    fn names_of_a_table_do_not_leave_it() {
        const DIR: u32 = 1 << 24;
        let names = b"..\0/x\0a/b\0c:\0\\x\0ok\0";
        let at = |name: &[u8]| names.windows(name.len()).position(|w| w == name).unwrap() as u32;
        let mut entries = vec![[DIR, 0, 7, 0]];
        for name in [&b"..\0"[..], b"/x\0", b"a/b\0", b"c:\0", b"\\x\0", b"ok\0"] {
            entries.push([at(name), 0, 1, 1]);
        }
        let table = raw_table(&entries, names);
        let new = |d: &[u8]| Volume::new(Aes128::new(&TITLE), d, |_, _| (Place::Missing, None));
        let volume = new(&table).ok().unwrap();
        let list: Vec<_> = volume.children(0).unwrap().iter().collect();
        assert_eq!(list.len(), 1);
        assert_eq!(volume.name(*list[0]), "ok");
    }

    #[test]
    fn positions_outside_the_image_are_errors() {
        const DIR: u32 = 1 << 24;
        let dir = Temp::new("positions");
        let path = dir.0.join("x.wud");
        std::fs::write(&path, vec![0; 0x40000]).unwrap();
        let image = Arc::new(Image::open(&path).unwrap());
        for cluster in 0..3 {
            for (factor, at, size) in [(u32::MAX, u32::MAX, u32::MAX), (1, 0, u32::MAX)] {
                let entries = [[DIR, 0, 2, 0], [0, at, size, cluster]];
                let mut table = raw_table(&entries, b"a\0");
                put(&mut table, 4, factor);
                let volume = Volume::new(Aes128::new(&TITLE), &table, |_, sector| {
                    (Place::Disc(image.clone(), sector.into()), None)
                });
                let volume = volume.ok().unwrap();
                let last = u64::from(size) - 100;
                assert!(volume.read(1, last, &mut [0; 200]).is_err());
                assert_eq!(volume.read(1, u64::MAX, &mut [0; 200]).unwrap(), 0);
                assert!(volume.read(1, 0, &mut vec![0; 0x100000]).is_err());
            }
        }
    }

    #[test]
    fn damaged_images_are_errors() {
        let dir = Temp::new("damage");
        let (disc, keys) = (disc(), key_file());
        let packed = wux(&disc);
        let path = dir.0.join("x.wux");
        let run = |data: &[u8]| {
            std::fs::write(&path, data).unwrap();
            let Ok(title) = Title::open(&path, keys.as_bytes()) else {
                return false;
            };
            ["code/main.rpx", "content/long.bin", "content/sub/big.bin"]
                .iter()
                .all(|p| title.read_all(p, 1 << 24).is_ok())
        };
        assert!(run(&disc) && run(&packed));
        for data in [&disc, &packed] {
            // The image ends with zeros that no file uses.
            let used = data.iter().rposition(|b| *b != 0).unwrap();
            for part in 0..24 {
                assert!(!run(&data[..used * part / 24]), "{part}");
            }
        }
        for at in (0..32 + 80 * 4).step_by(4) {
            for v in [0, 1, 0x7fff_ffff, u32::MAX] {
                let mut bad = packed.clone();
                bad[at..at + 4].copy_from_slice(&v.to_le_bytes());
                run(&bad);
            }
        }
        // Bits in the tables and the plain headers of both partitions.
        for sector in [3, 5, 6, 10, 11] {
            for i in 0..100 {
                let mut bad = disc.clone();
                let offset = if sector == 3 && i > 50 { 0x800 } else { 0 };
                bad[sector * SECTOR as usize + offset + i * 5] ^= 1 << (i % 8);
                run(&bad);
            }
        }
        // Counts and positions in the partition table.
        for at in [0x1c, 0x820, 0x8a0] {
            for v in [0, 1, 0xf0, 0x1000, 0x0200_0001, u32::MAX] {
                let mut table = disc[TABLE as usize..][..SECTOR as usize].to_vec();
                cbc_decrypt(&Aes128::new(&DISC), &[0; 16], &mut table);
                put(&mut table, at, v);
                encrypt(&DISC, [0; 16], &mut table);
                let mut bad = disc.clone();
                bad[TABLE as usize..][..SECTOR as usize].copy_from_slice(&table);
                // The table has space for 240 partitions.
                let fits = at == 0x1c && v == 0xf0;
                assert_eq!(run(&bad), fits, "{at:x} {v:x}");
            }
        }
    }

    #[test]
    fn a_damaged_partition_does_not_hide_the_next() {
        let dir = Temp::new("second");
        let path = dir.0.join("x.wud");
        let mut disc = disc();
        let at = TABLE as usize;
        let mut table = disc[at..at + SECTOR as usize].to_vec();
        cbc_decrypt(&Aes128::new(&DISC), &[0; 16], &mut table);
        // The first of three points at sectors without a header.
        table.copy_within(0x880..0x900, 0x900);
        put(&mut table, 0x8a0, 70);
        put(&mut table, 0x1c, 3);
        encrypt(&DISC, [0; 16], &mut table);
        disc[at..at + SECTOR as usize].copy_from_slice(&table);
        std::fs::write(&path, disc).unwrap();
        check(&Title::open(&path, key_file().as_bytes()).unwrap());
    }

    #[test]
    fn games_come_before_other_titles_of_a_disc() {
        let name = |name: &str| Partition {
            name: name.into(),
            start: 0,
        };
        let list = [
            "SI",
            "GM0005000E10101000",
            "GM0005000210101100",
            "GM0005000C10101000",
            "UP0005001B10101200",
            "GM0005000010101000",
        ]
        .map(name);
        let ids: Vec<_> = applications(&list).iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, [0x0005_0000_1010_1000, 0x0005_0002_1010_1100]);
    }

    /// Every way to cut a file into reads gives the same bytes.
    #[test]
    fn reads_of_any_size_agree() {
        let len = 40 * (BLOCK - HASHES) + 321;
        let data = pattern(len, 91);
        for (mode, first) in [
            (Mode::Files, 0x20000u32),
            (Mode::Whole, 0x1230),
            (Mode::Hashed, 0x1230),
        ] {
            let dir = Temp::new(&format!("cuts-{mode:?}"));
            let path = dir.0.join("x");
            let mut plain = vec![
                0;
                if mode == Mode::Files {
                    0
                } else {
                    first as usize
                }
            ];
            plain.extend(&data);
            let stored = if mode == Mode::Hashed {
                hashed(&plain, &TITLE)
            } else {
                let mut iv = [0; 16];
                if mode == Mode::Files {
                    iv[15] = 2;
                }
                encrypt(&TITLE, iv, &mut plain);
                let front = if mode == Mode::Files { first } else { 0 };
                [vec![0; front as usize], plain].concat()
            };
            std::fs::write(&path, stored).unwrap();
            let entries = [[1 << 24, 0, 2, 0], [0, first / 16, len as u32, 0]];
            let mut table = raw_table(&entries, b"a\0");
            put(&mut table, 4, 16);
            let open = || {
                let place = |_, _| (Place::File(File::open(&path).unwrap()), Some(mode));
                Volume::new(Aes128::new(&TITLE), &table, place)
                    .ok()
                    .unwrap()
            };
            let mut volume = open();
            let mut seed = 1u32;
            for i in 0..300 {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                let at = (seed >> 8) as usize % len;
                let size = (seed >> 3) as usize % [40, 0x3000, 0x30000, 3 << 20][i % 4];
                let mut out = vec![0; size];
                let n = volume.read(1, at as u64, &mut out).unwrap();
                assert_eq!(n, size.min(len - at));
                assert!(out[..n] == data[at..at + n], "{mode:?} {at:x} {size:x}");
                if i % 50 == 49 {
                    volume = open();
                }
            }
            let cache = volume.cache.lock().unwrap();
            assert!(cache.blocks.len() <= CACHED);
        }
    }

    /// GCX_WIIU_SPEED is a folder for a synthetic file of 1 GiB, which is removed again.
    #[test]
    #[ignore = "set GCX_WIIU_SPEED"]
    fn sequential_speed() {
        let folder = PathBuf::from(std::env::var_os("GCX_WIIU_SPEED").expect("GCX_WIIU_SPEED"));
        let path = folder.join("gcxu-speed.bin");
        let size = 1usize << 30;
        std::fs::write(&path, pattern(size, 7)).unwrap();
        for mode in [Mode::Files, Mode::Whole, Mode::Hashed] {
            for step in [0x1000, 0x8000, 0x40000, 0x400000] {
                let data = size as u64 / BLOCK as u64 * (BLOCK - HASHES) as u64;
                let entries = [[1 << 24, 0, 2, 0], [0, 0, data as u32, 0]];
                let table = raw_table(&entries, b"a\0");
                let place = |_, _| (Place::File(File::open(&path).unwrap()), Some(mode));
                let volume = Volume::new(Aes128::new(&TITLE), &table, place)
                    .ok()
                    .unwrap();
                let mut out = vec![0; step];
                let (mut at, mut worst) = (0, 0f64);
                let start = std::time::Instant::now();
                while at < data {
                    let one = std::time::Instant::now();
                    at += volume.read(1, at, &mut out).unwrap() as u64;
                    worst = worst.max(one.elapsed().as_secs_f64());
                }
                let time = start.elapsed().as_secs_f64();
                println!(
                    "{mode:?} reads of {step:#x}: {:.0} MB/s, longest {:.2} ms",
                    data as f64 / 1e6 / time,
                    worst * 1e3
                );
            }
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// GCX_WIIU_DISC is an image and GCX_WIIU_KEYS the key file of its owner. Both are
    /// only read. The keys are never shown.
    #[test]
    #[ignore = "set GCX_WIIU_DISC and GCX_WIIU_KEYS"]
    fn reads_owner_disc() {
        let path = PathBuf::from(std::env::var_os("GCX_WIIU_DISC").expect("GCX_WIIU_DISC"));
        let keys = std::env::var_os("GCX_WIIU_KEYS").expect("GCX_WIIU_KEYS");
        let keys = std::fs::read(keys).expect("key file");
        println!("{} keys", crate::wiiu::key_count(&keys));
        let start = std::time::Instant::now();
        let volume = match open_image(&path, &keys) {
            Ok(v) => v,
            Err(e) => panic!("{e}"),
        };
        println!("open {:?}, {} files", start.elapsed(), volume.nodes.len());
        for (i, c) in volume.clusters.iter().enumerate() {
            let files = volume.nodes.iter().filter(|n| usize::from(n.cluster) == i);
            println!("cluster {i} {:?} {} files", c.mode, files.count());
            if c.mode != Mode::Hashed {
                continue;
            }
            // Every hash has to fit its data.
            for block in [0, 1, 15, 16, 17] {
                let mut raw = vec![0; BLOCK];
                if c.read(block * BLOCK as u64, &mut raw).is_err() {
                    break;
                }
                cbc_decrypt(&volume.key, &[0; 16], &mut raw[..HASHES]);
                let Ok(data) = volume.block(i as u16, 0, block, 1) else {
                    break;
                };
                let own = &raw[block as usize % 16 * 20..][..20];
                println!("  block {block}: {}", sha1(&data) == own);
            }
        }
        let mut out = vec![0; 8 << 20];
        let (mut bytes, start) = (0, std::time::Instant::now());
        for i in 0..volume.nodes.len() as u32 {
            let size = volume.nodes[i as usize].size as usize;
            if !volume.nodes[i as usize].dir && bytes < 1 << 30 {
                bytes += volume.read(i, 0, &mut out[..size.min(8 << 20)]).unwrap();
            }
        }
        let time = start.elapsed().as_secs_f64();
        println!("{:.0} MB/s", bytes as f64 / 1e6 / time);
    }
}
