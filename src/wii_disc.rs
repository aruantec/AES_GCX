//! Read-only access to Wii disc images stored as raw ISO, WBFS or CISO.
//!
//! Only the outer container is interpreted. Logical disc bytes, partition data
//! included, are returned exactly as stored: no keys, decryption, hash checks or
//! protection handling. Blocks a container omits read as zeros.
//!
//! Disc header magic and disc sizes: https://wiibrew.org/wiki/Wii_disc
//! Container layouts below were confirmed by read-only inspection of owner files.
//! - ISO: the logical offset is the file offset.
//! - WBFS: the first header sector holds "WBFS", the header sector count (BE u32),
//!   log2 of the header sector size, log2 of the WBFS block size and, from byte 12,
//!   one byte per disc slot (nonzero = used). Slot i's disc info starts one header
//!   sector in, plus i times the info size. It holds a 0x100-byte copy of the disc
//!   header and one BE u16 per block covering 2 * 143432 Wii sectors, rounded up to
//!   whole header sectors. Zero marks an absent block, otherwise the value is the
//!   block index within the file. Files named .wbf1, .wbf2 ... continue a .wbfs file.
//! - CISO: "CISO", the block size (LE u32), then one presence byte per block up to
//!   offset 0x8000. Present blocks follow in logical order from offset 0x8000.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Length of the disc header returned by [`WiiDisc::header`].
pub const HEADER_LEN: usize = 0x440;
/// Single-layer Wii disc size in bytes.
pub const SINGLE_LAYER_LEN: u64 = 143_432 * 0x8000;
/// Dual-layer Wii disc size in bytes.
pub const DUAL_LAYER_LEN: u64 = 259_740 * 0x8000;

const WII_MAGIC: u32 = 0x5D1C_9EA3;
const WII_SECTOR_SHIFT: u32 = 15;
const WBFS_DISC_SECTORS: u64 = 143_432 * 2;
const WBFS_HEADER_COPY: usize = 0x100;
const CISO_HEADER_LEN: usize = 0x8000;
const CISO_MAP_OFFSET: usize = 8;
const MAX_SPLIT_PARTS: u32 = 99;

/// Container format detected by [`WiiDisc::open`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    Iso,
    Wbfs,
    Ciso,
}

/// A Wii disc image addressed by logical disc byte offsets.
pub struct WiiDisc {
    parts: Parts,
    map: Map,
    container: Container,
    size: u64,
    header: [u8; HEADER_LEN],
}

enum Map {
    Direct,
    Blocks {
        block_len: u64,
        blocks: Vec<Option<u64>>,
    },
}

impl WiiDisc {
    /// Opens an ISO, WBFS (with any .wbf1... continuation files) or CISO image.
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut parts = Parts::open(&part_paths(path)?)?;
        let name = path.display();
        if parts.total < 4 {
            return Err(format!("{name}: too small for a Wii disc image"));
        }
        let mut magic = [0u8; 4];
        parts.read(0, &mut magic)?;
        let (container, map, size) = match &magic {
            b"WBFS" => {
                let (map, size) = wbfs_map(&mut parts).map_err(|e| format!("{name}: {e}"))?;
                (Container::Wbfs, map, size)
            }
            b"CISO" => {
                let (map, size) = ciso_map(&mut parts).map_err(|e| format!("{name}: {e}"))?;
                (Container::Ciso, map, size)
            }
            _ => (Container::Iso, Map::Direct, parts.total),
        };
        if size < HEADER_LEN as u64 {
            return Err(format!("{name}: too small for a Wii disc header"));
        }
        let mut disc = Self {
            parts,
            map,
            container,
            size,
            header: [0; HEADER_LEN],
        };
        let mut header = [0u8; HEADER_LEN];
        disc.read_at(0, &mut header)?;
        if u32::from_be_bytes([header[0x18], header[0x19], header[0x1A], header[0x1B]]) != WII_MAGIC
        {
            return Err(format!("{name}: no Wii disc magic at offset 0x18"));
        }
        disc.header = header;
        Ok(disc)
    }

    /// Reads logical disc bytes. Blocks absent from the container read as zeros.
    pub fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<(), String> {
        let size = self.size;
        offset
            .checked_add(out.len() as u64)
            .filter(|&end| end <= size)
            .ok_or_else(|| {
                format!(
                    "disc read {offset:#x}+{:#x} is past the disc end {size:#x}",
                    out.len()
                )
            })?;
        match &self.map {
            Map::Direct => self.parts.read(offset, out),
            Map::Blocks { block_len, blocks } => {
                let block_len = *block_len;
                let mut done = 0usize;
                while done < out.len() {
                    let pos = offset + done as u64;
                    let within = pos % block_len;
                    let n = (block_len - within).min((out.len() - done) as u64) as usize;
                    let chunk = &mut out[done..done + n];
                    match usize::try_from(pos / block_len)
                        .ok()
                        .and_then(|index| blocks.get(index).copied().flatten())
                    {
                        Some(at) => self.parts.read(at + within, chunk)?,
                        None => chunk.fill(0),
                    }
                    done += n;
                }
                Ok(())
            }
        }
    }

    /// The first 0x440 logical disc bytes.
    pub fn header(&self) -> &[u8; HEADER_LEN] {
        &self.header
    }

    /// Addressable logical size. For WBFS and CISO this is the single- or
    /// dual-layer disc size that holds every stored block.
    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn container(&self) -> Container {
        self.container
    }
}

fn part_paths(path: &Path) -> Result<Vec<PathBuf>, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default();
    let lower = ext.to_ascii_lowercase();
    if lower == "wbfs" {
        let stem = if ext == lower { "wbf" } else { "WBF" };
        let mut paths = vec![path.to_path_buf()];
        for n in 1..=MAX_SPLIT_PARTS {
            let next = path.with_extension(format!("{stem}{n}"));
            if !next.is_file() {
                break;
            }
            paths.push(next);
        }
        return Ok(paths);
    }
    if lower.len() > 3 && lower.starts_with("wbf") && lower[3..].bytes().all(|b| b.is_ascii_digit())
    {
        return Err(format!(
            "{} is a WBFS continuation part; open the matching .wbfs file",
            path.display()
        ));
    }
    Ok(vec![path.to_path_buf()])
}

fn wbfs_map(parts: &mut Parts) -> Result<(Map, u64), String> {
    let mut head = [0u8; 12];
    parts.read(0, &mut head)?;
    let hd_shift = u32::from(head[8]);
    let block_shift = u32::from(head[9]);
    if !(9..=16).contains(&hd_shift)
        || !(WII_SECTOR_SHIFT..=30).contains(&block_shift)
        || block_shift < hd_shift
    {
        return Err(format!(
            "unsupported WBFS sector sizes 2^{hd_shift} and 2^{block_shift}"
        ));
    }
    let hd_len = 1u64 << hd_shift;
    let block_len = 1u64 << block_shift;
    let entries = WBFS_DISC_SECTORS >> (block_shift - WII_SECTOR_SHIFT);
    let info_len = (WBFS_HEADER_COPY as u64 + entries * 2).next_multiple_of(hd_len);
    let mut slots = vec![0u8; (hd_len - 12) as usize];
    parts.read(12, &mut slots)?;
    let slot = slots
        .iter()
        .position(|&used| used != 0)
        .ok_or("WBFS file contains no disc")?;
    let info_at = hd_len + slot as u64 * info_len;
    let mut table = vec![0u8; entries as usize * 2];
    parts.read(info_at + WBFS_HEADER_COPY as u64, &mut table)?;
    let mut blocks = Vec::with_capacity(entries as usize);
    let mut used_end = 0;
    for (i, pair) in table.chunks_exact(2).enumerate() {
        let index = u16::from_be_bytes([pair[0], pair[1]]);
        if index == 0 {
            blocks.push(None);
            continue;
        }
        let at = u64::from(index) * block_len;
        if at >= parts.total {
            let hint = if parts.count() == 1 {
                " (missing .wbf1 continuation file?)"
            } else {
                ""
            };
            return Err(format!(
                "WBFS block {i} is stored at {at:#x}, past the container end {:#x}{hint}",
                parts.total
            ));
        }
        blocks.push(Some(at));
        used_end = (i as u64 + 1) * block_len;
    }
    let size = nominal_size(used_end, entries * block_len);
    Ok((Map::Blocks { block_len, blocks }, size))
}

fn ciso_map(parts: &mut Parts) -> Result<(Map, u64), String> {
    if parts.total < CISO_HEADER_LEN as u64 {
        return Err("truncated CISO header".into());
    }
    let mut head = vec![0u8; CISO_HEADER_LEN];
    parts.read(0, &mut head)?;
    let block_len = u64::from(u32::from_le_bytes([head[4], head[5], head[6], head[7]]));
    if block_len == 0 || block_len > 1 << 30 {
        return Err(format!("unsupported CISO block size {block_len:#x}"));
    }
    let flags = &head[CISO_MAP_OFFSET..];
    let mut blocks = Vec::with_capacity(flags.len());
    let mut next = CISO_HEADER_LEN as u64;
    let mut used_end = 0;
    for (i, &flag) in flags.iter().enumerate() {
        if flag == 0 {
            blocks.push(None);
            continue;
        }
        if next >= parts.total {
            return Err(format!(
                "CISO block {i} is stored at {next:#x}, past the container end {:#x}",
                parts.total
            ));
        }
        blocks.push(Some(next));
        next += block_len;
        used_end = (i as u64 + 1) * block_len;
    }
    let size = nominal_size(used_end, flags.len() as u64 * block_len);
    Ok((Map::Blocks { block_len, blocks }, size))
}

/// Smallest standard disc size holding every stored block, limited to the
/// container's address range.
fn nominal_size(used_end: u64, capacity: u64) -> u64 {
    let size = if used_end <= SINGLE_LAYER_LEN {
        SINGLE_LAYER_LEN
    } else if used_end <= DUAL_LAYER_LEN {
        DUAL_LAYER_LEN
    } else {
        used_end
    };
    size.min(capacity)
}

struct Part {
    file: File,
    path: PathBuf,
    start: u64,
    len: u64,
}

/// Container files read as one concatenated byte range.
struct Parts {
    parts: Vec<Part>,
    total: u64,
}

impl Parts {
    fn open(paths: &[PathBuf]) -> Result<Self, String> {
        let mut parts = Vec::with_capacity(paths.len());
        let mut total = 0u64;
        for path in paths {
            let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let len = file
                .metadata()
                .map_err(|e| format!("{}: {e}", path.display()))?
                .len();
            parts.push(Part {
                file,
                path: path.clone(),
                start: total,
                len,
            });
            total = total
                .checked_add(len)
                .ok_or("container parts are too large")?;
        }
        Ok(Self { parts, total })
    }

    fn count(&self) -> usize {
        self.parts.len()
    }

    fn read(&mut self, offset: u64, out: &mut [u8]) -> Result<(), String> {
        let total = self.total;
        offset
            .checked_add(out.len() as u64)
            .filter(|&end| end <= total)
            .ok_or_else(|| {
                format!(
                    "container read {offset:#x}+{:#x} is past the container end {total:#x}",
                    out.len()
                )
            })?;
        let mut done = 0usize;
        while done < out.len() {
            let pos = offset + done as u64;
            let part = self
                .parts
                .iter_mut()
                .find(|part| pos < part.start + part.len)
                .ok_or("container offset not found")?;
            let within = pos - part.start;
            let n = (part.len - within).min((out.len() - done) as u64) as usize;
            part.file
                .seek(SeekFrom::Start(within))
                .and_then(|_| part.file.read_exact(&mut out[done..done + n]))
                .map_err(|e| format!("{}: {e}", part.path.display()))?;
            done += n;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let dir = std::env::temp_dir().join(format!(
                "gcx-wii-disc-{}-{tag}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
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

    fn pattern(offset: u64) -> u8 {
        ((offset.wrapping_mul(0x9E37_79B9) >> 11) ^ offset) as u8
    }

    /// Synthetic logical disc: a Wii header, patterned bytes, `absent` blocks zeroed.
    fn logical(len: usize, block_len: usize, absent: &[usize]) -> Vec<u8> {
        let mut disc: Vec<u8> = (0..len as u64).map(pattern).collect();
        disc[..HEADER_LEN].fill(0);
        disc[..6].copy_from_slice(b"ZTST01");
        disc[0x18..0x1C].copy_from_slice(&WII_MAGIC.to_be_bytes());
        disc[0x20..0x2E].copy_from_slice(b"SYNTHETIC DISC");
        for &block in absent {
            disc[block * block_len..(block + 1) * block_len].fill(0);
        }
        disc
    }

    fn assert_span(disc: &mut WiiDisc, expected: &[u8], at: usize, n: usize) {
        let mut buf = vec![0xA5; n];
        disc.read_at(at as u64, &mut buf).unwrap();
        let want: Vec<u8> = (at..at + n)
            .map(|o| expected.get(o).copied().unwrap_or(0))
            .collect();
        assert!(buf == want, "span {at:#x}+{n:#x} differs");
    }

    /// WBFS image holding `disc` in `slot`; logical block i is stored at file
    /// block `placement[i]`, zero meaning absent.
    fn wbfs_image(
        disc: &[u8],
        hd_shift: u8,
        block_shift: u8,
        slot: usize,
        placement: &[u16],
    ) -> Vec<u8> {
        let hd_len = 1usize << hd_shift;
        let block_len = 1usize << block_shift;
        let entries = (WBFS_DISC_SECTORS >> (u32::from(block_shift) - WII_SECTOR_SHIFT)) as usize;
        let info_len = (WBFS_HEADER_COPY + entries * 2).next_multiple_of(hd_len);
        let info = hd_len + slot * info_len;
        let first = placement.iter().filter(|&&p| p != 0).min().unwrap();
        assert!(info + info_len <= usize::from(*first) * block_len);
        let last = usize::from(*placement.iter().max().unwrap());
        let mut image = vec![0u8; (last + 1) * block_len];
        image[..4].copy_from_slice(b"WBFS");
        let sectors = (image.len() / hd_len) as u32;
        image[4..8].copy_from_slice(&sectors.to_be_bytes());
        image[8] = hd_shift;
        image[9] = block_shift;
        image[12 + slot] = 1;
        image[info..info + WBFS_HEADER_COPY].copy_from_slice(&disc[..WBFS_HEADER_COPY]);
        for (i, &at) in placement.iter().enumerate() {
            let entry = info + WBFS_HEADER_COPY + 2 * i;
            image[entry..entry + 2].copy_from_slice(&at.to_be_bytes());
            if at != 0 {
                let src = &disc[i * block_len..((i + 1) * block_len).min(disc.len())];
                let dst = usize::from(at) * block_len;
                image[dst..dst + src.len()].copy_from_slice(src);
            }
        }
        image
    }

    const WBFS_BLOCK: usize = 0x20000;

    fn wbfs_case() -> (Vec<u8>, Vec<u8>) {
        // Slot 1 disc info ends at 0x46600, so file blocks 3 and up hold data.
        let disc = logical(4 * WBFS_BLOCK, WBFS_BLOCK, &[1]);
        let image = wbfs_image(&disc, 9, 17, 1, &[3, 0, 5, 4]);
        (disc, image)
    }

    fn check_wbfs(disc: &mut WiiDisc, expected: &[u8]) {
        assert_eq!(disc.container(), Container::Wbfs);
        assert_eq!(disc.size(), SINGLE_LAYER_LEN);
        assert_eq!(disc.header()[..], expected[..HEADER_LEN]);
        for (at, n) in [
            (0, expected.len()),
            (0x1FFF0, 0x40020),
            (0x5FFFF, 2),
            (0x7FF00, 0x200),
        ] {
            assert_span(disc, expected, at, n);
        }
        let end = disc.size();
        assert!(disc.read_at(end - 4, &mut [0; 4]).is_ok());
        assert!(disc.read_at(end - 4, &mut [0; 5]).is_err());
        assert!(disc.read_at(end, &mut []).is_ok());
    }

    #[test]
    fn iso_maps_offsets_directly() {
        let dir = TempDir::new("iso");
        let expected = logical(0x30000, 0x8000, &[]);
        let path = dir.write("game.iso", &expected);
        let mut disc = WiiDisc::open(&path).unwrap();
        assert_eq!(disc.container(), Container::Iso);
        assert_eq!(disc.size(), expected.len() as u64);
        assert_eq!(disc.header()[..], expected[..HEADER_LEN]);
        for (at, n) in [(0, expected.len()), (0x123, 0x4567), (0x2FFFF, 1)] {
            assert_span(&mut disc, &expected, at, n);
        }
        assert!(disc.read_at(0x2FFFF, &mut [0; 2]).is_err());
        assert!(disc.read_at(u64::MAX, &mut [0; 1]).is_err());
    }

    #[test]
    fn wbfs_maps_blocks_from_used_slot() {
        let dir = TempDir::new("wbfs");
        let (expected, image) = wbfs_case();
        let path = dir.write("game.wbfs", &image);
        let mut disc = WiiDisc::open(&path).unwrap();
        check_wbfs(&mut disc, &expected);
    }

    #[test]
    fn wbfs_reads_across_continuation_files() {
        let dir = TempDir::new("wbfs-split");
        let (expected, image) = wbfs_case();
        let (a, b) = (0x50000 + 123, 0x90000 + 7);
        let path = dir.write("game.wbfs", &image[..a]);
        dir.write("game.wbf1", &image[a..b]);
        dir.write("game.wbf2", &image[b..]);
        let mut disc = WiiDisc::open(&path).unwrap();
        check_wbfs(&mut disc, &expected);
        let err = WiiDisc::open(&dir.0.join("game.wbf1")).err().unwrap();
        assert!(err.contains("continuation"), "{err}");
    }

    #[test]
    fn wbfs_reports_missing_continuation() {
        let dir = TempDir::new("wbfs-missing");
        let (_, image) = wbfs_case();
        let path = dir.write("game.wbfs", &image[..0x70000]);
        let err = WiiDisc::open(&path).err().unwrap();
        assert!(err.contains("missing .wbf1"), "{err}");
    }

    #[test]
    fn ciso_maps_present_blocks_in_order() {
        let dir = TempDir::new("ciso");
        let block = 0x8000;
        let expected = logical(4 * block, block, &[1]);
        let mut image = vec![0u8; CISO_HEADER_LEN];
        image[..4].copy_from_slice(b"CISO");
        image[4..8].copy_from_slice(&(block as u32).to_le_bytes());
        image[CISO_MAP_OFFSET..CISO_MAP_OFFSET + 4].copy_from_slice(&[1, 0, 1, 1]);
        for index in [0, 2, 3] {
            image.extend_from_slice(&expected[index * block..(index + 1) * block]);
        }
        let path = dir.write("game.ciso", &image);
        let mut disc = WiiDisc::open(&path).unwrap();
        assert_eq!(disc.container(), Container::Ciso);
        assert_eq!(
            disc.size(),
            (CISO_HEADER_LEN - CISO_MAP_OFFSET) as u64 * 0x8000
        );
        assert_eq!(disc.header()[..], expected[..HEADER_LEN]);
        for (at, n) in [
            (0, 4 * block),
            (0x7FF0, 0x8020),
            (0xFFFF, 0x10002),
            (0x1FFFF, 0x100),
        ] {
            assert_span(&mut disc, &expected, at, n);
        }
        let truncated = dir.write("short.ciso", &image[..CISO_HEADER_LEN + block]);
        let err = WiiDisc::open(&truncated).err().unwrap();
        assert!(err.contains("past the container end"), "{err}");
    }

    #[test]
    fn rejects_non_wii_and_malformed_containers() {
        let dir = TempDir::new("reject");
        let plain = dir.write("plain.iso", &vec![0u8; 0x1000]);
        assert!(WiiDisc::open(&plain).err().unwrap().contains("magic"));
        let tiny = dir.write("tiny.iso", &[0u8; 3]);
        assert!(WiiDisc::open(&tiny).is_err());
        let short = dir.write("short.iso", &logical(0x8000, 0x8000, &[])[..0x400]);
        assert!(WiiDisc::open(&short).is_err());

        let (_, image) = wbfs_case();
        let mut bad_shift = image.clone();
        bad_shift[9] = 8;
        let path = dir.write("shift.wbfs", &bad_shift);
        assert!(WiiDisc::open(&path).err().unwrap().contains("sector sizes"));
        let mut no_disc = image;
        no_disc[12..512].fill(0);
        let path = dir.write("empty.wbfs", &no_disc);
        assert!(WiiDisc::open(&path).err().unwrap().contains("no disc"));

        let mut ciso = vec![0u8; CISO_HEADER_LEN];
        ciso[..4].copy_from_slice(b"CISO");
        let path = dir.write("zero.ciso", &ciso);
        assert!(WiiDisc::open(&path).err().unwrap().contains("block size"));
    }

    /// Optional owner media check: GCX_WII_DISCS lists image paths. Reads the
    /// partition table and the first partition's ticket signature type through
    /// the container mapping. No partition data is decrypted.
    #[test]
    #[ignore]
    fn owner_media_partition_table() {
        let Some(list) = std::env::var_os("GCX_WII_DISCS") else {
            return;
        };
        for path in std::env::split_paths(&list) {
            let mut disc = WiiDisc::open(&path).unwrap();
            let mut table = [0u8; 8];
            disc.read_at(0x40000, &mut table).unwrap();
            let count = u32::from_be_bytes(table[..4].try_into().unwrap());
            let entries = u64::from(u32::from_be_bytes(table[4..].try_into().unwrap())) << 2;
            assert!(count >= 1, "{}: no partitions", path.display());
            let mut entry = [0u8; 4];
            disc.read_at(entries, &mut entry).unwrap();
            let partition = u64::from(u32::from_be_bytes(entry)) << 2;
            let mut signature = [0u8; 4];
            disc.read_at(partition, &mut signature).unwrap();
            assert_eq!(
                u32::from_be_bytes(signature),
                0x0001_0001,
                "{}: partition at {partition:#x}",
                path.display()
            );
            println!(
                "{} {:?} id {} size {:#x} partition {partition:#x}",
                path.display(),
                disc.container(),
                String::from_utf8_lossy(&disc.header()[..6]),
                disc.size()
            );
        }
    }
}
