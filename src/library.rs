//! The specialized shaders of a game from one session to the next.
//!
//! The file lists settings of the graphics chip: the state of a pipeline and the bits of a
//! draw program that `shape.rs` turns into constants. It has no code, textures or other
//! data of the game. At the next start these shaders compile while the console starts, so
//! that the first draw finds them. Nothing here changes the picture.
use bincode::Options;
use std::{io::Read, path::Path, sync::Mutex};

/// Changes with the layout of the file.
const MAGIC: &[u8; 8] = b"GCXSHP\x01\0";
const FILE_LIMIT: u64 = 16 << 20;
/// Most entries of a file, and the sessions after which something unused is left out.
pub(crate) const MOST: usize = 2048;
pub(crate) const SESSIONS: u32 = 40;

/// Sessions without use, the state of the pipeline, and masks and values of the program.
pub(crate) type Entry = (u32, u32, Vec<(u32, u32)>);

fn options() -> impl Options {
    bincode::DefaultOptions::new().with_limit(FILE_LIMIT)
}

/// The list of earlier sessions, or nothing if the file is missing or damaged.
pub(crate) fn read(path: &Path) -> Vec<Entry> {
    let mut data = Vec::new();
    let Ok(file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    if file.take(FILE_LIMIT + 1).read_to_end(&mut data).is_err() {
        return Vec::new();
    }
    let Some((body, check)) = data.split_last_chunk::<4>() else {
        return Vec::new();
    };
    match body.strip_prefix(MAGIC) {
        Some(list) if crc32fast::hash(body).to_le_bytes() == *check => {
            options().deserialize(list).unwrap_or_default()
        }
        _ => Vec::new(),
    }
}

pub(crate) fn write(path: &Path, list: &[Entry]) -> Result<(), String> {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock();
    let mut data = MAGIC.to_vec();
    options()
        .serialize_into(&mut data, list)
        .map_err(|e| e.to_string())?;
    data.extend(crc32fast::hash(&data).to_le_bytes());
    // Another process or a crash never sees half a file.
    let part = path.with_extension(format!("{}.part", std::process::id()));
    let done = std::fs::create_dir_all(path.parent().unwrap_or(Path::new(".")))
        .and_then(|_| std::fs::write(&part, &data))
        .and_then(|_| std::fs::rename(&part, path));
    if done.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    done.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_an_intact_file_is_read() {
        let dir = std::env::temp_dir().join(format!("gcx-library-{}", std::process::id()));
        let path = dir.join("new").join("game.shapes");
        assert!(read(&path).is_empty());
        let list = vec![
            (3, 0x6017, vec![(!0, 7), (0, 0), (!31, 32)]),
            (0, 1, vec![]),
        ];
        write(&path, &list).unwrap();
        assert_eq!(read(&path), list);
        let good = std::fs::read(&path).unwrap();
        for i in 0..good.len() {
            let mut bad = good.clone();
            bad[i] ^= 4;
            std::fs::write(&path, &bad).unwrap();
            assert!(read(&path).is_empty(), "byte {i}");
            std::fs::write(&path, &good[..i]).unwrap();
            assert!(read(&path).is_empty(), "{i} bytes");
        }
        // Nothing is left behind.
        write(&path, &list).unwrap();
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            1
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
