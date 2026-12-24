//! wgpu Metal has no serializable pipeline bytes. Reuse actual pipelines on
//! the same device, and rebuild previously used variants from bounded data
//! on a new device. Never load shader source or executable bytes from disk.
use super::*;
use crate::material::{HEADER, WORDS, program_words};
use std::path::PathBuf;

type Variant = (Key, Option<Arc<shape::Shape>>);
#[derive(Default)]
struct Live {
    device: Option<Device>,
    entries: HashMap<Variant, RenderPipeline>,
}
static LIVE: OnceLock<Mutex<Live>> = OnceLock::new();
fn live() -> std::sync::MutexGuard<'static, Live> {
    LIVE.get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

pub(super) fn compile(shared: &Shared, draw: Draw) -> RenderPipeline {
    let shape =
        (draw.shape != 0).then(|| shared.shapes.lock().unwrap()[draw.shape as usize - 1].clone());
    let variant = (draw.key, shape);
    {
        let cache = live();
        if cache.device.as_ref() == Some(&shared.device)
            && let Some(p) = cache.entries.get(&variant)
        {
            return p.clone();
        }
    }
    let p = shared.compile(draw);
    let mut cache = live();
    if cache.device.as_ref() != Some(&shared.device) {
        cache.entries.clear();
        cache.device = Some(shared.device.clone());
    }
    if cache.entries.len() < 256 {
        cache.entries.insert(variant, p.clone());
    }
    p
}

pub(super) fn path(id: u32) -> Option<PathBuf> {
    let root = std::env::var_os("GCX_JIT_CACHE")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Caches/AES_Oxide/GCX"))
        })?;
    Some(root.join(format!("metal-v1/{id:08x}.bin")))
}

const LIMIT: usize = 128;
const MAX_BYTES: usize = LIMIT * (WORDS + 2) * 4;
fn decode(mut data: &[u8]) -> Option<Vec<(Key, Vec<u32>)>> {
    let mut entries = Vec::new();
    if data.len() > MAX_BYTES {
        return None;
    }
    while !data.is_empty() {
        let key = u32::from_le_bytes(data.get(..4)?.try_into().ok()?);
        let len = u32::from_le_bytes(data.get(4..8)?.try_into().ok()?) as usize;
        if key >= 1 << 21 || len > WORDS || entries.len() >= LIMIT {
            return None;
        }
        let m: Vec<_> = data
            .get(8..8 + 4 * len)?
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        if len != 0 && (len < HEADER || m[7] > 16 || program_words(&m) != len) {
            return None;
        }
        entries.push((Key(key), m));
        data = &data[8 + 4 * len..];
    }
    Some(entries)
}
pub(super) fn restore(id: u32, shapes: &mut shape::Shapes, state: &mut State) -> Option<()> {
    use std::io::Read;
    let mut data = Vec::new();
    std::fs::File::open(path(id)?)
        .ok()?
        .take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut data)
        .ok()?;
    let entries = decode(&data)?;
    if std::env::var_os("GCX_CACHE_LOG").is_some() {
        eprintln!("GCX Metal restored {} pipeline recipes", entries.len());
    }
    for (key, m) in entries {
        let shape = if m.is_empty() { 0 } else { shapes.number(&m) };
        let draw = Draw { key, shape };
        if let std::collections::hash_map::Entry::Vacant(slot) = state.all.entry(draw) {
            slot.insert(None);
            if shape == 0 {
                state.queue.push_back(draw);
            } else {
                state.wanted.push(Wanted {
                    draw,
                    long: true,
                    pixels: 0,
                });
            }
        }
    }
    Some(())
}
pub(super) fn save(p: &Pipelines) -> Option<()> {
    let file = path(p.game_id)?;
    let mut data = Vec::new();
    let shapes = p.shared.shapes.lock().ok()?;
    for draw in p
        .ready
        .keys()
        .filter(|d| d.shape != 0)
        .chain(p.ready.keys().filter(|d| d.shape == 0))
        .take(LIMIT)
    {
        let shape: &shape::Shape = if draw.shape == 0 {
            &[]
        } else {
            shapes.get(draw.shape as usize - 1)?
        };
        data.extend(draw.key.0.to_le_bytes());
        data.extend((shape.len() as u32).to_le_bytes());
        for (i, &(mask, v)) in shape.iter().enumerate() {
            // A dynamic alpha reference can be the only nonzero bit.
            let v = if i == 6 && mask == !0xffff && v == 0 {
                1
            } else {
                v
            };
            data.extend(v.to_le_bytes());
        }
    }
    drop(shapes);
    if data.is_empty() {
        return None;
    }
    // A short replay should not evict shaders from later scenes.
    use std::io::Read;
    let mut previous = Vec::new();
    if let Ok(f) = std::fs::File::open(&file)
        && f.take(MAX_BYTES as u64 + 1)
            .read_to_end(&mut previous)
            .is_ok()
        && let Some(old) = decode(&previous)
    {
        let current = decode(&data)?;
        for (key, m) in old
            .into_iter()
            .filter(|v| !current.contains(v))
            .take(LIMIT - current.len())
        {
            data.extend(key.0.to_le_bytes());
            data.extend((m.len() as u32).to_le_bytes());
            for v in m {
                data.extend(v.to_le_bytes());
            }
        }
    }
    std::fs::create_dir_all(file.parent()?).ok()?;
    let tmp = file.with_extension(format!(
        "{}.{:?}.tmp",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&tmp, data).ok()?;
    std::fs::rename(tmp, file).ok()
}
#[test]
fn rejects_incomplete_and_invalid_recipes() {
    assert!(decode(&[0; 7]).is_none());
    assert_eq!(decode(&[0; 8]).unwrap().len(), 1);
    let mut bad = vec![0u8; 8 + HEADER * 4];
    bad[4] = HEADER as u8;
    bad[8 + 7 * 4] = 17;
    assert!(decode(&bad).is_none());
    assert!(decode(&[255; 8]).is_none());
}
