use crate::{GameCube, RAM, bus::Bus};
use std::io::{Read, Seek, SeekFrom};
use std::{fs::File, path::Path};

fn word(bytes: &[u8], i: usize) -> u32 {
    u32::from_be_bytes(bytes[i..i + 4].try_into().unwrap())
}
fn read(file: &mut File, offset: u64, buf: &mut [u8]) -> Result<(), String> {
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.read_exact(buf))
        .map_err(|e| format!("Read at {offset:#x}: {e}"))
}
fn address(a: u32, n: usize, limit: usize) -> Result<usize, String> {
    let p = (a & 0x3fff_ffff) as usize;
    if a >> 30 == 1 || p + n > limit {
        return Err(format!("Invalid section {a:08x}, size {n}"));
    }
    Ok(p)
}
fn dol(file: &mut File, off: u64, bus: &mut Bus, limit: usize) -> Result<u32, String> {
    let mut h = [0; 256];
    read(file, off, &mut h)?;
    let entry = word(&h, 0xe0);
    let pc = address(entry, 4, limit)?;
    let mut executable = false;
    let size = word(&h, 0xdc) as usize;
    if size != 0 {
        let p = address(word(&h, 0xd8), size, limit)?;
        bus.ram[p..p + size].fill(0);
    }
    let mut used = Vec::new();
    for i in 0..18 {
        let n = word(&h, 0x90 + i * 4) as usize;
        if n == 0 {
            continue;
        }
        let src = word(&h, i * 4);
        let p = address(word(&h, 0x48 + i * 4), n, limit)?;
        if src < 256 || used.iter().any(|&(a, b)| p < b && p + n > a) {
            return Err("Overlapping DOL sections or invalid offset".into());
        }
        used.push((p, p + n));
        read(file, off + src as u64, &mut bus.ram[p..p + n])?;
        executable |= i < 7 && p <= pc && pc + 4 <= p + n;
    }
    if entry & 3 != 0 || !executable {
        return Err("DOL entry outside text".into());
    }
    Ok(entry)
}
// Some compact images keep an ordinary, relocated GameCube filesystem.
// Only use those extents when every file is directly addressable. This
// does not attempt to reconstruct removed padding or compressed sectors.
fn validate_compact_fst(table: &[u8], size: u64) -> Result<(), String> {
    let bad = "Invalid compact GameCube filesystem";
    let count = word(table, 8) as usize;
    if table[0] != 1 || count == 0 || count > table.len() / 12 {
        return Err(bad.into());
    }
    let names = &table[count * 12..];
    for i in 1..count {
        let p = i * 12;
        let name = word(table, p) as usize & 0x00ff_ffff;
        if name >= names.len() {
            return Err(bad.into());
        }
        let start = word(table, p + 4) as u64;
        let length = word(table, p + 8) as u64;
        match table[p] {
            0 if length == 0 || start + length <= size => {}
            1 if start < i as u64 && length > i as u64 && length <= count as u64 => {}
            _ => return Err(bad.into()),
        }
    }
    Ok(())
}
impl GameCube {
    /// Start a separate cold machine for a directly executable boot ROM.
    /// The caller retains the prepared disc machine until the loader request.
    /// No firmware bytes are installed in the direct-boot game or its states.
    pub fn ipl_startup(&self, image: Vec<u8>) -> Result<Self, String> {
        if image.len() != 2 * 1024 * 1024 {
            return Err("Expected a 2 MiB IPL image".into());
        }
        let disc = self
            .state
            .bus
            .disc
            .as_ref()
            .ok_or("IPL startup requires a disc")?;
        let mut boot = Self::new();
        boot.state.bus.disc = Some(disc.try_clone().map_err(|e| e.to_string())?);
        boot.state.bus.pal = self.state.bus.pal;
        boot.state.bus.ipl = Some(image.into_boxed_slice());
        boot.state.cpu.pc = 0xfff0_0100;
        boot.state.cpu.msr = 0x40;
        // Gekko hard reset (table 4-8), before the loader enables paired singles.
        boot.state.cpu.spr[920] = 0;
        Ok(boot)
    }
    pub fn ipl_handoff(&self) -> bool {
        self.state.bus.apploader_requested
    }
    /// Reuse the display and compiled GPU pipelines across the boot transition.
    pub fn finish_ipl(&mut self, mut game: Self) {
        if self.state.bus.ipl.is_none() || game.state.bus.ipl.is_some() {
            return;
        }
        #[cfg(feature = "host-gpu")]
        if let Some(mut engine) = self.state.bus.gx.engine.take() {
            engine.invalidate_frame();
            game.state.bus.gx.engine = Some(engine);
        }
        game.display = std::mem::take(&mut self.display);
        game.state.bus.pads = self.state.bus.pads;
        *self = game;
        self.refresh_picture();
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut m = Self::new();
        let b = &mut m.state.bus;
        let mut limit = RAM;
        let mut offset = 0;
        let disc = !path
            .extension()
            .is_some_and(|x| x.eq_ignore_ascii_case("dol"));
        if disc {
            let mut h = [0; 0x440];
            read(&mut f, 0, &mut h)?;
            if word(&h, 0x1c) != 0xc2339f3d {
                return Err("Expected raw GameCube ISO/GCM or .dol".into());
            }
            let compact = &h[0x200..0x204] == b"NKIT";
            if compact && &h[0x200..0x208] != b"NKIT v01" {
                return Err("Unsupported NKit layout. Use a raw ISO/GCM.".into());
            }
            b.ram[..32].copy_from_slice(&h[..32]);
            m.title = String::from_utf8_lossy(&h[32..0x200])
                .split('\0')
                .next()
                .unwrap()
                .trim()
                .to_owned();
            b.pal = matches!(h[3], b'P' | b'D' | b'F' | b'I' | b'S' | b'X' | b'Y' | b'U');
            if b.pal {
                b.write(0xcc002002, 2, 0x101);
                b.write(0xcc002004, 4, 0x4b6a01b0);
                b.write(0xcc002030, 4, 0x113901b1);
                b.write(0xcc002034, 4, 0x10010001);
                b.write(0xcc002048, 2, 0x2828)
            }
            offset = word(&h, 0x420) as u64;
            let n = word(&h, 0x428) as usize;
            let max = n.max(word(&h, 0x42c) as usize);
            if n < 12 || max > RAM - 0x6000 || offset < 0x2440 {
                return Err("Invalid boot or filesystem offsets".into());
            }
            let fst = (RAM - max) & !31;
            limit = fst - 0x2000;
            read(&mut f, word(&h, 0x424) as u64, &mut b.ram[fst..fst + n])?;
            if compact {
                let size = f.metadata().map_err(|e| e.to_string())?.len();
                validate_compact_fst(&b.ram[fst..fst + n], size)?;
            }
            read(&mut f, 0x440, &mut b.ram[limit..fst])?;
            for (p, v) in [(0x38, fst), (0xf4, limit)] {
                b.put(p, 0x80000000 | v as u32)
            }
            b.put(0x3c, max as u32);
        } else {
            m.title = path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
        }
        for (p, v) in [
            (0x20, 0x0d15ea5e),
            (0x24, 1),
            (0x28, RAM as u32),
            (0x2c, 3),
            (0x34, 0x80000000 | limit as u32),
            (0xcc, b.pal as u32),
            (0xd0, 0x1000000),
            (0xf0, RAM as u32),
            (0xf8, 162000000),
            (0xfc, 486000000),
        ] {
            b.put(p, v)
        }
        m.state.cpu.pc = dol(&mut f, offset, b, limit)?;
        m.identity = crc32fast::hash(&b.ram);
        if disc {
            b.disc = Some(f)
        }
        Ok(m)
    }
}
