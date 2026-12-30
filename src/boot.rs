use crate::{
    GameCube, RAM,
    bus::Bus,
    reader::{self, Reader},
};
use std::{fs::File, path::Path};

fn word(bytes: &[u8], i: usize) -> u32 {
    u32::from_be_bytes(bytes[i..i + 4].try_into().unwrap())
}
fn read(file: &mut File, offset: u64, buf: &mut [u8]) -> Result<(), String> {
    reader::read_at(file, offset, buf).map_err(|e| format!("Read at {offset:#x}: {e}"))
}
fn address(bus: &Bus, a: u32, n: usize, limit: usize) -> Result<usize, String> {
    let p = (a & 0x3fff_ffff) as usize;
    if bus.mem2_offset(a, n).is_some() {
        return Ok(p);
    }
    if a >> 30 == 1 || p + n > limit {
        return Err(format!("Invalid section {a:08x}, size {n}"));
    }
    Ok(p)
}
fn dol(
    mut reader: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    bus: &mut Bus,
    limit: usize,
) -> Result<u32, String> {
    let mut h = [0; 256];
    reader(0, &mut h)?;
    let entry = word(&h, 0xe0);
    let pc = address(bus, entry, 4, limit)?;
    let mut executable = false;
    let size = word(&h, 0xdc) as usize;
    if size != 0 {
        let p = address(bus, word(&h, 0xd8), size, limit)?;
        bus.bank_mut(p, size).unwrap().fill(0);
    }
    let mut used = Vec::new();
    for i in 0..18 {
        let n = word(&h, 0x90 + i * 4) as usize;
        if n == 0 {
            continue;
        }
        let src = word(&h, i * 4);
        let p = address(bus, word(&h, 0x48 + i * 4), n, limit)?;
        if src < 256 || used.iter().any(|&(a, b)| p < b && p + n > a) {
            return Err("Overlapping DOL sections or invalid offset".into());
        }
        used.push((p, p + n));
        reader(src as u64, bus.bank_mut(p, n).unwrap())?;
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
/// Boot ROM descrambling keystream. The algorithm was published by Segher
/// Boessenkool (2008) on the gc-ipl wiki:
/// https://github.com/ogamespec/gc-ipl/blob/master/wiki/Descrambler.md
/// Three 16-bit feedback registers produce one bit per step, most
/// significant bit first. The position advances with every transferred byte
/// and never depends on the address (YAGCD section 2.8,
/// https://hitmen.c02.at/files/yagcd/yagcd/chap2.html).
struct Keystream {
    t: u16,
    u: u16,
    v: u16,
    x: u8,
}
impl Keystream {
    fn new() -> Self {
        Self {
            t: 0x2953,
            u: 0xd9c2,
            v: 0x3ff1,
            x: 1,
        }
    }
    fn bit(&mut self) -> u8 {
        let (t0, t1) = (self.t & 1, self.t >> 1 & 1);
        let (u0, u1) = (self.u & 1, self.u >> 1 & 1);
        let v0 = self.v & 1;
        self.x ^= (t1 ^ v0 ^ (u0 | u1) ^ ((t0 ^ u1 ^ v0) & (t0 ^ u0))) as u8;
        if t0 == u0 {
            self.v = self.v >> 1 ^ if v0 != 0 { 0xb3d0 } else { 0 };
        }
        if t0 == 0 {
            self.u = self.u >> 1 ^ if u0 != 0 { 0xfb10 } else { 0 };
        }
        self.t = self.t >> 1 ^ if t0 != 0 { 0xa740 } else { 0 };
        self.x
    }
    fn byte(&mut self) -> u8 {
        (0..8).fold(0, |acc, _| acc << 1 | self.bit())
    }
}
/// Retail boot ROM dumps keep the hardware scrambling. YAGCD section 10.3
/// (https://hitmen.c02.at/files/yagcd/yagcd/chap10.html) lists a plain
/// copyright message in the first 0x100 bytes, scrambled boot data from
/// 0x100 and plain Yay0 fonts from 0x1aff00. Reads during boot advance the
/// keystream in order from 0x100, so the image is descrambled once at load.
/// Images without the copyright message are executed unchanged.
fn descramble_boot_rom(image: &mut [u8]) -> bool {
    const FONTS: usize = 0x1aff00;
    let header = &image[..0x100.min(image.len())];
    let retail = header.starts_with(b"(C) 19")
        && header.windows(8).any(|w| w == b"Nintendo")
        && image.len() > FONTS;
    if retail {
        let mut stream = Keystream::new();
        for b in &mut image[0x100..FONTS] {
            *b ^= stream.byte();
        }
    }
    retail
}
fn configure_region(b: &mut Bus, region: u8) {
    b.pal = matches!(
        region,
        b'P' | b'D' | b'F' | b'I' | b'S' | b'X' | b'Y' | b'U'
    );
    if b.pal {
        b.write(0xcc002002, 2, 0x101);
        b.write(0xcc002004, 4, 0x4b6a01b0);
        b.write(0xcc002030, 4, 0x113901b1);
        b.write(0xcc002034, 4, 0x10010001);
        b.write(0xcc002048, 2, 0x2828)
    }
}
impl GameCube {
    /// Start a separate cold machine for a directly executable boot ROM.
    /// The caller retains the prepared disc machine until the loader request.
    /// No firmware bytes are installed in the direct-boot game or its states.
    /// A retail dump is descrambled in the private copy; the caller's file is
    /// never changed.
    pub fn ipl_startup(&self, mut image: Vec<u8>) -> Result<Self, String> {
        if image.len() != 2 * 1024 * 1024 {
            return Err("Expected a 2 MiB IPL image".into());
        }
        descramble_boot_rom(&mut image);
        let disc = self
            .state
            .bus
            .disc
            .as_ref()
            .ok_or("IPL startup requires a disc")?;
        let mut boot = Self::new();
        // The game's shaders can compile while the boot ROM shows its picture.
        boot.shaders = self.shaders.clone();
        let clone = || disc.source().try_clone().map_err(|e| e.to_string());
        boot.state.bus.disc = Some(Reader::new(clone()?));
        boot.state.bus.pal = self.state.bus.pal;
        boot.state.bus.ipl = Some(image.into_boxed_slice());
        // Hand off when the boot ROM jumps to the game entry the apploader
        // returned, which the prepared disc machine already starts at.
        boot.state.bus.handoff_pc = Some(self.state.cpu.pc);
        let mut entry = [0; 4];
        let mut file = clone()?;
        boot.state.bus.apploader_entry = read(&mut file, 0x2450, &mut entry)
            .ok()
            .map(|_| u32::from_be_bytes(entry));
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
        #[cfg(feature = "host-gpu")]
        if let Some(mut painter) = self.state.bus.gx.painter.take() {
            painter.reset();
            game.state.bus.gx.painter = Some(painter);
        }
        game.display = std::mem::take(&mut self.display);
        game.state.bus.pads = self.state.bus.pads;
        *self = game;
        self.refresh_picture();
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        Self::load_with_wii_keys(path, &[])
    }
    /// Like `load`, with Wii common key candidates from `key_source`: the
    /// bytes of a key file (16 raw bytes, or text with 32-hex-digit keys) or
    /// typed text. An empty source falls back to the GCX_WII_KEY file. The
    /// keys stay in memory for this machine only.
    pub fn load_with_wii_keys(path: impl AsRef<Path>, key_source: &[u8]) -> Result<Self, String> {
        let path = path.as_ref();
        let wii = path
            .file_stem()
            .and_then(|s| Path::new(s).extension())
            .is_some_and(|s| s.eq_ignore_ascii_case("wii"))
            && path
                .extension()
                .is_some_and(|s| s.eq_ignore_ascii_case("dol"));
        Self::boot_file(path, wii, &crate::wii::key_candidates(key_source))
    }
    /// Direct launch for a Wii homebrew DOL, without firmware or IOS binaries.
    pub fn load_wii_dol(path: impl AsRef<Path>) -> Result<Self, String> {
        Self::boot_file(path.as_ref(), true, &[])
    }
    fn boot_file(path: &Path, wii: bool, keys: &[[u8; 16]]) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut m = Self::new();
        let b = &mut m.state.bus;
        let mut limit = RAM;
        let mut offset = 0;
        let disc = !wii
            && !path
                .extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("dol"));
        if disc {
            let mut h = [0; 0x440];
            read(&mut f, 0, &mut h)?;
            if word(&h, 0x18) == 0x5d1c9ea3 || matches!(&h[..4], b"WBFS" | b"CISO") {
                return m.boot_wii_disc(crate::WiiDisc::open(path)?, keys);
            }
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
            configure_region(b, h[3]);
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
        if wii {
            b.enable_wii();
        }
        m.state.cpu.pc = dol(|pos, out| read(&mut f, offset + pos, out), b, limit)?;
        m.identity = b.boot_identity();
        if disc {
            b.disc = Some(Reader::new(f))
        }
        Ok(m)
    }
}

impl GameCube {
    fn boot_wii_disc(mut self, disc: crate::WiiDisc, keys: &[[u8; 16]]) -> Result<Self, String> {
        let mut part = crate::wii::Partition::open(disc, keys)?;
        let mut h = [0; 0x440];
        part.read(0, &mut h)?;
        if word(&h, 0x18) != 0x5d1c9ea3 {
            return Err("Invalid Wii data header".into());
        }
        self.title = String::from_utf8_lossy(&h[32..0x60])
            .split('\0')
            .next()
            .unwrap()
            .trim()
            .to_owned();
        let b = &mut self.state.bus;
        b.enable_wii();
        configure_region(b, h[3]);
        // Retail titles read the system settings file through /dev/fs and
        // keep their saves in the title's data directory.
        if let Some(wii) = b.wii.as_mut() {
            let region = crate::storage::sysconf_region(h[3]);
            wii.storage.ensure_sysconf(region, true);
            wii.storage.ensure_setting(region);
            wii.storage.title = Some(part.title_id());
            wii.storage.ensure_title_data(part.title_id());
        }
        b.ram[..32].copy_from_slice(&h[..32]);
        // WiiBrew Memory map: application identity and requested IOS
        // major from the title metadata. HLE has no installed revision.
        let ios = if part.tmd().is_empty() {
            0
        } else {
            word(part.tmd(), 0x188) << 16
        };
        b.put(0x2c, 0x23); // production board
        b.put(0x3198, part.partition_word);
        b.put(0x3140, ios);
        b.put(0x3180, word(&h, 0));
        b.put(0x3184, 0x80000000);
        b.put(0x3188, ios);
        let offset = u64::from(word(&h, 0x420)) * 4;
        let n = word(&h, 0x428) as usize * 4;
        let max = n.max(word(&h, 0x42c) as usize * 4);
        if n < 12 || max > RAM - 0x6000 || offset < 0x2440 {
            return Err("Invalid Wii boot offsets".into());
        }
        let fst = (RAM - max) & !31;
        let limit = fst - 0x2000;
        part.read(4 * u64::from(word(&h, 0x424)), &mut b.ram[fst..fst + n])?;
        part.read(0x440, &mut b.ram[limit..fst])?;
        // WiiBrew Memory map: BI2 supplies the disc layer indicator.
        b.ram[0x319c] = if word(&b.ram, limit + 0x30) == 0x7ed40000 {
            0x81
        } else {
            0x80
        };
        for (addr, v) in [
            (0x20, 0x0d15ea5e),
            (0x24, 1),
            (0x28, RAM as u32),
            (0x34, 0x80000000 | limit as u32),
            (0x38, 0x80000000 | fst as u32),
            (0x3c, max as u32),
            (0xcc, b.pal as u32),
            (0xf0, RAM as u32),
            (0xf4, 0x80000000 | limit as u32),
            (0x3110, 0x80000000 | limit as u32),
        ] {
            b.put(addr, v)
        }
        // The system menu defaults to EURGB60 (IPL.E60). The low-memory
        // region word stays PAL while scanout runs at 525-line timing.
        if b.pal {
            b.pal = false;
            b.write(0xcc002002, 2, 1);
            b.write(0xcc002004, 4, 0x476901ad);
        }
        self.state.cpu.pc = dol(|pos, out| part.read(offset + pos, out), b, limit)?;
        self.identity = b.boot_identity();
        // Keep the original media identity for existing states. Their
        // live heaps and IOS buffers are restored at their original addresses.
        b.configure_disc_arena();
        b.wii_disc = Some(part);
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn retail_like() -> Vec<u8> {
        let mut image = vec![0u8; 2 << 20];
        let text = b"(C) 1999-2001 Nintendo.  All rights reserved.";
        image[..text.len()].copy_from_slice(text);
        for (i, b) in image[0x100..0x1aff00].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(29) ^ 0x5a;
        }
        image[0x1aff00..0x1aff04].copy_from_slice(b"Yay0");
        image[0x1fcf00..0x1fcf04].copy_from_slice(b"Yay0");
        image
    }

    #[test]
    fn descrambling_keeps_header_and_fonts_and_is_an_involution() {
        let original = retail_like();
        let mut image = original.clone();
        assert!(descramble_boot_rom(&mut image));
        assert_eq!(image[..0x100], original[..0x100]);
        assert_eq!(image[0x1aff00..], original[0x1aff00..]);
        let changed = (0x100..0x1aff00)
            .filter(|&i| image[i] != original[i])
            .count();
        assert!(changed > (0x1aff00 - 0x100) * 9 / 10, "{changed}");
        assert!(descramble_boot_rom(&mut image));
        assert!(image == original);
    }

    #[test]
    fn keystream_is_balanced_and_not_periodic_over_a_short_window() {
        let mut stream = Keystream::new();
        let bytes: Vec<u8> = (0..4096).map(|_| stream.byte()).collect();
        let ones: u32 = bytes.iter().map(|b| b.count_ones()).sum();
        assert!((15_000..17_800).contains(&ones), "{ones}");
        assert!(bytes[..64] != bytes[64..128]);
        assert_ne!(bytes[..16], [0; 16]);
    }

    #[test]
    fn plain_images_run_unchanged() {
        let mut image = vec![0u8; 2 << 20];
        image[0x100..0x104].copy_from_slice(&0x4800_0000u32.to_be_bytes());
        let copy = image.clone();
        assert!(!descramble_boot_rom(&mut image));
        assert!(image == copy);
        let mut short = b"(C) 1999 Nintendo".to_vec();
        assert!(!descramble_boot_rom(&mut short));
    }
}
