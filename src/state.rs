use crate::{GameCube, RAM, State, video};
use bincode::Options;
use std::fs;
use std::path::Path;
const MAGIC: &[u8; 8] = b"AGCXST01";
const VERSION: u32 = 5;
const EXTRA: usize = 4 * 10 * 4;
const PALETTE: usize = 512 * 1024;
const MAX: u64 = 64 * 1024 * 1024;

impl State {
    fn valid(&self) -> bool {
        let b = &self.bus;
        let f = b.field_cycles();
        let step = f / b.lines();
        b.cycles < u64::MAX - f
            && self.frames == b.cycles / f
            && (self.next_line == b.cycles.div_ceil(step) * step
                || (b.cycles.is_multiple_of(step) && self.next_line == b.cycles + step))
            && b.ram.len() == RAM
            && b.aram.len() == 1 << 24
            && b.io.len() == 65536
            && (b.reg(0x6800) & 0x1000 != 0) == b.card.is_some()
            && b.locked.len() == 16384
            && b.audio.len() <= 192000
            && b.audio.len().is_multiple_of(2)
            && b.valid()
            && b.gx.valid()
            && self.cpu.spr.len() == 1024
            && self.cpu.dec_at <= b.cycles / 12 + (1 << 32)
            && self.video.width > 0
            && self.video.width <= video::W
            && self.video.width.is_multiple_of(2)
            && self.video.height > 0
            && self.video.height <= video::H
            && self.video.pairs.len() == self.video.width * self.video.height / 2
    }
}
impl GameCube {
    pub fn save_state(&mut self) -> Vec<u8> {
        self.state.bus.gx.flush();
        let mut data = Vec::with_capacity(44 * 1024 * 1024);
        data.extend(MAGIC);
        let version = if self.state.bus.card.is_some() {
            VERSION
        } else {
            4
        };
        data.extend(version.to_le_bytes());
        data.extend(self.identity.to_le_bytes());
        bincode::serialize_into(&mut data, &self.state).expect("serializing to memory");
        data.extend(&self.state.bus.gx.tlut);
        let mut extra = [0u8; EXTRA];
        for (dst, v) in extra
            .as_chunks_mut::<40>()
            .0
            .iter_mut()
            .zip(self.state.bus.gx.interpolants())
        {
            for (pair, f) in dst.as_chunks_mut::<4>().0.iter_mut().zip(v) {
                pair.copy_from_slice(&f.to_le_bytes())
            }
        }
        data.extend(extra);
        if let Some(card) = &self.state.bus.card {
            let start = data.len();
            bincode::serialize_into(&mut data, card).expect("serializing to memory");
            data.extend(((data.len() - start) as u32).to_le_bytes());
        }
        data.extend(crc32fast::hash(&data).to_le_bytes());
        data
    }
    pub fn load_state(&mut self, data: &[u8]) -> Result<(), String> {
        if data.len() < 20 || data.len() as u64 > MAX || &data[..8] != MAGIC {
            return Err("Invalid AruanGCX state".into());
        }
        let version = u32::from_le_bytes(data[8..12].try_into().unwrap());
        if !matches!(version, 2..=VERSION) {
            return Err("Incompatible state version".into());
        }
        if data[12..16] != self.identity.to_le_bytes() {
            return Err("State belongs to different media".into());
        }
        let end = data.len() - 4;
        if crc32fast::hash(&data[..end]).to_le_bytes() != data[end..] {
            return Err("State checksum failed".into());
        }
        let mut palette = vec![0; PALETTE];
        let mut extra = [0u8; EXTRA];
        let mut card = None;
        let end = if version == 5 {
            let len = u32::from_le_bytes(data[end - 4..end].try_into().unwrap()) as usize;
            if len > crate::card::MAX + 64 || end < 20 + len {
                return Err("Invalid card section".into());
            }
            let start = end - 4 - len;
            let c: crate::card::Card = bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .with_limit(len as u64)
                .reject_trailing_bytes()
                .deserialize(&data[start..end - 4])
                .map_err(|e| e.to_string())?;
            if !crate::card::valid_size(c.image.len()) {
                return Err("Invalid card size".into());
            }
            card = Some(c);
            start
        } else {
            if self.memory_card().is_some() {
                return Err("Eject Slot A before loading a state without a card".into());
            }
            end
        };
        let end = if version >= 4 {
            if end < 16 + EXTRA {
                return Err("Truncated vertex data".into());
            }
            extra.copy_from_slice(&data[end - EXTRA..end]);
            end - EXTRA
        } else {
            end
        };
        let end = if version >= 3 {
            if end < 16 + PALETTE {
                return Err("Truncated palette bank".into());
            }
            palette.copy_from_slice(&data[end - PALETTE..end]);
            end - PALETTE
        } else {
            end
        };
        let mut replacement: State = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX)
            .reject_trailing_bytes()
            .deserialize(&data[16..end])
            .map_err(|e| e.to_string())?;
        replacement.bus.card = card;
        replacement.bus.gx.tlut = palette;
        for (src, v) in extra
            .as_chunks::<40>()
            .0
            .iter()
            .zip(replacement.bus.gx.interpolants())
        {
            for (pair, f) in src.as_chunks::<4>().0.iter().zip(v) {
                *f = f32::from_le_bytes(*pair)
            }
        }
        if !replacement.valid() {
            return Err("Inconsistent state dimensions or counters".into());
        }
        #[cfg(feature = "host-gpu")]
        if let Some(mut engine) = self.state.bus.gx.engine.take() {
            engine.discard();
            engine.invalidate_frame();
            if !engine.failed {
                replacement.bus.gx.engine = Some(engine)
            }
        }

        replacement.bus.disc = self.state.bus.disc.take();
        self.state = replacement;
        #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
        {
            let on = self.cache.enabled;
            self.cache = crate::native::Cache::new();
            self.cache.enabled = on;
        }
        self.profile = Default::default();
        self.refresh_picture();
        Ok(())
    }
    /// Write into a new directory so earlier captures cannot be overwritten.
    pub fn write_dump(&mut self, dir: impl AsRef<Path>) -> Result<(), String> {
        let dir = dir.as_ref();
        fs::create_dir(dir).map_err(|e| e.to_string())?;
        fs::write(dir.join("core.state"), self.save_state()).map_err(|e| e.to_string())?;
        let (rgb, w, h) = self.native_preview();
        image(&dir.join("frame.png"), rgb, w, h)?;
        let b = &self.state.bus;
        image(&dir.join("efb.png"), &b.gx.efb, 640, 528)?;
        // Store all 24 depth bits losslessly in the three PNG channels.
        image(&dir.join("depth.png"), &b.gx.depth, 640, 528)?;
        fs::write(dir.join("tlut.bin"), &b.gx.tlut).map_err(|e| e.to_string())?;
        let xf: Vec<u8> = b.gx.xf.iter().flat_map(|v| v.to_be_bytes()).collect();
        fs::write(dir.join("xf.bin"), xf).map_err(|e| e.to_string())?;
        let c = self.cpu();
        let report = format!(
            "{}\nGPR {:08x?}\nCTR {:08x} CR {:08x} XER {:08x}\nFPR {:016x?}\nLast disc offset {:08x}\nRecent BP writes {:08x?}\nCP {:08x?}\nBP {:08x?}\n",
            self.debug_report(),
            c.gpr,
            c.ctr,
            c.cr,
            c.xer,
            c.fpr,
            b.last_read,
            b.gx.recent,
            b.gx.cp,
            b.gx.bp
        );
        fs::write(dir.join("report.txt"), report).map_err(|e| e.to_string())?;
        fs::write(dir.join("registers.bin"), &b.io).map_err(|e| e.to_string())
    }
}
pub(crate) fn image(path: &Path, pixels: &[u32], w: usize, h: usize) -> Result<(), String> {
    let file = fs::File::create_new(path).map_err(|e| e.to_string())?;
    let mut png = png::Encoder::new(std::io::BufWriter::new(file), w as u32, h as u32);
    png.set_color(png::ColorType::Rgb);
    let mut writer = png.write_header().map_err(|e| e.to_string())?;
    let mut bytes = Vec::with_capacity(w * h * 3);
    for p in pixels {
        bytes.extend_from_slice(&p.to_be_bytes()[1..])
    }
    writer.write_image_data(&bytes).map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())
}
