use crate::{GameCube, RAM, State, video};
use bincode::Options;
use std::fs;
use std::path::Path;
const MAGIC: &[u8; 8] = b"AGCXST01";
// Version 7 marks temporary Wii sessions. The device layout is unchanged,
// but old readers must reject these states rather than import scratch saves.
const GUEST_VERSION: u32 = 7;
// 8 and 9 add the Wii audio block latched before the last DMA interrupt
// to the corresponding persistent (6) and guest (7) states.
const DMA_VERSION: u32 = 8;
const GUEST_DMA_VERSION: u32 = 9;
// Versions 10..13 append live USB queues and the virtual remote to
// versions 6..9. Old snapshots contain no connection to resume.
const REMOTE_OFFSET: u32 = 4;
type Devices = ([Option<crate::card::Card>; 2], Option<Box<crate::wii::Wii>>);
// Bit 4 adds the four upper ST pairs on pending FIFO vertices. States
// without these attributes keep the previous byte layout and version.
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
            && b.cards.iter().enumerate().all(|(i, c)| {
                (b.reg(0x6800 + 20 * i) & 0x1000 != 0) == c.is_some()
                    && c.as_ref()
                        .is_none_or(|x| crate::card::valid_size(x.image.len()))
            })
            && b.wii.as_ref().is_none_or(|w| w.valid())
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
        self.state.bus.drain();
        self.collect();
        let mut data = Vec::with_capacity(44 * 1024 * 1024);
        data.extend(MAGIC);
        let version = if self
            .state
            .bus
            .wii
            .as_ref()
            .is_some_and(|w| w.storage.mounted.is_some())
        {
            GUEST_VERSION
        } else if self.is_wii() || self.state.bus.cards[1].is_some() {
            6
        } else if self.state.bus.cards[0].is_some() {
            5
        } else {
            4
        };
        let version = match (version, self.state.bus.playing) {
            (6, Some(_)) => DMA_VERSION,
            (GUEST_VERSION, Some(_)) => GUEST_DMA_VERSION,
            _ => version,
        };
        let remote = self
            .state
            .bus
            .wii
            .as_ref()
            .map(|w| &w.storage)
            .filter(|s| s.bt.active() || !s.done.is_empty());
        let header = if remote.is_some() {
            version + REMOTE_OFFSET
        } else {
            version
        };
        let extended = self
            .state
            .bus
            .gx
            .interpolants()
            .any(|v| v[10..].iter().any(|x| x.to_bits() != 0));
        data.extend((header + if extended { 16 } else { 0 }).to_le_bytes());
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
        if extended {
            let mut high = [[0u8; 32]; 4];
            for (dst, v) in high.iter_mut().zip(self.state.bus.gx.interpolants()) {
                for (pair, f) in dst.as_chunks_mut::<4>().0.iter_mut().zip(&v[10..]) {
                    pair.copy_from_slice(&f.to_le_bytes())
                }
            }
            data.extend(high.as_flattened());
        }
        if version >= 6 {
            let start = data.len();
            bincode::serialize_into(&mut data, &(&self.state.bus.cards, &self.state.bus.wii))
                .expect("serializing devices");
            if let Some(s) = remote {
                bincode::serialize_into(&mut data, &(&s.bt, &s.done)).expect("serializing remote");
            }
            data.extend(((data.len() - start) as u32).to_le_bytes());
        } else if let Some(card) = &self.state.bus.cards[0] {
            let start = data.len();
            bincode::serialize_into(&mut data, card).expect("serializing to memory");
            data.extend(((data.len() - start) as u32).to_le_bytes());
        }
        if let Some((addr, len)) = self.state.bus.playing {
            data.extend(addr.to_le_bytes());
            data.extend(len.to_le_bytes());
        }
        data.extend(crc32fast::hash(&data).to_le_bytes());
        #[cfg(feature = "host-gpu")]
        self.state.bus.gx.resume();
        data
    }
    pub fn load_state(&mut self, data: &[u8]) -> Result<(), String> {
        self.restore(data, false)
    }
    /// Rewind the machine without rolling back shared host-managed saves.
    /// A changed card is reinserted after validation, including for legacy states.
    pub fn load_state_keep_saves(&mut self, data: &[u8]) -> Result<(), String> {
        self.restore(data, true)
    }
    fn restore(&mut self, data: &[u8], keep_saves: bool) -> Result<(), String> {
        if data.len() < 20 || data.len() as u64 > 4 * MAX || &data[..8] != MAGIC {
            return Err("Invalid AruanGCX state".into());
        }
        let version = u32::from_le_bytes(data[8..12].try_into().unwrap());
        let extended = (20..=29).contains(&version);
        let version = if extended { version - 16 } else { version };
        let remote = (10..=13).contains(&version);
        let version = if remote {
            version - REMOTE_OFFSET
        } else {
            version
        };
        if !matches!(version, 2..=GUEST_DMA_VERSION) || (remote && !self.is_wii()) {
            return Err("Incompatible state version".into());
        }
        // A guest state may rewind execution but must never become the
        // persistent volume, including through the plain load_state API.
        let guest = matches!(version, GUEST_VERSION | GUEST_DMA_VERSION);
        if version >= GUEST_VERSION && !self.is_wii() {
            return Err("Expected a Wii guest session".into());
        }
        let keep_saves = keep_saves || guest;
        if data[12..16] != self.identity.to_le_bytes() {
            return Err("State belongs to different media".into());
        }
        let end = data.len() - 4;
        if crc32fast::hash(&data[..end]).to_le_bytes() != data[end..] {
            return Err("State checksum failed".into());
        }
        let (end, playing) = if version >= DMA_VERSION {
            if end < 28 {
                return Err("Missing audio DMA state".into());
            }
            let addr = u32::from_le_bytes(data[end - 8..end - 4].try_into().unwrap());
            let bytes = u32::from_le_bytes(data[end - 4..end].try_into().unwrap());
            if bytes == 0 || bytes >= 1 << 20 || bytes % 32 != 0 {
                return Err("Invalid audio DMA block".into());
            }
            (end - 8, Some((addr, bytes)))
        } else {
            (end, None)
        };
        let mut palette = vec![0; PALETTE];
        let mut extra = [0u8; EXTRA];
        let (mut cards, mut wii): Devices = ([None, None], None);
        let end = if version >= 6 {
            let len = u32::from_le_bytes(data[end - 4..end].try_into().unwrap()) as usize;
            if len > 3 * MAX as usize || end < 20 + len {
                return Err("Invalid device section".into());
            }
            let start = end - 4 - len;
            let opts = bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .with_limit(len as u64)
                .reject_trailing_bytes();
            let bytes = &data[start..end - 4];
            if remote {
                let (devices, bt, done): (
                    Devices,
                    crate::bluetooth::Controller,
                    std::collections::VecDeque<(u32, i32)>,
                ) = opts.deserialize(bytes).map_err(|e| e.to_string())?;
                (cards, wii) = devices;
                let w = wii.as_mut().ok_or("Missing remote host")?;
                if !bt.valid() || done.len() > 4096 {
                    return Err("Invalid remote state".into());
                }
                w.storage.bt = bt;
                w.storage.done = done;
            } else {
                (cards, wii) = opts.deserialize(bytes).map_err(|e| e.to_string())?;
            }
            start
        } else if version == 5 {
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
            cards[0] = Some(c);
            start
        } else {
            if !keep_saves && self.memory_card().is_some() {
                return Err("Eject Slot A before loading a state without a card".into());
            }
            end
        };
        if self.is_wii() != wii.is_some() || end as u64 > MAX {
            return Err("Incompatible machine state".into());
        }
        if !keep_saves
            && self
                .state
                .bus
                .cards
                .iter()
                .zip(&cards)
                .any(|(old, new)| old.is_some() && new.is_none())
        {
            return Err("Eject cards absent from the saved state first".into());
        }
        if !keep_saves
            && self.sd_card().is_some()
            && wii.as_ref().is_none_or(|w| w.storage.sd.is_empty())
        {
            return Err("Eject SD card first".into());
        }
        let mut high = [[0u8; 32]; 4];
        let end = if extended {
            let at = end
                .checked_sub(128)
                .ok_or("Truncated high texture coordinates")?;
            high.as_flattened_mut().copy_from_slice(&data[at..end]);
            at
        } else {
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
        replacement.bus.playing = playing;
        replacement.bus.cards = cards;
        replacement.bus.wii = wii;
        replacement.bus.gx.tlut = palette;
        replacement.bus.align_pipe();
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
        if extended {
            for (src, v) in high.iter().zip(replacement.bus.gx.interpolants()) {
                for (pair, f) in src.as_chunks::<4>().0.iter().zip(&mut v[10..]) {
                    *f = f32::from_le_bytes(*pair)
                }
            }
        }
        if !replacement.valid() {
            return Err("Inconsistent state dimensions or counters".into());
        }
        if keep_saves {
            if let (Some(next), Some(old)) = (&mut replacement.bus.wii, &mut self.state.bus.wii) {
                if guest {
                    next.storage.restore_guest(&mut old.storage);
                } else {
                    next.storage.keep_media(&mut old.storage)?;
                }
            }
            // No fallible work after transferring ownership of live devices.
            for slot in [crate::Slot::A, crate::Slot::B] {
                let i = slot as usize;
                if self.card_in(slot)
                    != replacement.bus.cards[i]
                        .as_ref()
                        .map(|c| c.image.as_slice())
                {
                    replacement
                        .bus
                        .change_card(slot, self.state.bus.cards[i].take());
                }
            }
        }
        #[cfg(feature = "host-gpu")]
        if let Some(mut engine) = self.state.bus.gx.engine.take() {
            engine.discard();
            engine.invalidate_frame();
            if !engine.failed {
                replacement.bus.gx.engine = Some(engine)
            }
        }
        #[cfg(feature = "host-gpu")]
        if let Some(mut painter) = self.state.bus.gx.painter.take()
            && painter.fault.is_none()
        {
            painter.reset();
            replacement.bus.gx.painter = Some(painter)
        }

        if let (Some(next), Some(old)) = (&mut replacement.bus.wii, &mut self.state.bus.wii) {
            next.storage.title = old.storage.title;
            next.nunchuk = old.nunchuk;
            if !guest {
                next.storage.mounted = old.storage.mounted.take();
            }
        }
        replacement.bus.disc = self.state.bus.disc.take();
        replacement.bus.wii_disc = self.state.bus.wii_disc.take();
        self.state = replacement;
        #[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
        {
            let on = self.cache.enabled;
            self.cache = crate::gekko::Cache::new();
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
