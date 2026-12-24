use crate::{Pad, RAM, gx::Gx};
use serde::{Deserialize, Serialize};
use std::io::{Read, Seek, SeekFrom};

#[derive(Serialize, Deserialize)]
pub(crate) struct Bus {
    pub ram: Vec<u8>,
    pub aram: std::sync::Arc<Vec<u8>>,
    pub locked: Vec<u8>,
    pub io: Vec<u8>,
    #[serde(skip)]
    pub disc: Option<std::fs::File>,
    #[serde(skip)]
    pub wii_disc: Option<crate::wii::Partition>,
    #[serde(skip)]
    pub ipl: Option<Box<[u8]>>,
    #[serde(skip)]
    pub apploader_requested: bool,
    /// Game entry point for a boot ROM machine. The boot ROM runs the
    /// apploader during its animation and jumps here afterwards.
    #[serde(skip)]
    pub handoff_pc: Option<u32>,
    /// Apploader entry from the disc header at 0x2450. Its third argument
    /// points to where the apploader stores its close function, which the
    /// boot ROM calls once loading and the animation are complete.
    #[serde(skip)]
    pub apploader_entry: Option<u32>,
    #[serde(skip)]
    pub apploader_close: Option<u32>,
    #[serde(skip)]
    pub cards: [Option<crate::card::Card>; 2],
    #[serde(skip)]
    pub wii: Option<Box<crate::wii::Wii>>,
    /// DSP interpreter for a boot ROM machine. Disc machines keep the AX
    /// mailbox model. Not saved.
    #[serde(skip)]
    pub dsp_lle: Option<Box<crate::dsp_lle::Dsp>>,
    pub mixer: crate::mixer::Mixer,
    mail_left: u16,
    mail_reply: u32,
    expect_vector: bool,
    pub di_due: u64,
    pub audio_time: u64,
    #[serde(skip)]
    pub deadline: u64,
    pub cycles: u64,
    pub pal: bool,
    pub pads: [Option<Pad>; 4],
    pub gx: Gx,
    pub irq: bool,
    pub reads: u64,
    pub last_read: u32,
    pub audio: Vec<i16>,
    ai_phase: u64,
    sample_phase: u64,
    // AI start/length registers describe the *next* DMA transfer. A title
    // can program them while a previously latched buffer is playing.
    #[serde(skip)]
    pub(crate) playing: Option<(u32, u32)>,
    dma_pos: u32,
    dma_phase: u32,
    pub last_io: u32,
    pub transfers: u64,
}
/// Opt-in mailbox trace for black-box DSP protocol checks (GCX_TRACE_MAIL).
fn trace_mail() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GCX_TRACE_MAIL").is_some())
}
/// Opt-in device register trace from a cycle count (GCX_TRACE_IO=cycles),
/// limited to 3000 lines, for black-box protocol checks. GCX_TRACE_IO_RANGE
/// (hex "lo-hi", register offsets) restricts it to one block.
fn trace_io(cycles: u64, write: bool, i: usize, n: usize, v: u32) {
    static START: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    static RANGE: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let Some(start) = *START.get_or_init(|| {
        std::env::var("GCX_TRACE_IO")
            .ok()
            .and_then(|s| s.parse().ok())
    }) else {
        return;
    };
    let (lo, hi) = *RANGE.get_or_init(|| {
        std::env::var("GCX_TRACE_IO_RANGE")
            .ok()
            .and_then(|s| {
                let (a, b) = s.split_once('-')?;
                Some((
                    usize::from_str_radix(a, 16).ok()?,
                    usize::from_str_radix(b, 16).ok()?,
                ))
            })
            .unwrap_or((0, usize::MAX))
    });
    if !(lo..=hi).contains(&i) {
        return;
    }
    if cycles >= start && COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3000 {
        let dir = if write { "W" } else { "R" };
        eprintln!("io {cycles:>12} {dir} {i:04x}/{n} {v:08x}");
    }
}
fn get(s: &[u8], n: usize) -> u32 {
    match n {
        1 => s[0] as u32,
        2 => u16::from_be_bytes([s[0], s[1]]) as u32,
        _ => u32::from_be_bytes(s[..4].try_into().unwrap()),
    }
}
fn set(s: &mut [u8], n: usize, v: u32) {
    s[..n].copy_from_slice(&v.to_be_bytes()[4 - n..]);
}
impl Bus {
    pub fn new() -> Self {
        let mut b = Self {
            ram: vec![0; RAM],
            aram: std::sync::Arc::new(vec![0; 1 << 24]),
            locked: vec![0; 16384],
            io: vec![0; 65536],
            disc: None,
            wii_disc: None,
            ipl: None,
            apploader_requested: false,
            handoff_pc: None,
            apploader_entry: None,
            apploader_close: None,
            cards: [None, None],
            wii: None,
            dsp_lle: None,
            mixer: Default::default(),
            mail_left: 0,
            mail_reply: 0,
            expect_vector: false,
            di_due: u64::MAX,
            audio_time: 0,
            deadline: 0,
            cycles: 0,
            pal: false,
            pads: [Some(Pad::default()), None, None, None],
            gx: Gx::new(),
            irq: false,
            reads: 0,
            last_read: 0,
            audio: Vec::new(),
            ai_phase: 0,
            sample_phase: 0,
            playing: None,
            dma_pos: 0,
            dma_phase: 0,
            last_io: 0,
            transfers: 0,
        };
        b.set16(0x5016, 1);
        b.set16(0, 12);
        b.set16(0x500a, 4);
        b.set32(0x302c, 0x20000000);
        b.set32(0x3000, 0x10000);
        b.set16(0x201a, 0);
        b.set16(0x206e, 1);
        b
    }
    pub fn put(&mut self, p: usize, v: u32) {
        set(&mut self.ram[p..], 4, v)
    }
    pub fn reg(&self, p: usize) -> u32 {
        get(&self.io[p..], 4)
    }
    pub fn half(&self, p: usize) -> u32 {
        get(&self.io[p..], 2)
    }
    fn set32(&mut self, p: usize, v: u32) {
        set(&mut self.io[p..], 4, v)
    }
    fn set16(&mut self, p: usize, v: u32) {
        set(&mut self.io[p..], 2, v)
    }
    #[inline]
    fn device_register(&self, p: usize, n: usize) -> bool {
        if (0xc000000..0xc010000).contains(&p) && p + n <= 0xc010000 {
            return true;
        }
        if self.wii.is_none() {
            return false;
        }
        let alias = p & !0x800000;
        (0xd006000..0xd007000).contains(&alias) && alias + n <= 0xd007000
    }
    pub fn zero(&mut self, addr: u32) {
        let p = (addr & 0x3fffffe0) as usize;
        if p < RAM && addr >> 30 != 1 {
            self.ram[p..p + 32].fill(0)
        } else if let Some(q) = self.mem2_offset(addr, 1) {
            let at = q & !31;
            self.wii.as_mut().unwrap().mem2[at..at + 32].fill(0)
        } else if addr & 0xffffc000 == 0xe0000000 {
            let q = p & 0x3fe0;
            self.locked[q..q + 32].fill(0)
        }
    }
    #[inline]
    pub fn read(&mut self, addr: u32, n: usize) -> u32 {
        let p = (addr & 0x3fffffff) as usize;
        if p + n <= RAM && addr >> 30 != 1 {
            return get(&self.ram[p..], n);
        }
        if let Some(wii) = &self.wii {
            if let Some(q) = self.mem2_offset(addr, n) {
                return get(&wii.mem2[q..], n);
            }
            if n == 4
                && let Some(v) = wii.read_reg(p)
            {
                return v;
            }
        }
        if addr >= 0xfff0_0000
            && let Some(rom) = &self.ipl
        {
            return get(&rom[(addr & 0x000f_ffff) as usize..], n);
        }
        if addr & 0xffffc000 == 0xe0000000 && (p & 0x3fff) + n <= 16384 {
            return get(&self.locked[p & 16383..], n);
        }
        if self.device_register(p, n) {
            let i = p & 65535;
            self.last_io = i as u32;
            if i < 2 {
                // The CP status can report an idle graphics unit. All its
                // texture copies are in RAM by then.
                self.settle(false);
            }
            if (0x202c..0x2030).contains(&i) {
                let step = self.field_cycles() / self.lines();
                let ticks = self.cycles % self.field_cycles();
                let scan = self.beam_half(ticks / step);
                let half_width = self.half_width();
                let h = scan % 2 * half_width + (ticks % step) * half_width / step;
                self.set16(0x202c, (scan / 2 + 1) as u32);
                self.set16(0x202e, (h + 1) as u32);
            }
            if (0x6400..0x6430).contains(&i) && (i - 0x6400) % 12 >= 4 {
                let port = (i - 0x6400) / 12;
                self.set32(0x6438, self.reg(0x6438) & !(0x20000000 >> (port * 8)));
                if self.reg(0x6438) & 0x20202020 == 0 {
                    self.set32(0x6434, self.reg(0x6434) & !0x10000000);
                    self.interrupts()
                }
            }
            let v = get(&self.io[i..], n);
            trace_io(self.cycles, false, i, n, v);
            if trace_mail() && (0x5004..0x5008).contains(&i) {
                static LAST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
                let full = self.reg(0x5004);
                if LAST.swap(full, std::sync::atomic::Ordering::Relaxed) != full {
                    eprintln!("mail {:>12} DSP->CPU {full:08x}", self.cycles);
                }
            }
            if i + n == 0x5008
                && let Some(dsp) = self.dsp_lle.as_deref_mut()
            {
                dsp.dmb_full = false;
                self.io[0x5004] &= 127;
            } else if i + n == 0x5008 {
                if self.reg(0x5004) == 0xdcd10004 {
                    self.set32(0x5004, self.mail_reply)
                } else if self.reg(0x5004) == 0xdcd10000 {
                    self.set32(0x5004, 0x80000000)
                } else {
                    self.io[0x5004] &= 127
                }
            }
            return v;
        }
        0
    }
    #[inline]
    pub fn write(&mut self, addr: u32, n: usize, v: u32) {
        let p = (addr & 0x3fffffff) as usize;
        if p + n <= RAM && addr >> 30 != 1 {
            set(&mut self.ram[p..], n, v);
            return;
        }
        if let Some(q) = self.mem2_offset(addr, n) {
            set(&mut self.wii.as_mut().unwrap().mem2[q..], n, v);
            return;
        }
        if n == 4
            && let Some(wii) = &mut self.wii
            && wii.write_reg(p, v, &mut self.ram, self.wii_disc.as_mut())
        {
            self.deadline = self.deadline.min((self.cycles | 255) + 1);
            self.interrupts();
            return;
        }
        if addr & 0xffffc000 == 0xe0000000 && (p & 16383) + n <= 16384 {
            set(&mut self.locked[p & 16383..], n, v);
            return;
        }
        if self.device_register(p, n) {
            trace_io(self.cycles, true, p & 65535, n, v);
            self.mmio(p & 65535, n, v)
        }
    }
    // PI write-gather may be temporarily redirected to a display list
    // in the Wii's second bank. Bit 26 is the wrap flag, not RAM.
    #[inline]
    fn dma_address_mask(&self) -> usize {
        if self.wii.is_some() {
            0x13ff_ffff
        } else {
            0x03ff_ffff
        }
    }
    #[inline]
    fn fifo_valid(&self, p: usize, n: usize) -> bool {
        p + n <= RAM
            || (p >= crate::mem::MEM2_BASE
                && self
                    .wii
                    .as_ref()
                    .is_some_and(|w| p - crate::mem::MEM2_BASE + n <= w.mem2.len()))
    }
    // A paired store consists of two writes. Only combine them when both
    // are in the aperture and no intermediate packet, wrap or breakpoint
    // can observe the first write. The second address remains the last IO.
    #[inline]
    pub fn write_pair(&mut self, addr: u32, hi: u32, lo: u32) {
        if (addr & 0x3fffffe0) == 0xc008000 && addr & 31 < 28 {
            let end = self.reg(0x3010);
            let cursor = self.reg(0x3014) as usize & self.dma_address_mask();
            let limit = (end as usize & self.dma_address_mask() & !31) | 31;
            let control = self.half(2);
            let linked = control & 16 != 0;
            if end != 0
                && cursor + 8 <= limit
                && self.fifo_valid(cursor, 8)
                && control & 0x33 != 0x33
                && (!linked || self.gx.can_accept_payload(8))
                && !self.gx.finish
                && self.gx.token.is_none()
            {
                let data = ((u64::from(hi) << 32) | u64::from(lo)).to_be_bytes();
                self.last_io = (addr & 65535) + 4;
                crate::wii::banks(&mut self.ram, &mut self.wii)[cursor..cursor + 8]
                    .copy_from_slice(&data);
                if linked {
                    self.gx
                        .payload(data, &mut crate::wii::banks(&mut self.ram, &mut self.wii))
                }
                self.set32(0x3014, (cursor + 8) as u32);
                self.fifo_signals();
                return;
            }
        }
        self.write(addr, 4, hi);
        self.write(addr.wrapping_add(4), 4, lo);
    }
    // Keep the write-gather aperture on a small path. A linked FIFO still
    // consumes its command before the next CPU store can affect guest RAM.
    fn fifo_write(&mut self, i: usize, n: usize, v: u32) {
        self.last_io = i as u32;
        let end = self.reg(0x3010);
        let mut cursor = self.reg(0x3014) as usize & self.dma_address_mask();
        let fifo = end != 0 && self.fifo_valid(cursor, 1);
        let control = self.half(2);
        let linked = control & 16 != 0;
        let armed = control & 0x33 == 0x33 && fifo && self.half(0) & 16 == 0;
        let start = cursor;
        let limit = (end as usize & self.dma_address_mask() & !31) | 31;
        if n == 4
            && fifo
            && !armed
            && cursor + 4 <= limit
            && self.fifo_valid(cursor, 4)
            && (!linked || self.gx.can_accept_payload(4))
        {
            crate::wii::banks(&mut self.ram, &mut self.wii)[cursor..cursor + 4]
                .copy_from_slice(&v.to_be_bytes());
            cursor += 4;
            if linked {
                self.gx.payload(
                    v.to_be_bytes(),
                    &mut crate::wii::banks(&mut self.ram, &mut self.wii),
                );
            }
        } else {
            for &byte in &v.to_be_bytes()[4 - n..] {
                if fifo && self.fifo_valid(cursor, 1) {
                    crate::wii::banks(&mut self.ram, &mut self.wii)[cursor] = byte;
                    cursor = if cursor >= limit {
                        self.reg(0x300c) as usize & self.dma_address_mask() & !31
                    } else {
                        cursor + 1
                    };
                    if !linked {
                        continue;
                    }
                }
                self.gx
                    .feed(byte, &mut crate::wii::banks(&mut self.ram, &mut self.wii))
            }
        }
        if fifo {
            self.set32(0x3014, cursor as u32)
        }
        if armed {
            let target = self.reg(0x3c).rotate_left(16) as usize & self.dma_address_mask();
            if if start <= cursor {
                (start..=cursor).contains(&target)
            } else {
                (start..=limit).contains(&target)
                    || ((self.reg(0x300c) as usize & self.dma_address_mask() & !31)..=cursor)
                        .contains(&target)
            } {
                self.io[1] |= 16;
                self.interrupts()
            }
        }
        self.fifo_signals();
    }
    /// Complete queued EFB copies in RAM.
    #[inline]
    pub fn settle(&mut self, display: bool) {
        self.gx.settle(
            &mut crate::wii::banks(&mut self.ram, &mut self.wii),
            display,
        );
    }
    #[inline]
    fn fifo_signals(&mut self) {
        if !self.gx.finish && self.gx.token.is_none() {
            return;
        }
        if self.gx.finish {
            self.io[0x100b] |= 8;
            self.gx.finish = false
        }
        if let Some(t) = self.gx.token.take() {
            self.io[0x100b] |= 4;
            self.set16(0x100e, t as u32)
        }
        self.interrupts();
    }
    fn mmio(&mut self, i: usize, n: usize, v: u32) {
        if (0x8000..0x8020).contains(&i) {
            return self.fifo_write(i, n, v);
        }
        self.last_io = i as u32;
        // FIFO traffic does not change any timed device. Other MMIO
        // writes can change the sample rate or arm a new transfer.
        self.catch_up();
        self.deadline = self.deadline.min((self.cycles | 255) + 1);
        let old = get(&self.io[i..], n);
        set(&mut self.io[i..], n, v);

        match i {
            0 => self.set16(0, 12),
            2 => {
                // The linked FIFO is consumed synchronously, so a newly
                // armed breakpoint can already be at the current cursor.
                if v & 0x22 != 0x22 {
                    self.io[1] &= !16
                } else if v & 0x11 == 0x11 && self.reg(0x3c).rotate_left(16) == self.reg(0x3014) {
                    self.io[1] |= 16
                }
            }
            0x100a => self.set16(i, v & 3 | old & !v & 12),
            0x3000 => self.set32(i, old & !v),
            0x5002 if self.dsp_lle.is_some() => {
                let mail = self.reg(0x5000);
                if trace_mail() {
                    eprintln!("mail {:>12} CPU->DSP {mail:08x}", self.cycles);
                }
                if let Some(dsp) = self.dsp_lle.as_deref_mut() {
                    dsp.cpu_mail(mail, &self.ram);
                }
                self.sync_dsp();
            }
            0x5002 => {
                let mail = self.reg(0x5000);
                if trace_mail() {
                    eprintln!("mail {:>12} CPU->DSP {mail:08x}", self.cycles);
                }

                self.io[0x5000] &= 0x7f;
                let argument = self.mail_left != 0 || self.expect_vector;
                if !argument && mail >> 16 == 0xbabe {
                    self.mail_reply = mail;
                } else if !argument && self.mail_reply >> 16 == 0xbabe {
                    if self.wii.is_some() {
                        crate::ax::wii::render(
                            &mut crate::wii::banks(&mut self.ram, &mut self.wii),
                            mail,
                            self.mail_reply as u16,
                        );
                    } else {
                        self.mixer
                            .ax(&mut self.ram, &self.aram, mail, self.mail_reply as u16);
                    }
                    self.mail_reply = 0;
                    self.set32(0x5004, 0xdcd10002);
                    self.io[0x500b] |= 128;
                } else if !argument && mail == 0xcdd10003 {
                    self.set32(0x5004, 0xdcd10001);
                    self.io[0x500b] |= 128;
                } else if self.mail_left != 0 {
                    if self.mail_reply == 0 {
                        self.mail_reply = 0xf3550000 | (mail >> 16)
                    }
                    self.mail_left -= 1;
                    self.mixer.packet(mail, self.mail_left == 0, &self.ram);
                    if self.mail_left == 0 {
                        self.set32(0x5004, 0xdcd10004);
                        self.io[0x500b] |= 128
                    }
                } else if self.expect_vector {
                    self.set32(0x5004, 0xdcd10000);
                    self.io[0x500b] |= 128;
                }
                let banks = crate::mixer::Banks {
                    aram: &self.aram,
                    mem2: self.wii.as_ref().map_or(&[], |w| &w.mem2),
                };
                if !argument
                    && let Some(reply) = self.mixer.sync(mail, self.cycles, &mut self.ram, banks)
                {
                    self.mail_reply = reply;
                    self.set32(0x5004, 0xdcd10004);
                    self.io[0x500b] |= 128;
                } else if !argument && !self.mixer.rendering() && (1..=64).contains(&mail) {
                    self.mail_left = mail as u16;
                    self.mail_reply = 0
                }
                self.expect_vector = !argument && mail == 0x80f3d001;
            }
            0x500a => {
                if trace_mail() {
                    eprintln!(
                        "mail {:>12} DSPCR write {v:04x} (was {old:04x})",
                        self.cycles
                    );
                }
                if self.ipl.is_some() && self.dsp_lle.is_none() {
                    self.dsp_lle = Some(Box::new(crate::dsp_lle::Dsp::new(self.cycles)));
                }
                if let Some(dsp) = self.dsp_lle.as_deref_mut() {
                    let mut csr = v & 0x754 | old & !v & 0xa8;
                    if v & 2 != 0 {
                        dsp.interrupt()
                    }
                    if v & 0x801 != 0 {
                        dsp.reset();
                        csr &= !0x400;
                    }
                    dsp.set_halt(csr & 4 != 0);
                    self.set16(i, csr);
                    self.sync_dsp();
                    self.interrupts();
                    return;
                }
                if v & 2 != 0 {
                    self.mixer.signal()
                }
                let mut csr = v & 0x754 | old & !v & 0xa8;
                if v & 0x801 != 0 {
                    self.mixer = Default::default();
                    self.mail_reply = 0;
                    self.mail_left = 0;
                    self.expect_vector = false;
                    csr &= !0x400;
                    self.set32(0x5004, 0)
                }
                if old & 4 != 0 && csr & 4 == 0 {
                    // Boot ROM ready mail after unhalt. Owner IPL copies only
                    // send the YAGCD 5.6.2.4 boot task after receiving it.
                    self.set32(0x5004, 0x8071feed)
                }
                self.set16(i, csr);
            }
            0x502a | 0x5028 if i + n == 0x502c => self.aram_dma(),
            0x5036 if self.wii.is_none() || old & 0x8000 == 0 || v & 0x8000 == 0 => {
                self.playing = None;
                self.dma_pos = 0;
                self.dma_phase = 0;
            }
            0x6c00 => {
                if v & 32 != 0 {
                    self.ai_phase = 0;
                    self.set32(0x6c08, 0)
                }
                self.set32(i, v & 0x57 | old & !v & 8)
            }
            0x6000 => self.set32(i, (old & !v & 0x54) | (v & 0x2a)),
            0x6004 => self.set32(i, old & !v & 4 | v & 2),
            0x601c => {
                self.di_due = if v & 1 != 0 {
                    self.cycles + 8192
                } else {
                    u64::MAX
                }
            }
            0x6434 => {
                self.set32(i, (old & !v & 0x90000000) | (v & 0x6ffffffe));
                if v & 1 != 0 {
                    self.serial((v >> 1 & 3) as usize)
                }
            }
            0x6438 => self.set32(i, old & !(v & 0x0f0f0f0f)),
            0x6800 | 0x6814 | 0x6828 => {
                let mut csr = (old & !v & 0x80a) | (v & 0x27f5);
                if let Some(Some(card)) = self.cards.get_mut((i - 0x6800) / 20) {
                    csr |= 0x1000;
                    if old & 0x380 == 0x80 && csr & 0x380 != 0x80 && card.deselect() {
                        csr |= 2;
                    }
                }
                self.set32(i, csr);
            }
            0x680c | 0x6820 | 0x6834 if v & 1 != 0 => {
                self.set32(i, v & !1);
                self.set32(i - 12, self.reg(i - 12) | 8);
                let slot = (i - 0x680c) / 20;
                if slot < 2 && self.reg(i - 12) & 0x380 == 0x80 && self.cards[slot].is_some() {
                    self.card_transfer(slot, v);
                } else if v & 0xc == 0 {
                    let command = self.reg(i + 4);
                    self.set32(i + 4, 0);
                    if v & 2 != 0 {
                        let start = (self.reg(i - 8) & 0x3ffffe0) as usize;
                        let end = start + (self.reg(i - 4) & 0x3ffffe0) as usize;
                        if end <= RAM {
                            self.ram[start..end].fill(0);
                            if i == 0x680c
                                && self.reg(0x6800) & 0x380 == 0x100
                                && command < 0x08000000
                            {
                                let offset = (command >> 6) as usize;
                                if let Some(rom) = &self.ipl {
                                    if let Some(src) = rom.get(offset..offset + end - start) {
                                        self.ram[start..end].copy_from_slice(src);
                                    }
                                } else {
                                    crate::font::read(offset, &mut self.ram[start..end])
                                }
                            } else if i == 0x680c
                                && self.reg(0x6800) & 0x380 == 0x100
                                && command == 0x20000100
                                && end - start >= 64
                            {
                                // Return a valid SRAM settings block even with no card.
                                // Flag 2 selects stereo. The four big-endian words
                                // at 0x0c have sums 4 and 0xfff8 (complemented).
                                self.ram[start + 0x13] = 4;
                                self.ram[start..start + 4].copy_from_slice(&[0, 4, 0xff, 0xf8]);
                                if self.ipl.is_some() {
                                    // YAGCD 10.5.1 lists bits 5 and 3 set on a
                                    // configured console. Checksums per 10.5.3
                                    // over the four words at 0x0c.
                                    self.ram[start + 0x13] = 0x2c;
                                    let (mut c1, mut c2) = (0u16, 0u16);
                                    for w in self.ram[start + 0x0c..start + 0x14].chunks_exact(2) {
                                        let v = u16::from_be_bytes([w[0], w[1]]);
                                        c1 = c1.wrapping_add(v);
                                        c2 = c2.wrapping_add(v ^ 0xffff);
                                    }
                                    self.ram[start..start + 2].copy_from_slice(&c1.to_be_bytes());
                                    self.ram[start + 2..start + 4]
                                        .copy_from_slice(&c2.to_be_bytes());
                                }
                                for (slot, card) in self.cards.iter().enumerate() {
                                    if card.is_some() {
                                        self.ram[start + 0x3a + slot] = 0xff;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        self.interrupts();
    }
    pub fn change_card(&mut self, slot: crate::Slot, card: Option<crate::card::Card>) {
        let flags = if card.is_some() { 0x1800 } else { 0x800 };
        let i = slot as usize;
        self.cards[i] = card;
        let base = 0x6800 + i * 20;
        self.set32(base, (self.reg(base) & !0x1002) | flags);
        self.interrupts();
    }
    fn card_transfer(&mut self, slot: usize, ctrl: u32) {
        let base = 0x6800 + slot * 20;
        let mode = ctrl & 12;
        if ctrl & 2 == 0 {
            let len = 1 + ((ctrl >> 4) & 3) as usize;
            let mut data = self.reg(base + 16).to_be_bytes();
            self.cards[slot]
                .as_mut()
                .unwrap()
                .transfer(&mut data[..len], mode);
            if mode != 4 {
                self.set32(base + 16, u32::from_be_bytes(data));
            }
        } else {
            let start = (self.reg(base + 4) & 0x3ffffe0) as usize;
            let len = (self.reg(base + 8) & 0x3ffffe0) as usize;
            if let Some(buf) = self.ram.get_mut(start..start + len) {
                self.cards[slot].as_mut().unwrap().transfer(buf, mode);
            }
        }
    }
    fn aram_dma(&mut self) {
        let m = (self.reg(0x5020) & 0x3ffffe0) as usize;
        let a = (self.reg(0x5024) & 0x3ffffe0) as usize;
        let count = self.reg(0x5028);
        let n = (count & 0x3ffffe0) as usize;
        if m + n <= RAM && a + n <= self.aram.len() {
            let main = &mut self.ram[m..m + n];
            if count >> 31 == 0 {
                // Retire speculative DSP work before a write. No full ARAM
                // copy is needed in the steady state.
                self.mixer.cancel_prediction();
                std::sync::Arc::make_mut(&mut self.aram)[a..a + n].copy_from_slice(main)
            } else {
                main.copy_from_slice(&self.aram[a..a + n])
            }
        } else if count >> 31 != 0 && m + n <= RAM {
            self.ram[m..m + n].fill(0)
        }
        self.set32(0x5020, (m + n) as u32);
        self.set32(0x5024, (a + n) as u32);
        self.set32(0x5028, count & 0x80000000);
        self.io[0x500b] |= 32;
    }
    // Restore the phase at the last skipped service boundary before
    // changing any timed register. No transfer or sample was due there.
    pub fn catch_up(&mut self) {
        let at = self.cycles & !255;
        if at > self.audio_time {
            self.sound(at - self.audio_time);
            self.audio_time = at;
        }
    }
    // Stop at the first tick that could expose a sample, DMA or DSP reply.
    #[cfg(all(
        feature = "dynarec",
        any(
            target_arch = "x86_64",
            all(target_os = "macos", target_arch = "aarch64")
        )
    ))]
    pub fn poll_limit(&self) -> u64 {
        if self.mixer.pending_poll() || self.dsp_lle.as_ref().is_some_and(|d| d.active()) {
            return self.cycles;
        }
        let mut delta = (self.clock() - self.sample_phase).div_ceil(48000);
        let ctrl = self.reg(0x6c00);
        if ctrl & 1 != 0 {
            let rate = if ctrl & 2 != 0 { 48000 } else { 32000 };
            delta = delta.min((self.clock() - self.ai_phase).div_ceil(rate));
        }
        let due = self.di_due.min(self.audio_time + delta);
        (due + 255) & !255
    }
    // DMAU and DMAL split a seven-bit count of 32-byte lines.
    // Transfers complete at the trigger write, so the queue stays empty.
    pub fn locked_dma(&mut self, upper: u32, lower: u32) {
        let mem = (upper as usize) & self.dma_address_mask() & !31;
        let cache = (lower as usize) & 0x3fe0;
        let lines = ((upper & 31) << 2) | (lower >> 2 & 3);
        let len = if lines == 0 {
            4096
        } else {
            lines as usize * 32
        };
        let mut banks = crate::wii::banks(&mut self.ram, &mut self.wii);
        let Some(main) = banks.get_mut(mem..mem + len) else {
            return;
        };
        let Some(local) = self.locked.get_mut(cache..cache + len) else {
            return;
        };
        if lower & 16 != 0 {
            local.copy_from_slice(main)
        } else {
            main.copy_from_slice(local)
        }
    }
    pub fn tick(&mut self) {
        if self.cycles >= self.di_due {
            self.di_due = u64::MAX;
            self.dvd();
            self.interrupts()
        }
        if let Some(dsp) = self.dsp_lle.as_deref_mut() {
            let mut mem = crate::dsp_lle::Mem {
                ram: &mut self.ram,
                aram: &mut self.aram,
            };
            dsp.run(self.cycles, &mut mem);
            self.sync_dsp();
        } else if let Some(reply) = self.mixer.poll(
            self.cycles,
            &mut self.ram,
            crate::mixer::Banks {
                aram: &self.aram,
                mem2: self.wii.as_ref().map_or(&[], |w| &w.mem2),
            },
        ) {
            self.mail_reply = reply;
            self.set32(0x5004, 0xdcd10004);
            self.io[0x500b] |= 128;
            self.interrupts()
        }
        self.sound(self.cycles - self.audio_time);
        self.audio_time = self.cycles;
    }
    /// Mirror the interpreter's mailboxes, halt state and CPU interrupt
    /// request into the DSP registers the CPU reads.
    fn sync_dsp(&mut self) {
        let Some(dsp) = self.dsp_lle.as_deref_mut() else {
            return;
        };
        let mail = (u32::from(dsp.dmb_full) << 31) | dsp.dmb;
        let pending = dsp.cmb_full;
        let halted = dsp.halted;
        let irq = std::mem::take(&mut dsp.irq_cpu);
        self.set32(0x5004, mail);
        if pending {
            self.io[0x5000] |= 0x80
        } else {
            self.io[0x5000] &= 0x7f
        }
        if halted {
            self.io[0x500b] |= 4
        }
        if irq {
            self.io[0x500b] |= 0x80;
            self.interrupts()
        }
    }
    fn dvd(&mut self) {
        let cmd = self.reg(0x6008);
        let id = cmd & 255 == 0x40;
        let pos = if id {
            0
        } else {
            (self.reg(0x600c) as u64) << 2
        };
        let m = (self.reg(0x6014) & 0x3ffffe0) as usize;
        let n = (self.reg(0x6018) & 0x3ffffe0) as usize;
        let ok = match cmd >> 24 {
            0xa8 => {
                self.reads += 1;
                self.last_read = pos as u32;
                if let Some(part) = &mut self.wii_disc {
                    m + n <= RAM && part.read(pos, &mut self.ram[m..m + n]).is_ok()
                } else {
                    m + n <= RAM
                        && self.disc.as_mut().is_some_and(|f| {
                            f.seek(SeekFrom::Start(pos))
                                .and_then(|_| f.read_exact(&mut self.ram[m..m + n]))
                                .is_ok()
                        })
                }
            }
            0x12 if n >= 32 && m + n <= RAM => {
                self.ram[m..m + 32].fill(0);
                self.put(m + 4, 0x20020402);
                true
            }
            0xe0 | 0xe2 => {
                self.set32(0x6020, 0);
                true
            }
            0xab | 0xe1 | 0xe3 | 0xe4 => true,
            _ => false,
        };
        self.io[0x601f] &= !1;
        self.io[0x6003] |= if ok { 16 } else { 4 };
        if ok {
            self.set32(0x6018, 0);
            self.set32(0x6014, (m + n) as u32)
        }
    }
    fn serial(&mut self, port: usize) {
        self.transfers += 1;
        let mut status = self.reg(0x6434) & !0x20000000;
        if let Some(pad) = self.pads[port] {
            let packet = match self.io[0x6480] {
                0 | 255 => [9, 0, 3, 0, 0, 0, 0, 0],
                65 | 66 => [0, 128, 128, 128, 128, 128, 0, 0],
                _ => pad.bytes(),
            };
            self.io[0x6480..0x6488].copy_from_slice(&packet);
        } else {
            status |= 0x20000000;
            self.io[0x6438 + port] |= 8
        }
        self.set32(0x6434, status | 0x80000000);
    }
    fn interrupts(&mut self) {
        let mut v = self.reg(0x3000) & !0xf7c;
        if self.half(2) & 0x22 == 0x22 && self.half(0) & 16 != 0 {
            v |= 0x800
        }
        let di = self.reg(0x6000);
        let si = self.reg(0x6434);
        let dsp = self.half(0x500a);
        let pe = self.half(0x100a);
        if self.reg(0x6c00) & 12 == 12 {
            v |= 32
        }
        if di & (di << 1) & 0x54 != 0 {
            v |= 4
        }
        if si & (si << 1) & 0x90000000 != 0 {
            v |= 8
        }
        if [0x6800, 0x6814, 0x6828].iter().any(|&p| {
            let r = self.reg(p);
            r & (r << 1) & 0x80a != 0
        }) {
            v |= 16
        }
        if dsp & (dsp >> 1) & 0xa8 != 0 {
            v |= 64
        }
        if (0..4).any(|j| self.io[0x2030 + 4 * j] & 0x90 == 0x90) {
            v |= 256
        }
        v |= (pe & (pe >> 2) & 3) << 9;
        if let Some(wii) = &self.wii {
            v = (v & !0x4000) | (u32::from(wii.irq()) << 14);
        }
        self.set32(0x3000, v);
        self.irq = v & self.reg(0x3004) != 0;
    }
    pub fn valid(&self) -> bool {
        self.audio_time <= self.cycles
            && self.cycles - self.audio_time <= 256
            && self.sample_phase < self.clock()
            && self.ai_phase < self.clock()
            && self.dma_pos < 1 << 20
            && self.playing.is_none_or(|(_, length)| {
                self.wii.is_some() && self.dma_pos < length && self.half(0x5036) & 0x8000 != 0
            })
            && self.dma_phase < 3
            && self.mixer.valid()
    }
    pub fn clock(&self) -> u64 {
        if self.wii.is_some() {
            729_000_000
        } else {
            486_000_000
        }
    }
    pub fn field_cycles(&self) -> u64 {
        if self.pal {
            self.clock() / 50
        } else {
            self.clock() / 60000 * 1001
        }
    }
    pub fn lines(&self) -> u64 {
        if self.pal { 625 } else { 525 }
    }
    fn half_width(&self) -> u64 {
        match self.half(0x2006) & 1023 {
            0 if self.pal => 432,
            0 => 429,
            n => u64::from(n),
        }
    }
    // Interlaced VCT counts complete frame lines. Field two starts in
    // the second half of a line. Non-interlaced modes restart each field.
    fn beam_half(&self, line: u64) -> u64 {
        if self.half(0x2002) & 5 == 1 && (self.cycles / self.field_cycles()) & 1 != 0 {
            line + self.lines()
        } else {
            line
        }
    }
    pub fn scan(&mut self, line: u64) {
        let beam = self.beam_half(line);
        let half = self.half_width();
        let mut changed = line == 0;
        for j in 0..4 {
            let i = 0x2030 + 4 * j;
            let y = (self.half(i) & 1023) as u64;
            let h = (self.half(i + 2) & 2047) as u64;
            if y != 0
                && h <= 2 * half
                && (y - 1) * 2 + u64::from(h > half) == beam
                && self.io[i] & 16 != 0
            {
                changed |= self.io[i] & 128 == 0;
                self.io[i] |= 128
            }
        }
        // A real remote reports about 100 times a second. Two reports each
        // field come closest; some games ignore a pointer that is slower.
        if line == self.lines() / 2
            && let Some(wii) = &mut self.wii
        {
            wii.update_remote(&mut self.ram, self.pads[0]);
        }
        if line == 0 {
            if let Some(wii) = &mut self.wii {
                // Both trigger clicks during boot select a temporary Wii
                // session. The shortcut is inactive after ten guest seconds.
                let chord = crate::buttons::L | crate::buttons::R;
                if self.cycles < 10 * 729_000_000
                    && self.pads[0].is_some_and(|p| p.buttons & chord == chord)
                {
                    wii.storage.guest_boot();
                }
                wii.update_remote(&mut self.ram, self.pads[0]);
            }
            for port in 0..4 {
                if self.reg(0x6430) & (128 >> port) != 0
                    && let Some(p) = self.pads[port]
                {
                    let i = 0x6404 + 12 * port;
                    self.io[i..i + 8].copy_from_slice(&p.bytes());
                    self.io[0x6438 + port] |= 32;
                    self.io[0x6434] |= 16;
                }
            }
        }
        if changed {
            self.interrupts()
        }
    }
    pub fn sound(&mut self, cycles: u64) {
        let ctrl = self.reg(0x6c00);
        if ctrl & 1 != 0 {
            self.ai_phase += cycles * if ctrl & 2 != 0 { 48000 } else { 32000 };
            while self.ai_phase >= self.clock() {
                self.ai_phase -= self.clock();
                let sample = self.reg(0x6c08).wrapping_add(1);
                self.set32(0x6c08, sample);
                if ctrl & 16 == 0 && sample == self.reg(0x6c0c) {
                    self.io[0x6c03] |= 8;
                    self.interrupts()
                }
            }
        }
        self.sample_phase += cycles * 48000;
        while self.sample_phase >= self.clock() {
            self.sample_phase -= self.clock();
            let mut lr = [0; 2];
            let ctrl = self.half(0x5036);
            let programmed = (self.reg(0x5030), (ctrl & 32767) * 32);
            let (start, bytes) = self.playing.unwrap_or(programmed);
            if ctrl & 32768 != 0 && bytes != 0 {
                if self.wii.is_some() {
                    self.playing = Some((start, bytes));
                }
                let p = (start as usize & self.dma_address_mask() & !31) + self.dma_pos as usize;
                let slow = self.reg(0x6c00) & 64 != 0;
                let next = if self.dma_pos + 4 < bytes {
                    Some(p + 4)
                } else if self.wii.is_some() && programmed.1 != 0 {
                    Some(programmed.0 as usize & self.dma_address_mask() & !31)
                } else {
                    None
                };
                let banks = crate::wii::banks(&mut self.ram, &mut self.wii);
                if let Some(sample) = banks.get(p..p + 4) {
                    lr = [get(sample, 2) as i16, get(&sample[2..], 2) as i16];
                }
                if slow
                    && self.dma_phase != 0
                    && let Some(next) = next.and_then(|at| banks.get(at..at + 4))
                {
                    for (ch, sample) in lr.iter_mut().enumerate() {
                        let following = get(&next[2 * ch..], 2) as i16;
                        *sample = ((*sample as i32 * (3 - self.dma_phase as i32)
                            + following as i32 * self.dma_phase as i32)
                            / 3) as i16;
                    }
                }
                self.dma_phase += if slow { 2 } else { 3 };
                if self.dma_phase >= 3 {
                    self.dma_pos += 4;
                    self.dma_phase -= 3;
                }
                if self.dma_pos >= bytes {
                    self.dma_pos = 0;
                    // Latch before raising the interrupt. The handler queues
                    // the following block, sometimes more than a sample later.
                    self.playing = (self.wii.is_some() && programmed.1 != 0).then_some(programmed);
                    self.io[0x500b] |= 8;
                    self.interrupts()
                }
                let remaining = self.playing.map_or(bytes, |(_, len)| len) - self.dma_pos;
                self.set16(0x503a, remaining / 32);
            }
            if self.audio.len() < 192000 {
                // The DMA words are right then left. Host output is L/R.
                self.audio.extend([lr[1], lr[0]])
            }
        }
    }
}

#[test]
fn wii_audio_queues_changes_without_restarting_the_playing_buffer() {
    let mut b = Bus::new();
    b.enable_wii();
    for i in 0..16 {
        b.put(i * 4, ((i * 3) as u32) * 0x10001);
    }
    b.write(0xcc006c00, 4, 0x40);
    b.write(0xcc005036, 2, 0x8001);
    b.sound(30375); // two output samples at 48 kHz
    b.write(0xcc005030, 4, 32);
    b.write(0xcc005036, 2, 0x8002);
    b.sound(30375 * 6);
    assert_eq!(
        b.audio,
        (0..14).flat_map(|i| [i * 2, i * 2]).collect::<Vec<i16>>()
    );
    assert_eq!(b.playing, Some((32, 64)));
    assert_eq!(b.dma_pos, 4);
    b.write(0xcc005036, 2, 0);
    assert_eq!(b.playing, None);
    assert_eq!(b.dma_pos, 0);
}

#[test]
fn wii_audio_state_preserves_the_latched_buffer_during_a_queue_change() {
    let mut machine = crate::GameCube::new();
    let b = &mut machine.state.bus;
    b.enable_wii();
    b.put(4, 0x11112222);
    b.put(36, 0x33334444);
    b.write(0xcc005036, 2, 0x8001);
    b.sound(b.clock().div_ceil(48000));
    b.write(0xcc005030, 4, 32);
    b.write(0xcc005036, 2, 0x8002);
    let bytes = machine.save_state();
    let mut other = crate::GameCube::new();
    other.state.bus.enable_wii();
    other.load_state(&bytes).unwrap();
    let b = &mut other.state.bus;
    assert_eq!(b.playing, Some((0, 32)));
    assert_eq!(b.reg(0x5030), 32);
    b.sound(b.clock().div_ceil(48000));
    assert_eq!(&b.audio[2..], &[0x2222, 0x1111]);
}

#[test]
fn redirected_wii_fifo_stays_in_mem2_and_wraps() {
    let mut b = Bus::new();
    b.enable_wii();
    b.set16(2, 0);
    b.set32(0x300c, 0x10001000);
    b.set32(0x3010, 0x10001020);
    b.set32(0x3014, 0x10001034);
    b.write_pair(0xcc008000, 0x11223344, 0x55667788);
    b.write(0xcc008000, 4, 0x99aabbcc);
    assert_eq!(b.reg(0x3014), 0x10001000);
    b.write(0xcc008000, 1, 0x55);
    let mem = &b.wii.as_ref().unwrap().mem2;
    assert_eq!(
        &mem[0x1034..0x1040],
        &[
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc
        ]
    );
    assert_eq!(mem[0x1000], 0x55);
    assert_eq!(b.ram[0x1000..0x1040], [0; 64]);
}

#[test]
fn wii_locked_cache_and_audio_dma_select_the_second_bank() {
    let mut b = Bus::new();
    b.enable_wii();
    b.locked[..4].copy_from_slice(&[0x01, 0x23, 0xff, 0xff]);
    b.locked_dma(0x10002000, 4);
    assert_eq!(&b.ram[0x2000..0x2004], &[0; 4]);
    b.locked_dma(0x10002000, 0x20 | 16 | 4);
    assert_eq!(&b.locked[32..36], &[0x01, 0x23, 0xff, 0xff]);
    b.set32(0x5030, 0x10002000);
    b.set16(0x5036, 0x8001);
    b.sound(b.clock().div_ceil(48000));
    assert_eq!(&b.audio[..], &[-1, 0x123]);
}
