//! The address space of an application.
//!
//! References: WiiUBrew, "Cafe OS" (virtual memory map) and "Memory map" (sizes of MEM1
//! and of the areas of the processes); WUT headers coreinit/memory.h and memorymap.h;
//! copetti.org, "Wii U Architecture" (40 MB for the application in the foreground).
//!
//! All 4 GiB of guest addresses are reserved in the host, so that a guest address is an
//! offset from one host address. A block of 1 MiB gets memory with the first access.
//! Every access is checked before: against the end of the main area once this has all
//! its memory, otherwise with a table of the blocks. The table lies in the first page
//! of the guest addresses, which no application can reach, so native code finds it
//! without another register.
//!
//! Assumptions:
//! - The foreground bucket is at 0xe0000000. This rests on one public description.
//! - The overlay arena is empty whenever it is enabled.
//! - The addresses below 0x50000000 are accessible as a whole. An application sees the
//!   real limits by the bounds of its heaps.
//! - The address of the windows to tiled surfaces is an own choice.
use super::{marks::Marks, tiles::Plane};
use crate::cpu::CpuBus;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de, ser::SerializeSeq};
use std::sync::{
    Mutex, MutexGuard, PoisonError,
    atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering::Relaxed},
};

/// Unit of saved memory.
const PAGE: usize = 65536;
/// The first address that belongs to the application.
pub(super) const FIRST: u32 = 0x1_0000;
/// End of the main area, which holds the system, the code, the data and MEM2.
pub(super) const LIMIT: usize = 0x5000_0000;
/// Writes by the system of this size and more are marked for the renderer.
const LARGE: usize = 256;
/// Core cycles for each tick of the time base (1243.125 and 62.15625 MHz).
pub(super) const TICK: u64 = 20;
/// Ticks of the time base in a second.
pub(super) const SECOND: u64 = 62_156_250;

/// Start and size of an area outside of the main one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Area(pub u32, pub u32);
impl Area {
    pub const fn end(self) -> u32 {
        self.0 + self.1
    }
    fn contains(self, p: u32, n: usize) -> bool {
        let at = p.wrapping_sub(self.0);
        at <= self.1 && n <= (self.1 - at) as usize
    }
}
pub(super) const MEM1: Area = Area(0xf400_0000, 32 << 20);
pub(super) const BUCKET: Area = Area(0xe000_0000, 40 << 20);
/// Only usable while it is enabled.
pub(super) const OVERLAY: Area = Area(0xa000_0000, 448 << 20);
/// Data of the system for all applications. They cannot change it.
pub(super) const SHARED: Area = Area(0xf800_0000, 48 << 20);
/// The locked caches of the cores. Their address is not in the public documents. One title
/// tells them from ordinary memory by it: 0x01300000, 0xe8000000 and 0xefe00000 are too low
/// for it, this one works.
pub(super) const LOCKED: Area = Area(0xffc0_0000, 1 << 20);
/// Tiled surfaces as rows of elements. Every window has blocks of its own.
pub(super) const WINDOWS: Area = Area(0xe800_0000, 64 << 20);
/// After so many single accesses a window gets a copy of the surface.
const SINGLE: u32 = 4096;

/// The whole guest space and unused addresses on both sides.
const SPACE: usize = (1u64 << 32) as usize;
const GUARD: usize = 1 << 20;
/// Size of a block and its logarithm.
pub(super) const SHIFT: u32 = 20;
pub(super) const BLOCK: usize = 1 << SHIFT;
const BLOCKS: usize = 1 << (32 - SHIFT);
/// Bits in the table: the block can be read or written, and it has memory.
pub(super) const READ: u8 = 1;
pub(super) const WRITE: u8 = 2;
const HELD: u8 = 4;
/// With this many blocks in use the main area gets all of its memory at once. Translated
/// code then checks an address with one comparison instead of the table.
const MANY: u32 = 64;

/// Host memory with addresses that have to be made usable.
#[cfg(windows)]
mod host {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(at: *mut u8, len: usize, kind: u32, protect: u32) -> *mut u8;
        fn VirtualFree(at: *mut u8, len: usize, kind: u32) -> i32;
    }
    pub fn reserve(len: usize) -> *mut u8 {
        // MEM_RESERVE, PAGE_NOACCESS.
        // SAFETY: a new reservation at an address chosen by the host.
        unsafe { VirtualAlloc(std::ptr::null_mut(), len, 0x2000, 1) }
    }
    /// Makes pages usable. New ones are zero, others keep their contents.
    pub unsafe fn commit(at: *mut u8, len: usize) -> bool {
        // SAFETY: inside a reservation of the caller. MEM_COMMIT, PAGE_READWRITE.
        unsafe { !VirtualAlloc(at, len, 0x1000, 4).is_null() }
    }
    /// Gives the memory back and keeps the addresses.
    pub unsafe fn drop_pages(at: *mut u8, len: usize) -> bool {
        // SAFETY: inside a reservation of the caller. MEM_DECOMMIT.
        unsafe { VirtualFree(at, len, 0x4000) != 0 }
    }
    pub unsafe fn release(base: *mut u8, _: usize) {
        // SAFETY: the caller passes its reservation. MEM_RELEASE.
        unsafe { VirtualFree(base, 0, 0x8000) };
    }
}
#[cfg(unix)]
mod host {
    use std::ffi::c_void;
    unsafe extern "C" {
        fn mmap(at: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, from: i64) -> *mut u8;
        fn mprotect(at: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(at: *mut c_void, len: usize) -> i32;
    }
    // MAP_PRIVATE | MAP_ANONYMOUS, on Linux also MAP_NORESERVE.
    const NEW: i32 = if cfg!(any(target_os = "linux", target_os = "android")) {
        0x4022
    } else {
        0x1002
    };
    const FIXED: i32 = 0x10;
    pub fn reserve(len: usize) -> *mut u8 {
        // SAFETY: a new mapping without access at an address chosen by the host.
        let p = unsafe { mmap(std::ptr::null_mut(), len, 0, NEW, -1, 0) };
        if p as isize == -1 {
            std::ptr::null_mut()
        } else {
            p
        }
    }
    pub unsafe fn commit(at: *mut u8, len: usize) -> bool {
        // SAFETY: inside a reservation of the caller. PROT_READ | PROT_WRITE.
        unsafe { mprotect(at.cast(), len, 3) == 0 }
    }
    pub unsafe fn drop_pages(at: *mut u8, len: usize) -> bool {
        // SAFETY: replaces a part of the reservation of the caller by a new one.
        unsafe { mmap(at.cast(), len, 0, NEW | FIXED, -1, 0) == at }
    }
    pub unsafe fn release(base: *mut u8, len: usize) {
        // SAFETY: the caller passes its reservation.
        unsafe { munmap(base.cast(), len) };
    }
}
#[cfg(not(any(unix, windows)))]
mod host {
    pub fn reserve(_: usize) -> *mut u8 {
        std::ptr::null_mut()
    }
    pub unsafe fn commit(_: *mut u8, _: usize) -> bool {
        false
    }
    pub unsafe fn drop_pages(_: *mut u8, _: usize) -> bool {
        false
    }
    pub unsafe fn release(_: *mut u8, _: usize) {}
}

/// An access to a window goes to the place in the surface, as on a console. With many of
/// them and for the system the window gets memory with a copy instead. Its blocks have the
/// bits READ and WRITE only then.
struct Window {
    at: u32,
    len: usize,
    /// Bytes from one row to the next.
    stride: usize,
    plane: Plane,
    /// Single accesses so far.
    count: u32,
    /// READ with a copy and WRITE when that may have changed.
    copy: u8,
}
impl Window {
    fn contains(&self, p: u32, n: usize) -> bool {
        Area(self.at, self.len as u32).contains(p, n)
    }
    fn blocks(&self) -> std::ops::Range<usize> {
        let first = self.at as usize >> SHIFT;
        first..first + self.len.div_ceil(BLOCK)
    }
    /// Address of a byte in the surface and the bytes from there to the end of the element.
    /// There is none for the space behind a row.
    fn place(&self, p: u32) -> Option<(u32, usize)> {
        let at = (p - self.at) as usize;
        let (y, x) = (at / self.stride, at % self.stride);
        let (x, inner) = (x / self.plane.bytes, x % self.plane.bytes);
        (x < self.plane.width && y < self.plane.height).then(|| {
            let start = self.plane.place(x, y, 0);
            (start + inner as u32, self.plane.bytes - inner)
        })
    }
}

struct Space(*mut u8);
// SAFETY: the memory belongs to this object alone. Shared references only read the
// contents. They change the table, whose entries are atomic, and add memory of zeros,
// which may happen twice.
unsafe impl Send for Space {}
unsafe impl Sync for Space {}
impl Drop for Space {
    fn drop(&mut self) {
        // SAFETY: reserved by Memory::open and not used any more.
        unsafe { host::release(self.0.sub(GUARD), SPACE + 2 * GUARD) }
    }
}

pub(super) struct Memory {
    /// Host address of guest address 0.
    space: Space,
    /// The main area has all of its memory.
    whole: AtomicBool,
    /// Its blocks with memory until then.
    held: AtomicU32,
    /// The host had no memory left.
    starved: AtomicBool,
    overlay: bool,
    /// Size of the shared font.
    font: u32,
    /// Time in core cycles.
    pub cycles: u64,
    pub fault: Option<u32>,
    /// What the renderer has to look at again. Not saved.
    pub marks: Marks,
    /// Not saved. The part for graphics opens them again.
    windows: Mutex<Vec<Window>>,
}

#[derive(Serialize, Deserialize)]
struct Saved {
    overlay: bool,
    /// The font belongs to what the application sees, so a state brings its own.
    font: Page,
    pages: Pages,
    cycles: u64,
}
struct Pages(Memory);

impl Memory {
    pub fn open() -> Result<Self, String> {
        let error = "Not enough host addresses for the Wii U memory";
        let base = if size_of::<usize>() < 8 {
            std::ptr::null_mut()
        } else {
            host::reserve(SPACE + 2 * GUARD)
        };
        if base.is_null() {
            return Err(error.into());
        }
        // SAFETY: the reservation is larger than the guard.
        let space = Space(unsafe { base.add(GUARD) });
        // SAFETY: the table is inside the reservation.
        if !unsafe { host::commit(space.0, BLOCKS) } {
            return Err(error.into());
        }
        Ok(Self {
            space,
            whole: AtomicBool::new(false),
            held: AtomicU32::new(0),
            starved: AtomicBool::new(false),
            overlay: false,
            font: 0,
            cycles: 0,
            fault: None,
            marks: Marks::new(1 << 32),
            windows: Mutex::default(),
        })
    }
    #[cfg(test)]
    pub fn new() -> Self {
        Self::open().unwrap()
    }
    /// True for addresses that an application may use at some time. An access still fails
    /// in the overlay arena while it is disabled, and when it writes shared data.
    #[inline]
    pub fn range(p: u32, n: usize) -> bool {
        Self::main(p, n)
            || [MEM1, BUCKET, OVERLAY, SHARED, LOCKED, WINDOWS]
                .iter()
                .any(|a| a.contains(p, n))
    }
    #[inline]
    fn main(p: u32, n: usize) -> bool {
        const SIZE: usize = LIMIT - FIRST as usize;
        let at = p.wrapping_sub(FIRST) as usize;
        at <= SIZE && n <= SIZE - at
    }
    /// True if an access would succeed now.
    pub fn allows(&self, p: u32, n: usize, write: bool) -> bool {
        Self::range(p, n)
            && !(OVERLAY.contains(p, n) && !self.overlay)
            && !(SHARED.contains(p, n) && write)
            && (!WINDOWS.contains(p, n) || self.opened().iter().any(|w| w.contains(p, n)))
    }
    /// Host address of guest address 0. An access behind it has to be checked before
    /// with `whole` or with the table of blocks at this address.
    #[cfg_attr(
        not(all(feature = "dynarec", target_arch = "x86_64")),
        allow(dead_code)
    )]
    pub fn base(&mut self) -> *mut u8 {
        self.space.0
    }
    /// All addresses from `FIRST` to `LIMIT` have memory.
    #[inline]
    pub fn whole(&self) -> bool {
        self.whole.load(Relaxed)
    }
    /// The host had no memory for an access.
    pub fn starved(&self) -> bool {
        self.starved.load(Relaxed)
    }
    /// Behaves like a host without memory from now on.
    #[cfg(test)]
    pub fn starve(&self) {
        self.starved.store(true, Relaxed);
    }
    fn table(&self) -> &[AtomicU8; BLOCKS] {
        // SAFETY: this memory has been usable since `open` and only holds the table.
        unsafe { &*self.space.0.cast() }
    }
    /// Checks an access and gives the addresses memory.
    #[inline]
    fn reach(&self, p: u32, n: usize, write: bool) -> bool {
        self.ready(p, n, write) || self.find(p, n, write)
    }
    /// The access is possible without anything else.
    #[inline]
    fn ready(&self, p: u32, n: usize, write: bool) -> bool {
        if self.whole() && Self::main(p, n) {
            return true;
        }
        let entry = self.table()[p as usize >> SHIFT].load(Relaxed);
        let bit = if write { WRITE } else { READ };
        let inside = n <= BLOCK - (p as usize & (BLOCK - 1));
        entry & bit != 0 && inside
    }
    #[inline(never)]
    fn find(&self, p: u32, n: usize, write: bool) -> bool {
        if !self.allows(p, n, write) {
            return false;
        }
        if n == 0 {
            return true;
        }
        if WINDOWS.contains(p, n) {
            return self.copy_window(p, write);
        }
        let first = p as usize >> SHIFT;
        let last = (p as usize + n - 1) >> SHIFT;
        (first..=last).all(|block| self.hold(block))
    }
    /// Gives a block of a valid area its memory.
    fn hold(&self, block: usize) -> bool {
        let entry = &self.table()[block];
        if entry.load(Relaxed) & HELD != 0 {
            return true;
        }
        #[cfg(test)]
        if self.starved() {
            return false;
        }
        // The start of the first block is the table.
        // SAFETY: inside the reservation.
        if !unsafe { host::commit(self.space.0.add(block << SHIFT), BLOCK) } {
            self.starved.store(true, Relaxed);
            return false;
        }
        let start = (block as u32) << SHIFT;
        let bits = match block {
            // Not all of it is valid.
            0 => HELD,
            _ if SHARED.contains(start, BLOCK) => HELD | READ,
            _ => HELD | READ | WRITE,
        };
        entry.store(bits, Relaxed);
        if start < LIMIT as u32 && self.held.fetch_add(1, Relaxed) + 1 == MANY {
            self.complete();
        }
        true
    }
    /// Gives the main area all of its memory. Without success it stays as it is.
    pub fn complete(&self) -> bool {
        // SAFETY: inside the reservation. The table keeps its contents.
        if !unsafe { host::commit(self.space.0, LIMIT) } {
            self.held.store(0, Relaxed);
            return false;
        }
        let table = self.table();
        table[0].store(HELD, Relaxed);
        for entry in &table[1..LIMIT >> SHIFT] {
            entry.store(HELD | READ | WRITE, Relaxed);
        }
        self.whole.store(true, Relaxed);
        true
    }

    fn opened(&self) -> MutexGuard<'_, Vec<Window>> {
        self.windows.lock().unwrap_or_else(PoisonError::into_inner)
    }
    /// Shows a surface as rows of `stride` bytes from the start of a free block on.
    pub fn open_window(&mut self, at: u32, plane: Plane, stride: usize) -> Result<(), String> {
        let len = stride * plane.height;
        self.view(plane.base, plane.extent)?;
        let new = Window {
            at,
            len,
            stride,
            plane,
            count: 0,
            copy: 0,
        };
        let blocks = new.blocks();
        let list = self
            .windows
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        let used = |w: &Window| w.blocks().start < blocks.end && blocks.start < w.blocks().end;
        if at as usize % BLOCK != 0
            || !WINDOWS.contains(at, len)
            || len == 0
            || stride < plane.row()
            || WINDOWS.contains(plane.base, 1)
            || list.iter().any(used)
        {
            return Err("invalid linear window".into());
        }
        list.push(new);
        Ok(())
    }
    /// False if there is no window with this start.
    pub fn close_window(&mut self, at: u32) -> Result<bool, String> {
        let Some(i) = self.opened().iter().position(|w| w.at == at) else {
            return Ok(false);
        };
        self.settle_window(i)?;
        self.opened().swap_remove(i);
        Ok(true)
    }
    /// Puts changes in copies to their surfaces and drops the copies.
    pub fn settle_windows(&mut self) -> Result<(), String> {
        let count = self.opened().len();
        (0..count).try_for_each(|i| self.settle_window(i))
    }
    /// Start and size of the memory of all surfaces with a window.
    pub fn windows(&self) -> Vec<(u32, usize)> {
        let list = self.opened();
        list.iter()
            .map(|w| (w.plane.base, w.plane.extent))
            .collect()
    }
    fn settle_window(&mut self, i: usize) -> Result<(), String> {
        let list = self
            .windows
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        let w = &mut list[i];
        let (plane, stride, copy) = (w.plane, w.stride, std::mem::take(&mut w.copy));
        if copy == 0 {
            return Ok(());
        }
        let (at, len, blocks) = (w.at as usize, w.len, w.blocks());
        for block in blocks {
            self.table()[block].store(HELD, Relaxed);
        }
        if copy & WRITE == 0 {
            return Ok(());
        }
        // SAFETY: a window with a copy has memory, which is outside of all surfaces.
        let data = unsafe { std::slice::from_raw_parts(self.space.0.add(at), len) };
        plane.store(self, 0, data, stride, (plane.width, plane.height))?;
        self.marks.mark(plane.base, plane.extent);
        Ok(())
    }
    /// Gives the window at an address its copy.
    fn copy_window(&self, p: u32, write: bool) -> bool {
        let mut list = self.opened();
        let Some(w) = list.iter_mut().find(|w| w.contains(p, 1)) else {
            return false;
        };
        if w.copy == 0 {
            let Ok(guest) = self.view(w.plane.base, w.plane.extent) else {
                return false;
            };
            if !w.blocks().all(|block| self.hold(block)) {
                return false;
            }
            // SAFETY: the blocks have memory. Nothing refers to them without the bits in the
            // table, and only this place sets them, while it holds the lock.
            let data =
                unsafe { std::slice::from_raw_parts_mut(self.space.0.add(w.at as usize), w.len) };
            if w.stride > w.plane.row() {
                data.fill(0);
            }
            if w.plane.load_from(guest, 0, data, w.stride).is_err() {
                return false;
            }
        }
        w.copy |= if write { READ | WRITE } else { READ };
        for block in w.blocks() {
            self.table()[block].store(HELD | w.copy, Relaxed);
        }
        true
    }
    /// A single access to a window. None if it has to go to the copy.
    #[inline(never)]
    fn through(&mut self, p: u32, n: usize, v: Option<u32>) -> Option<u32> {
        let list = self
            .windows
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        let w = list.iter_mut().find(|w| w.contains(p, n))?;
        w.count += 1;
        if w.copy != 0 || w.count > SINGLE {
            return None;
        }
        let (mut done, mut out) = (0, 0u32);
        let mut parts = [(0, 0, 0); 4];
        let mut count = 0;
        while done < n {
            let (at, len) = w.place(p + done as u32).unwrap_or((0, 1));
            // A part has one, two or four bytes.
            let len = len.min(n - done);
            let len = 1 << len.ilog2();
            parts[count] = (at, len, 8 * (n - done - len));
            count += 1;
            done += len;
        }
        for &(at, len, shift) in &parts[..count] {
            match v {
                _ if at == 0 => {}
                None => out |= self.read(at, len) << shift,
                Some(v) => {
                    self.write(at, len, v >> shift);
                    self.marks.mark(at, len);
                }
            }
        }
        Some(out)
    }
    /// Blocks with memory, for tests.
    #[cfg(test)]
    pub fn blocks(&self) -> usize {
        let held = |e: &&AtomicU8| e.load(Relaxed) & HELD != 0;
        self.table().iter().filter(held).count()
    }

    pub fn overlay(&self) -> bool {
        self.overlay
    }
    /// Shows or hides the overlay arena. Its contents are lost when it is hidden.
    pub fn set_overlay(&mut self, on: bool) -> Result<(), String> {
        if self.overlay && !on {
            let first = OVERLAY.0 as usize >> SHIFT;
            for block in first..OVERLAY.end() as usize >> SHIFT {
                if self.table()[block].swap(0, Relaxed) & HELD == 0 {
                    continue;
                }
                // SAFETY: inside the reservation. Nothing refers to the contents.
                if !unsafe { host::drop_pages(self.space.0.add(block << SHIFT), BLOCK) } {
                    return Err("The host kept memory of the Wii U overlay arena".into());
                }
            }
        }
        self.overlay = on;
        Ok(())
    }
    /// Puts a font into the shared data. An empty one removes it.
    pub fn set_font(&mut self, font: &[u8]) -> Result<(), String> {
        if font.len() > SHARED.1 as usize {
            return Err("The shared font is too large".into());
        }
        let old = self.font as usize;
        if !self.find(SHARED.0, old.max(font.len()), false) {
            return Err("Not enough host memory for the shared font".into());
        }
        // SAFETY: both parts have memory in the shared area, which holds nothing else.
        unsafe {
            let to = self.space.0.add(SHARED.0 as usize);
            to.write_bytes(0, old);
            to.copy_from_nonoverlapping(font.as_ptr(), font.len());
        }
        self.font = font.len() as u32;
        Ok(())
    }
    /// Address and size of the shared font.
    pub fn font(&self) -> Option<(u32, u32)> {
        (self.font != 0).then_some((SHARED.0, self.font))
    }

    pub fn ticks(&self) -> u64 {
        self.cycles / TICK
    }
    pub fn view(&self, p: u32, n: usize) -> Result<&[u8], String> {
        if !self.reach(p, n, false) {
            return Err(format!("Wii U read outside application memory at {p:08x}"));
        }
        // SAFETY: checked and with memory. Bytes have no invalid values.
        Ok(unsafe { std::slice::from_raw_parts(self.space.0.add(p as usize), n) })
    }
    /// The contents, if the addresses are in use. Unlike `view` this adds no memory.
    #[cfg(feature = "host-gpu")]
    pub fn peek(&self, p: u32, n: usize) -> Option<&[u8]> {
        let last = (p as usize + n.max(1) - 1) >> SHIFT;
        let held = |b: usize| {
            let entry = self.table().get(b);
            entry.is_some_and(|e| e.load(Relaxed) & (HELD | READ) == HELD | READ)
        };
        let used = (p as usize >> SHIFT..=last).all(held);
        used.then(|| self.view(p, n).ok())?
    }
    pub fn view_mut(&mut self, p: u32, n: usize) -> Result<&mut [u8], String> {
        if !self.reach(p, n, true) {
            return Err(format!("Wii U write outside application memory at {p:08x}"));
        }
        if n >= LARGE {
            self.marks.mark(p, n);
        }
        // SAFETY: as above, and no other reference exists.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.space.0.add(p as usize), n) })
    }
    pub fn bytes(&self, p: u32, out: &mut [u8]) -> Result<(), String> {
        out.copy_from_slice(self.view(p, out.len())?);
        Ok(())
    }
    pub fn put(&mut self, p: u32, data: &[u8]) -> Result<(), String> {
        self.view_mut(p, data.len())?.copy_from_slice(data);
        Ok(())
    }
    pub fn fill(&mut self, p: u32, len: usize, v: u8) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        if !self.allows(p, len, true) {
            return Err("Invalid Wii U memory fill".into());
        }
        self.view_mut(p, len)?.fill(v);
        Ok(())
    }
    /// A move of overlapping areas.
    pub fn copy(&mut self, to: u32, from: u32, len: usize) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        if !self.reach(to, len, true) || !self.reach(from, len, false) {
            return Err("invalid transfer".into());
        }
        // SAFETY: both ranges are checked and have memory.
        unsafe {
            let base = self.space.0;
            std::ptr::copy(base.add(from as usize), base.add(to as usize), len);
        }
        if len >= LARGE {
            self.marks.mark(to, len);
        }
        Ok(())
    }
    pub fn string(&self, p: u32) -> Result<String, String> {
        let mut v = vec![];
        for i in 0..1024 {
            let mut byte = [0];
            self.bytes(
                p.checked_add(i).ok_or("String address overflow")?,
                &mut byte,
            )?;
            let b = byte[0];
            if b == 0 {
                return String::from_utf8(v).map_err(|_| "Invalid guest filename".into());
            }
            v.push(b)
        }
        Err("Unterminated guest string".into())
    }
    #[inline]
    pub fn word(&mut self, p: u32) -> u32 {
        self.read(p, 4)
    }
    #[inline]
    pub fn set(&mut self, p: u32, v: u32) {
        self.write(p, 4, v)
    }
    pub fn long(&mut self, p: u32) -> u64 {
        u64::from(self.word(p)) << 32 | u64::from(self.word(p.wrapping_add(4)))
    }
    pub fn set_long(&mut self, p: u32, v: u64) {
        self.write_pair(p, (v >> 32) as u32, v as u32)
    }
}
impl CpuBus for Memory {
    /// The interpreter divides by the ratio of the older consoles.
    fn cycles(&self) -> u64 {
        self.cycles * 12 / TICK
    }
    #[inline]
    fn read(&mut self, p: u32, n: usize) -> u32 {
        if !self.ready(p, n, false) {
            if WINDOWS.contains(p, n)
                && let Some(v) = self.through(p, n, None)
            {
                return v;
            }
            if !self.find(p, n, false) {
                self.fault.get_or_insert(p);
                return 0;
            }
        }
        // SAFETY: checked, at most four bytes with memory.
        unsafe {
            let at = self.space.0.add(p as usize);
            match n {
                1 => u32::from(at.read()),
                2 => u32::from(u16::from_be(at.cast::<u16>().read_unaligned())),
                _ => {
                    debug_assert_eq!(n, 4);
                    u32::from_be(at.cast::<u32>().read_unaligned())
                }
            }
        }
    }
    #[inline]
    fn write(&mut self, p: u32, n: usize, v: u32) {
        if !self.ready(p, n, true) {
            if WINDOWS.contains(p, n) && self.through(p, n, Some(v)).is_some() {
                return;
            }
            if !self.find(p, n, true) {
                self.fault.get_or_insert(p);
                return;
            }
        }
        // SAFETY: as above.
        unsafe {
            let at = self.space.0.add(p as usize);
            match n {
                1 => at.write(v as u8),
                2 => at.cast::<u16>().write_unaligned((v as u16).to_be()),
                _ => {
                    debug_assert_eq!(n, 4);
                    at.cast::<u32>().write_unaligned(v.to_be())
                }
            }
        }
    }
    fn zero(&mut self, p: u32) {
        if self.fill(p & !31, 32, 0).is_err() {
            self.fault.get_or_insert(p);
        }
    }
    fn write_pair(&mut self, p: u32, h: u32, l: u32) {
        self.set(p, h);
        self.set(p.wrapping_add(4), l)
    }
    /// The registers DMA_U and DMA_L of the IBM PowerPC 750CL User's Manual: blocks of 32
    /// bytes, 0 stands for 128. Bit 4 is the direction. Both addresses are taken as they are.
    fn locked_dma(&mut self, upper: u32, lower: u32) {
        let (main, cache) = (upper & !31, lower & !31);
        let blocks = match (upper & 31) << 2 | lower >> 2 & 3 {
            0 => 128,
            n => n as usize,
        };
        let (to, from) = if lower & 16 != 0 {
            (cache, main)
        } else {
            (main, cache)
        };
        if self.copy(to, from, 32 * blocks).is_err() {
            self.fault.get_or_insert(main);
        }
    }
}

struct Raw<'a>(&'a [u8]);
impl Serialize for Raw<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(self.0)
    }
}
struct Page(Vec<u8>);
impl Serialize for Page {
    fn serialize<S: Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
        unreachable!("saved by Memory")
    }
}
impl<'de> Deserialize<'de> for Page {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl de::Visitor<'_> for V {
            type Value = Page;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a memory page")
            }
            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Page, E> {
                Ok(Page(v.to_vec()))
            }
            fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> Result<Page, E> {
                Ok(Page(v))
            }
        }
        d.deserialize_byte_buf(V)
    }
}
impl Memory {
    /// Number and contents of the pages that are not zero, without the font and windows.
    fn used(&self) -> impl Iterator<Item = (u32, &[u8])> {
        let blocks = (0..BLOCKS).filter(|&block| {
            self.table()[block].load(Relaxed) & HELD != 0
                && ![SHARED, WINDOWS]
                    .iter()
                    .any(|a| a.contains((block as u32) << SHIFT, BLOCK))
        });
        blocks
            // The first page holds the table.
            .flat_map(|block| block * (BLOCK / PAGE)..(block + 1) * (BLOCK / PAGE))
            .filter(|page| *page != 0)
            .map(|page| {
                // SAFETY: a page of a block with memory.
                let data =
                    unsafe { std::slice::from_raw_parts(self.space.0.add(page * PAGE), PAGE) };
                (page as u32, data)
            })
            .filter(|(_, page)| {
                // SAFETY: any bit pattern is a valid integer.
                let (a, b, c) = unsafe { page.align_to::<u128>() };
                b.iter().any(|v| *v != 0) || a.iter().chain(c).any(|v| *v != 0)
            })
    }
}
impl Serialize for Memory {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{Error, SerializeStruct};
        struct List<'a>(&'a Memory);
        impl Serialize for List<'_> {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                let mut seq = s.serialize_seq(Some(self.0.used().count()))?;
                for (i, page) in self.0.used() {
                    seq.serialize_element(&(i, Raw(page)))?;
                }
                seq.end()
            }
        }
        let font = self
            .view(SHARED.0, self.font as usize)
            .map_err(S::Error::custom)?;
        let mut out = s.serialize_struct("Saved", 4)?;
        out.serialize_field("overlay", &self.overlay)?;
        out.serialize_field("font", &Raw(font))?;
        out.serialize_field("pages", &List(self))?;
        out.serialize_field("cycles", &self.cycles)?;
        out.end()
    }
}
impl Serialize for Pages {
    fn serialize<S: Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
        unreachable!("saved by Memory")
    }
}
impl<'de> Deserialize<'de> for Pages {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> de::Visitor<'de> for V {
            type Value = Pages;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("memory pages")
            }
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Pages, A::Error> {
                let mut m = Memory::open().map_err(de::Error::custom)?;
                m.overlay = true;
                let mut next = 0;
                while let Some((i, page)) = seq.next_element::<(u32, Page)>()? {
                    let at = i.checked_mul(PAGE as u32);
                    // No window is open here.
                    let at = at.filter(|at| i >= next && m.allows(*at, PAGE, true));
                    let (Some(at), PAGE) = (at, page.0.len()) else {
                        return Err(de::Error::custom("invalid memory page"));
                    };
                    m.put(at, &page.0).map_err(de::Error::custom)?;
                    next = i + 1;
                }
                Ok(Pages(m))
            }
        }
        d.deserialize_seq(V)
    }
}
impl<'de> Deserialize<'de> for Memory {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let Saved {
            overlay,
            font,
            pages: Pages(mut m),
            cycles,
        } = Saved::deserialize(d)?;
        let first = OVERLAY.0 as usize >> SHIFT;
        let mut hidden = m.table()[first..OVERLAY.end() as usize >> SHIFT].iter();
        if !overlay && hidden.any(|e| e.load(Relaxed) != 0) {
            return Err(de::Error::custom("memory pages without their area"));
        }
        m.overlay = overlay;
        m.set_font(&font.0).map_err(de::Error::custom)?;
        m.cycles = cycles;
        Ok(m)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use bincode::Options;

    /// Both ways to find out whether an access is possible.
    fn both(check: impl Fn(&mut Memory)) {
        let mut m = Memory::new();
        check(&mut m);
        let mut m = Memory::new();
        assert!(m.complete());
        check(&mut m);
    }
    fn faults(m: &mut Memory, p: u32, n: usize, write: bool) -> bool {
        if write {
            m.write(p, n, 0x1234_5678);
        } else {
            m.read(p, n);
        }
        let fault = m.fault.take();
        assert!(fault.is_none_or(|at| at == p));
        assert_eq!(
            fault.is_none(),
            m.allows(p, n, write),
            "{p:08x} {n} {write}"
        );
        assert_eq!(
            fault.is_some(),
            m.view(p, n).is_err() || write && m.view_mut(p, n).is_err()
        );
        fault.is_some()
    }
    #[test]
    fn areas_end_where_the_map_says() {
        both(|m| {
            m.set_overlay(true).unwrap();
            for (start, end) in [
                (0x0001_0000, 0x5000_0000u32),
                (0xa000_0000, 0xbc00_0000),
                (0xe000_0000, 0xe280_0000),
                (0xf400_0000, 0xf600_0000),
                (0xf800_0000, 0xfb00_0000),
            ] {
                let shared = start == SHARED.0;
                for n in [1, 2, 4] {
                    for write in [false, true] {
                        let refused = shared && write;
                        assert!(faults(m, start - 1, n, write));
                        assert_eq!(faults(m, start, n, write), refused);
                        assert_eq!(faults(m, end - n as u32, n, write), refused);
                        assert!(faults(m, end - n as u32 + 1, n, write));
                        assert!(faults(m, end, n, write));
                    }
                }
                let size = (end - start) as usize;
                assert!(Memory::range(start, size) && !Memory::range(start, size + 1));
                assert!(!Memory::range(start - 1, 2));
            }
            for p in [0, 0xffff, 0x8000_0000, 0xffff_fffc, u32::MAX] {
                assert!(faults(m, p, 1, false) && faults(m, p, 4, true));
            }
        });
    }
    #[test]
    fn contents_of_all_areas_can_be_moved() {
        both(|m| {
            m.set_overlay(true).unwrap();
            let list = [
                0x1fff_fffa,
                MEM1.0,
                BUCKET.0 + 0xf_fff9,
                OVERLAY.0 + 0x1f_fffc,
            ];
            m.put(list[0], b"memory!").unwrap();
            for pair in list.windows(2) {
                m.copy(pair[1], pair[0], 7).unwrap();
                assert_eq!(m.view(pair[1], 7).unwrap(), b"memory!");
            }
            m.copy(list[3] + 2, list[3], 7).unwrap();
            assert_eq!(m.view(list[3], 9).unwrap(), b"mememory!");
            m.fill(MEM1.0, MEM1.1 as usize, 7).unwrap();
            assert_eq!(m.word(MEM1.end() - 4), 0x0707_0707);
            assert!(m.fill(MEM1.0, MEM1.1 as usize + 1, 7).is_err());
            assert!(m.copy(SHARED.0, list[0], 4).is_err());
            m.zero(MEM1.0 + 40);
            assert_eq!(m.long(MEM1.0 + 32), 0);
            assert_eq!(m.fault, None);
        });
    }
    #[test]
    fn the_overlay_arena_is_empty_when_it_comes_back() {
        both(|m| {
            let p = OVERLAY.0 + 0x123_4560;
            assert!(faults(m, p, 4, true) && !m.overlay());
            m.set_overlay(true).unwrap();
            m.set_overlay(true).unwrap();
            m.set(p, 5);
            m.set_overlay(true).unwrap();
            assert_eq!((m.word(p), m.overlay()), (5, true));
            let blocks = m.blocks();
            m.set_overlay(false).unwrap();
            assert_eq!(m.blocks(), blocks - 1);
            assert!(faults(m, p, 4, false));
            m.set_overlay(true).unwrap();
            assert_eq!((m.word(p), m.fault), (0, None));
        });
    }
    #[test]
    fn memory_is_taken_when_it_is_used() {
        let mut m = Memory::new();
        assert_eq!(m.blocks(), 0);
        m.set(0x1234_5678, 1);
        m.set(MEM1.0, 1);
        m.word(0x4fff_fffc);
        assert_eq!((m.blocks(), m.whole()), (3, false));
        // Text that crosses into the next block.
        m.put(0x200f_fffe, b"text\0").unwrap();
        assert_eq!(m.string(0x200f_fffe).unwrap(), "text");
        assert_eq!(m.blocks(), 5);
        m.view(0x2000_0000, 80 << 20).unwrap();
        assert!(m.whole());
        assert_eq!((m.word(0x1234_5678), m.word(MEM1.0)), (1, 1));
        assert_eq!(m.string(0x200f_fffe).unwrap(), "text");
        assert_eq!(m.blocks(), (LIMIT >> SHIFT) + 1);
    }
    fn options() -> impl Options {
        bincode::DefaultOptions::new()
    }
    #[test]
    fn states_hold_used_pages_of_all_areas_and_the_font_once() {
        let mut m = Memory::new();
        m.cycles = 99;
        let empty = options().serialize(&m).unwrap().len();
        assert!(empty < 32);
        let list = [0x1_0000, 0x1234_5678, 0x4fff_fffc, MEM1.0, BUCKET.end() - 4];
        for (i, p) in list.into_iter().enumerate() {
            m.set(p, i as u32 + 1);
        }
        let font: Vec<u8> = (0..100_001u32).map(|i| i as u8 | 1).collect();
        m.set_font(&font).unwrap();
        // Reading takes memory, but there is nothing to save.
        m.view(0x3000_0000, 5 << 20).unwrap();
        let state = options().serialize(&m).unwrap();
        let expected = list.len() * PAGE + font.len();
        assert!((expected..expected + 128).contains(&state.len()));
        let mut n: Memory = options().deserialize(&state).unwrap();
        for (i, p) in list.into_iter().enumerate() {
            assert_eq!(n.word(p), i as u32 + 1);
        }
        assert_eq!((n.cycles, n.font()), (99, Some((SHARED.0, 100_001))));
        assert_eq!(n.view(SHARED.0, font.len()).unwrap(), font);
        assert_eq!(n.word(SHARED.0 + 100_004), 0);
        assert!(!n.overlay());
        assert_eq!(options().serialize(&n).unwrap(), state);

        m.set_overlay(true).unwrap();
        m.set(OVERLAY.0, 6);
        let state = options().serialize(&m).unwrap();
        let mut n: Memory = options().deserialize(&state).unwrap();
        assert_eq!((n.overlay(), n.word(OVERLAY.0)), (true, 6));
        // The flag comes first.
        let mut wrong = state;
        assert_eq!(wrong[0], 1);
        wrong[0] = 0;
        assert!(options().deserialize::<Memory>(&wrong).is_err());
    }
    #[test]
    fn states_with_wrong_pages_are_refused() {
        let state = |pages: &[(u32, usize)]| {
            let pages: Vec<_> = pages.iter().map(|&(i, n)| (i, vec![1u8; n])).collect();
            options()
                .serialize(&(true, Vec::<u8>::new(), pages, 0u64))
                .unwrap()
        };
        let load = |s: &[u8]| options().deserialize::<Memory>(s).is_ok();
        assert!(load(&state(&[(1, PAGE), (0x4fff, PAGE), (0xf400, PAGE)])));
        for page in [
            0, 0x5000, 0x9fff, 0xbc00, 0xe280, 0xf3ff, 0xf600, 0xf800, 0x1_0001,
        ] {
            assert!(!load(&state(&[(page, PAGE)])), "{page:x}");
        }
        assert!(!load(&state(&[(1, PAGE - 1)])));
        assert!(!load(&state(&[(2, PAGE), (2, PAGE)])));
        assert!(!load(&state(&[(2, PAGE), (1, PAGE)])));
    }
    #[test]
    fn a_new_font_replaces_the_old_one() {
        let mut m = Memory::new();
        assert_eq!(m.font(), None);
        m.set_font(&[1; 9]).unwrap();
        m.set_font(&[2; 5]).unwrap();
        assert_eq!(m.view(SHARED.0, 9).unwrap(), [2, 2, 2, 2, 2, 0, 0, 0, 0]);
        assert_eq!(m.font(), Some((SHARED.0, 5)));
        assert!(m.set_font(&vec![0; SHARED.1 as usize + 1]).is_err());
        m.set_font(&[]).unwrap();
        assert_eq!((m.font(), m.word(SHARED.0)), (None, 0));
    }
    #[cfg(feature = "host-gpu")]
    #[test]
    fn a_peek_adds_no_memory() {
        let mut m = Memory::new();
        let pages = |m: &Memory| options().serialized_size(m).unwrap();
        let before = pages(&m);
        assert!(m.peek(0x1200_0000, 16).is_none() && m.peek(0xffff_ffff, 16).is_none());
        assert_eq!(pages(&m), before);
        m.put(0x120f_fff0, &[7; 16]).unwrap();
        assert_eq!(m.peek(0x120f_fff0, 16), Some(&[7; 16][..]));
        assert!(m.peek(0x120f_fff1, 16).is_none());
    }
}
