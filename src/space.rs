//! Memory of the GameCube and Wii as the processor addresses it.
//!
//! References: IBM Gekko RISC Microprocessor User's Manual (locked cache); YAGCD,
//! "Memory Map" and WiiBrew, "Memory Map" (the cached and uncached windows on the banks).
//!
//! The banks are mapped at every address where the processor sees them, so a guest
//! address is an offset from one host address. In front of it lies a table with one byte
//! for each page of 4 KiB. Native code looks there before an access, and everything that
//! is not ordinary memory at the moment goes the slow way: devices, pages with
//! translated code, and pages that the graphics unit still needs. Below the table is a
//! second one with a byte for each 64 bytes, as system variables and code share pages: it
//! tells where a write to a page with code cannot change any of it.
use crate::RAM;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::cell::{Cell, RefCell};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

pub(crate) const PAGE: usize = 1 << SHIFT;
pub(crate) const SHIFT: u32 = 12;
/// The table starts this far below the guest address 0.
pub(crate) const TABLE: i32 = 1 << 20;
/// Place of the write-gather buffer below the table.
pub(crate) const PIPE: i32 = TABLE + 4096;
/// The table of lines starts this far below the guest address 0.
pub(crate) const LINES: i32 = (2 << 20) + (1 << (32 - LINE));
/// A line has 64 bytes.
pub(crate) const LINE: u32 = 6;
/// Bits in the table: this page and the next one can be read or written, and the same
/// for this page alone.
pub(crate) const READ: u8 = 1;
pub(crate) const WRITE: u8 = 2;
pub(crate) const READ1: u8 = 4;
pub(crate) const WRITE1: u8 = 8;
/// What a page is used for.
const CODE: u8 = 1;
/// The sound output will read from there.
const SOUND: u8 = 2;
/// The graphics unit has a copy of the contents.
const MIRRORED: u8 = 4;
/// Some of the bytes are newer in the copy of the graphics unit.
const AHEAD: u8 = 8;

const FRONT: usize = LINES as usize;
const LOCKED: usize = 1 << 14;
/// Windows on the banks. The locked cache is only at one address.
const WINDOWS: [usize; 3] = [0, 0x8000_0000, 0xc000_0000];
const SECOND: usize = crate::mem::MEM2_BASE;
const CACHE: usize = 0xe000_0000;
/// The window that most programs use.
const USUAL: usize = 0x8000_0000;

/// Bytes stored to the write-gather pipe that wait for a complete burst.
#[repr(C)]
pub(crate) struct Pipe {
    /// End of the bytes. A burst ends at 32.
    pub len: u32,
    /// Those before have left already.
    pub start: u32,
    pub bytes: [u8; 88],
}
impl Default for Pipe {
    fn default() -> Self {
        Self {
            len: 0,
            start: 0,
            bytes: [0; 88],
        }
    }
}

#[cfg(windows)]
mod host {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(at: *mut u8, len: usize, kind: u32, protect: u32) -> *mut u8;
        fn VirtualFree(at: *mut u8, len: usize, kind: u32) -> i32;
        fn CreateFileMappingW(
            file: *mut c_void,
            security: *const c_void,
            protect: u32,
            high: u32,
            low: u32,
            name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFileEx(
            file: *mut c_void,
            access: u32,
            high: u32,
            low: u32,
            len: usize,
            at: *mut u8,
        ) -> *mut u8;
        fn UnmapViewOfFile(at: *mut u8) -> i32;
        fn CloseHandle(file: *mut c_void) -> i32;
    }
    pub struct File(*mut c_void);
    impl File {
        pub fn new(len: usize) -> Option<Self> {
            // PAGE_READWRITE, backed by the paging file.
            // SAFETY: no pointers but null.
            let file = unsafe {
                CreateFileMappingW(
                    -1isize as *mut c_void,
                    std::ptr::null(),
                    4,
                    0,
                    len as u32,
                    std::ptr::null(),
                )
            };
            (!file.is_null()).then_some(Self(file))
        }
        /// Maps a part at this address, which has to be free.
        pub fn map(&self, at: *mut u8, from: usize, len: usize) -> bool {
            // FILE_MAP_READ | FILE_MAP_WRITE. Never replaces something else.
            // SAFETY: the host refuses addresses in use.
            unsafe { MapViewOfFileEx(self.0, 6, 0, from as u32, len, at) == at }
        }
    }
    impl Drop for File {
        fn drop(&mut self) {
            // SAFETY: made by `new`.
            unsafe { CloseHandle(self.0) };
        }
    }
    /// A place with this many free addresses. Another thread may take some of them
    /// before they are used.
    pub fn find(len: usize) -> *mut u8 {
        // MEM_RESERVE, PAGE_NOACCESS. MEM_RELEASE.
        // SAFETY: a new reservation, given back at once.
        unsafe {
            let at = VirtualAlloc(std::ptr::null_mut(), len, 0x2000, 1);
            if !at.is_null() {
                VirtualFree(at, 0, 0x8000);
            }
            at
        }
    }
    pub fn alloc(at: *mut u8, len: usize) -> bool {
        // MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE.
        // SAFETY: the host refuses addresses in use.
        unsafe { VirtualAlloc(at, len, 0x3000, 4) == at }
    }
    pub unsafe fn free(at: *mut u8, _: usize) {
        // SAFETY: the caller passes memory of `alloc`.
        unsafe { VirtualFree(at, 0, 0x8000) };
    }
    pub unsafe fn unmap(at: *mut u8, _: usize) {
        // SAFETY: the caller passes memory of `map`.
        unsafe { UnmapViewOfFile(at) };
    }
    pub unsafe fn finish(_: *mut u8, _: usize) {}
}
#[cfg(unix)]
mod host {
    use std::ffi::{c_char, c_void};
    unsafe extern "C" {
        fn mmap(at: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, from: i64) -> *mut u8;
        fn munmap(at: *mut c_void, len: usize) -> i32;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        fn memfd_create(name: *const c_char, flags: u32) -> i32;
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        fn shm_open(name: *const c_char, flags: i32, mode: u32) -> i32;
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        fn shm_unlink(name: *const c_char) -> i32;
        fn ftruncate(fd: i32, len: i64) -> i32;
        fn close(fd: i32) -> i32;
    }
    const LINUX: bool = cfg!(any(target_os = "linux", target_os = "android"));
    // MAP_PRIVATE | MAP_ANONYMOUS, on Linux also MAP_NORESERVE.
    const NEW: i32 = if LINUX { 0x4022 } else { 0x1002 };
    const SHARED: i32 = 1;
    const FIXED: i32 = 0x10;
    pub struct File(i32);
    impl File {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        fn open() -> i32 {
            // SAFETY: the name ends with zero.
            unsafe { memfd_create(c"aruangcx".as_ptr(), 0) }
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        fn open() -> i32 {
            use std::sync::atomic::{AtomicU32, Ordering};
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let name = format!("/aruangcx-{}-{n}\0", std::process::id());
            // O_RDWR | O_CREAT | O_EXCL
            // SAFETY: the name ends with zero and disappears at once.
            unsafe {
                let fd = shm_open(name.as_ptr().cast(), 0xa02, 0o600);
                if fd >= 0 {
                    shm_unlink(name.as_ptr().cast());
                }
                fd
            }
        }
        pub fn new(len: usize) -> Option<Self> {
            let fd = Self::open();
            if fd < 0 {
                return None;
            }
            let file = Self(fd);
            // SAFETY: a file that was just opened.
            (unsafe { ftruncate(fd, len as i64) } == 0).then_some(file)
        }
        /// Maps a part at this address inside of the reservation.
        pub fn map(&self, at: *mut u8, from: usize, len: usize) -> bool {
            // SAFETY: only replaces addresses that `find` reserved.
            unsafe { mmap(at.cast(), len, 3, SHARED | FIXED, self.0, from as i64) == at }
        }
    }
    impl Drop for File {
        fn drop(&mut self) {
            // SAFETY: opened by `new`.
            unsafe { close(self.0) };
        }
    }
    pub fn find(len: usize) -> *mut u8 {
        // SAFETY: a new mapping without access at an address chosen by the host.
        let p = unsafe { mmap(std::ptr::null_mut(), len, 0, NEW, -1, 0) };
        if p as isize == -1 {
            std::ptr::null_mut()
        } else {
            p
        }
    }
    pub fn alloc(at: *mut u8, len: usize) -> bool {
        // SAFETY: only replaces addresses that `find` reserved.
        unsafe { mmap(at.cast(), len, 3, NEW | FIXED, -1, 0) == at }
    }
    pub unsafe fn free(_: *mut u8, _: usize) {}
    pub unsafe fn unmap(_: *mut u8, _: usize) {}
    /// Gives the whole reservation back with all that is mapped there.
    pub unsafe fn finish(at: *mut u8, len: usize) {
        // SAFETY: the caller passes a place of `find`.
        unsafe { munmap(at.cast(), len) };
    }
}
#[cfg(not(any(unix, windows)))]
mod host {
    pub struct File;
    impl File {
        pub fn new(_: usize) -> Option<Self> {
            None
        }
        pub fn map(&self, _: *mut u8, _: usize, _: usize) -> bool {
            false
        }
    }
    pub fn find(_: usize) -> *mut u8 {
        std::ptr::null_mut()
    }
    pub fn alloc(_: *mut u8, _: usize) -> bool {
        false
    }
    pub unsafe fn free(_: *mut u8, _: usize) {}
    pub unsafe fn unmap(_: *mut u8, _: usize) {}
    pub unsafe fn finish(_: *mut u8, _: usize) {}
}

/// The host refuses a mapping at an address that another thread has just taken.
const TRIES: usize = 16;
const LEN: usize = FRONT + (1 << 32) + (1 << 20);

pub(crate) struct Space {
    front: *mut u8,
    /// Mapped views as offset from the guest address 0 and size.
    views: Vec<(usize, usize)>,
    second: usize,
    /// What each page is used for: the first bank, the second one, the locked cache.
    uses: Vec<Cell<u8>>,
    /// The lines of each page with translated code, and whether the table has the others.
    code: Vec<(Cell<u64>, Cell<bool>)>,
    /// Changes in pages with translated code, as physical address and size.
    changed: RefCell<Vec<(u32, u32)>>,
    /// Writes to pages where the graphics unit is ahead, in the same form.
    overwritten: RefCell<Vec<(u32, u32)>>,
    /// An access to some page has to be looked at from now on.
    closed: Cell<bool>,
    _file: host::File,
}
// SAFETY: one thread at a time runs the machine that owns this. Other threads only read
// guest memory, and only what the machine leaves alone until they are done.
unsafe impl Send for Space {}
unsafe impl Sync for Space {}

impl Space {
    /// With a second bank of this size.
    pub fn new(second: usize) -> Option<Arc<Self>> {
        const UNIT: usize = 65536;
        let file = host::File::new(RAM + second + UNIT)?;
        let mut parts = Vec::new();
        for window in WINDOWS {
            parts.push((window, 0, RAM));
            if second != 0 {
                parts.push((window + SECOND, RAM, second));
            }
        }
        parts.push((CACHE, RAM + second, UNIT));
        // A base just below 4 GiB with a displacement reaches the first addresses.
        parts.push((1 << 32, 0, UNIT));
        let mut space = Self {
            front: std::ptr::null_mut(),
            views: Vec::new(),
            second,
            uses: vec![Cell::new(0); (RAM + second + LOCKED) >> SHIFT],
            code: vec![Default::default(); (RAM + second + LOCKED) >> SHIFT],
            changed: RefCell::default(),
            overwritten: RefCell::default(),
            closed: Cell::new(false),
            _file: file,
        };
        for _ in 0..TRIES {
            let front = host::find(LEN);
            if front.is_null() {
                return None;
            }
            if !host::alloc(front, FRONT) {
                continue;
            }
            space.front = front;
            let done = parts.iter().all(|&(at, from, len)| {
                // SAFETY: inside of the place that was found.
                let to = unsafe { front.add(FRONT + at) };
                let ok = space._file.map(to, from, len);
                if ok {
                    space.views.push((at, len))
                }
                ok
            });
            if done {
                for page in 0..space.uses.len() {
                    space.refresh(page);
                }
                return Some(Arc::new(space));
            }
            space.release();
        }
        None
    }
    fn release(&mut self) {
        // SAFETY: made in `new` and not used any more.
        unsafe {
            for (at, len) in self.views.drain(..) {
                host::unmap(self.front.add(FRONT + at), len);
            }
            host::free(self.front, FRONT);
            host::finish(self.front, LEN);
        }
        self.front = std::ptr::null_mut();
    }
    /// The host address of the guest address 0.
    pub fn base(&self) -> *mut u8 {
        // SAFETY: inside of the space.
        unsafe { self.front.add(FRONT) }
    }
    pub fn pipe(&self) -> *mut Pipe {
        // SAFETY: inside of the space.
        unsafe { self.base().offset(-(PIPE as isize)).cast() }
    }
    fn entry(&self, page: usize) -> *mut u8 {
        // SAFETY: one byte for each of the pages of 4 GiB.
        unsafe { self.base().offset(-(TABLE as isize)).add(page) }
    }
    /// The number of a page in the list of uses, by its physical address.
    fn number(&self, at: usize) -> Option<usize> {
        if at < RAM {
            Some(at >> SHIFT)
        } else if (SECOND..SECOND + self.second).contains(&at) {
            Some((at - SECOND + RAM) >> SHIFT)
        } else {
            None
        }
    }
    /// Writes the bits of this page, and those of the page before, which depend on it.
    fn refresh(&self, page: usize) {
        let use_ = self.uses[page].get();
        let bits = if use_ & AHEAD == 0 { READ1 } else { 0 } | if use_ == 0 { WRITE1 } else { 0 };
        let at = page << SHIFT;
        let set = |to: usize| {
            let (here, before) = (self.entry(to), self.entry(to.wrapping_sub(1) & 0xf_ffff));
            // SAFETY: the table has an entry for each page of 32 bit addresses.
            unsafe {
                let next = here.add(1).read() >> 2 & 3;
                *here = bits | bits >> 2 & next;
                if to != 0 {
                    let old = *before & (READ1 | WRITE1);
                    *before = old | old >> 2 & bits >> 2;
                }
            }
        };
        if at >= RAM + self.second {
            set((CACHE + at - RAM - self.second) >> SHIFT);
            return;
        }
        let at = if at < RAM { at } else { at - RAM + SECOND };
        for window in WINDOWS {
            set((window + at) >> SHIFT);
        }
        let (code, open) = &self.code[page];
        if use_ == CODE || open.get() {
            open.set(use_ == CODE);
            let lines: [u8; PAGE >> LINE] =
                std::array::from_fn(|i| u8::from(use_ == CODE && code.get() >> i & 1 == 0));
            for window in WINDOWS {
                // SAFETY: the table has an entry for each line of 32 bit addresses.
                unsafe {
                    let to = self.line(((window + at) >> LINE) as u32);
                    to.cast::<[u8; PAGE >> LINE]>().write(lines)
                }
            }
        }
    }
    fn line(&self, line: u32) -> *mut u8 {
        // SAFETY: one byte for each of the lines of 4 GiB.
        unsafe { self.base().offset(-(LINES as isize)).add(line as usize) }
    }
    /// Whether these few bytes at a guest address are in a page with code, but not near it.
    pub fn beside_code(&self, at: u32, len: u32) -> bool {
        let last = at.wrapping_add(len.max(1) - 1);
        // SAFETY: bytes of the table.
        unsafe { *self.line(at >> LINE) & *self.line(last >> LINE) != 0 }
    }
    fn mark(&self, at: usize, bit: u8, on: bool) {
        if let Some(page) = self.number(at) {
            self.set(page, bit, on)
        }
    }
    fn set(&self, page: usize, bit: u8, on: bool) {
        let old = self.uses[page].get();
        let new = if on { old | bit } else { old & !bit };
        if new != old {
            self.uses[page].set(new);
            self.refresh(page);
            self.closed.set(self.closed.get() | on);
        }
    }
    /// Whether checks from before now can be wrong, because a page has a new use.
    pub fn closed(&self) -> bool {
        self.closed.take()
    }
    /// Pages by their number: those of the first bank, then those of the second one.
    /// Whether the graphics unit has the contents of this page.
    #[inline]
    #[cfg_attr(not(feature = "host-gpu"), allow(dead_code))]
    pub fn mirrored(&self, page: usize) -> bool {
        self.uses[page].get() & MIRRORED != 0
    }
    /// The first write takes this back.
    #[cfg_attr(not(feature = "host-gpu"), allow(dead_code))]
    pub fn set_mirrored(&self, page: usize) {
        self.set(page, MIRRORED, true)
    }
    /// The graphics unit has newer bytes somewhere in this page.
    #[cfg_attr(not(feature = "host-gpu"), allow(dead_code))]
    pub fn set_ahead(&self, page: usize, on: bool) {
        self.set(page, AHEAD, on)
    }
    /// Whether any of these bytes of a bank may be newer in the graphics unit.
    #[inline]
    pub fn ahead(&self, at: usize, len: usize) -> bool {
        // SAFETY: a byte of the table.
        (at >> SHIFT..=(at + len.max(1) - 1) >> SHIFT)
            .any(|page| unsafe { *self.entry(page & 0xf_ffff) } & READ1 == 0)
    }
    /// Writes since the last call to pages where the graphics unit is ahead.
    #[cfg_attr(not(feature = "host-gpu"), allow(dead_code))]
    pub fn overwritten(&self) -> Vec<(u32, u32)> {
        std::mem::take(&mut *self.overwritten.borrow_mut())
    }
    /// The graphics unit changes these bytes.
    #[cfg_attr(not(feature = "host-gpu"), allow(dead_code))]
    pub fn redrawn(&self, at: usize, len: usize) {
        let code = (at >> SHIFT..=(at + len.max(1) - 1) >> SHIFT)
            .filter_map(|page| self.number(page << SHIFT))
            .any(|page| self.uses[page].get() & CODE != 0);
        if code {
            self.changed.borrow_mut().push((at as u32, len as u32));
        }
    }
    /// The page at this physical address has translated code from here to `end`, which is
    /// in the same page.
    pub fn mark_code(&self, at: usize, end: usize) {
        let Some(page) = self.number(at) else {
            return;
        };
        let place = |at: usize| (at & (PAGE - 1)) >> LINE;
        let lines = u64::MAX >> (63 - place(end - 1)) & u64::MAX << place(at);
        let known = &self.code[page].0;
        let old = known.replace(known.get() | lines);
        if self.uses[page].get() & CODE == 0 {
            self.set(page, CODE, true)
        } else if old != known.get() {
            self.refresh(page)
        }
    }
    /// The page at this physical address has no translated code any more.
    pub fn free_code(&self, at: usize) {
        if let Some(page) = self.number(at) {
            self.code[page].0.set(0);
        }
        self.mark(at, CODE, false)
    }
    /// The sound output will read these bytes, or has read them.
    pub fn mark_sound(&self, at: usize, len: usize, on: bool) {
        for page in at >> SHIFT..=(at + len.max(1) - 1) >> SHIFT {
            self.mark(page << SHIFT, SOUND, on)
        }
    }
    /// Something other than native code is about to write these bytes. True if the
    /// sound output has to read first.
    #[inline]
    pub fn touch(&self, at: usize, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        let last = at + len - 1;
        if at >> SHIFT == last >> SHIFT {
            // SAFETY: a byte of the table.
            if at < 1 << 30 && unsafe { *self.entry(at >> SHIFT) } & WRITE1 != 0 {
                return false;
            }
        }
        self.touch_pages(at, len)
    }
    #[cold]
    fn touch_pages(&self, at: usize, len: usize) -> bool {
        let mut code = false;
        let uses = (at >> SHIFT..=(at + len - 1) >> SHIFT).fold(0, |uses, number| {
            let Some(page) = self.number(number << SHIFT) else {
                return uses;
            };
            let here = self.uses[page].get();
            if here & CODE != 0 {
                let line = |at: usize| (at - (number << SHIFT)) >> LINE;
                let from = line(at.max(number << SHIFT));
                let to = line((at + len - 1).min((number << SHIFT) + PAGE - 1));
                code |= self.code[page].0.get() >> from << (63 - (to - from)) != 0;
            }
            self.set(page, MIRRORED, false);
            uses | here
        });
        if uses & AHEAD != 0 {
            let mut list = self.overwritten.borrow_mut();
            match list.last_mut() {
                Some((from, n)) if *from + *n == at as u32 => *n += len as u32,
                Some((from, n)) if *from <= at as u32 && at + len <= (*from + *n) as usize => {}
                _ => list.push((at as u32, len as u32)),
            }
        }
        if code {
            self.changed.borrow_mut().push((at as u32, len as u32));
        }
        uses & SOUND != 0
    }
    /// Bytes in pages with code that have changed.
    pub fn changes(&self) -> Option<Vec<(u32, u32)>> {
        let mut list = self.changed.borrow_mut();
        (!list.is_empty()).then(|| std::mem::take(&mut *list))
    }
}
impl Drop for Space {
    fn drop(&mut self) {
        if !self.front.is_null() {
            self.release();
        }
    }
}

thread_local! {
    /// The space of the machine that runs on this thread.
    static CURRENT: Cell<*const Space> = const { Cell::new(std::ptr::null()) };
}
/// Reports writes through plain slices for as long as it exists.
pub(crate) struct Watch(*const Space, Option<Arc<Space>>);
impl Watch {
    pub fn new(space: Option<&Arc<Space>>) -> Self {
        let now = space.map_or(std::ptr::null(), Arc::as_ptr);
        Self(CURRENT.replace(now), space.cloned())
    }
}
impl Drop for Watch {
    fn drop(&mut self) {
        CURRENT.set(self.0);
        self.1 = None;
    }
}
/// These bytes of a bank are about to be written, if they belong to the machine that
/// runs on this thread.
#[inline]
pub(crate) fn touched(bytes: &[u8]) {
    let space = CURRENT.get();
    if space.is_null() {
        return;
    }
    // SAFETY: a `Watch` holds it.
    let space = unsafe { &*space };
    let at = (bytes.as_ptr() as usize).wrapping_sub(space.base() as usize + USUAL);
    if at < SECOND + space.second {
        space.touch(at, bytes.len());
    }
}

/// A bank of guest memory: of its own, or a part of a space.
pub(crate) struct Ram {
    at: *mut u8,
    len: usize,
    space: Option<Arc<Space>>,
}
// SAFETY: as for the space. Memory of its own belongs to this object alone.
unsafe impl Send for Ram {}
unsafe impl Sync for Ram {}
impl Ram {
    pub fn new(len: usize) -> Self {
        vec![0; len].into()
    }
    /// Moves the contents to a space.
    fn part(&mut self, space: &Arc<Space>, at: usize) {
        // SAFETY: the views exist as long as the space.
        let to = unsafe { space.base().add(at) };
        // SAFETY: the view has at least this size, and nothing else uses it yet.
        unsafe { std::ptr::copy_nonoverlapping(self.at, to, self.len) };
        let new = Self {
            at: to,
            len: self.len,
            space: Some(space.clone()),
        };
        *self = new;
    }
}
/// One space for all banks, with their contents.
pub(crate) fn join(
    ram: &mut Ram,
    second: Option<&mut Ram>,
    locked: &mut Ram,
) -> Option<Arc<Space>> {
    let space = Space::new(second.as_ref().map_or(0, |m| m.len))?;
    ram.part(&space, USUAL);
    if let Some(m) = second {
        m.part(&space, USUAL + SECOND);
    }
    locked.part(&space, CACHE);
    // SAFETY: the pipe belongs to the space that was just made.
    unsafe { space.pipe().write(Pipe::default()) };
    Some(space)
}
impl Default for Ram {
    fn default() -> Self {
        Vec::new().into()
    }
}
impl From<Vec<u8>> for Ram {
    fn from(bytes: Vec<u8>) -> Self {
        let len = bytes.len();
        Self {
            at: Box::into_raw(bytes.into_boxed_slice()).cast(),
            len,
            space: None,
        }
    }
}
impl Drop for Ram {
    fn drop(&mut self) {
        if self.space.is_none() {
            let bytes = std::ptr::slice_from_raw_parts_mut(self.at, self.len);
            // SAFETY: came from a box in `from`.
            drop(unsafe { Box::from_raw(bytes) });
        }
    }
}
impl Deref for Ram {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        // SAFETY: valid for as long as this object.
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }
}
impl DerefMut for Ram {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: valid for as long as this object.
        unsafe { std::slice::from_raw_parts_mut(self.at, self.len) }
    }
}
/// The same form as a list of bytes.
impl Serialize for Ram {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(self)
    }
}
impl<'de> Deserialize<'de> for Ram {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Bytes;
        impl serde::de::Visitor<'_> for Bytes {
            type Value = Vec<u8>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("bytes")
            }
            fn visit_bytes<E>(self, v: &[u8]) -> Result<Vec<u8>, E> {
                Ok(v.to_vec())
            }
            fn visit_byte_buf<E>(self, v: Vec<u8>) -> Result<Vec<u8>, E> {
                Ok(v)
            }
        }
        d.deserialize_byte_buf(Bytes).map(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(space: &Space, at: usize) -> u8 {
        // SAFETY: a byte of the table.
        unsafe { *space.entry(at >> SHIFT) }
    }
    #[test]
    fn windows_show_the_same_bytes_and_the_table_tells_what_is_there() {
        let mut ram = Ram::new(RAM);
        let mut second = Ram::new(64 << 20);
        let mut locked = Ram::new(LOCKED);
        ram[0x1234] = 5;
        second[0x4321] = 6;
        locked[77] = 7;
        let space = join(&mut ram, Some(&mut second), &mut locked).unwrap();
        // SAFETY: mapped addresses.
        let at = |p: usize| unsafe { space.base().add(p) };
        for window in WINDOWS {
            // SAFETY: as above.
            unsafe {
                assert_eq!(*at(window + 0x1234), 5);
                assert_eq!(*at(window + SECOND + 0x4321), 6);
            }
            assert_eq!(bits(&space, window), 15);
            assert_eq!(bits(&space, window + RAM - 1), READ1 | WRITE1);
            assert_eq!(bits(&space, window + RAM), 0);
            assert_eq!(bits(&space, window + SECOND), 15);
            assert_eq!(bits(&space, window + SECOND + (64 << 20)), 0);
        }
        // SAFETY: as above.
        unsafe { assert_eq!(*at(CACHE + 77), 7) };
        assert_eq!(bits(&space, CACHE + 0x2000), 15);
        assert_eq!(bits(&space, CACHE + 0x3000), READ1 | WRITE1);
        assert_eq!(bits(&space, CACHE + 0x4000), 0);
        assert_eq!(bits(&space, 0x4000_0000), 0);
        // A page with code.
        space.mark_code(0x3000, 0x3004);
        assert_eq!(bits(&space, 0x8000_3000), READ | READ1);
        assert_eq!(bits(&space, 0xc000_2000), READ | READ1 | WRITE1);
        assert_eq!(bits(&space, 0x1000), 15);
        space.touch(0x2ff0, 16);
        assert!(space.changes().is_none());
        space.touch(0x2ff0, 17);
        assert_eq!(space.changes(), Some(vec![(0x2ff0, 17)]));
        {
            let _watch = Watch::new(Some(&space));
            touched(&ram[0x3000..0x3004]);
            touched(&second[0x3000..0x3004]);
        }
        touched(&ram[0x3000..0x3004]);
        assert_eq!(space.changes(), Some(vec![(0x3000, 4)]));
        // Its other lines are free, whatever the window.
        for window in WINDOWS.map(|w| w as u32) {
            assert!(!space.beside_code(window + 0x303c, 4) && !space.beside_code(0x4000, 4));
            assert!(!space.beside_code(window + 0x303e, 4));
            assert!(space.beside_code(window + 0x3040, 64));
        }
        space.touch(0x3040, 64);
        space.touch(0x3ffc, 8);
        assert!(space.changes().is_none());
        space.mark_code(0x3ff0, 0x4000);
        assert!(space.beside_code(0x3fbc, 4) && !space.beside_code(0x3fbc, 5));
        space.touch(0x3ffc, 8);
        assert_eq!(space.changes(), Some(vec![(0x3ffc, 8)]));
        // Not while the page has another use as well.
        space.set_mirrored(3);
        assert!(!space.beside_code(0x3040, 4));
        space.touch(0x3040, 4);
        assert!(space.beside_code(0x3040, 4));
        space.free_code(0x3000);
        assert!(!space.beside_code(0x3040, 4));
        assert_eq!(bits(&space, 0x8000_3000), 15);
        assert_eq!(bits(&space, 0x8000_2000), 15);
        // The banks stay with their contents until the last user is gone.
        drop(space);
        assert_eq!((ram[0x1234], second[0x4321], locked[77]), (5, 6, 7));
    }
    #[test]
    fn writes_and_reads_stop_at_pages_of_the_graphics_unit() {
        let mut ram = Ram::new(RAM);
        let mut second = Ram::new(64 << 20);
        let space = join(&mut ram, Some(&mut second), &mut Ram::new(LOCKED)).unwrap();
        let page = (RAM >> SHIFT) + 3;
        let at = SECOND + 0x3000;
        assert!(!space.closed() && !space.mirrored(page));
        space.set_mirrored(page);
        assert!(space.closed() && space.mirrored(page) && !space.ahead(at, 8));
        assert_eq!(bits(&space, 0x8000_0000 + at), READ | READ1);
        // One write and the page is as usual.
        space.touch(at + 8, 4);
        assert!(!space.mirrored(page) && space.overwritten().is_empty());
        assert_eq!(bits(&space, 0x8000_0000 + at), 15);
        space.set_ahead(page, true);
        assert_eq!(bits(&space, 0xc000_0000 + at), 0);
        assert_eq!(bits(&space, 0xc000_0000 + at - PAGE), READ1 | WRITE1);
        assert!(space.ahead(at + 4092, 4) && space.ahead(at - 2, 4));
        assert!(!space.ahead(at - 4, 4) && !space.ahead(at + PAGE, 4));
        for i in [0, 4, 8, 4, 100] {
            space.touch(at + i, 4);
        }
        assert_eq!(
            space.overwritten(),
            vec![(at as u32, 12), (at as u32 + 100, 4)]
        );
        space.set_ahead(page, false);
        assert_eq!(bits(&space, 0x8000_0000 + at), 15);
        assert!(space.changes().is_none());
        space.redrawn(at, 32);
        assert!(space.changes().is_none());
        space.mark_code(at, at + 4);
        space.redrawn(at, 32);
        assert_eq!(space.changes(), Some(vec![(at as u32, 32)]));
    }
    #[test]
    fn a_bank_is_saved_like_a_list_of_bytes() {
        let bytes: Vec<u8> = (0..100).collect();
        let ram: Ram = bytes.clone().into();
        let saved = bincode::serialize(&ram).unwrap();
        assert_eq!(saved, bincode::serialize(&bytes).unwrap());
        let back: Ram = bincode::deserialize(&saved).unwrap();
        assert_eq!(&back[..], &bytes[..]);
    }
}
