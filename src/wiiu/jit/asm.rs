//! A small x86-64 encoder and the memory it writes to.
//!
//! References: Intel 64 and IA-32 Architectures Software Developer's Manual,
//! volume 2 (instruction formats, VEX prefix) and AMD64 Architecture Programmer's
//! Manual, volumes 3 to 5.

pub const RAX: u8 = 0;
pub const RCX: u8 = 1;
pub const RDX: u8 = 2;
pub const RBX: u8 = 3;
pub const RSP: u8 = 4;
pub const RBP: u8 = 5;
pub const RSI: u8 = 6;
pub const RDI: u8 = 7;
pub const R8: u8 = 8;
pub const R9: u8 = 9;
pub const R10: u8 = 10;
pub const R11: u8 = 11;
pub const R12: u8 = 12;
pub const R13: u8 = 13;
pub const R14: u8 = 14;
pub const R15: u8 = 15;
const NONE: u8 = 255;
/// Base of an operand inside the code memory. The displacement is its offset there.
const HERE: u8 = 254;

/// Conditions as in the opcodes of jcc and setcc.
pub mod cc {
    pub const B: u8 = 2;
    pub const AE: u8 = 3;
    pub const E: u8 = 4;
    pub const NE: u8 = 5;
    pub const A: u8 = 7;
    pub const P: u8 = 10;
    pub const L: u8 = 12;
    pub const G: u8 = 15;
}
/// Two operand arithmetic, numbered as in the opcodes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Alu {
    Add = 0,
    Or = 1,
    Adc = 2,
    Sbb = 3,
    And = 4,
    Sub = 5,
    Xor = 6,
    Cmp = 7,
}

#[derive(Clone, Copy, Debug)]
pub struct Mem {
    base: u8,
    index: u8,
    disp: i32,
}
impl Mem {
    pub fn at(base: u8, disp: i32) -> Self {
        Self {
            base,
            index: NONE,
            disp,
        }
    }
    pub fn indexed(base: u8, index: u8, disp: i32) -> Self {
        Self { base, index, disp }
    }
    /// Data in the code memory.
    pub fn code(offset: usize) -> Self {
        Self {
            base: HERE,
            index: NONE,
            disp: offset as i32,
        }
    }
    pub fn plus(self, n: i32) -> Self {
        Self {
            disp: self.disp + n,
            ..self
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub enum Rm {
    R(u8),
    M(Mem),
}
impl From<u8> for Rm {
    fn from(r: u8) -> Self {
        Rm::R(r)
    }
}
impl From<Mem> for Rm {
    fn from(m: Mem) -> Self {
        Rm::M(m)
    }
}

/// Addresses for executable and writable memory.
struct Pages {
    base: *mut u8,
    len: usize,
    /// Parts of `PART` bytes that have memory.
    held: Vec<bool>,
}
const PART: usize = 1 << 20;
// SAFETY: the memory belongs to this object alone.
unsafe impl Send for Pages {}
#[cfg(windows)]
mod host {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(at: *mut u8, len: usize, kind: u32, protect: u32) -> *mut u8;
        fn VirtualFree(at: *mut u8, len: usize, kind: u32) -> i32;
    }
    pub fn map(len: usize) -> *mut u8 {
        // MEM_RESERVE, PAGE_NOACCESS.
        // SAFETY: a new reservation at an address chosen by the host.
        unsafe { VirtualAlloc(std::ptr::null_mut(), len, 0x2000, 1) }
    }
    pub unsafe fn commit(at: *mut u8, len: usize) -> bool {
        // SAFETY: inside a reservation of the caller. MEM_COMMIT, PAGE_EXECUTE_READWRITE.
        unsafe { !VirtualAlloc(at, len, 0x1000, 0x40).is_null() }
    }
    pub unsafe fn unmap(base: *mut u8, _: usize) {
        // SAFETY: the caller passes a mapping made above. MEM_RELEASE.
        unsafe { VirtualFree(base, 0, 0x8000) };
    }
}
#[cfg(unix)]
mod host {
    use std::ffi::c_void;
    unsafe extern "C" {
        fn mmap(at: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, from: i64) -> *mut u8;
        fn munmap(at: *mut c_void, len: usize) -> i32;
    }
    pub fn map(len: usize) -> *mut u8 {
        // MAP_PRIVATE | MAP_ANONYMOUS.
        let flags = if cfg!(target_os = "linux") || cfg!(target_os = "android") {
            0x22
        } else {
            0x1002
        };
        // SAFETY: a new mapping at an address chosen by the host.
        let p = unsafe { mmap(std::ptr::null_mut(), len, 7, flags, -1, 0) };
        if p as isize == -1 {
            std::ptr::null_mut()
        } else {
            p
        }
    }
    /// The host takes the memory with the first access.
    pub unsafe fn commit(_: *mut u8, _: usize) -> bool {
        true
    }
    pub unsafe fn unmap(base: *mut u8, len: usize) {
        // SAFETY: the caller passes a mapping made above.
        unsafe { munmap(base.cast(), len) };
    }
}
#[cfg(not(any(unix, windows)))]
mod host {
    pub fn map(_: usize) -> *mut u8 {
        std::ptr::null_mut()
    }
    pub unsafe fn commit(_: *mut u8, _: usize) -> bool {
        false
    }
    pub unsafe fn unmap(_: *mut u8, _: usize) {}
}
impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: mapped by Asm::new and not used any more.
        unsafe { host::unmap(self.base, self.len) }
    }
}

pub struct Asm {
    pages: Pages,
    pub pos: usize,
}
impl Asm {
    pub fn new(len: usize) -> Option<Self> {
        let base = host::map(len);
        (!base.is_null()).then_some(Self {
            pages: Pages {
                base,
                len,
                held: vec![false; len.div_ceil(PART)],
            },
            pos: 0,
        })
    }
    /// Gives memory to `len` bytes, which has to happen before they are written. False
    /// if the host has none.
    pub fn ready(&mut self, at: usize, len: usize) -> bool {
        assert!(len != 0 && at + len <= self.pages.len);
        for part in at / PART..=(at + len - 1) / PART {
            if !self.pages.held[part] {
                let start = part * PART;
                let len = PART.min(self.pages.len - start);
                // SAFETY: inside the mapping.
                if !unsafe { host::commit(self.pages.base.add(start), len) } {
                    return false;
                }
                self.pages.held[part] = true;
            }
        }
        true
    }
    pub fn base(&self) -> *const u8 {
        self.pages.base
    }
    pub fn poke32(&mut self, at: usize, v: u32) {
        assert!(at + 4 <= self.pages.len);
        // SAFETY: inside the mapping.
        unsafe { self.pages.base.add(at).cast::<u32>().write_unaligned(v) }
    }
    pub fn peek32(&self, at: usize) -> u32 {
        assert!(at + 4 <= self.pages.len);
        // SAFETY: inside the mapping.
        unsafe { self.pages.base.add(at).cast::<u32>().read_unaligned() }
    }
    #[inline]
    pub fn put(&mut self, b: u8) {
        assert!(self.pos < self.pages.len);
        // SAFETY: inside the mapping.
        unsafe { self.pages.base.add(self.pos).write(b) }
        self.pos += 1;
    }
    #[inline]
    pub fn put32(&mut self, v: u32) {
        self.poke32(self.pos, v);
        self.pos += 4;
    }
    pub fn put64(&mut self, v: u64) {
        self.put32(v as u32);
        self.put32((v >> 32) as u32);
    }
    pub fn align(&mut self, n: usize) {
        while self.pos % n != 0 {
            self.put(0xcc)
        }
    }

    fn operand(&mut self, reg: u8, rm: Rm, imm: usize) {
        let reg = (reg & 7) << 3;
        match rm {
            Rm::R(r) => self.put(0xc0 | reg | r & 7),
            Rm::M(m) if m.base == HERE => {
                self.put(5 | reg);
                let next = self.pos + 4 + imm;
                self.put32((m.disp as i64 - next as i64) as u32);
            }
            Rm::M(m) => {
                let kind = if m.disp == 0 && m.base & 7 != 5 {
                    0
                } else if m.disp as i8 as i32 == m.disp {
                    0x40
                } else {
                    0x80
                };
                if m.index != NONE {
                    debug_assert!(m.index != RSP);
                    self.put(kind | reg | 4);
                    self.put((m.index & 7) << 3 | m.base & 7);
                } else if m.base & 7 == 4 {
                    self.put(kind | reg | 4);
                    self.put(0x24);
                } else {
                    self.put(kind | reg | m.base & 7);
                }
                match kind {
                    0x40 => self.put(m.disp as u8),
                    0x80 => self.put32(m.disp as u32),
                    _ => {}
                }
            }
        }
    }
    /// High bits of the index and base registers.
    fn high(rm: Rm) -> (u8, u8) {
        match rm {
            Rm::R(r) => (0, r >> 3),
            Rm::M(m) if m.base == HERE => (0, 0),
            Rm::M(m) => (if m.index == NONE { 0 } else { m.index >> 3 }, m.base >> 3),
        }
    }
    /// An instruction without VEX prefix. `map` 0 is the one byte opcode space.
    #[allow(clippy::too_many_arguments)]
    fn op(
        &mut self,
        prefix: u8,
        w: bool,
        map: u8,
        code: u8,
        reg: u8,
        rm: Rm,
        byte: bool,
        imm: usize,
    ) {
        if prefix != 0 {
            self.put(prefix)
        }
        let (x, b) = Self::high(rm);
        let rex = (w as u8) << 3 | (reg >> 3) << 2 | x << 1 | b;
        let low = byte && (reg >= 4 || matches!(rm, Rm::R(r) if r >= 4));
        if rex != 0 || low {
            self.put(0x40 | rex)
        }
        if map != 0 {
            self.put(0x0f)
        }
        match map {
            2 => self.put(0x38),
            3 => self.put(0x3a),
            _ => {}
        }
        self.put(code);
        self.operand(reg, rm, imm);
    }
    pub fn alu(&mut self, op: Alu, d: u8, s: impl Into<Rm>) {
        self.op(0, false, 0, (op as u8) << 3 | 3, d, s.into(), false, 0)
    }
    pub fn alu64(&mut self, op: Alu, d: u8, s: impl Into<Rm>) {
        self.op(0, true, 0, (op as u8) << 3 | 3, d, s.into(), false, 0)
    }
    fn alu_wide(&mut self, w: bool, op: Alu, d: Rm, v: i32) {
        if v as i8 as i32 == v {
            self.op(0, w, 0, 0x83, op as u8, d, false, 1);
            self.put(v as u8);
        } else {
            self.op(0, w, 0, 0x81, op as u8, d, false, 4);
            self.put32(v as u32);
        }
    }
    pub fn alui(&mut self, op: Alu, d: impl Into<Rm>, v: i32) {
        self.alu_wide(false, op, d.into(), v)
    }
    pub fn alui64(&mut self, op: Alu, d: u8, v: i32) {
        self.alu_wide(true, op, Rm::R(d), v)
    }
    /// Always with four bytes of immediate, whose place is returned.
    pub fn alui64_long(&mut self, op: Alu, d: u8, v: i32) -> usize {
        self.op(0, true, 0, 0x81, op as u8, Rm::R(d), false, 4);
        self.put32(v as u32);
        self.pos - 4
    }
    /// On one byte of memory.
    pub fn alui8(&mut self, op: Alu, d: Mem, v: u8) {
        self.op(0, false, 0, 0x80, op as u8, Rm::M(d), false, 1);
        self.put(v);
    }
    pub fn or8(&mut self, d: u8, s: Mem) {
        self.op(0, false, 0, 0x0a, d, Rm::M(s), true, 0)
    }
    pub fn test8(&mut self, d: Mem, v: u8) {
        self.op(0, false, 0, 0xf6, 0, Rm::M(d), false, 1);
        self.put(v);
    }
    pub fn test(&mut self, a: u8, b: u8) {
        self.op(0, false, 0, 0x85, b, Rm::R(a), false, 0)
    }
    pub fn testi(&mut self, a: u8, v: u32) {
        self.op(0, false, 0, 0xf7, 0, Rm::R(a), false, 4);
        self.put32(v);
    }
    pub fn mov(&mut self, d: u8, s: impl Into<Rm>) {
        self.op(0, false, 0, 0x8b, d, s.into(), false, 0)
    }
    pub fn mov64(&mut self, d: u8, s: impl Into<Rm>) {
        self.op(0, true, 0, 0x8b, d, s.into(), false, 0)
    }
    pub fn movi(&mut self, d: u8, v: u32) {
        if v == 0 {
            self.alu(Alu::Xor, d, d);
        } else {
            self.movi_keep(d, v);
        }
    }
    /// Without a change of the flags.
    pub fn movi_keep(&mut self, d: u8, v: u32) {
        if d >= 8 {
            self.put(0x41)
        }
        self.put(0xb8 | d & 7);
        self.put32(v);
    }
    pub fn movi64(&mut self, d: u8, v: u64) {
        self.put(0x48 | d >> 3);
        self.put(0xb8 | d & 7);
        self.put64(v);
    }
    pub fn store(&mut self, d: Mem, s: u8) {
        self.op(0, false, 0, 0x89, s, Rm::M(d), false, 0)
    }
    pub fn store64(&mut self, d: Mem, s: u8) {
        self.op(0, true, 0, 0x89, s, Rm::M(d), false, 0)
    }
    pub fn store16(&mut self, d: Mem, s: u8) {
        self.op(0x66, false, 0, 0x89, s, Rm::M(d), false, 0)
    }
    pub fn store8(&mut self, d: Mem, s: u8) {
        self.op(0, false, 0, 0x88, s, Rm::M(d), true, 0)
    }
    pub fn storei(&mut self, d: Mem, v: u32) {
        self.op(0, false, 0, 0xc7, 0, Rm::M(d), false, 4);
        self.put32(v);
    }
    pub fn storei16(&mut self, d: Mem, v: u16) {
        self.op(0x66, false, 0, 0xc7, 0, Rm::M(d), false, 2);
        self.put(v as u8);
        self.put((v >> 8) as u8);
    }
    pub fn storei8(&mut self, d: Mem, v: u8) {
        self.op(0, false, 0, 0xc6, 0, Rm::M(d), false, 1);
        self.put(v);
    }
    pub fn movbe(&mut self, d: u8, s: Mem) {
        self.op(0, false, 2, 0xf0, d, Rm::M(s), false, 0)
    }
    pub fn storebe(&mut self, d: Mem, s: u8) {
        self.op(0, false, 2, 0xf1, s, Rm::M(d), false, 0)
    }
    pub fn storebe16(&mut self, d: Mem, s: u8) {
        self.op(0x66, false, 2, 0xf1, s, Rm::M(d), false, 0)
    }
    pub fn movzx8(&mut self, d: u8, s: impl Into<Rm>) {
        self.op(0, false, 1, 0xb6, d, s.into(), true, 0)
    }
    pub fn movzx16(&mut self, d: u8, s: impl Into<Rm>) {
        self.op(0, false, 1, 0xb7, d, s.into(), false, 0)
    }
    pub fn movsx8(&mut self, d: u8, s: u8) {
        self.op(0, false, 1, 0xbe, d, Rm::R(s), true, 0)
    }
    pub fn movsx16(&mut self, d: u8, s: u8) {
        self.op(0, false, 1, 0xbf, d, Rm::R(s), false, 0)
    }
    pub fn movsxd(&mut self, d: u8, s: u8) {
        self.op(0, true, 0, 0x63, d, Rm::R(s), false, 0)
    }
    pub fn lea(&mut self, d: u8, m: Mem) {
        self.op(0, false, 0, 0x8d, d, Rm::M(m), false, 0)
    }
    pub fn lea64(&mut self, d: u8, m: Mem) {
        self.op(0, true, 0, 0x8d, d, Rm::M(m), false, 0)
    }
    pub fn imul(&mut self, d: u8, s: u8) {
        self.op(0, false, 1, 0xaf, d, Rm::R(s), false, 0)
    }
    pub fn imul64(&mut self, d: u8, s: u8) {
        self.op(0, true, 1, 0xaf, d, Rm::R(s), false, 0)
    }
    pub fn imuli(&mut self, d: u8, s: u8, v: i32) {
        self.op(0, false, 0, 0x69, d, Rm::R(s), false, 4);
        self.put32(v as u32);
    }
    fn unary(&mut self, n: u8, w: bool, d: u8) {
        self.op(0, w, 0, 0xf7, n, Rm::R(d), false, 0)
    }
    pub fn not(&mut self, d: u8) {
        self.unary(2, false, d)
    }
    pub fn neg(&mut self, d: u8) {
        self.unary(3, false, d)
    }
    pub fn mul64(&mut self, s: u8) {
        self.unary(4, true, s)
    }
    pub fn div(&mut self, s: u8) {
        self.unary(6, false, s)
    }
    pub fn idiv(&mut self, s: u8) {
        self.unary(7, false, s)
    }
    pub fn cdq(&mut self) {
        self.put(0x99)
    }
    fn shift(&mut self, n: u8, w: bool, d: u8, by: u8) {
        self.op(0, w, 0, 0xc1, n, Rm::R(d), false, 1);
        self.put(by);
    }
    pub fn shl(&mut self, d: u8, by: u8) {
        self.shift(4, false, d, by)
    }
    pub fn shr(&mut self, d: u8, by: u8) {
        self.shift(5, false, d, by)
    }
    pub fn shr64(&mut self, d: u8, by: u8) {
        self.shift(5, true, d, by)
    }
    pub fn sar(&mut self, d: u8, by: u8) {
        self.shift(7, false, d, by)
    }
    pub fn rol(&mut self, d: u8, by: u8) {
        self.shift(0, false, d, by)
    }
    pub fn rol16(&mut self, d: u8, by: u8) {
        self.op(0x66, false, 0, 0xc1, 0, Rm::R(d), false, 1);
        self.put(by);
    }
    /// Rotates left by CL.
    pub fn rolcl(&mut self, d: u8) {
        self.op(0, false, 0, 0xd3, 0, Rm::R(d), false, 0)
    }
    pub fn lzcnt(&mut self, d: u8, s: u8) {
        self.op(0xf3, false, 1, 0xbd, d, Rm::R(s), false, 0)
    }
    pub fn rorx(&mut self, d: u8, s: u8, by: u8) {
        self.vex(3, 3, false, false, 0xf0, d, 0, Rm::R(s), 1);
        self.put(by);
    }
    /// 64 bit shifts by the low six bits of `n`.
    pub fn shlx64(&mut self, d: u8, s: u8, n: u8) {
        self.vex(1, 2, true, false, 0xf7, d, n, Rm::R(s), 0)
    }
    pub fn shrx64(&mut self, d: u8, s: u8, n: u8) {
        self.vex(3, 2, true, false, 0xf7, d, n, Rm::R(s), 0)
    }
    pub fn sarx64(&mut self, d: u8, s: u8, n: u8) {
        self.vex(2, 2, true, false, 0xf7, d, n, Rm::R(s), 0)
    }
    /// !a & b
    pub fn andn(&mut self, d: u8, a: u8, b: u8) {
        self.vex(0, 2, false, false, 0xf2, d, a, Rm::R(b), 0)
    }
    pub fn setcc(&mut self, cc: u8, d: impl Into<Rm>) {
        self.op(0, false, 1, 0x90 | cc, 0, d.into(), true, 0)
    }
    pub fn cmov(&mut self, cc: u8, d: u8, s: impl Into<Rm>) {
        self.op(0, false, 1, 0x40 | cc, d, s.into(), false, 0)
    }
    pub fn cmc(&mut self) {
        self.put(0xf5)
    }
    pub fn push(&mut self, r: u8) {
        if r >= 8 {
            self.put(0x41)
        }
        self.put(0x50 | r & 7)
    }
    pub fn pop(&mut self, r: u8) {
        if r >= 8 {
            self.put(0x41)
        }
        self.put(0x58 | r & 7)
    }
    pub fn ret(&mut self) {
        self.put(0xc3)
    }
    pub fn callr(&mut self, r: u8) {
        self.op(0, false, 0, 0xff, 2, Rm::R(r), false, 0)
    }
    pub fn call_to(&mut self, target: usize) {
        self.put(0xe8);
        self.put32(0);
        self.link(self.pos - 4, target)
    }
    pub fn jmpr(&mut self, r: u8) {
        self.op(0, false, 0, 0xff, 4, Rm::R(r), false, 0)
    }
    /// Jumps whose target is set later. They return the place of the distance.
    pub fn jcc(&mut self, cc: u8) -> usize {
        self.put(0x0f);
        self.put(0x80 | cc);
        self.put32(0);
        self.pos - 4
    }
    pub fn jmp(&mut self) -> usize {
        self.put(0xe9);
        self.put32(0);
        self.pos - 4
    }
    pub fn link(&mut self, at: usize, target: usize) {
        self.poke32(at, (target as i64 - at as i64 - 4) as u32)
    }
    pub fn bind(&mut self, at: usize) {
        self.link(at, self.pos)
    }
    pub fn jmp_to(&mut self, target: usize) {
        let at = self.jmp();
        self.link(at, target)
    }
    /// Short forms for a target at most 127 bytes ahead.
    pub fn jcc8(&mut self, cc: u8) -> usize {
        self.put(0x70 | cc);
        self.put(0);
        self.pos
    }
    pub fn jmp8(&mut self) -> usize {
        self.put(0xeb);
        self.put(0);
        self.pos
    }
    pub fn bind8(&mut self, at: usize) {
        let n = self.pos - at;
        assert!(n < 128);
        // SAFETY: `at` lies behind an emitted jump.
        unsafe { self.pages.base.add(at - 1).write(n as u8) }
    }

    /// VEX prefix, opcode and operands. `pp` 0 none, 1 66, 2 F3, 3 F2.
    #[allow(clippy::too_many_arguments)]
    pub fn vex(
        &mut self,
        pp: u8,
        map: u8,
        w: bool,
        long: bool,
        code: u8,
        reg: u8,
        v: u8,
        rm: Rm,
        imm: usize,
    ) {
        let (x, b) = Self::high(rm);
        let tail = (!v & 15) << 3 | (long as u8) << 2 | pp;
        if x == 0 && b == 0 && !w && map == 1 {
            self.put(0xc5);
            self.put((reg >> 3 ^ 1) << 7 | tail);
        } else {
            self.put(0xc4);
            self.put((reg >> 3 ^ 1) << 7 | (x ^ 1) << 6 | (b ^ 1) << 5 | map);
            self.put((w as u8) << 7 | tail);
        }
        self.put(code);
        self.operand(reg, rm, imm);
    }
    /// Three operand form of the 0F map.
    pub fn v3(&mut self, pp: u8, code: u8, d: u8, a: u8, b: impl Into<Rm>) {
        self.vex(pp, 1, false, false, code, d, a, b.into(), 0)
    }
    pub fn v3i(&mut self, pp: u8, code: u8, d: u8, a: u8, b: impl Into<Rm>, imm: u8) {
        self.vex(pp, 1, false, false, code, d, a, b.into(), 1);
        self.put(imm);
    }
    /// Without a second source.
    pub fn v2(&mut self, pp: u8, code: u8, d: u8, s: impl Into<Rm>) {
        self.v3(pp, code, d, 0, s)
    }
    /// 0F38 and 0F3A maps with a 66 prefix.
    pub fn v38(&mut self, code: u8, d: u8, a: u8, b: impl Into<Rm>) {
        self.vex(1, 2, false, false, code, d, a, b.into(), 0)
    }
    pub fn v3a(&mut self, code: u8, d: u8, a: u8, b: impl Into<Rm>, imm: u8) {
        self.vex(1, 3, false, false, code, d, a, b.into(), 1);
        self.put(imm);
    }
    /// Fused operations on doubles, W = 1.
    pub fn fma(&mut self, code: u8, d: u8, a: u8, b: u8) {
        self.vex(1, 2, true, false, code, d, a, Rm::R(b), 0)
    }
    /// 64 bits between a general and a vector register.
    pub fn movq_to(&mut self, d: u8, s: u8) {
        self.vex(1, 1, true, false, 0x6e, d, 0, Rm::R(s), 0)
    }
}
