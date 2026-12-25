//! Resource functions: buffers and surfaces with memory from the allocator of the program.
//!
//! References: the public WUT headers `include/gx2r/*.h` and `include/coreinit/memdefaultheap.h`,
//! https://github.com/devkitPro/wut (v1.9.2)
//!
//! Assumptions:
//! - The allocator gets (flags, size, alignment) and the function that frees memory gets
//!   (flags, address).
//! - Without an allocator the memory comes from the default heap, through the pointers to
//!   its functions that a title can replace with its own.
//! - Buffers are aligned to 256 bytes, those only for vertices and indices to 64. Stream
//!   output counts its addresses in 256 bytes (VGT_STRMOUT_BUFFER_BASE).
use super::{ops::Op, *};

/// Continues here when the allocator returns.
pub(super) const ALLOCATED: u32 = 0x0100_0038;

const CPU_READ: u32 = 1 << 11;
const CPU_WRITE: u32 = 1 << 12;
const GPU_WRITE: u32 = 1 << 14;
const ALLOCATED_HERE: u32 = 1 << 29;
const VERTEX_OR_INDEX: u32 = 1 << 4 | 1 << 5;
const BOUND: u32 = (1 << 11) - 1;

/// A resource that waits for its memory.
#[derive(Clone, Copy, Serialize, Deserialize)]
pub(super) struct Creating {
    surface: bool,
    at: u32,
    lr: u32,
}

fn alignment(flags: u32) -> u32 {
    if flags & BOUND != 0 && flags & BOUND & !VERTEX_OR_INDEX == 0 {
        64
    } else {
        256
    }
}

impl Process {
    /// Handles the functions about resources. False for all others.
    pub(super) fn resource(&mut self, op: Op, args: [u32; 8]) -> Result<bool, String> {
        use Op::*;
        let [a, b, c, d, ..] = args;
        let result = match op {
            GX2RSetAllocator => {
                self.video.allocator = [a, b];
                0
            }
            GX2RCreateBuffer => {
                self.mem.view(a, 16)?;
                let [flags, size, count] = [0, 4, 8].map(|at| self.mem.word(a + at));
                let bytes = size.checked_mul(count).ok_or("oversized buffer")?;
                self.create(false, a, flags, bytes, alignment(flags))?;
                return Ok(true);
            }
            GX2RCreateBufferUserMemory => {
                self.mem.view(a, 16)?;
                self.mem.set(a + 12, b);
                1
            }
            GX2RCreateSurface => {
                let bytes = self.measure(a, b)?;
                let align = self.mem.word(a + 0x38).max(256);
                self.create(true, a, b, bytes, align)?;
                return Ok(true);
            }
            GX2RCreateSurfaceUserMemory => {
                self.measure(a, d)?;
                self.mem.set(a + 0x24, b);
                self.mem.set(a + 0x2c, c);
                1
            }
            GX2RDestroyBufferEx | GX2RDestroySurfaceEx => {
                let surface = op == GX2RDestroySurfaceEx;
                let (flags, pointer) = if surface { (0x1c, 0x24) } else { (0, 12) };
                self.mem.view(a, 16)?;
                let used = self.mem.word(a + flags);
                let p = self.mem.word(a + pointer);
                self.mem.set(a + pointer, 0);
                self.mem.set(a + flags, used & !ALLOCATED_HERE);
                if p != 0 && used & ALLOCATED_HERE != 0 {
                    let free = self.video.allocator[1];
                    if free != 0 {
                        self.call_guest(free, &[(used | b) & !ALLOCATED_HERE, p], Some(1));
                        return Ok(true);
                    }
                    if let Some(free) = self.replaced(1) {
                        self.call_guest(free, &[p], Some(1));
                        return Ok(true);
                    }
                    self.free_default(p);
                }
                1
            }
            GX2RBufferExists => u32::from(a != 0 && self.mem.word(a + 12) != 0),
            GX2RIsUserMemory => u32::from(a & ALLOCATED_HERE == 0),
            GX2RGetBufferAlignment => alignment(a),
            GX2RGetBufferAllocationSize => {
                let [size, count] = [4, 8].map(|at| self.mem.word(a + at));
                size.wrapping_mul(count).next_multiple_of(64)
            }
            GX2RLockBufferEx | GX2RUnlockBufferEx | GX2RInvalidateBuffer => {
                self.mem.view(a, 16)?;
                let [flags, size, count, at] = [0, 4, 8, 12].map(|i| self.mem.word(a + i));
                self.touch(
                    at,
                    size.wrapping_mul(count),
                    flags | b,
                    op == GX2RLockBufferEx,
                )?;
                at
            }
            GX2RInvalidateMemory => {
                self.touch(b, c, a, false)?;
                0
            }
            GX2RLockSurfaceEx | GX2RUnlockSurfaceEx | GX2RInvalidateSurface => {
                let image = tiles::Image::read(&mut self.mem, a)?;
                let levels = image.surface.levels;
                // A negative level stands for all of them.
                let (from, to) = if (b as i32) < 0 {
                    (0, levels)
                } else {
                    (b, b + 1)
                };
                let mut first = 0;
                for level in from..to {
                    let slices = image.surface.level(level)?.slices;
                    let begin = image.plane(level, 0)?;
                    let end = image.plane(level, slices - 1)?;
                    let len = end.base + end.extent as u32 - begin.base;
                    self.touch(begin.base, len, c, op == GX2RLockSurfaceEx)?;
                    if level == from {
                        first = begin.base;
                    }
                }
                if op == GX2RInvalidateSurface {
                    1
                } else {
                    first
                }
            }
            _ => return Ok(false),
        };
        self.cpu.gpr[3] = result;
        Ok(true)
    }

    /// Computes the sizes of a surface and returns the memory it needs.
    fn measure(&mut self, a: u32, flags: u32) -> Result<u32, String> {
        // The purpose of a surface has the same bits as the flags.
        self.mem.view(a, 0x74)?;
        self.mem.set(a + 0x1c, flags & !ALLOCATED_HERE);
        let args = [a, 0, 0, 0, 0, 0, 0, 0];
        surface::call("GX2CalcSurfaceSizeAndAlignment", args, &mut self.mem).unwrap_or(Ok(0))?;
        let [image, mips] = [0x20, 0x28].map(|at| self.mem.word(a + at));
        let align = self.mem.word(a + 0x38).max(1);
        Ok(image.next_multiple_of(align) + mips)
    }

    fn create(
        &mut self,
        surface: bool,
        at: u32,
        flags: u32,
        bytes: u32,
        align: u32,
    ) -> Result<(), String> {
        let creating = Creating {
            surface,
            at,
            lr: self.cpu.pc,
        };
        let allocate = self.video.allocator[0];
        let own = self.replaced(0);
        if allocate == 0 && own.is_none() {
            let p = self.allocate_default(bytes, align as i32);
            self.cpu.gpr[3] = self.place(creating, p);
            return Ok(());
        }
        self.video.creating.insert(self.kernel.current(), creating);
        self.cpu.lr = ALLOCATED;
        if let Some(own) = own.filter(|_| allocate == 0) {
            self.cpu.gpr[3..5].copy_from_slice(&[bytes, align]);
            self.cpu.pc = own;
        } else {
            self.cpu.gpr[3..6].copy_from_slice(&[flags, bytes, align]);
            self.cpu.pc = allocate;
        }
        Ok(())
    }
    /// The function of the title in place of one of the default heap, see `heap_pointers`.
    fn replaced(&mut self, function: usize) -> Option<u32> {
        let pointer = self.heap_pointers[function];
        let function = if pointer == 0 {
            0
        } else {
            self.mem.word(pointer)
        };
        // The code of titles comes after that of the system.
        (function >= 0x0200_0000).then_some(function)
    }
    /// The allocator has returned.
    pub(super) fn resource_ready(&mut self) -> Result<(), String> {
        let thread = self.kernel.current();
        let creating = self.video.creating.remove(&thread);
        let creating = creating.ok_or("unexpected return from an allocator")?;
        self.cpu.pc = creating.lr;
        self.cpu.lr = creating.lr;
        self.cpu.gpr[3] = self.place(creating, self.cpu.gpr[3]);
        Ok(())
    }
    fn place(&mut self, Creating { surface, at, .. }: Creating, p: u32) -> u32 {
        let m = &mut self.mem;
        let flags = if surface { at + 0x1c } else { at };
        if p != 0 {
            let used = m.word(flags) | ALLOCATED_HERE;
            m.set(flags, used);
        }
        if surface {
            m.set(at + 0x24, p);
            let [size, mips, align] = [0x20, 0x28, 0x38].map(|i| m.word(at + i));
            let mipmaps = p + size.next_multiple_of(align.max(1));
            m.set(at + 0x2c, if p != 0 && mips != 0 { mipmaps } else { 0 });
        } else {
            m.set(at + 12, p);
        }
        u32::from(p != 0)
    }
    fn touch(&mut self, at: u32, len: u32, flags: u32, lock: bool) -> Result<(), String> {
        if lock && flags & CPU_WRITE != 0 && flags & CPU_READ == 0 {
            return Ok(());
        }
        if flags & CPU_READ != 0 || lock {
            self.video.read_by_cpu(&mut self.mem, at, len)?;
        }
        if !lock && flags & GPU_WRITE == 0 {
            self.mem.marks.mark(at, len as usize);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{hle, sample};

    #[test]
    fn buffers_come_from_the_allocator_of_the_program() {
        let mut app = sample();
        let p = 0x1300_0000;
        let code = 0x0220_0000;
        // Returns the size: mr r3, r4. The other function stores the address.
        for (at, op) in [(0, 0x7c83_2378), (4, 0x4e80_0020), (8, 0x4e80_0020)] {
            app.process.mem.set(code + at, op);
        }
        for (at, v) in [(0, 1 << 4), (4, 32), (8, 0x90_0000)] {
            app.process.mem.set(p + at, v);
        }
        let pc = app.pc();
        hle(&mut app, "GX2RSetAllocator", &[code, code + 8]);
        hle(&mut app, "GX2RCreateBuffer", &[p]);
        assert_eq!(app.pc(), code);
        assert_eq!(app.process.cpu.gpr[3..6], [1 << 4, 0x1200_0000, 64]);
        let state = app.save_state().unwrap();
        app.load_state(&state).unwrap();
        for _ in 0..3 {
            app.step().unwrap();
        }
        assert_eq!((app.pc(), app.process.cpu.gpr[3]), (pc, 1));
        assert_eq!(app.process.mem.word(p + 12), 0x1200_0000);
        let lock = hle(&mut app, "GX2RLockBufferEx", &[p, 0]);
        assert_eq!(lock, 0x1200_0000);
        hle(&mut app, "GX2RDestroyBufferEx", &[p, 0]);
        assert_eq!((app.pc(), app.process.cpu.gpr[4]), (code + 8, 0x1200_0000));
        assert_eq!(app.process.mem.word(p + 12), 0);
    }

    #[test]
    fn buffers_come_from_the_default_heap_of_the_program() {
        let mut app = sample();
        let (p, code, pointers) = (0x1300_0000, 0x0220_0000, 0x1300_0100);
        for (at, v) in [(0, 1 << 7), (4, 280), (8, 1)] {
            app.process.mem.set(p + at, v);
        }
        app.process.heap_pointers = [pointers, pointers + 4];
        // The functions of the system are still there.
        app.process.mem.set(pointers, 0x0100_8000);
        app.process.mem.set(pointers + 4, 0x0100_8004);
        assert_eq!(hle(&mut app, "GX2RCreateBuffer", &[p]), 1);
        assert_ne!(app.process.mem.word(p + 12), 0);
        assert_eq!(hle(&mut app, "GX2RDestroyBufferEx", &[p, 0]), 1);

        app.process.mem.set(pointers, code);
        app.process.mem.set(pointers + 4, code + 8);
        for (at, op) in [0x3c60_1200u32, 0x4e80_0020, 0x4e80_0020]
            .iter()
            .enumerate()
        {
            app.process.mem.set(code + at as u32 * 4, *op);
        }
        let pc = app.pc();
        hle(&mut app, "GX2RCreateBuffer", &[p]);
        assert_eq!(
            (app.pc(), &app.process.cpu.gpr[3..5]),
            (code, &[280, 256][..])
        );
        let state = app.save_state().unwrap();
        app.load_state(&state).unwrap();
        for _ in 0..3 {
            app.step().unwrap();
        }
        assert_eq!((app.pc(), app.process.cpu.gpr[3]), (pc, 1));
        assert_eq!(app.process.mem.word(p + 12), 0x1200_0000);
        hle(&mut app, "GX2RDestroyBufferEx", &[p, 0]);
        assert_eq!((app.pc(), app.process.cpu.gpr[3]), (code + 8, 0x1200_0000));
    }

    #[test]
    fn buffers_for_stream_output_are_aligned_to_256_bytes() {
        let mut app = sample();
        for (flags, bytes) in [(1 << 4, 64), (3 << 4, 64), (1 << 4 | 1 << 8, 256), (0, 256)] {
            let args = [flags | 1 << 13];
            assert_eq!(hle(&mut app, "GX2RGetBufferAlignment", &args), bytes);
        }
    }

    #[test]
    fn surfaces_use_the_default_heap_without_an_allocator() {
        let mut app = sample();
        let p = 0x4000_0000;
        for (at, v) in [(0, 1), (4, 64), (8, 64), (0xc, 1), (0x10, 3), (0x14, 0x1a)] {
            app.process.mem.set(p + at, v);
        }
        assert_eq!(hle(&mut app, "GX2RCreateSurface", &[p, 1]), 1);
        let image = app.process.mem.word(p + 0x24);
        assert!(image != 0 && app.process.mem.word(p + 0x2c) > image);
        assert_eq!(hle(&mut app, "GX2RLockSurfaceEx", &[p, 0, 0]), image);
        assert_eq!(hle(&mut app, "GX2RDestroySurfaceEx", &[p, 0]), 1);
        assert_eq!(app.process.mem.word(p + 0x24), 0);
    }
}
