//! Guest physical memory as the graphics unit addresses it: MEM1 from 0 and,
//! on Wii, MEM2 from 0x10000000 (https://wiibrew.org/wiki/Memory_Map).
//! Ranges never span banks; indexing outside a bank panics like a slice.
use crate::space::touched;
use std::ops::{Index, IndexMut, Range, RangeFrom};

pub(crate) const MEM2_BASE: usize = 0x1000_0000;

/// Read-only view of both banks.
#[derive(Clone, Copy, Default)]
pub(crate) struct Mem<'a> {
    ram: &'a [u8],
    mem2: &'a [u8],
}

/// Writable view of both banks.
pub(crate) struct MemMut<'a> {
    ram: &'a mut [u8],
    mem2: &'a mut [u8],
}

/// The bank offset of `at`: (true for MEM2, offset).
#[inline]
fn split(at: usize) -> (bool, usize) {
    if at >= MEM2_BASE {
        (true, at - MEM2_BASE)
    } else {
        (false, at)
    }
}

impl<'a> Mem<'a> {
    #[inline]
    fn bank(&self, at: usize) -> (&'a [u8], usize) {
        match split(at) {
            (true, o) => (self.mem2, o),
            (false, o) => (self.ram, o),
        }
    }
    /// The bytes of `r` when they lie inside one bank.
    #[inline]
    pub fn get(&self, r: Range<usize>) -> Option<&'a [u8]> {
        let len = r.end.checked_sub(r.start)?;
        let (bank, o) = self.bank(r.start);
        bank.get(o..o.checked_add(len)?)
    }
    /// Whether `n` bytes from `at` are inside one bank.
    #[inline]
    pub fn holds(&self, at: usize, n: usize) -> bool {
        at.checked_add(n)
            .is_some_and(|end| self.get(at..end).is_some())
    }
}

impl<'a> From<&'a [u8]> for Mem<'a> {
    fn from(ram: &'a [u8]) -> Self {
        Self { ram, mem2: &[] }
    }
}

impl<'a> From<&'a Vec<u8>> for Mem<'a> {
    fn from(ram: &'a Vec<u8>) -> Self {
        Self { ram, mem2: &[] }
    }
}

impl<'a> From<&'a crate::space::Ram> for Mem<'a> {
    fn from(ram: &'a crate::space::Ram) -> Self {
        Self { ram, mem2: &[] }
    }
}

impl<'a, const N: usize> From<&'a [u8; N]> for Mem<'a> {
    fn from(ram: &'a [u8; N]) -> Self {
        Self { ram, mem2: &[] }
    }
}

impl Index<usize> for Mem<'_> {
    type Output = u8;
    #[inline]
    fn index(&self, at: usize) -> &u8 {
        let (bank, o) = self.bank(at);
        &bank[o]
    }
}

impl Index<Range<usize>> for Mem<'_> {
    type Output = [u8];
    #[inline]
    fn index(&self, r: Range<usize>) -> &[u8] {
        let (bank, o) = self.bank(r.start);
        &bank[o..o + (r.end - r.start)]
    }
}

impl Index<RangeFrom<usize>> for Mem<'_> {
    type Output = [u8];
    #[inline]
    fn index(&self, r: RangeFrom<usize>) -> &[u8] {
        let (bank, o) = self.bank(r.start);
        &bank[o..]
    }
}

impl<'a> MemMut<'a> {
    pub fn new(ram: &'a mut [u8], mem2: &'a mut [u8]) -> Self {
        Self { ram, mem2 }
    }
    /// A read-only view for the duration of the borrow.
    #[inline]
    pub fn view(&self) -> Mem<'_> {
        Mem {
            ram: self.ram,
            mem2: self.mem2,
        }
    }
    #[inline]
    pub fn get(&self, r: Range<usize>) -> Option<&[u8]> {
        let len = r.end.checked_sub(r.start)?;
        match split(r.start) {
            (true, o) => self.mem2.get(o..o.checked_add(len)?),
            (false, o) => self.ram.get(o..o.checked_add(len)?),
        }
    }
    #[inline]
    pub fn get_mut(&mut self, r: Range<usize>) -> Option<&mut [u8]> {
        let len = r.end.checked_sub(r.start)?;
        let bytes = match split(r.start) {
            (true, o) => self.mem2.get_mut(o..o.checked_add(len)?),
            (false, o) => self.ram.get_mut(o..o.checked_add(len)?),
        }?;
        touched(bytes);
        Some(bytes)
    }
    #[inline]
    pub fn holds(&self, at: usize, n: usize) -> bool {
        self.view().holds(at, n)
    }
}

impl<'a> From<&'a mut [u8]> for MemMut<'a> {
    fn from(ram: &'a mut [u8]) -> Self {
        Self { ram, mem2: &mut [] }
    }
}

impl Index<usize> for MemMut<'_> {
    type Output = u8;
    #[inline]
    fn index(&self, at: usize) -> &u8 {
        match split(at) {
            (true, o) => &self.mem2[o],
            (false, o) => &self.ram[o],
        }
    }
}

impl IndexMut<usize> for MemMut<'_> {
    #[inline]
    fn index_mut(&mut self, at: usize) -> &mut u8 {
        let byte = match split(at) {
            (true, o) => &mut self.mem2[o],
            (false, o) => &mut self.ram[o],
        };
        touched(std::slice::from_ref(byte));
        byte
    }
}

impl Index<Range<usize>> for MemMut<'_> {
    type Output = [u8];
    #[inline]
    fn index(&self, r: Range<usize>) -> &[u8] {
        let len = r.end - r.start;
        match split(r.start) {
            (true, o) => &self.mem2[o..o + len],
            (false, o) => &self.ram[o..o + len],
        }
    }
}

impl IndexMut<Range<usize>> for MemMut<'_> {
    #[inline]
    fn index_mut(&mut self, r: Range<usize>) -> &mut [u8] {
        let len = r.end - r.start;
        let bytes = match split(r.start) {
            (true, o) => &mut self.mem2[o..o + len],
            (false, o) => &mut self.ram[o..o + len],
        };
        touched(bytes);
        bytes
    }
}

impl Index<RangeFrom<usize>> for MemMut<'_> {
    type Output = [u8];
    #[inline]
    fn index(&self, r: RangeFrom<usize>) -> &[u8] {
        match split(r.start) {
            (true, o) => &self.mem2[o..],
            (false, o) => &self.ram[o..],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn banks_resolve_by_physical_address() {
        let mut ram = vec![0u8; 64];
        let mut mem2 = vec![0u8; 64];
        ram[8] = 1;
        mem2[8] = 2;
        let mut m = MemMut::new(&mut ram, &mut mem2);
        assert_eq!((m[8], m[MEM2_BASE + 8]), (1, 2));
        m[MEM2_BASE + 9] = 3;
        m.get_mut(MEM2_BASE + 60..MEM2_BASE + 64).unwrap().fill(4);
        let v = m.view();
        assert_eq!(v.get(MEM2_BASE + 8..MEM2_BASE + 10), Some(&[2, 3][..]));
        assert_eq!(&v[MEM2_BASE + 62..], &[4, 4]);
        // Ranges past a bank or in the gap between them are absent.
        assert!(v.get(60..68).is_none());
        assert!(v.get(0x0180_0000..0x0180_0004).is_none());
        assert!(v.get(MEM2_BASE + 62..MEM2_BASE + 66).is_none());
        assert!(v.holds(MEM2_BASE, 64) && !v.holds(MEM2_BASE, 65));
        // A GameCube view has no MEM2.
        let gc = Mem::from(&ram);
        assert!(gc.get(MEM2_BASE..MEM2_BASE + 1).is_none());
        assert_eq!(gc[8], 1);
    }
}
