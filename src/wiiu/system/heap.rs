//! Heaps of coreinit beyond plain allocation: options of expanded and frame heaps,
//! block and unit heaps, allocators and lists.
//!
//! References: WUT headers coreinit/memheap.h, memexpheap.h, memfrmheap.h,
//! memblockheap.h, memunitheap.h, memallocator.h and memlist.h.
//!
//! Assumptions:
//! - Free and used ranges are kept outside of guest memory. The headers have the tag, the
//!   range, the flags and the group as documented. Block lists in them stay empty.
//! - A block heap needs one tracking block for each range beyond the first.
use super::*;

pub(super) const TAG_EXP: u32 = 0x4558_5048;
pub(super) const TAG_FRAME: u32 = 0x4652_4d48;
const TAG_BLOCK: u32 = 0x424c_4b48;
const TAG_UNIT: u32 = 0x554e_5448;
const TAG_USER: u32 = 0x5553_5248;
const START: u32 = 0x18;
const END: u32 = 0x1c;
const FLAGS: u32 = 0x30;
/// Of an expanded heap.
const GROUP: u32 = 0x50;
const ATTRIBUTES: u32 = 0x52;
/// Of a unit heap.
const FREE: u32 = 0x40;
const UNIT: u32 = 0x44;

#[derive(Default, Serialize, Deserialize)]
pub(super) struct Extra {
    /// Groups of blocks other than 0.
    groups: BTreeMap<u32, u32>,
    /// Allocations of a frame heap when a state was recorded.
    states: BTreeMap<u32, Vec<(u32, Vec<u32>)>>,
    /// Tracking blocks of block heaps.
    tracking: BTreeMap<u32, u32>,
}

impl Process {
    /// Writes the header of a new expanded or frame heap.
    pub(in super::super) fn describe_heap(
        &mut self,
        heap: u32,
        expanded: bool,
        size: u32,
        flags: u32,
    ) -> u32 {
        self.forget_heap(heap);
        let m = &mut self.mem;
        let _ = m.fill(heap, 0x54, 0);
        for (offset, v) in [
            (0, if expanded { TAG_EXP } else { TAG_FRAME }),
            (START, heap + 0x100),
            (END, heap + size),
            (FLAGS, flags),
        ] {
            m.set(heap + offset, v);
        }
        heap
    }
    pub(in super::super) fn forget_heap(&mut self, heap: u32) {
        let extra = &mut self.system.heaps;
        extra.states.remove(&heap);
        extra.tracking.remove(&heap);
    }
    /// Options of the heap that concern a new block.
    pub(in super::super) fn allocated(&mut self, heap: u32, p: u32, size: u32) {
        let m = &mut self.mem;
        let tag = m.word(heap);
        if m.word(heap + FLAGS) & 1 != 0 {
            let _ = m.fill(p, size as usize, 0);
        }
        let group = if tag == TAG_EXP {
            m.read(heap + GROUP, 2)
        } else {
            0
        };
        let groups = &mut self.system.heaps.groups;
        if group != 0 {
            groups.insert(p, group);
        } else if !groups.is_empty() {
            groups.remove(&p);
        }
    }
    /// The smallest heap around an address.
    fn heap_around(&self, p: u32) -> u32 {
        self.heaps
            .iter()
            .filter_map(|(id, heap)| {
                let (lo, hi) = heap.bounds()?;
                (*id != p && lo <= p && p < hi).then_some((hi - lo, *id))
            })
            .min()
            .map_or(0, |(_, id)| id)
    }
    /// The live block at an address, with its end and direction.
    fn user_block(&self, p: u32) -> Option<(u32, bool)> {
        let blocks = self.heaps.values().filter_map(|h| h.live.get(&p).copied());
        blocks.min()
    }
    fn tracking_left(&self, heap: u32) -> u32 {
        let used = self
            .heaps
            .get(&heap)
            .map_or(0, |h| (h.free.len() + h.live.len()) as u32);
        // The first range has a block in the header.
        let all = self.system.heaps.tracking.get(&heap).copied().unwrap_or(0) + 1;
        all.saturating_sub(used)
    }
    /// Removes free memory from the end and returns the size that is left.
    fn adjust(&mut self, heap: u32) -> u32 {
        let Some(h) = self.heaps.get_mut(&heap) else {
            return 0;
        };
        let used = h.live.values().next_back().map(|(end, _)| *end);
        let end = used.unwrap_or(heap + 0x100);
        h.free.retain(|lo, _| *lo < end);
        self.mem.set(heap + END, end);
        end - heap
    }

    pub(super) fn heap_call(
        &mut self,
        name: &str,
        [a, b, c, d, e, f, _, _]: [u32; 8],
    ) -> Result<Option<Outcome>, String> {
        let m = &mut self.mem;
        let value = match name {
            "MEMSetAllocModeForExpHeap" => {
                let Some(heap) = self.heaps.get_mut(&a) else {
                    return Ok(Some(Outcome::Value(0)));
                };
                heap.nearest = b & 1 != 0;
                let old = m.read(a + ATTRIBUTES, 2);
                m.write(a + ATTRIBUTES, 2, old & !1 | b & 1);
                old & 1
            }
            "MEMGetAllocModeForExpHeap" => m.read(a + ATTRIBUTES, 2) & 1,
            "MEMSetGroupIDForExpHeap" => {
                let old = m.read(a + GROUP, 2);
                m.write(a + GROUP, 2, b);
                old
            }
            "MEMGetGroupIDForExpHeap" => m.read(a + GROUP, 2),
            "MEMGetGroupIDForMBlockExpHeap" => {
                self.system.heaps.groups.get(&a).copied().unwrap_or(0)
            }
            "MEMGetAllocDirForMBlockExpHeap" => {
                self.user_block(a).is_some_and(|(_, tail)| tail).into()
            }
            "MEMGetSizeForMBlockFrmHeap" => self.user_block(a).map_or(0, |(end, _)| end - a),
            "MEMAdjustExpHeap" | "MEMAdjustFrmHeap" => self.adjust(a),
            "MEMResizeForMBlockExpHeap" | "MEMResizeForMBlockFrmHeap" => {
                let done = self.heaps.get_mut(&a).is_some_and(|h| h.resize(b, c));
                if done { c } else { 0 }
            }
            "MEMVisitAllocatedForExpHeap" => {
                let list = self.heaps.get(&a).map(|h| h.live.keys().rev().copied());
                let list = list.map(Iterator::collect).unwrap_or_default();
                return Ok(Some(self.visit(a, b, c, list)));
            }
            "MEMCheckExpHeap" | "MEMCheckHeap" => self.heaps.contains_key(&a).into(),
            "MEMDumpHeap"
            | "MEMiDumpUnitHeap"
            | "MEMSetFillValForHeap"
            | "MEMGetFillValForHeap" => 0,
            "MEMFindContainHeap" | "MEMFindParentHeap" => self.heap_around(a),
            "MEMGetArena" => match a {
                0x0100_3100 => 0,
                0x0100_3200 => 8,
                _ => 1,
            },
            "MEMCreateUserHeapHandle" => {
                if b < 0x40 || !Memory::range(a, b as usize) {
                    return Ok(Some(Outcome::Value(0)));
                }
                m.fill(a, 0x40, 0)?;
                for (offset, v) in [(0, TAG_USER), (START, a + 0x40), (END, a + b)] {
                    m.set(a + offset, v);
                }
                a
            }

            "MEMRecordStateForFrmHeap" => {
                let Some(heap) = self.heaps.get(&a) else {
                    return Ok(Some(Outcome::Value(0)));
                };
                let live = heap.live.keys().copied().collect();
                let states = self.system.heaps.states.entry(a).or_default();
                states.push((b, live));
                1
            }
            "MEMFreeByStateToFrmHeap" => {
                // Tag 0 is the last state.
                let states = self.system.heaps.states.entry(a).or_default();
                let found = states.iter().rposition(|(tag, _)| b == 0 || *tag == b);
                let (Some(i), Some(heap)) = (found, self.heaps.get_mut(&a)) else {
                    return Ok(Some(Outcome::Value(0)));
                };
                let (_, keep) = states.swap_remove(i);
                states.truncate(i);
                let blocks: Vec<_> = heap.live.keys().copied().collect();
                for p in blocks {
                    if keep.binary_search(&p).is_err() {
                        heap.release(p);
                    }
                }
                1
            }

            "MEMInitBlockHeap" => {
                // heap, start, end, tracking, its size, flags
                if !Memory::range(a, 0x80) || b >= c || !Memory::range(b, (c - b) as usize) {
                    return Ok(Some(Outcome::Value(0)));
                }
                self.forget_heap(a);
                let m = &mut self.mem;
                m.fill(a, 0x80, 0)?;
                for (offset, v) in [(0, TAG_BLOCK), (START, b), (END, c), (FLAGS, f)] {
                    m.set(a + offset, v);
                }
                self.heaps.insert(a, services::Heap::new(b, c));
                self.system.heaps.tracking.insert(a, tracking_blocks(e));
                a
            }
            "MEMDestroyBlockHeap" => {
                self.heaps.remove(&a);
                self.forget_heap(a);
                self.mem.set(a, 0);
                a
            }
            "MEMAddBlockHeapTracking" => match self.system.heaps.tracking.get_mut(&a) {
                Some(count) => {
                    *count += tracking_blocks(c);
                    0
                }
                None => u32::MAX,
            },
            "MEMGetTrackingLeftInBlockHeap" => self.tracking_left(a),
            "MEMAllocFromBlockHeapEx" => {
                // An allocation splits a range into up to three.
                if self.tracking_left(a) < 2 {
                    0
                } else {
                    self.allocate(a, b, c as i32)
                }
            }
            "MEMAllocFromBlockHeapAt" => {
                let left = self.tracking_left(a);
                let done = left >= 2 && self.heaps.get_mut(&a).is_some_and(|h| place(h, b, c));
                if done {
                    self.allocated(a, b, c);
                    b
                } else {
                    0
                }
            }
            "MEMFreeToBlockHeap" => {
                if let Some(heap) = self.heaps.get_mut(&a) {
                    heap.release(b);
                }
                0
            }
            "MEMGetAllocatableSizeForBlockHeapEx" => {
                self.heaps.get(&a).map_or(0, |h| h.largest(b as i32))
            }
            "MEMGetTotalFreeSizeForBlockHeap" => self
                .heaps
                .get(&a)
                .map_or(0, |h| h.free.iter().map(|(lo, hi)| hi - lo).sum()),

            "MEMCreateUnitHeapEx" => {
                // heap, size, size of a block, alignment, flags
                let align = d.max(4);
                let ok = align.is_power_of_two()
                    && c > 0
                    && c < 1 << 30
                    && Memory::range(a, b as usize)
                    && b > 0x48;
                if !ok {
                    return Ok(Some(Outcome::Value(0)));
                }
                let unit = c.next_multiple_of(align);
                // No aligned address may be left at the end of the address space.
                let first = (a + 0x48).checked_next_multiple_of(align);
                let first = first.unwrap_or(u32::MAX);
                let count = (a + b).saturating_sub(first) / unit;
                if count == 0 {
                    return Ok(Some(Outcome::Value(0)));
                }
                m.fill(a, 0x48, 0)?;
                for (offset, v) in [
                    (0, TAG_UNIT),
                    (START, first),
                    (END, first + count * unit),
                    (FLAGS, e),
                    (FREE, first),
                    (UNIT, unit),
                ] {
                    m.set(a + offset, v);
                }
                for i in 0..count {
                    let next = if i + 1 < count {
                        first + (i + 1) * unit
                    } else {
                        0
                    };
                    m.set(first + i * unit, next);
                }
                a
            }
            "MEMDestroyUnitHeap" => {
                m.set(a, 0);
                a
            }
            "MEMAllocFromUnitHeap" => self.unit_alloc(a),
            "MEMFreeToUnitHeap" => {
                self.unit_free(a, b);
                0
            }
            "MEMCountFreeBlockForUnitHeap" => {
                let (mut p, mut n) = (m.word(a + FREE), 0);
                while Memory::range(p, 4) && n < 1 << 26 {
                    n += 1;
                    p = m.word(p);
                }
                n
            }
            "MEMCalcHeapSizeForUnitHeap" => {
                let align = c.max(4);
                if !align.is_power_of_two() {
                    return Ok(Some(Outcome::Value(0)));
                }
                a.next_multiple_of(align)
                    .saturating_mul(b)
                    .saturating_add(0x48 + align - 4)
            }

            "MEMAllocFromAllocator" | "MEMFreeToAllocator" => {
                // The functions are those of the application or TRAP_NAMES.
                let entry = if name == "MEMFreeToAllocator" { 4 } else { 0 };
                let table = m.word(a);
                let function = m.word(table.wrapping_add(entry));
                self.cpu.pc = function;
                return Ok(Some(Outcome::Done));
            }
            _ if name.starts_with("MEMInitAllocatorFor") => {
                let kind = match name.trim_start_matches("MEMInitAllocatorFor") {
                    "DefaultHeap" => 0,
                    "ExpHeap" => 1,
                    "FrmHeap" => 2,
                    "UnitHeap" => 3,
                    "BlockHeap" => 4,
                    _ => return Ok(None),
                };
                if !Memory::range(a, 16) {
                    return Err("invalid allocator".into());
                }
                let heap = if kind == 0 { DEFAULT_HEAP } else { b };
                let align = if matches!(kind, 0 | 3) { 16 } else { c };
                for (offset, v) in [(0, ALLOCATORS + kind * 8), (4, heap), (8, align), (12, 0)] {
                    m.set(a + offset, v);
                }
                0
            }
            _ if name.starts_with("MEMAllocatorAlloc") => {
                let (heap, align) = (m.word(a + 4), m.word(a + 8) as i32);
                if name.ends_with("Unit") {
                    self.unit_alloc(heap)
                } else {
                    self.allocate(heap, b, align)
                }
            }
            _ if name.starts_with("MEMAllocatorFree") => {
                let heap = m.word(a + 4);
                if name.ends_with("Unit") {
                    self.unit_free(heap, b);
                } else if !name.ends_with("Frm")
                    && let Some(heap) = self.heaps.get_mut(&heap)
                {
                    heap.release(b);
                }
                0
            }

            _ if name.contains("List") => return self.list_call(name, [a, b, c]),
            _ => return Ok(None),
        };
        Ok(Some(Outcome::Value(value)))
    }
    fn unit_alloc(&mut self, heap: u32) -> u32 {
        let m = &mut self.mem;
        let p = m.word(heap + FREE);
        if m.word(heap) != TAG_UNIT || !Memory::range(p, 4) {
            return 0;
        }
        let next = m.word(p);
        m.set(heap + FREE, next);
        if m.word(heap + FLAGS) & 1 != 0 {
            let size = m.word(heap + UNIT);
            let _ = m.fill(p, size as usize, 0);
        }
        p
    }
    fn unit_free(&mut self, heap: u32, p: u32) {
        let m = &mut self.mem;
        if m.word(heap) == TAG_UNIT && Memory::range(p, 4) {
            let next = m.word(heap + FREE);
            m.set(p, next);
            m.set(heap + FREE, p);
        }
    }
    /// Lists of objects that have their links inside.
    fn list_call(&mut self, name: &str, [list, b, c]: [u32; 3]) -> Result<Option<Outcome>, String> {
        let m = &mut self.mem;
        if !Memory::range(list, 12) {
            return Err("invalid list".into());
        }
        if name == "MEMInitList" {
            m.fill(list, 12, 0)?;
            m.write(list + 10, 2, b);
            return Ok(Some(Outcome::Value(0)));
        }
        let link = m.read(list + 10, 2);
        let count = m.read(list + 8, 2);
        // Links: the previous and the next object.
        let value = match name {
            "MEMGetNextListObject" | "MEMGetPrevListObject" => {
                let next = name.contains("Next");
                if b == 0 {
                    m.word(list + if next { 0 } else { 4 })
                } else {
                    m.word(b.wrapping_add(link + if next { 4 } else { 0 }))
                }
            }
            "MEMGetNthListObject" => {
                let mut p = m.word(list);
                for _ in 0..b & 0xffff {
                    if p == 0 {
                        break;
                    }
                    p = m.word(p.wrapping_add(link + 4));
                }
                p
            }
            "MEMAppendListObject" | "MEMPrependListObject" | "MEMInsertListObject" => {
                let (before, object) = match name {
                    "MEMAppendListObject" => (0, b),
                    "MEMPrependListObject" => (m.word(list), b),
                    _ => (b, c),
                };
                let previous = if before == 0 {
                    m.word(list + 4)
                } else {
                    m.word(before.wrapping_add(link))
                };
                m.set(object.wrapping_add(link), previous);
                m.set(object.wrapping_add(link + 4), before);
                m.set(
                    if previous == 0 {
                        list
                    } else {
                        previous + link + 4
                    },
                    object,
                );
                m.set(if before == 0 { list + 4 } else { before + link }, object);
                m.write(list + 8, 2, count + 1);
                0
            }
            "MEMRemoveListObject" => {
                let previous = m.word(b.wrapping_add(link));
                let next = m.word(b.wrapping_add(link + 4));
                m.set(
                    if previous == 0 {
                        list
                    } else {
                        previous + link + 4
                    },
                    next,
                );
                m.set(if next == 0 { list + 4 } else { next + link }, previous);
                m.set_long(b.wrapping_add(link), 0);
                m.write(list + 8, 2, count.saturating_sub(1));
                0
            }
            _ => return Ok(None),
        };
        Ok(Some(Outcome::Value(value)))
    }
}
/// Blocks behind the header of a tracking area.
fn tracking_blocks(size: u32) -> u32 {
    size.saturating_sub(0x10) / 0x14
}
/// Allocates at a fixed address.
fn place(heap: &mut services::Heap, p: u32, size: u32) -> bool {
    let Some(end) = p.checked_add(size.max(1)) else {
        return false;
    };
    let Some((&lo, &hi)) = heap.free.range(..=p).next_back() else {
        return false;
    };
    if end > hi {
        return false;
    }
    heap.free.remove(&lo);
    if lo < p {
        heap.free.insert(lo, p);
    }
    if end < hi {
        heap.free.insert(end, hi);
    }
    heap.live.insert(p, (end, false));
    true
}
