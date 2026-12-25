//! Calls about the areas of the address space.
//!
//! References: WUT headers coreinit/memory.h (shared data, foreground bucket, limits of
//! the memories) and memorymap.h (addresses); WiiUBrew, "Cafe OS" (virtual memory map)
//! and "Memory map" (physical areas of the processes).
//!
//! Assumptions:
//! - OSEnableOverlayArena stores the address through its second and the size through its
//!   third argument, and 0 means success for it and for OSDisableOverlayArena. The
//!   first argument has no effect here. This is what Splatoon needs to go on.
//! - Every title may enable the arena. The field overlay_arena in cos.xml is 1 for some
//!   titles and 0 or missing for others. Its meaning is not documented.
//! - The whole foreground bucket is free for the application.
//! - One font serves all four languages.
//! - The physical memory of an application is its data followed by its code. Nothing is
//!   left for own mappings, as in the settings of the titles we looked at.
use super::*;
use memory::{BUCKET, LIMIT, MEM1, OVERLAY, SHARED};

/// Start of the data of an application and of its physical memory.
const DATA: u32 = 0x1000_0000;
const DATA_HOST: u32 = 0x5000_0000;
const CODE: u32 = 0x0200_0000;
const SYSTEM: u32 = 0x0100_0000;

impl Process {
    pub(super) fn space_call(
        &mut self,
        name: &str,
        [a, b, c, d, ..]: [u32; 8],
    ) -> Result<Option<u32>, String> {
        let m = &mut self.mem;
        Ok(Some(match name {
            "OSIsEnabledOverlayArena" => m.overlay().into(),
            "OSEnableOverlayArena" => {
                m.set_overlay(true)?;
                self.pair(b, c, (OVERLAY.0, OVERLAY.1));
                0
            }
            "OSDisableOverlayArena" => {
                m.set_overlay(false)?;
                0
            }
            "OSGetSharedData" => match m.font() {
                Some(font) if a < 4 => self.pair(c, d, font).into(),
                _ => 0,
            },
            "OSGetForegroundBucket" | "OSGetForegroundBucketFreeArea" => {
                self.pair(a, b, (BUCKET.0, BUCKET.1)).into()
            }
            "OSGetMemBound" => {
                let area = match a {
                    1 => (MEM1.0, MEM1.1),
                    2 => (self.mem2.0, self.mem2.1 - self.mem2.0),
                    _ => return Ok(Some(u32::MAX)),
                };
                u32::from(self.pair(b, c, area)).wrapping_sub(1)
            }
            "OSIsAddressValid" => m.allows(a, 1, false).into(),
            "__OSValidateAddressSpaceRange" => m.allows(b, c as usize, false).into(),
            // Invalid, read-only or read and write.
            "OSQueryVirtAddr" => u32::from(m.allows(a, 1, false)) + u32::from(m.allows(a, 1, true)),
            "OSEffectiveToPhysical" => {
                if !m.allows(a, 1, false) {
                    return Ok(Some(0));
                }
                let mut areas = self.physical().into_iter();
                let area = areas.find(|(p, _, n)| a.wrapping_sub(*p) < *n);
                area.map_or(0, |(p, to, _)| a - p + to)
            }
            "__OSPhysicalToEffectiveCached" => {
                let mut areas = self.physical().into_iter();
                let area = areas.find(|(_, from, n)| a.wrapping_sub(*from) < *n);
                area.map_or(0, |(p, from, _)| a - from + p)
            }
            "OSGetDataPhysAddrRange" => {
                let size = self.mem2.1 - DATA;
                self.pair(a, b, (DATA_HOST, size)).into()
            }
            "OSGetAvailPhysAddrRange" | "OSGetMapVirtAddrRange" => self.pair(a, b, (0, 0)).into(),
            "OSAllocVirtAddr" | "OSFreeVirtAddr" | "OSMapMemory" | "OSUnmapMemory" => 0,
            _ => return Ok(None),
        }))
    }
    /// Writes an address and a size. False for an invalid output.
    fn pair(&mut self, at: u32, size: u32, (start, len): (u32, u32)) -> bool {
        self.give(at, &start.to_be_bytes()) && self.give(size, &len.to_be_bytes())
    }
    /// Virtual and physical address and size of the areas.
    fn physical(&self) -> [(u32, u32, u32); 8] {
        let data = self.mem2.1 - DATA;
        [
            (MEM1.0, 0, MEM1.1),
            (BUCKET.0, 0x1400_0000, BUCKET.1),
            (SHARED.0, 0x1800_0000, SHARED.1),
            (SYSTEM, 0x3200_0000, CODE - SYSTEM),
            (STACKS, 0x3300_0000, LIMIT as u32 - STACKS),
            (OVERLAY.0, 0x3400_0000, OVERLAY.1),
            (DATA, DATA_HOST, data),
            (CODE, DATA_HOST + data, ((1 << 30) - data).min(DATA - CODE)),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::tests::{hle, sample};
    use super::*;

    const OUT: u32 = 0x1100_0000;
    fn pair(app: &mut WiiU) -> (u32, u32) {
        (app.process.mem.word(OUT), app.process.mem.word(OUT + 4))
    }
    #[test]
    fn base_heaps_agree_with_the_limits() {
        let mut app = sample();
        for (kind, area) in [(0, MEM1), (8, BUCKET)] {
            let heap = hle(&mut app, "MEMGetBaseHeapHandle", &[kind]);
            let size = hle(&mut app, "MEMGetAllocatableSizeForExpHeapEx", &[heap, 4]);
            assert_eq!(size, area.1);
            let p = hle(&mut app, "MEMAllocFromExpHeapEx", &[heap, size, 4]);
            assert_eq!(p, area.0);
            hle(&mut app, "memset", &[p, 0xa5, size]);
            assert_eq!(app.process.mem.word(area.end() - 4), 0xa5a5_a5a5);
        }
        assert_eq!(hle(&mut app, "OSGetMemBound", &[1, OUT, OUT + 4]), 0);
        assert_eq!(pair(&mut app), (MEM1.0, 0x200_0000));
        for name in ["OSGetForegroundBucket", "OSGetForegroundBucketFreeArea"] {
            assert_eq!(hle(&mut app, name, &[OUT, OUT + 4]), 1);
            assert_eq!(pair(&mut app), (0xe000_0000, 0x280_0000));
        }
        assert_eq!(hle(&mut app, "OSGetMemBound", &[2, OUT, OUT + 4]), 0);
        let (start, size) = pair(&mut app);
        let heap = hle(&mut app, "MEMGetBaseHeapHandle", &[1]);
        let free = hle(&mut app, "MEMGetAllocatableSizeForExpHeapEx", &[heap, 4]);
        // No settings and little code: all up to the stacks of the system.
        assert_eq!((start + size, free), (0x4f00_0000, size));
        assert_eq!(hle(&mut app, "OSGetMemBound", &[3, OUT, OUT + 4]), u32::MAX);
        assert_eq!(
            hle(&mut app, "OSGetMemBound", &[1, 0x5000_0000, 0]),
            u32::MAX
        );
    }
    #[test]
    fn the_overlay_arena_can_be_used_while_it_is_enabled() {
        let mut app = sample();
        let valid = |app: &mut WiiU| hle(app, "OSIsAddressValid", &[OVERLAY.0]);
        assert_eq!(hle(&mut app, "OSIsEnabledOverlayArena", &[]), 0);
        assert_eq!(valid(&mut app), 0);
        assert_eq!(hle(&mut app, "OSEnableOverlayArena", &[1, OUT, OUT + 4]), 0);
        assert_eq!(pair(&mut app), (0xa000_0000, 0x1c00_0000));
        assert_eq!(hle(&mut app, "OSIsEnabledOverlayArena", &[]), 1);
        assert_eq!(valid(&mut app), 1);
        app.process.mem.set(OVERLAY.end() - 4, 7);
        let state = app.save_state().unwrap();
        assert_eq!(hle(&mut app, "OSDisableOverlayArena", &[1]), 0);
        assert_eq!(hle(&mut app, "OSIsEnabledOverlayArena", &[]), 0);
        assert_eq!(valid(&mut app), 0);
        // A state of an older version has no areas.
        let mut old = state.clone();
        old[4] -= 1;
        assert!(app.load_state(&old).is_err());
        app.load_state(&state).unwrap();
        assert_eq!(hle(&mut app, "OSIsEnabledOverlayArena", &[]), 1);
        assert_eq!(app.process.mem.word(OVERLAY.end() - 4), 7);
        assert_eq!(app.process.mem.fault, None);
    }
    #[test]
    fn the_shared_font_comes_from_the_host() {
        let font: Vec<u8> = (0..1000u32).map(|i| (i * 7) as u8 | 1).collect();
        let mut app = sample();
        for kind in 0..5 {
            let args = [kind, 0, OUT, OUT + 4];
            assert_eq!(hle(&mut app, "OSGetSharedData", &args), 0);
        }
        let without = app.save_state().unwrap();
        let mut app = sample();
        app.set_shared_font(font.clone()).unwrap();
        for kind in 0..5 {
            let found = u32::from(kind < 4);
            app.process.mem.fill(OUT, 8, 0).unwrap();
            let args = [kind, 0, OUT, OUT + 4];
            assert_eq!(hle(&mut app, "OSGetSharedData", &args), found);
            assert_eq!(pair(&mut app), (SHARED.0 * found, 1000 * found));
        }
        assert_eq!(app.process.mem.view(SHARED.0, 1000).unwrap(), font);
        assert_eq!(hle(&mut app, "OSQueryVirtAddr", &[SHARED.0]), 1);
        assert!(app.process.mem.put(SHARED.0, &[1]).is_err());
        assert!(app.set_shared_font(vec![1]).is_err());
        let with = app.save_state().unwrap();
        // The state decides which font its title sees, whatever this session has.
        app.load_state(&without).unwrap();
        assert_eq!(hle(&mut app, "OSGetSharedData", &[2, 0, OUT, OUT + 4]), 0);
        let mut other = sample();
        other.set_shared_font(vec![9; 5000]).unwrap();
        other.load_state(&with).unwrap();
        assert_eq!(hle(&mut other, "OSGetSharedData", &[2, 0, OUT, OUT + 4]), 1);
        assert_eq!(pair(&mut other), (SHARED.0, 1000));
        assert_eq!(other.process.mem.view(SHARED.0, 1000).unwrap(), font);
        assert_eq!(other.process.mem.word(SHARED.0 + 1000), 0);
    }
    #[test]
    fn addresses_translate_both_ways() {
        let mut app = sample();
        let end = app.process.mem2.1;
        for (p, expected) in [
            (0xf400_0000, 0),
            (0xf5ff_ffff, 0x01ff_ffff),
            (0xe000_0010, 0x1400_0010),
            (0xf800_0000, 0x1800_0000),
            (0x1000_0000, 0x5000_0000),
            (0x1234_5678, 0x5234_5678),
            (0x4fff_ff00, 0x33ff_ff00),
            (0x0200_0000, 0x4000_0000 + end),
        ] {
            assert_eq!(hle(&mut app, "OSEffectiveToPhysical", &[p]), expected);
            let back = hle(&mut app, "__OSPhysicalToEffectiveCached", &[expected]);
            assert_eq!(back, p);
        }
        for p in [0, 0x8000_0000, 0xa000_0000, 0xf600_0000, 0xffff_ffff] {
            assert_eq!(hle(&mut app, "OSEffectiveToPhysical", &[p]), 0);
            assert_eq!(hle(&mut app, "OSIsAddressValid", &[p]), 0);
            assert_eq!(hle(&mut app, "OSQueryVirtAddr", &[p]), 0);
        }
        assert_eq!(hle(&mut app, "OSQueryVirtAddr", &[MEM1.0]), 2);
        let check = |app: &mut WiiU, p, n| hle(app, "__OSValidateAddressSpaceRange", &[0, p, n]);
        assert_eq!(check(&mut app, MEM1.0, MEM1.1), 1);
        assert_eq!(check(&mut app, MEM1.0, MEM1.1 + 1), 0);
        assert_eq!(check(&mut app, 0xffff, 2), 0);
    }
    /// The application may destroy or replace its default heap. The memory stays.
    #[test]
    fn the_limits_do_not_depend_on_the_heaps() {
        let mut app = sample();
        let ask = |app: &mut WiiU| {
            assert_eq!(hle(app, "OSGetMemBound", &[2, OUT, OUT + 4]), 0);
            let bound = pair(app);
            hle(app, "OSGetDataPhysAddrRange", &[OUT, OUT + 4]);
            let code = hle(app, "OSEffectiveToPhysical", &[CODE]);
            (bound, pair(app), code)
        };
        let before = ask(&mut app);
        assert_eq!(before.1, (DATA_HOST, 0x3f00_0000));
        hle(&mut app, "MEMAdjustExpHeap", &[DEFAULT_HEAP]);
        assert_eq!(ask(&mut app), before);
        hle(&mut app, "MEMDestroyExpHeap", &[DEFAULT_HEAP]);
        assert_eq!(ask(&mut app), before);
        // A heap at the same place, below the data.
        hle(&mut app, "MEMCreateExpHeapEx", &[DEFAULT_HEAP, 0x200, 0]);
        assert_eq!(ask(&mut app), before);
        let state = app.save_state().unwrap();
        app.load_state(&state).unwrap();
        assert_eq!(ask(&mut app), before);
        // Limits of another title.
        app.process.mem2.1 -= 0x1_0000;
        assert!(app.load_state(&state).is_err());
    }
    /// Aligned addresses behind MEM1 do not fit into 32 bits.
    #[test]
    fn large_alignments_at_the_end_of_the_address_space() {
        let mut app = sample();
        let heap = hle(&mut app, "MEMGetBaseHeapHandle", &[0]);
        for align in [0x1000_0000u32, 0x4000_0000, 0x8000_0000] {
            for align in [align, align.wrapping_neg()] {
                let args = [heap, align];
                let size = hle(&mut app, "MEMGetAllocatableSizeForExpHeapEx", &args);
                assert_eq!(size, 0, "{align:x}");
                let p = hle(&mut app, "MEMAllocFromExpHeapEx", &[heap, 16, align]);
                assert_eq!(p, 0, "{align:x}");
            }
            let args = [MEM1.0, 0x1000, 16, align, 0];
            assert_eq!(hle(&mut app, "MEMCreateUnitHeapEx", &args), 0);
        }
        let args = [heap, 0x0100_0000];
        let size = hle(&mut app, "MEMGetAllocatableSizeForExpHeapEx", &args);
        assert_eq!(size, MEM1.1);
        let p = hle(&mut app, "MEMAllocFromExpHeapEx", &[heap, 16, 4]);
        assert!(p == MEM1.0 && app.process.mem.fault.is_none());
        for size in [u32::MAX, u32::MAX - 2, 0x0c00_0000] {
            let args = [heap, p, size];
            assert_eq!(hle(&mut app, "MEMResizeForMBlockExpHeap", &args), 0);
        }
        assert_eq!(hle(&mut app, "MEMGetSizeForMBlockExpHeap", &[p]), 16);
    }
    #[test]
    fn the_settings_of_a_title_give_the_size_of_its_data() {
        let settings = |code: &str| {
            format!(
                "<max_size type=\"hexBinary\" length=\"4\">40000000</max_size>\n\
                 <max_codesize type=\"hexBinary\" length=\"4\">{code}</max_codesize>"
            )
        };
        assert_eq!(memory_end(&settings("02000000"), 0x0300_0000), 0x4e00_0000);
        assert_eq!(memory_end(&settings("0D600000"), 0x0300_0000), 0x42a0_0000);
        // More code than announced, little code and broken settings.
        assert_eq!(memory_end(&settings("02000000"), 0x0610_0000), 0x4bf0_0000);
        assert_eq!(memory_end(&settings("00800000"), 0), 0x4f00_0000);
        assert_eq!(memory_end("", 0x0500_0004), 0x4cf0_0000);
        assert_eq!(memory_end(&settings("FFFFFFFF"), 0), 0x1000_0000);
    }
}
