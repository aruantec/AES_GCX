use super::*;
use crate::wiiu::WiiU;
use crate::wiiu::tests::{hle, open, sample};

const P: u32 = 0x1100_0000;
const FAILED: u32 = u32::MAX;

/// Calls a function and runs the code of the application that it starts.
fn run(app: &mut WiiU, name: &str, args: &[u32]) -> u32 {
    let home = app.process.cpu.pc;
    hle(app, name, args);
    for _ in 0..10000 {
        if app.process.cpu.pc == home {
            return app.process.cpu.gpr[3];
        }
        app.step().unwrap();
    }
    panic!("{name} does not return");
}
fn text(app: &mut WiiU, p: u32, s: &str) {
    app.process.mem.put(p, s.as_bytes()).unwrap();
    app.process.mem.write(p + s.len() as u32, 1, 0);
}
fn words(app: &mut WiiU, p: u32, list: &[u32]) {
    for (i, v) in list.iter().enumerate() {
        app.process.mem.set(p + i as u32 * 4, *v);
    }
}
fn noise(n: usize) -> Vec<u8> {
    let mut x = 1u32;
    let mut step = || {
        x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
        x >> 24
    };
    // Runs of equal bytes and random ones.
    (0..n)
        .map(|i| {
            if i / 700 % 2 == 0 {
                step() as u8
            } else {
                (i / 97) as u8
            }
        })
        .collect()
}

#[test]
fn every_imported_name_is_known_and_survives_bad_arguments() {
    let mut app = sample();
    for name in include_str!("names.txt").lines() {
        for args in [[0; 8], [u32::MAX; 8], [0x0fff_fff0; 8], [P; 8]] {
            let s = &mut app.process;
            let (pc, sp) = (s.cpu.pc, s.cpu.gpr[1]);
            s.cpu.gpr[3..11].copy_from_slice(&args);
            s.cpu.lr = pc;
            let outcome = s.call(name, &app.content, &app.imports);
            if let Err(error) = outcome {
                assert!(!error.contains("unimplemented"), "{name}");
            }
            app = if name.starts_with("OS") || name.contains("PPC") {
                sample()
            } else {
                app.process.cpu.pc = pc;
                app.process.cpu.gpr[1] = sp;
                app.process.mem.fault = None;
                app
            };
        }
    }
}

/// GCX_WIIU_TITLES is a folder of titles. They are only read. Every function they import
/// has to be known, except for those of the graphics library, which are listed.
/// cargo test --release --lib wiiu::system::tests::titles -- --ignored --nocapture
#[test]
#[ignore = "set GCX_WIIU_TITLES to a folder of titles"]
fn titles_import_known_functions() {
    let folder = std::env::var_os("GCX_WIIU_TITLES").expect("GCX_WIIU_TITLES required");
    let mut users = BTreeMap::<(String, String), Vec<usize>>::new();
    let mut titles = Vec::new();
    for entry in std::fs::read_dir(folder).unwrap().flatten() {
        let app = match WiiU::open(&entry.path()) {
            Ok(app) => app,
            Err(error) => {
                println!("{}: {error}", entry.path().display());
                continue;
            }
        };
        for (module, name) in app.import_names() {
            let user = users.entry((module.to_owned(), name.to_owned()));
            user.or_default().push(titles.len());
        }
        titles.push(entry.file_name());
    }
    println!("{} titles, {} functions", titles.len(), users.len());
    let mut unknown = Vec::new();
    for ((module, name), users) in users {
        // Some calls only work with real arguments, which does not matter here.
        let mut app = sample();
        let s = &mut app.process;
        s.cpu.gpr[3..11].fill(0);
        s.cpu.lr = s.cpu.pc;
        if let Err(error) = s.call(&name, &app.content, &app.imports)
            && error.contains("implemented")
        {
            println!("{module}.{name}: {error}, in {} titles", users.len());
            if module != "gx2" {
                unknown.push(name);
            }
        }
    }
    assert!(titles.len() > 1 && unknown.is_empty(), "{unknown:?}");
}

#[test]
fn zlib_round_trip_in_small_parts_and_across_a_snapshot() {
    let mut app = sample();
    let data = noise(200_000);
    let (z, src, packed, out) = (P, 0x1200_0000, 0x1300_0000, 0x1400_0000);
    text(&mut app, P + 256, "1.2.5");
    app.process.mem.put(src, &data).unwrap();
    for bits in [15u32, -15i32 as u32, 31] {
        app.process.mem.fill(z, 56, 0).unwrap();
        let init = [z, 6, 8, bits, 8, 0, P + 256, 56];
        assert_eq!(hle(&mut app, "deflateInit2_", &init), 0);
        words(&mut app, z, &[src, 0]);
        words(&mut app, z + 12, &[packed, 0]);
        let mut fed = 0;
        loop {
            let m = &mut app.process.mem;
            if m.word(z + 4) == 0 && fed < data.len() as u32 {
                let n = 37_777.min(data.len() as u32 - fed);
                m.set(z + 4, n);
                fed += n;
            }
            m.set(z + 16, 5000);
            let flush = if fed == data.len() as u32 { 4 } else { 0 };
            match hle(&mut app, "deflate", &[z, flush]) {
                0 => {}
                1 => break,
                e => panic!("deflate {}", e as i32),
            }
        }
        assert_eq!(app.process.mem.word(z + 8), data.len() as u32);
        let size = app.process.mem.word(z + 20);
        assert!(size < data.len() as u32 * 3 / 4, "{size}");
        assert_eq!(hle(&mut app, "deflateEnd", &[z]), 0);

        app.process.mem.fill(z, 56, 0).unwrap();
        app.process.mem.fill(out, data.len(), 0).unwrap();
        assert_eq!(hle(&mut app, "inflateInit2_", &[z, bits, P + 256, 56]), 0);
        words(&mut app, z, &[packed, 0]);
        words(&mut app, z + 12, &[out, 0]);
        let mut turns = 0;
        loop {
            let m = &mut app.process.mem;
            let left = size - m.word(z + 8);
            let n = left.min(1 + turns * 13 % 3000);
            m.set(z + 4, n);
            m.set(z + 16, 1 + turns * 7 % 4000);
            if turns == 20 {
                let state = app.save_state().unwrap();
                hle(&mut app, "inflateEnd", &[z]);
                app.load_state(&state).unwrap();
            }
            turns += 1;
            match hle(&mut app, "inflate", &[z, 0]) as i32 {
                0 | -5 => {}
                1 => break,
                e => panic!("inflate {e} after {turns}"),
            }
        }
        assert!(app.process.mem.view(out, data.len()).unwrap() == data);
        assert_eq!(app.process.mem.word(z + 20), data.len() as u32);
        assert_eq!(hle(&mut app, "inflateEnd", &[z]), 0);
        assert_eq!(hle(&mut app, "inflate", &[z, 0]) as i32, -2);
    }
}
#[test]
fn zlib_agrees_with_another_implementation() {
    use std::io::{Read, Write};
    let mut app = sample();
    let data = noise(100_000);
    let (src, out) = (0x1200_0000, 0x1300_0000);
    for level in [0, 1, 9] {
        let mut coder = flate2::write::ZlibEncoder::new(vec![], flate2::Compression::new(level));
        coder.write_all(&data).unwrap();
        let packed = coder.finish().unwrap();
        app.process.mem.put(src, &packed).unwrap();
        app.process.mem.set(P, 200_000);
        let args = [out, P, src, packed.len() as u32];
        assert_eq!(hle(&mut app, "uncompress", &args), 0);
        assert_eq!(app.process.mem.word(P), data.len() as u32);
        assert!(app.process.mem.view(out, data.len()).unwrap() == data);
        // A damaged stream is an error.
        app.process.mem.set(P, 200_000);
        app.process.mem.write(src + 2, 1, 0x07);
        assert_eq!(hle(&mut app, "uncompress", &args) as i32, -3);
    }
    app.process.mem.put(src, &data).unwrap();
    app.process.mem.set(P, 200_000);
    assert_eq!(
        hle(&mut app, "compress", &[out, P, src, data.len() as u32]),
        0
    );
    let size = app.process.mem.word(P) as usize;
    let packed = app.process.mem.view(out, size).unwrap();
    let mut back = vec![];
    flate2::read::ZlibDecoder::new(packed)
        .read_to_end(&mut back)
        .unwrap();
    assert!(back == data);
    text(&mut app, P, "123456789");
    assert_eq!(hle(&mut app, "crc32", &[0, P, 9]), 0xcbf4_3926);
    assert_eq!(hle(&mut app, "adler32", &[1, P, 9]), 0x091e_01de);
}

#[test]
fn printf_formats_numbers_texts_and_floats() {
    let mut app = sample();
    let (out, format) = (P, P + 512);
    text(&mut app, P + 1024, "name");
    let print = |app: &mut WiiU, s: &str, args: &[u32]| {
        text(app, format, s);
        let mut all = vec![out, 256, format];
        all.extend(args);
        let len = hle(app, "__os_snprintf", &all);
        let result = app.process.mem.string(out).unwrap();
        assert_eq!(len as usize, result.len());
        result
    };
    let minus = -5i32 as u32;
    assert_eq!(
        print(&mut app, "%d|%5d|%-5d|%05d", &[7, 7, 7, minus]),
        "7|    7|7    |-0005"
    );
    assert_eq!(
        print(&mut app, "%x %#X %08x %u", &[0xab, 0xab, 0xab, minus]),
        "ab 0XAB 000000ab 4294967291"
    );
    assert_eq!(
        print(
            &mut app,
            "%s:%.2s:%6s:%c%%",
            &[P + 1024, P + 1024, P + 1024, 65]
        ),
        "name:na:  name:A%"
    );
    assert_eq!(
        print(&mut app, "%+d % d %o %p", &[3, 4, 8, 0x1000])
            .split(' ')
            .next(),
        Some("+3")
    );
    // A 64-bit value starts at an odd register: r6 is skipped.
    assert_eq!(print(&mut app, "%lld", &[0, 1, 0]), "4294967296");
    app.process.cpu.fpr[1] = [1.5f64.to_bits(); 2];
    app.process.cpu.fpr[2] = [(-0.125f64).to_bits(); 2];
    assert_eq!(print(&mut app, "%.2f %g %d", &[9]), "1.50 -0.125 9");
    app.process.cpu.fpr[1] = [1234.5f64.to_bits(); 2];
    assert_eq!(print(&mut app, "%.3e", &[]), "1.234e+03");
    // The text is cut, the result is its full length.
    text(&mut app, format, "123456");
    assert_eq!(hle(&mut app, "snprintf", &[out, 4, format]), 6);
    assert_eq!(app.process.mem.string(out).unwrap(), "123");
}

#[test]
fn block_and_unit_heaps_reuse_their_memory() {
    let mut app = sample();
    let (heap, lo, hi) = (P, P + 0x1000, P + 0x5000);
    let args = [heap, lo, hi, P + 0x200, 0x400, 0];
    assert_eq!(hle(&mut app, "MEMInitBlockHeap", &args), heap);
    let free = hle(&mut app, "MEMGetTotalFreeSizeForBlockHeap", &[heap]);
    assert_eq!(free, 0x4000);
    let a = hle(&mut app, "MEMAllocFromBlockHeapEx", &[heap, 0x100, 0x100]);
    let b = hle(
        &mut app,
        "MEMAllocFromBlockHeapEx",
        &[heap, 0x100, -0x100i32 as u32],
    );
    assert_eq!((a, b), (lo, hi - 0x100));
    let at = [heap, lo + 0x800, 0x100];
    assert_ne!(hle(&mut app, "MEMAllocFromBlockHeapAt", &at), 0);
    assert_eq!(hle(&mut app, "MEMAllocFromBlockHeapAt", &at), 0);
    for p in [a, b, lo + 0x800] {
        hle(&mut app, "MEMFreeToBlockHeap", &[heap, p]);
    }
    assert_eq!(
        hle(&mut app, "MEMGetTotalFreeSizeForBlockHeap", &[heap]),
        free
    );
    assert_eq!(
        hle(&mut app, "MEMAllocFromBlockHeapEx", &[heap, 0x4000, 4]),
        lo
    );

    let heap = P + 0x8000;
    assert_eq!(
        hle(&mut app, "MEMCreateUnitHeapEx", &[heap, 0x400, 100, 32, 0]),
        heap
    );
    let count = hle(&mut app, "MEMCountFreeBlockForUnitHeap", &[heap]);
    assert!(count >= 6);
    let list: Vec<_> = (0..count)
        .map(|_| hle(&mut app, "MEMAllocFromUnitHeap", &[heap]))
        .collect();
    assert!(list.iter().all(|p| *p != 0 && p % 32 == 0));
    assert_eq!(hle(&mut app, "MEMAllocFromUnitHeap", &[heap]), 0);
    hle(&mut app, "MEMFreeToUnitHeap", &[heap, list[2]]);
    assert_eq!(hle(&mut app, "MEMAllocFromUnitHeap", &[heap]), list[2]);
}
#[test]
fn allocators_and_lists_work_through_guest_memory() {
    let mut app = sample();
    let heap = P + 0x1000;
    assert_eq!(
        hle(&mut app, "MEMCreateExpHeapEx", &[heap, 0x4000, 0]),
        heap
    );
    hle(&mut app, "MEMInitAllocatorForExpHeap", &[P, heap, 64]);
    let p = run(&mut app, "MEMAllocFromAllocator", &[P, 100]);
    assert!(p > heap && p < heap + 0x4000 && p % 64 == 0);
    run(&mut app, "MEMFreeToAllocator", &[P, p]);
    assert_eq!(run(&mut app, "MEMAllocFromAllocator", &[P, 100]), p);

    let list = P + 0x100;
    let [x, y, z] = [P + 0x200, P + 0x220, P + 0x240];
    hle(&mut app, "MEMInitList", &[list, 8]);
    hle(&mut app, "MEMAppendListObject", &[list, x]);
    hle(&mut app, "MEMAppendListObject", &[list, z]);
    hle(&mut app, "MEMInsertListObject", &[list, z, y]);
    let nth = |app: &mut WiiU, n| hle(app, "MEMGetNthListObject", &[list, n]);
    assert_eq!([0, 1, 2, 3].map(|n| nth(&mut app, n)), [x, y, z, 0]);
    hle(&mut app, "MEMRemoveListObject", &[list, y]);
    assert_eq!(hle(&mut app, "MEMGetNextListObject", &[list, x]), z);
    assert_eq!(hle(&mut app, "MEMGetPrevListObject", &[list, 0]), z);
}

#[test]
fn locked_cache_is_allocated_per_block_and_copied_by_dma() {
    let mut app = sample();
    let size = hle(&mut app, "LCGetMaxSize", &[]);
    let a = hle(&mut app, "LCAlloc", &[33]);
    let b = hle(&mut app, "LCAlloc", &[64]);
    assert_eq!(b, a + 64);
    assert_eq!(hle(&mut app, "LCGetUnallocated", &[]), size - 128);
    assert_eq!(hle(&mut app, "LCAlloc", &[size]), 0);
    let data = noise(64);
    app.process.mem.put(P, &data).unwrap();
    hle(&mut app, "LCEnableDMA", &[]);
    hle(&mut app, "LCLoadDMABlocks", &[b, P, 2]);
    hle(&mut app, "LCStoreDMABlocks", &[P + 0x100, b, 2]);
    assert_eq!(app.process.mem.view(P + 0x100, 64).unwrap(), data);
    hle(&mut app, "LCDealloc", &[a]);
    hle(&mut app, "LCDealloc", &[b]);
    assert_eq!(hle(&mut app, "LCAlloc", &[size]), a);
}

#[test]
fn atomics_stopwatch_and_calendar() {
    let mut app = sample();
    app.process.mem.set_long(P, 0xffff_ffff);
    hle(&mut app, "OSAddAtomic64", &[P, 0, 0, 1]);
    assert_eq!(app.process.mem.long(P), 1 << 32);
    let swap = [P, 0, 1, 0, 5, 6];
    assert_eq!(hle(&mut app, "OSCompareAndSwapAtomic64", &swap), 1);
    assert_eq!(app.process.mem.long(P), 5 << 32 | 6);
    assert_eq!(hle(&mut app, "OSCompareAndSwapAtomic64", &swap), 0);

    text(&mut app, P + 0x100, "watch");
    hle(&mut app, "OSInitStopwatch", &[P, P + 0x100]);
    hle(&mut app, "OSStartStopwatch", &[P]);
    app.process.mem.cycles += 1000 * memory::TICK;
    hle(&mut app, "OSStopStopwatch", &[P]);
    app.process.mem.cycles += 1000 * memory::TICK;
    hle(&mut app, "OSCheckStopwatch", &[P]);
    let ticks = app.process.cpu.gpr[4];
    assert!((1000..1100).contains(&ticks), "{ticks}");

    // The two directions of a calendar time agree.
    let time = 0x0089_1234_5678_0000u64;
    let args = [(time >> 32) as u32, time as u32, P];
    hle(&mut app, "OSTicksToCalendarTime", &args);
    let high = hle(&mut app, "OSCalendarTimeToTicks", &[P]);
    let back = u64::from(high) << 32 | u64::from(app.process.cpu.gpr[4]);
    assert!(time.abs_diff(back) < 100, "{time:x} {back:x}");
}

#[test]
fn tasks_and_heap_visitors_call_the_application() {
    let mut app = sample();
    let (queue, list, code) = (P, P + 0x100, P + 0x2000);
    // Adds both arguments: add r3, r3, r4; blr
    words(&mut app, code, &[0x7c63_2214, 0x4e80_0020]);
    hle(&mut app, "MPInitTaskQ", &[queue, list, 4]);
    let task = |i: u32| P + 0x200 + i * 0x40;
    for i in 0..3 {
        assert_eq!(hle(&mut app, "MPInitTask", &[task(i), code, i, 10]), 1);
        assert_eq!(hle(&mut app, "MPEnqueTask", &[queue, task(i)]), 1);
    }
    assert_eq!(hle(&mut app, "MPStartTaskQ", &[queue]), 1);
    // A thread can be stopped inside of a task. One portion after the other runs.
    let home = app.process.cpu.pc;
    hle(&mut app, "MPRunTasksFromTaskQ", &[queue, 1]);
    app.step().unwrap();
    let state = app.save_state().unwrap();
    app.load_state(&state).unwrap();
    while app.process.cpu.pc != home {
        app.step().unwrap();
    }
    for i in 0..3 {
        assert_eq!(app.process.mem.word(task(i) + 0x18), 10 + i);
    }
    assert_eq!(hle(&mut app, "MPWaitTaskQ", &[queue, 16]), 1);

    // Counts blocks in memory at the context: lwz r6,0(r5); addi r6,r6,1; stw r6,0(r5); blr
    words(
        &mut app,
        code,
        &[0x80c5_0000, 0x38c6_0001, 0x90c5_0000, 0x4e80_0020],
    );
    let heap = P + 0x4000;
    hle(&mut app, "MEMCreateExpHeapEx", &[heap, 0x4000, 0]);
    for _ in 0..3 {
        hle(&mut app, "MEMAllocFromExpHeapEx", &[heap, 64, 4]);
    }
    app.process.mem.set(P, 0);
    run(&mut app, "MEMVisitAllocatedForExpHeap", &[heap, code, P]);
    assert_eq!(app.process.mem.word(P), 3);
}

#[test]
fn objects_of_the_offline_services_are_valid() {
    let mut app = sample();
    let ctor = "__ct__Q3_2nn4boss10TaskResultFQ2_2nn6Result";
    app.process.mem.set(P, 0xa020_0080);
    assert_eq!(hle(&mut app, ctor, &[P + 16, P]), P + 16);
    let good = "IsSuccess__Q3_2nn4boss10TaskResultCFv";
    assert_eq!(hle(&mut app, good, &[P + 16]), 0);
    let made = hle(&mut app, "__ct__Q3_2nn3olv19UploadPostDataParamFv", &[0]);
    assert!(Memory::range(made, 0x400) && made != 0);
    let other = hle(&mut app, "__ct__Q3_2nn3olv19UploadPostDataParamFv", &[0]);
    assert_ne!(made, other);
    hle(&mut app, "__dt__Q3_2nn3olv15UploadParamBaseFv", &[made, 1]);
    assert_eq!(
        hle(&mut app, "__ct__Q3_2nn4boss7TitleIDFUL", &[0, 0, 1, 2]),
        made
    );
    assert_eq!(app.process.mem.long(made), 1 << 32 | 2);

    text(&mut app, P, "task01");
    text(&mut app, P + 32, "task01");
    text(&mut app, P + 64, "task0");
    let equal = "__eq__Q3_2nn4boss6TaskIDCFPCc";
    assert_eq!(hle(&mut app, equal, &[P, P + 32]), 1);
    assert_eq!(hle(&mut app, equal, &[P, P + 64]), 0);

    // The tag reader never finds anything.
    let state = |app: &mut WiiU| hle(app, "GetNfpState__Q2_2nn3nfpFv", &[]);
    assert_ne!(hle(&mut app, "StartDetection__Q2_2nn3nfpFv", &[]), 0);
    hle(&mut app, "Initialize__Q2_2nn3nfpFv", &[]);
    assert_eq!(state(&mut app), 1);
    assert_eq!(hle(&mut app, "StartDetection__Q2_2nn3nfpFv", &[]), 0);
    assert_eq!(state(&mut app), 2);
}

#[test]
fn temporary_files_are_separate_from_saves() {
    let mut app = sample();
    text(&mut app, P, "a.bin");
    text(&mut app, P + 32, "w");
    text(&mut app, P + 64, "r");
    assert_eq!(
        hle(&mut app, "TEMPCreateAndInitTempDir", &[1 << 20, 0, P + 96]),
        0
    );
    let open = |app: &mut WiiU, mode| {
        let dir = app.process.mem.long(P + 96);
        let dir = [(dir >> 32) as u32, dir as u32];
        hle(
            app,
            "TEMPOpenFile",
            &[0, 0, dir[0], dir[1], P, mode, P + 128, 0],
        ) as i32
    };
    assert_eq!(open(&mut app, P + 64), -6);
    assert_eq!(open(&mut app, P + 32), 0);
    let handle = app.process.mem.word(P + 128);
    hle(&mut app, "FSCloseFile", &[0, 0, handle]);
    assert_eq!(open(&mut app, P + 64), 0);
    let save = [0, 0, 1, P, P + 64, P + 128];
    assert_eq!(hle(&mut app, "SAVEOpenFile", &save) as i32, -6);
    assert_eq!(hle(&mut app, "TEMPShutdownTempDir", &[0, 1]), 0);
    assert_eq!(open(&mut app, P + 64), -6);
}

#[test]
fn transfers_fail_without_a_network() {
    let mut app = sample();
    let easy = hle(&mut app, "curl_easy_init", &[]);
    assert_eq!(hle(&mut app, "curl_easy_setopt", &[easy, 10103, 77]), 0);
    assert_eq!(hle(&mut app, "curl_easy_perform", &[easy]), 6);
    let multi = hle(&mut app, "curl_multi_init", &[]);
    assert_eq!(hle(&mut app, "curl_multi_add_handle", &[multi, easy]), 0);
    assert_eq!(hle(&mut app, "curl_multi_perform", &[multi, P]), 0);
    assert_eq!(app.process.mem.word(P), 0);
    let message = hle(&mut app, "curl_multi_info_read", &[multi, P]);
    let found = [0, 4, 8].map(|i| app.process.mem.word(message + i));
    assert_eq!(found, [1, easy, 6]);
    assert_eq!(hle(&mut app, "curl_multi_info_read", &[multi, P]), 0);
    let private = 0x10_0000 + 21;
    assert_eq!(hle(&mut app, "curl_easy_getinfo", &[easy, private, P]), 0);
    assert_eq!(app.process.mem.word(P), 77);
    hle(&mut app, "curl_easy_cleanup", &[easy]);
    assert_eq!(hle(&mut app, "curl_easy_perform", &[easy]), 43);

    text(&mut app, P, "a b/c");
    let p = hle(&mut app, "curl_easy_escape", &[0, P, 0]);
    assert_eq!(app.process.mem.string(p).unwrap(), "a%20b%2Fc");
    let list = hle(&mut app, "curl_slist_append", &[0, P]);
    assert_eq!(hle(&mut app, "curl_slist_append", &[list, P]), list);
    assert_eq!(app.process.list(list).len(), 2);
    text(&mut app, P, "10.1.2.3");
    assert_eq!(hle(&mut app, "inet_pton", &[2, P, P + 32]), 1);
    assert_eq!(app.process.mem.word(P + 32), 0x0a01_0203);
    let p = hle(&mut app, "inet_ntoa", &[P + 32]);
    assert_eq!(app.process.mem.string(p).unwrap(), "10.1.2.3");
    assert_eq!(hle(&mut app, "connect", &[3, P, 16]), FAILED);
}

#[test]
fn remote_speaker_data_decodes_to_the_same_wave() {
    let mut app = sample();
    let wave: Vec<i16> = (0..400)
        .map(|i| ((i as f64 * 0.15).sin() * 9000.) as i16)
        .collect();
    let bytes: Vec<u8> = wave.iter().flat_map(|v| v.to_be_bytes()).collect();
    app.process.mem.put(P, &bytes).unwrap();
    let (info, out) = (P + 0x1000, P + 0x2000);
    // Two calls continue one stream.
    let first = [info, 0, P, 200, out];
    assert_eq!(hle(&mut app, "WENCGetEncodeData", &first), 100);
    hle(
        &mut app,
        "WENCGetEncodeData",
        &[info, 1, P + 400, 200, out + 100],
    );
    let mut coder = pads::Yamaha::default();
    let mut worst = 0;
    for (i, v) in wave.iter().enumerate() {
        let byte = app.process.mem.read(out + i as u32 / 2, 1) as u8;
        let v2 = coder.decode(if i % 2 == 0 { byte >> 4 } else { byte & 15 });
        if i > 40 {
            worst = worst.max((i32::from(*v) - i32::from(v2)).abs());
        }
    }
    assert!(worst < 1500, "{worst}");
}

#[test]
fn effects_replace_the_bus_and_stay_stable() {
    let mut app = sample();
    let (bus, info, effect) = (P, P + 0x20, P + 0x100);
    let channel = |i: u32| P + 0x1000 + i * 0x400;
    words(&mut app, bus, &[0, 1, 2, 3, 4, 5].map(channel));
    words(&mut app, info, &[6, 144]);
    for (kind, first) in [
        ("ReverbHiExp", 1427),
        ("ChorusExp", 500),
        ("MultiChDelay", 12000),
    ] {
        assert_eq!(hle(&mut app, &format!("AXFX{kind}Init"), &[effect]), 1);
        let mut peaks = vec![];
        let mut start = None;
        for frame in 0..1500 {
            // Loud noise for one second, then silence.
            let mut x = 5u32;
            for i in 0..6 * 144 {
                x = x.wrapping_mul(69069).wrapping_add(frame + 1);
                let v = if frame < 333 { (x as i32) >> 9 } else { 0 };
                app.process
                    .mem
                    .set(channel(i / 144) + i % 144 * 4, v as u32);
            }
            if frame == 100 {
                let state = app.save_state().unwrap();
                app.load_state(&state).unwrap();
            }
            hle(
                &mut app,
                &format!("AXFX{kind}Callback"),
                &[bus, effect, info],
            );
            let mut peak = 0;
            for i in 0..144 {
                let v = app.process.mem.word(channel(0) + i * 4) as i32;
                if v != 0 && start.is_none() {
                    start = Some(frame * 144 + i);
                }
                peak = peak.max(v.unsigned_abs());
            }
            peaks.push(peak);
        }
        let start = start.unwrap();
        assert!(start.abs_diff(first) < 100, "{kind} starts at {start}");
        assert!(peaks.iter().all(|p| *p < 1 << 26), "{kind}");
        assert!(*peaks.last().unwrap() < 1000, "{kind} {:?}", peaks.last());
        assert_eq!(hle(&mut app, &format!("AXFX{kind}Shutdown"), &[effect]), 1);
    }
    hle(&mut app, "AXFXGetHooks", &[P, P + 4]);
    let hooks = [P, P + 4].map(|p| app.process.mem.word(p));
    assert_eq!(hooks, [TRAPS + 40, TRAPS + 44]);
}

#[test]
fn effects_without_numbers_change_one_frame() {
    let mut app = sample();
    let (bus, numbers, effect) = (P, P + 0x20, P + 0x100);
    let channel = |i: u32| P + 0x1000 + i * 0x1000;
    words(&mut app, bus, &[0, 1, 2, 3].map(channel));
    // What an old register points to must not count.
    words(&mut app, numbers, &[6, 1000]);
    let samples = app.process.audio.rate() * 3 / 1000;
    for (kind, end, channels) in [
        ("ReverbHi", "", 3),
        ("ReverbHiExp", "", 3),
        ("ReverbHi", "Dpl2", 4),
    ] {
        assert_eq!(hle(&mut app, &format!("AXFX{kind}Init{end}"), &[effect]), 1);
        for third in [numbers, 0, 0xffff_fff0] {
            for i in 0..4 * 1024 {
                app.process.mem.set(channel(0) + i * 4, 77);
            }
            let name = format!("AXFX{kind}Callback{end}");
            hle(&mut app, &name, &[bus, effect, third]);
            for i in 0..4 {
                let mut word = |at: u32| app.process.mem.word(channel(i) + at * 4);
                assert_eq!(word(0) != 77, i < channels, "{kind} {i}");
                assert_eq!(word(samples - 1) != 77, i < channels, "{kind} {i}");
                assert!((samples..1024).all(|at| word(at) == 77), "{kind} {i}");
            }
        }
        hle(&mut app, &format!("AXFX{kind}Shutdown{end}"), &[effect]);
    }
}

#[test]
fn the_keyboard_is_canceled() {
    let mut app = sample();
    assert_eq!(hle(&mut app, "SwkbdIsDecideCancelButton", &[P]), 0);
    assert_eq!(hle(&mut app, "SwkbdAppearInputForm", &[P]), 1);
    assert_eq!(hle(&mut app, "SwkbdGetStateInputForm", &[]), 2);
    assert_eq!(hle(&mut app, "SwkbdIsDecideCancelButton", &[P]), 1);
    assert_eq!(hle(&mut app, "SwkbdIsDecideOkButton", &[P]), 0);
    hle(&mut app, "SwkbdDisappearInputForm", &[]);
    assert_eq!(hle(&mut app, "SwkbdIsDecideCancelButton", &[P]), 0);
}

#[test]
fn coroutines_switch_between_register_sets() {
    let mut app = sample();
    let (first, second) = (P, P + 0x200);
    let home = app.process.cpu.pc;
    hle(
        &mut app,
        "OSInitCoroutine",
        &[second, P + 0x2000, P + 0x4000],
    );
    app.process.cpu.gpr[20] = 111;
    let sp = app.process.cpu.gpr[1];
    hle(&mut app, "OSSwitchCoroutine", &[first, second]);
    assert_eq!(app.process.cpu.pc, P + 0x2000);
    assert_eq!(app.process.cpu.gpr[1], P + 0x4000);
    app.process.cpu.gpr[20] = 222;
    hle(&mut app, "OSSwitchCoroutine", &[second, first]);
    let cpu = &app.process.cpu;
    assert_eq!((cpu.pc, cpu.gpr[20], cpu.gpr[1]), (home, 111, sp));
}

/// Calls whose number is known have to do the same as by name.
#[test]
fn fast_and_named_calls_agree() {
    let calls: &[(&str, &[u32])] = &[
        ("OSInitMutex", &[P]),
        ("OSLockMutex", &[P]),
        ("OSLockMutex", &[P]),
        ("OSTryLockMutex", &[P]),
        ("OSUnlockMutex", &[P]),
        ("OSGetCurrentThread", &[]),
        ("OSGetCoreId", &[]),
        ("OSInitSpinLock", &[P + 0x100]),
        ("OSAcquireSpinLock", &[P + 0x100]),
        ("OSTryAcquireSpinLock", &[P + 0x100]),
        ("OSReleaseSpinLock", &[P + 0x100]),
        ("OSDisableInterrupts", &[]),
        ("OSRestoreInterrupts", &[1]),
        ("OSInitEvent", &[P + 0x200, 0, 1]),
        ("OSSignalEvent", &[P + 0x200]),
        ("OSWaitEvent", &[P + 0x200]),
        ("OSResetEvent", &[P + 0x200]),
        ("OSInitMessageQueue", &[P + 0x300, P + 0x400, 2]),
        ("OSSendMessage", &[P + 0x300, P, 0]),
        ("OSPeekMessage", &[P + 0x300, P + 0x500]),
        ("OSReceiveMessage", &[P + 0x300, P + 0x500, 0]),
        ("OSReceiveMessage", &[P + 0x300, P + 0x500, 0]),
        ("OSInitSemaphore", &[P + 0x600, 1]),
        ("OSSignalSemaphore", &[P + 0x600]),
        ("OSYieldThread", &[]),
        ("OSSetThreadSpecific", &[2, 77]),
        ("OSGetThreadSpecific", &[2]),
        ("memcpy", &[P + 0x700, P, 64]),
        ("memset", &[P + 0x700, 5, 16]),
        ("OSBlockMove", &[P + 0x704, P + 0x700, 32, 1]),
        ("DCZeroRange", &[P + 0x700, 32]),
        ("__ghs_mtx_lock", &[P + 0x800]),
        ("__ghs_mtx_unlock", &[P + 0x800]),
        ("OSMemoryBarrier", &[]),
        ("OSGetTime", &[]),
        ("OSGetTick", &[]),
        ("OSGetSystemTime", &[]),
        ("OSGetSystemTick", &[]),
        ("OSUninterruptibleSpinLock_Acquire", &[P + 0x100]),
        ("OSUninterruptibleSpinLock_Release", &[P + 0x100]),
        ("OSFastMutex_Lock", &[P]),
        ("OSFastMutex_Unlock", &[P]),
        // The end of the only thread is an error, so this one only has the request.
        ("OSSetThreadCancelState", &[0]),
        ("OSCancelThread", &[THREAD]),
        ("OSLockMutex", &[P]),
        ("OSUnlockMutex", &[P]),
        ("OSGetThreadSpecific", &[16]),
    ];
    let (mut fast, mut slow) = (sample(), sample());
    let mut resolved = 0;
    for (name, args) in calls {
        let expected = hle(&mut slow, name, args);
        let result = if let Some(call) = services::hot(name) {
            resolved += 1;
            let s = &mut fast.process;
            s.cpu.lr = s.cpu.pc;
            s.cpu.gpr[3..11].fill(0);
            s.cpu.gpr[3..3 + args.len()].copy_from_slice(args);
            s.hot_call(call).unwrap();
            s.cpu.gpr[3]
        } else {
            hle(&mut fast, name, args)
        };
        assert_eq!(result, expected, "{name}");
        assert_eq!(fast.process.cpu.pc, slow.process.cpu.pc, "{name}");
        assert_eq!(fast.process.mem.cycles, slow.process.mem.cycles, "{name}");
    }
    assert!(resolved > 25);
    let page = |app: &WiiU| app.process.mem.view(P, 0x1000).unwrap().to_vec();
    assert!(page(&fast) == page(&slow));
}

/// cargo test --release --lib wiiu::system::tests::speed -- --ignored --nocapture
#[test]
#[ignore]
fn speed_of_calls() {
    let mut app = sample();
    let calls: &[(&str, &[u32])] = &[
        ("OSGetCurrentThread", &[]),
        ("OSLockMutex", &[P]),
        ("OSGetTime", &[]),
        ("OSDisableInterrupts", &[]),
        ("OSGetThreadSpecific", &[2]),
        ("memcpy", &[P + 0x700, P, 64]),
        ("OSMemoryBarrier", &[]),
        ("OSResetEvent", &[P + 0x200]),
    ];
    const N: u32 = 500_000;
    for (name, args) in calls {
        let start = std::time::Instant::now();
        for _ in 0..N {
            hle(&mut app, name, args);
            app.process.mem.cycles = 0;
        }
        let slow = start.elapsed();
        let call = services::hot(name).unwrap();
        let start = std::time::Instant::now();
        for _ in 0..N {
            let s = &mut app.process;
            s.cpu.lr = s.cpu.pc;
            s.cpu.gpr[3..11].fill(0);
            s.cpu.gpr[3..3 + args.len()].copy_from_slice(args);
            s.hot_call(call).unwrap();
            s.mem.cycles = 0;
        }
        let fast = start.elapsed();
        let ns = |t: std::time::Duration| t.as_nanos() as f64 / f64::from(N);
        println!(
            "{name}: {:.1} ns by name, {:.1} ns resolved",
            ns(slow),
            ns(fast)
        );
    }
}

#[test]
fn the_application_can_create_its_base_heaps() {
    use crate::wiiu::rpx::tests::Program;
    // The entry spins. The other function: li r0,77; stw r0,0(r5); blr
    let code = [0x4800_0000, 0x3800_004d, 0x9005_0000, 0x4e80_0020];
    let mut p = Program::new(&code, &[0; 4]);
    let entry = p.symbol("", 0x0200_0004, 1);
    p.export("__preinit_user", entry, false);
    let mut app = open(p);
    assert_eq!(app.pc(), 0x0200_0004);
    for _ in 0..4 {
        app.step().unwrap();
    }
    assert_eq!(app.pc(), 0x0200_0000);
    let heaps = [0, 8, 1].map(|kind| hle(&mut app, "MEMGetBaseHeapHandle", &[kind]));
    assert_eq!(heaps, [0x0100_3100, 0x0100_3200, 77]);
}

/// A thread with its stack and `code` as its function.
fn thread(app: &mut WiiU, id: u32, code: &[u32], priority: u32, attributes: u32) {
    let entry = id + 0x700;
    words(app, entry, code);
    let args = [id, entry, 0, 0, id + 0x3000, 0x1000, priority, attributes];
    assert_eq!(hle(app, "OSCreateThread", &args), 1);
}

#[test]
fn a_canceled_thread_ends_with_its_next_lock() {
    let mut app = sample();
    let (mutex, first, second) = (P, P + 0x1000, P + 0x5000);
    hle(&mut app, "OSInitMutex", &[mutex]);
    for id in [first, second] {
        thread(&mut app, id, &[0x4800_0000], 10, 2);
    }
    // One asks for its own end, which is immediate, and leaves its lock behind.
    hle(&mut app, "OSResumeThread", &[first]);
    assert!(app.process.enter());
    hle(&mut app, "OSLockMutex", &[mutex]);
    hle(&mut app, "OSCancelThread", &[second]);
    hle(&mut app, "OSCancelThread", &[first]);
    assert_eq!(hle(&mut app, "OSIsThreadTerminated", &[first]), 1);
    assert_ne!(app.process.kernel.current(), first);
    assert!(app.process.enter());
    assert_eq!(app.process.kernel.current(), THREAD);
    app.process.mem.fill(mutex, 0x2c, 0).unwrap();
    hle(&mut app, "OSResumeThread", &[second]);
    assert!(app.process.enter());
    assert_eq!(app.process.kernel.current(), second);
    // A fast mutex does not test, and neither does a thread that forbids it.
    hle(&mut app, "OSFastMutex_Lock", &[P + 0x80]);
    hle(&mut app, "OSFastMutex_Unlock", &[P + 0x80]);
    hle(&mut app, "OSSetThreadCancelState", &[0]);
    hle(&mut app, "OSLockMutex", &[mutex]);
    assert_eq!(app.process.mem.word(mutex + 0x1c), second);
    hle(&mut app, "OSSetThreadCancelState", &[1]);
    hle(&mut app, "OSUnlockMutex", &[mutex]);
    assert_eq!(app.process.mem.word(mutex + 0x1c), 0);
    assert_eq!(hle(&mut app, "OSIsThreadTerminated", &[second]), 1);
    assert!(app.process.enter());
    let out = P + 0x40;
    assert_eq!(hle(&mut app, "OSJoinThread", &[second, out]), 1);
    assert_eq!(app.process.mem.word(out), u32::MAX);
    // Nobody waits for a detached thread.
    hle(&mut app, "OSDetachThread", &[second]);
    assert_eq!(hle(&mut app, "OSJoinThread", &[second, out]), 0);
}

#[test]
fn a_run_quantum_shares_the_core() {
    // The threads count in r31: addi r31,r31,1; b -4
    let code = [0x3bff_0001, 0x4bff_fffc];
    for quantum in [0, 1000] {
        let mut app = sample();
        let (first, second) = (P + 0x1000, P + 0x5000);
        for id in [first, second] {
            thread(&mut app, id, &code, 10, 2);
            hle(&mut app, "OSSetThreadRunQuantum", &[id, quantum]);
            hle(&mut app, "OSResumeThread", &[id]);
        }
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..200 {
            app.run_slice(100_000).unwrap();
            app.process.kernel.running(1).map(|id| seen.insert(id));
        }
        assert_eq!(seen.len(), if quantum == 0 { 1 } else { 2 }, "{quantum}");
    }
}

/// A loop with OSYieldThread runs thousands of times in a field, not tens of thousands.
#[test]
fn a_thread_that_yields_in_a_loop_costs_time() {
    let mut app = sample();
    let (before, pc) = (app.process.mem.cycles, app.pc());
    hle(&mut app, "OSYieldThread", &[]);
    let taken = app.process.mem.cycles - before;
    assert!((1000..5000).contains(&taken), "{taken}");
    assert_eq!((app.pc(), app.process.kernel.current()), (pc, THREAD));
}

/// A thread that never gives way shares its core with another one of its priority as soon
/// as something more important interrupts it.
#[test]
fn an_interrupted_thread_goes_behind_its_equals() {
    // addi r31,r31,1; b -4
    let code = [0x3bff_0001, 0x4bff_fffc];
    for interrupted in [false, true] {
        let mut app = sample();
        let ids = [P + 0x1000, P + 0x5000];
        for id in ids {
            thread(&mut app, id, &code, 10, 2);
            hle(&mut app, "OSResumeThread", &[id]);
        }
        app.run_slice(100_000).unwrap();
        let first = app.process.kernel.running(1).unwrap();
        if interrupted {
            // It ends at once: blr
            let third = P + 0x9000;
            thread(&mut app, third, &[0x4e80_0020], 5, 2);
            hle(&mut app, "OSResumeThread", &[third]);
        }
        app.run_slice(100_000).unwrap();
        let second = app.process.kernel.running(1).unwrap();
        assert!(ids.contains(&first) && ids.contains(&second));
        assert_eq!(first != second, interrupted);
    }
}

#[test]
fn thread_structures_have_their_documented_fields() {
    let mut app = sample();
    let id = P + 0x1000;
    thread(&mut app, id, &[0x4800_0000], 10, 4);
    hle(&mut app, "OSSetThreadSpecific", &[3, 55]);
    let m = &mut app.process.mem;
    assert_eq!(m.view(id, 8).unwrap(), b"OSContxt");
    assert_eq!((m.word(id + 0x5bc), m.word(id + 0x5c8)), (2, id + 0x3000));
    assert_eq!(m.word(THREAD + 0x57c + 3 * 4), 55);
    assert_eq!(hle(&mut app, "OSGetThreadSpecific", &[3]), 55);
    hle(&mut app, "OSResumeThread", &[id]);
    app.run_slice(20_000).unwrap();
    assert_eq!(app.process.mem.word(id + 0x1dc), 2);
    assert_eq!(app.process.mem.word(THREAD + 0x1dc), 1);
    hle(&mut app, "OSInitSemaphore", &[P, 1]);
    assert_eq!(app.process.mem.word(P), 0x7350_6852);
    let info = hle(&mut app, "OSGetSystemInfo", &[]);
    let list = [0x10, 0x14, 0x18, 0x1c].map(|i| app.process.mem.word(info + i));
    assert_eq!(list, [512 << 10, 2 << 20, 512 << 10, 5]);
    let heap = hle(&mut app, "MEMGetBaseHeapHandle", &[1]);
    assert_eq!(app.process.mem.word(heap), 0x4558_5048);
}

#[test]
fn small_calls_keep_to_their_description() {
    let mut app = sample();
    let p = hle(&mut app, "OSAllocFromSystem", &[100, 0x1000]);
    assert!(p != 0 && p & 0xfff == 0);
    // The blocks of the caller stay, the information about the caller is written.
    words(&mut app, P, &[100, 1, 2, 3, 0, 0, 0, 0]);
    assert_eq!(hle(&mut app, "SYSGetArguments", &[P, P + 0x40]), 0);
    assert_eq!(
        [0, 4, 8, 12].map(|i| app.process.mem.word(P + i)),
        [100, 1, 2, 3]
    );
    assert_eq!(app.process.mem.word(P + 0x40), 15);

    assert_eq!(hle(&mut app, "ProcUIIsRunning", &[]), 0);
    hle(&mut app, "ProcUIInit", &[0]);
    assert_eq!(hle(&mut app, "ProcUIIsRunning", &[]), 1);
    assert!(hle(&mut app, "ProcUICalcMemorySize", &[3]) >= 3 * 20);
    // The application does not leave the foreground, so no callback stores its argument:
    // stw r3,0(r3); blr
    let code = 0x0220_0000;
    words(&mut app, code, &[0x9063_0000, 0x4e80_0020]);
    hle(
        &mut app,
        "ProcUIRegisterCallbackCore",
        &[0, code, P + 0x80, 0, 2],
    );
    hle(&mut app, "ProcUIRegisterCallback", &[3, code, P + 0x84, 0]);
    assert_eq!(hle(&mut app, "ProcUIProcessMessages", &[1]), 0);
    for _ in 0..4 {
        app.run_slice(20_000).unwrap();
    }
    assert_eq!([0x80, 0x84].map(|i| app.process.mem.word(P + i)), [0; 2]);
    hle(&mut app, "ProcUIShutdown", &[]);
    assert_eq!(hle(&mut app, "ProcUIIsRunning", &[]), 0);
}

#[test]
fn the_local_account_answers_every_question() {
    let mut app = sample();
    let call = |app: &mut WiiU, name: &str, args: &[u32]| {
        hle(app, &name.replace("@", "__Q2_2nn3act"), args)
    };
    let date = [P, P + 2, P + 3];
    assert_eq!(call(&mut app, "GetBirthday@FPUsPUcT2", &date), 0);
    assert_eq!(app.process.mem.word(P), 2000 << 16 | 0x101);
    assert_eq!(call(&mut app, "GetDefaultAccount@Fv", &[]), 1);
    assert_eq!(call(&mut app, "IsCommittedEx@FUc", &[2]), 0);
    assert_eq!(call(&mut app, "GetMiiNameEx@FPwUc", &[P, 1]), 0);
    assert_eq!(app.process.mem.word(P), 0x0050_006c);
    assert_eq!(call(&mut app, "GetMiiNameEx@FPwUc", &[P, 5]) >> 31, 1);
    assert_eq!(call(&mut app, "GetUuidEx@FP7ACTUuidUcUi", &[P, 1, 0]), 0);
    assert_eq!(app.process.mem.view(P, 16).unwrap(), b"GCXU-OFFLINE-001");
    for (name, on) in [("Initialize", 1), ("Finalize", 0)] {
        hle(&mut app, &format!("{name}__Q2_2nn3ndmFv"), &[]);
        assert_eq!(hle(&mut app, "IsInitialized__Q2_2nn3ndmFv", &[]), on);
    }
    let load = "LoadConsoleAccount@FUc13ACTLoadOptionPCcb";
    assert_eq!(call(&mut app, load, &[1, 0, 0, 0]), 0);
}

#[test]
fn alarms_start_after_a_time_or_at_a_time_of_the_clock() {
    const SECOND: u64 = memory::SECOND;
    let long = |v: u64| [(v >> 32) as u32, v as u32];
    let mut app = sample();
    let date = 10 * 365 * 86_400;
    app.set_clock(date);
    let time = |app: &mut WiiU, name: &str| {
        let high = hle(app, name, &[]);
        u64::from(high) << 32 | u64::from(app.process.cpu.gpr[4])
    };
    let start = time(&mut app, "OSGetTime");
    assert_eq!(start / SECOND, date);
    let system = time(&mut app, "OSGetSystemTime");
    assert!(system < 1000);
    hle(&mut app, "OSCreateAlarm", &[P]);
    // The first time in ticks since the start of the process.
    let mut first = |start: u64, period: u64| {
        let ([a, b], [c, d]) = (long(start), long(period));
        hle(&mut app, "OSSetPeriodicAlarm", &[P, 0, a, b, c, d, 0]);
        app.process.mem.long(P + 0x18)
    };
    let after = first(3 * SECOND, SECOND);
    assert!((3 * SECOND..3 * SECOND + 1000).contains(&after), "{after}");
    let at = first((date + 5) * SECOND, SECOND);
    assert_eq!(at, 5 * SECOND);
    // The present time, which is over when the call comes.
    let next = first(date * SECOND, SECOND);
    assert_eq!(next, SECOND);
}

#[test]
fn samples_of_the_gamepad_follow_the_time() {
    let mut app = sample();
    let (list, error) = (P, P + 0x1000);
    let period = crate::wiiu::vpad::PERIOD;
    let read = |app: &mut WiiU, count| {
        let n = hle(app, "VPADRead", &[0, list, count, error]);
        (n, app.process.mem.word(error) as i32)
    };
    // The first sample, and then none without time in between.
    assert_eq!(read(&mut app, 16), (1, 0));
    assert_eq!(read(&mut app, 16), (0, -1));
    assert_eq!(hle(&mut app, "VPADRead", &[1, list, 1, error]), 0);
    assert_eq!(app.process.mem.word(error) as i32, -2);
    // Three samples of a field. All have the buttons of the newest one.
    app.process.mem.cycles += 2 * period;
    app.input(Pad::default(), None);
    assert_eq!(read(&mut app, 0), (0, -1));
    app.set_stick_clicks(true, false);
    app.process.mem.cycles += period;
    assert_eq!(read(&mut app, 16), (3, 0));
    let size = crate::wiiu::vpad::SIZE as u32;
    let state =
        |app: &mut WiiU, i: u32| [0, 4, 8].map(|at| app.process.mem.word(list + i * size + at));
    let click = 0x40000;
    assert_eq!(state(&mut app, 0), [click, click, 0]);
    assert_eq!(state(&mut app, 2), [click, click, 0]);
    // The state of the pad survives. One buffer takes the newest sample.
    app.process.mem.cycles += 2 * period;
    let saved = app.save_state().unwrap();
    app.load_state(&saved).unwrap();
    assert_eq!(read(&mut app, 1), (1, 0));
    assert_eq!(state(&mut app, 0), [click, 0, 0]);
    app.set_stick_clicks(false, true);
    app.process.mem.cycles += period;
    assert_eq!(read(&mut app, 16), (1, 0));
    assert_eq!(state(&mut app, 0), [click / 2, click / 2, click]);
}

#[test]
fn settings_of_the_controllers_can_be_read_back() {
    let mut app = sample();
    let float = |app: &mut WiiU, p| f32::from_bits(app.process.mem.word(p));
    hle(
        &mut app,
        "VPADGetCrossStickEmulationParamsL",
        &[0, P, P + 4, P + 8],
    );
    assert_eq!([0, 4, 8].map(|i| float(&mut app, P + i)), [0., 67.5, 0.5]);
    for (i, v) in [10f64, 45., 0.25].into_iter().enumerate() {
        app.process.cpu.fpr[1 + i][0] = v.to_bits();
    }
    hle(&mut app, "VPADSetCrossStickEmulationParamsL", &[0]);
    hle(
        &mut app,
        "VPADGetCrossStickEmulationParamsL",
        &[0, P, P + 4, P + 8],
    );
    assert_eq!([0, 4, 8].map(|i| float(&mut app, P + i)), [10., 45., 0.25]);
    assert_eq!(app.process.gamepad.crosses[0], [10., 45., 0.25]);
    hle(&mut app, "VPADInitCrossStickEmulationParamsL", &[0]);
    assert_eq!(app.process.gamepad.crosses[0], [0., 67.5, 0.5]);
    // A correction that is off gives -1, else its parameter.
    let correction = |app: &mut WiiU, name| {
        hle(app, name, &[0]);
        f64::from_bits(app.process.cpu.fpr[1][0]) as f32
    };
    assert_eq!(correction(&mut app, "VPADIsStartedGyroMagRevise"), -1.);
    assert_eq!(correction(&mut app, "KPADIsEnableMplsDpdRevise"), 0.05);
    hle(&mut app, "KPADDisableMplsDpdRevise", &[0]);
    assert_eq!(correction(&mut app, "KPADIsEnableMplsDpdRevise"), -1.);
    assert_eq!(hle(&mut app, "KPADRead", &[0, P, 1]), 0);
}

#[test]
fn touch_positions_can_be_calibrated() {
    let mut app = sample();
    let touch = |app: &mut WiiU, x: u32, y: u32| {
        words(app, P, &[x << 16 | y, 1 << 16]);
        hle(app, "VPADGetTPCalibratedPoint", &[0, P + 16, P]);
        let word = app.process.mem.word(P + 16);
        [word >> 16, word & 0xffff]
    };
    assert_eq!(touch(&mut app, 4095, 4095), [1279, 719]);
    // The points (100, 200) and (1100, 1200) of the sensor are (0, 0) and (500, 250).
    app.process.mem.set(app.process.cpu.gpr[1] + 8, 250);
    let points = [P + 32, 100, 200, 0, 0, 1100, 1200, 500];
    assert_eq!(hle(&mut app, "VPADCalcTPCalibrationParam", &points), 1);
    hle(&mut app, "VPADSetTPCalibrationParam", &[0, P + 32]);
    assert_eq!(touch(&mut app, 600, 700), [250, 125]);
    hle(&mut app, "VPADGetTPCalibrationParam", &[0, P + 48]);
    for i in 0..3 {
        let words = [32, 48].map(|at| app.process.mem.word(P + at + i * 4));
        assert_eq!(words[0], words[1]);
    }
    hle(&mut app, "VPADResetTPToDefault", &[0]);
    assert_eq!(touch(&mut app, 0, 4095), [0, 719]);
}

#[test]
fn a_callback_runs_for_each_sample_of_the_gamepad() {
    let mut app = sample();
    let code_at = 0x1500_0000;
    let counter = code_at + 0x800;
    // Adds one to a word.
    let code = [
        0x3d20_0000 | counter >> 16,
        0x8149_0000 | counter & 0xffff,
        0x394a_0001,
        0x9149_0000 | counter & 0xffff,
        0x4e80_0020,
    ];
    words(&mut app, code_at, &code);
    let set = |app: &mut WiiU, f| hle(app, "VPADSetSamplingCallback", &[0, f]);
    assert_eq!(set(&mut app, code_at), 0);
    let end = app.process.mem.cycles + 10 * crate::wiiu::vpad::PERIOD;
    while app.process.mem.cycles < end {
        app.run_slice(100_000).unwrap();
    }
    let count = app.process.mem.word(counter);
    assert!((9..=11).contains(&count), "{count}");
    assert_eq!(set(&mut app, 0), code_at);
    let end = app.process.mem.cycles + 3 * crate::wiiu::vpad::PERIOD;
    while app.process.mem.cycles < end {
        app.run_slice(100_000).unwrap();
    }
    assert_eq!(app.process.mem.word(counter), count);
}

#[test]
fn several_callbacks_run_in_order_and_keep_the_result() {
    let mut app = sample();
    let code_at = 0x1500_0000;
    let word = code_at + 0x800;
    // Appends the argument as a digit and leaves other numbers in the result.
    let code = [
        0x3d20_0000 | word >> 16,
        0x8149_0000 | word & 0xffff,
        0x554a_2036,
        0x7d4a_1a14,
        0x9149_0000 | word & 0xffff,
        0x3860_0063,
        0x4e80_0020,
    ];
    words(&mut app, code_at, &code);
    let home = app.process.cpu.pc;
    app.process.cpu.lr = home;
    app.process
        .call_all(&[(code_at, 3), (code_at, 2), (code_at, 1)], 7);
    for _ in 0..100 {
        if app.process.cpu.pc == home {
            break;
        }
        app.step().unwrap();
    }
    assert_eq!(app.process.cpu.pc, home);
    assert_eq!(app.process.mem.word(word), 0x123);
    assert_eq!(app.process.cpu.gpr[3], 7);
}

#[test]
fn clicks_of_the_sticks_belong_to_the_host() {
    let mut app = sample();
    app.set_stick_clicks(true, false);
    let state = app.save_state().unwrap();
    app.set_stick_clicks(false, true);
    app.load_state(&state).unwrap();
    app.process.mem.cycles += 2 * crate::wiiu::vpad::PERIOD;
    assert_eq!(hle(&mut app, "VPADRead", &[0, P, 1, 0]), 1);
    assert_eq!(app.process.mem.word(P), 0x20000);
    // Without a change, the state stays the same.
    let state = app.save_state().unwrap();
    app.load_state(&state).unwrap();
    assert!(app.save_state().unwrap() == state);
}

#[test]
fn effects_follow_the_rate_of_the_mixer() {
    let mut app = sample();
    let (effect, bus, info, data) = (P, P + 0x100, P + 0x200, P + 0x1000);
    hle(&mut app, "AXFXMultiChDelayInit", &[effect]);
    // 32 kHz, chosen after the effect was made. The echo comes after 250 ms.
    hle(&mut app, "AXInit", &[]);
    words(&mut app, bus, &[data]);
    words(&mut app, info, &[1, 96]);
    let mut echo = None;
    for frame in 0..100 {
        app.process.mem.fill(data, 96 * 4, 0).unwrap();
        if frame == 0 {
            app.process.mem.set(data, 10000);
        }
        hle(&mut app, "AXFXMultiChDelayCallback", &[bus, effect, info]);
        let heard = (0..96).find(|i| app.process.mem.word(data + i * 4) != 0);
        echo = echo.or(heard.map(|i| frame * 96 + i));
    }
    assert_eq!(echo, Some(8000));
}

#[test]
fn the_controller_library_is_ready_as_a_truth_value() {
    // Applications wait in a loop until the answer is exactly TRUE.
    let mut app = sample();
    // An application takes no memory as an error.
    assert_ne!(hle(&mut app, "KPADGetMplsWorkSize", &[]), 0);
    hle(&mut app, "KPADInitEx", &[P, 0x40]);
    assert_eq!(hle(&mut app, "WPADGetStatus", &[]), 1);
}
