use super::*;

#[test]
fn reading_invalid_diagnostic_text_does_not_change_guest_fault() {
    let m = Memory::new();
    assert!(m.string(u32::MAX).is_err());
    assert_eq!(m.fault, None);
}
/// A small application needs little host memory.
#[test]
fn memory_of_the_host_grows_with_the_application() {
    let mut app = sample();
    app.run_slice(1_000_000).unwrap();
    let blocks = app.process.mem.blocks();
    assert!(blocks < 12, "{blocks} MiB");
    let state = app.save_state().unwrap();
    app.load_state(&state).unwrap();
    assert!(app.process.mem.blocks() <= blocks);
}
/// A state brings all memory of a large application back, however little it uses.
#[test]
fn states_keep_the_memory_of_large_applications() {
    let mut app = sample();
    let state = app.save_state().unwrap();
    app.load_state(&state).unwrap();
    assert!(!app.process.mem.whole());
    assert!(app.process.mem.complete());
    app.load_state(&state).unwrap();
    assert!(app.process.mem.whole());
}
/// Calls that report an invalid address to the application must not hide that the host
/// has no memory left.
#[test]
fn a_host_without_memory_stops_the_application() {
    let mut app = sample();
    app.run_slice(1000).unwrap();
    app.process.mem.starve();
    let args = [memory::MEM1.0, memory::MEM1.0 + 4];
    assert_eq!(hle(&mut app, "OSGetForegroundBucket", &args), 0);
    let error = app.run_slice(1000).unwrap_err();
    assert!(error.contains("host memory"), "{error}");
}
/// The register with the number of the core, read by a thread that every core executes.
#[test]
fn a_thread_reads_the_number_of_its_core() {
    let mut app = sample();
    let (code, thread) = (0x0220_0000, 0x1300_0000);
    let out = thread + 0x8000;
    // mfspr r3,1007; stw r3,0(r30); addi r30,r30,4
    for (i, w) in [0x7c6f_faa6, 0x907e_0000, 0x3bde_0004]
        .into_iter()
        .enumerate()
    {
        app.process.mem.set(code + i as u32 * 4, w);
    }
    let args = [thread, code, 0, 0, thread + 0x8000, 0x4000, 10, 1];
    hle(&mut app, "OSCreateThread", &args);
    hle(&mut app, "OSResumeThread", &[thread]);
    for core in [0, 2, 1, 0] {
        hle(&mut app, "OSSetThreadAffinity", &[thread, 1 << core]);
        until(&mut app, thread);
        assert_eq!(app.process.kernel.core(), core);
        app.process.cpu.pc = code;
        if core == 0 && app.process.cpu.gpr[30] == 0 {
            app.process.cpu.gpr[30] = out;
        }
        for _ in 0..3 {
            app.step().unwrap();
        }
        assert_eq!(app.process.cpu.gpr[3], core);
        if core != 1 {
            // Another thread changes the cores of this one.
            until(&mut app, THREAD);
        }
    }
    let seen = [0, 4, 8, 12].map(|i| app.process.mem.word(out + i));
    assert_eq!(seen, [0, 2, 1, 0]);
}
#[test]
fn translated_code_reads_the_number_of_its_core() {
    let results = [false, true].map(|native| {
        let mut app = sample();
        app.set_dynarec(native);
        let code = 0x0220_0000;
        // mfspr r5,1007; stw r5,0(r4); lwz r6,4(r4); addi r6,r6,1; stw r6,4(r4); again
        let list = [
            0x7caf_faa6,
            0x90a4_0000,
            0x80c4_0004,
            0x38c6_0001,
            0x90c4_0004,
            0x4bff_ffec,
        ];
        for (i, w) in list.into_iter().enumerate() {
            app.process.mem.set(code + i as u32 * 4, w);
        }
        let threads = [0u32, 2].map(|core| {
            let thread = 0x1300_0000 + core * 0x1_0000;
            let out = thread + 0x8000;
            app.process.mem.set(out, 99);
            let args = [thread, code, 0, out, out, 0x4000, 10, 1 << core];
            hle(&mut app, "OSCreateThread", &args);
            hle(&mut app, "OSResumeThread", &[thread]);
            out
        });
        app.run_slice(300_000).unwrap();
        let m = &mut app.process.mem;
        assert_eq!(threads.map(|out| m.word(out)), [0, 2]);
        assert!(threads.iter().all(|out| m.word(out + 4) > 10_000));
        app.digest()
    });
    assert_eq!(results[0], results[1]);
}
#[test]
fn offline_services_and_dynamic_error_viewer() {
    let mut app = sample();
    let buf = 0x11000000;
    let id = "GetTransferableIdEx__Q2_2nn3actFPULUiUc";
    assert_eq!(hle(&mut app, id, &[buf, 12, 1]), 0);
    assert_eq!(app.process.mem.word(buf), 12);
    assert_eq!(app.process.mem.word(buf + 4), 1);
    assert_eq!(hle(&mut app, id, &[buf, 99, 2]), u32::MAX);
    assert_eq!(app.process.mem.word(buf), 12);
    assert_eq!(hle(&mut app, "Connect__Q2_2nn2acFv", &[]), 0xa0000000);
    app.process.mem.put(buf, b"erreula.rpl\0").unwrap();
    assert_eq!(hle(&mut app, "OSDynLoad_Acquire", &[buf, buf + 96]), 0);
    let handle = app.process.mem.word(buf + 96);
    app.process
        .mem
        .put(buf, b"ErrEulaGetStateErrorViewer__3RplFv\0")
        .unwrap();
    assert_eq!(
        hle(
            &mut app,
            "OSDynLoad_FindExport",
            &[handle, 0, buf, buf + 100]
        ),
        0
    );
    let pc = app.pc();
    app.process.cpu.pc = app.process.mem.word(buf + 100);
    app.process.cpu.lr = pc;
    app.step().unwrap();
    assert_eq!(app.pc(), pc);
    assert_eq!(app.process.cpu.gpr[3], 0);
}
#[test]
fn offline_account_does_not_reuse_output_of_another_call() {
    let mut app = sample();
    let p = 0x11000000;
    app.process.mem.set(p, 0xdeadbeef);
    assert_eq!(
        hle(&mut app, "GetPrincipalIdEx__Q2_2nn3actFPUiUc", &[p, 1]),
        0
    );
    assert_eq!(app.process.mem.word(p), 0);
    assert_eq!(
        hle(&mut app, "GetPrincipalIdEx__Q2_2nn3actFPUiUc", &[p, 2]),
        u32::MAX
    );
}
#[test]
fn content_directory_is_read_only_and_resumes_in_order() {
    let mut app = sample();
    let dir = std::env::temp_dir().join(format!("gcxu-content-{}", std::process::id()));
    let root = dir.clone();
    std::fs::create_dir_all(dir.join("code")).unwrap();
    let dir = dir.join("content");
    std::fs::create_dir(&dir).unwrap();
    app.content = content::Title::open(&root, &[]).unwrap();
    for name in ["b.bin", "a.bin"] {
        std::fs::write(dir.join(name), b"data").unwrap()
    }
    let p = 0x13000000;
    app.process.mem.put(p, b"/vol/content\0").unwrap();
    assert_eq!(hle(&mut app, "FSOpenDir", &[0, 0, p, p + 32]), 0);
    let handle = app.process.mem.word(p + 32);
    let out = p + 1024;
    assert_eq!(hle(&mut app, "FSReadDir", &[0, 0, handle, out]), 0);
    assert_eq!(app.process.mem.string(out + 0x64).unwrap(), "a.bin");
    let state = app.save_state().unwrap();
    for _ in 0..2 {
        app.load_state(&state).unwrap();
        assert_eq!(hle(&mut app, "FSReadDir", &[0, 0, handle, out]), 0);
        assert_eq!(app.process.mem.string(out + 0x64).unwrap(), "b.bin");
        assert_eq!(
            hle(&mut app, "FSReadDir", &[0, 0, handle, out]),
            (-2i32) as u32
        );
    }
    app.process.mem.put(p, b"/vol/content/a.bin\0").unwrap();
    app.process.mem.put(p + 64, b"w\0").unwrap();
    assert_ne!(hle(&mut app, "FSOpenFile", &[0, 0, p, p + 64, p + 32]), 0);
    app.process.mem.put(p + 64, b"r\0").unwrap();
    app.process.mem.put(p, b"../\0").unwrap();
    assert_ne!(hle(&mut app, "FSOpenDir", &[0, 0, p, p + 32]), 0);
    for name in ["b.bin", "a.bin"] {
        assert_eq!(std::fs::read(dir.join(name)).unwrap(), b"data");
        std::fs::remove_file(dir.join(name)).unwrap()
    }
    std::fs::remove_dir_all(root).unwrap();
}
#[test]
fn profile_and_title_paths_stay_local() {
    let mut app = sample();
    let p = 0x11000000;
    let name = "GetMiiEx__Q2_2nn3actFP12FFLStoreDataUc";
    assert_eq!(hle(&mut app, name, &[p, 1]), 0);
    assert_eq!(app.process.mem.word(p), 0x03010040);
    assert_eq!(app.process.mem.word(p + 26), 0x50006c00);
    assert_ne!(hle(&mut app, name, &[p, 2]), 0);
    app.process.title = 0x0005000012345678;
    let name = "SAVEGetSharedDataTitlePath";
    app.process.mem.put(p, b"sample.bin\0").unwrap();
    assert_eq!(
        hle(&mut app, name, &[0x50000, 0x12345678, p, p + 512, 256]),
        0
    );
    assert_eq!(
        app.process.mem.string(p + 512).unwrap(),
        "/vol/content/sample.bin"
    );
    assert_eq!(
        hle(&mut app, name, &[0x50000, 0x12345679, p, p + 512, 256]),
        (-6i32) as u32
    );
}
#[test]
fn save_volume_is_separate_per_slot_and_follows_snapshots() {
    let mut app = sample();
    let p = 0x11000000;
    let m = &mut app.process.mem;
    m.put(p, b"check.bin\0").unwrap();
    m.put(p + 32, b"wb\0").unwrap();
    m.put(p + 64, b"rb\0").unwrap();
    m.put(p + 256, b"payload").unwrap();
    assert_eq!(
        hle(&mut app, "SAVEOpenFile", &[0, 0, 1, p, p + 32, p + 100]),
        0
    );
    let fd = app.process.mem.word(p + 100);
    assert_eq!(hle(&mut app, "FSWriteFile", &[0, 0, p + 256, 1, 7, fd]), 7);
    assert_eq!(hle(&mut app, "FSCloseFile", &[0, 0, fd]), 0);
    let state = app.save_state().unwrap();
    assert_eq!(hle(&mut app, "SAVERemove", &[0, 0, 1, p]), 0);
    assert_ne!(
        hle(&mut app, "SAVEOpenFile", &[0, 0, 1, p, p + 64, p + 100]),
        0
    );
    app.load_state(&state).unwrap();
    assert_ne!(
        hle(&mut app, "SAVEOpenFile", &[0, 0, 2, p, p + 64, p + 100]),
        0
    );
    assert_eq!(
        hle(&mut app, "SAVEOpenFile", &[0, 0, 1, p, p + 64, p + 100]),
        0
    );
    let fd = app.process.mem.word(p + 100);
    assert_ne!(hle(&mut app, "FSWriteFile", &[0, 0, p + 256, 1, 7, fd]), 7);
    assert_eq!(hle(&mut app, "FSReadFile", &[0, 0, p + 512, 1, 32, fd]), 7);
    assert_eq!(app.process.mem.string(p + 512).unwrap(), "payload");
}
#[test]
fn ppc_string_transfers_cross_register_and_page_boundaries() {
    let mut m = Memory::new();
    let mut cpu = Cpu::new();
    let p = 0x1001fffe;
    cpu.gpr[3] = p;
    m.put(p, &[1, 2, 3, 4, 5, 6]).unwrap();
    let op = |x: u32, b: u32| (31u32 << 26) | (31 << 21) | (3 << 16) | (b << 11) | (x << 1);
    assert!(cpu.execute(op(597, 6), &mut m));
    assert_eq!(cpu.gpr[31], 0x01020304);
    assert_eq!(cpu.gpr[0], 0x05060000);
    cpu.xer = 6;
    cpu.gpr[4] = 64;
    assert!(cpu.execute(op(661, 4), &mut m));
    assert_eq!(m.word(p + 64), 0x01020304);
    assert_eq!(m.word(p + 68), 0x05060000);
    cpu.gpr[31] = 0;
    assert!(cpu.execute(op(533, 4), &mut m));
    assert_eq!(cpu.gpr[31], 0x01020304);
    cpu.gpr[3] += 128;
    cpu.gpr[6] = 0xaabbccdd;
    assert!(cpu.execute(op(725, 0), &mut m));
    assert_eq!(m.word(p + 156), 0xaabbccdd);
}
#[test]
fn region_masks_and_system_profile_agree() {
    let mut app = sample();
    let out = 0x11000000;
    for (xml, id) in [
        ("<region>1</region>", 0),
        ("<region type=\"hexBinary\">00000002</region>", 1),
        ("<region>4</region>", 2),
        ("", 2),
    ] {
        let region = config::region(xml);
        assert_eq!(region, id);
        app.process.region = region;
        hle(&mut app, "MCP_GetSysProdSettings", &[1, out]);
        assert_eq!(app.process.mem.word(out), 1 << id);
        assert_eq!(app.process.mem.word(out + 8), 1 << id);
        assert_eq!(
            app.process.mem.string(out + 16).unwrap(),
            if id == 2 { "PAL" } else { "NTSC" }
        );
    }
}
#[test]
fn two_cores_leave_rendezvous_once() {
    let mut app = sample();
    let ptr = 0x13000000;
    let thread = ptr + 0x100;
    hle(&mut app, "OSInitRendezvous", &[ptr]);
    hle(
        &mut app,
        "OSCreateThread",
        &[thread, 0x2200000, 0, 0, ptr + 0x8000, 4096, 16, 4],
    );
    hle(&mut app, "OSResumeThread", &[thread]);
    until(&mut app, thread);
    assert_eq!(hle(&mut app, "OSGetCoreId", &[]), 2);
    hle(&mut app, "OSWaitRendezvous", &[ptr, 6]);
    until(&mut app, THREAD);
    assert_eq!(hle(&mut app, "OSGetCoreId", &[]), 1);
    assert_eq!(hle(&mut app, "OSWaitRendezvous", &[ptr, 6]), 1);
    until(&mut app, thread);
    assert_eq!(app.pc(), 0x2200000);
    assert_eq!(app.process.cpu.gpr[3], 1);
    assert_eq!(app.process.mem.word(ptr + 8), 0);
}
#[test]
fn new_threads_load_quantized_integers() {
    let mut app = sample();
    let (thread, data, out) = (0x1300_0100, 0x1300_1000, 0x1300_1100);
    let code = 0x220_0000;
    app.process.mem.put(data, &[0xff, 0xfe, 3, 4]).unwrap();
    // psq_l f1,0(r3),qr2..5 and psq_st f1,8*i(r4),qr0
    for i in 0..4 {
        app.process
            .mem
            .set(code + 8 * i, 0xe023_0000 | (i + 2) << 12);
        app.process.mem.set(code + 8 * i + 4, 0xf024_0000 | 8 * i);
    }
    hle(
        &mut app,
        "OSCreateThread",
        &[thread, code, data, out, 0x1300_9000, 4096, 16, 4],
    );
    hle(&mut app, "OSResumeThread", &[thread]);
    until(&mut app, thread);
    for _ in 0..8 {
        app.step().unwrap();
    }
    let read = |i: u32| {
        f32::from_bits(
            app.process
                .mem
                .view(out + 4 * i, 4)
                .map(|b| u32::from_be_bytes(b.try_into().unwrap()))
                .unwrap(),
        )
    };
    let found: [f32; 8] = std::array::from_fn(|i| read(i as u32));
    assert_eq!(found, [255., 254., 65534., 772., -1., -2., -2., 772.]);
}
#[test]
fn invalid_format_has_no_storage() {
    let mut app = sample();
    let addr = 0x11000000;
    for (offset, value) in [
        (0, 1),
        (4, 16),
        (8, 16),
        (0x20, 256),
        (0x24, 0x12000000),
        (0x28, 128),
        (0x3c, 16),
    ] {
        app.process.mem.set(addr + offset, value)
    }
    hle(&mut app, "GX2CalcSurfaceSizeAndAlignment", &[addr]);
    for offset in [0x20, 0x28, 0x38, 0x3c] {
        assert_eq!(app.process.mem.word(addr + offset), 0)
    }
    assert_eq!(app.process.mem.word(addr + 0x24), 0x12000000);
}
#[test]
fn the_application_ends_with_its_first_function() {
    use super::rpx::tests::Program;
    // li r3,-7; blr
    let mut app = open(Program::new(&[0x3860_fff9, 0x4e80_0020], &[0; 4]));
    let end = (0..10).find_map(|_| app.run_slice(1000).err());
    assert_eq!(end.unwrap(), "The application has ended with -7");
}
#[test]
fn the_start_is_no_change_to_the_foreground() {
    let mut app = sample();
    let pc = app.pc();
    hle(&mut app, "ProcUIInit", &[0]);
    hle(&mut app, "ProcUIRegisterCallback", &[0, 0x2200000, 7, 0]);
    for _ in 0..2 {
        assert_eq!(hle(&mut app, "ProcUIProcessMessages", &[1]), 0);
        assert_eq!(app.pc(), pc);
    }
    hle(
        &mut app,
        "GX2SetTVBuffer",
        &[0x4d000000, 0x708000, 3, 0x41a, 2],
    );
    assert_eq!(hle(&mut app, "ProcUIProcessMessages", &[1]), 0);
    assert_eq!(app.pc(), pc);
}
/// A time stamp of the application calls the function of its end of the pipe, also from
/// a display list, and only if the application asks for it.
#[test]
fn a_time_stamp_raises_an_event() {
    let mut app = sample();
    let (stamp, list, f) = (0x1300_0000, 0x1300_0100, 0x0220_0000);
    let system = 0x0104_0800;
    let called = |app: &mut WiiU| {
        until(app, system);
        let cpu = &app.process.cpu;
        assert_eq!((cpu.pc, cpu.gpr[3], cpu.gpr[4]), (f, 1, stamp));
        app.process.cpu.pc = app.process.cpu.lr;
        app.step().unwrap();
        until(app, THREAD);
    };
    let waits = |app: &WiiU| app.process.kernel.called(1);
    hle(&mut app, "GX2SetEventCallback", &[1, f, stamp]);
    hle(&mut app, "GX2SubmitUserTimeStamp", &[stamp, 0, 1, 2, 1, 0]);
    let words = [stamp, stamp + 4].map(|p| app.process.mem.word(p));
    assert_eq!(words, [2, 1], "the low word is the first");
    assert!(!waits(&app));
    hle(&mut app, "GX2SubmitUserTimeStamp", &[stamp, 0, 0, 4, 1, 1]);
    assert_eq!(app.process.mem.word(stamp), 4);
    assert!(waits(&app));
    called(&mut app);
    hle(&mut app, "GX2BeginDisplayListEx", &[list, 256, 0]);
    hle(&mut app, "GX2SubmitUserTimeStamp", &[stamp, 0, 0, 5, 1, 1]);
    let size = hle(&mut app, "GX2EndDisplayList", &[list]);
    assert!(!waits(&app));
    hle(&mut app, "GX2CallDisplayList", &[list, size]);
    assert_eq!(app.process.mem.word(stamp), 5);
    assert!(waits(&app));
    // An event that is still to come is part of a state.
    let state = app.save_state().unwrap();
    called(&mut app);
    assert!(!waits(&app));
    app.load_state(&state).unwrap();
    assert!(waits(&app));
    called(&mut app);
    // The number of events is limited, the values are not.
    for i in 0..3000 {
        hle(&mut app, "GX2SubmitUserTimeStamp", &[stamp, 0, 0, i, 1, 1]);
    }
    assert_eq!(app.process.mem.word(stamp), 2999);
    assert_eq!(app.process.kernel.expected(), 1024);
}
#[test]
fn recording_and_errno_belong_to_guest_thread() {
    let mut app = sample();
    let ptr = 0x13000000;
    let thread = ptr + 0x800;
    hle(&mut app, "__gh_set_errno", &[13]);
    let first = hle(&mut app, "__gh_errno_ptr", &[]);
    hle(&mut app, "GX2BeginDisplayListEx", &[ptr, 256, 0]);
    hle(
        &mut app,
        "OSCreateThread",
        &[thread, 0x2200000, 0, 0, ptr + 0x8000, 4096, 16, 4],
    );
    hle(&mut app, "OSResumeThread", &[thread]);
    until(&mut app, thread);
    assert_ne!(first, hle(&mut app, "__gh_errno_ptr", &[]));
    assert_eq!(hle(&mut app, "__gh_get_errno", &[]), 0);
    assert_eq!(hle(&mut app, "GX2GetDisplayListWriteStatus", &[]), 0);
    hle(&mut app, "GX2BeginDisplayListEx", &[ptr + 256, 256, 0]);
    hle(&mut app, "GX2SetScissor", &[0, 0, 12, 16]);
    assert_eq!(hle(&mut app, "GX2EndDisplayList", &[ptr + 256]), 32);
    until(&mut app, THREAD);
    assert_eq!(hle(&mut app, "__gh_get_errno", &[]), 13);
    assert_eq!(hle(&mut app, "GX2GetDisplayListWriteStatus", &[]), 1);
    hle(&mut app, "GX2CopyDisplayList", &[ptr + 256, 32]);
    assert_eq!(hle(&mut app, "GX2EndDisplayList", &[ptr]), 32);
    assert_eq!(app.process.mem.word(ptr), app.process.mem.word(ptr + 256));
}
#[test]
fn suspended_receiver_retries_only_after_send() {
    let mut app = sample();
    let q = 0x13000000;
    let id = q + 0x1000;
    hle(&mut app, "OSInitMessageQueue", &[q, q + 0x100, 1]);
    hle(&mut app, "OSSetThreadSpecific", &[0, 123]);
    assert_eq!(
        hle(
            &mut app,
            "OSCreateThread",
            &[id, 0x02000000, 0, 0, q + 0x8000, 4096, 16]
        ),
        1
    );
    hle(&mut app, "OSYieldThread", &[]);
    assert!(app.process.enter());
    assert_eq!(app.process.kernel.current(), THREAD);
    hle(&mut app, "OSResumeThread", &[id]);
    hle(&mut app, "OSYieldThread", &[]);
    until(&mut app, id);
    assert_eq!(hle(&mut app, "OSGetThreadSpecific", &[0]), 0);
    app.process.cpu.pc = 0x02400000;
    hle(&mut app, "OSReceiveMessage", &[q, q + 0x200, 1]);
    until(&mut app, THREAD);
    assert_eq!(hle(&mut app, "OSGetThreadSpecific", &[0]), 123);
    let save = app.save_state().unwrap();
    app.load_state(&save).unwrap();
    app.process.mem.set(q + 0x300, 0x1234);
    assert_eq!(hle(&mut app, "OSSendMessage", &[q, q + 0x300, 0]), 1);
    hle(&mut app, "OSYieldThread", &[]);
    until(&mut app, id);
    assert_eq!(app.pc(), 0x02400000);
    assert_eq!(hle(&mut app, "OSReceiveMessage", &[q, q + 0x200, 1]), 1);
    assert_eq!(app.process.mem.word(q + 0x200), 0x1234);
}
#[test]
fn heap_returns_freed_ranges_and_tail_allocations() {
    let mut app = sample();
    let base = 0x19000000;
    let id = hle(&mut app, "MEMCreateExpHeapEx", &[base, 4096, 0]);
    let p = hle(&mut app, "MEMAllocFromExpHeapEx", &[id, 200, 512]);
    assert_eq!(p, base + 512);
    let tail = hle(
        &mut app,
        "MEMAllocFromExpHeapEx",
        &[id, 100, (-256i32) as u32],
    );
    assert_eq!(tail, base + 4096 - 256);
    for addr in [p, tail] {
        hle(&mut app, "MEMFreeToExpHeap", &[id, addr]);
    }
    assert_eq!(
        hle(&mut app, "MEMGetAllocatableSizeForExpHeapEx", &[id, 4]),
        4096 - 256
    );
}
#[test]
fn display_lists_capture_floats_restore_and_scan_tiled_color() {
    let mut app = sample();
    let addr = 0x11000000;
    let list = addr + 0x200;
    let src = 0x14000000;
    for (offset, value) in [
        (0, 1),
        (4, 17),
        (8, 9),
        (12, 1),
        (16, 1),
        (20, 0x1a),
        (36, src),
        (48, 4),
    ] {
        app.process.mem.set(addr + offset, value)
    }
    hle(&mut app, "GX2CalcSurfaceSizeAndAlignment", &[addr]);
    hle(&mut app, "GX2BeginDisplayListEx", &[list, 256, 0]);
    app.process.cpu.fpr[1][0] = 1f64.to_bits();
    app.process.cpu.fpr[3][0] = 0.5f64.to_bits();
    hle(&mut app, "GX2ClearColor", &[addr]);
    app.process.cpu.fpr[1][0] = 0;
    let state = app.save_state().unwrap();
    app.load_state(&state).unwrap();
    hle(&mut app, "GX2CopyColorBufferToScanBuffer", &[addr, 1]);
    let len = hle(&mut app, "GX2EndDisplayList", &[list]);
    assert_eq!(len, 96);
    assert_eq!(app.process.mem.word(src), 0);
    hle(&mut app, "GX2CallDisplayList", &[list, len]);
    assert_eq!(app.frame().0, &[0xff0080; 17 * 9]);
    // The formats of the color buffer and of the TV buffer decide about the curve.
    for (from, to, shown) in [(0x1a, 0x41a, 0xff00bc), (0x41a, 0x41a, 0xff0080)] {
        app.process.mem.set(addr + 20, from);
        hle(
            &mut app,
            "GX2SetTVBuffer",
            &[0x4d000000, 0x708000, 3, to, 2],
        );
        hle(&mut app, "GX2CopyColorBufferToScanBuffer", &[addr, 1]);
        assert_eq!(app.frame().0, &[shown; 17 * 9]);
    }
    hle(&mut app, "GX2BeginDisplayListEx", &[list, 256, 0]);
    hle(&mut app, "GX2CallDisplayList", &[list, 32]);
    hle(&mut app, "GX2EndDisplayList", &[list]);
    let s = &mut app.process;
    assert!(renderer::replay(&mut s.video, &mut s.mem, list, 32, 0, &mut 100).is_err());
}
#[test]
fn adpcm_stereo_loop_and_fractional_position_resume() {
    let mut app = sample();
    let v = hle(&mut app, "AXAcquireVoice", &[1]);
    let p = 0x15000000;
    let m = &mut app.process.mem;
    m.write(p + 2, 2, 1);
    m.set(p + 4, 2);
    m.set(p + 8, 3);
    m.set(p + 12, 2);
    m.set(p + 16, p + 256);
    m.put(p + 256, &[0, 0x12]).unwrap();
    m.write(p + 64, 2, 0x8000);
    m.set(p + 128, 0x8000);
    hle(&mut app, "AXSetVoiceOffsets", &[v, p]);
    hle(&mut app, "AXSetVoiceDeviceMix", &[v, 0, 0, p + 64]);
    hle(&mut app, "AXSetVoiceSrc", &[v, p + 128]);
    hle(&mut app, "AXSetVoiceState", &[v, 1]);
    let s = &mut app.process;
    s.audio.render(&mut s.mem).unwrap();
    assert_eq!(&app.take_audio()[..8], &[1, 0, 1, 0, 2, 0, 2, 0]);
    assert_eq!(hle(&mut app, "AXGetVoiceLoopCount", &[v]), 36);
    let state = app.save_state().unwrap();
    for _ in 0..2 {
        app.load_state(&state).unwrap();
        app.process.mem.set(p + 128, 0x30000);
        hle(&mut app, "AXSetVoiceSrc", &[v, p + 128]);
        let s = &mut app.process;
        s.audio.render(&mut s.mem).unwrap();
        assert_eq!(&app.take_audio()[..8], &[1, 0, 2, 0, 1, 0, 2, 0]);
        assert_eq!(hle(&mut app, "AXGetVoiceLoopCount", &[v]), 252);
    }
}
#[test]
fn alarm_user_data_and_guest_callback_survive_resume() {
    let mut app = sample();
    let p = 0x15000000;
    let callback = p + 256;
    app.process.mem.set(callback, 0x90630038); // stw r3,56(r3)
    app.process.mem.set(callback + 4, 0x4e800020);
    hle(&mut app, "OSCreateAlarm", &[p]);
    hle(&mut app, "OSSetAlarmUserData", &[p, 123]);
    assert_eq!(hle(&mut app, "OSGetAlarmUserData", &[p]), 123);
    hle(&mut app, "OSSetAlarm", &[p, 0, 0, 20, callback]);
    assert_eq!(app.process.mem.word(p + 56), 123);
    let state = app.save_state().unwrap();
    for _ in 0..2 {
        app.load_state(&state).unwrap();
        app.run_slice(20000).unwrap();
        until(&mut app, THREAD);
        assert_eq!(app.process.mem.word(p + 56), p);
        assert_eq!(hle(&mut app, "OSCancelAlarm", &[p]), 0);
    }
}
#[test]
fn tiled_color_copy_roundtrip_with_padding() {
    let mut app = sample();
    let p = 0x11000000;
    let q = p + 0x100;
    let base = 0x14000000;
    for (addr, src, tile) in [(p, base, 16), (q, base + 4096, 2)] {
        let m = &mut app.process.mem;
        for (off, value) in [
            (0, 1),
            (4, 16),
            (8, 8),
            (12, 1),
            (16, 1),
            (20, 0x1a),
            (36, src),
            (48, tile),
        ] {
            m.set(addr + off, value)
        }
        hle(&mut app, "GX2CalcSurfaceSizeAndAlignment", &[addr]);
    }
    let stride = app.process.mem.word(p + 60) * 4;
    for i in 0..128 {
        app.process
            .mem
            .set(base + i / 16 * stride + (i % 16) * 4, i + 1)
    }
    hle(&mut app, "GX2CopySurface", &[p, 0, 0, q, 0, 0]);
    assert_eq!(app.process.mem.word(base + 4096 + 256), 9);
    app.process.mem.fill(base, 4096, 0).unwrap();
    hle(&mut app, "GX2CopySurface", &[q, 0, 0, p, 0, 0]);
    for i in 0..128 {
        assert_eq!(
            app.process.mem.word(base + i / 16 * stride + (i % 16) * 4),
            i + 1
        )
    }
}
#[test]
fn leap_day() {
    let mut app = sample();
    let ticks = 59u64 * 86400 * 62156250;
    hle(
        &mut app,
        "OSTicksToCalendarTime",
        &[(ticks >> 32) as u32, ticks as u32, 0x11000000],
    );
    let m = &mut app.process.mem;
    assert_eq!(
        [12, 16, 20, 24, 28].map(|off| m.word(0x11000000 + off)),
        [29, 1, 2000, 2, 59]
    );
}
// All PPC instructions below are synthetic. Run through relocation and the
// actual interpreter, including the branch-and-link to an imported function.
pub(super) fn sample() -> WiiU {
    use super::rpx::tests::{BL, FUNCTIONS_AT, Program};
    let mut p = Program::new(
        &[
            0x38600000, 0x3c801100, 0x38a00001, 0x38c00000, BL, 0x48000000,
        ],
        &[0; 4],
    );
    p.imports_from("vpad.rpl", "coreinit.rpl");
    let symbol = p.symbol("VPADRead", 0xc0002008, FUNCTIONS_AT as u16);
    p.text_rela(16, symbol, 10, 0);
    open(p)
}
pub(super) fn open(program: super::rpx::tests::Program) -> WiiU {
    let dir = std::env::temp_dir().join(format!(
        "gcxu-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("sample.rpx");
    std::fs::write(&path, program.build()).unwrap();
    let app = WiiU::open(&path);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(dir).unwrap();
    app.unwrap()
}
/// Runs until the scheduler selects a thread.
pub(super) fn until(app: &mut WiiU, id: u32) {
    for _ in 0..3000 {
        if app.process.enter() && app.process.kernel.current() == id {
            return;
        }
        app.process.advance().unwrap();
    }
    panic!("{id:08x} does not run{}", app.process.kernel.describe());
}
pub(super) fn hle(app: &mut WiiU, name: &str, args: &[u32]) -> u32 {
    let s = &mut app.process;
    // Simulate a linked call whose continuation is the interrupted PC.
    s.cpu.lr = s.cpu.pc;
    s.cpu.gpr[3..11].fill(0);
    s.cpu.gpr[3..3 + args.len()].copy_from_slice(args);
    s.call(name, &app.content, &app.imports).unwrap();
    s.cpu.gpr[3]
}
#[test]
fn executable_to_gamepad_and_page_boundary() {
    let mut app = sample();
    app.input(
        Pad {
            buttons: crate::buttons::A,
            ..Default::default()
        },
        Some((200, 310)),
    );
    for _ in 0..6 {
        app.step().unwrap();
    }
    assert_eq!(app.process.cpu.gpr[3], 1);
    let mem = &mut app.process.mem;
    assert_eq!(mem.word(0x11000000), 0x8000);
    assert_eq!(mem.word(0x11000004), 0x8000);
    assert_eq!(mem.read(0x11000052, 2), 200);
    mem.set(0x1110fffe, 0x11223344);
    assert_eq!(mem.word(0x1110fffe), 0x11223344);
    mem.fill(0x11110000, 65536, 0).unwrap();
    assert_eq!(mem.word(0x1110fffe), 0x11220000);
    assert!(mem.put(u32::MAX, &[1]).is_err());
}
#[test]
fn state_resume_replays_scanout_audio_and_rejects_bad_data() {
    let mut app = sample();
    let base = 0x20000000;
    hle(&mut app, "OSScreenSetBufferEx", &[1, base]);
    hle(&mut app, "OSScreenPutPixelEx", &[1, 853, 479, 0x123456ff]);
    let v = hle(&mut app, "AXAcquireVoice", &[1]);
    let m = &mut app.process.mem;
    let desc = 0x15000000;
    m.write(desc, 2, 10);
    m.set(desc + 8, 1);
    m.set(desc + 16, desc + 32);
    m.set(desc + 32, 0x1234fedc);
    // The same volume left and right.
    for channel in 0..2 {
        app.process.mem.set(desc + 64 + channel * 16, 0x8000_0000);
    }
    hle(&mut app, "AXSetVoiceDeviceMix", &[v, 0, 0, desc + 64]);
    hle(&mut app, "AXSetVoiceOffsets", &[v, desc]);
    hle(&mut app, "AXSetVoiceState", &[v, 1]);
    let state = app.save_state().unwrap();
    for _ in 0..2 {
        hle(&mut app, "OSScreenFlipBuffersEx", &[1]);
        assert!(app.run_slice(u32::MAX).unwrap());
        let (p, w, h) = app.frame();
        assert_eq!((w, h), (854, 480));
        assert_eq!(p.last(), Some(&0x123456));
        assert_eq!(&app.take_audio()[..4], &[4660, 4660, -292, -292]);
        assert_eq!(app.frame_count(), 1);
        let mut corrupt = state.clone();
        corrupt[14] ^= 1;
        assert!(app.load_state(&corrupt).is_err());
        corrupt[8] ^= 1;
        assert!(app.load_state(&corrupt).is_err());
        assert_eq!(app.frame_count(), 1);
        app.load_state(&state).unwrap();
        assert_eq!(app.frame_count(), 0);
    }
}
/// The last version had the same contents in one piece.
#[test]
fn states_of_the_last_version_can_be_loaded() {
    use bincode::Options;
    let mut app = sample();
    app.process.mem.set(0x2345_6780, 77);
    let packed = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    let mut packed = std::io::BufWriter::new(packed);
    let options = bincode::DefaultOptions::new();
    options.serialize_into(&mut packed, &app.process).unwrap();
    let mut state = OLD_HEADER.to_vec();
    state.extend(app.identity.to_le_bytes());
    state.extend(packed.into_inner().unwrap().finish().unwrap());
    state.extend(crc32fast::hash(&state).to_le_bytes());
    app.process.mem.set(0x2345_6780, 0);
    app.load_state(&state).unwrap();
    assert_eq!(app.process.mem.word(0x2345_6780), 77);
}
#[test]
fn mem2_is_the_default_and_stays_separate_from_mem1() {
    let mut app = sample();
    let id = hle(&mut app, "MEMGetBaseHeapHandle", &[1]);
    let n = hle(&mut app, "MEMGetAllocatableSizeForExpHeapEx", &[id, 4]);
    assert!(n > 0);
    let start = hle(&mut app, "MEMAllocFromDefaultHeapEx", &[n, 4]);
    assert!(start > 0);
    assert_eq!(hle(&mut app, "MEMAllocFromDefaultHeap", &[1]), 0);
    let id = hle(&mut app, "MEMGetBaseHeapHandle", &[0]);
    let fast = hle(&mut app, "MEMAllocFromFrmHeapEx", &[id, 0x1ff_ff80, 32]);
    assert!(fast >= start + n);
}
#[cfg(feature = "host-gpu")]
#[test]
#[ignore = "requires a GPU"]
fn gpu_scaled_pixels() {
    use wgpu::*;
    let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
        power_preference: PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let mut scan = Scanout::new(&device, &queue);
    for k in [1, 4, 8, 2] {
        let t = scan
            .present((&[0x123456, 0x00ff00, 0x0000ff, 0xff0000], 2, 2), k)
            .unwrap();
        assert_eq!((t.width(), t.height()), (2 * k, 2 * k));
        let buf = device.create_buffer(&BufferDescriptor {
            label: None,
            size: u64::from(2 * k * 256),
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            t.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &buf,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: None,
                },
            },
            t.size(),
        );
        let id = queue.submit([enc.finish()]);
        buf.slice(..).map_async(MapMode::Read, |r| r.unwrap());
        device
            .poll(PollType::Wait {
                submission_index: Some(id),
                timeout: None,
            })
            .unwrap();
        let bytes = buf.slice(..).get_mapped_range().unwrap();
        for y in 0..2 * k {
            for x in 0..2 * k {
                let pos = (256 * y + 4 * x) as usize;
                let index = (y / k * 2 + x / k) as usize;
                assert_eq!(
                    &bytes[pos..pos + 4],
                    &[
                        [18, 52, 86, 255],
                        [0, 255, 0, 255],
                        [0, 0, 255, 255],
                        [255, 0, 0, 255]
                    ][index]
                );
            }
        }
    }
}
#[test]
#[ignore = "set GCX_WIIU_RPX to extracted executables"]
fn boot_extracted() {
    let list = std::env::var_os("GCX_WIIU_RPX").unwrap();
    for path in std::env::split_paths(&list) {
        let mut app = WiiU::open(&path).unwrap();
        eprintln!(
            "{} entry {:08x} imports {}",
            path.file_name().unwrap().to_string_lossy(),
            app.pc(),
            app.import_count()
        );
        let limit = std::env::var("GCX_WIIU_STEPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10000000u64);
        if std::env::var_os("GCX_WIIU_RESUME").is_some() {
            app.run_slice(50000).unwrap();
            let state = app.save_state().unwrap();
            app.run_slice(10000).unwrap();
            let expected = (app.pc(), app.cycles(), app.process.cpu.gpr);
            app.load_state(&state).unwrap();
            app.run_slice(10000).unwrap();
            assert_eq!(expected, (app.pc(), app.cycles(), app.process.cpu.gpr));
            eprintln!("Restored early startup and matched 10000 instructions");
        }
        let mut last = None;
        let mut next_report = 50_000_000;
        let start = std::time::Instant::now();
        let frame_limit = std::env::var("GCX_WIIU_FRAMES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1u64);
        let mut first = None;
        while app.cycles() < limit {
            match app.run_slice(50000) {
                Ok(true) => {
                    let (pixels, w, h) = app.frame();
                    let count = app.frame_count();
                    let elapsed = first.get_or_insert_with(std::time::Instant::now).elapsed();
                    if count <= 3 || count % 30 == 0 || count >= frame_limit {
                        let changes = pixels.windows(2).filter(|p| p[0] != p[1]).count();
                        eprintln!(
                            "presented {w}x{h} frame {count} in {elapsed:?} since first, {changes} adjacent pixel changes"
                        );
                        if let Some(dir) = std::env::var_os("GCX_WIIU_CAPTURE") {
                            let file = std::fs::File::create(
                                std::path::PathBuf::from(dir)
                                    .join(format!("{:016x}-{count}.png", app.process.title)),
                            )
                            .unwrap();
                            let mut encoder = png::Encoder::new(file, w as u32, h as u32);
                            encoder.set_color(png::ColorType::Rgb);
                            encoder.set_depth(png::BitDepth::Eight);
                            let bytes: Vec<_> = pixels
                                .iter()
                                .flat_map(|&p| [(p >> 16) as u8, (p >> 8) as u8, p as u8])
                                .collect();
                            encoder
                                .write_header()
                                .unwrap()
                                .write_image_data(&bytes)
                                .unwrap();
                        }
                    }
                    if count >= frame_limit {
                        break;
                    }
                }
                Ok(false) => {
                    if app.cycles() >= next_report {
                        eprintln!(
                            "{} instructions at {:08x}, {} threads waiting, {:.2}s",
                            app.cycles(),
                            app.pc(),
                            app.process.kernel.waiting(),
                            start.elapsed().as_secs_f64()
                        );
                        next_report += 50_000_000;
                    }
                }
                Err(e) => {
                    last = Some(e);
                    break;
                }
            }
        }
        eprintln!(
            "after {} instructions PC {:08x}: {last:?}",
            app.cycles(),
            app.pc()
        );
        assert!(app.cycles() > 0);
    }
}
#[test]
fn mutex_blocks_and_condition_returns_it() {
    let mut app = sample();
    let p = 0x13000000;
    let (mutex, cond, id) = (p, p + 0x40, p + 0x100);
    hle(&mut app, "OSInitMutex", &[mutex]);
    hle(&mut app, "OSInitCond", &[cond]);
    for _ in 0..2 {
        hle(&mut app, "OSLockMutex", &[mutex]);
    }
    hle(
        &mut app,
        "OSCreateThread",
        &[id, 0x2200000, 0, 0, p + 0x8000, 4096, 10, 2],
    );
    hle(&mut app, "OSResumeThread", &[id]);
    // A higher priority on the same core runs at once.
    assert!(app.process.enter());
    assert_eq!(app.process.kernel.current(), id);
    assert_eq!(hle(&mut app, "OSTryLockMutex", &[mutex]), 0);
    hle(&mut app, "OSLockMutex", &[mutex]);
    until(&mut app, THREAD);
    // The wait gives up both locks of the owner and takes them back.
    hle(&mut app, "OSWaitCond", &[cond, mutex]);
    until(&mut app, id);
    hle(&mut app, "OSLockMutex", &[mutex]);
    hle(&mut app, "OSSignalCond", &[cond]);
    let state = app.save_state().unwrap();
    app.load_state(&state).unwrap();
    hle(&mut app, "OSUnlockMutex", &[mutex]);
    hle(&mut app, "OSSleepTicks", &[0, 1000]);
    until(&mut app, THREAD);
    assert_eq!(app.pc(), kernel::RELOCK);
    app.step().unwrap();
    assert_eq!(app.process.mem.word(mutex + 0x1c), THREAD);
    assert_eq!(app.process.mem.word(mutex + 0x20), 2);
}
#[test]
fn events_wake_one_or_all_and_time_out() {
    let mut app = sample();
    let p = 0x13000000;
    let id = p + 0x100;
    hle(&mut app, "OSInitEvent", &[p, 0, 1]);
    hle(
        &mut app,
        "OSCreateThread",
        &[id, 0x2200000, 0, 0, p + 0x8000, 4096, 10, 2],
    );
    hle(&mut app, "OSResumeThread", &[id]);
    until(&mut app, id);
    hle(&mut app, "OSWaitEventWithTimeout", &[p, 0, 0, 1_000_000]);
    until(&mut app, THREAD);
    let start = app.cycles();
    until(&mut app, id);
    assert_eq!(app.process.cpu.gpr[3], 0);
    let elapsed = app.cycles() - start;
    assert!((1_100_000..1_250_000).contains(&elapsed), "{elapsed}");
    hle(&mut app, "OSWaitEvent", &[p]);
    until(&mut app, THREAD);
    hle(&mut app, "OSSignalEvent", &[p]);
    // The waiting thread takes the signal with it.
    assert_eq!(app.process.mem.word(p + 12), 0);
    until(&mut app, id);
    assert_eq!(app.process.cpu.gpr[3], 1);
}
#[test]
fn semaphore_counts_and_blocks() {
    let mut app = sample();
    let p = 0x13000000;
    hle(&mut app, "OSInitSemaphore", &[p, 1]);
    assert_eq!(hle(&mut app, "OSWaitSemaphore", &[p]), 1);
    assert_eq!(hle(&mut app, "OSTryWaitSemaphore", &[p]) as i32, 0);
    assert_eq!(hle(&mut app, "OSSignalSemaphore", &[p]), 0);
    assert_eq!(hle(&mut app, "OSGetSemaphoreCount", &[p]), 1);
}
/// Titles go on after a wrong address, but not when they do nothing else.
#[test]
fn a_title_goes_on_after_an_invalid_access() {
    let mut app = sample();
    app.run_slice(1000).unwrap();
    until(&mut app, THREAD);
    let (code, bad) = (0x0220_0000, 0xfc03_d4cc);
    // lwz r3,4(r4); stw r5,0(r4); b back to the start
    for (i, w) in [0x8064_0004, 0x90a4_0000, 0x4bff_fff8]
        .into_iter()
        .enumerate()
    {
        app.process.mem.set(code + i as u32 * 4, w);
    }
    app.process.cpu.pc = code;
    app.process.cpu.gpr[3..6].copy_from_slice(&[7, bad, 9]);
    for at in [4, 8, 0] {
        app.step().unwrap();
        assert_eq!(app.process.cpu.pc, code + at);
        assert_eq!(app.process.cpu.gpr[3..6], [0, bad, 9]);
        assert_eq!(app.process.mem.fault, None);
    }
    let error = (0..100).find_map(|_| app.run_slice(1_000_000).err());
    assert!(error.unwrap().contains("memory access at fc03d4"));
}

/// What the Mii library of a title needs before it starts, see mii.rs. All of it has to be
/// there without data of a console.
#[test]
fn mii_library_gets_its_files_without_a_console() {
    use super::mii;
    let p = 0x11000000;
    let open = |app: &mut WiiU, call: &str, title: u64, name: &str| {
        let m = &mut app.process.mem;
        m.put(p, format!("{name}\0").as_bytes()).unwrap();
        m.put(p + 64, b"r\0").unwrap();
        let args = [(title >> 32) as u32, title as u32, p, p + 512, 256];
        assert_eq!(hle(app, call, &args), 0, "{name}");
        hle(app, "FSOpenFile", &[0, 0, p + 512, p + 64, p + 100])
    };
    let data = "SAVEGetSharedDataTitlePath";
    let root = std::env::temp_dir().join(format!("gcx-wiiu-mii-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let mut real = vec![7; 0x5000];
    real[..4].copy_from_slice(b"FFRA");
    std::fs::write(root.join("FFLResHigh.dat"), &real).unwrap();
    std::fs::write(root.join("FFLResMiddle.dat"), vec![1; 0x5000]).unwrap();
    assert_eq!(mii::mii_files(&root), 1);
    assert_eq!(mii::mii_files(&root.join("none")), 0);
    for folder in [false, true] {
        let mut app = sample();
        if folder {
            assert_eq!(app.set_mii_dir(&root).unwrap(), 1);
        }
        for name in ["FFLResMiddleLG.dat", "FFLResMiddle.dat", "FFLResHigh.dat"] {
            let own = !folder || name != "FFLResHigh.dat";
            assert_eq!(open(&mut app, data, mii::TITLE, name), 0, "{name}");
            let fd = app.process.mem.word(p + 100);
            assert_eq!(hle(&mut app, "FSGetStatFile", &[0, 0, fd, p + 128]), 0);
            let size = app.process.mem.word(p + 128 + 0x10);
            assert_eq!(size, if own { 0x4a00 } else { 0x5000 });
            let to = p + 0x1000;
            assert_eq!(hle(&mut app, "FSReadFile", &[0, 0, to, 1, size, fd]), size);
            let m = &mut app.process.mem;
            assert_eq!(m.word(to), u32::from_be_bytes(*b"FFRA"));
            if own {
                assert_eq!(m.word(to + 4), 0x70000);
                // The library copies the header to memory of this size.
                assert!(m.word(to + 0xc) >= 0x4a00);
                assert!((0x14..0x4a00).step_by(4).all(|at| m.word(to + at) == 0));
            } else {
                assert_eq!(m.word(to + 4), 0x07070707);
            }
        }
        // The Miis of the console: no file at first, but the library can write one.
        let saved = "SAVEGetSharedSaveDataPath";
        let maker = 0x0005_0010_1004_a200;
        let list = "db/FFL_ODB.dat";
        assert_eq!(open(&mut app, saved, maker, list), (-6i32) as u32);
        app.process.mem.put(p + 64, b"w\0").unwrap();
        let write = [0, 0, p + 512, p + 64, p + 100];
        assert_eq!(hle(&mut app, "FSOpenFile", &write), 0);
        let fd = app.process.mem.word(p + 100);
        assert_eq!(hle(&mut app, "FSWriteFile", &[0, 0, p, 1, 16, fd]), 16);
        assert_eq!(hle(&mut app, "FSCloseFile", &[0, 0, fd]), 0);
        assert_eq!(open(&mut app, saved, maker, list), 0);
        let files = &app.process.files.saves;
        assert!(files.valid() && files.list("").unwrap().len() == 2);
        assert_eq!(
            open(&mut app, data, mii::TITLE, "other.dat"),
            (-6i32) as u32
        );
        // The ID of the console differs from the one of the user.
        let id = "GetTransferableIdEx__Q2_2nn3actFPULUiUc";
        assert_eq!(hle(&mut app, id, &[p, 0x4a0, 0xff]), 0);
        assert_eq!(
            [app.process.mem.word(p), app.process.mem.word(p + 4)],
            [0x4a0, 0xff]
        );
        // The restrictions of the local user are its own.
        let slot = "GetParentalControlSlotNoEx__Q2_2nn3actFPUcUc";
        for user in [1, 0xfe] {
            assert_eq!(hle(&mut app, slot, &[p, user]), 0);
            assert_eq!(app.process.mem.word(p) >> 24, 1);
        }
        assert_ne!(hle(&mut app, slot, &[p, 2]), 0);
    }
    std::fs::remove_dir_all(root).unwrap();
}
