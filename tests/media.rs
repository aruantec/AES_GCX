use aruangcx::GameCube;
use std::fs;

fn put(image: &mut [u8], i: usize, v: u32) {
    image[i..i + 4].copy_from_slice(&v.to_be_bytes())
}
fn dol() -> Vec<u8> {
    let mut image = vec![0; 264];
    put(&mut image, 0, 256);
    put(&mut image, 0x48, 0x80003100);
    put(&mut image, 0x90, 8);
    put(&mut image, 0xe0, 0x80003100);
    put(&mut image, 256, 0x3860002a);
    put(&mut image, 260, 0x48000000);
    image
}
#[test]
#[ignore = "requires GCX_GAME and a temporary copy in GCX_IPL"]
fn firmware_video_and_disc_handoff() {
    let game = GameCube::load(std::env::var_os("GCX_GAME").unwrap()).unwrap();
    let rom = fs::read(std::env::var_os("GCX_IPL").unwrap()).unwrap();
    let mut boot = game.ipl_startup(rom).unwrap();
    boot.set_dynarec(true);
    assert!(
        boot.run_cycles(1).is_ok(),
        "Firmware reset was not executable"
    );
    let mut visible = 0;
    for _ in 0..900 {
        if let Err(fault) = boot.run_frame() {
            let stats = boot.take_profile();
            eprintln!(
                "Firmware runtime: {} interpreted, {} native, {} at PC {:08x}, MSR {:08x}",
                stats.interpreted,
                stats.native_instructions,
                if fault.starts_with("Invalid instruction address") {
                    "unmapped instruction fetch"
                } else {
                    "execution stopped"
                },
                boot.cpu().pc,
                boot.cpu().msr
            );
            panic!(
                "Firmware stopped after {} fields ({visible} visible)",
                boot.frame_count()
            );
        }
        let _ = boot.take_audio();
        if boot
            .native_preview()
            .0
            .iter()
            .step_by(101)
            .any(|p| p & 0xffffff > 0x101010)
        {
            visible += 1;
        }
        if boot.ipl_handoff() {
            break;
        }
        if visible == 0 && boot.frame_count() >= 180 {
            break;
        }
    }
    assert!(
        visible > 0 && boot.ipl_handoff(),
        "visible fields {visible}, handoff {}",
        boot.ipl_handoff()
    );
    boot.finish_ipl(game);
    boot.run_frame().unwrap();
}

#[test]
fn synthetic_media_and_dump() {
    let root = std::env::temp_dir().join(format!("aruangcx-fixtures-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let file = root.join("test.dol");
    let mut d = dol();
    fs::write(&file, &d).unwrap();
    let mut core = GameCube::load(&file).unwrap();
    core.run_frame().unwrap();
    assert_eq!(core.cpu().gpr[3], 42);
    let out = root.join("f9");
    core.write_dump(&out).unwrap();
    assert!(core.write_dump(&out).is_err());
    assert!(
        fs::read(out.join("frame.png"))
            .unwrap()
            .starts_with(b"\x89PNG")
    );
    assert!(
        fs::read(out.join("depth.png"))
            .unwrap()
            .starts_with(b"\x89PNG")
    );
    assert_eq!(fs::metadata(out.join("xf.bin")).unwrap().len(), 0x1100 * 4);
    let state = fs::read(out.join("core.state")).unwrap();
    let mut fresh = GameCube::load(&file).unwrap();
    fresh.load_state(&state).unwrap();
    assert_eq!(fresh.frame_count(), 1);
    assert_eq!(fresh.cpu().gpr[3], 42);
    let mut iso = vec![0; 0x5000];
    iso[..6].copy_from_slice(b"GCXP01");
    put(&mut iso, 0x1c, 0xc2339f3d);
    put(&mut iso, 0x420, 0x3000);
    put(&mut iso, 0x424, 0x4000);
    put(&mut iso, 0x428, 12);
    iso[0x3000..0x3000 + d.len()].copy_from_slice(&d);
    iso[0x4000] = 1;
    let disc = root.join("test.gcm");
    fs::write(&disc, &iso).unwrap();
    let pal = GameCube::load(&disc).unwrap();
    assert_eq!(pal.refresh_rate(), 50.0);
    assert!(pal.ipl_startup(vec![0; 32]).is_err());
    let mut rom = vec![0; 2 << 20];
    // Hard reset must discard the direct-loader HID2 settings. A disabled
    // paired operation traps as illegal even with floating point unavailable.
    put(&mut rom, 0x100, 0x1020_002a); // ps_add
    put(&mut rom, 0x700, 0x4800_0000);
    let mut cold = pal.ipl_startup(rom.clone()).unwrap();
    assert_eq!((cold.cpu().pc, cold.cpu().msr), (0xfff0_0100, 0x40));
    cold.run_cycles(1).unwrap();
    assert_eq!(cold.cpu().pc, 0xfff0_0700);
    drop(cold);
    put(&mut rom, 0x100, 0xc020_1200); // lfs
    let mut cold = pal.ipl_startup(rom.clone()).unwrap();
    cold.run_cycles(1).unwrap();
    assert_eq!(cold.cpu().pc, 0xfff0_0800);
    drop(cold);

    // A relative branch can wrap from the high ROM window into real RAM.
    // The address immediately above MEM1 must never alias the start of RAM.
    for (disp, target, mapped) in [(0x10_0700, 0x800, true), (0x18f_ff00, 0x180_0000, false)] {
        put(&mut rom, 0x100, 0x4800_0000 | disp);
        let mut cold = pal.ipl_startup(rom.clone()).unwrap();
        cold.run_cycles(1).unwrap();
        assert_eq!(cold.cpu().pc, target);
        if !mapped {
            assert!(
                cold.run_cycles(1)
                    .unwrap_err()
                    .starts_with("Invalid instruction address")
            );
        }
    }

    // Synthetic reset program: display a pair of white pixels, then idle.
    for (i, w) in [
        0x3c60cc00, 0x38800001, 0xb0832002, 0x38802000, 0x9083201c, 0x3ca0fff0, 0x80a50200,
        0x90a40000, 0x48000000,
    ]
    .into_iter()
    .enumerate()
    {
        put(&mut rom, 0x100 + i * 4, w);
    }
    put(&mut rom, 0x200, 0xeb80eb80);
    let mut boot = pal.ipl_startup(rom).unwrap();
    boot.run_frame().unwrap();
    assert_eq!(boot.native_preview().0[0] & 0xffffff, 0xffffff);
    boot.finish_ipl(pal);
    assert_eq!(boot.frame_count(), 0);
    assert_eq!(boot.ram()[0x2000], 0);
    let mut pal = boot;
    assert!(pal.load_state(&state).is_err());
    pal.run_frame().unwrap();
    assert!(pal.debug_report().contains("PI=00010100"));
    assert_eq!(pal.cpu().gpr[3], 42);
    assert_eq!(pal.take_audio().len(), 1920);
    iso[0x200..0x204].copy_from_slice(b"NKIT");
    fs::write(&disc, &iso).unwrap();
    assert!(GameCube::load(&disc).is_err());
    iso[0x200..0x208].copy_from_slice(b"NKIT v01");
    put(&mut iso, 0x428, 26);
    put(&mut iso, 0x4008, 2);
    put(&mut iso, 0x4010, 0x4fe0);
    put(&mut iso, 0x4014, 32);
    iso[0x4018] = b'x';
    fs::write(&disc, &iso).unwrap();
    let mut compact = GameCube::load(&disc).unwrap();
    compact.run_frame().unwrap();
    assert_eq!(compact.cpu().gpr[3], 42);
    drop(compact);
    put(&mut iso, 0x4014, 33);
    fs::write(&disc, &iso).unwrap();
    assert!(GameCube::load(&disc).is_err());
    put(&mut d, 0x90, u32::MAX);
    fs::write(&file, &d).unwrap();
    assert!(GameCube::load(&file).is_err());
    drop((pal, core, fresh));
    for name in [
        "core.state",
        "frame.png",
        "efb.png",
        "depth.png",
        "xf.bin",
        "tlut.bin",
        "report.txt",
        "registers.bin",
    ] {
        fs::remove_file(out.join(name)).unwrap()
    }
    fs::remove_dir(out).unwrap();
    fs::remove_file(disc).unwrap();
    fs::remove_file(file).unwrap();
    fs::remove_dir(root).unwrap()
}

#[test]
#[ignore = "set GCX_GAME to a read-only raw image"]
fn real_media_equivalence() {
    let path = std::env::var_os("GCX_GAME").expect("GCX_GAME required");
    let count = std::env::var("GCX_FIELDS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2);
    let mut a = GameCube::load(&path).unwrap();
    let mut b = GameCube::load(&path).unwrap();
    if let Some(state) = std::env::var_os("GCX_STATE") {
        let data = fs::read(state).unwrap();
        a.load_state(&data).unwrap();
        b.load_state(&data).unwrap()
    }
    b.set_dynarec(false);
    for _ in 0..count {
        a.run_frame().unwrap();
        b.run_frame().unwrap();
        assert_eq!(a.cpu().pc, b.cpu().pc);
        assert_eq!(a.cpu().gpr, b.cpu().gpr);
        assert!(
            a.cpu().fpr == b.cpu().fpr,
            "FPRs diverged at field {}",
            a.frame_count()
        );
        assert_eq!(a.take_audio(), b.take_audio());
    }
    println!(
        "{}\nDefault {:?}\nInterpreter {:?}",
        a.debug_report(),
        a.take_profile(),
        b.take_profile()
    );
    assert!(a.save_state() == b.save_state(), "machine state diverged");
}
