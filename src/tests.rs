use super::*;
#[test]
fn scalar_status_transfer_is_not_a_paired_compare() {
    let mut bus = Bus::new();
    let mut c = Cpu::new();
    c.fpscr = 0x1000_2000;
    c.cr = 0x4321_0000;
    // mcrfs cr5, cr0
    assert!(c.execute(63 << 26 | 5 << 23 | 64 << 1, &mut bus));
    assert_eq!(c.cr, 0x4321_0100);
    assert_eq!(c.fpscr, 0x2000);
}

#[test]
fn disabled_gekko_facilities_take_program_exception_before_fpu() {
    let mut bus = Bus::new();
    let mut c = Cpu::new();
    for (word, hid2) in [
        (59 << 26 | 22 << 1, 0),  // fsqrts is not implemented by Gekko
        (63 << 26 | 22 << 1, 0),  // fsqrt
        (59 << 26, 0),            // no comparison under opcode 59
        (0x1020_002a, 0),         // ps_add without PSE
        (56 << 26, 0x2000_0000),  // psq_l without LSQE
        (60 << 26, 0x8000_0000),  // psq_st without PSE
        (4 << 26 | 1014 << 1, 0), // dcbz_l without LCE
    ] {
        for msr in [0x40, 0x2040] {
            c.msr = msr;
            c.pc = 0xfff0_0100;
            c.spr[920] = hid2;
            bus.put(0, 123);
            assert!(c.execute(word, &mut bus));
            assert_eq!(c.pc, 0xfff0_0700);
            assert_eq!(c.spr[26], 0xfff0_0100);
            assert_eq!(c.spr[27], msr | 0x80000);
            assert_eq!(bus.read(0, 4), 123);
            assert!(c.execute(0x4c00_0064, &mut bus));
            assert_eq!((c.pc, c.msr), (0xfff0_0100, msr));
        }
    }
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn hot_block_rechecks_paired_enable() {
    let mut m = machine(&[0x38a50001, 0x1020002a, 0x4bfffff8]);
    m.run_cycles(30000).unwrap();
    assert!(m.take_profile().native_instructions > 25000);
    m.state.cpu.spr[920] = 0;
    m.state.bus.put(0x700, 0x48000000);
    m.run_cycles(9).unwrap();
    assert_eq!(m.cpu().gpr[5], 10001);
    assert_eq!(m.cpu().pc, 0x700);
    assert_eq!(m.cpu().spr[26], 0x80003104);
}

#[test]
fn sram_returns_valid_stereo_settings_without_a_card() {
    let mut b = Bus::new();
    for (offset, value) in [
        (0, 0x100),
        (16, 0x20000100),
        (12, 0x35),
        (4, 0x2000),
        (8, 64),
        (12, 3),
    ] {
        b.write(0xcc006800 + offset, 4, value);
    }
    let settings = &b.ram[0x2000..0x2040];
    assert_eq!(settings[0x13] & 4, 4);
    let words = settings[12..20]
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_be_bytes);
    let sum = words.clone().fold(0u16, u16::wrapping_add);
    let inverse = words.map(|w| !w).fold(0u16, u16::wrapping_add);
    assert_eq!(b.read(0x80002000, 2), sum as u32);
    assert_eq!(b.read(0x80002002, 2), inverse as u32);
}

#[test]
fn dsp_ready_after_unhalt() {
    let mut b = Bus::new();
    b.write(0xcc00500a, 2, 0);
    assert_ne!(b.read(0xcc005004, 2) & 0x8000, 0);
    b.read(0xcc005006, 2);
    assert_eq!(b.read(0xcc005004, 2) & 0x8000, 0);
}
#[test]
fn aram_available() {
    assert_eq!(Bus::new().read(0xcc005016, 2) & 1, 1);
}
#[test]
fn ai_clock() {
    let mut b = Bus::new();
    b.write(0xcc006c0c, 4, 2);
    b.write(0xcc006c00, 4, 7);
    b.sound(20250);
    assert_eq!(b.read(0xcc006c08, 4), 2);
    assert_eq!(b.reg(0x3000) & 32, 32);
    b.write(0xcc006c00, 4, 0x28);
    assert_eq!(b.reg(0x6c08), 0);
    assert_eq!(b.reg(0x3000) & 32, 0);
}
#[test]
fn inquiry_remains_busy_until_complete() {
    let mut m = GameCube::new();
    let b = &mut m.state.bus;
    b.put(0, 0x48000000);
    for (i, v) in [(8, 0x12000000), (0x14, 0x100), (0x18, 32), (0x1c, 3)] {
        b.write(0xcc006000 + i, 4, v)
    }
    assert_eq!(b.reg(0x601c) & 1, 1);
    m.run_cycles(10000).unwrap();
    let b = &m.state.bus;
    assert_eq!(b.reg(0x601c) & 1, 0);
    assert_eq!(b.reg(0x6000) & 16, 16);
    assert_eq!(b.reg(0x6018), 0);
}

#[test]
fn task_init_irq() {
    let mut b = Bus::new();
    b.write(0xcc00500a, 2, 0x100);
    for v in [0x80f3d001u32, 0] {
        b.write(0xcc005000, 2, v >> 16);
        b.write(0xcc005002, 2, v)
    }
    assert_eq!(b.reg(0x5004), 0xdcd10000);
    assert_eq!(b.reg(0x3000) & 64, 64);
    b.write(0xcc00500a, 2, 0x180);
    assert_eq!(b.reg(0x3000) & 64, 0);
}
#[test]
fn task_followup_ready_is_consumed() {
    let mut b = Bus::new();
    for v in [0x80f3d001u32, 0] {
        b.write(0xcc005000, 2, v >> 16);
        b.write(0xcc005002, 2, v)
    }
    b.read(0xcc005006, 2);
    assert_ne!(b.read(0xcc005004, 2) & 32768, 0);
    b.read(0xcc005006, 2);
    assert_eq!(b.read(0xcc005004, 2) & 32768, 0);
}
#[test]
fn task_sync_ack() {
    let mut b = Bus::new();
    for v in [2u32, 0x81000040, 0x80000000] {
        b.write(0xcc005000, 2, v >> 16);
        b.write(0xcc005002, 2, v)
    }
    assert_eq!(b.reg(0x5004), 0xdcd10004);
    b.read(0xcc005006, 2);
    assert_eq!(b.reg(0x5004), 0xf3558100);
}
fn machine(words: &[u32]) -> GameCube {
    let mut m = GameCube::new();
    m.state.cpu.pc = 0x80003100;
    for (i, &w) in words.iter().enumerate() {
        m.state.bus.put(0x3100 + i * 4, w)
    }
    m
}
#[test]
fn arithmetic_and_branches() {
    let mut m = machine(&[
        0x3860ffff, 0x30830001, 0x38a00003, 0x7ca903a6, 0x38840001, 0x4200fffc, 0x2c040003,
        0x41820008, 0, 0x48000000,
    ]);
    m.run_cycles(40).unwrap();
    let cpu = m.cpu();
    assert_eq!(cpu.gpr[4], 3);
    assert_eq!(cpu.xer >> 29 & 1, 1);
    assert_eq!(cpu.ctr, 0);
    assert_eq!(cpu.cr >> 28, 2);
    assert_eq!(cpu.pc, 0x80003124);
}
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn stream_deadline_follows_rate_and_dma_boundary() {
    let mut b = Bus::new();
    b.write(0xcc006c00, 4, 1);
    b.cycles = 10240;
    b.tick();
    // The next 32 kHz AI sample is at cycle 15188. The 48 kHz DMA
    // counter has already advanced once, and is due again at 20250.
    // Neither one raises an interrupt before the counter reaches its limit.
    b.write(0xcc006c0c, 4, 1);
    assert_eq!(b.poll_limit(), 15360);
    b.write(0xcc006c00, 4, 3);
    assert_eq!(b.poll_limit(), 13568);
    b.write(0xcc006c0c, 4, 5);
    assert_eq!(b.poll_limit(), (13539 + 4 * 10125u64).next_multiple_of(256));
    b.cycles = 13568;
    b.tick();
    assert_eq!(b.reg(0x6c08), 1);
    // A program that reads the counter sees it at the last tick.
    b.cycles = 13568 + 10125 + 256;
    assert_eq!(b.read(0xcc006c08, 4), 2);
    // Two blocks of 32 bytes: the interrupt comes after the first one.
    b.write(0xcc005036, 2, 0x8001);
    b.write(0xcc006c00, 4, 0);
    let words = b.poll_limit() - b.audio_time;
    assert!((7 * 10125..=8 * 10125 + 256).contains(&words), "{words}");
}

#[test]
fn memory_and_interrupts() {
    let mut m = machine(&[0x48000000]);
    let b = &mut m.state.bus;
    b.write(0x80000408, 4, 0xdeadbeef);
    assert_eq!(b.read(0xc0000409, 2), 0xadbe);
    b.write(0xcc002030, 4, 0x10010001);
    b.write(0xcc003004, 4, 256);
    b.put(0x500, 0x4c000064);
    m.state.cpu.msr |= 0x8000;
    m.run_cycles(1).unwrap();
    assert_eq!(m.cpu().spr[26], 0x80003100);
    assert_eq!(m.cpu().pc, 0x80003100);
    m.state.bus.write(0xcc002030, 2, 0x1001);
    assert!(!m.state.bus.irq);
}
#[test]
fn aram_round_trip_and_pad() {
    let mut b = Bus::new();
    b.put(128, 0x12345678);
    for (addr, v) in [
        (0x20, 128),
        (0x24, 0),
        (0x28, 32),
        (0x20, 256),
        (0x24, 0),
        (0x28, 0x80000020),
    ] {
        b.write(0xcc005000 + addr, 4, v)
    }
    assert_eq!(b.read(256, 4), 0x12345678);
    b.pads[0] = Some(Pad {
        buttons: 0x100,
        stick: [23, 45],
        ..Pad::default()
    });
    b.write(0xcc006480, 1, 0x40);
    b.write(0xcc006434, 4, 1);
    assert_eq!(b.read(0xcc006480, 4), 0x0180172d)
}
#[test]
fn audio_dma_is_big_endian_right_first() {
    let mut b = Bus::new();
    b.put(0, 0x0001ffff);
    b.write(0xcc005036, 2, 0x8001);
    b.sound(10125);
    assert_eq!(b.audio, [-1, 1]);
}
#[test]
fn paired_quantization() {
    let mut m = machine(&[0xe0230000, 0xf0230008]);
    m.state.cpu.gpr[3] = 0x1000;
    m.state.cpu.spr[912] = 0x01060106;
    m.state.bus.put(0x1000, 0x80fe0000);
    m.run_cycles(2).unwrap();
    assert_eq!(m.cpu().fpr[1].map(f64::from_bits), [-64.0, -1.0]);
    assert_eq!(m.state.bus.read(0x1008, 2), 0x80fe)
}
#[test]
fn fault_preserves_pc() {
    let mut m = machine(&[0]);
    assert!(m.run_cycles(1).is_err());
    assert_eq!(m.cpu().pc, 0x80003100)
}
#[test]
fn split_execution_and_state_are_exact() {
    let mut m = machine(&[0x38630001, 0x4bfffffc]);
    m.run_cycles(12345).unwrap();
    let mut original = m.save_state();
    m.run_cycles(67891).unwrap();
    let expected = m.save_state();
    m.load_state(&original).unwrap();
    m.run_cycles(1000).unwrap();
    m.run_cycles(66891).unwrap();
    assert!(expected == m.save_state());
    let pc = m.cpu().pc;
    for i in [0, 8, 12, 100] {
        original[i] ^= 1;
        assert!(m.load_state(&original).is_err());
        original[i] ^= 1;
    }
    assert!(m.load_state(&original[..100]).is_err());
    assert_eq!(pc, m.cpu().pc)
}
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn native_matches_interpreter_and_detects_rewrites() {
    let code = [
        0x38630003, 0x1c830005, 0x54852a36, 0x60a60123, 0x6cc71234, 0x7d033a14, 0x91001000,
        0x81201000, 0x7d294278, 0x2c090000, 0x4182ffd8,
    ];
    let mut m = machine(&code);
    let mut reference = machine(&code);
    reference.set_dynarec(false);
    for cycles in [40000, 15000, 321] {
        m.run_cycles(cycles).unwrap();
        reference.run_cycles(cycles).unwrap();
        assert!(m.save_state() == reference.save_state());
        for sys in [&mut m, &mut reference] {
            sys.state.bus.write(0xc0003100, 4, 0x3863ffff)
        }
    }
    assert!(m.take_profile().native_instructions > 40000);
}
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn native_variable_rotate_matches_interpreter() {
    // Exercise wrap-around masks, Rc and destination overlap with RB.
    let code = [
        0x38630001,
        0x64848021,
        (23 << 26) | (4 << 21) | (5 << 16) | (3 << 11) | (27 << 6) | (9 << 1) | 1,
        (23 << 26) | (4 << 21) | (5 << 16) | (5 << 11) | (31 << 1),
        0x4bfffff0,
    ];
    let mut m = machine(&code);
    let mut reference = machine(&code);
    reference.set_dynarec(false);
    for cycles in [40001, 1002, 1001] {
        m.run_cycles(cycles).unwrap();
        reference.run_cycles(cycles).unwrap();
        assert!(m.save_state() == reference.save_state());
    }
    assert!(m.take_profile().native_instructions > 40000);
}
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn native_locked_cache_matches_bus_at_window_edges() {
    // stw, lwz, increment, repeat. The physical low bits alone do not
    // grant access to locked cache. A crossing word must miss entirely.
    let code = [0x90830000, 0x80a30000, 0x38840001, 0x4bfffff4];
    let mut m = machine(&code);
    let mut reference = machine(&code);
    reference.set_dynarec(false);
    for addr in [
        0xe0000000, 0xe0003ffc, 0xe0003ffd, 0xe0004000, 0x20000000, 0xa0000000,
    ] {
        for s in [&mut m, &mut reference] {
            s.state.cpu.gpr[3] = addr;
            s.run_cycles(8000).unwrap();
        }
        assert_eq!(m.state.cpu.gpr, reference.state.cpu.gpr);
        assert!(m.state.bus.locked[..] == reference.state.bus.locked[..]);
    }
    assert!(m.take_profile().native_instructions > 14000);
}
// Native transfers reach Wii MEM2 directly. Spans crossing its end and a
// GameCube without MEM2 must take the bus exactly like the interpreter.
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn native_mem2_transfers_match_interpreter() {
    for (base, wii) in [
        (0x9000_1000u32, true),
        (0x93ff_fff0, true),
        (0x9000_1000, false),
        (0x8000_4000, false),
    ] {
        let lis = |r: u32, v: u32| (15 << 26) | (r << 21) | (v >> 16);
        let ori = |r: u32, v: u32| (24 << 26) | (r << 21) | (r << 16) | (v & 0xffff);
        let code = [
            lis(3, base),
            ori(3, base),
            lis(11, base),
            ori(11, base.wrapping_add(8)),
            0x39000004, // li r8,4
            0x80830000, // lwz r4,0(r3)
            0x38840001, // addi r4,r4,1
            0x90830000, // stw r4,0(r3)
            0x88a30005, // lbz r5,5(r3)
            0x38a50003, // addi r5,r5,3
            0x98a30005, // stb r5,5(r3)
            0xa0c30008, // lhz r6,8(r3)
            0x38c60007, // addi r6,r6,7
            0xb0c3000a, // sth r6,10(r3)
            0xc0230000, // lfs f1,0(r3)
            0xd023000c, // stfs f1,12(r3)
            0x7ce3402e, // lwzx r7,r3,r8
            0x7ce72214, // add r7,r7,r4
            0x7ce3412e, // stwx r7,r3,r8
            0x854b0004, // lwzu r10,4(r11)
            0x396bfffc, // addi r11,r11,-4
            0x7d4a3a14, // add r10,r10,r7
            0x914b0000, // stw r10,0(r11)
            0x7c0b47ec, // dcbz r11,r8
            0x4bffffb4, // b -76
        ];
        let mut m = machine(&code);
        let mut reference = machine(&code);
        reference.set_dynarec(false);
        for sys in [&mut m, &mut reference] {
            sys.state.cpu.msr |= 0x2000;
            if wii {
                // Wii mode fills low memory, including the code at 0x3100.
                sys.state.bus.enable_wii();
                for (i, &w) in code.iter().enumerate() {
                    sys.state.bus.put(0x3100 + i * 4, w)
                }
            }
        }
        for cycles in [40000, 15000, 321, 7777] {
            m.run_cycles(cycles).unwrap();
            reference.run_cycles(cycles).unwrap();
            assert_eq!(m.cpu().gpr, reference.cpu().gpr, "{base:08x} {wii}");
            assert!(m.save_state() == reference.save_state(), "{base:08x} {wii}");
        }
        assert!(
            m.take_profile().native_instructions > 20000,
            "{base:08x} {wii}"
        );
        if wii && base == 0x9000_1000 {
            let mem2 = m.mem2().unwrap();
            assert_ne!(mem2[0x1000..0x1004], [0; 4]);
        }
    }
}
// Runs of plain stores to the write-gather pipe execute inside native code.
// Bytes, FIFO pointers, GX state and cycle-exact stops must match the
// interpreter, including budgets that end in the middle of a run.
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn native_gather_pipe_runs_match_interpreter() {
    let code = [
        0x3c60cc00, // lis r3,0xcc00
        0x60638000, // ori r3,r3,0x8000
        0x38800061, // li r4,0x61 (BP write)
        0x3ca04f00, // lis r5,0x4f00
        0x98830000, // stb r4,0(r3)
        0x90a30000, // stw r5,0(r3)
        0x98830000, // stb r4,0(r3)
        0xd0230000, // stfs f1,0(r3)
        0x98830000, // stb r4,0(r3)
        0xf0430000, // psq_st f2,0(r3),0,0
        0x38a50001, // addi r5,r5,1
        0x4bffffe4, // b -28
    ];
    // No FIFO, a FIFO elsewhere in RAM, and one right behind the code
    // inside the running block's window (stores must stop each time).
    for fifo in [None, Some(0x0010_0000u32), Some(0x0000_3140)] {
        let mut m = machine(&code);
        let mut reference = machine(&code);
        reference.set_dynarec(false);
        for sys in [&mut m, &mut reference] {
            sys.state.cpu.msr |= 0x2000;
            // 2.0f is BP register 0x40; the second lane is four NOPs.
            sys.state.cpu.fpr[1] = [2f64.to_bits(); 2];
            sys.state.cpu.fpr[2] = [2f64.to_bits(), 0f64.to_bits()];
            if let Some(base) = fifo {
                let b = &mut sys.state.bus;
                b.write(0xcc00300c, 4, base);
                b.write(0xcc003010, 4, base + 0xffe0);
                b.write(0xcc003014, 4, base);
            }
        }
        for cycles in [40000, 15000, 321, 7777, 5] {
            m.run_cycles(cycles).unwrap();
            reference.run_cycles(cycles).unwrap();
            assert_eq!(m.cpu().gpr, reference.cpu().gpr, "fifo {fifo:?}");
            assert_eq!(m.cpu().pc, reference.cpu().pc, "fifo {fifo:?}");
            assert!(m.save_state() == reference.save_state(), "fifo {fifo:?}");
        }
        let profile = m.take_profile();
        assert!(profile.interpreted < 10000, "{profile:?}");
        assert!(profile.native_instructions > 20000, "{profile:?}");
    }
}
// Frame pacing loops read the time base and scale it with a high-word
// multiply. Native code must see exactly the interpreter's time base.
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn native_time_base_and_high_multiplies_match_interpreter() {
    let code = [
        0x7c8c42e6, // mftb r4 (TBL)
        0x7cac42a6, // mfspr r5,TBL
        0x7ccd42a6, // mfspr r6,TBU
        0x7ce41816, // mulhwu r7,r4,r3
        0x7d052097, // mulhw. r8,r5,r4
        0x7c633a14, // add r3,r3,r7
        0x38630777, // addi r3,r3,0x777
        0x4bffffe4, // b -28
    ];
    let mut m = machine(&code);
    let mut reference = machine(&code);
    reference.set_dynarec(false);
    for sys in [&mut m, &mut reference] {
        sys.state.cpu.tb_base = 0x0001_2345_ffff_ff00;
    }
    for cycles in [40000, 15000, 321, 7777] {
        m.run_cycles(cycles).unwrap();
        reference.run_cycles(cycles).unwrap();
        assert_eq!(m.cpu().gpr, reference.cpu().gpr);
        assert!(m.save_state() == reference.save_state());
    }
    assert_eq!(m.cpu().gpr[6], 0x0001_2346);
    assert!(m.take_profile().native_instructions > 50000);
}
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn wide_guards_and_forwarded_cr_match_interpreter() {
    // Include a vector tail overlapping the previous load. A register
    // comparison writes CR2 while the branch still consumes CR0.
    let mut code = vec![0x38630001; 15];
    code.extend([
        0x70640001, // andi. r4,r3,1
        0x7d032000, // cmpw cr2,r3,r4
        0x41820008, // beq cr0,+8
        0x38a50001, // addi r5,r5,1
        0x2d830000, // cmpwi cr3,r3,0
        0x408effb0, // bne cr3,-80
    ]);
    let mut m = machine(&code);
    let mut r = machine(&code);
    r.set_dynarec(false);
    for (offset, word) in [(0, 0x38630003), (32, 0x38630005), (76, 0x2d830001)] {
        for sys in [&mut m, &mut r] {
            sys.run_cycles(21000).unwrap();
            sys.state.bus.write(0xc0003100 + offset, 4, word);
            sys.run_cycles(2121).unwrap();
        }
        assert!(m.save_state() == r.save_state());
    }
    assert!(m.take_profile().native_instructions > 50000);
}
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn hot_branches_respect_deadlines() {
    for code in [
        &[0x38630001, 0x2c030000, 0x4082fff8][..],
        &[0x38630001, 0x4200fffc],
    ] {
        let mut m = machine(code);
        let mut other = machine(code);
        other.set_dynarec(false);
        for n in [500, 511, 512, 1025, 16000] {
            m.run_cycles(n).unwrap();
            other.run_cycles(n).unwrap();
            assert_eq!(m.cpu().gpr, other.cpu().gpr);
            assert_eq!(m.cpu().pc, other.cpu().pc);
            assert_eq!(m.cpu().ctr, other.cpu().ctr);
            assert_eq!(m.cpu().cr, other.cpu().cr);
        }
    }
}

#[test]
fn vi_uses_active_lines() {
    let mut m = machine(&[0x48000000]);
    m.state.bus.write(0xcc002000, 2, 0xe06);
    m.run_frame().unwrap();
    assert_eq!(m.framebuffer().2, 448);
}
#[test]
fn fifo_triangle_visible_after_scanout_and_reload() {
    let mut m = machine(&[0x48000000]);
    fifo_triangle(&mut m);
    assert!(m.framebuffer().0[640 * 30 + 30] >> 16 >= 250);
    assert_eq!(m.framebuffer().0[640 * 250 + 250], 0);
    let state = m.save_state();
    m.state.video = video::Scanout::blank();
    m.load_state(&state).unwrap();
    assert!(m.native_preview().0[640 * 30 + 30] >> 16 >= 250);
}
fn fifo_triangle(m: &mut GameCube) {
    let b = &mut m.state.bus;
    b.write(0xcc002002, 2, 1);
    b.write(0xcc00201c, 4, 0x100000);
    b.write(0xcc002048, 2, 0x2828);
    let mut bytes = Vec::new();
    for (reg, val) in [(0x50, 0x2200u32), (0x70, 5 << 14 | 8)] {
        bytes.extend([8, reg]);
        bytes.extend(val.to_be_bytes());
    }
    bytes.extend([0x90, 0, 3]);
    for (x, y) in [(16f32, 16f32), (240., 16.), (16., 240.)] {
        bytes.extend(x.to_be_bytes());
        bytes.extend(y.to_be_bytes());
        bytes.extend([255, 0, 0, 255])
    }
    for bp in [
        0x4a000000u32 | (479 << 10) | 639,
        0x4b008000,
        0x4d000028,
        0x52004000,
        0x45000002,
    ] {
        bytes.push(0x61);
        bytes.extend(bp.to_be_bytes())
    }
    for x in bytes {
        b.write(0xcc008000, 1, x as u32)
    }
    b.drain();
    assert_eq!(b.gx.triangles, 1);
    assert_eq!(b.gx.copies, 1);
    // The field's end completes display copies in guest RAM, without
    // synchronizing the private EFB mirror.
    b.settle(true);
    assert_eq!(b.read(0x100000 + (640 * 30 + 30) * 2, 4), 0x525a52f0);
    b.gx.flush();
    assert_eq!(b.gx.efb[640 * 30 + 30], 0xff0000);
    m.run_frame().unwrap()
}
// `count` identical opaque LEQUAL triangles on pixels 0..8 in one material
// state, then the same display copy as `fifo_triangle`. The batch has coverage
// class 1, which lets scales of 4x and above take the visibility path.
fn fifo_opaque_batch(m: &mut GameCube, count: u32) {
    let b = &mut m.state.bus;
    b.write(0xcc002002, 2, 1);
    b.write(0xcc00201c, 4, 0x100000);
    b.write(0xcc002048, 2, 0x2828);
    let mut bytes = Vec::new();
    for (reg, val) in [(0x50, 0x2200u32), (0x70, 5 << 14 | 8)] {
        bytes.extend([8, reg]);
        bytes.extend(val.to_be_bytes());
    }
    // PE_ZMODE: compare enabled, LEQUAL, depth updates enabled.
    bytes.push(0x61);
    bytes.extend(0x40000017u32.to_be_bytes());
    for _ in 0..count {
        bytes.extend([0x90, 0, 3]);
        for (x, y) in [(0f32, 0f32), (8., 0.), (0., 8.)] {
            bytes.extend(x.to_be_bytes());
            bytes.extend(y.to_be_bytes());
            bytes.extend([255, 0, 0, 255])
        }
    }
    for bp in [
        0x4a000000u32 | (479 << 10) | 639,
        0x4b008000,
        0x4d000028,
        0x52004000,
        0x45000002,
    ] {
        bytes.push(0x61);
        bytes.extend(bp.to_be_bytes())
    }
    for x in bytes {
        b.write(0xcc008000, 1, x as u32)
    }
    b.drain();
    assert_eq!(b.gx.triangles, u64::from(count));
    m.run_frame().unwrap()
}
#[test]
fn tiled_i4_and_tev_replace() {
    let mut g = gx::Gx::new();
    let mut ram = [0; 64];
    g.bp[0x28] = 64;
    g.bp[0x30] = 15;
    g.bp[0x31] = 7;
    g.bp[0x88] = 15 | (7 << 10);
    g.bp[0xc0] = 0x88fff;
    ram[0] = 0xa1;
    ram[32] = 0xf0;
    let mat = material::Material::new(&g, &ram);
    assert_eq!(mat.shade([0., 0.], [0; 4], 0), 0xaaaaaa);
    assert_eq!(mat.shade([0.0625, 0.], [0; 4], 0), 0x111111);
    assert_eq!(mat.shade([0.5, 0.], [0; 4], 0), 0xffffff);
}
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn polling_stops_on_memory_change_and_mmio_is_observed() {
    let mut m = machine(&[0x80640000, 0x2c030000, 0x4182fff8, 0x48000000]);
    m.state.cpu.gpr[4] = 0xc0000100;
    m.run_cycles(100_002).unwrap();
    assert!(m.take_profile().idle_cycles > 80000);
    m.state.cpu.gpr[4] = 0xcc003000;
    m.run_cycles(3).unwrap();
    assert_eq!(m.cpu().gpr[3], 0x10000);
    assert_eq!(m.cpu().pc, 0x8000310c);
}
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn dependent_load_cannot_skip() {
    let mut m = machine(&[0x80630000, 0x2c030000, 0x4082fff8, 0x48000000]);
    m.state.cpu.gpr[3] = 0x10000;
    for i in 0..1000 {
        m.state.bus.put(0x10000 + 4 * i, 0x10004 + 4 * i as u32)
    }
    m.run_cycles(3000).unwrap();
    assert_eq!(m.cpu().gpr[3], 0x10000 + 4000);
    assert_eq!(m.take_profile().idle_cycles, 0);
}
#[test]
fn state_at_fault_boundary_round_trips() {
    let mut m = machine(&[0]);
    assert!(m.run_frame().is_err());
    let s = m.save_state();
    m.load_state(&s).unwrap();
    assert!(m.run_frame().is_err());
    assert!(s == m.save_state());
}
#[cfg(feature = "host-gpu")]
#[test]
#[ignore = "requires a GPU"]
fn gpu_handles_scale_changes_during_startup() {
    let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
    let mut m = machine(&[0x48000000]);
    m.run_frame().unwrap();
    let s = m.save_state();
    m.set_renderer_gpu(true);
    m.set_scale(4);
    m.set_scale(2);
    let limit = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while m.framebuffer().1 != 1280 {
        m.poll_picture();
        assert!(
            m.gpu_active() && std::time::Instant::now() < limit,
            "{}",
            m.gpu_note()
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(m.framebuffer().2, 960);
    assert!(s == m.save_state());
    m.set_renderer_gpu(false);
    assert_eq!(m.framebuffer().1, 640)
}
#[test]
fn blend_and_flat_tev() {
    let mut g = gx::Gx::new();
    g.bp[0xc0] = 0x8fff2;
    g.tev[2] = 0x23;
    g.tev[3] = 0x45067;
    assert_eq!(material::Material::new(&g, &[]).flat(), Some(0x234567));
    g.bp[0xc0] = 0x88fff;
    g.bp[0xc1] = 0x8ff80; // Pass the initial PREV alpha through D.
    g.tev[0] = 128 << 12;
    g.bp[0x41] = 0x4a9; // Source-alpha blending with color writes enabled.
    assert_eq!(
        material::Material::new(&g, &[]).shade([0.; 2], [0; 4], 0xff0000),
        0xff8080
    );
}
#[test]
fn task_payload_is_never_another_header() {
    let mut b = Bus::new();
    for v in [2u32, 0x81000040, 5, 1, 0x82000000] {
        b.write(0xcc005000, 2, v >> 16);
        b.write(0xcc005002, 2, v)
    }
    assert_eq!(b.reg(0x5004), 0xdcd10004);
    b.read(0xcc005006, 2);
    assert_eq!(b.reg(0x5004), 0xf3558200)
}
#[test]
fn dma_32k_advances_two_frames_in_three_output_samples() {
    let mut b = Bus::new();
    b.put(0, 0x00010002);
    b.put(4, 0x00040005);
    b.put(8, 0x00070008);
    b.write(0xcc006c00, 4, 0x40);
    b.write(0xcc005036, 2, 0x8001);
    b.sound(30375);
    assert_eq!(b.audio, [2, 1, 4, 3, 6, 5]);
    assert_eq!(b.half(0x503a), 0);
}
#[test]
fn afc_mailbox_mixes_and_replays() {
    let mut m = machine(&[0x48000000]);
    let b = &mut m.state.bus;
    let send = |b: &mut Bus, n: u32| {
        b.write(0xcc005000, 2, n >> 16);
        b.write(0xcc005002, 2, n)
    };
    for n in [
        4, 0x81000040, 0x80001000, 0, 0x80002000, 3, 0x82027fff, 0x80007000, 0x80008000,
    ] {
        send(b, n)
    }
    for (i, n) in [
        (0, 1),
        (2, 4096),
        (4, 1),
        (8, 0xd60),
        (9, 0x4000),
        (12, 0xdc0),
        (13, 0x2000),
        (0x80, 9),
        (0x81, 1),
        (0x8b, 16),
    ] {
        b.write(0x1000 + i * 2, 2, n)
    }
    std::sync::Arc::make_mut(&mut b.aram)[..9].fill(0x11);
    std::sync::Arc::make_mut(&mut b.aram)[0] = 0xa0;
    let mask = [0, 0x8000, 0, 0x10000, 0, 0x20000, 0, 0x30000];
    for n in mask {
        send(b, n)
    }
    assert_eq!(b.read(0x7000 + 158, 2), 511);
    assert_eq!(b.read(0x8000 + 158, 2), 255);
    assert_eq!(b.read(0x1008, 2), 0);
    let state = m.save_state();
    for n in mask {
        send(&mut m.state.bus, n)
    }
    let expected = m.save_state();
    m.load_state(&state).unwrap();
    for n in mask {
        send(&mut m.state.bus, n)
    }
    assert!(m.save_state() == expected);
}
#[test]
fn cmpr_subblocks_and_selectors() {
    let mut g = gx::Gx::new();
    let mut ram = [0; 32];
    g.bp[0x28] = 64;
    g.bp[0x30] = 7;
    g.bp[0x31] = 7;
    g.bp[0x88] = 7 | (7 << 10) | (14 << 20);
    g.bp[0xc0] = 0x88fff;
    ram[..5].copy_from_slice(&[0xf8, 0, 0, 31, 0x1b]);
    ram[8] = 7;
    ram[9] = 224;
    let mat = material::Material::new(&g, &ram);
    assert_eq!(mat.shade([0., 0.], [0; 4], 0), 0xff0000);
    assert_eq!(mat.shade([0.125, 0.], [0; 4], 0), 0xff);
    assert_eq!(mat.shade([0.5, 0.], [0; 4], 0), 0xff00);
}

#[test]
fn ps_muls0_uses_f0_as_scalar() {
    let mut m = machine(&[4 << 26 | 2 << 21 | 1 << 16 | 12 << 1]);
    m.state.cpu.fpr[0] = [2.0f64.to_bits(), 7.0f64.to_bits()];
    m.state.cpu.fpr[1] = [3.0f64.to_bits(), 4.0f64.to_bits()];
    m.run_cycles(1).unwrap();
    assert_eq!(m.cpu().fpr[2].map(f64::from_bits), [6., 8.]);
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn native_float_transfers_arithmetic_and_lr() {
    let code = [
        0xc0201200,
        0xc8401208, // lfs, lfd
        59 << 26 | 3 << 21 | 1 << 16 | 2 << 6 | 25 << 1,
        63 << 26 | 4 << 21 | 3 << 16 | 2 << 11 | 21 << 1,
        0xd0601210,
        0xd8801218,
        0x7ca802a6,
        0x7ca803a6,
        0x4e800020,
    ];
    let mut m = machine(&code);
    let mut r = machine(&code);
    r.set_dynarec(false);
    for s in [&mut m, &mut r] {
        s.state.cpu.lr = 0x80003100;
        s.state.bus.put(0x1200, 1.7f32.to_bits());
        s.state.bus.ram[0x1208..0x1210].copy_from_slice(&(-2.123f64).to_be_bytes());
        s.run_cycles(50000).unwrap()
    }
    assert!(m.take_profile().native_instructions > 40000);
    assert!(m.save_state() == r.save_state())
}
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn guarded_transfer_run_rechecks_a_replaced_base_and_instruction() {
    // Decreasing offsets, an aliased store/load and a new base in r4.
    let words = [
        0x90640000, 0x90a4000c, 0x80c4000c, 0x90c40004, 0x80840008, 0x80e40010, 0x38802000,
        0x4bffffe4,
    ];
    let mut m = machine(&words);
    let mut r = machine(&words);
    r.set_dynarec(false);
    for s in [&mut m, &mut r] {
        s.state.cpu.gpr[3] = 0x1234;
        s.state.cpu.gpr[4] = 0x2000;
        s.state.cpu.gpr[5] = 0x90840010;
        s.state.bus.put(0x2008, 0xc0002400);
        s.state.bus.put(0x2410, 0x76543210);
        s.run_cycles(16000).unwrap();
        assert_eq!(s.cpu().gpr[7], 0x76543210);
        // Hit the end of RAM mid-run. Earlier stores must still retire.
        s.state.cpu.gpr[4] = 0x80000000 + (RAM as u32) - 8;
        s.run_cycles(8).unwrap();
        assert_eq!(&s.state.bus.ram[RAM - 8..RAM - 4], &0x1234u32.to_be_bytes());
        // The second store rewrites a later instruction through an alias.
        s.state.cpu.gpr[3] = words[0];
        s.state.cpu.gpr[4] = 0xc0003100;
        s.run_cycles(8).unwrap();
        assert_eq!(s.state.bus.read(0x3110, 4), 0xc0003100);
    }
    assert!(m.take_profile().native_instructions > 14000);
    assert!(m.save_state() == r.save_state());
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn store_alias_exits_before_modified_instruction() {
    let mut m = machine(&[0x90640000, 0x38a50001, 0x4bfffff8]);
    m.state.cpu.gpr[3] = 0x38a50005;
    m.state.cpu.gpr[4] = 0xc0002000;
    m.run_cycles(30000).unwrap();
    assert!(m.take_profile().native_instructions > 25000);
    m.state.cpu.gpr[4] = 0xc0003104;
    m.run_cycles(3).unwrap();
    assert_eq!(m.cpu().gpr[5], 10005);
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn paired_native_gqr_guard_and_fused_arithmetic() {
    let code = [
        0xe0200200,
        0xe0408208,
        4 << 26 | 3 << 21 | 1 << 16 | 1 << 11 | 2 << 6 | 29 << 1,
        4 << 26 | 4 << 21 | 3 << 16 | 2 << 6 | 13 << 1,
        4 << 26 | 5 << 21 | 3 << 16 | 4 << 11 | 592 << 1,
        0xf0a00210,
        0xf0608218,
        0x4bffffe4,
    ];
    let mut m = machine(&code);
    let mut r = machine(&code);
    r.set_dynarec(false);
    for s in [&mut m, &mut r] {
        for (i, v) in [0.7f32, 1.3, -1.7].iter().enumerate() {
            s.state.bus.put(0x200 + 4 * i, v.to_bits())
        }
        s.run_cycles(40000).unwrap()
    }
    assert!(m.take_profile().native_instructions > 25000);
    assert_eq!(
        m.cpu().fpr[..6]
            .iter()
            .map(|x| x.map(f64::from_bits))
            .collect::<Vec<_>>(),
        r.cpu().fpr[..6]
            .iter()
            .map(|x| x.map(f64::from_bits))
            .collect::<Vec<_>>()
    );
    assert_eq!(m.state.bus.ram[0x210..0x21c], r.state.bus.ram[0x210..0x21c]);
    assert!(m.save_state() == r.save_state());
    for s in [&mut m, &mut r] {
        s.state.cpu.spr[912] = 0x00040004;
        s.run_cycles(1000).unwrap();
    }
    assert!(m.save_state() == r.save_state())
}

#[test]
fn paired_gather_respects_packet_and_ring_boundaries() {
    let mut a = Bus::new();
    let mut b = Bus::new();
    for bus in [&mut a, &mut b] {
        bus.write(0xcc00300c, 4, 0x1000);
        bus.write(0xcc003010, 4, 0x103c);
        bus.write(0xcc000002, 2, 16);
    }
    for start in [0x1000, 0x1036, 0x103a] {
        for bus in [&mut a, &mut b] {
            bus.write(0xcc003014, 4, start);
            bus.write(0xcc008000, 1, 0x10);
            bus.write(0xcc008000, 4, 0x00010024);
        }
        a.write_pair(0xcc008000, 0x41424344, 0x45464748);
        b.write(0xcc008000, 4, 0x41424344);
        b.write(0xcc008004, 4, 0x45464748);
        a.drain();
        b.drain();
        assert_eq!(a.io, b.io);
        assert_eq!(a.last_io, b.last_io);
        assert_eq!(a.gx.xf[0x25], 0x45464748);
        assert_eq!(a.gx.xf, b.gx.xf);
        assert_eq!(a.ram[0x1000..0x1040], b.ram[0x1000..0x1040]);
    }
    a.write_pair(0xcc008000, 0x61471234, 0x56000000);
    b.write(0xcc008000, 4, 0x61471234);
    b.write(0xcc008004, 4, 0x56000000);
    a.drain();
    b.drain();
    // The first token, then the one in the second half.
    for b in [&mut a, &mut b] {
        for _ in 0..8 {
            b.cycles += 4096;
            b.tick();
        }
    }
    assert_eq!(a.half(0x100e), 0x3456);
    assert_eq!(a.io, b.io);
}
#[test]
fn the_end_of_drawing_waits_until_the_program_is_ready() {
    let mut b = Bus::new();
    b.cycles = 1 << 20;
    b.write(0xcc003004, 4, 0x600);
    b.write(0xcc00100a, 2, 3);
    b.write(0xcc008000, 1, 0x61);
    b.write(0xcc008000, 4, 0x45000002);
    b.write(0xcc008000, 1, 0x61);
    b.write(0xcc008000, 4, 0x47000012);
    for _ in 0..8 {
        b.write(0xcc008000, 4, 0);
    }
    b.drain();
    assert!(!b.irq && b.half(0x100a) == 3 && b.poll_limit() > b.cycles);
    // A handler that is registered now is not too late.
    b.cycles += 512;
    b.tick();
    assert!(!b.irq && b.half(0x100e) == 0);
    // A state has them as well.
    b.suspend();
    let saved = bincode::serialize(&b).unwrap();
    let mut copy: Bus = bincode::deserialize(&saved).unwrap();
    for b in [&mut b, &mut copy] {
        for _ in 0..4 {
            b.tick();
            b.cycles += 1024;
        }
        // The handler of the first one does not take the second one away.
        assert!(b.irq && b.half(0x100a) == 11 && b.half(0x100e) == 0);
        b.write(0xcc00100a, 2, 15);
        assert!(!b.irq);
        b.tick();
        assert!(b.irq && b.half(0x100a) == 7 && b.half(0x100e) == 0x12);
        // Not even one that never answers can stop it for ever.
        b.gx.finish = true;
        b.tick();
        b.cycles += 5000;
        b.tick();
        assert_eq!(b.half(0x100a), 7);
        b.cycles += 10000;
        b.tick();
        assert_eq!(b.half(0x100a), 15);
    }
}
#[test]
fn fifo_wraps_on_the_last_cache_line() {
    let mut b = Bus::new();
    b.write(0xcc00300c, 4, 0x1000);
    b.write(0xcc003010, 4, 0x103c);
    b.write(0xcc003014, 4, 0x103e);
    b.write(0xcc008000, 4, 0x11223344);
    b.drain();
    assert_eq!(b.reg(0x3014), 0x1002);
    assert_eq!(b.read(0x103e, 2), 0x1122);
    assert_eq!(b.read(0x1000, 2), 0x3344);
    assert_eq!(b.gx.bytes, 0)
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn direct_link_reports_callee_pc_on_guard_exit() {
    let code = [0x38630001, 0x48000004, 0xc0200200, 0x4bfffff4];
    let mut m = machine(&code);
    m.run_cycles(40000).unwrap();
    assert!(m.take_profile().native_instructions > 30000);
    // FPU unavailable in the second block. The exception must identify
    // the load even though the direct edge never left translated code.
    m.state.cpu.pc = 0x80003100;
    m.state.cpu.msr &= !0x2000;
    m.run_cycles(3).unwrap();
    assert_eq!(m.cpu().spr[26], 0x80003108);
    // Now replace the load through RAM and branch to the stale entry.
    m.state.cpu.msr |= 0x2000;
    m.state.cpu.pc = 0x80003100;
    m.state.bus.put(0x3108, 0x38a00025);
    m.run_cycles(4).unwrap();
    assert_eq!(m.cpu().gpr[5], 37);
    assert_eq!(m.cpu().pc, 0x80003100);
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn packed_blocks_keep_local_branches_and_detect_rewrites() {
    let mut code = Vec::new();
    for i in 0..96 {
        code.push(0x38630001 + i);
        code.push(0x48000004)
    }
    *code.last_mut().unwrap() = 0x48000000 | ((-(191i32 * 4)) as u32 & 0x03fffffc);
    let mut m = machine(&code);
    let mut r = machine(&code);
    r.set_dynarec(false);
    for s in [&mut m, &mut r] {
        s.run_cycles(100000).unwrap();
        s.run_cycles(40000).unwrap();
        s.state.bus.put(0x3100 + 8 * 60, 0x3863ffff);
        s.run_cycles(15000).unwrap();
    }
    assert!(m.take_profile().native_instructions > 90000);
    assert!(m.save_state() == r.save_state())
}

#[test]
fn presentation_is_not_guest_state() {
    let mut m = machine(&[0x48000000]);
    m.state.video.pairs[1] = 0xeb80eb80;
    let original = m.native_preview().0.to_vec();
    let state = m.save_state();
    m.set_present_opts(PresentOpts {
        anti_alias: true,
        sharpness: 0,
        deinterlace: Deinterlace::Adaptive,
        ..Default::default()
    });
    m.set_scale(8);
    assert_eq!(m.scale(), 8);
    let filtered = m.framebuffer().0.to_vec();
    assert!(filtered != original);
    assert!(m.save_state() == state);
    m.run_frame().unwrap();
    m.load_state(&state).unwrap();
    assert_eq!(m.scale(), 8);
    assert!(m.present_opts().anti_alias);
    assert!(m.native_preview().0 == original);
    assert!(m.framebuffer().0 == filtered);
    m.set_scale(9);
    assert_eq!(m.scale(), 8);
    m.set_scale(5);
    assert_eq!(m.scale(), 5);
    m.set_scale(0);
    assert_eq!(m.scale(), 1)
}

#[test]
fn packed_sync_waits_for_strobe_and_survives_reload() {
    let mut m = machine(&[0x48000000]);
    let send = |b: &mut Bus, n: u32| {
        b.write(0xcc005000, 2, n >> 16);
        b.write(0xcc005002, 2, n);
    };
    let b = &mut m.state.bus;
    for n in [3, 0x82027fff, 0x80007000, 0x80008000, 0] {
        send(b, n)
    }
    b.write(0xcc00500a, 2, 0x152);
    send(b, 0x80000000);
    send(b, 0);
    assert_eq!(b.mixer.mixed, 0);
    let s = m.save_state();
    m.load_state(&s).unwrap();
    m.run_cycles(256).unwrap();
    let b = &mut m.state.bus;
    assert_eq!(b.mixer.mixed, 1);
    assert_eq!(b.reg(0x5004), 0xdcd10004);
    for group in 0..4 {
        send(b, 0);
        b.write(0xcc00500a, 2, 0x152);
        send(b, group << 16);
        assert_eq!(b.mixer.mixed, 1 + u64::from(group == 3))
    }
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn linked_target_revalidates_after_store_through_alias() {
    // stw r4,0(r5) / branch / addi r3,r3,1 / branch back
    let mut m = machine(&[0x90850000, 0x48000004, 0x38630001, 0x4bfffff4]);
    m.state.cpu.gpr[5] = 0xc0004000;
    m.state.cpu.gpr[4] = 0x38630002;
    m.run_cycles(8192).unwrap();
    m.take_profile();
    m.run_cycles(256).unwrap();
    assert_eq!(m.take_profile().dispatches, 1);
    m.state.cpu.gpr[5] = 0xc0003108;
    let old = m.cpu().gpr[3];
    m.run_cycles(4).unwrap();
    assert_eq!(m.cpu().gpr[3], old + 2)
}

#[test]
fn cp_breakpoint_latches_until_disarmed() {
    let mut b = Bus::new();
    b.write(0xcc003004, 4, 0x800);
    b.write(0xcc00300c, 4, 0x10000);
    b.write(0xcc003010, 4, 0x10040);
    b.write(0xcc003014, 4, 0x1005e);
    b.write(0xcc00003e, 2, 1);
    b.write(0xcc00003c, 2, 1);
    b.write(0xcc000002, 2, 0x37);
    assert!(!b.irq);
    b.write(0xcc008000, 4, 0);
    assert_eq!(b.reg(0x3014), 0x10000);
    b.drain();
    assert_eq!(b.reg(0x3014), 0x10002);
    assert_ne!(b.half(0) & 16, 0);
    assert!(b.irq);
    b.write(0xcc000002, 2, 0x15);
    assert!(!b.irq);
    b.write(0xcc00003c, 2, 2);
    b.write(0xcc000002, 2, 0x36);
    assert!(!b.irq);
    b.write(0xcc000002, 2, 0x37);
    assert!(b.irq);
    // Bytes that wait in the write gather pipe do not move the hardware's pointer, which
    // is where a game puts the next breakpoint.
    b.write(0xcc000002, 2, 0x15);
    b.write(0xcc003010, 4, 0x103e0);
    b.write(0xcc003014, 4, 0x10064);
    b.write(0xcc00003c, 2, 0x60);
    b.write(0xcc000002, 2, 0x37);
    assert!(b.irq)
}

/// Commands behind a breakpoint stay in the FIFO until the program takes it away or
/// moves it. A program that prepares the next picture relies on that.
#[test]
fn the_command_processor_stops_at_a_breakpoint() {
    let token = |b: &mut Bus, value: u32| {
        b.write(0xcc008000, 1, 0x61);
        b.write(0xcc008000, 4, 0x47000000 | value);
        // Filled up to a burst, as after a flush.
        for _ in 0..27 {
            b.write(0xcc008000, 1, 0)
        }
    };
    let seen = |b: &mut Bus| {
        b.drain();
        let token = b.gx.token.take();
        token.or_else(|| {
            let all: Vec<_> = std::mem::take(&mut b.signals).into_iter().collect();
            all.last().and_then(|s| s.1)
        })
    };
    let pointers = |b: &mut Bus| {
        let mut pair = |i: u32| b.read(0xcc000000 + i, 2) | b.read(0xcc000002 + i, 2) << 16;
        [pair(0x30), pair(0x34), pair(0x38)]
    };
    let breakpoint = |b: &mut Bus, at: u32| {
        b.write(0xcc000002, 2, 0x14);
        b.write(0xcc00003c, 2, at & 0xffff);
        b.write(0xcc00003e, 2, at >> 16);
        b.write(0xcc000002, 2, 0x36);
        b.write(0xcc000002, 2, 0x37);
    };
    let mut b = Bus::new();
    b.write(0xcc003004, 4, 0x800);
    b.write(0xcc00300c, 4, 0x10000);
    b.write(0xcc003010, 4, 0x1007c);
    b.write(0xcc003014, 4, 0x10000);
    for (i, v) in [(0x20, 0), (0x22, 1), (0x24, 0x7c), (0x26, 1), (2, 0x15)] {
        b.write(0xcc000000 + i, 2, v);
    }
    token(&mut b, 1);
    assert_eq!(seen(&mut b), Some(1));
    assert_eq!(pointers(&mut b), [0, 0x10020, 0x10020]);
    // The end of a picture. It is reached at once.
    breakpoint(&mut b, 0x10020);
    assert!(b.irq);
    // The program takes note of that, but the breakpoint stays.
    b.write(0xcc000002, 2, 0x17);
    assert!(!b.irq);
    token(&mut b, 2);
    token(&mut b, 3);
    token(&mut b, 4);
    assert_eq!(seen(&mut b), None);
    assert_eq!(pointers(&mut b), [0x60, 0x10000, 0x10020]);
    // Moved by two pictures, it lets two pass, and the third over the end of the buffer.
    breakpoint(&mut b, 0x10060);
    assert!(b.irq);
    assert_eq!(seen(&mut b), Some(3));
    assert_eq!(pointers(&mut b), [0x20, 0x10000, 0x10060]);
    token(&mut b, 5);
    assert_eq!(seen(&mut b), None);
    b.write(0xcc000002, 2, 0x15);
    assert!(!b.irq);
    assert_eq!(seen(&mut b), Some(5));
    assert_eq!(pointers(&mut b), [0, 0x10020, 0x10020]);
    // In the middle of what comes at once.
    breakpoint(&mut b, 0x10040);
    assert!(!b.irq);
    token(&mut b, 6);
    token(&mut b, 7);
    assert_eq!(seen(&mut b), Some(6));
    assert!(b.irq);
}

#[cfg(feature = "host-gpu")]
fn wait_for_scale(m: &mut GameCube, scale: u32) {
    // These single-draw fixtures require the enhanced path on their first
    // draw. The startup test exercises the nonblocking path independently.
    m.set_scale(scale);
    let start = std::time::Instant::now();
    while !m.scale_shaders_ready() {
        m.poll_picture();
        assert!(
            m.gpu_active() && start.elapsed().as_secs() < 30,
            "{}",
            m.gpu_note()
        );
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}
#[cfg(feature = "host-gpu")]
#[test]
#[ignore = "requires a GPU"]
fn scaled_triangle_covers_subpixels_and_preserves_state() {
    let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
    let mut m = machine(&[0x48000000]);
    let initial = m.save_state();
    fifo_triangle(&mut m);
    let reference = m.save_state();
    m.set_renderer_gpu(true);
    let start = std::time::Instant::now();
    while !m.raster_ready() {
        m.poll_picture();
        assert!(
            m.gpu_active() && start.elapsed().as_secs() < 30,
            "{}",
            m.gpu_note()
        )
    }
    for k in 2..=crate::video::MAX_SCALE {
        wait_for_scale(&mut m, k);
        m.set_present_opts(PresentOpts {
            smooth: false,
            ..Default::default()
        });
        m.load_state(&initial).unwrap();
        fifo_triangle(&mut m);
        m.refresh_picture();
        let k = k as usize;
        while m.framebuffer().1 != 640 * k {
            m.poll_picture();
            assert!(
                m.gpu_active() && start.elapsed().as_secs() < 60,
                "{}",
                m.gpu_note()
            )
        }
        // The subpixel colors below are only available from the enhanced
        // target. Devices that cannot allocate it present the native frame.
        let engine = m.state.bus.gx.engine.as_ref().unwrap();
        if engine.max_scale() >= k as u32 {
            assert!(
                engine.scanout(&m.state.video).is_some(),
                "missing enhanced {}x target",
                k
            );
        }
        let (pixels, w, _) = m.framebuffer();
        let row = 127 * k * w + 128 * k;
        assert_eq!(pixels[row], 0xff0000);
        assert_eq!(pixels[row + (k - 1) * (w + 1)], 0);
        assert!(m.save_state() == reference);
        m.state.bus.ram[0x100000] ^= 1;
        m.run_frame().unwrap();
        assert!(
            m.state
                .bus
                .gx
                .engine
                .as_ref()
                .unwrap()
                .scanout(&m.state.video)
                .is_none()
        );
    }
}

#[cfg(feature = "host-gpu")]
#[test]
#[ignore = "requires a GPU"]
fn high_scale_visibility_path_covers_5x_to_8x() {
    let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
    let mut m = machine(&[0x48000000]);
    let initial = m.save_state();
    fifo_opaque_batch(&mut m, 1024);
    let reference = m.save_state();
    m.set_renderer_gpu(true);
    let start = std::time::Instant::now();
    while m.state.bus.gx.engine.is_none() {
        m.poll_picture();
        assert!(
            m.gpu_active() && start.elapsed().as_secs() < 30,
            "{}",
            m.gpu_note()
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    for k in [5, 8] {
        wait_for_scale(&mut m, k);
        m.set_present_opts(PresentOpts {
            smooth: false,
            ..Default::default()
        });
        m.load_state(&initial).unwrap();
        let before = m.state.bus.gx.engine.as_ref().unwrap().hardware_triangles;
        fifo_opaque_batch(&mut m, 1024);
        m.refresh_picture();
        let supported = m.state.bus.gx.engine.as_ref().unwrap().max_scale();
        while m.framebuffer().1 != 640 * k as usize {
            m.poll_picture();
            assert!(
                m.gpu_active() && start.elapsed().as_secs() < 60,
                "{}",
                m.gpu_note()
            )
        }
        let engine = m.state.bus.gx.engine.as_ref().unwrap();
        assert!(!engine.failed, "{:?}", engine.fault);
        println!("scale {k}x: enhanced ceiling {supported}x");
        if supported >= k {
            assert_eq!(engine.hardware_triangles - before, 1024);
            let (pixels, w, _) = m.framebuffer();
            assert_eq!(pixels[w + 1], 0xff0000);
            let far = 12 * k as usize;
            assert_eq!(pixels[far * w + far], 0);
            assert!(engine.scanout(&m.state.video).is_some());
        } else {
            assert!(engine.scale_note().is_some());
            assert!(engine.scanout(&m.state.video).is_none());
        }
        assert!(m.save_state() == reference);
    }
    m.set_renderer_gpu(false);
}

// The IPL builds each XFB from two display copies, the lower band copied
// from the top of the EFB after the upper one. Scaled output must compose
// both bands instead of falling back to the native picture.
#[cfg(feature = "host-gpu")]
#[test]
#[ignore = "requires a GPU"]
fn banded_display_copies_compose_one_enhanced_picture() {
    let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
    let mut m = machine(&[0x48000000]);
    m.set_renderer_gpu(true);
    let start = std::time::Instant::now();
    while !m.raster_ready() {
        m.poll_picture();
        assert!(
            m.gpu_active() && start.elapsed().as_secs() < 30,
            "{}",
            m.gpu_note()
        )
    }
    let k = 2;
    wait_for_scale(&mut m, k as u32);
    m.set_present_opts(PresentOpts {
        smooth: false,
        ..Default::default()
    });
    let b = &mut m.state.bus;
    b.write(0xcc002002, 2, 1);
    b.write(0xcc00201c, 4, 0x100000);
    b.write(0xcc002048, 2, 0x2828);
    let mut bytes = Vec::new();
    for (reg, val) in [(0x50, 0x2200u32), (0x70, 5 << 14 | 8)] {
        bytes.extend([8, reg]);
        bytes.extend(val.to_be_bytes());
    }
    // Red upper band to XFB rows 0..240, then green lower band from the
    // same EFB rows to XFB rows 240..480 (1280 bytes per row).
    for (color, dest) in [
        ([255, 0, 0, 255], 0x100000u32),
        ([0, 255, 0, 255], 0x100000 + 240 * 1280),
    ] {
        bytes.extend([0x90, 0, 3]);
        for (x, y) in [(16f32, 16f32), (240., 16.), (16., 240.)] {
            bytes.extend(x.to_be_bytes());
            bytes.extend(y.to_be_bytes());
            bytes.extend(color)
        }
        for bp in [
            0x4a000000u32 | (239 << 10) | 639,
            0x4b000000 | dest >> 5,
            0x4d000028,
            0x52004000,
            0x45000002,
        ] {
            bytes.push(0x61);
            bytes.extend(bp.to_be_bytes())
        }
    }
    for x in bytes {
        b.write(0xcc008000, 1, x as u32)
    }
    b.drain();
    assert_eq!(b.gx.copies, 2);
    m.run_frame().unwrap();
    m.refresh_picture();
    while m.framebuffer().1 != 640 * k {
        m.poll_picture();
        assert!(
            m.gpu_active() && start.elapsed().as_secs() < 60,
            "{}",
            m.gpu_note()
        )
    }
    let engine = m.state.bus.gx.engine.as_ref().unwrap();
    assert!(
        engine.scanout(&m.state.video).is_some(),
        "bands not composed"
    );
    let (pixels, w, _) = m.framebuffer();
    assert_eq!(pixels[30 * k * w + 30 * k], 0xff0000);
    assert_eq!(pixels[270 * k * w + 30 * k], 0x00ff00);
    assert_eq!(pixels[250 * k * w + 250 * k], 0);
    m.set_renderer_gpu(false);
}

#[cfg(feature = "host-gpu")]
#[test]
#[ignore = "requires a GPU"]
fn limited_device_falls_back_cleanly_at_8x() {
    let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .unwrap();
    let caps = adapter.limits();
    println!(
        "adapter {} supports: storage binding {} buffer {} texture {}",
        adapter.get_info().name,
        caps.max_storage_buffer_binding_size,
        caps.max_buffer_size,
        caps.max_texture_dimension_2d
    );
    // Room for the color plane of a display copy at 7x, but not at 8x.
    let limit = 80 << 20;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: wgpu::Limits {
            max_storage_buffer_binding_size: limit,
            ..Default::default()
        },
        ..Default::default()
    }))
    .unwrap();
    let limits = device.limits();
    let binding = u64::from(limits.max_storage_buffer_binding_size);
    let bytes = |k: u32| 640u64 * 528 * 4 * u64::from(k) * u64::from(k);
    let ceiling = (2..=crate::video::MAX_SCALE)
        .rev()
        .find(|&k| {
            bytes(k) <= binding
                && bytes(k) <= limits.max_buffer_size
                && 640 * k <= limits.max_texture_dimension_2d
                && 528 * k <= limits.max_texture_dimension_2d
        })
        .unwrap_or(1);
    assert_eq!(ceiling, 7, "these limits allow 7x and refuse 8x");
    println!(
        "limits: storage binding {binding} buffer {} texture {}",
        limits.max_buffer_size, limits.max_texture_dimension_2d
    );
    let mut m = machine(&[0x48000000]);
    m.set_gpu_device(&device, &queue);
    assert_eq!(m.state.bus.gx.engine.as_ref().unwrap().max_scale(), 7);
    m.set_scale(8);
    fifo_triangle(&mut m);
    assert!(m.gpu_active());
    let engine = m.state.bus.gx.engine.as_ref().unwrap();
    assert!(!engine.failed, "{:?}", engine.fault);
    assert!(engine.scanout(&m.state.video).is_none());
    assert!(m.gpu_note().contains("up to 7x"), "{}", m.gpu_note());
    // The shared texture still presents the native frame at the requested 8x.
    let texture = m.gpu_texture().unwrap();
    assert_eq!((texture.width(), texture.height()), (640 * 8, 480 * 8));
    let (pixels, w, _) = m.direct_snapshot().unwrap().unwrap();
    assert!(pixels[30 * 8 * w + 30 * 8] >> 16 >= 250);
    assert_eq!(pixels[250 * 8 * w + 250 * 8], 0);
    m.set_renderer_gpu(false);
}

#[test]
fn palette_upload_freezes_indices_and_restores_with_state() {
    let mut m = machine(&[0x48000000]);
    let b = &mut m.state.bus;
    b.put(32, 0xf80007e0);
    for cmd in [0x64000001, 0x65000402] {
        b.write(0xcc008000, 1, 0x61);
        b.write(0xcc008000, 4, cmd);
    }
    b.drain();
    b.put(32, 0);
    b.gx.bp[0x28] = 64;
    b.gx.bp[0x98] = 0x402;
    b.gx.bp[0x30] = 7;
    b.gx.bp[0x88] = 8 << 20 | 7;
    b.gx.bp[0xc0] = 0x88fff;
    let state = m.save_state();
    m.state.bus.gx.tlut.fill(0);
    m.load_state(&state).unwrap();
    let mut ram = [0; 32];
    ram[0] = 1;
    let g = &mut m.state.bus.gx;
    let mat = material::Material::new(g, &ram);
    assert_eq!(mat.shade([0., 0.], [0; 4], 0), 0xff0000);
    assert_eq!(mat.shade([0.125, 0.], [0; 4], 0), 0xff00);
    g.bp[0x88] = 9 << 20;
    assert_eq!(
        material::Material::new(g, &ram).shade([0.; 2], [0; 4], 0),
        0xff00
    );
    ram[..2].copy_from_slice(&0xc001u16.to_be_bytes());
    g.bp[0x88] = 10 << 20;
    assert_eq!(
        material::Material::new(g, &ram).shade([0.; 2], [0; 4], 0),
        0xff00
    )
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn native_carry_compare_and_conditional_return() {
    // subfic, addic, addic., cmpwi, beqlr, unconditional loop
    let program = [
        0x2063fff8, 0x3083ffff, 0x34a40009, 0x2c050001, 0x4d820020, 0x4bffffec,
    ];
    let mut r = machine(&program);
    let mut m = machine(&program);
    r.set_dynarec(false);
    for s in [&mut r, &mut m] {
        s.state.cpu.lr = 0x80003100;
        s.state.cpu.xer = 0x80000000;
        s.run_cycles(16003).unwrap()
    }
    assert!(m.take_profile().native_instructions > 14000);
    assert!(r.save_state() == m.save_state())
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn paired_divide_and_scaled_load_forward_across_integer_work() {
    // Quantized signed halfwords, a GPR update, a paired divide and
    // negated fused multiply-add with an aliased source.
    let words = [
        56 << 26 | 3 << 21 | 0x1010,
        0x38840001,
        4 << 26 | 5 << 21 | 3 << 16 | 1 << 11 | 18 << 1,
        4 << 26 | 5 << 21 | 5 << 16 | 3 << 11 | 1 << 6 | 31 << 1,
        0x4bfffff0,
    ];
    let (mut m, mut r) = (machine(&words), machine(&words));
    r.set_dynarec(false);
    for core in [&mut m, &mut r] {
        core.state.cpu.fpr[1] = [3.25f64.to_bits(), (-8.5f64).to_bits()];
        core.state.cpu.spr[913] = 0x03070000;
        core.state.bus.ram[16..20].copy_from_slice(&[0x80, 0x01, 0x12, 0x34]);
        core.run_cycles(17003).unwrap();
    }
    assert_eq!(m.cpu().fpr, r.cpu().fpr);
    assert_eq!(m.cpu().gpr, r.cpu().gpr);
    if std::is_x86_feature_detected!("fma") {
        assert!(m.take_profile().native_instructions > 15000);
    }
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn float_conditions_and_signs_match_interpreter() {
    let unary = |d: u32, x: u32| 63u32 << 26 | d << 21 | 1u32 << 11 | x << 1;
    let code = [
        unary(3u32, 40u32),
        unary(4, 72),
        unary(5, 136),
        unary(6, 264),
        unary(7, 12),
        63 << 26 | 1 << 16 | 2 << 11,
        4 << 26 | 3 << 23 | 1 << 16 | 2 << 11 | 64 << 1,
        0x4bffffe4,
    ];
    let mut m = machine(&code);
    let mut r = machine(&code);
    r.set_dynarec(false);
    for s in [&mut m, &mut r] {
        s.state.cpu.fpr[1] = [(-2.75f64).to_bits(), f64::NAN.to_bits()];
        s.state.cpu.fpr[2] = [1f64.to_bits(), (-1f64).to_bits()];
        s.run_cycles(10000).unwrap()
    }
    let profile = m.take_profile();
    assert!(profile.native_instructions + profile.idle_cycles > 9000);
    assert!(r.save_state() == m.save_state())
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn indirect_link_rejects_an_invalid_pc_with_the_same_physical_bits() {
    let mut m = machine(&[0x38630001, 0x4e800020]);
    m.state.cpu.lr = 0x80003100;
    m.run_cycles(4096).unwrap();
    m.state.cpu.lr = 0x40003100;
    assert!(m.run_cycles(16).is_err());
    assert_eq!(m.cpu().pc, 0x40003100);
    assert_eq!(m.cpu().gpr[3], 2049)
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn linked_math_and_end_of_block_rewrites_match_the_interpreter() {
    let xo = |op: u32, a: u32, b: u32, d: u32| {
        (31u32 << 26) | (d << 21) | (a << 16) | (b << 11) | (op << 1) | 1
    };
    let code = [
        xo(491, 3, 4, 5),
        xo(459, 3, 4, 6),
        xo(60, 7, 4, 5),
        xo(476, 8, 7, 6),
        xo(104, 8, 0, 9),
        0x91201000,
        0x81401000,
        0x396b0001,
        0x4bffffe0,
    ];
    let mut m = machine(&code);
    let mut r = machine(&code);
    r.set_dynarec(false);
    for (a, b) in [(0x80000000, u32::MAX), (123, 0), (0xffffffcc, 5)] {
        for s in [&mut m, &mut r] {
            s.state.cpu.gpr[3] = a;
            s.state.cpu.gpr[4] = b;
            s.run_cycles(5001).unwrap();
            s.state.bus.write(0xc000311c, 4, 0x396b0003);
        }
        assert_eq!(m.cpu().gpr, r.cpu().gpr);
        assert_eq!(m.cpu().cr, r.cpu().cr);
    }
    assert!(m.take_profile().native_instructions > 9000);
    assert!(m.save_state() == r.save_state());
}
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn paired_fifo_stores_keep_quantizer_and_signed_offset() {
    // A byte command followed by two unsigned halfwords in a single PSQ_ST.
    let code = [0x9864fffc, 0xf0241ffc, 0xf044affc, 0x4bfffff4];
    let mut m = machine(&code);
    let mut r = machine(&code);
    r.set_dynarec(false);
    for s in [&mut m, &mut r] {
        let c = &mut s.state.cpu;
        c.gpr[3] = 0x61;
        c.gpr[4] = 0xcc008004;
        c.spr[913] = 5;
        c.spr[914] = 4;
        c.fpr[1] = [18176f64.to_bits(), 4660f64.to_bits()];
        c.fpr[2] = [0; 2];
        s.run_cycles(12346).unwrap();
        assert_eq!(s.state.bus.half(0x100e), 0x1234);
    }
    assert!(m.take_profile().native_instructions > 9000);
    assert!(m.save_state() == r.save_state());
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn fifo_store_exits_keep_bus_order_and_budget() {
    let code = [0x98640000, 0x90a40000, 0xb0c40000, 0xd0240000, 0x4bfffff0];
    let mut m = machine(&code);
    let mut r = machine(&code);
    r.set_dynarec(false);
    for s in [&mut m, &mut r] {
        s.state.cpu.gpr[3] = 0x61;
        s.state.cpu.gpr[4] = 0xcc008000;
        s.state.cpu.gpr[5] = 0x47001234;
        s.run_cycles(12349).unwrap();
        assert_eq!(s.state.bus.half(0x100e), 0x1234);
    }
    let profile = m.take_profile();
    assert!(profile.native_instructions > 9000, "{profile:?}");
    assert!(m.save_state() == r.save_state())
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn shifts_carries_conditions_and_paired_sums_match() {
    let x =
        |op: u32, d: u32, a: u32, b: u32, xo: u32| op << 26 | d << 21 | a << 16 | b << 11 | xo << 1;
    let mut words = vec![
        x(31, 3, 7, 4, 24) | 1,
        x(31, 3, 8, 4, 536),
        x(31, 3, 9, 0, 26),
        x(31, 3, 10, 31, 824) | 1,
        x(31, 11, 3, 4, 8),
        x(31, 12, 4, 3, 138),
        x(31, 13, 3, 4, 136) | 1,
        x(31, 14, 4, 0, 234),
        x(19, 5, 0, 1, 449),
        x(19, 6, 5, 2, 193),
        x(19, 7, 6, 5, 257),
        x(4, 5, 1, 2, 10 + 32 * 3),
        x(4, 6, 1, 2, 11 + 32 * 3),
        x(63, 7, 0, 4, 15),
        x(31, 7, 0, 5, 983),
        0x38630001,
        0x38840001,
    ];
    words.push(0x48000000 | ((-(words.len() as i32) * 4) as u32 & 0x3fffffc));
    let (mut m, mut r) = (machine(&words), machine(&words));
    r.set_dynarec(false);
    for core in [&mut m, &mut r] {
        let c = &mut core.state.cpu;
        c.gpr[3] = 0xfffffff0;
        c.gpr[4] = 31;
        c.gpr[5] = 0x80000180;
        c.xer = 0x80000000;
        c.fpr[1] = [1.25f64.to_bits(), 42f64.to_bits()];
        c.fpr[2] = [4f64.to_bits(), (-3.75f64).to_bits()];
        c.fpr[3] = [(-2f64).to_bits(), 100f64.to_bits()];
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1234.99] {
        for core in [&mut m, &mut r] {
            core.state.cpu.fpr[4][0] = value.to_bits();
            core.run_cycles(10004).unwrap();
        }
        assert_eq!(m.cpu().gpr, r.cpu().gpr);
        assert_eq!(m.cpu().fpr, r.cpu().fpr);
        assert_eq!(m.cpu().cr, r.cpu().cr);
        assert_eq!(m.cpu().xer, r.cpu().xer);
        assert_eq!(m.ram()[384..388], r.ram()[384..388]);
    }
    assert!(m.take_profile().native_instructions > 34000);
    assert!(r.save_state() == m.save_state())
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn stable_poll_preserves_ticks_and_dma_visibility() {
    // The inquiry response changes the value the loop is waiting for.
    let code = [0x80600104, 0x2c030000, 0x4182fff8, 0x48000000];
    let (mut m, mut r) = (machine(&code), machine(&code));
    r.set_dynarec(false);
    for core in [&mut m, &mut r] {
        let b = &mut core.state.bus;
        b.write(0xcc006c00, 4, 7);
        b.write(0xcc006008, 4, 0x12000000);
        b.write(0xcc006014, 4, 0x100);
        b.write(0xcc006018, 4, 32);
        b.write(0xcc00601c, 4, 1);
        b.di_due = 72363;
        for n in [4000, 6013, 16713, 22113, 24131, 24028] {
            core.run_cycles(n).unwrap()
        }
    }
    assert_eq!(m.cpu().gpr[3], 0x20020402);
    assert!(m.take_profile().dispatches < 110);
    assert!(r.save_state() == m.save_state())
}

#[test]
fn texel_units_secondary_channel_and_tev_compare() {
    let mut g = gx::Gx::new();
    g.bp[0xc0] = 0x8fff8;
    g.bp[0xc1] = 0x8ffc0;
    g.bp[0x28] = 64;
    g.bp[0x88] = 4 << 20 | 3;
    let mut ram = [0u8; 32];
    ram[..4].copy_from_slice(&[0xf8, 0, 7, 0xe0]);
    let sample = |g: &gx::Gx| material::Material::new(g, &ram).shade([1., 0.], [0; 4], 0);
    assert_eq!(sample(&g), 0x00ff00);
    g.bp[0x30] = 3;
    assert_eq!(sample(&g), 0);
    g.xf[0x1009] = 2;
    g.xf[0x103f] = 2;
    g.bp[0x28] = 64 + 8 + 128;
    g.bp[0xc0] = 0x1b8faf;
    let mut uv = [[0.; 2]; 8];
    uv[1] = [1., 0.];
    let ras = [[0; 4], [33, 69, 99, 255]];
    assert_eq!(
        material::Material::new(&g, &ram).pixel(uv, ras, 0),
        Some(0x214563)
    );
    g.bp[0xc0] = 0x0b8faf;
    assert_eq!(material::Material::new(&g, &ram).pixel(uv, ras, 0), Some(0));
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn scalar_and_paired_fused_ops_match_interpreter() {
    let mut words = vec![];
    for op in [4u32, 59, 63] {
        for xo in 28..=31 {
            let d = 4 + words.len() as u32;
            words.push(op << 26 | d << 21 | 1 << 16 | 2 << 11 | 3 << 6 | xo << 1);
        }
    }
    words.push(0x4bffffd0);
    let (mut m, mut r) = (machine(&words), machine(&words));
    r.set_dynarec(false);
    for core in [&mut m, &mut r] {
        let c = &mut core.state.cpu;
        c.fpr[1] = [1.25f64.to_bits(), 42f64.to_bits()];
        c.fpr[2] = [4f64.to_bits(), (-3.75f64).to_bits()];
        c.fpr[3] = [(-2f64).to_bits(), 100f64.to_bits()];
        core.run_cycles(10004).unwrap()
    }
    assert_eq!(m.cpu().fpr[4..16], r.cpu().fpr[4..16]);
}

#[test]
fn locked_cache_commands_split_length_and_direction() {
    let mut m = GameCube::new();
    let c = &mut m.state.cpu;
    let b = &mut m.state.bus;
    let write = |c: &mut Cpu, b: &mut Bus, index: u32, value: u32| {
        c.gpr[3] = value;
        let w = 31 << 26 | 3 << 21 | (index & 31) << 16 | (index & 992) << 6 | 467 << 1;
        assert!(c.execute(w, b));
    };
    b.ram[0x100..0x200].fill(0x5a);
    write(c, b, 922, 0x101);
    write(c, b, 923, 0xe0000034);
    assert_eq!(b.locked[32], 0);
    write(c, b, 923, 0xe0000036);
    assert_eq!(b.locked[32..192], [0x5a; 160]);
    assert_eq!(b.locked[192], 0);
    b.locked[4095] = 42;
    write(c, b, 922, 0x2000);
    write(c, b, 923, 0xe0000002);
    assert_eq!(b.ram[0x2020..0x20c0], [0x5a; 160]);
    assert_eq!(b.ram[0x2fff], 42);
    write(c, b, 923, 0xe0003ff2);
    write(c, b, 922, 0x17fffff);
    write(c, b, 923, 0xe0000012);
}
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn rate_write_bisects_coalesced_ticks() {
    let program = [0x38630001, 0x2c03018c, 0x4180fff8, 0x90a40000, 0x48000000];
    let (mut m, mut r) = (machine(&program), machine(&program));
    r.set_dynarec(false);
    for core in [&mut m, &mut r] {
        core.state.cpu.gpr[4] = 0xcc006c00;
        core.state.cpu.gpr[5] = 7;
        core.state.bus.write(0xcc006c00, 4, 5);
        for n in [1043, 12000, 40701, 296] {
            core.run_cycles(n).unwrap()
        }
    }
    assert!(r.save_state() == m.save_state())
}

#[test]
fn ax_mailbox_completes_and_resumes() {
    let mut b = Bus::new();
    let mail = |b: &mut Bus, value: u32| {
        b.write(0xcc005000, 2, value >> 16);
        b.write(0xcc005002, 2, value & 65535)
    };
    for (i, w) in [2, 0, 0, 3, 14, 0, 0, 0, 0x400, 15].into_iter().enumerate() {
        b.write(0x100 + 2 * i as u32, 2, w)
    }
    b.ram[1024..1664].fill(42);
    mail(&mut b, 0xbabe000a);
    mail(&mut b, 0x80000100);
    assert_eq!(b.read(0xcc005004, 4), 0xdcd10002);
    assert_eq!(&b.ram[1024..1664], &[0; 640]);
    mail(&mut b, 0xcdd10003);
    assert_eq!(b.read(0xcc005004, 4), 0xdcd10001);
}

#[test]
fn slot_a_flash_and_mid_transfer_state() {
    const CSR: u32 = 0xcc006800;
    const CONTROL: u32 = CSR + 12;
    const DATA: u32 = CSR + 16;
    fn send(m: &mut GameCube, word: u32, n: u32) {
        m.state.bus.write(DATA, 4, word);
        m.state.bus.write(CONTROL, 4, 5 | ((n - 1) << 4));
    }
    let mut m = machine(&[0x48000000]);
    assert!(m.mount_card(&[0; 16]).is_err());
    m.mount_card(&vec![0xff; crate::card::MIN]).unwrap();
    assert_eq!(m.state.bus.reg(0x6800) & 0x1800, 0x1800);
    m.state.bus.write(CSR, 4, 0x880);
    send(&mut m, 0, 2);
    m.state.bus.write(CONTROL, 4, 0x31);
    assert_eq!(m.state.bus.reg(0x6810), 4);
    m.state.bus.write(CSR, 4, 0);
    m.state.bus.write(CSR, 4, 0x80);
    send(&mut m, 0x81010000, 2);
    m.state.bus.write(CSR, 4, 0);
    m.state.bus.write(CSR, 4, 0x80);
    send(&mut m, 0xf2012001, 4);
    let snap = m.save_state();
    assert_eq!(m.eject_card().unwrap().len(), crate::card::MIN);
    assert_eq!(m.state.bus.reg(0x6800) & 0x1000, 0);
    m.load_state(&snap).unwrap();
    send(&mut m, 0, 1);
    let b = &mut m.state.bus;
    b.write(CSR + 4, 4, 0x6000);
    b.write(CSR + 8, 4, 128);
    b.ram[0x6000..0x6080].fill(0x67);
    b.write(CONTROL, 4, 7);
    b.write(CSR, 4, 1);
    assert_ne!(b.reg(0x6800) & 2, 0);
    assert_ne!(b.reg(0x3000) & 16, 0);
    assert_eq!(&m.memory_card().unwrap()[0x24080..0x24100], &[0x67; 128]);
    m.state.bus.write(CSR, 4, 0x82);
    send(&mut m, 0x52012001, 4);
    send(&mut m, 0, 4);
    send(&mut m, 0, 1);
    m.state.bus.ram[0x6000..0x6080].fill(0);
    m.state.bus.write(CONTROL, 4, 3);
    assert_eq!(&m.state.bus.ram[0x6000..0x6080], &[0x67; 128]);
    m.state.bus.write(CSR, 4, 0);
    m.state.bus.write(CSR, 4, 0x80);
    send(&mut m, 0xf1012000, 3);
    m.state.bus.write(CSR, 4, 0);
    assert!(m.memory_card().unwrap().iter().all(|&x| x == 0xff));
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn quantized_pairs_revalidate_gqrs_and_match_reference() {
    let mut code = Vec::new();
    for i in 1..=4 {
        let operand = (i << 12) | (i * 8);
        code.push((60 << 26) | (1 << 21) | operand);
        code.push((56 << 26) | ((i + 1) << 21) | operand);
        code.push((60 << 26) | (6 << 21) | 0x8000 | operand | 4);
        code.push((56 << 26) | ((i + 6) << 21) | 0x8000 | operand | 4);
    }
    code.push(0x4bffffc0);
    let (mut m, mut r) = (machine(&code), machine(&code));
    r.set_dynarec(false);
    for values in [
        [-712.25f64, 513.875, f64::NAN],
        [f64::INFINITY, f64::NEG_INFINITY, -1.75],
        [6.75, -1.875, 228.125],
    ] {
        for core in [&mut m, &mut r] {
            let cpu = &mut core.state.cpu;
            cpu.fpr[1] = [values[0].to_bits(), values[1].to_bits()];
            cpu.fpr[6][0] = values[2].to_bits();
            for i in 1..=4 {
                cpu.spr[912 + i] =
                    ((i as u32 + 3) | if values[0] < 0. { 62 << 8 } else { 3 << 8 }) * 0x10001;
            }
            core.run_cycles(17000).unwrap();
        }
        assert_eq!(m.cpu().fpr, r.cpu().fpr);
        assert_eq!(&m.state.bus.ram[..48], &r.state.bus.ram[..48]);
        assert!(m.take_profile().native_instructions > 14000);
    }
}

#[test]
fn interlaced_interrupts_alternate_and_beam_continues_across_fields() {
    for pal in [false, true] {
        let mut b = Bus::new();
        b.pal = pal;
        let half = if pal { 432 } else { 429 };
        let second = if pal { 313 } else { 263 };
        b.write(0xcc002002, 2, 1);
        b.write(0xcc002006, 2, half);
        b.write(0xcc002030, 4, 0x10000000 | second << 16 | (half + 1));
        b.write(0xcc002034, 4, 0x10010001);
        let period = b.field_cycles();
        for field in 0..4 {
            let mut fired = [0, 0];
            for i in 0..b.lines() {
                b.cycles = period * field + i * (period / b.lines());
                b.scan(i);
                if i == 0 {
                    let beam = b.read(0xcc00202c, 4);
                    assert_eq!(
                        beam,
                        if field % 2 == 0 {
                            0x10001
                        } else {
                            second << 16 | (half + 1)
                        }
                    );
                }
                for (j, hits) in fired.iter_mut().enumerate() {
                    let reg = 0xcc002030 + 4 * j as u32;
                    let v = b.read(reg, 4);
                    if v >> 31 != 0 {
                        *hits += 1;
                        b.write(reg, 4, v & 0x7fffffff);
                    }
                }
            }
            assert_eq!(fired, if field % 2 == 0 { [0, 1] } else { [1, 0] });
        }
        b.write(0xcc002002, 2, 5);
        b.cycles = period;
        assert_eq!(b.read(0xcc00202c, 4), 0x10001);
    }
}

#[test]
fn unavailable_fpu_preserves_context_until_retry() {
    let mut m = GameCube::new();
    let b = &mut m.state.bus;
    let c = &mut m.state.cpu;
    for w in [
        0xc0201200,
        0xd0201200,
        0xf0200200,
        0x7c200000 | (535 << 1),
        0x7c200000 | (983 << 1),
        0x1020002a,
        0xfc20002a,
    ] {
        c.msr = 0x8032;
        c.pc = 0x80003100;
        c.fpr[1] = [41.0f64.to_bits(); 2];
        b.put(0x1200, 1.5f32.to_bits());
        assert!(c.execute(w, b));
        assert_eq!((c.pc, c.spr[26], c.spr[27]), (0x800, 0x80003100, 0x8032));
        assert_eq!(c.fpr[1], [41.0f64.to_bits(); 2]);
        assert_eq!(b.read(0x1200, 4), 1.5f32.to_bits());
    }
    c.spr[27] |= 0x2000;
    assert!(c.execute(0x4c000064, b)); // rfi
    assert_eq!(c.pc, 0x80003100);
    assert!(c.execute(0xc0201200, b));
    assert_eq!(c.fpr[1][0], 1.5f64.to_bits());
    assert!(!Cpu::uses_fpu(4 << 26 | 1014 << 1));
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn hot_block_checks_fpu_access_after_context_switch() {
    let mut m = machine(&[0x38a50001, 0xc0201200, 0x4bfffff8]);
    m.run_cycles(30000).unwrap();
    assert!(m.take_profile().native_instructions > 25000);
    m.state.cpu.msr &= !0x2000;
    m.state.bus.put(0x800, 0x48000000);
    m.state.bus.put(0x1200, 1.5f32.to_bits());
    m.run_cycles(9).unwrap();
    assert_eq!(m.cpu().gpr[5], 10001);
    assert_eq!(m.cpu().pc, 0x800);
    assert_eq!(m.cpu().spr[26], 0x80003104);
    assert_eq!(m.cpu().fpr[1][0], 0);
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn register_spans_and_forwarded_results_match_reference() {
    // Includes an unaligned base, vector groups, scalar tail, and a
    // load that overwrites its own base register.
    let mut m = machine(&[
        0xba040001,
        0xba100000,
        0xba040001,
        0xba440041,
        0xba640081,
        0xba8400c1,
        0xbaa40101,
        0xbac40141,
        0xbae40181,
        0xbb0401c1,
        0xbc040201,
        0x38600007,
        0x38630009,
        0x60650080,
        0x2c050090,
        0xc0240201,
        0xc0440205,
        4 << 26 | 3 << 21 | 2 << 16 | 1 << 11 | 21 << 1,
        4 << 26 | 3 << 21 | 3 << 16 | 3 << 11 | 21 << 1,
        // Force a forwarded FMA addend followed by a paired use of both lanes.
        59 << 26 | 5 << 21 | 2 << 16 | 3 << 11 | 2 << 6 | 29 << 1,
        4 << 26 | 6 << 21 | 5 << 16 | 5 << 11 | 21 << 1,
        0x4bffffac,
    ]);
    m.state.cpu.gpr[4] = 0x80004000;
    for i in 0..256 {
        m.state.bus.put(0x4001 + 4 * i, (i as f32 + 0.25).to_bits());
    }
    m.state.cpu.gpr[0] = 2.25f32.to_bits();
    m.state.cpu.gpr[1] = 3.75f32.to_bits();
    // A valid base for the second lmw. Keep r4 intact in the store.
    m.state.bus.put(0x4001, 0x80004201);
    let mut r = GameCube::new();
    r.load_state(&m.save_state()).unwrap();
    r.set_dynarec(false);
    m.run_cycles(20000).unwrap();
    r.run_cycles(20000).unwrap();
    assert!(m.take_profile().native_instructions > 15000);
    assert!(m.save_state() == r.save_state());
}

#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn grouped_load_and_store_recheck_the_last_overlapping_byte() {
    // The group starts below this block. Only its last store aliases
    // the low byte of addi, through another mapped MEM1 segment.
    let code = [0x80a40000, 0x9864004b, 0x38c60001, 0x4bfffff4];
    let mut m = machine(&code);
    let mut r = machine(&code);
    r.set_dynarec(false);
    for sys in [&mut m, &mut r] {
        sys.state.cpu.gpr[3] = 9;
        sys.state.cpu.gpr[4] = 0x80004000;
        sys.run_cycles(16000).unwrap();
        sys.state.cpu.gpr[4] = 0xc00030c0;
        sys.run_cycles(4).unwrap();
        assert_eq!(sys.cpu().gpr[6], 4009);
    }
    assert!(m.take_profile().native_instructions > 14000);
    assert!(m.save_state() == r.save_state());
}
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn adjacent_memory_guard_observes_boundaries_and_base_writes() {
    // lwz r5,0(r3), lwz r6,4(r3), stw r5,8(r3), branch back
    let mut m = machine(&[0x80a30000, 0x80c30004, 0x90a30008, 0x4bfffff4]);
    let mut other = machine(&[0x80a30000, 0x80c30004, 0x90a30008, 0x4bfffff4]);
    other.set_dynarec(false);
    for base in [
        0x80004000,
        0xc0004000,
        0x40004000,
        RAM as u32 - 4,
        RAM as u32 - 8,
        0xffff_fffc,
        0x80004000,
    ] {
        for core in [&mut m, &mut other] {
            core.state.cpu.gpr[3] = base;
            core.state.bus.write(base, 4, 0x80004000);
            core.run_cycles(2048).unwrap();
        }
        assert_eq!(m.cpu().gpr, other.cpu().gpr);
        assert!(m.state.bus.ram[..] == other.state.bus.ram[..]);
    }
    assert!(m.take_profile().native_instructions > 1000);
    for core in [&mut m, &mut other] {
        core.state.bus.write(0x80003100, 4, 0x80630000);
        core.state.bus.write(0x80004000, 4, 0x80004010);
        core.state.bus.write(0x80004010, 4, 0x80004010);
        core.state.bus.write(0x80004014, 4, 0x55667788);
        core.run_cycles(2048).unwrap();
    }
    assert_eq!(m.cpu().gpr, other.cpu().gpr);
    assert_eq!(m.cpu().gpr[6], 0x55667788);
}

#[test]
fn slot_b_independent_exi_and_state() {
    let mut m = machine(&[0x48000000]);
    let card = formatted_card(512 << 10, false).unwrap();
    m.mount_card(&card).unwrap();
    m.mount_card_in(Slot::B, &card).unwrap();
    let b = &mut m.state.bus;
    let base = 0xcc006814;
    b.write(base, 4, 0x880);
    b.write(base + 16, 4, 0xf2005000);
    b.write(base + 12, 4, 0x35);
    b.write(base + 16, 4, 0x006a0000);
    b.write(base + 12, 4, 0x15);
    b.write(base, 4, 0);
    assert_eq!(m.card_in(Slot::B).unwrap()[0xa000], 0x6a);
    assert_eq!(m.memory_card().unwrap()[0xa000], 0xff);
    let snap = m.save_state();
    let second = m.eject_card_in(Slot::B).unwrap();
    m.load_state(&snap).unwrap();
    assert_eq!(m.card_in(Slot::B).unwrap(), second);
    assert_eq!(m.memory_card().unwrap(), card);
}

#[test]
fn wii_state_keeps_pending_completions() {
    let mut m = machine(&[0x48000000]);
    m.state.bus.enable_wii();
    m.state
        .bus
        .wii
        .as_mut()
        .unwrap()
        .storage
        .done
        .push_back((0x8040, 42));
    let bytes = m.save_state();
    assert_eq!(bytes[8], 10);
    m.state.bus.wii.as_mut().unwrap().storage.done.clear();
    m.load_state_keep_saves(&bytes).unwrap();
    assert_eq!(
        m.state.bus.wii.as_ref().unwrap().storage.done.front(),
        Some(&(0x8040, 42))
    );
}
#[test]
fn wii_ipc_file_and_sd_roundtrip() {
    fn ipc(b: &mut Bus, words: [u32; 8]) -> i32 {
        for (i, w) in words.iter().enumerate() {
            b.write(0xd0001000 + 4 * i as u32, 4, *w)
        }
        b.write(0xcd000034, 4, 1 << 30);
        b.write(0xcd000000, 4, 0x10001000);
        b.write(0xcd000004, 4, 0x31);
        assert_eq!(b.read(0xcd000004, 4), 0x36);
        assert_eq!(b.read(0xcd000008, 4), 0x10001000);
        assert_eq!(b.read(0xcd000030, 4), 1 << 30);
        assert_eq!(b.read(0x90001000, 4), 8);
        b.write(0xcd000004, 4, 0x36);
        b.write(0xcd000030, 4, 1 << 30);
        assert_eq!(b.read(0xcd000030, 4), 0);
        b.read(0x10001004, 4) as i32
    }
    let mut m = machine(&[0x48000000]);
    assert!(m.mount_sd(&[0; 512]).is_err());
    m.state.bus.enable_wii();
    m.mount_sd(&[0; 1024]).unwrap();
    let b = &mut m.state.bus;
    b.ram[0x5000..0x5008].copy_from_slice(b"/dev/fs\0");
    b.ram[0x5106..0x5110].copy_from_slice(b"/tmp/save\0");
    assert_eq!(ipc(b, [1, 0, 0, 0x5000, 0, 0, 0, 0]), 0);
    assert_eq!(ipc(b, [6, 0, 0, 9, 0x5100, 74, 0, 0]), 0);
    assert_eq!(ipc(b, [1, 0, 0, 0x5106, 3, 0, 0, 0]), 1);
    b.put(0x5300, 0x1234abcd);
    assert_eq!(ipc(b, [4, 0, 1, 0x5300, 4, 0, 0, 0]), 4);
    assert_eq!(ipc(b, [5, 0, 1, 0, 0, 0, 0, 0]), 0);
    assert_eq!(ipc(b, [3, 0, 1, 0x10002000, 8, 0, 0, 0]), 4);
    assert_eq!(b.read(0xd0002000, 4), 0x1234abcd);
    b.ram[0x5400..0x5410].copy_from_slice(b"/dev/sdio/slot0\0");
    assert_eq!(ipc(b, [1, 0, 0, 0x5400, 0, 0, 0, 0]), 2);
    for (i, v) in [24, 0, 0, 512, 1, 512, 0x10002000].into_iter().enumerate() {
        b.put(0x5500 + i * 4, v);
    }
    assert_eq!(ipc(b, [6, 0, 2, 7, 0x5500, 36, 0x5600, 16]), 0);
    b.put(0x5500, 17);
    b.put(0x5518, 0x6000);
    assert_eq!(ipc(b, [6, 0, 2, 7, 0x5500, 36, 0x5600, 16]), 0);
    assert_eq!(b.read(0x6000, 4), 0x1234abcd);
    b.put(0x550c, 1024);
    assert!(ipc(b, [6, 0, 2, 7, 0x5500, 36, 0x5600, 16]) < 0);
    let mut archive = m.wii_saves().unwrap();
    let mut fresh = machine(&[0x48000000]);
    fresh.state.bus.enable_wii();
    fresh.load_wii_saves(&archive).unwrap();
    archive[12] ^= 1;
    assert!(fresh.load_wii_saves(&archive).is_err());
    let b = &mut fresh.state.bus;
    b.ram[0x5000..0x500a].copy_from_slice(b"/tmp/save\0");
    assert_eq!(ipc(b, [1, 0, 0, 0x5000, 1, 0, 0, 0]), 0);
    assert_eq!(ipc(b, [3, 0, 0, 0x5100, 4, 0, 0, 0]), 4);
    assert_eq!(b.read(0x5100, 4), 0x1234abcd);
    let sd = m.eject_sd().unwrap();
    fresh.mount_sd(&sd).unwrap();
    assert_eq!(
        &fresh.sd_card().unwrap()[512..516],
        &0x1234abcdu32.to_be_bytes()
    );
}
#[cfg(all(feature = "dynarec", target_arch = "x86_64"))]
#[test]
fn native_eqv_and_orc_match_interpreter() {
    // X-form logical ops with and without Rc, including RA aliasing RS
    // and RA aliasing RB, against the interpreter.
    let x = |s: u32, a: u32, b: u32, xo: u32, rc: u32| {
        (31 << 26) | (s << 21) | (a << 16) | (b << 11) | (xo << 1) | rc
    };
    let code = [
        0x38631235,
        0x64848021,
        x(3, 5, 4, 284, 0),
        x(4, 4, 5, 284, 1),
        x(5, 6, 3, 412, 0),
        x(6, 5, 5, 412, 1),
        0x4bffffe8,
    ];
    let mut m = machine(&code);
    let mut reference = machine(&code);
    reference.set_dynarec(false);
    for cycles in [40001, 1003, 997] {
        m.run_cycles(cycles).unwrap();
        reference.run_cycles(cycles).unwrap();
        assert!(m.save_state() == reference.save_state());
    }
    assert!(m.take_profile().native_instructions > 39000);
}
#[test]
fn the_pipe_gives_whole_bursts_to_the_fifo() {
    let mut b = Bus::new();
    b.write(0xcc00300c, 4, 0x1000);
    b.write(0xcc003010, 4, 0x13e0);
    b.write(0xcc003014, 4, 0x1000);
    for i in 0..7 {
        b.write(0xcc008000, 4, 0x01010101 * i);
    }
    b.write(0xcc008000, 2, 0x5566);
    assert_eq!(b.reg(0x3014), 0x1000);
    assert_eq!(b.ram[0x1004..0x1008], [0; 4]);
    b.write(0xcc008000, 4, 0x778899aa);
    assert_eq!(b.reg(0x3014), 0x1020);
    assert_eq!(
        b.ram[0x1018..0x1022],
        [6, 6, 6, 6, 0x55, 0x66, 0x77, 0x88, 0, 0]
    );
    // The rest takes effect before a register is read.
    assert_eq!(b.read(0xcc003014, 4), 0x1022);
    assert_eq!(b.ram[0x1020..0x1022], [0x99, 0xaa]);
    b.write(0xcc008000, 1, 0xbb);
    b.drain();
    assert_eq!((b.reg(0x3014), b.ram[0x1022]), (0x1023, 0xbb));
}
