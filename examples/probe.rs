use aruangcx::GameCube;
fn main() -> Result<(), String> {
    #[cfg(windows)]
    if std::env::var_os("GCX_CRASH").is_some() {
        crash::report();
    }
    let mut args = std::env::args_os().skip(1);
    let path = args.next().ok_or("probe <file> [fields]")?;
    if std::env::var_os("GCX_WII_INFO").is_some() {
        let disc = aruangcx::WiiDisc::open(std::path::Path::new(&path))?;
        let header = disc.header();
        let name = String::from_utf8_lossy(&header[32..96]);
        println!(
            "{} {:?} {} bytes, {} ({})",
            String::from_utf8_lossy(&header[..6]),
            disc.container(),
            disc.size(),
            name.split('\0').next().unwrap().trim(),
            if header[0x61] == 0 {
                "encrypted"
            } else {
                "plain"
            }
        );
        return Ok(());
    }
    let mut m = if std::env::var_os("GCX_WII_DOL").is_some() {
        GameCube::load_wii_dol(path)?
    } else {
        GameCube::load(path)?
    };
    let n = args
        .next()
        .map(|s| s.to_string_lossy().parse::<usize>())
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or(1);
    let image = std::env::var_os("GCX_CRASH").map(|_| m.ram().to_vec());
    if std::env::var_os("GCX_INTERPRETER").is_some() {
        m.set_dynarec(false);
    }
    if let Some(dir) = std::env::var_os("GCX_CACHE") {
        m.set_cache_dir(dir);
    }
    // Boot through an owner-supplied IPL copy, then continue with the
    // prepared disc machine once the IPL requests the apploader.
    let mut ipl_game = None;
    if let Some(rom) = std::env::var_os("GCX_IPL") {
        let rom = std::fs::read(rom).map_err(|e| e.to_string())?;
        let boot = m.ipl_startup(rom)?;
        ipl_game = Some(std::mem::replace(&mut m, boot));
    }
    let saves = std::env::var_os("GCX_SAVE_DIR").map(std::path::PathBuf::from);
    if let Some(root) = &saves {
        if [
            "GCX_STATE",
            "GCX_CARD_IN",
            "GCX_BLANK_CARD",
            "GCX_FORMATTED_CARD",
            "GCX_CARD_B_IN",
            "GCX_FORMATTED_CARD_B",
            "GCX_WII_SAVES_IN",
            "GCX_SD_IN",
        ]
        .iter()
        .any(|k| std::env::var_os(k).is_some())
        {
            return Err(
                "Use GCX_SAVE_DIR alone or load a state and individual images separately".into(),
            );
        }
        open_saves(&mut m, root)?;
    }
    if let Some(path) = std::env::var_os("GCX_STATE") {
        m.load_state(&std::fs::read(path).map_err(|e| e.to_string())?)?
    }
    if let Some(path) = std::env::var_os("GCX_CARD_IN") {
        m.mount_card(&std::fs::read(path).map_err(|e| e.to_string())?)?;
    } else if std::env::var_os("GCX_BLANK_CARD").is_some() {
        m.mount_card(&vec![0xff; 512 * 1024])?;
    } else if std::env::var_os("GCX_FORMATTED_CARD").is_some() {
        m.mount_card(&aruangcx::formatted_card(512 * 1024, false)?)?;
    }
    if let Some(path) = std::env::var_os("GCX_CARD_B_IN") {
        m.mount_card_in(
            aruangcx::Slot::B,
            &std::fs::read(path).map_err(|e| e.to_string())?,
        )?;
    } else if std::env::var_os("GCX_FORMATTED_CARD_B").is_some() {
        m.mount_card_in(
            aruangcx::Slot::B,
            &aruangcx::formatted_card(512 * 1024, false)?,
        )?;
    }
    if let Some(path) = std::env::var_os("GCX_SD_IN") {
        m.mount_sd(&std::fs::read(path).map_err(|e| e.to_string())?)?;
    }
    if let Some(path) = std::env::var_os("GCX_WII_SAVES_IN") {
        m.load_wii_saves(&std::fs::read(path).map_err(|e| e.to_string())?)?;
    }
    m.profile_fallbacks(std::env::var_os("GCX_FALLBACKS").is_some());
    if let Ok(scale) = std::env::var("GCX_SCALE") {
        m.set_scale(
            scale
                .parse::<u32>()
                .ok()
                .filter(|s| (1..=8).contains(s))
                .ok_or("GCX_SCALE must be 1 through 8")?,
        );
    }
    if let Ok(spec) = std::env::var("GCX_FILTERS") {
        use aruangcx::Deinterlace;
        let mut opts = m.present_opts();
        for token in spec.split(',').map(str::trim) {
            match token {
                "nearest" => opts.smooth = false,
                "smooth" => opts.smooth = true,
                "aa" => opts.anti_alias = true,
                "sharpen" => opts.sharpness = 2,
                "deblur" => opts.remove_field_blur = true,
                "bob" => opts.deinterlace = Deinterlace::Bob,
                "blend" => opts.deinterlace = Deinterlace::Blend,
                "weave" => opts.deinterlace = Deinterlace::Weave,
                "adaptive" => opts.deinterlace = Deinterlace::Adaptive,
                _ => return Err(format!("Unknown GCX_FILTERS option {token}")),
            }
        }
        m.set_present_opts(opts)
    }
    if std::env::var_os("GCX_GPU").is_some() {
        #[cfg(feature = "host-gpu")]
        if std::env::var_os("GCX_DIRECT").is_some() {
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
            if std::env::var_os("GCX_DX12").is_some() {
                desc.backends = wgpu::Backends::DX12;
            }
            let instance = wgpu::Instance::new(desc);
            let adapter =
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    ..Default::default()
                }))
                .map_err(|e| e.to_string())?;
            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                    .map_err(|e| e.to_string())?;
            m.set_gpu_device(&device, &queue);
        } else {
            m.set_renderer_gpu(true);
        }
        #[cfg(not(feature = "host-gpu"))]
        m.set_renderer_gpu(true);
        let begin = std::time::Instant::now();
        while !m.raster_ready() && m.gpu_active() && begin.elapsed().as_secs() < 15 {
            m.poll_picture();
            std::thread::sleep(std::time::Duration::from_millis(2))
        }
    }
    let start = std::env::var("GCX_PRESS_START")
        .ok()
        .and_then(|s| s.parse::<usize>().ok());
    let press = std::env::var("GCX_PRESS_A")
        .ok()
        .and_then(|s| s.parse::<usize>().ok());
    let mut commands = Vec::new();
    if let Ok(spec) = std::env::var("GCX_INPUT") {
        for event in spec.split(',') {
            let (at, bits) = event.split_once('=').ok_or("expected field=hexmask")?;
            commands.push((
                at.parse::<usize>().map_err(|e| e.to_string())?,
                u16::from_str_radix(bits, 16).map_err(|e| e.to_string())?,
            ));
        }
    }
    let warmup = std::env::var("GCX_WARMUP")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_default();
    let mut before = (0, 0);
    let mut elapsed = 0;
    // Optional interleaved stereo PCM, 48 kHz signed 16-bit little endian.
    let mut pcm = std::env::var_os("GCX_PCM")
        .map(|path| std::fs::File::create_new(path).map(std::io::BufWriter::new))
        .transpose()
        .map_err(|e| e.to_string())?;
    let mut audio_peak = 0u16;
    let mut nonzero = 0u64;
    let mut full_scale = 0u64;
    let mut period = std::time::Instant::now();
    let mut windows = Vec::new();
    let mut timing = Vec::new();
    let mut started = period;
    let interval = std::env::var("GCX_WINDOW")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_default();
    let quiet = std::env::var_os("GCX_QUIET").is_some();
    // Same run-length stick tape as the AES worker replay. This keeps
    // both renderers on the same road, including analog turns.
    let mut tape = Vec::new();
    if let Some(path) = std::env::var_os("GCX_PAD") {
        for line in std::fs::read_to_string(path)
            .map_err(|e| e.to_string())?
            .lines()
        {
            let words: Vec<_> = line.split_whitespace().collect();
            let [count, bits, x, y] = words[..] else {
                return Err("expected fields hexmask x y".into());
            };
            let count = count.parse::<usize>().map_err(|e| e.to_string())?;
            if count > 100_000 - tape.len() {
                return Err("pad tape too long".into());
            }
            tape.extend(std::iter::repeat_n(
                aruangcx::Pad {
                    buttons: u16::from_str_radix(bits, 16).map_err(|e| e.to_string())?,
                    stick: [
                        x.parse().map_err(|_| "invalid X")?,
                        y.parse().map_err(|_| "invalid Y")?,
                    ],
                    ..Default::default()
                },
                count,
            ));
        }
        if tape.len() < n {
            return Err("pad tape ends before last field".into());
        }
    }
    // Fields that take longer than this in milliseconds are listed with their profile. The
    // summary at the end is about the last field then.
    let slow = std::env::var("GCX_SLOW")
        .ok()
        .and_then(|s| s.parse::<f64>().ok());
    for i in 0..n {
        let field = std::time::Instant::now();
        if i == warmup {
            m.take_profile();
            before = m.raster_stats();
            elapsed = m.raster_ns();
            nonzero = 0;
            audio_peak = 0;
            full_scale = 0;
            period = std::time::Instant::now();
            started = period;
        }
        if let Some(pad) = tape.get(i) {
            m.set_pad(0, Some(*pad))
        } else if !commands.is_empty() {
            let bits = commands
                .iter()
                .filter(|(at, _)| i >= *at && i - *at < 8)
                .fold(0u16, |mask, (_, b)| mask | b);
            m.set_pad(
                0,
                Some(aruangcx::Pad {
                    buttons: if bits & 0x8000 != 0 {
                        bits & 0x1ff0
                    } else {
                        bits
                    },
                    stick: [
                        if bits & 1 != 0 {
                            0
                        } else if bits & 2 != 0 {
                            255
                        } else {
                            128
                        },
                        if bits & 4 != 0 {
                            0
                        } else if bits & 8 != 0 {
                            255
                        } else {
                            128
                        },
                    ],
                    ..Default::default()
                }),
            )
        } else if start.is_some() || press.is_some() {
            m.set_pad(
                0,
                Some(aruangcx::Pad {
                    buttons: if start.is_some_and(|at| i >= at && i - at < 6) {
                        aruangcx::buttons::START
                    } else if press.is_some_and(|at| i >= at && i - at < 6) {
                        aruangcx::buttons::A
                    } else {
                        0
                    },
                    ..Default::default()
                }),
            );
        }
        let result = m.run_frame();
        if m.ipl_handoff()
            && let Some(game) = ipl_game.take()
        {
            m.finish_ipl(game);
            println!("IPL handoff after field {i}");
        }
        for s in m.take_audio() {
            if let Some(file) = &mut pcm {
                std::io::Write::write_all(file, &s.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            audio_peak = audio_peak.max(s.unsigned_abs());
            nonzero += u64::from(s != 0);
            full_scale += u64::from(matches!(s, i16::MIN | i16::MAX));
        }
        if let Some(limit) = slow {
            let (ms, profile) = (field.elapsed().as_secs_f64() * 1e3, m.take_profile());
            if ms > limit {
                println!("Slow field {i}: {ms:.1} ms {profile:?}");
            }
        }
        if let (Err(_), Some(image)) = (&result, &image) {
            changed(image, m.ram(), m.cpu().pc);
        }
        if !quiet || i + 1 == n || result.is_err() {
            println!("{}", m.debug_report());
        }
        if interval > 0 && i >= warmup {
            let now = std::time::Instant::now();
            timing.push(now - started);
            if timing.len().is_multiple_of(interval) {
                windows.push(interval as f64 / (now - period).as_secs_f64());
                period = now;
            }
        }
        if let Err(e) = result {
            if let Some(dir) = std::env::var_os("GCX_DUMP") {
                m.write_dump(dir)?
            }
            return Err(e);
        }
    }
    if let Some(dir) = std::env::var_os("GCX_DUMP") {
        m.write_dump(dir)?
    }
    if let Some(file) = &mut pcm {
        std::io::Write::flush(file).map_err(|e| e.to_string())?;
    }
    if let Some(root) = &saves {
        flush_saves(&m, root)?;
    }
    if let Some(path) = std::env::var_os("GCX_STATE_OUT") {
        std::fs::write(path, m.save_state()).map_err(|e| e.to_string())?;
    }
    for key in ["GCX_SD_OUT", "GCX_CARD_B_OUT", "GCX_WII_SAVES_OUT"] {
        if let Some(path) = std::env::var_os(key) {
            use std::io::Write;
            let saves;
            let bytes = match key {
                "GCX_SD_OUT" => m.sd_card().ok_or("SD slot empty")?,
                "GCX_CARD_B_OUT" => m.card_in(aruangcx::Slot::B).ok_or("Slot B empty")?,
                _ => {
                    saves = m.wii_saves().ok_or("Expected Wii mode")?;
                    &saves
                }
            };
            std::fs::File::create_new(path)
                .and_then(|mut f| f.write_all(bytes))
                .map_err(|e| e.to_string())?;
        }
    }
    if let Some(path) = std::env::var_os("GCX_CARD_OUT") {
        use std::io::Write;
        let image = m.memory_card().ok_or("Slot A is empty")?;
        std::fs::File::create_new(path)
            .and_then(|mut f| f.write_all(image))
            .map_err(|e| e.to_string())?;
    }
    if let Some(bins) = m.fallback_counts() {
        let mut counts: Vec<_> = bins
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, n)| n != 0)
            .collect();
        counts.sort_unstable_by_key(|&(_, n)| std::cmp::Reverse(n));
        println!("Interpreter bins: {:?}", &counts[..counts.len().min(20)]);
    }
    if !windows.is_empty() {
        println!("Wall fields/s per {interval} fields {windows:.2?}");
        // Include windows straddling a reporting boundary, especially when
        // a scene transition occupies the end of one and start of the next.
        let mut worst = (0, std::time::Duration::ZERO);
        for i in 0..=timing.len() - interval {
            let before = if i == 0 {
                std::time::Duration::ZERO
            } else {
                timing[i - 1]
            };
            let dt = timing[i + interval - 1] - before;
            if dt > worst.1 {
                worst = (i, dt);
            }
        }
        let mean = timing.len() as f64 / timing.last().unwrap().as_secs_f64();
        for i in (1..timing.len()).rev() {
            timing[i] = timing[i] - timing[i - 1];
        }
        timing.sort_unstable();
        let ms = |p: usize| timing[(timing.len() * p).div_ceil(100) - 1].as_secs_f64() * 1000.;
        println!(
            "Wall mean {mean:.2} fields/s, minimum rolling {interval} {:.2} at offset {}, field ms p50 {:.2} p95 {:.2} p99 {:.2} max {:.2}",
            interval as f64 / worst.1.as_secs_f64(),
            warmup + worst.0,
            ms(50),
            ms(95),
            ms(99),
            ms(100)
        );
    }
    if std::env::var_os("GCX_GPU").is_some() {
        m.poll_picture();
        let (batches, tris) = m.raster_stats();
        println!(
            "Display {} raster ready={} batches={} triangles={} dispatch_ms={:.2}",
            m.gpu_note(),
            m.raster_ready(),
            batches - before.0,
            tris - before.1,
            (m.raster_ns() - elapsed) as f64 * 1e-6
        );
    }

    if let Some(path) = std::env::var_os("GCX_PREVIEW") {
        m.write_preview(path)?
    }
    println!(
        "PCM peak={audio_peak} nonzero={nonzero} full_scale={full_scale} {:?}",
        m.take_profile()
    );
    Ok(())
}

// Persistence is explicit and owned by the probe. No guest-provided name
// enters the host filesystem. Use a separate directory for each active run.
fn open_saves(m: &mut GameCube, root: &std::path::Path) -> Result<(), String> {
    use std::fs;
    fs::create_dir_all(root).map_err(|e| e.to_string())?;
    let read = |name: &str| -> Result<Option<Vec<u8>>, String> {
        let path = root.join(name);
        match fs::metadata(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.to_string()),
            Ok(info) if info.len() > 64 << 20 => Err(format!("Oversized {name}")),
            _ => fs::read(path).map(Some).map_err(|e| e.to_string()),
        }
    };
    if m.is_wii() {
        if let Some(data) = read("wii.gcx")? {
            m.load_wii_saves(&data)?;
        }
        if let Some(data) = read("sd.raw")? {
            m.mount_sd(&data)?;
        }
    } else {
        let japanese = m.ram()[3] == b'J';
        for (slot, file) in [
            (aruangcx::Slot::A, "slot-a.raw"),
            (aruangcx::Slot::B, "slot-b.raw"),
        ] {
            let image = match read(file)? {
                Some(image) => image,
                None => aruangcx::formatted_card(512 << 10, japanese)?,
            };
            m.mount_card_in(slot, &image)?;
        }
    }
    Ok(())
}
fn flush_saves(m: &GameCube, root: &std::path::Path) -> Result<(), String> {
    use std::{fs, io::Write};
    let write = |name: &str, bytes: &[u8]| -> std::io::Result<()> {
        let path = root.join(name);
        if fs::read(&path).is_ok_and(|v| v == bytes) {
            return Ok(());
        }
        let tmp = root.join(format!("{name}.{}.tmp", std::process::id()));
        let mut f = fs::File::create_new(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(tmp, path)
    };
    let archive = m.wii_saves();
    for (name, data) in [
        ("slot-a.raw", m.memory_card()),
        ("slot-b.raw", m.card_in(aruangcx::Slot::B)),
        ("wii.gcx", archive.as_deref()),
        ("sd.raw", m.sd_card()),
    ] {
        if let Some(bytes) = data {
            write(name, bytes).map_err(|e| format!("Cannot save {name}: {e}"))?
        }
    }
    Ok(())
}

/// After a crash of the guest: whether its memory near this address is still the one of
/// the start, and which bytes are not.
fn changed(start: &[u8], now: &[u8], pc: u32) {
    let at = (pc & 0x1ffffff) as usize & !31;
    let same = |line: &usize| start.get(*line..line + 32) == now.get(*line..line + 32);
    let first = (0..=at).rev().step_by(32).find(same).map_or(0, |l| l + 32);
    let last = (at..now.len()).step_by(32).find(same).unwrap_or(now.len());
    println!("Memory at {pc:08x} changed from {first:#x} to {last:#x}");
    for line in (at.saturating_sub(64)..at + 96).step_by(32) {
        println!("  {line:06x} {:02x?}", &now[line..line + 32]);
        println!("  before {:02x?}", &start[line..line + 32]);
    }
}

/// Says where the program has crashed: module, offset and thread.
#[cfg(windows)]
mod crash {
    use std::ffi::c_void;
    #[repr(C)]
    struct Record {
        code: u32,
        flags: u32,
        next: *const Record,
        address: *const c_void,
    }
    #[repr(C)]
    struct Pointers {
        record: *const Record,
        context: *const c_void,
    }
    type Filter = unsafe extern "system" fn(*const Pointers) -> i32;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetUnhandledExceptionFilter(filter: Filter) -> *const c_void;
        fn GetModuleHandleExW(flags: u32, at: *const c_void, module: *mut *const u8) -> i32;
        fn GetModuleFileNameW(module: *const u8, name: *mut u16, size: u32) -> u32;
    }
    unsafe extern "system" fn filter(p: *const Pointers) -> i32 {
        // SAFETY: the system passes valid records, and the module is only looked at.
        unsafe {
            let record = &*(*p).record;
            let mut module = std::ptr::null();
            // By address, without a reference.
            GetModuleHandleExW(6, record.address, &mut module);
            let mut name = [0u16; 260];
            let len = GetModuleFileNameW(module, name.as_mut_ptr(), 260) as usize;
            eprintln!(
                "crash {:08x} at {:?}, {} + {:#x}, thread {:?}",
                record.code,
                record.address,
                String::from_utf16_lossy(&name[..len]),
                (record.address as usize).wrapping_sub(module as usize),
                std::thread::current().name()
            );
        }
        0
    }
    pub fn report() {
        // SAFETY: the filter lives as long as the program.
        unsafe { SetUnhandledExceptionFilter(filter) };
    }
}
