//! Runs a Wii U title without a window and reports speed and sound.
//!
//! wiiu_play TITLE [fields=N] [seconds=N] [shot=EVERY] [out=DIR] [wav=FILE]
//!           [digest=EVERY] [bench=FIELD] [save=FILE@FIELD]... [load=FILE] [keys=FILE] [saves=DIR]
//!           [press=FIELD:LENGTH:BUTTON]... [font=FILE] [clock=SECONDS SINCE 2000]
//!           [sd=DIR] for an SD card
//!           [mii=DIR] with the Mii data of a console, FFLRes*.dat
//!           [stick=FIELD:LENGTH:X:Y]... [camera=FIELD:LENGTH:X:Y]... with 0 to 255, 128 is
//!           the center, up and right are high
//!           [touch=FIELD:LENGTH:X:Y]... with 0 to 4095, 0 0 is the upper left corner
//!           [gamepad=1] adds pictures of the GamePad with a g in the name
//!           [scale=N[@FIELD]]... [cache=DIR] for the list of pipelines
//!           [smooth=1] goes on without objects whose pipeline is not ready
//!           [slow=MS] lists the fields that take longer
//!           [pace=1] copies each picture on the device like an application with a window
//!           and waits for the next field of 60 Hz
//!           [memory=EVERY] memory of the process and of the GPU
//!           [inputs=FILE] with one of the options above in each line
//!
//! GCX_INTERPRETER=1 executes the application without translated code.
use aruangcx::{Pad, buttons, wiiu::WiiU};
use std::{path::PathBuf, time::Instant};

const LEFT_TRIGGER: u16 = 1 << 15;
const RIGHT_TRIGGER: u16 = 1 << 14;

/// A device as an application would bring it along.
#[cfg(feature = "host-gpu")]
fn device() -> Result<(wgpu::Device, wgpu::Queue), Box<dyn std::error::Error>> {
    use aruangcx::wiiu::{gpu_features, gpu_limits};
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    let info = adapter.get_info();
    println!("{} with {:?}", info.name, info.backend);
    let gpu = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: gpu_features(&adapter),
        required_limits: gpu_limits(&adapter),
        ..Default::default()
    }))?;
    Ok(gpu)
}

/// Private memory of this process and what is resident, in MiB.
fn memory() -> [usize; 2] {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut u8;
            fn K32GetProcessMemoryInfo(process: *mut u8, out: *mut usize, size: u32) -> i32;
        }
        // PROCESS_MEMORY_COUNTERS on 64-bit hosts. The two first members share a word.
        let mut out = [0usize; 9];
        // SAFETY: the size is that of the array.
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), out.as_mut_ptr(), 72) };
        [out[7] >> 20, out[2] >> 20]
    }
    #[cfg(not(windows))]
    [0; 2]
}

/// Takes the pictures over like the window of an application.
#[cfg(feature = "host-gpu")]
struct Window {
    device: wgpu::Device,
    queue: wgpu::Queue,
    shared: Option<wgpu::Texture>,
}
#[cfg(feature = "host-gpu")]
impl Window {
    fn show(&mut self, app: &WiiU) {
        let Some(from) = app.texture() else { return };
        if self.shared.as_ref().is_none_or(|s| s.size() != from.size()) {
            self.shared = Some(self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("shared picture"),
                size: from.size(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: from.format(),
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            }));
        }
        let Some(to) = &self.shared else { return };
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_texture(from.as_image_copy(), to.as_image_copy(), from.size());
        self.queue.submit([encoder.finish()]);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let title = PathBuf::from(args.next().ok_or("title directory")?);
    let mut fields = 600u64;
    let mut seconds = 60.;
    let mut shot = 0u64;
    // Checksums of the state after this many calls of 2 million cycles.
    let mut digest = 0u64;
    // Measures the processor from this field on.
    let mut bench = None;
    let mut out = PathBuf::from(".");
    let (mut wav, mut load) = (None, None);
    let mut states: Vec<(String, u64)> = Vec::new();
    let (mut keys, mut saves, mut clock) = (Vec::new(), None, None);
    let mut sd = None;
    let (mut font, mut mii) = (None, None);
    let mut presses = Vec::new();
    let mut moves: Vec<(String, [u64; 4])> = Vec::new();
    let mut scales: Vec<(u64, u32)> = Vec::new();
    #[cfg(feature = "host-gpu")]
    let mut drawn = [0; 2];
    let (mut pace, mut watch) = (false, 0u64);
    // Fields that take longer than this in ms are listed.
    let mut slow = 0.;
    let (mut gamepad, mut smooth) = (false, false);
    let mut cache = None;
    let mut list = Vec::new();
    for arg in args {
        let arg = arg.into_string().map_err(|_| "argument")?;
        match arg.strip_prefix("inputs=") {
            Some(file) => {
                let text = std::fs::read_to_string(file)?;
                let lines = text.lines().map(str::trim);
                let lines = lines.filter(|l| !l.is_empty() && !l.starts_with('#'));
                list.extend(lines.map(str::to_owned));
            }
            None => list.push(arg),
        }
    }
    for arg in list {
        let (key, value) = arg.split_once('=').ok_or("KEY=VALUE expected")?;
        match key {
            "fields" => fields = value.parse()?,
            "seconds" => seconds = value.parse()?,
            "shot" => shot = value.parse()?,
            "digest" => digest = value.parse()?,
            "bench" => bench = Some(value.parse::<u64>()?),
            "out" => out = value.into(),
            "wav" => wav = Some(value.to_owned()),
            "keys" => keys = std::fs::read(value)?,
            "font" => font = Some(std::fs::read(value)?),
            "mii" => mii = Some(PathBuf::from(value)),
            "clock" => clock = Some(value.parse::<u64>()?),
            "saves" => saves = Some(PathBuf::from(value)),
            "sd" => sd = Some(PathBuf::from(value)),
            "load" => load = Some(value.to_owned()),
            "save" => {
                let (file, at) = value.rsplit_once('@').ok_or("save=FILE@FIELD")?;
                states.push((file.to_owned(), at.parse()?));
            }
            "cache" => cache = Some(PathBuf::from(value)),
            "slow" => slow = value.parse()?,
            "scale" => {
                let (scale, field) = value.split_once('@').unwrap_or((value, "0"));
                scales.push((field.parse()?, scale.parse()?));
            }
            "gamepad" => gamepad = value != "0",
            "pace" => pace = value != "0",
            "smooth" => smooth = value != "0",
            "memory" => watch = value.parse()?,
            "stick" | "camera" | "touch" => {
                let v: Result<Vec<u64>, _> = value.split(':').map(str::parse).collect();
                let v = v?.try_into().map_err(|_| "FIELD:LENGTH:X:Y expected")?;
                moves.push((key.to_owned(), v));
            }
            "press" => {
                let v: Vec<_> = value.split(':').collect();
                if v.len() != 3 {
                    return Err("FIELD:LENGTH:BUTTON expected".into());
                }
                let button = match v[2] {
                    "a" => buttons::A,
                    "b" => buttons::B,
                    "x" => buttons::X,
                    "y" => buttons::Y,
                    "start" => buttons::START,
                    "minus" => buttons::MINUS,
                    // The lower shoulder buttons are the triggers of the pad.
                    "zl" => LEFT_TRIGGER,
                    "zr" => RIGHT_TRIGGER,
                    "l" => buttons::L,
                    "r" => buttons::R,
                    "up" => buttons::UP,
                    "down" => buttons::DOWN,
                    "left" => buttons::LEFT,
                    "right" => buttons::RIGHT,
                    _ => return Err("unknown button".into()),
                };
                presses.push((v[0].parse::<u64>()?, v[1].parse::<u64>()?, button));
            }
            _ => return Err(format!("unknown option {key}").into()),
        }
    }
    let mut app = WiiU::open_with_keys(&title, &keys)?;
    #[cfg(not(feature = "host-gpu"))]
    let _ = (&scales, slow, &cache);
    #[cfg(feature = "host-gpu")]
    let mut window = {
        let (device, queue) = device()?;
        app.set_gpu(&device, &queue);
        Window {
            device,
            queue,
            shared: None,
        }
    };
    #[cfg(feature = "host-gpu")]
    if let Some(dir) = cache {
        app.set_cache_dir(dir)?;
    }
    #[cfg(feature = "host-gpu")]
    app.show_gamepad(gamepad);
    #[cfg(feature = "host-gpu")]
    app.set_smooth(smooth);
    if let Some(dir) = saves {
        app.set_save_dir(dir)?;
    }
    if let Some(dir) = sd {
        app.set_sd_dir(dir)?;
    }
    if let Some(font) = font {
        app.set_shared_font(font)?;
    }
    if let Some(dir) = mii {
        println!("{} files with Mii data", app.set_mii_dir(&dir)?);
    }
    if let Some(seconds) = clock {
        app.set_clock(seconds);
    }
    if std::env::var_os("GCX_INTERPRETER").is_some() {
        app.set_dynarec(false);
    }
    if let Some(file) = load {
        let state = std::fs::read(file)?;
        let begin = Instant::now();
        app.load_state(&state)?;
        println!("state loaded in {:.2} s", begin.elapsed().as_secs_f64());
    }
    let start = Instant::now();
    let mut sound: Vec<i16> = Vec::new();
    let mut count = 0;
    let mut mark = (Instant::now(), 0, app.frame_count());
    let mut slowest = 0f64;
    let mut last = Instant::now();
    let mut stop = None;
    let mut calls = 0u64;
    let mut timed: Option<(Instant, u64, u64)> = None;
    // The end of the current field for `pace`.
    let mut next = Instant::now();
    let step = std::time::Duration::from_micros(16_683);
    // Time of each field.
    let mut times: Vec<f64> = Vec::new();
    #[cfg(feature = "host-gpu")]
    let mut work = aruangcx::wiiu::graphics_times();
    #[cfg(feature = "host-gpu")]
    let mut code = app.code_times();
    while count < fields && start.elapsed().as_secs_f64() < seconds {
        let mut pad = Pad::default();
        for (at, len, button) in &presses {
            if (*at..at + len).contains(&count) {
                match *button {
                    LEFT_TRIGGER => pad.triggers[0] = 255,
                    RIGHT_TRIGGER => pad.triggers[1] = 255,
                    button => pad.buttons |= button,
                }
            }
        }
        let mut touch = None;
        for (kind, [at, len, x, y]) in &moves {
            if (*at..at + len).contains(&count) {
                match kind.as_str() {
                    "stick" => pad.stick = [*x as u8, *y as u8],
                    "camera" => pad.c_stick = [*x as u8, *y as u8],
                    _ => touch = Some((*x as u16, *y as u16)),
                }
            }
        }
        app.input(pad, touch);
        #[cfg(feature = "host-gpu")]
        for (_, scale) in scales.extract_if(.., |s| s.0 <= count) {
            app.set_scale(scale);
        }
        if bench == Some(count) {
            bench = None;
            app.time_dynarec();
            timed = Some((Instant::now(), count, app.cycles()));
        }
        let result = app.run_slice(2_000_000);
        calls += 1;
        if digest != 0 && calls % digest == 0 {
            println!(
                "digest {calls}: {:08x} at {} pc {:08x}",
                app.digest(),
                app.cycles(),
                app.pc()
            );
        }
        match result {
            Ok(true) => count += 1,
            Ok(false) => continue,
            Err(e) => {
                stop = Some(e);
                break;
            }
        }
        #[cfg(feature = "host-gpu")]
        if let Some(size) = app.texture().map(|t| t.size())
            && [size.width, size.height] != drawn
        {
            drawn = [size.width, size.height];
            println!("field {count}: picture of {} x {}", drawn[0], drawn[1]);
        }
        #[cfg(feature = "host-gpu")]
        if pace {
            window.show(&app);
        }
        let time = last.elapsed().as_secs_f64();
        times.push(time);
        slowest = slowest.max(time);
        #[cfg(feature = "host-gpu")]
        {
            let now = aruangcx::wiiu::graphics_times();
            let ran = app.code_times();
            if slow != 0. && time * 1e3 > slow {
                print!(
                    "slow field {count}: {:.1} ms, {} M instructions, code {:.1} ms",
                    time * 1e3,
                    (ran.0 - code.0) / 1_000_000,
                    (ran.1 - code.1) * 1e3
                );
                for ((name, time, n), (_, time0, n0)) in now.iter().zip(work) {
                    if *n != n0 {
                        print!(", {name} {:.1} ms/{}", (time - time0) * 1e3, n - n0);
                    }
                }
                println!();
            }
            work = now;
            code = ran;
        }
        if pace {
            next = (next + step).max(Instant::now());
            std::thread::sleep(next.saturating_duration_since(Instant::now()));
        }
        if watch != 0 && count % watch == 0 {
            let [private, resident] = memory();
            print!("field {count}: process {private} MB, {resident} MB resident");
            #[cfg(feature = "host-gpu")]
            if let Some(report) = window.device.generate_allocator_report() {
                print!(
                    ", GPU {} MB in use, {} MB reserved, {} allocations",
                    report.total_allocated_bytes >> 20,
                    report.total_reserved_bytes >> 20,
                    report.allocations.len()
                );
            }
            println!();
        }
        last = Instant::now();
        sound.extend(app.take_audio());
        if count % 60 == 0 {
            let time = mark.0.elapsed().as_secs_f64();
            println!(
                "field {count}: {:.1} fields/s, {} new pictures, slowest {:.1} ms, {:.1}s",
                (count - mark.1) as f64 / time,
                app.frame_count() - mark.2,
                slowest * 1e3,
                start.elapsed().as_secs_f64()
            );
            mark = (Instant::now(), count, app.frame_count());
            slowest = 0.;
        }
        if shot != 0 && count % shot == 0 {
            let mut pictures = vec![("", app.frame())];
            #[cfg(feature = "host-gpu")]
            if gamepad {
                pictures.extend(app.gamepad_frame().map(|p| ("g", p)));
            }
            for (name, (pixels, w, h)) in pictures {
                let bytes: Vec<u8> = pixels
                    .iter()
                    .flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8])
                    .collect();
                let file = std::fs::File::create(out.join(format!("{count:05}{name}.png")))?;
                let mut encoder = png::Encoder::new(file, w as u32, h as u32);
                encoder.set_color(png::ColorType::Rgb);
                encoder.set_compression(png::Compression::Fast);
                encoder.write_header()?.write_image_data(&bytes)?;
            }
            last = Instant::now();
        }
        for (file, _) in states.iter().filter(|(_, at)| *at == count) {
            let begin = Instant::now();
            let state = app.save_state()?;
            let time = begin.elapsed().as_secs_f64();
            println!("state of {} MB made in {time:.2} s", state.len() >> 20);
            std::fs::write(file, state)?;
            last = Instant::now();
        }
    }
    println!(
        "{count} fields, {} pictures, {} cycles, {:.1}s, stopped: {stop:?}",
        app.frame_count(),
        app.cycles(),
        start.elapsed().as_secs_f64()
    );
    if let Some((start, field, cycles)) = timed {
        println!(
            "measured {:.2} s for {} fields and {} M cycles of three cores",
            start.elapsed().as_secs_f64(),
            count - field,
            (app.cycles() - cycles) / 1_000_000
        );
    }
    if !times.is_empty() {
        times.sort_unstable_by(f64::total_cmp);
        let at = |p: usize| times[(times.len() - 1) * p / 1000] * 1e3;
        println!(
            "field times in ms: median {:.1}, 95 % {:.1}, 99 % {:.1}, 99.9 % {:.1}, longest {:.1}, {} over 17, {} over 33",
            at(500),
            at(950),
            at(990),
            at(999),
            at(1000),
            times.iter().filter(|t| **t > 0.017).count(),
            times.iter().filter(|t| **t > 0.033).count(),
        );
    }
    #[cfg(feature = "host-gpu")]
    {
        print!("host work:");
        for (name, time, n) in aruangcx::wiiu::graphics_times() {
            print!(" {name} {:.0} ms/{n}", time * 1e3);
        }
        println!();
    }
    println!("code: {}", app.dynarec_report());
    println!("threads:{}", app.describe());
    let peak = sound.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
    println!("sound: {} samples, peak {peak}", sound.len() / 2);
    if let Some(file) = wav {
        let mut data = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x02\0".to_vec();
        data.extend(48000u32.to_le_bytes());
        data.extend(192000u32.to_le_bytes());
        data.extend([4, 0, 16, 0]);
        data.extend(b"data");
        data.extend((sound.len() as u32 * 2).to_le_bytes());
        data.extend(sound.iter().flat_map(|s| s.to_le_bytes()));
        let size = data.len() as u32 - 8;
        data[4..8].copy_from_slice(&size.to_le_bytes());
        std::fs::write(file, data)?;
    }
    Ok(())
}
