//! Plays a disc by a list of steps and takes pictures, to get to a scene without a window.
//!
//! walk <disc> <prefix of the pictures> <step> ...
//!
//! A number waits that many fields. `A B X Y Z C L R + - H` and `U D < >` press a button,
//! `&` joins several, `*n` holds them for n fields instead of 8, and 16 fields follow
//! without any. X and Y are 1 and 2 of a Wii Remote. `Sx,y*n` moves the stick (0 to 255),
//! `Kx,y` the C stick,
//! `@x,y` points at a place of the picture in percent, `T` tilts while the stick moves and
//! `!` takes a picture.
//!
//! GCX_STATE and GCX_STATE_OUT load and keep a state, GCX_NUNCHUK plugs one in, GCX_CARD a
//! formatted memory card, GCX_SCALE sets the size and GCX_PCM keeps the sound.
use aruangcx::{GameCube, Pad, buttons};

fn main() -> Result<(), String> {
    let text = |e: std::io::Error| e.to_string();
    let mut args = std::env::args().skip(1);
    let (Some(disc), Some(prefix)) = (args.next(), args.next()) else {
        return Err("walk <disc> <prefix> <step> ...".into());
    };
    let mut m = GameCube::load(disc)?;
    if let Some(path) = std::env::var_os("GCX_STATE") {
        let at = std::time::Instant::now();
        let bytes = std::fs::read(path).map_err(text)?;
        let read = at.elapsed();
        m.load_state(&bytes)?;
        let size = bytes.len() >> 20;
        eprintln!(
            "{size} MiB: read {read:.0?}, load {:.0?}",
            at.elapsed() - read
        );
    } else if std::env::var_os("GCX_CARD").is_some() {
        m.mount_card(&aruangcx::formatted_card(512 * 1024, false)?)?;
    }
    let scale = std::env::var("GCX_SCALE").ok().and_then(|s| s.parse().ok());
    m.set_scale(scale.unwrap_or(2));
    m.set_wii_nunchuk(std::env::var_os("GCX_NUNCHUK").is_some());
    m.set_renderer_gpu(true);
    let begin = std::time::Instant::now();
    while !m.raster_ready() && m.gpu_active() && begin.elapsed().as_secs() < 15 {
        m.poll_picture();
        std::thread::sleep(std::time::Duration::from_millis(2))
    }
    let (mut shots, mut fields, mut peak) = (0, 0u32, 0);
    let start = std::time::Instant::now();
    let pcm = std::env::var_os("GCX_PCM").map(std::fs::File::create);
    let mut pcm = pcm.transpose().map_err(|e| e.to_string())?;
    let mut run = |m: &mut GameCube, n: u32, pad: Pad| -> Result<(), String> {
        m.set_pad(0, Some(pad));
        for _ in 0..n {
            m.run_frame()?;
            let sound = m.take_audio();
            if let Some(file) = &mut pcm {
                let bytes: Vec<u8> = sound.iter().flat_map(|s| s.to_le_bytes()).collect();
                std::io::Write::write_all(file, &bytes).map_err(|e| e.to_string())?
            }
            let loud = sound.iter().map(|s| s.unsigned_abs()).max();
            peak = peak.max(loud.unwrap_or(0));
        }
        fields += n;
        Ok(())
    };
    for step in args {
        if step == "!" {
            m.poll_picture();
            m.write_preview(format!("{prefix}-{shots:02}.png"))?;
            shots += 1;
            continue;
        }
        if let Ok(n) = step.parse() {
            run(&mut m, n, Pad::default())?;
            continue;
        }
        let pair = |s: &str| -> Result<[f32; 2], String> {
            let (x, y) = s.split_once(',').ok_or("expected x,y")?;
            let value = |s: &str| s.parse::<f32>().map_err(|e| e.to_string());
            Ok([value(x)?, value(y)?])
        };
        if let Some(place) = step.strip_prefix('@') {
            m.set_wii_aim(Some(pair(place)?.map(|v| v / 100.)));
            continue;
        }
        let (keys, n) = step.split_once('*').unwrap_or((&step, "8"));
        let n = n.parse().map_err(|_| format!("unknown step {step}"))?;
        let mut pad = Pad::default();
        for key in keys.split('&') {
            pad.buttons |= match key {
                "A" => buttons::A,
                "B" => buttons::B,
                "X" => buttons::X,
                "Y" => buttons::Y,
                "Z" => buttons::Z,
                "C" => buttons::C,
                "L" => buttons::L,
                "R" => buttons::R,
                "+" => buttons::START,
                "-" => buttons::MINUS,
                "H" => buttons::HOME,
                "T" => buttons::TILT,
                "U" => buttons::UP,
                "D" => buttons::DOWN,
                "<" => buttons::LEFT,
                ">" => buttons::RIGHT,
                _ if key.starts_with('K') => {
                    pad.c_stick = pair(&key[1..])?.map(|v| v as u8);
                    0
                }
                _ => {
                    let place = key.strip_prefix('S').ok_or("unknown button")?;
                    pad.stick = pair(place)?.map(|v| v as u8);
                    0
                }
            };
        }
        run(&mut m, n, pad)?;
        run(&mut m, 16, Pad::default())?;
    }
    if let Some(path) = std::env::var_os("GCX_STATE_OUT") {
        std::fs::write(path, m.save_state()).map_err(text)?;
    }
    let time = start.elapsed().as_secs_f64();
    println!(
        "{fields} fields in {time:.1} s, sound {peak}, {}",
        m.gpu_note()
    );
    Ok(())
}
