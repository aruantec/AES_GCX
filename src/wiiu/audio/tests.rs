use super::super::tests::{hle, sample};
use super::*;
use std::f32::consts::TAU;

const P: u32 = 0x1500_0000;
const DATA: u32 = P + 0x1000;

fn mix(app: &mut WiiU, voice: u32, device: u32, gains: [u32; 2]) {
    let channels = [TV, PAD][device as usize];
    app.process.mem.fill(P, channels * 16, 0).unwrap();
    for (i, gain) in gains.into_iter().enumerate() {
        app.process.mem.set(P + i as u32 * 16, gain << 16);
    }
    hle(app, "AXSetVoiceDeviceMix", &[voice, device, 0, P]);
}
fn put(app: &mut WiiU, at: u32, wave: impl IntoIterator<Item = i16>) {
    let data: Vec<u8> = wave.into_iter().flat_map(i16::to_be_bytes).collect();
    app.process.mem.put(at, &data).unwrap();
}
/// A voice with 16-bit samples at `DATA`. The loop is on if there is one.
fn voice(app: &mut WiiU, ratio: u32, end: u32, start: Option<u32>) -> u32 {
    let v = hle(app, "AXAcquireVoice", &[1]);
    let m = &mut app.process.mem;
    m.write(P, 2, 10);
    m.write(P + 2, 2, start.is_some() as u32);
    m.set(P + 4, start.unwrap_or(0));
    m.set(P + 8, end);
    m.set(P + 12, 0);
    m.set(P + 16, DATA);
    m.fill(P + 32, 14, 0).unwrap();
    m.set(P + 32, ratio);
    hle(app, "AXSetVoiceOffsets", &[v, P]);
    hle(app, "AXSetVoiceSrc", &[v, P + 32]);
    hle(app, "AXSetVoiceSrcType", &[v, 4]);
    v
}
fn frames(app: &mut WiiU, n: usize) -> Vec<[i16; 2]> {
    app.take_audio();
    let s = &mut app.process;
    for _ in 0..n {
        s.audio.render(&mut s.mem).unwrap();
    }
    pairs(app.take_audio())
}
fn pairs(data: Vec<i16>) -> Vec<[i16; 2]> {
    data.chunks(2).map(|d| [d[0], d[1]]).collect()
}
fn left(wave: &[[i16; 2]]) -> Vec<f32> {
    wave.iter().map(|w| f32::from(w[0])).collect()
}
fn steepest(wave: &[f32]) -> f32 {
    wave.windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0., f32::max)
}
/// AXInit with 48 kHz.
fn fast(app: &mut WiiU) {
    app.process.mem.set(P, 1);
    hle(app, "AXInitWithParams", &[P]);
}

#[test]
fn sound_of_the_gamepad_is_heard_once() {
    let mut app = sample();
    fast(&mut app);
    put(&mut app, DATA, [8000; 64]);
    let v = voice(&mut app, 0x10000, 63, Some(0));
    hle(&mut app, "AXSetVoiceState", &[v, 1]);
    // Without a mix a voice is silent.
    assert!(frames(&mut app, 2).iter().all(|w| *w == [0; 2]));
    mix(&mut app, v, 1, [0x8000, 0x4000]);
    app.take_gamepad_audio();
    assert_eq!(frames(&mut app, 3).last(), Some(&[8000, 4000]));
    assert_eq!(pairs(app.take_gamepad_audio()).last(), Some(&[8000, 4000]));
    // On both devices, the output has the mix of the TV alone.
    mix(&mut app, v, 0, [0x2000, 0x8000]);
    let state = app.save_state().unwrap();
    app.load_state(&state).unwrap();
    assert_eq!(frames(&mut app, 3).last(), Some(&[2000, 8000]));
    assert_eq!(pairs(app.take_gamepad_audio()).last(), Some(&[8000, 4000]));
    // The volume of the GamePad is its own.
    hle(&mut app, "AXSetDeviceVolume", &[1, 0, 0x4000]);
    assert_eq!(frames(&mut app, 3).last(), Some(&[2000, 8000]));
    assert_eq!(pairs(app.take_gamepad_audio()).last(), Some(&[4000, 2000]));
    mix(&mut app, v, 0, [0; 2]);
    assert_eq!(frames(&mut app, 3).last(), Some(&[4000, 2000]));
    assert_eq!(hle(&mut app, "AXSetDeviceVolume", &[3, 0, 0]), NO_DEVICE);
    assert_eq!(
        hle(&mut app, "AXSetVoiceDeviceMix", &[v, 3, 0, P]),
        NO_DEVICE
    );
}

#[test]
fn both_devices_have_callbacks() {
    let mut app = sample();
    hle(&mut app, "AXInit", &[]);
    for device in 0..2 {
        let f = 0x100 + device;
        hle(&mut app, "AXRegisterAuxCallback", &[device, 0, 1, f, 7]);
        hle(
            &mut app,
            "AXRegisterDeviceFinalMixCallback",
            &[device, f + 0x100],
        );
    }
    hle(&mut app, "AXRegisterAppFrameCallback", &[0x300]);
    // The GamePad mixes late, so its callback gets 96 samples.
    hle(&mut app, "AXSetDeviceUpsampleStage", &[1, 1]);
    let (bus, last) = (|d| pointers(d, 2), |d| pointers(d, BUSES as u32) + 0x20);
    let expected = [
        (0x100, [bus(0), 7, bus(0) + 0x20]),
        (0x101, [bus(1), 7, bus(1) + 0x20]),
        (0x200, [last(0), 0, 0]),
        (0x201, [last(1), 0, 0]),
        (0x300, [0; 3]),
    ];
    assert_eq!(app.process.audio.callbacks(), expected);
    frames(&mut app, 1);
    let m = &mut app.process.mem;
    for (device, channels, samples) in [(0, 6, 144), (1, 4, 96)] {
        let info = [4, 6].map(|i| m.read(last(device) + i, 2));
        assert_eq!(info, [channels, samples]);
        let info = [0x20, 0x24].map(|i| m.word(bus(device) + i));
        assert_eq!(info, [channels, 96]);
    }
    // What the effect of the GamePad leaves in its first channel goes to the final mix
    // and, a frame later, to the output of the GamePad.
    for _ in 0..4 {
        let m = &mut app.process.mem;
        let wet = m.word(bus(1));
        for i in 0..96 {
            m.set(wet + i * 4, 1000);
        }
        app.take_gamepad_audio();
        let wave = frames(&mut app, 1);
        assert!(wave.iter().all(|w| *w == [0; 2]));
    }
    let wave = pairs(app.take_gamepad_audio());
    assert_eq!(wave.last(), Some(&[1000, 0]));
}

#[test]
fn streams_continue_in_the_next_block() {
    let mut app = sample();
    fast(&mut app);
    // One ramp in two blocks, the second one in front of the first.
    let (first, second) = (DATA, DATA - 0x800);
    put(&mut app, first, (0..200).map(|i| i * 10));
    put(&mut app, second, (200..400).map(|i| i * 10));
    let v = voice(&mut app, 0x10000, 199, None);
    mix(&mut app, v, 0, [0x8000; 2]);
    hle(&mut app, "AXSetVoiceType", &[v, 1]);
    hle(&mut app, "AXSetVoiceLoopOffsetEx", &[v, 0, second]);
    hle(&mut app, "AXSetVoiceLoop", &[v, 1]);
    hle(&mut app, "AXSetVoiceState", &[v, 1]);
    let at = |app: &mut WiiU, p| hle(app, "AXGetVoiceCurrentOffsetEx", &[v, p]);
    let mut wave = left(&frames(&mut app, 1));
    assert_eq!(at(&mut app, first), 144);
    wave.extend(left(&frames(&mut app, 1)));
    assert_eq!(hle(&mut app, "AXGetVoiceLoopCount", &[v]), 1);
    assert_eq!(at(&mut app, second), 88);
    // Now the end belongs to the second block, and the voice stops there.
    hle(&mut app, "AXSetVoiceEndOffsetEx", &[v, 199, second]);
    hle(&mut app, "AXSetVoiceLoop", &[v, 0]);
    wave.extend(left(&frames(&mut app, 1)));
    let ramp = &wave[2..400];
    assert!(ramp.windows(2).all(|w| w[1] - w[0] == 10.), "{ramp:?}");
    assert_eq!(hle(&mut app, "AXIsVoiceRunning", &[v]), 0);
    // An offset in front of the samples is negative.
    let v = voice(&mut app, 0x10000, 10, None);
    let before = hle(&mut app, "AXGetVoiceCurrentOffsetEx", &[v, DATA + 20]);
    assert_eq!(before as i32, -10);
}

#[test]
fn voices_never_click() {
    // A sine wave that is loud where it starts, ends and stops.
    let wave = |i: usize| ((i as f32 * TAU / 100. + 1.2).sin() * 20000.) as i16;
    // A new sound begins with its first sample, which a title fades in by itself. All other
    // changes are ours.
    let limit = 20000. * 0.12;
    for case in ["end", "stop", "free", "steal", "seek", "mute"] {
        let mut app = sample();
        fast(&mut app);
        put(&mut app, DATA, (0..2000).map(wave));
        let v = voice(&mut app, 0xc000, 415, None);
        mix(&mut app, v, 0, [0x8000; 2]);
        hle(&mut app, "AXSetVoiceState", &[v, 1]);
        let mut out = left(&frames(&mut app, 2));
        match case {
            "stop" => _ = hle(&mut app, "AXSetVoiceState", &[v, 0]),
            "free" => _ = hle(&mut app, "AXFreeVoice", &[v]),
            "steal" => {
                for _ in 1..VOICE_COUNT {
                    assert_ne!(hle(&mut app, "AXAcquireVoice", &[1]), 0);
                }
                assert_eq!(hle(&mut app, "AXAcquireVoice", &[2]), v);
            }
            "seek" => _ = hle(&mut app, "AXSetVoiceCurrentOffset", &[v, 390]),
            _ => {}
        }
        out.extend(left(&frames(&mut app, 4)));
        let worst = steepest(&out[4..]);
        assert!(worst < limit, "{case}: {worst}");
        assert_eq!(out.last(), Some(&0.), "{case}");
        assert!(app.process.audio.fading.is_empty(), "{case}");
    }
    // A loop over whole periods is smooth.
    let mut app = sample();
    hle(&mut app, "AXInit", &[]);
    put(&mut app, DATA, (0..200).map(wave));
    let v = voice(&mut app, 0x5555, 199, Some(0));
    mix(&mut app, v, 0, [0x8000; 2]);
    hle(&mut app, "AXSetVoiceState", &[v, 1]);
    let out = left(&frames(&mut app, 20));
    let worst = steepest(&out[24..]);
    assert!(worst < 20000. * TAU / 100. / 3., "{worst}");
}

#[test]
fn the_output_has_the_right_pitch_and_no_images() {
    // 1 kHz and 10 kHz at 32 kHz.
    for (turns, error) in [(1. / 32., 0.005), (10. / 32., 0.02)] {
        let mut app = sample();
        hle(&mut app, "AXInit", &[]);
        assert_eq!(hle(&mut app, "AXGetInputSamplesPerSec", &[]), 32000);
        let sine = |i: f32| (i * turns * TAU).sin() * 10000.;
        put(&mut app, DATA, (0..960).map(|i| sine(i as f32) as i16));
        let v = voice(&mut app, 0x10000, 959, Some(0));
        hle(&mut app, "AXSetVoiceSrcType", &[v, 0]);
        mix(&mut app, v, 0, [0x8000; 2]);
        hle(&mut app, "AXSetVoiceState", &[v, 1]);
        let out = left(&frames(&mut app, 10));
        for (i, x) in out.iter().enumerate().skip(30) {
            let ideal = sine(i as f32 * 2. / 3. - 6.);
            assert!((x - ideal).abs() < 10000. * error, "{i} {x} {ideal}");
        }
        // A frame is the same with the linear resampler apart from the curve.
        hle(&mut app, "AXSetDeviceLinearUpsampler", &[0, 0, 1]);
        assert!(app.process.audio.devices[0].linear);
        frames(&mut app, 1);
    }
}

#[test]
fn volumes_move_with_each_sample() {
    let mut app = sample();
    fast(&mut app);
    put(&mut app, DATA, [16384; 64]);
    let v = voice(&mut app, 0x10000, 63, Some(0));
    mix(&mut app, v, 0, [0x8000; 2]);
    // From 1 to 0 in 512 samples.
    app.process.mem.set(P, 0x8000_ffc0);
    hle(&mut app, "AXSetVoiceVe", &[v, P]);
    hle(&mut app, "AXSetVoiceState", &[v, 1]);
    let out = left(&frames(&mut app, 5));
    for (i, x) in out.iter().enumerate().skip(4) {
        assert_eq!(*x, (16384 - 32 * i as i32).max(0) as f32, "{i}");
    }
    assert_eq!(app.process.mem.word(v + 8), 0);
    // The same for the mix.
    app.process.mem.set(P, 0x8000_0000);
    hle(&mut app, "AXSetVoiceVe", &[v, P]);
    app.process.mem.set(P, 64);
    app.process.mem.fill(P + 4, 92, 0).unwrap();
    hle(&mut app, "AXSetVoiceDeviceMix", &[v, 0, 0, P]);
    let out = frames(&mut app, 2);
    for (i, x) in out.iter().enumerate() {
        assert_eq!(*x, [32 * i as i16, 0]);
    }
}

#[test]
fn starts_can_wait_and_ratios_are_checked() {
    let mut app = sample();
    fast(&mut app);
    put(&mut app, DATA, [5000; 64]);
    let v = voice(&mut app, 0x10000, 63, Some(0));
    hle(&mut app, "AXSetVoiceSrcType", &[v, 0]);
    mix(&mut app, v, 0, [0x8000; 2]);
    assert_eq!(
        hle(&mut app, "AXSetVoiceInitialTimeDelay", &[v, 145]),
        TOO_LONG
    );
    assert_eq!(hle(&mut app, "AXSetVoiceInitialTimeDelay", &[v, 50]), 0);
    hle(&mut app, "AXSetVoiceState", &[v, 1]);
    assert_eq!(
        hle(&mut app, "AXSetVoiceInitialTimeDelay", &[v, 1]),
        RUNNING
    );
    let out = left(&frames(&mut app, 2));
    let start = out.iter().position(|x| *x != 0.);
    assert_eq!(start, Some(50));
    assert!(out[50..].iter().all(|x| *x == 5000.));
    for (ratio, result) in [(1.5f64, 0i32), (-1., -1), (100., -2)] {
        app.process.cpu.fpr[1][0] = ratio.to_bits();
        assert_eq!(hle(&mut app, "AXSetVoiceSrcRatio", &[v]) as i32, result);
        assert_eq!(app.process.audio.voices[&v].step, 0x18000);
    }
}

#[test]
fn a_loop_keeps_its_predictor_and_history() {
    let mut app = sample();
    fast(&mut app);
    // Samples that are 1 at the start. The loop adds 1 to the last sample.
    app.process.mem.fill(DATA, 8, 0x11).unwrap();
    app.process.mem.write(DATA, 1, 0);
    let v = voice(&mut app, 0x10000, 15, Some(2));
    let m = &mut app.process.mem;
    m.write(P, 2, 0);
    m.set(P + 12, 2);
    m.fill(P + 64, 48, 0).unwrap();
    m.write(P + 64 + 4, 2, 0x800);
    m.set(P + 112, 0x10 << 16 | 700);
    m.set(P + 116, 0);
    // The order of titles: the coefficients come last.
    hle(&mut app, "AXSetVoiceAdpcmLoop", &[v, P + 112]);
    hle(&mut app, "AXSetVoiceOffsets", &[v, P]);
    hle(&mut app, "AXSetVoiceAdpcm", &[v, P + 64]);
    hle(&mut app, "AXSetVoiceSrcType", &[v, 0]);
    mix(&mut app, v, 0, [0x8000; 2]);
    hle(&mut app, "AXSetVoiceState", &[v, 1]);
    let out = left(&frames(&mut app, 1));
    for (i, x) in out.iter().enumerate() {
        let expected = if i < 14 { 1 } else { 701 + i % 14 };
        assert_eq!(*x, expected as f32, "{i}");
    }
}

#[test]
fn a_voice_counts_its_begins() {
    let mut app = sample();
    let v = hle(&mut app, "AXAcquireVoice", &[1, 0, 0]);
    let mut call = |name: &str, v: u32| hle(&mut app, name, &[v]);
    assert_eq!(call("AXVoiceIsProtected", v), 0);
    assert_eq!(call("AXVoiceBegin", v), 1);
    assert_eq!(call("AXVoiceBegin", v), 2);
    assert_eq!(call("AXVoiceEnd", v), 1);
    assert_eq!(call("AXVoiceIsProtected", v), 1);
    assert_eq!(call("AXVoiceEnd", v), 0);
    assert_eq!(call("AXVoiceIsProtected", v), 0);
    assert_eq!(call("AXVoiceEnd", v), 0);
    assert_eq!(call("AXVoiceBegin", 0), 0);
    // The next owner of a voice starts again.
    assert_eq!(call("AXVoiceBegin", v), 1);
    call("AXFreeVoice", v);
    assert_eq!(call("AXVoiceIsProtected", v), 0);
    // Also if the voice was taken away for something more important.
    let voices: Vec<u32> = (0..VOICE_COUNT)
        .map(|_| call("AXAcquireVoice", 1))
        .collect();
    assert!(!voices.contains(&0));
    assert_eq!(call("AXVoiceBegin", voices[0]), 1);
    let taken = call("AXAcquireVoice", 2);
    assert_eq!(taken, voices[0]);
    assert_eq!(call("AXVoiceIsProtected", taken), 0);
}

#[test]
fn the_structure_of_a_voice_shows_its_offsets() {
    let mut app = sample();
    fast(&mut app);
    let v = voice(&mut app, 0x10000, 500, Some(20));
    let shown = |app: &mut WiiU| [0, 4, 8, 12, 16].map(|at| app.process.mem.word(v + 0x34 + at));
    assert_eq!(shown(&mut app), [10 << 16 | 1, 20, 500, 0, DATA]);
    hle(&mut app, "AXSetVoiceLoop", &[v, 0]);
    hle(&mut app, "AXSetVoiceLoopOffset", &[v, 30]);
    hle(&mut app, "AXSetVoiceEndOffsetEx", &[v, 400, DATA + 20]);
    hle(&mut app, "AXSetVoiceCurrentOffset", &[v, 7]);
    let expected = [10 << 16, 30, 410, 7, DATA];
    assert_eq!(shown(&mut app), expected);
    hle(&mut app, "AXGetVoiceOffsets", &[v, P]);
    let read = [0, 4, 8, 12, 16].map(|at| app.process.mem.word(P + at));
    assert_eq!(read, expected);
}

#[test]
fn hostile_voices_and_states_do_no_harm() {
    let values = [0, 1, 2, 15, 16, 0x7fff_ffff, 0x8000_0000, u32::MAX];
    let mut app = sample();
    fast(&mut app);
    let v = voice(&mut app, 0x10000, 63, Some(0));
    hle(&mut app, "AXSetVoiceDeviceMix", &[v, 0, 0, DATA]);
    for format in [0, 10, 25] {
        for i in 0..values.len().pow(4) {
            let pick = |n: u32| values[i / values.len().pow(n) % values.len()];
            let m = &mut app.process.mem;
            m.write(P, 2, format);
            m.write(P + 2, 2, i as u32 & 1);
            for n in 0..4 {
                m.set(P + 4 + n * 4, pick(n));
            }
            hle(&mut app, "AXSetVoiceOffsets", &[v, P]);
            app.process.audio.voices.get_mut(&v).unwrap().step = [1 << 16, FASTEST][i / 2 % 2];
            hle(&mut app, "AXSetVoiceState", &[v, 1]);
            let s = &mut app.process;
            s.audio.render(&mut s.mem).unwrap();
            assert_eq!(s.mem.fault, None);
        }
    }
    app.take_audio();
    // Limits that the mixer relies on are checked when a state is loaded.
    let good = app.save_state().unwrap();
    app.process.audio.voices.get_mut(&v).unwrap().step = FASTEST + 1;
    let bad = app.save_state().unwrap();
    app.load_state(&good).unwrap();
    assert!(app.load_state(&bad).is_err());
    app.process.audio.core = 3;
    let bad = app.save_state().unwrap();
    assert!(app.load_state(&bad).is_err());
    // Settings of devices that cannot exist are not kept.
    for i in 0..100 {
        hle(&mut app, "AXRegisterAuxCallback", &[1, i, i, 0x100, 0]);
        hle(&mut app, "AXSetAuxReturnVolume", &[1, i, i, 0]);
    }
    let audio = &app.process.audio;
    assert_eq!((audio.aux.len(), audio.aux_volume.len()), (3, 3));
}

/// Run alone, with `--nocapture`.
#[test]
#[ignore]
fn speed_of_sixty_voices() {
    let mut app = sample();
    hle(&mut app, "AXInit", &[]);
    app.process.mem.fill(DATA, 0x10000, 0x35).unwrap();
    for i in 0..60 {
        let v = voice(&mut app, 0xe000 + i * 0x100, 0x1f000, Some(2));
        let m = &mut app.process.mem;
        m.write(P, 2, [0, 0, 10][i as usize % 3]);
        hle(&mut app, "AXSetVoiceOffsets", &[v, P]);
        for device in 0..2 {
            mix(&mut app, v, device, [0x1000, 0x2000]);
        }
        hle(&mut app, "AXSetVoiceState", &[v, 1]);
    }
    let mut times = vec![];
    for _ in 0..4000 {
        let s = &mut app.process;
        let start = std::time::Instant::now();
        s.audio.render(&mut s.mem).unwrap();
        times.push(start.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(f64::total_cmp);
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let [half, most] = [2000, 3960].map(|i| times[i]);
    println!("60 voices, one frame: mean {mean:.1} us, median {half:.1} us, 99% {most:.1} us");
    assert!(half < 100.);
}
