//! Mailbox-level stereo mix for the observed BABE descriptor family.
//! Offsets are 16-bit words. Cursors and histories live in the guest
//! parameter blocks, including at the boundary between two DMA periods.
pub(crate) mod wii;
use crate::mixer::Mixer;
const FRAMES: usize = 160;
const WORDS: usize = 94;
fn addr(a: u16, b: u16) -> usize {
    ((a as usize) << 16) | b as usize
}
fn mem(a: u16, b: u16) -> usize {
    addr(a, b) & 0x3ff_ffff
}
fn clip(v: i64) -> i16 {
    v.clamp(-32768, 32767) as i16
}

// Approximate the stereo output stage with a linked soft knee. Preserve
// the channel ratio and unit slope below the knee. ADPCM prediction still
// uses hard saturation and is independent of the final output gain.
fn output(pair: [i64; 2]) -> [i16; 2] {
    const KNEE: i64 = 7 * 4096;
    let peak = pair[0].abs().max(pair[1].abs());
    if peak <= KNEE {
        return pair.map(|s| s as i16);
    }
    let excess = peak - KNEE;
    let room = i64::from(i16::MAX) - KNEE;
    let limit = KNEE + room * excess / (room + excess);
    pair.map(|s| (s * limit / peak) as i16)
}

pub(crate) fn render(mix: &mut Mixer, ram: &mut [u8], aram: &[u8], pointer: u32, words: u16) {
    let p = (pointer & 0x3ff_ffff) as usize;
    let Some(list) = ram.get(p..p + 2 * usize::from(words.min(1024))) else {
        return;
    };
    let word = |i: usize| u16::from_be_bytes([list[i * 2], list[i * 2 + 1]]);
    // Require a coherent voice-list/process pair and a terminal stereo
    // output descriptor. Auxiliary sends and reverb are not modeled.
    let mut voices = None;
    let mut dest = None;
    for i in 0..(list.len() / 2).saturating_sub(5) {
        if word(i) == 2 && word(i + 3) == 3 && voices.is_none() {
            voices = Some(mem(word(i + 1), word(i + 2)))
        }
        if word(i) == 14 && word(i + 5) == 15 {
            dest = Some(mem(word(i + 3), word(i + 4)));
            break;
        }
    }
    let (Some(mut cursor), Some(dst)) = (voices, dest) else {
        return;
    };
    if dst == 0 || dst + FRAMES * 4 > ram.len() {
        return;
    }
    let mut sum = [[0i64; 2]; FRAMES];
    let mut seen = [0usize; 96];
    for n in 0..seen.len() {
        if cursor == 0 || seen[..n].contains(&cursor) {
            break;
        }
        seen[n] = cursor;
        let Some(block) = ram.get_mut(cursor..cursor + WORDS * 2) else {
            break;
        };
        let mut v: [u16; WORDS] =
            std::array::from_fn(|i| u16::from_be_bytes([block[2 * i], block[2 * i + 1]]));
        if mem(v[2], v[3]) != cursor {
            break;
        }
        cursor = mem(v[0], v[1]);

        if v[7] != 1 || !matches!(v[56], 0 | 10 | 25) {
            continue;
        }
        voice(&mut v, aram, &mut sum);
        mix.active += 1;
        for (pair, x) in block.as_chunks_mut::<2>().0.iter_mut().zip(v) {
            *pair = x.to_be_bytes()
        }
    }
    for (out, s) in ram[dst..dst + FRAMES * 4]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        // Voice gains are L/R. AI DMA consumes R/L pairs.
        .zip(sum.into_iter().flat_map(|lr| output([lr[1], lr[0]])))
    {
        mix.peak = mix.peak.max(s.unsigned_abs());
        *out = s.to_be_bytes()
    }
    mix.mixed += 2
}

/// Leads a voice on after its sample at `at`, which is the last one if the end lies
/// there or in the two nibbles behind it that hold no sample. Only that place counts:
/// a loop may start behind the end, which a program moves after the voice has jumped.
/// A program that watches the position must never find it behind the end of a loop.
fn advance(v: &mut [u16; WORDS], at: usize) -> usize {
    let end = addr(v[59], v[60]);
    let header = !matches!(v[56], 10 | 25) && (at + 1).is_multiple_of(16);
    if at > end || at + if header { 2 } else { 0 } < end {
        return at + 1;
    }
    if v[55] == 0 {
        return end + 1;
    }
    v.copy_within(90..93, 80);
    addr(v[57], v[58])
}

fn next(v: &mut [u16; WORDS], aram: &[u8], pos: &mut usize) -> Option<i16> {
    let end = addr(v[59], v[60]);
    if *pos > end && v[55] == 0 {
        return None;
    }
    // States of earlier versions hold the place behind the end.
    if *pos == end + 1 && v[56] == 0 && pos.is_multiple_of(16) {
        *pos = advance(v, end);
    }
    let sample = match v[56] {
        10 => {
            let p = *pos * 2;
            i16::from_be_bytes(aram.get(p..p + 2)?.try_into().ok()?)
        }
        25 => i16::from(*aram.get(*pos)? as i8) << 8,
        _ => {
            // ADPCM positions are nibble offsets. The first two nibbles
            // of each 16-nibble frame select the predictor and scale.
            if *pos % 16 < 2 {
                v[80] = *aram.get(*pos / 2)? as u16;
                *pos = (*pos & !15) + 2
            }
            let byte = *aram.get(*pos / 2)?;
            let nib = if *pos & 1 == 0 { byte >> 4 } else { byte & 15 };
            let residual = (((nib << 4) as i8 >> 4) as i64) << (v[80] & 15);
            let k = 63 + ((v[80] >> 4 & 7) * 2) as usize;
            let pred = (v[k] as i16 as i64) * (v[81] as i16 as i64)
                + (v[k + 1] as i16 as i64) * (v[82] as i16 as i64);
            let y = clip(residual + ((pred + 1024) >> 11));
            v[82] = v[81];
            v[81] = y as u16;
            y
        }
    };
    *pos = advance(v, *pos);
    Some(sample)
}

fn voice(v: &mut [u16; WORDS], aram: &[u8], sum: &mut [[i64; 2]; FRAMES]) {
    let mut pos = addr(v[61], v[62]);
    let ratio = if v[4] == 2 {
        65536
    } else {
        addr(v[83], v[84]).min(8 << 16)
    };
    let mut phase = v[85] as usize;
    let mut env = v[50] as i32;
    let mut gain = [v[9] as i32, v[11] as i32];
    'period: for frame in sum {
        phase += ratio;
        while phase >= 65536 {
            let Some(sample) = next(v, aram, &mut pos) else {
                v[7] = 0;
                break 'period;
            };
            v.copy_within(87..90, 86);
            v[89] = sample as u16;
            phase -= 65536;
        }
        let a = v[88] as i16 as i64;
        let b = v[89] as i16 as i64;
        let y = if v[4] == 2 {
            b
        } else {
            a + (((b - a) * phase as i64) >> 16)
        };
        for ch in 0..2 {
            if v[6] & (1 << ch) != 0 {
                frame[ch] += (y * i64::from(env) * i64::from(gain[ch])) >> 30;
                if v[6] & 8 != 0 {
                    gain[ch] = (gain[ch] + v[10 + ch * 2] as i16 as i32).clamp(0, 65535);
                }
            }
        }
        env = (env + v[51] as i16 as i32).clamp(0, 65535)
    }
    v[61] = (pos >> 16) as u16;
    v[62] = pos as u16;
    v[85] = phase as u16;
    v[50] = env as u16;
    v[9] = gain[0] as u16;
    v[11] = gain[1] as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn output_is_linear_then_compresses_linked_stereo_peaks() {
        assert_eq!(output([28672, -1536]), [28672, -1536]);
        let mut last = 0;
        for peak in (28672..=65536).step_by(2) {
            let [l, r] = output([peak, -peak / 2]);
            assert!(l >= last && l < i16::MAX);
            assert!((l + 2 * r).abs() <= 1);
            last = l;
        }
    }
    #[test]
    fn disabled_routes_and_inactive_ramps_do_not_leak() {
        let mut v = [0u16; WORDS];
        v[4] = 2;
        v[6] = 1;
        v[7] = 1;
        v[9] = 16384;
        v[10] = 8;
        v[11] = 32768;
        v[50] = 32768;
        v[56] = 10;
        v[60] = 159;
        let mut sum = [[0; 2]; FRAMES];
        voice(&mut v, &[0x10, 0x00].repeat(FRAMES), &mut sum);
        assert!(sum.iter().all(|&pair| pair == [2048, 0]));
        assert_eq!(v[9], 16384);
    }
    #[test]
    fn a_loop_that_ends_with_the_block_stands_at_its_start() {
        let mut v = [0u16; WORDS];
        v[4] = 2;
        v[55] = 1;
        v[56] = 10;
        v[58] = 16;
        v[60] = 15 + FRAMES as u16;
        v[62] = 16;
        let mut sum = [[0; 2]; FRAMES];
        voice(&mut v, &[0x10, 0x00].repeat(FRAMES + 16), &mut sum);
        assert_eq!(v[62], 16);
    }
    #[test]
    fn stereo_command_and_fractional_cursor() {
        let mut ram = vec![0u8; 2048];
        let mut mix = Mixer::default();
        for (pair, w) in ram[32..]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip([2u16, 0, 128, 3, 14, 0, 0, 0, 512, 15])
        {
            pair.copy_from_slice(&w.to_be_bytes())
        }
        let mut pb = [0u16; WORDS];
        pb[3] = 128;
        pb[6] = 3;
        pb[7] = 1;
        pb[9] = 32768;
        pb[11] = 16384;
        pb[50] = 32768;
        pb[56] = 10;
        pb[60] = 81;
        pb[84] = 32768;
        for (pair, w) in ram[128..].as_chunks_mut::<2>().0.iter_mut().zip(pb) {
            pair.copy_from_slice(&w.to_be_bytes())
        }
        let aram = [0x10, 0x00].repeat(82);
        render(&mut mix, &mut ram, &aram, 32, 10);
        assert_eq!(
            &ram[512..528],
            &[0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 8, 0, 8, 0, 16, 0]
        );
        assert_eq!(ram[128 + 125], 80);
        assert_eq!(mix.peak, 4096);
        render(&mut mix, &mut ram, &aram, 32, 10);
        assert_eq!(ram[128 + 15], 0);
        assert_eq!(&ram[512..516], &[8, 0, 16, 0]);
        assert!(ram[532..1152].iter().all(|n| *n == 0));
    }
    #[test]
    fn adpcm_history_and_loop_restart() {
        let mut pb = [0u16; WORDS];
        pb[55] = 1;
        pb[58] = 2;
        pb[60] = 3;
        pb[63] = 2048;
        pb[90] = 1;
        pb[91] = 4;
        let mut pos = 0;
        let mut sample = || next(&mut pb, &[1, 0x2f], &mut pos);
        assert_eq!(sample(), Some(4));
        assert_eq!(sample(), Some(2));
        assert_eq!(sample(), Some(8));
    }
}
