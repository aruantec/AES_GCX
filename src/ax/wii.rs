//! Wii AX command-list rendering, from the observed mail pair and command
//! list layout of a real disc trace.
//!
//! Addresses are 30-bit physical addresses: MEM1 from 0 and MEM2 from
//! 0x10000000, with the cached 0x80/0x90 and uncached 0xC0/0xD0 aliases
//! folded onto the same banks (https://wiibrew.org/wiki/Memory_Map). All
//! access goes through `crate::mem::MemMut`, which resolves both banks and
//! rejects ranges that leave one bank or fall into the gap between them.
//!
//! Observed mail pair: 0xBABE with the list length in 16-bit words in the low
//! half (0x0080), then a second mail carrying the list pointer. The pair
//! repeats every 2,187,000 guest CPU cycles, which is 3 ms at the 729 MHz
//! Broadway clock.
//!
//! Observed command list, as 16-bit big-endian words:
//! - word 0: op 0, address at 1:2
//! - word 3: op 1, address at 4:5
//! - word 6: op 4, voice parameter list address at 7:8
//! - word 9: op 5, gain at 10, addresses at 11:12 and 13:14
//! - word 15: op 10, four words at 16..19
//! - word 20: op 13, addresses at 21:22, 23:24, 25:26 and 27:28
//! - word 29: op 11, gain at 30, address at 31:32 and the stereo output
//!   pointer at 33:34
//! - word 35: op 14 terminates the list
//!
//! Voice parameter records are linked 160-word blocks. Word 0:1 holds the
//! cached next record and 2:3 the cached own address, which must match the
//! record position. Word 7 is the route (bit 0 left, bit 1 right, bit 3
//! volume ramp), word 8 the active flag, words 10 and 12 the channel gains
//! with steps in 11 and 13. From word 53 the offsets match `ax.rs`: envelope
//! 53 and step 54, loop flag 55, format 56, loop 57:58, end 59:60, cursor
//! 61:62, coefficients 63..78, predictor and scale byte 80, history 81 and
//! 82, 16.16 pitch 83:84, fractional phase 85, sample window 86..89 and loop
//! history 90..92.
//!
//! Positions are codec elements over the physical byte address space: 4-bit
//! ADPCM nibbles (0x20dcfa52 is physical 0x106e7d29, as traced), PCM8 bytes
//! and PCM16 halfwords. Only the ADPCM format (word 56 = 0) is traced; the
//! PCM8 and PCM16 mappings follow `ax.rs`. A block is 96 stereo frames: the
//! AI DMA points at the op 11 stereo pointer with length 0x0c * 32 bytes =
//! 384, which is 96 interleaved R,L frames, so the 3 ms block runs at
//! 32 kHz. Output is written interleaved R,L at that pointer, clipped to
//! 16 bits. The op 5 and 11 gains and the op 0, 1, 10 and 13 targets are
//! parsed and ignored.
use crate::mem::MemMut;

/// 30-bit physical mask: cached and uncached aliases collapse onto MEM1
/// (0x0000_0000) and MEM2 (0x1000_0000).
const PHYSICAL: u32 = 0x3fff_ffff;
/// Stereo frames per observed 3 ms mail: the AI DMA length 0x0c * 32 bytes
/// is exactly 96 interleaved R,L frames (32 kHz).
const FRAMES: usize = 96;
/// One voice parameter record in 16-bit words.
const RECORD: usize = 160;
/// Longest voice chain walked per mail.
const VOICES: usize = 96;

// Voice parameter record word offsets.
const NEXT: usize = 0;
const SELF_ADDR: usize = 2;
const ROUTE: usize = 7;
const ACTIVE: usize = 8;
const GAIN: [usize; 2] = [10, 12];
const GAIN_STEP: [usize; 2] = [11, 13];
const ENVELOPE: usize = 53;
const ENVELOPE_STEP: usize = 54;
const LOOP_FLAG: usize = 55;
const FORMAT: usize = 56;
const LOOP_ADDR: usize = 57;
const END_ADDR: usize = 59;
const CURSOR: usize = 61;
const COEFF: usize = 63;
const SCALE: usize = 80;
const HISTORY: [usize; 2] = [81, 82];
const PITCH: usize = 83;
const PHASE: usize = 85;
const WINDOW: usize = 86;
const LOOP_HISTORY: usize = 90;

fn pair(high: u16, low: u16) -> u32 {
    u32::from(high) << 16 | u32::from(low)
}

fn physical(address: u32) -> usize {
    (address & PHYSICAL) as usize
}

fn clip(value: i64) -> i16 {
    value.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16
}

fn read8(ram: &MemMut<'_>, at: usize) -> Option<u8> {
    ram.get(at..at.checked_add(1)?).map(|b| b[0])
}

fn read16(ram: &MemMut<'_>, at: usize) -> Option<u16> {
    let b = ram.get(at..at.checked_add(2)?)?;
    Some(u16::from_be_bytes([b[0], b[1]]))
}

fn join(record: &[u16; RECORD], at: usize) -> u32 {
    pair(record[at], record[at + 1])
}

fn load(ram: &MemMut<'_>, at: usize) -> Option<[u16; RECORD]> {
    let bytes = ram.get(at..at.checked_add(2 * RECORD)?)?;
    let mut record = [0u16; RECORD];
    for (dst, b) in record.iter_mut().zip(bytes.chunks_exact(2)) {
        *dst = u16::from_be_bytes([b[0], b[1]]);
    }
    Some(record)
}

fn store(ram: &mut MemMut<'_>, at: usize, record: &[u16; RECORD]) -> bool {
    match at
        .checked_add(2 * RECORD)
        .and_then(|end| ram.get_mut(at..end))
    {
        Some(bytes) => {
            for (dst, w) in bytes.chunks_exact_mut(2).zip(record) {
                dst.copy_from_slice(&w.to_be_bytes());
            }
            true
        }
        None => false,
    }
}

/// The addresses one render needs: the voice list of op 4 and the stereo
/// output buffer of op 11.
#[derive(Default)]
struct Parsed {
    voices: Option<u32>,
    output: Option<u32>,
}

/// Walk the observed command list. An unknown opcode, a truncated field or
/// a missing op 14 terminator rejects the whole list.
fn parse(list: &[u16]) -> Option<Parsed> {
    let mut parsed = Parsed::default();
    let mut at = 0usize;
    loop {
        match *list.get(at)? {
            14 => break,
            0 | 1 => at += 3,
            4 => {
                parsed.voices = Some(pair(*list.get(at + 1)?, *list.get(at + 2)?));
                at += 3;
            }
            5 => at += 6,
            10 => at += 5,
            13 => at += 9,
            11 => {
                parsed.output = Some(pair(*list.get(at + 4)?, *list.get(at + 5)?));
                at += 6;
            }
            _ => return None,
        }
    }
    Some(parsed)
}

/// A record plays while its active word reads 1, the traced playing value.
fn active(record: &[u16; RECORD]) -> bool {
    record[ACTIVE] == 1
}

/// Render the command list of `words` 16-bit words at `pointer`.
pub(crate) fn render(ram: &mut MemMut<'_>, pointer: u32, words: u16) {
    let list_at = physical(pointer);
    let count = usize::from(words);
    let len = count.checked_mul(2);
    let bytes = len.and_then(|len| ram.get(list_at..list_at.checked_add(len)?));
    let Some(bytes) = bytes else {
        return;
    };
    let list: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|b| u16::from_be_bytes([b[0], b[1]]))
        .collect();
    let Some(parsed) = parse(&list) else {
        return;
    };
    let (Some(head), Some(output)) = (parsed.voices, parsed.output) else {
        return;
    };
    let out = physical(output);
    if !ram.holds(out, FRAMES * 4) {
        return;
    }
    let mut sum = [[0i64; 2]; FRAMES];
    let mut at = physical(head);
    let mut seen = [0usize; VOICES];
    for n in 0..VOICES {
        if at == 0 || seen[..n].contains(&at) {
            break;
        }
        seen[n] = at;
        let Some(mut record) = load(ram, at) else {
            break;
        };
        if physical(join(&record, SELF_ADDR)) != at {
            break;
        }
        if active(&record) && matches!(record[FORMAT], 0 | 10 | 25) {
            voice(&mut record, ram, &mut sum);
            store(ram, at, &record);
        }
        at = physical(join(&record, NEXT));
    }
    if let Some(dst) = ram.get_mut(out..out + FRAMES * 4) {
        for (frame, lr) in dst.chunks_exact_mut(4).zip(sum) {
            // Voice gains are L/R. AI DMA consumes R/L pairs.
            frame[..2].copy_from_slice(&clip(lr[1]).to_be_bytes());
            frame[2..].copy_from_slice(&clip(lr[0]).to_be_bytes());
        }
    }
}

/// Mix one active record over the block and write its state back.
fn voice(record: &mut [u16; RECORD], ram: &MemMut<'_>, sum: &mut [[i64; 2]; FRAMES]) {
    let mut pos = join(record, CURSOR) as usize;
    let ratio = join(record, PITCH).min(8 << 16) as usize;
    let mut phase = record[PHASE] as usize;
    let mut env = i32::from(record[ENVELOPE]);
    let route = record[ROUTE];
    let mut gain = [i32::from(record[GAIN[0]]), i32::from(record[GAIN[1]])];
    'period: for frame in sum.iter_mut() {
        phase += ratio;
        while phase >= 65536 {
            let Some(sample) = next(record, ram, &mut pos) else {
                record[ACTIVE] = 0;
                break 'period;
            };
            record.copy_within(WINDOW + 1..WINDOW + 4, WINDOW);
            record[WINDOW + 3] = sample as u16;
            phase -= 65536;
        }
        let a = i64::from(record[WINDOW + 2] as i16);
        let b = i64::from(record[WINDOW + 3] as i16);
        let y = a + (((b - a) * phase as i64) >> 16);
        for ch in 0..2 {
            if route & (1 << ch) != 0 {
                frame[ch] += (y * i64::from(env) * i64::from(gain[ch])) >> 30;
                if route & 8 != 0 {
                    gain[ch] = (gain[ch] + i32::from(record[GAIN_STEP[ch]] as i16)).clamp(0, 65535);
                }
            }
        }
        env = (env + i32::from(record[ENVELOPE_STEP] as i16)).clamp(0, 65535);
    }
    record[CURSOR] = (pos >> 16) as u16;
    record[CURSOR + 1] = pos as u16;
    record[PHASE] = phase as u16;
    record[ENVELOPE] = env as u16;
    record[GAIN[0]] = gain[0] as u16;
    record[GAIN[1]] = gain[1] as u16;
}

/// Decode one sample at `pos` from main memory and advance the position.
fn next(record: &mut [u16; RECORD], ram: &MemMut<'_>, pos: &mut usize) -> Option<i16> {
    let end = join(record, END_ADDR) as usize;
    if *pos > end {
        if record[LOOP_FLAG] == 0 {
            return None;
        }
        *pos = join(record, LOOP_ADDR) as usize;
        if *pos > end {
            return None;
        }
        record.copy_within(LOOP_HISTORY..LOOP_HISTORY + 3, SCALE);
    }
    let sample = match record[FORMAT] {
        10 => read16(ram, (*pos).checked_mul(2)?)? as i16,
        25 => (read8(ram, *pos)? as i8 as i16) << 8,
        _ => {
            // ADPCM: every 16-nibble frame opens with a predictor and scale
            // byte, then fourteen signed 4-bit residuals.
            if *pos % 16 < 2 {
                record[SCALE] = u16::from(read8(ram, *pos / 2)?);
                *pos = (*pos & !15) + 2;
            }
            let byte = read8(ram, *pos / 2)?;
            let nibble = if *pos & 1 == 0 { byte >> 4 } else { byte & 15 };
            let residual = i64::from(((nibble << 4) as i8) >> 4) << (record[SCALE] & 15);
            let k = COEFF + ((record[SCALE] >> 4 & 7) * 2) as usize;
            let predicted = i64::from(record[k] as i16) * i64::from(record[HISTORY[0]] as i16)
                + i64::from(record[k + 1] as i16) * i64::from(record[HISTORY[1]] as i16);
            let y = clip(residual + ((predicted + 1024) >> 11));
            record[HISTORY[1]] = record[HISTORY[0]];
            record[HISTORY[0]] = y as u16;
            y
        }
    };
    *pos += 1;
    Some(sample)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Test layout: the command list in MEM1, the voice record and its
    // samples in MEM2, as in the traced mails.
    const LIST: usize = 0x200;
    const PB: usize = 0x1000;
    const SECOND: usize = 0x1140;
    const SAMPLES: usize = 0x2000;
    const OUTPUT: usize = 0x3000;
    const SCRATCH: [usize; 6] = [0x2100, 0x2200, 0x2300, 0x2400, 0x2800, 0x2900];

    const LIST_POINTER: u32 = 0x8000_0200;
    const LIST_POINTER_UNCACHED: u32 = 0xc000_0200;

    fn memory() -> (Vec<u8>, Vec<u8>) {
        (vec![0u8; 0x4000], vec![0u8; 0x4000])
    }

    fn put16(bytes: &mut [u8], at: usize, value: u16) {
        bytes[at..at + 2].copy_from_slice(&value.to_be_bytes());
    }

    fn get16(bytes: &[u8], word: usize) -> u16 {
        let at = 2 * word;
        u16::from_be_bytes([bytes[at], bytes[at + 1]])
    }

    /// The traced eight-command list: op 0, 1, 4, 5, 10, 13, 11 and the op
    /// 14 terminator, with the voice list and stereo output in MEM2.
    fn command_list(ram: &mut [u8]) {
        let words: [u16; 36] = [
            0, 0x8010, 0x0000, 1, 0x8010, 0x0100, 4, 0x9000, 0x1000, 5, 0x4000, 0x9000, 0x2100,
            0x9000, 0x2200, 10, 0x8010, 0x0200, 0x9000, 0x2300, 13, 0x9000, 0x2400, 0x9000, 0x2500,
            0x9000, 0x2600, 0x9000, 0x2700, 11, 0x7fff, 0x9000, 0x2800, 0x9000, 0x3000, 14,
        ];
        for (i, w) in words.iter().enumerate() {
            put16(ram, LIST + 2 * i, *w);
        }
    }

    /// A record with the traced fields: route 3, active 1, 0.5 gains and
    /// envelope, ADPCM, 1:1 pitch and the sample data at MEM2 0x1000_2000.
    /// The 0x100-byte sample region is handled in codec elements: its ADPCM
    /// nibble address is 0x2000_4000 (twice physical, as traced).
    fn record(mem2: &mut [u8]) {
        let at = PB;
        put16(mem2, at + 2 * NEXT, 0);
        put16(mem2, at + 2 * NEXT + 2, 0);
        put16(mem2, at + 2 * SELF_ADDR, 0x9000);
        put16(mem2, at + 2 * SELF_ADDR + 2, 0x1000);
        put16(mem2, at + 2 * ROUTE, 3);
        put16(mem2, at + 2 * ACTIVE, 1);
        put16(mem2, at + 2 * GAIN[0], 0x4000);
        put16(mem2, at + 2 * GAIN[1], 0x4000);
        put16(mem2, at + 2 * ENVELOPE, 0x4000);
        put16(mem2, at + 2 * FORMAT, 0);
        put16(mem2, at + 2 * LOOP_FLAG, 0);
        put16(mem2, at + 2 * LOOP_ADDR, 0x2000);
        put16(mem2, at + 2 * LOOP_ADDR + 2, 0x4000);
        put16(mem2, at + 2 * END_ADDR, 0x2000);
        put16(mem2, at + 2 * END_ADDR + 2, 0x4200);
        put16(mem2, at + 2 * CURSOR, 0x2000);
        put16(mem2, at + 2 * CURSOR + 2, 0x4000);
        put16(mem2, at + 2 * PITCH, 0x0001);
        put16(mem2, at + 2 * PITCH + 2, 0x0000);
    }

    /// ADPCM stream: each 8-byte frame is a zero predictor and scale byte
    /// and seven bytes of +4 nibbles, so every sample decodes to +4.
    fn samples(mem2: &mut [u8]) {
        for frame in mem2[SAMPLES..SAMPLES + 0x100].chunks_exact_mut(8) {
            frame[0] = 0;
            frame[1..].fill(0x44);
        }
    }

    fn run(ram: &mut [u8], mem2: &mut [u8], pointer: u32, words: u16) {
        let mut m = MemMut::new(ram, mem2);
        render(&mut m, pointer, words);
    }

    #[test]
    fn adpcm_voice_mixes_into_the_mem2_stereo_buffer() {
        let (mut ram, mut mem2) = memory();
        command_list(&mut ram);
        record(&mut mem2);
        samples(&mut mem2);
        run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
        // The sample window starts empty, so frame 0 is silent. Frames
        // 1..95 carry +4 * 0.5 * 0.5 = 1 in both channels as R,L pairs.
        assert_eq!(&mem2[OUTPUT..OUTPUT + 4], &[0, 0, 0, 0]);
        for frame in 1..FRAMES {
            let at = OUTPUT + 4 * frame;
            assert_eq!(
                &mem2[at..at + 4],
                &[0x00, 0x01, 0x00, 0x01],
                "frame {frame}"
            );
        }
        // Only the stereo pointer was written: every other traced target
        // keeps its zeroed contents.
        assert!(mem2[OUTPUT + FRAMES * 4..].iter().all(|&b| b == 0));
        for at in SCRATCH {
            assert!(
                mem2[at..at + 0x100].iter().all(|&b| b == 0),
                "scratch {at:#x}"
            );
        }
        // The record advanced 96 samples plus the two header nibbles of each
        // of the seven ADPCM frames it entered: 0x2000_4000 to 0x2000_406e.
        assert_eq!(get16(&mem2[PB..], CURSOR), 0x2000);
        assert_eq!(get16(&mem2[PB..], CURSOR + 1), 0x406e);
        assert_eq!(get16(&mem2[PB..], NEXT), 0);
        assert_eq!(get16(&mem2[PB..], ACTIVE), 1);
        assert_eq!(get16(&mem2[PB..], GAIN[0]), 0x4000);
        assert_eq!(get16(&mem2[PB..], GAIN[1]), 0x4000);
        assert_eq!(get16(&mem2[PB..], ENVELOPE), 0x4000);
        assert_eq!(get16(&mem2[PB..], SCALE), 0);
        assert_eq!(get16(&mem2[PB..], HISTORY[0]), 4);
        assert_eq!(get16(&mem2[PB..], HISTORY[1]), 4);
        // Sample data is untouched.
        assert_eq!(&mem2[SAMPLES..SAMPLES + 2], &[0x00, 0x44]);
    }

    #[test]
    fn linked_records_mix_and_bad_chains_stop() {
        let (mut ram, mut mem2) = memory();
        command_list(&mut ram);
        record(&mut mem2);
        samples(&mut mem2);
        // A wrong self address stops the walk before any write-back.
        put16(&mut mem2, PB + 2 * SELF_ADDR + 2, 0x2000);
        let untouched = mem2.clone();
        run(&mut ram, &mut mem2, LIST_POINTER_UNCACHED, 0x0080);
        assert_eq!(mem2, untouched);
        // An inactive record is skipped without a write-back either.
        put16(&mut mem2, PB + 2 * SELF_ADDR + 2, 0x1000);
        put16(&mut mem2, PB + 2 * ACTIVE, 0);
        let untouched = mem2.clone();
        run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
        assert_eq!(mem2, untouched);
        // Two active records pointing at each other mix once each; the walk
        // stops at the repeat.
        put16(&mut mem2, PB + 2 * ACTIVE, 1);
        let copy: Vec<u8> = mem2[PB..PB + 2 * RECORD].to_vec();
        mem2[SECOND..SECOND + 2 * RECORD].copy_from_slice(&copy);
        put16(&mut mem2, PB + 2 * NEXT, 0x9000);
        put16(&mut mem2, PB + 2 * NEXT + 2, 0x1140);
        put16(&mut mem2, SECOND + 2 * SELF_ADDR, 0x9000);
        put16(&mut mem2, SECOND + 2 * SELF_ADDR + 2, 0x1140);
        put16(&mut mem2, SECOND + 2 * NEXT, 0x9000);
        put16(&mut mem2, SECOND + 2 * NEXT + 2, 0x1000);
        run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
        assert_eq!(&mem2[OUTPUT..OUTPUT + 4], &[0, 0, 0, 0]);
        for frame in 1..FRAMES {
            let at = OUTPUT + 4 * frame;
            assert_eq!(
                &mem2[at..at + 4],
                &[0x00, 0x02, 0x00, 0x02],
                "frame {frame}"
            );
        }
        assert_eq!(get16(&mem2[PB..], CURSOR + 1), 0x406e);
        assert_eq!(get16(&mem2[SECOND..], CURSOR + 1), 0x406e);
    }

    #[test]
    fn loop_restart_continues_and_end_without_loop_clears_active() {
        // Loop flag set: the pair of nibbles between 0x2000_4002 and
        // 0x2000_4003 repeats forever.
        let (mut ram, mut mem2) = memory();
        command_list(&mut ram);
        record(&mut mem2);
        samples(&mut mem2);
        put16(&mut mem2, PB + 2 * LOOP_FLAG, 1);
        put16(&mut mem2, PB + 2 * LOOP_ADDR + 2, 0x4002);
        put16(&mut mem2, PB + 2 * END_ADDR + 2, 0x4003);
        run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
        assert_eq!(&mem2[OUTPUT..OUTPUT + 4], &[0, 0, 0, 0]);
        for frame in 1..FRAMES {
            let at = OUTPUT + 4 * frame;
            assert_eq!(
                &mem2[at..at + 4],
                &[0x00, 0x01, 0x00, 0x01],
                "frame {frame}"
            );
        }
        // Fetch 96 ends on the even step, one past the end nibble 0x4003.
        assert_eq!(get16(&mem2[PB..], CURSOR + 1), 0x4004);
        assert_eq!(get16(&mem2[PB..], ACTIVE), 1);
        // No loop flag: the third fetch runs past the end, the voice stops
        // and its active word clears.
        let (mut ram, mut mem2) = memory();
        command_list(&mut ram);
        record(&mut mem2);
        samples(&mut mem2);
        put16(&mut mem2, PB + 2 * END_ADDR + 2, 0x4003);
        run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
        assert_eq!(&mem2[OUTPUT..OUTPUT + 4], &[0, 0, 0, 0]);
        assert_eq!(&mem2[OUTPUT + 4..OUTPUT + 8], &[0x00, 0x01, 0x00, 0x01]);
        assert!(
            mem2[OUTPUT + 8..OUTPUT + FRAMES * 4]
                .iter()
                .all(|&b| b == 0)
        );
        assert_eq!(get16(&mem2[PB..], ACTIVE), 0);
        assert_eq!(get16(&mem2[PB..], CURSOR + 1), 0x4004);
    }

    #[test]
    fn malformed_lists_and_bad_outputs_write_nothing() {
        let setup = || {
            let (mut ram, mut mem2) = memory();
            command_list(&mut ram);
            record(&mut mem2);
            samples(&mut mem2);
            (ram, mem2)
        };
        // Unknown opcode at word 6.
        let (mut ram, mut mem2) = setup();
        put16(&mut ram, LIST + 12, 0x0099);
        let expected = mem2.clone();
        run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
        assert_eq!(mem2, expected);
        // The op 14 terminator at word 35 is outside `words`.
        let (mut ram, mut mem2) = setup();
        let expected = mem2.clone();
        run(&mut ram, &mut mem2, LIST_POINTER, 35);
        assert_eq!(mem2, expected);
        // `words` ending inside the op 4 fields.
        let (mut ram, mut mem2) = setup();
        let expected = mem2.clone();
        run(&mut ram, &mut mem2, LIST_POINTER, 7);
        assert_eq!(mem2, expected);
        // Zero words.
        let (mut ram, mut mem2) = setup();
        let expected = mem2.clone();
        run(&mut ram, &mut mem2, LIST_POINTER, 0);
        assert_eq!(mem2, expected);
        // Stereo output pointer outside both banks.
        let (mut ram, mut mem2) = setup();
        put16(&mut ram, LIST + 2 * 33, 0x9020);
        let expected = mem2.clone();
        run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
        assert_eq!(mem2, expected);
        // An unsupported voice format is skipped like an inactive record.
        let (mut ram, mut mem2) = setup();
        put16(&mut mem2, PB + 2 * FORMAT, 7);
        let expected = mem2.clone();
        run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
        assert_eq!(mem2, expected);
    }

    #[test]
    fn pcm_formats_read_codec_elements_as_physical_addresses() {
        // PCM16: cursor 4 is halfword 4, read at MEM1 physical bytes 8, 10.
        let (mut ram, mut mem2) = memory();
        command_list(&mut ram);
        record(&mut mem2);
        put16(&mut mem2, PB + 2 * FORMAT, 10);
        put16(&mut mem2, PB + 2 * CURSOR, 0);
        put16(&mut mem2, PB + 2 * CURSOR + 2, 4);
        put16(&mut mem2, PB + 2 * END_ADDR + 2, 0x7fff);
        put16(&mut ram, 8, 0x1000);
        put16(&mut ram, 10, 0x1000);
        put16(&mut ram, 12, 0x1000);
        run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
        // A 0x1000 sample at 0.5 * 0.5 gains is 1024 in the second frame.
        assert_eq!(&mem2[OUTPUT..OUTPUT + 4], &[0, 0, 0, 0]);
        assert_eq!(&mem2[OUTPUT + 4..OUTPUT + 8], &[0x04, 0x00, 0x04, 0x00]);
        assert_eq!(get16(&mem2[PB..], CURSOR + 1), 100);
        // PCM8: cursor 2 is byte 2, 0x40 as signed 8-bit shifted up.
        let (mut ram, mut mem2) = memory();
        command_list(&mut ram);
        record(&mut mem2);
        put16(&mut mem2, PB + 2 * FORMAT, 25);
        put16(&mut mem2, PB + 2 * CURSOR, 0);
        put16(&mut mem2, PB + 2 * CURSOR + 2, 2);
        put16(&mut mem2, PB + 2 * END_ADDR + 2, 0x7fff);
        ram[2] = 0x40;
        run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
        assert_eq!(&mem2[OUTPUT..OUTPUT + 4], &[0, 0, 0, 0]);
        assert_eq!(&mem2[OUTPUT + 4..OUTPUT + 8], &[0x10, 0x00, 0x10, 0x00]);
        assert_eq!(get16(&mem2[PB..], CURSOR + 1), 98);
    }

    #[test]
    fn volume_ramp_walks_the_gains_and_clamps() {
        let (mut ram, mut mem2) = memory();
        command_list(&mut ram);
        record(&mut mem2);
        samples(&mut mem2);
        // Route with the ramp bit; gains start at zero and step by 0.5.
        put16(&mut mem2, PB + 2 * ROUTE, 3 | 8);
        put16(&mut mem2, PB + 2 * GAIN[0], 0);
        put16(&mut mem2, PB + 2 * GAIN[1], 0);
        put16(&mut mem2, PB + 2 * GAIN_STEP[0], 0x4000);
        put16(&mut mem2, PB + 2 * GAIN_STEP[1], 0x4000);
        run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
        // Each frame uses the gain before its step is added; frame 0 is
        // silent from the empty window, then the gains rise to the clamp.
        for (frame, level) in [(1usize, 1u16), (2, 2), (3, 3), (4, 3), (FRAMES - 1, 3)] {
            let at = OUTPUT + 4 * frame;
            let bytes = level.to_be_bytes();
            assert_eq!(
                &mem2[at..at + 4],
                &[bytes[0], bytes[1], bytes[0], bytes[1]],
                "frame {frame}"
            );
        }
        assert_eq!(get16(&mem2[PB..], GAIN[0]), 0xffff);
        assert_eq!(get16(&mem2[PB..], GAIN[1]), 0xffff);
    }

    #[test]
    fn observed_protocol_constants() {
        assert_eq!(0xbabe_u32 << 16 | 0x0080, 0xbabe_0080);
        // 3 ms of the 729 MHz Broadway clock and of 32 kHz audio.
        assert_eq!(729_000_000u64 * 3 / 1000, 2_187_000);
        assert_eq!(FRAMES * 1000 / 3, 32_000);
        // The AI DMA length 0x0c * 32 bytes is this block exactly.
        assert_eq!(FRAMES * 4, 0x0c * 32);
        assert_eq!(RECORD * 2, 320);
    }
}
