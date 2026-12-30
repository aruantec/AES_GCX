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
//! - word 9: op 5, gain at 10, addresses at 11:12 and 13:14. Some games have
//!   the same with op 6 and op 7 behind it.
//! - word 15: op 10, the limiter: threshold at 16, number of steps at 17 and
//!   address of a table at 18:19
//! - word 20: op 13, addresses at 21:22, 23:24, 25:26 and 27:28
//! - word 29: op 11, gain at 30, address at 31:32 and the stereo output
//!   pointer at 33:34
//! - word 35: op 14 terminates the list
//!
//! Voice parameter records are linked 160-word blocks. Word 0:1 holds the
//! cached next record and 2:3 the cached own address, which must match the
//! record position. Words 6:7 are the route: five bits for the output from
//! bit 0 on, and as many from bits 16, 21 and 26 on for the three effects. The
//! first two of them are left and right, the third one lets their gains rise,
//! the fourth is the surround channel. In the records of six games the steps
//! were only there with the third bit, and the gain in word 26 with the fourth.
//! Word 8 is the active flag. The gains with their steps are in words 10 to 13
//! for the output and 14 to 25 for the effects. From word 53 the offsets match `ax.rs`: envelope
//! 53 and step 54, loop flag 55, format 56, loop 57:58, end 59:60, cursor
//! 61:62, coefficients 63..78, predictor and scale byte 80, history 81 and
//! 82, 16.16 pitch 83:84, fractional phase 85, sample window 86..89 and loop
//! history 90..92.
//!
//! A title from the first months has an earlier version of the same. Its list has op 5
//! alone behind op 4, the limiter as op 11, the buffers of op 13 as op 14, the output as
//! op 12 without a gain and op 15 at the end. In its records, which are 144 words apart,
//! everything from the envelope on lies five words further back. Assumption: its effects
//! are ops 6 to 8 with the fields of ops 5 to 7. They were not in the lists.
//!
//! Positions are codec elements over the physical byte address space: 4-bit
//! ADPCM nibbles (0x20dcfa52 is physical 0x106e7d29, as traced), PCM8 bytes
//! and PCM16 halfwords. Only the ADPCM format (word 56 = 0) is traced; the
//! PCM8 and PCM16 mappings follow `ax.rs`. A block is 96 stereo frames: the
//! AI DMA points at the op 11 stereo pointer with length 0x0c * 32 bytes =
//! 384, which is 96 interleaved R,L frames, so the 3 ms block runs at
//! 32 kHz. Output is written interleaved R,L at that pointer, clipped to
//! 16 bits. The op 11 gain and the op 0, 1 and 13 targets are parsed and
//! ignored, and so is the surround channel.
//!
//! The table of the limiter has 21 rows of 96 gains, where 0x8000 is one. The first 11
//! fall to -4 dB. Each of them starts one step lower and the last is constant. The
//! other ten rise from there back to one, the last step first. So the row follows from
//! the step that is reached and from whether the block is above the threshold.
//!
//! The effects take turns with three buffers each: what is the first address in
//! one list becomes the second one two lists later. So the sum of the voices
//! goes to the first one, the program changes it, and the second one is mixed
//! into the output with the gain. The buffers of ops 5 and 6 are 0x600 bytes
//! apart and those of op 7 0x480, which are three channels of 96 words.
//! Assumption: left, right and surround follow each other in this order.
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
/// 2 takes one sample of the voice for every frame, whatever the pitch is.
const RESAMPLE: usize = 4;
const ROUTE: usize = 6;
const ACTIVE: usize = 8;
/// 1 for a voice whose loop is refilled while it plays.
const STREAM: usize = 9;
/// The gains of the left and right channel for the output and the effects. The
/// steps are in the words behind them.
const GAIN: usize = 10;
/// The first route bit of the output and of the effects.
const GROUP: [u32; 4] = [0, 16, 21, 26];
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
/// Words that the records of the earlier version have in front of the envelope.
const EARLIER: usize = 5;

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

/// The record at `at`, with its fields where those of the usual version are.
fn load(ram: &MemMut<'_>, at: usize, earlier: bool) -> Option<[u16; RECORD]> {
    let bytes = ram.get(at..at.checked_add(2 * RECORD)?)?;
    let mut record = [0u16; RECORD];
    for (dst, b) in record.iter_mut().zip(bytes.chunks_exact(2)) {
        *dst = u16::from_be_bytes([b[0], b[1]]);
    }
    if earlier {
        record[ENVELOPE..].rotate_left(EARLIER)
    }
    Some(record)
}

fn store(ram: &mut MemMut<'_>, at: usize, mut record: [u16; RECORD], earlier: bool) -> bool {
    if earlier {
        record[ENVELOPE..].rotate_right(EARLIER)
    }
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

/// An effect of the program: gain, buffer for the voices and buffer with the
/// result.
type Effect = (u16, usize, usize);

/// The addresses one render needs: the voice list of op 4, the effects of ops 5
/// to 7 and the stereo output buffer of op 11.
#[derive(Default)]
struct Parsed {
    voices: Option<u32>,
    effects: [Option<Effect>; 3],
    limiter: Option<(u16, u16, usize)>,
    output: Option<u32>,
    /// The list has the ops of the earlier version, and so have the records.
    earlier: bool,
}

/// The sums for the output and the effects, each with both channels.
type Sums = [[[i64; 2]; FRAMES]; 4];

/// A list of either version. Only read as what it is, it has an output.
fn parse(list: &[u16]) -> Option<Parsed> {
    let now = walk(list, false);
    if now.as_ref().is_some_and(|p| p.output.is_some()) {
        return now;
    }
    walk(list, true).filter(|p| p.output.is_some()).or(now)
}

/// Walk the observed command list. An unknown opcode, a truncated field or
/// a missing op 14 terminator rejects the whole list.
fn walk(list: &[u16], earlier: bool) -> Option<Parsed> {
    let mut parsed = Parsed {
        earlier,
        ..Parsed::default()
    };
    let mut at = 0usize;
    loop {
        let op = match *list.get(at)? {
            5 if earlier => {
                at += 1;
                continue;
            }
            12 if earlier => {
                parsed.output = Some(pair(*list.get(at + 3)?, *list.get(at + 4)?));
                at += 5;
                continue;
            }
            op @ 6.. if earlier => op - 1,
            op => op,
        };
        match op {
            14 => break,
            0 | 1 => at += 3,
            4 => {
                parsed.voices = Some(pair(*list.get(at + 1)?, *list.get(at + 2)?));
                at += 3;
            }
            5..=7 => {
                let word = |i: usize| list.get(at + i).copied();
                parsed.effects[usize::from(op) - 5] = Some((
                    word(1)?,
                    physical(pair(word(2)?, word(3)?)),
                    physical(pair(word(4)?, word(5)?)),
                ));
                at += 6;
            }
            10 => {
                let word = |i: usize| list.get(at + i).copied();
                let table = physical(pair(word(3)?, word(4)?));
                parsed.limiter = Some((word(1)?, word(2)?, table));
                at += 5;
            }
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
/// `limiter` holds the step of the limiter from one list to the next.
pub(crate) fn render(ram: &mut MemMut<'_>, pointer: u32, words: u16, limiter: &mut u16) {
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
    let parsed = parse(&list);
    if crate::bus::trace_mail() {
        eprintln!("ax list {}: {list:04x?}", parsed.is_some());
        let earlier = parsed.as_ref().is_some_and(|p| p.earlier);
        let mut at = parsed.as_ref().and_then(|p| p.voices).map_or(0, physical);
        for (n, e) in parsed.iter().flat_map(|p| p.effects.iter().enumerate()) {
            if let &Some((_, to, from)) = e {
                let peak = |at: usize, ch: usize| {
                    let bytes = ram.get(at + ch * FRAMES * 4..at + (ch + 1) * FRAMES * 4);
                    let words = bytes.unwrap_or_default().as_chunks::<4>().0.iter();
                    words.map(|w| i32::from_be_bytes(*w).unsigned_abs()).max()
                };
                let four = |at| [0, 1, 2, 3].map(|ch| peak(at, ch).unwrap_or(0));
                eprintln!("ax effect {n} {to:x} {from:x}: {:?}", four(from));
            }
        }
        for _ in 0..VOICES {
            let Some(r) = load(ram, at, earlier).filter(|_| at != 0) else {
                break;
            };
            if r[ACTIVE] != 0 {
                eprintln!("ax voice {at:08x}: {:04x?}", &r[..100]);
            }
            at = physical(join(&r, NEXT));
        }
    }
    let Some(parsed) = parsed else {
        return;
    };
    let (Some(head), Some(output)) = (parsed.voices, parsed.output) else {
        return;
    };
    let out = physical(output);
    if !ram.holds(out, FRAMES * 4) {
        return;
    }
    let mut sums: Sums = [[[0; 2]; FRAMES]; 4];
    let mut at = physical(head);
    let mut seen = [0usize; VOICES];
    for n in 0..VOICES {
        if at == 0 || seen[..n].contains(&at) {
            break;
        }
        seen[n] = at;
        let Some(mut record) = load(ram, at, parsed.earlier) else {
            break;
        };
        if physical(join(&record, SELF_ADDR)) != at {
            break;
        }
        if active(&record) && matches!(record[FORMAT], 0 | 10 | 25) {
            voice(&mut record, ram, &mut sums);
            store(ram, at, record, parsed.earlier);
        }
        at = physical(join(&record, NEXT));
    }
    let [sum, sends @ ..] = &mut sums;
    for (&effect, send) in parsed.effects.iter().zip(sends) {
        let Some((gain, to, from)) = effect else {
            continue;
        };
        // One channel after the other.
        for ch in 0..2 {
            let Some(back) = ram.get(from + ch * FRAMES * 4..from + (ch + 1) * FRAMES * 4) else {
                break;
            };
            for (frame, word) in sum.iter_mut().zip(back.as_chunks::<4>().0) {
                frame[ch] += i64::from(i32::from_be_bytes(*word)) * i64::from(gain) >> 15;
            }
        }
        if let Some(bytes) = ram.get_mut(to..to + 3 * FRAMES * 4) {
            let words = (0..3).flat_map(|ch| send.iter().map(move |s| s.get(ch).map_or(0, |v| *v)));
            for (dst, v) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                *dst = (v as i32).to_be_bytes();
            }
        }
    }
    if let Some((threshold, steps, table)) = parsed.limiter {
        let loud = |lr: &[i64; 2]| lr.iter().any(|v| v.unsigned_abs() > threshold.into());
        *limiter = (*limiter).min(steps);
        let row = if sum.iter().any(loud) {
            let row = *limiter;
            *limiter = steps;
            Some(row)
        } else if *limiter > 0 {
            *limiter -= 1;
            Some(steps + 1 + *limiter)
        } else {
            None
        };
        let at = |row: u16| table + usize::from(row) * FRAMES * 2;
        if let Some(gains) = row.and_then(|row| ram.get(at(row)..at(row + 1))) {
            for (lr, gain) in sum.iter_mut().zip(gains.as_chunks::<2>().0) {
                *lr = lr.map(|v| v * i64::from(u16::from_be_bytes(*gain)) >> 15);
            }
        }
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
fn voice(record: &mut [u16; RECORD], ram: &MemMut<'_>, sums: &mut Sums) {
    let mut pos = join(record, CURSOR) as usize;
    let direct = record[RESAMPLE] == 2;
    let ratio = if direct {
        1 << 16
    } else {
        join(record, PITCH).min(8 << 16) as usize
    };
    let mut phase = record[PHASE] as usize;
    let mut env = i32::from(record[ENVELOPE]);
    // Group, channel, place and value of the gain, and its step.
    let mut lanes = [(0, 0, 0, 0i32, 0i32); 2 * GROUP.len()];
    let mut used = 0;
    let route = join(record, ROUTE);
    for (group, first) in GROUP.into_iter().enumerate() {
        for ch in 0..2 {
            if route >> first >> ch & 1 != 0 {
                let at = GAIN + 4 * group + 2 * ch;
                let step = if route >> first & 4 != 0 {
                    record[at + 1] as i16
                } else {
                    0
                };
                lanes[used] = (group, ch, at, record[at].into(), step.into());
                used += 1;
            }
        }
    }
    let lanes = &mut lanes[..used];
    'period: for n in 0..FRAMES {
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
        let y = if direct {
            b
        } else {
            a + (((b - a) * phase as i64) >> 16)
        };
        for (group, ch, _, gain, step) in lanes.iter_mut() {
            sums[*group][n][*ch] += (y * i64::from(env) * i64::from(*gain)) >> 30;
            *gain = (*gain + *step).clamp(0, 65535);
        }
        env = (env + i32::from(record[ENVELOPE_STEP] as i16)).clamp(0, 65535);
    }
    record[CURSOR] = (pos >> 16) as u16;
    record[CURSOR + 1] = pos as u16;
    record[PHASE] = phase as u16;
    record[ENVELOPE] = env as u16;
    for (_, _, at, gain, _) in lanes {
        record[*at] = *gain as u16;
    }
}

/// Leads a voice on after its sample at `at`, which is the last one if the end lies
/// there or in the two nibbles behind it that hold no sample. Only that place counts:
/// a loop may start behind the end, which a program moves after the voice has jumped.
/// A program that watches the position must never find it behind the end of a loop.
fn advance(record: &mut [u16; RECORD], at: usize) -> usize {
    let end = join(record, END_ADDR) as usize;
    let header = !matches!(record[FORMAT], 10 | 25) && (at + 1).is_multiple_of(16);
    if at > end || at + if header { 2 } else { 0 } < end {
        return at + 1;
    }
    if record[LOOP_FLAG] == 0 {
        return end + 1;
    }
    // New data goes on where the old one ended, so only its scale is loaded.
    let kept = if record[STREAM] == 1 { 1 } else { 3 };
    record.copy_within(LOOP_HISTORY..LOOP_HISTORY + kept, SCALE);
    join(record, LOOP_ADDR) as usize
}

/// Decode one sample at `pos` from main memory and advance the position.
fn next(record: &mut [u16; RECORD], ram: &MemMut<'_>, pos: &mut usize) -> Option<i16> {
    let end = join(record, END_ADDR) as usize;
    if *pos > end && record[LOOP_FLAG] == 0 {
        return None;
    }
    // States of earlier versions hold the place behind the end.
    if *pos == end + 1 && record[FORMAT] == 0 && pos.is_multiple_of(16) {
        *pos = advance(record, end);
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
    *pos = advance(record, *pos);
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
        put16(mem2, at + 2 * ROUTE + 2, 3);
        put16(mem2, at + 2 * ACTIVE, 1);
        put16(mem2, at + 2 * GAIN, 0x4000);
        put16(mem2, at + 2 * (GAIN + 2), 0x4000);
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
        render(&mut m, pointer, words, &mut 0);
    }

    /// The voices, the limiter with a table in the first bank, and the output.
    fn short_list(ram: &mut [u8], threshold: u16, steps: u16) {
        let words: [u16; 15] = [
            4, 0x9000, 0x1000, 10, threshold, steps, 0x8000, 0x1000, 11, 0x7fff, 0x9000, 0x2800,
            0x9000, 0x3000, 14,
        ];
        for (i, w) in words.iter().enumerate() {
            put16(ram, LIST + 2 * i, *w);
        }
    }

    /// One voice of 16-bit samples in both channels at full gain.
    fn halfwords(mem2: &mut [u8], values: impl Iterator<Item = i16>) {
        record(mem2);
        for (at, value) in values.enumerate() {
            put16(mem2, SAMPLES + 2 * at, value as u16)
        }
        for (word, value) in [
            (FORMAT, 10),
            (LOOP_ADDR, 0x0800),
            (LOOP_ADDR + 1, 0x1000),
            (END_ADDR, 0x0800),
            (END_ADDR + 1, 0x1000 + 0x3ff),
            (CURSOR, 0x0800),
            (CURSOR + 1, 0x1000),
            (GAIN, 0x8000),
            (GAIN + 2, 0x8000),
            (ENVELOPE, 0x8000),
        ] {
            put16(mem2, PB + 2 * word, value)
        }
    }

    fn left(mem2: &[u8]) -> Vec<i16> {
        let frames = mem2[OUTPUT..OUTPUT + FRAMES * 4].as_chunks::<4>().0;
        frames
            .iter()
            .map(|f| i16::from_be_bytes([f[2], f[3]]))
            .collect()
    }

    #[test]
    fn the_earlier_version_sounds_the_same() {
        let play = |earlier: bool| {
            let (mut ram, mut mem2) = memory();
            short_list(&mut ram, 0x8000, 10);
            halfwords(&mut mem2, 100..1000);
            put16(&mut mem2, PB + 2 * ENVELOPE_STEP, 3);
            if earlier {
                let words: [u16; 32] = [
                    0, 0x8010, 0x0000, 1, 0x8010, 0x0100, 4, 0x9000, 0x1000, 5, 11, 0x8000, 10,
                    0x9000, 0x2300, 14, 0x9000, 0x2400, 0x9000, 0x2500, 0x9000, 0x2600, 0x9000,
                    0x2700, 12, 0x9000, 0x2800, 0x9000, 0x3000, 15, 0, 0,
                ];
                for (i, w) in words.iter().enumerate() {
                    put16(&mut ram, LIST + 2 * i, *w);
                }
                let fields = PB + 2 * ENVELOPE..PB + 2 * RECORD;
                mem2[fields].rotate_right(2 * EARLIER);
            }
            let mut sound = vec![];
            for _ in 0..3 {
                run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
                sound.extend(left(&mem2));
            }
            sound
        };
        let sound = play(true);
        assert!(sound[1..].iter().all(|&s| s >= 100));
        assert_eq!(sound, play(false));
    }

    #[test]
    fn a_voice_without_conversion_ignores_its_pitch() {
        let (mut ram, mut mem2) = memory();
        short_list(&mut ram, 0x8000, 10);
        halfwords(&mut mem2, 100..1000);
        put16(&mut mem2, PB + 2 * RESAMPLE, 2);
        put16(&mut mem2, PB + 2 * PITCH, 0);
        run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
        assert_eq!(left(&mem2), (100..100 + FRAMES as i16).collect::<Vec<_>>());
        run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
        assert_eq!(left(&mem2)[0], 100 + FRAMES as i16);
    }

    #[test]
    fn a_refilled_loop_goes_on_with_the_history_of_its_end() {
        for (stream, expected) in [(1, 100), (0, 7)] {
            let (_, mut mem2) = memory();
            record(&mut mem2);
            for (word, value) in [
                (STREAM, stream),
                (LOOP_FLAG, 1),
                (LOOP_ADDR + 1, 0x4002),
                (LOOP_HISTORY, 0),
                (LOOP_HISTORY + 1, 7),
                // The first predictor repeats the last sample.
                (COEFF, 2048),
                (HISTORY[0], 100),
                (END_ADDR + 1, 0x4010),
            ] {
                put16(&mut mem2, PB + 2 * word, value)
            }
            let ram = &mut [][..];
            let banks = MemMut::new(ram, &mut mem2);
            let mut voice = load(&banks, 0x1000_0000 + PB, false).unwrap();
            let mut pos = 0x2000_400f;
            assert_eq!(next(&mut voice, &banks, &mut pos), Some(100));
            assert_eq!(next(&mut voice, &banks, &mut pos), Some(expected));
            assert_eq!(pos, 0x2000_4003);
        }
    }

    #[test]
    fn a_loop_that_ends_with_the_block_stands_at_its_start() {
        for (looped, place) in [(1, 0x1000), (0, 0x1000 + FRAMES as u16)] {
            let (mut ram, mut mem2) = memory();
            short_list(&mut ram, 0x8000, 10);
            halfwords(&mut mem2, 100..1000);
            put16(&mut mem2, PB + 2 * RESAMPLE, 2);
            put16(&mut mem2, PB + 2 * LOOP_FLAG, looped);
            let end = 0x1000 + FRAMES as u16 - 1;
            put16(&mut mem2, PB + 2 * END_ADDR + 2, end);
            run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
            assert_eq!(get16(&mem2, PB / 2 + CURSOR + 1), place);
            put16(&mut mem2, PB + 2 * CURSOR + 2, end);
            run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
            assert_eq!(left(&mem2)[..2], [99 + FRAMES as i16, 100 * looped as i16]);
        }
    }

    #[test]
    fn a_loop_may_start_behind_the_end() {
        let (mut ram, mut mem2) = memory();
        short_list(&mut ram, 0x8000, 10);
        halfwords(&mut mem2, 100..1000);
        put16(&mut mem2, PB + 2 * RESAMPLE, 2);
        put16(&mut mem2, PB + 2 * LOOP_FLAG, 1);
        put16(&mut mem2, PB + 2 * END_ADDR + 2, 0x1001);
        put16(&mut mem2, PB + 2 * LOOP_ADDR + 2, 0x1100);
        run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
        assert_eq!(left(&mem2)[..4], [100, 101, 356, 357]);
        assert_eq!(get16(&mem2, PB / 2 + ACTIVE), 1);
        assert_eq!(
            get16(&mem2, PB / 2 + CURSOR + 1),
            0x1100 + FRAMES as u16 - 2
        );
    }

    #[test]
    fn the_limiter_falls_at_a_loud_block_and_rises_again() {
        let (mut ram, mut mem2) = memory();
        short_list(&mut ram, 1000, 2);
        // Two steps: three rows that fall and two that rise.
        let rows: [u16; 5] = [0x7000, 0x6800, 0x4000, 0x7800, 0x6000];
        for (n, gain) in rows.iter().enumerate() {
            for i in 0..FRAMES {
                put16(&mut ram, 0x1000 + 2 * (n * FRAMES + i), *gain)
            }
        }
        let mut step = 0;
        let mut heard = Vec::new();
        for level in [2000i16, 2000, 800, 2000, 800, 800, 800] {
            halfwords(&mut mem2, std::iter::repeat_n(level, 400));
            put16(&mut mem2, PB + 2 * RESAMPLE, 2);
            let mut m = MemMut::new(&mut ram, &mut mem2);
            render(&mut m, LIST_POINTER, 0x0080, &mut step);
            let sound = left(&mem2);
            assert!(sound.iter().all(|s| *s == sound[0]));
            heard.push((sound[0], step));
        }
        let gain = |level: i32, gain: u16| (level * i32::from(gain) >> 15) as i16;
        assert_eq!(
            heard,
            [
                (gain(2000, rows[0]), 2),
                (gain(2000, rows[2]), 2),
                (gain(800, rows[4]), 1),
                (gain(2000, rows[1]), 2),
                (gain(800, rows[4]), 1),
                (gain(800, rows[3]), 0),
                (800, 0),
            ]
        );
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
        assert_eq!(get16(&mem2[PB..], GAIN), 0x4000);
        assert_eq!(get16(&mem2[PB..], GAIN + 2), 0x4000);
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
        // Fetch 96 is the end nibble 0x4003, which leads back at once.
        assert_eq!(get16(&mem2[PB..], CURSOR + 1), 0x4002);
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
        put16(&mut mem2, PB + 2 * ROUTE + 2, 3 | 4);
        put16(&mut mem2, PB + 2 * GAIN, 0);
        put16(&mut mem2, PB + 2 * (GAIN + 2), 0);
        put16(&mut mem2, PB + 2 * (GAIN + 1), 0x4000);
        put16(&mut mem2, PB + 2 * (GAIN + 3), 0x4000);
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
        assert_eq!(get16(&mem2[PB..], GAIN), 0xffff);
        assert_eq!(get16(&mem2[PB..], GAIN + 2), 0xffff);
    }

    #[test]
    fn effects_get_their_voices_and_come_back_with_their_gain() {
        let (mut ram, mut mem2) = memory();
        let effect = |op: u16, gain, to, from| [op, gain, 0x8000, to, 0x8000, from];
        let mut list = vec![4, 0x9000, 0x1000];
        list.extend(effect(5, 0x8000, 0x400, 0x1000));
        list.extend(effect(6, 0x4000, 0x1600, 0x2200));
        list.extend(effect(7, 0x8000, 0x2800, 0x3400));
        list.extend([11, 0x8000, 0x9000, 0x2800, 0x9000, 0x3000, 14]);
        for (i, w) in list.iter().enumerate() {
            put16(&mut ram, LIST + 2 * i, *w);
        }
        record(&mut mem2);
        samples(&mut mem2);
        // Left to the first effect, right to the last one with rising gain, and the
        // surround channel of the second one.
        put16(&mut mem2, PB + 2 * ROUTE, 1 | 8 << 5 | (2 | 4) << 10);
        put16(&mut mem2, PB + 2 * ROUTE + 2, 8);
        put16(&mut mem2, PB + 2 * (GAIN + 4), 0x8000);
        put16(&mut mem2, PB + 2 * (GAIN + 14), 0x4000);
        put16(&mut mem2, PB + 2 * (GAIN + 15), 0x0100);
        let word =
            |m: &mut [u8], at: usize, v: i32| m[at..at + 4].copy_from_slice(&v.to_be_bytes());
        word(&mut ram, 0x1000 + 4 * 5, 100);
        word(&mut ram, 0x2200 + 4 * (FRAMES + 5), -30);
        word(&mut ram, 0x3400 + 4 * (2 * FRAMES + 5), 1000);
        run(&mut ram, &mut mem2, LIST_POINTER, 0x0080);
        let sent = |at: usize, ch: usize, n: usize| {
            let at = at + 4 * (ch * FRAMES + n);
            i32::from_be_bytes(ram[at..at + 4].try_into().unwrap())
        };
        assert_eq!([0, 1, 95].map(|n| sent(0x400, 0, n)), [0, 2, 2]);
        assert_eq!([0, 1, 95].map(|n| sent(0x400, 1, n)), [0; 3]);
        assert_eq!([0, 1, 95].map(|n| sent(0x2800, 1, n)), [0, 1, 2]);
        assert!(ram[0x1600..0x1600 + 12 * FRAMES].iter().all(|b| *b == 0));
        // The results only come from the other buffers, as right and left.
        for n in 0..FRAMES {
            let expected = if n == 5 { [-15i16, 100] } else { [0; 2] };
            let at = OUTPUT + 4 * n;
            let is = [at, at + 2].map(|p| i16::from_be_bytes([mem2[p], mem2[p + 1]]));
            assert_eq!(is, expected, "frame {n}");
        }
        assert_eq!(get16(&mem2[PB..], GAIN + 4), 0x8000);
        assert_eq!(get16(&mem2[PB..], GAIN + 14), 0x4000 + 96 * 0x100);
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
