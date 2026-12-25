//! Wii U AX voice ADPCM (format 0) decoding with the loop restart the voice
//! ABI describes. ABI: the public WUT header `include/sndcore2/voice.h`
//! (v1.9.2, December 2026): `AXSetVoiceAdpcm(AXVoice *, AXVoiceAdpcm *)`,
//! `AXSetVoiceAdpcmLoop(AXVoice *, AXVoiceAdpcmLoopData *)` and
//! `AX_VOICE_FORMAT_ADPCM = 0`. `AXVoiceAdpcm` is 0x28 bytes: sixteen
//! `int16` coefficients at 0x00 (eight predictor pairs, 1.11 fixed point),
//! `uint16 gain` at 0x20, `uint16 predScale` at 0x22, `int16 prevSample[2]`
//! at 0x24. `AXVoiceAdpcmLoopData` is 6 bytes: `uint16 predScale` at 0x00,
//! `int16 prevSample[2]` at 0x02.
//!
//! Sample data is the DSP ADPCM described by the GameCube DSP User's Manual
//! (Duddie, 2005, GNU FDL), the rule the project's own Wii paths already
//! apply (`dsp_lle.rs` accelerator, `ax.rs` voices): a frame is 16 nibbles
//! (8 bytes). Its first byte is the frame header, predictor index in the
//! high nibble (bits 6..4 used) and scale exponent in the low nibble (bits
//! 3..0); the other 14 nibbles are samples. A nibble is four-bit two's
//! complement and, shifted left by the scale, is the residual:
//! `y = clamp(residual + ((a1*yn1 + a2*yn2 + 1024) >> 11))`, then
//! `yn2 = yn1` and `yn1 = y`.
//!
//! Cursor semantics: positions count nibbles, the unit
//! the AX voice offsets (`AXVoiceOffsets` loop, end and current offset) use
//! for an ADPCM voice. Each `sample` call consumes one sample: it returns
//! that sample and advances `pos` by one nibble. A `pos` on one of the two
//! header nibbles of a frame (`pos % 16 < 2`) first loads the frame header
//! byte into the predictor/scale state and moves to the frame's first
//! sample nibble (`(pos & !15) + 2`), so 16 nibbles yield 14 samples and the
//! next call starts the next frame. A voice that starts or seeks into the
//! middle of a frame keeps the header of the frame decoded last, or the
//! `predScale` from `configure` / `set_loop`, which is why the ABI carries
//! that byte.
//!
//! Assumptions, not measurements of hardware:
//! - `prevSample[0]` is the newest history sample (yn1) and `prevSample[1]`
//!   the one before it (yn2).
//! - `predScale` acts through its low byte, like the frame header byte:
//!   predictor index in bits 6..4, scale shift in bits 3..0. The shift is
//!   not bounded (0..15), as in the project's other ADPCM paths.
//! - `configure` sets the running state and, until `set_loop` is called,
//!   also the state a loop starts from. `set_loop` replaces only the loop
//!   state and leaves the running state alone.
//! - `gain` is kept from `AXSetVoiceAdpcm` but not applied here: the public
//!   header gives no scaling rule for it and the voice volume is mixed
//!   separately.
//! - Structures outside of the memory are errors, samples there are zero.
use super::Memory;
use serde::{Deserialize, Serialize};

/// `AXVoiceAdpcm` as the guest lays it out.
const ADPCM_SIZE: usize = 0x28;
const GAIN: usize = 0x20;
const PRED_SCALE: usize = 0x22;
const PREV_SAMPLE: usize = 0x24;
/// `AXVoiceAdpcmLoopData` as the guest lays it out.
const LOOP_SIZE: usize = 0x6;

/// Predictor/scale state of one ADPCM voice, the frame header handling and
/// the loop restart. Saved with the voice; no host state is kept.
#[derive(Default, Serialize, Deserialize)]
pub(super) struct Decoder {
    /// The eight predictor pairs from `AXSetVoiceAdpcm`.
    coefficients: [i16; 16],
    /// The `gain` field from `AXSetVoiceAdpcm`, kept for the ABI.
    gain: u16,
    /// The predictor/scale byte in force: predictor index in bits 6..4,
    /// scale exponent in bits 3..0.
    pred_scale: u16,
    /// History samples, `[0]` the newest (yn1) and `[1]` the one before.
    prev: [i16; 2],
    /// State a loop starts from: `AXSetVoiceAdpcmLoop` or, without that call, the
    /// `AXSetVoiceAdpcm` values.
    loop_scale: u16,
    loop_prev: [i16; 2],
    /// `AXSetVoiceAdpcmLoop` was called. Titles call it before `AXSetVoiceAdpcm`.
    loop_known: bool,
}

impl Decoder {
    /// `AXSetVoiceAdpcm`: read `AXVoiceAdpcm` at `p`. The predictors, the
    /// predictor/scale byte and both history samples become the running
    /// state and, unless `set_loop` was called, the loop state as well. The
    /// sample position is the caller's and is not touched.
    pub(super) fn configure(&mut self, mem: &mut super::Memory, p: u32) -> Result<(), String> {
        let bytes = read(mem, p, ADPCM_SIZE, "AXVoiceAdpcm")?;
        for (i, c) in self.coefficients.iter_mut().enumerate() {
            *c = i16_at(&bytes, 2 * i);
        }
        self.gain = u16_at(&bytes, GAIN);
        self.pred_scale = u16_at(&bytes, PRED_SCALE);
        self.prev = [i16_at(&bytes, PREV_SAMPLE), i16_at(&bytes, PREV_SAMPLE + 2)];
        if !self.loop_known {
            self.loop_scale = self.pred_scale;
            self.loop_prev = self.prev;
        }
        Ok(())
    }

    /// `AXSetVoiceAdpcmLoop`: read `AXVoiceAdpcmLoopData` at `p`. This is the
    /// predictor/scale byte and the two history samples a looping voice
    /// resumes with at its loop offset; the running state stays as it is
    /// until the caller reports the wrap with `restart`.
    pub(super) fn set_loop(&mut self, mem: &mut super::Memory, p: u32) -> Result<(), String> {
        let bytes = read(mem, p, LOOP_SIZE, "AXVoiceAdpcmLoopData")?;
        self.loop_scale = u16_at(&bytes, 0);
        self.loop_prev = [i16_at(&bytes, 2), i16_at(&bytes, 4)];
        self.loop_known = true;
        Ok(())
    }

    /// Loads the state of the loop. A stream keeps its history, as the loop is the
    /// next block of the same sound.
    pub(super) fn restart(&mut self, stream: bool) {
        self.pred_scale = self.loop_scale;
        if !stream {
            self.prev = self.loop_prev;
        }
    }

    /// Decodes samples from the absolute nibble `pos` to `end` with it, until `out` is
    /// full. Returns their number and moves `pos` behind them. On the two header nibbles of
    /// a frame the header byte replaces the predictor/scale byte, even after a loop, and
    /// `pos` moves to the first sample of the frame. Memory that does not exist reads as 0.
    pub(super) fn fill(&mut self, mem: &Memory, pos: &mut u32, end: u32, out: &mut [i16]) -> usize {
        let mut n = 0;
        while n < out.len() && *pos <= end {
            let frame = *pos & !15;
            let mut bytes = [0u8; 8];
            // At the end of the memory, a part of the frame may be there.
            if let Ok(data) = mem.view(frame / 2, 8) {
                bytes.copy_from_slice(data);
            } else {
                for (i, byte) in bytes.iter_mut().enumerate() {
                    let data = mem.view((frame / 2).saturating_add(i as u32), 1);
                    *byte = data.map_or(0, |d| d[0]);
                }
            }
            if *pos % 16 < 2 {
                self.pred_scale = u16::from(bytes[0]);
                *pos = frame + 2;
            }
            let shift = self.pred_scale & 15;
            let pair = usize::from(self.pred_scale >> 4 & 7) * 2;
            let [a1, a2] = [0, 1].map(|i| i64::from(self.coefficients[pair + i]));
            let [mut y1, mut y2] = self.prev.map(i64::from);
            let first = (*pos % 16) as usize;
            let last = end.saturating_sub(frame).min(15).max(*pos % 16) as usize;
            let count = (last + 1 - first).min(out.len() - n);
            for (i, out) in (first..).zip(&mut out[n..n + count]) {
                let byte = bytes[i / 2];
                let nibble = if i & 1 == 0 { byte } else { byte << 4 };
                // Four-bit two's complement, shifted by the frame's scale exponent.
                let residual = i64::from(nibble as i8 >> 4) << shift;
                let y = residual + ((a1 * y1 + a2 * y2 + 1024) >> 11);
                y2 = y1;
                y1 = y.clamp(-32768, 32767);
                *out = y1 as i16;
            }
            self.prev = [y1 as i16, y2 as i16];
            n += count;
            *pos = pos.saturating_add(count as u32);
        }
        n
    }

    /// One sample at a nibble offset, the form of the tests below.
    #[cfg(test)]
    fn sample(
        &mut self,
        mem: &mut super::Memory,
        base: u32,
        pos: &mut u32,
        looped: bool,
    ) -> Result<i16, String> {
        if looped {
            self.restart(false);
        }
        let mut at = base * 2 + *pos;
        let mut out = [0];
        assert_eq!(self.fill(mem, &mut at, u32::MAX, &mut out), 1);
        *pos = at - base * 2;
        Ok(out[0])
    }
}

/// Copy `len` bytes at `p` for a structure the guest names.
fn read(mem: &mut super::Memory, p: u32, len: usize, what: &str) -> Result<Vec<u8>, String> {
    if !Memory::range(p, len) {
        return Err(format!("{what} outside application memory at {p:08x}"));
    }
    let mut bytes = vec![0u8; len];
    mem.bytes(p, &mut bytes)?;
    Ok(bytes)
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([b[at], b[at + 1]])
}

fn i16_at(b: &[u8], at: usize) -> i16 {
    i16::from_be_bytes([b[at], b[at + 1]])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Guest addresses of the sample stream, the AXVoiceAdpcm and the loop
    /// data.
    const DATA: u32 = 0x0010_0000;
    const ADPCM: u32 = 0x0010_4000;
    const LOOP: u32 = 0x0010_4100;

    /// Synthetic predictor pairs in 1.11 fixed point, by predictor index.
    const COEFFICIENTS: [i16; 16] = [
        0,
        0, // 0: no prediction
        0x0800,
        0, // 1: 1.0 * yn1
        0,
        0x0800, // 2: 1.0 * yn2
        0x0400,
        0x0400, // 3: 0.5 * (yn1 + yn2)
        0x1000,
        -0x0800, // 4: 2.0 * yn1 - 1.0 * yn2
        0x7fff,
        0, // 5: largest positive coefficient
        0,
        i16::MIN, // 6: -16.0 * yn2
        0x0800,
        0, // 7: 1.0 * yn1
    ];

    /// A decoder configured through AXSetVoiceAdpcm with the synthetic
    /// coefficients, the given predictor/scale byte and history.
    fn configured(m: &mut Memory, pred_scale: u16, prev: [i16; 2]) -> Decoder {
        let mut bytes = [0u8; ADPCM_SIZE];
        for (i, c) in COEFFICIENTS.iter().enumerate() {
            bytes[2 * i..2 * i + 2].copy_from_slice(&c.to_be_bytes());
        }
        bytes[GAIN..GAIN + 2].copy_from_slice(&0x4000u16.to_be_bytes());
        bytes[PRED_SCALE..PRED_SCALE + 2].copy_from_slice(&pred_scale.to_be_bytes());
        bytes[PREV_SAMPLE..PREV_SAMPLE + 2].copy_from_slice(&prev[0].to_be_bytes());
        bytes[PREV_SAMPLE + 2..PREV_SAMPLE + 4].copy_from_slice(&prev[1].to_be_bytes());
        m.put(ADPCM, &bytes).unwrap();
        let mut d = Decoder::default();
        d.configure(m, ADPCM).unwrap();
        d
    }

    /// Put a stream of ADPCM frames at DATA.
    fn stream(m: &mut Memory, frames: &[u8]) {
        m.put(DATA, frames).unwrap();
    }

    /// Put AXVoiceAdpcmLoopData at LOOP.
    fn loop_data(m: &mut Memory, pred_scale: u16, prev: [i16; 2]) {
        let mut bytes = [0u8; LOOP_SIZE];
        bytes[..2].copy_from_slice(&pred_scale.to_be_bytes());
        bytes[2..4].copy_from_slice(&prev[0].to_be_bytes());
        bytes[4..6].copy_from_slice(&prev[1].to_be_bytes());
        m.put(LOOP, &bytes).unwrap();
    }

    #[test]
    fn a_frame_header_is_read_then_fourteen_samples_follow() {
        // Frame one: predictor 1 (1.0 * yn1), scale 0, fourteen nibbles of 1,
        // so each sample adds one to the one before from a zero history.
        // Frame two: predictor 0, scale 0, fourteen nibbles of 8 (-8).
        let mut m = Memory::new();
        stream(
            &mut m,
            &[
                0x10, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x00, 0x88, 0x88, 0x88, 0x88, 0x88,
                0x88, 0x88,
            ],
        );
        let mut d = configured(&mut m, 0, [0, 0]);
        let mut pos = 0;
        for n in 1..=14i16 {
            assert_eq!(d.sample(&mut m, DATA, &mut pos, false).unwrap(), n);
            // The two header nibbles are skipped, then one nibble per sample.
            assert_eq!(pos, 2 + n as u32);
        }
        assert_eq!(pos, 16, "the frame's 16 nibbles are used up");
        // The next call reads the next frame's header byte at DATA + 8. With
        // predictor 1 still in force it would add the history (14) instead.
        assert_eq!(d.sample(&mut m, DATA, &mut pos, false).unwrap(), -8);
        assert_eq!(pos, 19);
    }

    #[test]
    fn nibbles_are_signed_and_shifted_by_the_frames_scale() {
        // Predictor 0 (no prediction), scale 3: the residual is the
        // sign-extended nibble shifted left by 3. Nibbles 7, 8, f, 1.
        let mut m = Memory::new();
        stream(&mut m, &[0x03, 0x78, 0xf1]);
        let mut d = configured(&mut m, 0, [0, 0]);
        let mut pos = 0;
        let mut out = Vec::new();
        for _ in 0..4 {
            out.push(d.sample(&mut m, DATA, &mut pos, false).unwrap());
        }
        assert_eq!(out, [56, -64, -8, 8]);
        assert_eq!(pos, 6);
    }

    #[test]
    fn the_prediction_takes_the_pair_and_rounds_the_fixed_point_sum() {
        // Predictor 3 is half of each history sample, rounded through the
        // +1024 term before the shift: half values round toward +infinity.
        let mut m = Memory::new();
        stream(&mut m, &[0x30, 0x00, 0x00]);
        for (prev, expected) in [
            ([1, 0], 1),
            ([0, 1], 1),
            ([-1, 0], 0),
            ([120, -21], 50),
            ([100, -20], 40),
            ([-2, -1], -1),
        ] {
            let mut d = configured(&mut m, 0, prev);
            let mut pos = 0;
            let got = d.sample(&mut m, DATA, &mut pos, false).unwrap();
            assert_eq!(got, expected, "{prev:?}");
        }
        // Predictor 4 is 2.0 * yn1 - 1.0 * yn2: (2*300 - 100) = 500.
        stream(&mut m, &[0x40, 0x00, 0x00]);
        let mut d = configured(&mut m, 0, [300, 100]);
        let mut pos = 0;
        assert_eq!(d.sample(&mut m, DATA, &mut pos, false).unwrap(), 500);
    }

    #[test]
    fn a_large_prediction_clamps_and_the_clamped_sample_is_history() {
        // Predictor 5 (largest positive coefficient) with the largest history
        // saturates upward twice; predictor 6 is -16.0 * yn2 downward.
        let mut m = Memory::new();
        stream(
            &mut m,
            &[0x50, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x60, 0x00],
        );
        let mut d = configured(&mut m, 0, [32767, 0]);
        let mut pos = 0;
        assert_eq!(d.sample(&mut m, DATA, &mut pos, false).unwrap(), 32767);
        // The second sample predicts from the clamped 32767 as well.
        assert_eq!(d.sample(&mut m, DATA, &mut pos, false).unwrap(), 32767);
        let mut d = configured(&mut m, 0, [0, 32767]);
        let mut pos = 16;
        assert_eq!(d.sample(&mut m, DATA, &mut pos, false).unwrap(), -32768);
    }

    #[test]
    fn history_shifts_through_yn1_and_yn2() {
        // Frame A: predictor 0, nibbles 3 and 5 give outputs 3 and 5, so the
        // history is [5, 3]. Frame B: predictor 2 (1.0 * yn2) with zero
        // nibbles: the first sample reads the older value 3, then the
        // history is [3, 5] and the next sample reads 5.
        let mut m = Memory::new();
        stream(
            &mut m,
            &[0x00, 0x35, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00],
        );
        let mut d = configured(&mut m, 0, [0, 0]);
        let mut pos = 0;
        assert_eq!(d.sample(&mut m, DATA, &mut pos, false).unwrap(), 3);
        assert_eq!(d.sample(&mut m, DATA, &mut pos, false).unwrap(), 5);
        pos = 16;
        assert_eq!(d.sample(&mut m, DATA, &mut pos, false).unwrap(), 3);
        assert_eq!(d.sample(&mut m, DATA, &mut pos, false).unwrap(), 5);
    }

    #[test]
    fn a_loop_restarts_from_the_loop_data() {
        // Frame: predictor 1 with zero nibbles, so each sample repeats the
        // rounded history. Loop data: predictor 2 (1.0 * yn2) and history
        // [7, 2000].
        let mut m = Memory::new();
        stream(&mut m, &[0x10, 0x00, 0x00]);
        loop_data(&mut m, 0x20, [7, 2000]);
        let mut d = configured(&mut m, 0, [0, 0]);
        d.set_loop(&mut m, LOOP).unwrap();
        let mut pos = 0;
        assert_eq!(d.sample(&mut m, DATA, &mut pos, false).unwrap(), 0);
        // A loop at the frame start uses the loop history, and the frame
        // header byte still replaces the loop predictor byte.
        pos = 0;
        assert_eq!(d.sample(&mut m, DATA, &mut pos, true).unwrap(), 7);
        // A loop into the middle of the frame skips the header, so the loop
        // predictor byte applies: yn2 is 2000.
        pos = 4;
        assert_eq!(d.sample(&mut m, DATA, &mut pos, true).unwrap(), 2000);
    }

    #[test]
    fn configure_sets_the_loop_state_until_set_loop_replaces_it() {
        // Predictor 1, nibble 7: 7 plus the rounded history. AXSetVoiceAdpcm
        // names predictor 1 as well, matching the frame header, and history
        // [300, 0], so the first sample is 307.
        let mut m = Memory::new();
        stream(&mut m, &[0x10, 0x70, 0x00]);
        let mut d = configured(&mut m, 0x10, [300, 0]);
        let mut pos = 0;
        assert_eq!(d.sample(&mut m, DATA, &mut pos, false).unwrap(), 307);
        // No AXSetVoiceAdpcmLoop yet: a loop restart returns to the
        // AXSetVoiceAdpcm state, history [300, 0] and predictor 1, and
        // repeats 307, while continuing without a loop predicts from the new
        // history [307, 300].
        pos = 3;
        assert_eq!(d.sample(&mut m, DATA, &mut pos, false).unwrap(), 307);
        pos = 3;
        assert_eq!(d.sample(&mut m, DATA, &mut pos, true).unwrap(), 300);
    }

    #[test]
    fn a_mid_frame_start_uses_the_stored_predictor_byte() {
        // The frame header says predictor 7 (1.0 * yn1), the AXVoiceAdpcm
        // byte says predictor 0 (no prediction). Nibble 5 is the low half of
        // byte 2, 0xa, i.e. -6, with history [100, 0].
        let mut m = Memory::new();
        stream(&mut m, &[0x70, 0xa0, 0x0a]);
        let mut d = configured(&mut m, 0, [100, 0]);
        let mut pos = 5;
        assert_eq!(d.sample(&mut m, DATA, &mut pos, false).unwrap(), -6);
        assert_eq!(pos, 6);
        // From the frame start the header's predictor 7 applies: -6 + 100.
        let mut d = configured(&mut m, 0, [100, 0]);
        let mut pos = 0;
        assert_eq!(d.sample(&mut m, DATA, &mut pos, false).unwrap(), 94);
    }

    #[test]
    fn the_caller_wraps_the_cursor_and_reports_the_loop_once() {
        // Frame with predictor 1 and nibbles 7, 0, 3, 0, then zeroes. Its 14
        // samples rise to 10 and stay there. The voice ends at nibble 15 and
        // loops to nibble 4 (the high nibble of byte 2, a 3), where the loop
        // data's history [500, 0] applies once.
        let mut m = Memory::new();
        stream(&mut m, &[0x10, 0x70, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00]);
        loop_data(&mut m, 0x10, [500, 0]);
        let mut d = configured(&mut m, 0, [0, 0]);
        d.set_loop(&mut m, LOOP).unwrap();
        let (end, start) = (15u32, 4u32);
        let mut pos = 0;
        let mut out = Vec::new();
        for _ in 0..16 {
            let wrapped = pos > end;
            if wrapped {
                pos = start;
            }
            out.push(d.sample(&mut m, DATA, &mut pos, wrapped).unwrap());
        }
        assert_eq!(
            &out[..14],
            &[7, 7, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
        );
        assert_eq!(&out[14..], &[503, 503]);
        assert_eq!(pos, 6);
    }

    #[test]
    fn the_order_of_the_two_setters_does_not_matter() {
        // Predictor 1 repeats the last sample. The loop has it, the start has not.
        let mut m = Memory::new();
        stream(&mut m, &[0x00, 0x11, 0x11]);
        loop_data(&mut m, 0x10, [700, 0]);
        let mut d = Decoder::default();
        d.set_loop(&mut m, LOOP).unwrap();
        let start = configured(&mut m, 0, [0, 0]);
        assert_eq!((start.loop_scale, start.loop_prev), (0, [0, 0]));
        d.configure(&mut m, ADPCM).unwrap();
        let mut out = [0; 2];
        let from = DATA * 2 + 2;
        assert_eq!(d.fill(&m, &mut { from }, from + 1, &mut out), 2);
        assert_eq!(out, [1, 1]);
        d.restart(false);
        assert_eq!(d.fill(&m, &mut { from }, from + 1, &mut out), 2);
        assert_eq!(out, [701, 702]);
    }

    #[test]
    fn structures_outside_memory_are_errors_and_samples_there_are_silent() {
        let mut m = Memory::new();
        let mut d = Decoder::default();
        // Below application memory and past its end.
        assert!(d.configure(&mut m, 0x100).is_err());
        assert!(d.configure(&mut m, 0x4fff_ffe0).is_err());
        assert!(d.set_loop(&mut m, 0).is_err());
        assert!(d.set_loop(&mut m, 0x4fff_fffc).is_err());
        // Samples outside of the memory are silent.
        let mut pos = 0;
        assert_eq!(d.sample(&mut m, 0x5000_0000, &mut pos, false), Ok(0));
        let mut pos = 2;
        assert_eq!(d.sample(&mut m, 0x4fff_fff8, &mut pos, false), Ok(0));
        // A stream keeps its history over a loop.
        stream(&mut m, &[0x10, 0x00, 0x00]);
        loop_data(&mut m, 0x20, [7, 2000]);
        let mut d = configured(&mut m, 0, [500, 400]);
        d.set_loop(&mut m, LOOP).unwrap();
        d.restart(true);
        let mut out = [0; 2];
        let mut pos = DATA * 2 + 2;
        assert_eq!(d.fill(&m, &mut pos, DATA * 2 + 3, &mut out), 2);
        assert_eq!(out, [400, 500]);
        assert_eq!(d.fill(&m, &mut pos, DATA * 2 + 3, &mut out), 0);
        let mut d = Decoder::default();
        // The last frame of application memory still decodes.
        m.put(0x4fff_fff8, &[0x00, 0x70]).unwrap();
        let mut pos = 0;
        assert_eq!(d.sample(&mut m, 0x4fff_fff8, &mut pos, false), Ok(7));
        assert_eq!(pos, 3);
    }
}
