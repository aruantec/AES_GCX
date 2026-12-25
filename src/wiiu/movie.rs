//! H.264 movies: the H264DEC functions on top of the video decoder of the host system.
//!
//! References:
//! - Functions and structures: WUT headers `h264/decode.h` and `h264/stream.h`,
//!   https://wut.devkitpro.org
//! - Picture layout and call order as public homebrew uses them: rows padded to 256 bytes,
//!   height padded to 16, interleaved chroma right behind, results below 256 are no errors
//! - Stream syntax: ITU-T H.264, sections 7.3, 7.4 and Annexes A, B and E
//! - Host decoders: Microsoft H.264 Video Decoder MFT, GStreamer 1.x
//!
//! The decoder of the host is loaded with the first movie. Without one, movies are black
//! but the application continues.
//!
//! A state holds the compressed pictures since the last key frame. They are decoded again
//! after loading. Nothing of the host decoder is saved.
//!
//! Assumptions:
//! - Width and height of a result are those of the coded picture. The visible part is in the
//!   crop fields, in pixels. `nextLine` is the length of a row in bytes, `status` is 0.
//! - Values of parameters are passed directly. Only H264DECSetParam_USER_MEMORY takes
//!   a pointer to its value, as the header declares it. H264DECSetParam takes the value:
//!   measured with the callbacks of a title for each of them.
//! - With OUTPUT_PER_FRAME, each picture has a callback of its own, as soon as the decoder
//!   has it. Without, a call that finishes pictures makes one callback for all of them.
//! - A baseline stream has no B pictures, so its pictures come in the order of the data. If
//!   it does not say so, decoders wait until their buffer is full. With OUTPUT_PER_FRAME the
//!   decoder of the host is told, in the terms of Annex E.
//! - H264DECExecute returns `TAKEN` for a picture. Measured with Mario Kart 8: for 0 to 0x7f
//!   it reports "Don't keep the buffer!", takes the picture as lost and decodes the next one
//!   at once, so that its movies run many times too fast. With bit 7 it keeps the buffer.
//!   The meaning of the other bits is not known. They are 0.
//! - The end of a sequence or of the stream in the data outputs what still waits, as no
//!   later picture can be shown before it.
//! - The required memory is 1024 bytes for each macroblock of the picture buffer in Table
//!   A-1 and a constant. This gives the size that homebrew uses for level 4.2.
//! - The last access unit in a buffer counts as complete.
//! - There is one decoder for all streams. It needs the time that Table A-1 gives for the
//!   macroblocks of a picture at level 4.2, the highest level that homebrew asks for. The
//!   calling thread waits for it. Without this time a title that decodes ahead would do so
//!   without an end in zero time.
use super::*;
use std::borrow::Cow;

const OK: u32 = 0;
/// The picture is in the buffer of the caller.
const TAKEN: u32 = 0x80;
const INVALID_SPS: u32 = 26;
const GENERIC: u32 = 0x100_0000;
const INVALID_PARAMETER: u32 = 0x101_0000;
const OUT_OF_MEMORY: u32 = 0x102_0000;
const INVALID_PROFILE: u32 = 0x108_0000;

/// The largest pictures of level 5.1 have fewer pixels in each direction.
const MAX_SIZE: usize = 4096;
/// Cycles in one second.
const CLOCK: u64 = 1_243_125_000;
/// Macroblocks in one second, MaxMBPS of level 4.2.
const SPEED: u64 = 522_240;
/// A picture is output at the latest when this many follow.
const MAX_DELAY: u64 = 32;
/// Results that fit the work memory. Together they take less than `RESULTS_SIZE`.
const MAX_RESULTS: usize = 32;
const RESULTS_SIZE: u32 = 0x1800;
/// Offset behind the results.
const OUTPUTS: u32 = 0xc0 + 0x78 * MAX_RESULTS as u32;

type Failure = Box<dyn std::error::Error + Send + Sync>;

/// What a function returns. The callbacks have to run on the calling thread before.
#[derive(Debug, PartialEq)]
pub(super) struct Reply {
    pub value: u32,
    /// Addresses and arguments, in the order of the pictures.
    pub callbacks: Vec<(u32, u32)>,
    /// The calling thread sleeps until this time, before the callbacks.
    pub until: Option<u64>,
    /// Macroblocks that were decoded.
    work: u64,
}
impl From<u32> for Reply {
    fn from(value: u32) -> Self {
        Self {
            value,
            callbacks: vec![],
            until: None,
            work: 0,
        }
    }
}

/// Decoders by the address of their work memory.
#[derive(Default, Serialize, Deserialize)]
pub(super) struct Movie {
    decoders: BTreeMap<u32, Decoder>,
    /// When the hardware has finished all pictures so far.
    busy: u64,
}

#[derive(Default, Serialize, Deserialize)]
struct Decoder {
    callback: u32,
    user: u32,
    /// One callback for each picture.
    per_frame: bool,
    /// Address, length and time of the next access unit.
    input: Option<(u32, u32, u64)>,
    stream: Stream,
}

#[derive(Default, Serialize, Deserialize)]
struct Stream {
    /// Output without a delay, if the kind of the stream allows it.
    direct: bool,
    /// Parameter sets by kind and number.
    sets: BTreeMap<(u8, u32), Vec<u8>>,
    /// Number of the latest sequence parameters.
    sequence: u32,
    /// Bytes in front of the next picture.
    prefix: Vec<u8>,
    /// Pictures since the last key frame.
    units: Vec<Unit>,
    /// Pictures that were not output, by number.
    pending: BTreeMap<u64, Pending>,
    next: u64,
    #[serde(skip)]
    host: Option<Box<dyn Host>>,
    /// Pictures that came back when a state was loaded and are still pending.
    #[serde(skip)]
    early: Vec<Picture>,
}

#[derive(Serialize, Deserialize)]
struct Unit {
    number: u64,
    key: bool,
    data: Vec<u8>,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Pending {
    buffer: u32,
    time: u64,
}

/// A decoder of the host. Pictures come back in display order, with the number of the unit.
trait Host: Send + Sync {
    fn decode(&mut self, unit: &[u8], number: u64) -> Result<Vec<Picture>, Failure>;
    /// Outputs everything. The decoder is not used after this.
    fn finish(&mut self) -> Result<Vec<Picture>, Failure>;
}

/// Luma rows and then rows of interleaved chroma.
struct Picture {
    number: u64,
    width: usize,
    height: usize,
    stride: usize,
    /// Luma rows in front of the chroma.
    rows: usize,
    data: Vec<u8>,
}

impl Picture {
    fn black(number: u64, sps: &Sps) -> Self {
        let (width, height) = (sps.width, sps.height);
        let mut data = vec![16; width * height];
        data.resize(width * height * 3 / 2, 128);
        Self {
            number,
            width,
            height,
            stride: width,
            rows: height,
            data,
        }
    }

    fn check(self) -> Result<Self, Failure> {
        let size = self.stride * (self.rows + self.height / 2);
        if self.width == 0
            || self.height == 0
            || self.width > self.stride
            || self.height > self.rows
            || self.data.len() < size
        {
            return Err("invalid picture from the video decoder".into());
        }
        Ok(self)
    }

    /// Writes the coded size. What is not visible repeats the nearest pixel, as hosts leave
    /// it out or undefined.
    fn write(&self, m: &mut Memory, buffer: u32, sps: &Sps) -> Result<(), String> {
        let [top, bottom, left, right] = sps.crop.unwrap_or_default().map(|side| side as usize);
        let (width, height) = (sps.width - left - right, sps.height - top - bottom);
        let (x0, y0) = if (self.width, self.height) == (width, height) {
            (0, 0)
        } else if (self.width, self.height) == (sps.width, sps.height) {
            (left, top)
        } else {
            // The size changed while this picture waited.
            eprintln!(
                "Wii U movie: picture of {}x{} instead of {width}x{height}",
                self.width, self.height
            );
            return Ok(());
        };
        let pitch = sps.pitch();
        let mut row = vec![0; sps.width];
        // Two bytes of chroma stand for two pixels in a row.
        for (start, guest, half, step) in [(0, 0, 1, 1), (self.rows, sps.height, 2, 2)] {
            for y in 0..sps.height / half {
                let inside = y.clamp(top / half, (top + height) / half - 1) - top / half;
                let at = (start + y0 / half + inside) * self.stride + x0;
                row[left..left + width].copy_from_slice(&self.data[at..at + width]);
                for x in (0..left).rev() {
                    row[x] = row[x + step];
                }
                for x in left + width..sps.width {
                    row[x] = row[x - step];
                }
                m.put(buffer + ((guest + y) * pitch) as u32, &row)?;
            }
        }
        Ok(())
    }
}

impl Movie {
    /// Any function that starts with H264DEC. `cpu` has the time of a bitstream.
    pub fn call(
        &mut self,
        name: &str,
        [a, b, c, d, e, ..]: [u32; 8],
        m: &mut Memory,
        cpu: &Cpu,
    ) -> Result<Reply, String> {
        let mut reply = self.call_at(name, [a, b, c, d, e], cpu.fpr[1][0], m, open_host)?;
        self.charge(&mut reply, m.cycles);
        Ok(reply)
    }

    /// Lets the hardware work on the pictures of `reply` from `now` on.
    fn charge(&mut self, reply: &mut Reply, now: u64) {
        if reply.work != 0 {
            self.busy = self
                .busy
                .max(now)
                .saturating_add(reply.work * CLOCK / SPEED);
            reply.until = Some(self.busy);
        }
    }

    fn call_at(
        &mut self,
        name: &str,
        [a, b, c, d, e]: [u32; 5],
        time: u64,
        m: &mut Memory,
        open: fn() -> Result<Box<dyn Host>, Failure>,
    ) -> Result<Reply, String> {
        let value = match name {
            "H264DECMemoryRequirement" => match required_memory(a, b, c, d) {
                Ok(size) if Memory::range(e, 4) => {
                    m.set(e, size);
                    OK
                }
                Ok(_) => INVALID_PARAMETER,
                Err(error) => error,
            },
            "H264DECCheckMemSegmentation" => check(a != 0 && b != 0),
            "H264DECInitParam" => {
                if !Memory::range(b, a as usize) {
                    INVALID_PARAMETER
                } else if a < RESULTS_SIZE {
                    OUT_OF_MEMORY
                } else {
                    self.decoders.insert(b, Decoder::default());
                    OK
                }
            }
            "H264DECCheckSkipableFrame" => {
                let data = read(m, a, b)?;
                let mut slices = nals(&data).into_iter().filter(Nal::is_slice).peekable();
                let skippable = slices.peek().is_some() && slices.all(|nal| !nal.reference);
                output(m, c, u32::from(skippable))
            }
            "H264DECFindDecstartpoint" => {
                let data = read(m, a, b)?;
                let all = nals(&data);
                found(m, c, all.iter().find(|nal| nal.kind == Nal::SPS))
            }
            "H264DECFindIdrpoint" => {
                let data = read(m, a, b)?;
                found(m, c, key_point(&nals(&data)))
            }
            "H264DECGetImageSize" => {
                let data = read(m, a, b)?;
                let data = data.get(c as usize..).unwrap_or(&[]);
                let sps = nals(data).into_iter().find(|nal| nal.kind == Nal::SPS);
                match sps.map(|nal| Sps::parse(&data[nal.body()])) {
                    Some(Some(sps)) => {
                        output(m, d, sps.width as u32) | output(m, e, sps.height as u32)
                    }
                    Some(None) => INVALID_SPS,
                    None => GENERIC,
                }
            }
            "H264DECCheckDecunitLength" => {
                let data = read(m, b, c)?;
                match data.get(d as usize..).and_then(unit_length) {
                    Some(length) => output(m, e, length as u32),
                    None => GENERIC,
                }
            }
            _ => {
                let known = [
                    "SetParam",
                    "SetParam_FPTR_OUTPUT",
                    "SetParam_USER_MEMORY",
                    "SetParam_OUTPUT_PER_FRAME",
                    "Open",
                    "Begin",
                    "Close",
                    "SetBitstream",
                    "Execute",
                    "Flush",
                    "End",
                ];
                if !name
                    .strip_prefix("H264DEC")
                    .is_some_and(|n| known.contains(&n))
                {
                    return Err(format!("unimplemented {name}"));
                }
                let Some(decoder) = self.decoders.get_mut(&a) else {
                    return Ok(INVALID_PARAMETER.into());
                };
                match name {
                    "H264DECSetParam" => match b {
                        1 => decoder.callback = c,
                        0x7000_0001 => decoder.user = c,
                        0x2000_0002 => decoder.per_frame = c != 0,
                        0x2000_0010 | 0x2000_0030 | 0x2000_0040 => {}
                        _ => return Ok(INVALID_PARAMETER.into()),
                    },
                    "H264DECSetParam_FPTR_OUTPUT" => decoder.callback = b,
                    "H264DECSetParam_USER_MEMORY" => {
                        if !Memory::range(b, 4) {
                            return Ok(INVALID_PARAMETER.into());
                        }
                        decoder.user = m.word(b);
                    }
                    "H264DECSetParam_OUTPUT_PER_FRAME" => decoder.per_frame = b != 0,
                    "H264DECBegin" | "H264DECClose" => {
                        decoder.stream = Stream::default();
                        decoder.input = None;
                    }
                    "H264DECSetBitstream" => {
                        decoder.input = Some((b, c, time));
                    }
                    "H264DECExecute" => return decoder.execute(a, b, m, open),
                    "H264DECFlush" => return decoder.finish(a, m, open),
                    "H264DECEnd" => {
                        let reply = decoder.finish(a, m, open)?;
                        decoder.stream = Stream::default();
                        decoder.input = None;
                        return Ok(reply);
                    }
                    // Open
                    _ => {}
                }
                OK
            }
        };
        Ok(value.into())
    }
}

fn check(valid: bool) -> u32 {
    if valid { OK } else { INVALID_PARAMETER }
}

fn read(m: &Memory, address: u32, length: u32) -> Result<Vec<u8>, String> {
    if !Memory::range(address, length as usize) {
        return Err(format!("movie data outside memory at {address:08x}"));
    }
    let mut data = vec![0; length as usize];
    m.bytes(address, &mut data)?;
    Ok(data)
}

fn output(m: &mut Memory, address: u32, value: u32) -> u32 {
    let valid = Memory::range(address, 4);
    if valid {
        m.set(address, value);
    }
    check(valid)
}

fn found(m: &mut Memory, address: u32, nal: Option<&Nal>) -> u32 {
    nal.map_or(GENERIC, |nal| output(m, address, nal.start as u32))
}

fn required_memory(profile: u32, level: u32, width: u32, height: u32) -> Result<u32, u32> {
    if ![66, 77, 100].contains(&profile) {
        return Err(INVALID_PROFILE);
    }
    let size = 1..=MAX_SIZE as u32;
    if !size.contains(&width) || !size.contains(&height) {
        return Err(INVALID_PARAMETER);
    }
    // Table A-1, MaxDpbMbs.
    let macroblocks = match level {
        9 | 10 => 396,
        11 => 900,
        12 | 13 | 20 => 2376,
        21 => 4752,
        22 | 30 => 8100,
        31 => 18000,
        32 => 20480,
        40 | 41 => 32768,
        42 => 34816,
        50 => 110_400,
        51 => 184_320,
        _ => return Err(INVALID_PARAMETER),
    };
    Ok(macroblocks * 1024 + 0x48_0000 + 0x3ff)
}

impl Decoder {
    fn execute(
        &mut self,
        memory: u32,
        buffer: u32,
        m: &mut Memory,
        open: fn() -> Result<Box<dyn Host>, Failure>,
    ) -> Result<Reply, String> {
        let failed = |value: u32| Ok(Reply::from(value));
        let Some((address, length, time)) = self.input.take() else {
            return failed(INVALID_PARAMETER);
        };
        let data = read(m, address, length)?;
        let all = nals(&data);
        let stream = &mut self.stream;
        stream.direct = self.per_frame;
        for nal in &all {
            if let Some(key) = nal.set(&data) {
                if nal.kind == Nal::SPS {
                    stream.sequence = key.1;
                }
                stream.sets.insert(key, data[nal.start..nal.end].to_vec());
            }
        }
        let last = all.iter().any(|nal| nal.ends());
        if !all.iter().any(Nal::is_slice) {
            if last {
                return self.finish(memory, m, open);
            }
            stream.prefix.extend_from_slice(&data);
            return failed(if all.is_empty() { GENERIC } else { OK });
        }
        let data = [std::mem::take(&mut stream.prefix), data].concat();
        let Some(sps) = stream.sps() else {
            return failed(INVALID_SPS);
        };
        if !Memory::range(buffer, sps.pitch() * sps.height * 3 / 2) {
            return failed(INVALID_PARAMETER);
        }

        let number = stream.next;
        stream.next += 1;
        let key = all.iter().any(|nal| nal.kind == Nal::KEY);
        if stream.units.is_empty() && !key {
            // There is nothing to predict this picture from.
            return failed(GENERIC);
        }
        stream.pending.insert(number, Pending { buffer, time });
        let result = stream.decode(data, number, key, open);
        let (mut pictures, value) = match result {
            Ok(pictures) => (pictures, TAKEN),
            Err(error) => {
                eprintln!("Wii U movie: {error}");
                stream.pending.remove(&number);
                (vec![], GENERIC)
            }
        };
        // The host did not return these. They would keep the old units.
        let late = number.saturating_sub(MAX_DELAY);
        while let Some((&old, _)) = stream.pending.first_key_value() {
            if old >= late {
                break;
            }
            stream.pending.remove(&old);
        }
        if last {
            pictures.extend(stream.drain(open));
        }
        pictures.retain(|picture| stream.pending.contains_key(&picture.number));
        let callbacks = self.deliver(memory, &pictures, &sps, m)?;
        if last {
            self.stream.pending.clear();
        }
        self.stream.forget(number);
        let work = (sps.width.div_ceil(16) * sps.height.div_ceil(16)) as u64;
        Ok(Reply {
            callbacks,
            work,
            ..value.into()
        })
    }

    /// Outputs the pictures that wait for others.
    fn finish(
        &mut self,
        memory: u32,
        m: &mut Memory,
        open: fn() -> Result<Box<dyn Host>, Failure>,
    ) -> Result<Reply, String> {
        let stream = &mut self.stream;
        let mut callbacks = vec![];
        if let Some(sps) = stream.sps()
            && !stream.pending.is_empty()
        {
            let mut pictures = stream.drain(open);
            pictures.retain(|picture| stream.pending.contains_key(&picture.number));
            callbacks = self.deliver(memory, &pictures, &sps, m)?;
            self.stream.pending.clear();
        }
        Ok(Reply {
            callbacks,
            ..OK.into()
        })
    }

    /// Writes pictures and their results. The results stay until the next pictures.
    fn deliver(
        &mut self,
        memory: u32,
        pictures: &[Picture],
        sps: &Sps,
        m: &mut Memory,
    ) -> Result<Vec<(u32, u32)>, String> {
        let pictures = &pictures[..pictures.len().min(MAX_RESULTS)];
        let mut results = vec![];
        for picture in pictures {
            // The number may be there twice if a unit has two pictures.
            if let Some(pending) = self.stream.pending.remove(&picture.number) {
                picture.write(m, pending.buffer, sps)?;
                results.push(pending);
            }
        }
        if results.is_empty() || self.callback == 0 {
            return Ok(vec![]);
        }
        let list = memory + 0x10;
        let vui = memory + 0x90;
        let first = memory + 0xc0;
        let count = results.len() as u32;
        // Behind the results there is room for one output for each of them.
        let outputs: Vec<_> = if self.per_frame {
            (0..count).map(|i| (OUTPUTS + 0x10 * i, 4 * i, 1)).collect()
        } else {
            vec![(0, 0, count)]
        };
        for &(output, start, count) in &outputs {
            m.set(memory + output, count);
            m.set(memory + output + 4, list + start);
            m.set(memory + output + 8, self.user);
        }
        if let Some(parameters) = &sps.vui {
            m.put(vui, parameters)?;
        }
        for (i, pending) in results.iter().enumerate() {
            let result = first + 0x78 * i as u32;
            m.set(list + 4 * i as u32, result);
            m.fill(result, 0x78, 0)?;
            m.put(result + 8, &pending.time.to_be_bytes())?;
            m.set(result + 0x10, sps.width as u32);
            m.set(result + 0x14, sps.height as u32);
            m.set(result + 0x18, sps.pitch() as u32);
            if let Some(crop) = sps.crop {
                m.write(result + 0x1c, 1, 1);
                for (field, value) in crop.into_iter().enumerate() {
                    m.set(result + 0x20 + 4 * field as u32, value);
                }
            }
            m.set(result + 0x44, pending.buffer);
            if sps.vui.is_some() {
                m.write(result + 0x48, 1, 1);
                m.set(result + 0x4c, vui);
            }
        }
        let outputs = outputs.iter();
        Ok(outputs.map(|o| (self.callback, memory + o.0)).collect())
    }
}

impl Stream {
    fn sps(&self) -> Option<Sps> {
        let data = self.sets.get(&(Nal::SPS, self.sequence))?;
        let nal = nals(data).pop()?;
        Sps::parse(&data[nal.body()])
    }

    fn sets(&self) -> Vec<u8> {
        self.sets.values().flatten().copied().collect()
    }

    fn decode(
        &mut self,
        mut data: Vec<u8>,
        number: u64,
        key: bool,
        open: fn() -> Result<Box<dyn Host>, Failure>,
    ) -> Result<Vec<Picture>, Failure> {
        // A new decoder can start at a key frame.
        if key && self.host.is_none() && self.pending.len() == 1 {
            self.units.clear();
        }
        if self.units.is_empty() {
            data.splice(..0, self.sets());
        }
        let direct = self.direct;
        let result = self
            .host(open)
            .and_then(|host| host.decode(&prepare(&data, direct), number));
        match result {
            Ok(pictures) => {
                self.units.push(Unit { number, key, data });
                let mut all = std::mem::take(&mut self.early);
                all.extend(pictures);
                Ok(all)
            }
            Err(error) => {
                self.host = None;
                Err(error)
            }
        }
    }

    /// The decoder of the host with all units so far.
    fn host(
        &mut self,
        open: fn() -> Result<Box<dyn Host>, Failure>,
    ) -> Result<&mut dyn Host, Failure> {
        if self.host.is_none() {
            let mut host: Box<dyn Host> = match open() {
                Ok(host) => host,
                Err(error) => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| eprintln!("Wii U movies are black: {error}"));
                    Box::new(Black(self.sps()))
                }
            };
            self.early.clear();
            let mut data = self.sets();
            for unit in &self.units {
                data.extend_from_slice(&unit.data);
                let pictures = host.decode(&prepare(&data, self.direct), unit.number)?;
                data.clear();
                // The others were output before the state was saved.
                let pending = |picture: &Picture| self.pending.contains_key(&picture.number);
                self.early.extend(pictures.into_iter().filter(pending));
            }
            self.host = Some(host);
        }
        match self.host.as_deref_mut() {
            Some(host) => Ok(host),
            None => Err("no video decoder".into()),
        }
    }

    /// The pictures that wait for others. The next picture starts a new decoder.
    fn drain(&mut self, open: fn() -> Result<Box<dyn Host>, Failure>) -> Vec<Picture> {
        let result = self.host(open).and_then(|host| host.finish());
        let mut pictures = std::mem::take(&mut self.early);
        match result {
            Ok(last) => pictures.extend(last),
            Err(error) => eprintln!("Wii U movie: {error}"),
        }
        self.host = None;
        pictures
    }

    /// Drops units before the key frame that everything still needed starts with.
    fn forget(&mut self, number: u64) {
        let oldest = self.pending.keys().next().copied().unwrap_or(number);
        let key = self
            .units
            .iter()
            .rposition(|unit| unit.key && unit.number <= oldest);
        if let Some(key) = key {
            self.units.drain(..key);
        }
    }
}

/// Stands in for a missing decoder.
struct Black(Option<Sps>);

impl Host for Black {
    fn decode(&mut self, _: &[u8], number: u64) -> Result<Vec<Picture>, Failure> {
        let sps = self.0.as_ref().ok_or("no sequence parameters")?;
        Ok(vec![Picture::black(number, sps)])
    }

    fn finish(&mut self) -> Result<Vec<Picture>, Failure> {
        Ok(vec![])
    }
}

/// A unit of the byte stream.
struct Nal {
    /// Start code, with the zero in front if there is one.
    start: usize,
    header: usize,
    end: usize,
    kind: u8,
    reference: bool,
    /// First slice of a picture.
    first: bool,
}

impl Nal {
    const KEY: u8 = 5;
    const SPS: u8 = 7;
    const PPS: u8 = 8;

    fn is_slice(&self) -> bool {
        // Kind 2 is the first of three partitions.
        matches!(self.kind, 1 | 2 | Self::KEY)
    }

    /// The end of a sequence or of the stream.
    fn ends(&self) -> bool {
        matches!(self.kind, 10 | 11)
    }

    fn body(&self) -> std::ops::Range<usize> {
        self.header + 1..self.end
    }

    /// Kind and number of a parameter set.
    fn set(&self, data: &[u8]) -> Option<(u8, u32)> {
        let skip = match self.kind {
            Self::SPS => 24,
            Self::PPS => 0,
            _ => return None,
        };
        let data = unescape(&data[self.body()]);
        let mut bits = Bits {
            data: &data,
            at: skip,
        };
        Some((self.kind, bits.unsigned()?))
    }
}

fn nals(data: &[u8]) -> Vec<Nal> {
    let mut all: Vec<Nal> = vec![];
    let mut at = 0;
    while at + 3 < data.len() {
        if data[at + 2] > 1 {
            at += 3;
        } else if data[at..at + 3] != [0, 0, 1] {
            at += 1;
        } else {
            let start = if at > 0 && data[at - 1] == 0 {
                at - 1
            } else {
                at
            };
            if let Some(last) = all.last_mut() {
                last.end = start.max(last.header + 1);
            }
            let header = at + 3;
            all.push(Nal {
                start,
                header,
                end: data.len(),
                kind: data[header] & 31,
                reference: data[header] & 0x60 != 0,
                first: data.get(header + 1).is_some_and(|byte| byte & 0x80 != 0),
            });
            at = header;
        }
    }
    all
}

/// The data for the decoder of the host. With `direct`, the parameters of a baseline
/// stream say that no picture is output late.
fn prepare(data: &[u8], direct: bool) -> Cow<'_, [u8]> {
    let all = if direct { nals(data) } else { vec![] };
    if !all.iter().any(|nal| nal.kind == Nal::SPS) {
        return data.into();
    }
    let mut out = data[..all[0].start].to_vec();
    for nal in &all {
        let new = if nal.kind == Nal::SPS {
            in_order(&data[nal.body()], data[nal.header])
        } else {
            None
        };
        match new {
            Some(new) => out.extend(new),
            None => out.extend_from_slice(&data[nal.start..nal.end]),
        }
    }
    out.into()
}

/// Sequence parameters of a baseline stream with a restriction of the output order, if they
/// have none.
fn in_order(body: &[u8], header: u8) -> Option<Vec<u8>> {
    let sps = Sps::parse(body)?;
    if sps.profile != 66 || sps.vui.is_some_and(|vui| vui[0x21] != 0) {
        return None;
    }
    let data = unescape(body);
    let mut bits = Bits { data: &data, at: 0 };
    let mut out = Writer::default();
    // The flag of the restriction, or the one of all this information, is the last bit.
    for _ in 1..sps.length {
        out.put(bits.bits(1)?, 1);
    }
    if sps.vui.is_none() {
        out.put(1, 1);
        out.put(0, 8);
    }
    // Vectors may leave the picture, no limits of size, no pictures out of order.
    out.put(0b11, 2);
    for value in [0, 0, 16, 16, 0, sps.references] {
        out.unsigned(value);
    }
    Some(out.unit(header))
}

/// Writes a unit of a byte stream.
#[derive(Default)]
struct Writer {
    out: Vec<u8>,
    bits: u32,
}

impl Writer {
    fn put(&mut self, value: u32, count: u32) {
        for i in (0..count).rev() {
            if self.bits % 8 == 0 {
                self.out.push(0);
            }
            if let Some(last) = self.out.last_mut() {
                *last |= ((value >> i & 1) as u8) << (7 - self.bits % 8);
            }
            self.bits += 1;
        }
    }

    fn unsigned(&mut self, value: u32) {
        let count = 31 - (value + 1).leading_zeros();
        self.put(0, count);
        self.put(value + 1, count + 1);
    }

    fn unit(mut self, header: u8) -> Vec<u8> {
        self.put(1, 1);
        let mut out = vec![0, 0, 0, 1, header];
        for byte in self.out {
            if byte < 4 && out.ends_with(&[0, 0]) {
                out.push(3);
            }
            out.push(byte);
        }
        out
    }
}

/// The first key frame, or the parameter sets in front of it.
fn key_point(all: &[Nal]) -> Option<&Nal> {
    let mut sets = None;
    for nal in all {
        match nal.kind {
            Nal::SPS | Nal::PPS => sets = sets.or(Some(nal)),
            Nal::KEY => return sets.or(Some(nal)),
            1 | 2 => sets = None,
            _ => {}
        }
    }
    None
}

/// Length of the first access unit, section 7.4.1.2.3.
fn unit_length(data: &[u8]) -> Option<usize> {
    let mut slice = false;
    for nal in nals(data) {
        let starts = matches!(nal.kind, 6..=9 | 14..=18) || nal.is_slice() && nal.first;
        if slice && starts {
            return Some(nal.start);
        }
        slice |= nal.is_slice();
    }
    slice.then_some(data.len())
}

/// Removes the bytes that prevent start codes.
fn unescape(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut zeros = 0;
    for &byte in data {
        if zeros == 2 && byte == 3 {
            zeros = 0;
            continue;
        }
        zeros = if byte == 0 { (zeros + 1).min(2) } else { 0 };
        out.push(byte);
    }
    out
}

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn bits(&mut self, count: u32) -> Option<u32> {
        let mut value = 0;
        for _ in 0..count {
            let byte = self.data.get(self.at / 8)?;
            value = value << 1 | u32::from(byte >> (7 - self.at % 8) & 1);
            self.at += 1;
        }
        Some(value)
    }

    fn flag(&mut self) -> Option<bool> {
        Some(self.bits(1)? != 0)
    }

    /// Exponential Golomb code.
    fn unsigned(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while !self.flag()? {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        Some((1 << zeros) - 1 + self.bits(zeros)?)
    }

    fn signed(&mut self) -> Option<i32> {
        let code = self.unsigned()?;
        let half = code.div_ceil(2) as i32;
        Some(if code % 2 == 0 { -half } else { half })
    }
}

/// What is needed of a sequence parameter set.
#[derive(Debug, PartialEq)]
struct Sps {
    profile: u32,
    /// Pictures that others may refer to.
    references: u32,
    /// Bits up to the last flag.
    length: usize,
    /// Coded size.
    width: usize,
    height: usize,
    /// Pixels at the top, bottom, left and right that are not visible.
    crop: Option<[u32; 4]>,
    /// H264DecodedVuiParameters.
    vui: Option<[u8; 0x30]>,
}

impl Sps {
    fn pitch(&self) -> usize {
        self.width.next_multiple_of(256)
    }

    fn parse(data: &[u8]) -> Option<Self> {
        let data = unescape(data);
        let mut bits = Bits { data: &data, at: 0 };
        let profile = bits.bits(8)?;
        bits.bits(16)?;
        bits.unsigned()?;
        if ![66, 77, 88].contains(&profile) {
            let chroma = bits.unsigned()?;
            if chroma != 1 || bits.unsigned()? != 0 || bits.unsigned()? != 0 {
                // Other chroma formats and more than 8 bits.
                return None;
            }
            bits.flag()?;
            if bits.flag()? {
                for i in 0..8 {
                    if bits.flag()? {
                        scaling_list(&mut bits, if i < 6 { 16 } else { 64 })?;
                    }
                }
            }
        }
        bits.unsigned()?;
        match bits.unsigned()? {
            0 => {
                bits.unsigned()?;
            }
            1 => {
                bits.flag()?;
                bits.signed()?;
                bits.signed()?;
                for _ in 0..bits.unsigned()?.min(255) {
                    bits.signed()?;
                }
            }
            _ => {}
        }
        let references = bits.unsigned()?.min(16);
        bits.flag()?;
        let width = bits.unsigned()? as usize + 1;
        let height = bits.unsigned()? as usize + 1;
        let frames = bits.flag()?;
        if !frames {
            bits.flag()?;
        }
        bits.flag()?;
        let fields = if frames { 1 } else { 2 };
        let (width, height) = (
            width.checked_mul(16)?,
            height.checked_mul(16)?.checked_mul(fields)?,
        );
        if width > MAX_SIZE || height > MAX_SIZE {
            return None;
        }
        let crop = if bits.flag()? {
            let mut sides = [0; 4];
            for side in &mut sides {
                *side = bits.unsigned()?.min(MAX_SIZE as u32) * 2;
            }
            let [left, right, top, bottom] = sides;
            let fields = fields as u32;
            let crop = [top * fields, bottom * fields, left, right];
            if crop[0] + crop[1] >= height as u32 || left + right >= width as u32 {
                return None;
            }
            Some(crop)
        } else {
            None
        };
        let vui = if bits.flag()? {
            Some(usability(&mut bits)?)
        } else {
            None
        };
        Some(Self {
            profile,
            references,
            length: bits.at,
            width,
            height,
            crop,
            vui,
        })
    }
}

fn scaling_list(bits: &mut Bits, size: usize) -> Option<()> {
    let (mut last, mut next) = (8, 8);
    for _ in 0..size {
        if next != 0 {
            next = (last + bits.signed()?).rem_euclid(256);
        }
        last = if next == 0 { last } else { next };
    }
    Some(())
}

/// Annex E as H264DecodedVuiParameters.
fn usability(bits: &mut Bits) -> Option<[u8; 0x30]> {
    let mut out = [0; 0x30];
    let half = |out: &mut [u8; 0x30], at: usize, value: u32| {
        out[at..at + 2].copy_from_slice(&(value as u16).to_be_bytes());
    };
    let flag = |bits: &mut Bits, out: &mut [u8; 0x30], at: usize| {
        let flag = bits.flag()?;
        out[at] = u8::from(flag);
        Some(flag)
    };
    if flag(bits, &mut out, 0)? {
        out[1] = bits.bits(8)? as u8;
        if out[1] == 255 {
            half(&mut out, 2, bits.bits(16)?);
            half(&mut out, 4, bits.bits(16)?);
        }
    }
    if flag(bits, &mut out, 6)? {
        flag(bits, &mut out, 7)?;
    }
    if flag(bits, &mut out, 8)? {
        out[9] = bits.bits(3)? as u8;
        flag(bits, &mut out, 0xa)?;
        if flag(bits, &mut out, 0xb)? {
            for at in 0xc..0xf {
                out[at] = bits.bits(8)? as u8;
            }
        }
    }
    if flag(bits, &mut out, 0xf)? {
        out[0x10] = bits.unsigned()? as u8;
        out[0x11] = bits.unsigned()? as u8;
    }
    if flag(bits, &mut out, 0x12)? {
        for at in [0x14, 0x18] {
            out[at..at + 4].copy_from_slice(&bits.bits(32)?.to_be_bytes());
        }
        flag(bits, &mut out, 0x1c)?;
    }
    let mut buffering = false;
    for at in [0x1d, 0x1e] {
        if flag(bits, &mut out, at)? {
            buffering = true;
            let count = bits.unsigned()?.min(31) + 1;
            bits.bits(8)?;
            for _ in 0..count {
                bits.unsigned()?;
                bits.unsigned()?;
                bits.flag()?;
            }
            bits.bits(20)?;
        }
    }
    if buffering {
        flag(bits, &mut out, 0x1f)?;
    }
    flag(bits, &mut out, 0x20)?;
    if flag(bits, &mut out, 0x21)? {
        flag(bits, &mut out, 0x22)?;
        for at in (0x24..0x30).step_by(2) {
            half(&mut out, at, bits.unsigned()?);
        }
    }
    Some(out)
}

#[cfg(windows)]
fn open_host() -> Result<Box<dyn Host>, Failure> {
    Ok(Box::new(windows_host::Native::new()?))
}

#[cfg(target_os = "linux")]
fn open_host() -> Result<Box<dyn Host>, Failure> {
    Ok(Box::new(linux_host::Native::new()?))
}

#[cfg(not(any(windows, target_os = "linux")))]
fn open_host() -> Result<Box<dyn Host>, Failure> {
    Err("no system video decoder for this platform".into())
}

/// The Media Foundation decoder. The library is loaded on demand, as Windows editions
/// without media components do not have it.
#[cfg(windows)]
mod windows_host {
    use super::{Failure, Host, MAX_SIZE, Picture, nals};
    use libloading::os::windows::{LOAD_LIBRARY_SEARCH_SYSTEM32, Library};
    use std::{
        ffi::c_void,
        mem::ManuallyDrop,
        ptr::null_mut,
        sync::OnceLock,
        time::{Duration, Instant},
    };
    use windows::{
        Win32::{Media::MediaFoundation::*, System::Com::*},
        core::{HRESULT, Interface},
    };

    type Create = unsafe extern "system" fn(*mut *mut c_void) -> HRESULT;

    /// Stays loaded, so that threads can come and go.
    struct Platform {
        sample: Create,
        media_type: Create,
        buffer: unsafe extern "system" fn(u32, *mut *mut c_void) -> HRESULT,
    }

    impl Platform {
        fn get() -> Result<&'static Self, Failure> {
            static PLATFORM: OnceLock<Result<Platform, String>> = OnceLock::new();
            let platform = PLATFORM.get_or_init(|| Self::load().map_err(|e| e.to_string()));
            platform.as_ref().map_err(|e| e.clone().into())
        }

        fn load() -> Result<Self, Failure> {
            // SAFETY: a system library, with the signatures of its documentation.
            unsafe {
                let library = Library::load_with_flags("mfplat.dll", LOAD_LIBRARY_SEARCH_SYSTEM32)
                    .map_err(|_| "install the Windows Media Feature Pack")?;
                // Independent of the thread, other than CoInitialize.
                CoIncrementMTAUsage()?;
                let start = *library
                    .get::<unsafe extern "system" fn(u32, u32) -> HRESULT>(b"MFStartup\0")?;
                start(MF_VERSION, MFSTARTUP_LITE).ok()?;
                let platform = Self {
                    sample: *library.get(b"MFCreateSample\0")?,
                    media_type: *library.get(b"MFCreateMediaType\0")?,
                    buffer: *library.get(b"MFCreateMemoryBuffer\0")?,
                };
                std::mem::forget(library);
                Ok(platform)
            }
        }

        fn sample(&self, size: u32) -> Result<(IMFSample, IMFMediaBuffer), Failure> {
            // SAFETY: both functions return an owned object if they succeed.
            unsafe {
                let mut raw = null_mut();
                (self.sample)(&mut raw).ok()?;
                let sample = IMFSample::from_raw(raw);
                (self.buffer)(size, &mut raw).ok()?;
                let buffer = IMFMediaBuffer::from_raw(raw);
                sample.AddBuffer(&buffer)?;
                Ok((sample, buffer))
            }
        }
    }

    /// Time to wait for a picture that is due, and how often it may pass in vain.
    const WAIT: Duration = Duration::from_millis(50);
    const WAITS: u32 = 8;

    pub(super) struct Native {
        platform: &'static Platform,
        decoder: IMFTransform,
        size: u32,
        late: Late,
    }

    /// The decoder works with threads of its own. On a busy computer it asks for more input
    /// although a picture is about to be ready, which would then reach the title one call
    /// later. So this learns how many pictures a stream really holds back, and more than
    /// that are worth a wait.
    pub(super) struct Late {
        pub inside: usize,
        pub depth: usize,
        pub waits: u32,
    }
    impl Late {
        pub fn new() -> Self {
            Self {
                inside: 0,
                depth: 0,
                waits: WAITS,
            }
        }
        /// Takes the pictures of `next` until none is overdue.
        pub fn collect<P, E>(
            &mut self,
            limit: Duration,
            mut next: impl FnMut() -> Result<Vec<P>, E>,
        ) -> Result<Vec<P>, E> {
            let mut pictures = next()?;
            self.inside = self.inside.saturating_sub(pictures.len());
            let start = Instant::now();
            while self.inside > self.depth && self.waits != 0 {
                if start.elapsed() >= limit {
                    self.depth = self.inside;
                    self.waits -= 1;
                    break;
                }
                std::thread::sleep(Duration::from_micros(200));
                let more = next()?;
                self.inside = self.inside.saturating_sub(more.len());
                pictures.extend(more);
            }
            Ok(pictures)
        }
    }

    // SAFETY: the object is free-threaded and only used through `&mut`.
    unsafe impl Send for Native {}
    unsafe impl Sync for Native {}

    impl Native {
        pub(super) fn new() -> Result<Self, Failure> {
            let platform = Platform::get()?;
            // SAFETY: documented calls on objects that live long enough.
            unsafe {
                let decoder: IMFTransform =
                    CoCreateInstance(&CMSH264DecoderMFT, None, CLSCTX_INPROC_SERVER)?;
                let attributes = decoder.GetAttributes()?;
                // Without this all pictures wait until the buffer is full.
                attributes.SetUINT32(&MF_LOW_LATENCY, 1)?;
                let mut raw = null_mut();
                (platform.media_type)(&mut raw).ok()?;
                let input = IMFMediaType::from_raw(raw);
                input.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
                input.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_H264)?;
                decoder.SetInputType(0, &input, 0)?;
                let mut native = Self {
                    platform,
                    decoder,
                    size: 0,
                    late: Late::new(),
                };
                native.negotiate()?;
                for message in [
                    MFT_MESSAGE_NOTIFY_BEGIN_STREAMING,
                    MFT_MESSAGE_NOTIFY_START_OF_STREAM,
                ] {
                    native.decoder.ProcessMessage(message, 0)?;
                }
                Ok(native)
            }
        }

        fn negotiate(&mut self) -> Result<(), Failure> {
            // SAFETY: as above.
            unsafe {
                for i in 0..32 {
                    let kind = self.decoder.GetOutputAvailableType(0, i)?;
                    if kind.GetGUID(&MF_MT_SUBTYPE)? == MFVideoFormat_NV12 {
                        self.decoder.SetOutputType(0, &kind, 0)?;
                        self.size = self.decoder.GetOutputStreamInfo(0)?.cbSize;
                        if self.size as usize > MAX_SIZE * MAX_SIZE * 2 {
                            return Err("oversized picture".into());
                        }
                        return Ok(());
                    }
                }
            }
            Err("no NV12 output".into())
        }

        fn receive(&mut self) -> Result<Vec<Picture>, Failure> {
            let mut pictures = vec![];
            // Format changes and pictures, far more than one unit can have.
            for _ in 0..64 {
                // SAFETY: the sample has the size the decoder asked for. The fields of the
                // output are taken once.
                unsafe {
                    let mut output = MFT_OUTPUT_DATA_BUFFER {
                        pSample: ManuallyDrop::new(Some(self.platform.sample(self.size)?.0)),
                        ..Default::default()
                    };
                    let slice = std::slice::from_mut(&mut output);
                    let status = self.decoder.ProcessOutput(0, slice, &mut 0);
                    let sample = ManuallyDrop::take(&mut output.pSample);
                    ManuallyDrop::drop(&mut output.pEvents);
                    match status {
                        Err(e) if e.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => {
                            return Ok(pictures);
                        }
                        Err(e) if e.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
                            self.negotiate()?;
                            continue;
                        }
                        status => status?,
                    }
                    pictures.push(self.picture(&sample.ok_or("no sample")?)?);
                }
            }
            Err("too many pictures".into())
        }

        fn picture(&self, sample: &IMFSample) -> Result<Picture, Failure> {
            // SAFETY: the buffer is locked while its bytes are copied.
            unsafe {
                let kind = self.decoder.GetOutputCurrentType(0)?;
                let size = kind.GetUINT64(&MF_MT_FRAME_SIZE)?;
                let (width, height) = ((size >> 32) as usize, size as u32 as usize);
                let stride = kind.GetUINT32(&MF_MT_DEFAULT_STRIDE);
                let buffer = sample.ConvertToContiguousBuffer()?;
                let (mut bytes, mut length) = (null_mut(), 0);
                buffer.Lock(&mut bytes, None, Some(&mut length))?;
                let data = std::slice::from_raw_parts(bytes, length as usize).to_vec();
                buffer.Unlock()?;
                Picture {
                    number: sample.GetSampleTime()? as u64,
                    width,
                    height,
                    stride: stride.map_or(width, |stride| stride as usize),
                    rows: height,
                    data,
                }
                .check()
            }
        }
    }

    impl Host for Native {
        fn decode(&mut self, unit: &[u8], number: u64) -> Result<Vec<Picture>, Failure> {
            let length = u32::try_from(unit.len())?;
            let (sample, buffer) = self.platform.sample(length)?;
            // SAFETY: the buffer has room for the unit.
            unsafe {
                let mut bytes = null_mut();
                buffer.Lock(&mut bytes, None, None)?;
                std::ptr::copy_nonoverlapping(unit.as_ptr(), bytes, unit.len());
                buffer.Unlock()?;
                buffer.SetCurrentLength(length)?;
                // The time belongs to the picture and comes back with it.
                sample.SetSampleTime(number as i64)?;
                sample.SetSampleDuration(1)?;
                // All output was fetched, so input is accepted.
                self.decoder.ProcessInput(0, &sample, 0)?;
            }
            // Parameter sets alone are no picture.
            self.late.inside += usize::from(nals(unit).iter().any(|n| matches!(n.kind, 1 | 5)));
            let mut late = std::mem::replace(&mut self.late, Late::new());
            let pictures = late.collect(WAIT, || self.receive());
            self.late = late;
            pictures
        }

        fn finish(&mut self) -> Result<Vec<Picture>, Failure> {
            // SAFETY: a documented message without parameter.
            unsafe { self.decoder.ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0)? };
            self.late.inside = 0;
            self.receive()
        }
    }
}

/// The decoders of an installed GStreamer.
#[cfg(any(target_os = "linux", all(test, windows)))]
#[cfg_attr(windows, allow(dead_code))]
mod linux_host {
    use super::{Failure, Host, MAX_SIZE, Picture};
    use libloading::Library;
    use std::{
        ffi::{CString, c_char, c_int, c_void},
        ptr::null_mut,
        sync::OnceLock,
    };

    type Pointer = *mut c_void;
    type Text = *const c_char;
    type Release = unsafe extern "C" fn(Pointer);

    /// Presentation time in GstBuffer, behind GstMiniObject and the pool. There is no
    /// function for it, the layout is part of the stable 1.x interface.
    #[repr(C)]
    struct BufferHead {
        object: [u64; 8],
        pool: Pointer,
        time: u64,
    }

    macro_rules! functions {
        ($($name:ident($($argument:ty),*) $(-> $result:ty)?;)*) => {
            /// The libraries stay loaded, as they register types for the process.
            struct Functions {
                $($name: unsafe extern "C" fn($($argument),*) $(-> $result)?,)*
                gst_app_sink_try_pull_sample: unsafe extern "C" fn(Pointer, u64) -> Pointer,
                _libraries: [Library; 2],
            }

            impl Functions {
                fn load() -> Result<Self, Failure> {
                    // SAFETY: signatures of the GStreamer 1.x documentation.
                    unsafe {
                        let core = Library::new("libgstreamer-1.0.so.0")?;
                        let app = Library::new("libgstapp-1.0.so.0")?;
                        Ok(Self {
                            $($name: *core.get(concat!(stringify!($name), "\0").as_bytes())?,)*
                            gst_app_sink_try_pull_sample:
                                *app.get(b"gst_app_sink_try_pull_sample\0")?,
                            _libraries: [core, app],
                        })
                    }
                }
            }
        };
    }

    functions! {
        gst_init_check(Pointer, Pointer, Pointer) -> c_int;
        gst_parse_launch(Text, Pointer) -> Pointer;
        gst_bin_get_by_name(Pointer, Text) -> Pointer;
        gst_element_get_static_pad(Pointer, Text) -> Pointer;
        gst_element_set_state(Pointer, c_int) -> c_int;
        gst_object_unref(Pointer);
        gst_mini_object_unref(Pointer);
        gst_caps_from_string(Text) -> Pointer;
        gst_caps_get_structure(Pointer, u32) -> Pointer;
        gst_structure_get_int(Pointer, Text, *mut c_int) -> c_int;
        gst_event_new_stream_start(Text) -> Pointer;
        gst_event_new_caps(Pointer) -> Pointer;
        gst_event_new_segment(Pointer) -> Pointer;
        gst_event_new_eos() -> Pointer;
        gst_segment_new() -> Pointer;
        gst_segment_init(Pointer, c_int);
        gst_segment_free(Pointer);
        gst_pad_push_event(Pointer, Pointer) -> c_int;
        gst_pad_push(Pointer, Pointer) -> c_int;
        gst_buffer_new_allocate(Pointer, usize, Pointer) -> Pointer;
        gst_buffer_fill(Pointer, usize, *const c_void, usize) -> usize;
        gst_buffer_extract(Pointer, usize, Pointer, usize) -> usize;
        gst_sample_get_caps(Pointer) -> Pointer;
        gst_sample_get_buffer(Pointer) -> Pointer;
    }

    impl Functions {
        fn get() -> Result<&'static Self, Failure> {
            static FUNCTIONS: OnceLock<Result<Functions, String>> = OnceLock::new();
            let functions = FUNCTIONS.get_or_init(|| {
                let functions = Self::load().map_err(|e| format!("install GStreamer 1.x: {e}"))?;
                // SAFETY: all three may be null.
                let ready =
                    unsafe { (functions.gst_init_check)(null_mut(), null_mut(), null_mut()) };
                if ready == 0 {
                    return Err("GStreamer does not start".into());
                }
                Ok(functions)
            });
            functions.as_ref().map_err(|e| e.clone().into())
        }
    }

    /// A reference that is given back.
    struct Owned(Pointer, Release);

    impl Owned {
        fn new(pointer: Pointer, release: Release) -> Result<Self, Failure> {
            if pointer.is_null() {
                return Err("GStreamer object missing".into());
            }
            Ok(Self(pointer, release))
        }

        /// For functions that take the reference.
        fn give(self) -> Pointer {
            std::mem::ManuallyDrop::new(self).0
        }
    }

    impl Drop for Owned {
        fn drop(&mut self) {
            // SAFETY: this reference is owned.
            unsafe { (self.1)(self.0) }
        }
    }

    pub(super) struct Native {
        functions: &'static Functions,
        sink: Owned,
        pad: Owned,
        pipeline: Owned,
    }

    // SAFETY: the objects have locks and are only used through `&mut`.
    unsafe impl Send for Native {}
    unsafe impl Sync for Native {}

    impl Drop for Native {
        fn drop(&mut self) {
            // SAFETY: the pipeline exists. State 1 is GST_STATE_NULL.
            unsafe { (self.functions.gst_element_set_state)(self.pipeline.0, 1) };
        }
    }

    impl Native {
        pub(super) fn new() -> Result<Self, Failure> {
            // More threads would delay the pictures.
            Self::open("avdec_h264 max-threads=1")
                .or_else(|_| Self::open("vah264dec"))
                .map_err(|e| format!("install the GStreamer libav or VA plugin: {e}").into())
        }

        fn open(decoder: &str) -> Result<Self, Failure> {
            let f = Functions::get()?;
            // Units go in at the first pad and are decoded in this thread.
            let graph = CString::new(format!(
                "identity name=source ! {decoder} ! videoconvert ! video/x-raw,format=NV12 \
                 ! appsink name=sink sync=false async=false"
            ))?;
            // SAFETY: documented calls, null pointers are caught by `Owned`.
            unsafe {
                let object = |pointer| Owned::new(pointer, f.gst_object_unref);
                let pipeline = object((f.gst_parse_launch)(graph.as_ptr(), null_mut()))?;
                let source = object((f.gst_bin_get_by_name)(pipeline.0, c"source".as_ptr()))?;
                let sink = object((f.gst_bin_get_by_name)(pipeline.0, c"sink".as_ptr()))?;
                let pad = object((f.gst_element_get_static_pad)(source.0, c"src".as_ptr()))?;
                let native = Self {
                    functions: f,
                    sink,
                    pad,
                    pipeline,
                };
                // GST_STATE_PLAYING
                if (f.gst_element_set_state)(native.pipeline.0, 4) == 0 {
                    return Err("decoder does not start".into());
                }
                native.event((f.gst_event_new_stream_start)(c"movie".as_ptr()))?;
                let kind = c"video/x-h264,stream-format=byte-stream,alignment=au";
                let caps = Owned::new(
                    (f.gst_caps_from_string)(kind.as_ptr()),
                    f.gst_mini_object_unref,
                )?;
                native.event((f.gst_event_new_caps)(caps.0))?;
                let segment = Owned::new((f.gst_segment_new)(), f.gst_segment_free)?;
                // GST_FORMAT_TIME
                (f.gst_segment_init)(segment.0, 3);
                native.event((f.gst_event_new_segment)(segment.0))?;
                Ok(native)
            }
        }

        fn event(&self, event: Pointer) -> Result<(), Failure> {
            // SAFETY: the pad takes the event.
            if event.is_null()
                || unsafe { (self.functions.gst_pad_push_event)(self.pad.0, event) } == 0
            {
                return Err("GStreamer rejects the stream".into());
            }
            Ok(())
        }

        fn receive(&mut self) -> Result<Vec<Picture>, Failure> {
            let f = self.functions;
            let mut pictures = vec![];
            loop {
                // SAFETY: caps, structure and buffer belong to the sample.
                unsafe {
                    let sample = (f.gst_app_sink_try_pull_sample)(self.sink.0, 0);
                    if sample.is_null() {
                        return Ok(pictures);
                    }
                    let sample = Owned::new(sample, f.gst_mini_object_unref)?;
                    let caps = (f.gst_sample_get_caps)(sample.0);
                    let buffer = (f.gst_sample_get_buffer)(sample.0);
                    if caps.is_null() || buffer.is_null() {
                        return Err("empty sample".into());
                    }
                    let format = (f.gst_caps_get_structure)(caps, 0);
                    let (mut width, mut height) = (0, 0);
                    if format.is_null()
                        || (f.gst_structure_get_int)(format, c"width".as_ptr(), &mut width) == 0
                        || (f.gst_structure_get_int)(format, c"height".as_ptr(), &mut height) == 0
                        || !(1..=MAX_SIZE as c_int).contains(&width)
                        || !(1..=MAX_SIZE as c_int).contains(&height)
                    {
                        return Err("invalid picture size".into());
                    }
                    // Default layout of this format.
                    let (width, height) = (width as usize, height as usize);
                    let stride = width.next_multiple_of(4);
                    let rows = height.next_multiple_of(2);
                    let mut data = vec![0; stride * rows * 3 / 2];
                    let size = data.len();
                    if (f.gst_buffer_extract)(buffer, 0, data.as_mut_ptr().cast(), size) != size {
                        return Err("incomplete picture".into());
                    }
                    let number = (*buffer.cast::<BufferHead>()).time;
                    pictures.push(
                        Picture {
                            number,
                            width,
                            height,
                            stride,
                            rows,
                            data,
                        }
                        .check()?,
                    );
                }
            }
        }
    }

    impl Host for Native {
        fn decode(&mut self, unit: &[u8], number: u64) -> Result<Vec<Picture>, Failure> {
            let f = self.functions;
            // SAFETY: the buffer is new and has the size of the unit.
            unsafe {
                let buffer = (f.gst_buffer_new_allocate)(null_mut(), unit.len(), null_mut());
                let buffer = Owned::new(buffer, f.gst_mini_object_unref)?;
                if (f.gst_buffer_fill)(buffer.0, 0, unit.as_ptr().cast(), unit.len()) != unit.len()
                {
                    return Err("incomplete unit".into());
                }
                (*buffer.0.cast::<BufferHead>()).time = number;
                let flow = (f.gst_pad_push)(self.pad.0, buffer.give());
                if flow != 0 {
                    return Err(format!("GStreamer rejects a unit ({flow})").into());
                }
            }
            self.receive()
        }

        fn finish(&mut self) -> Result<Vec<Picture>, Failure> {
            // SAFETY: the event is new.
            self.event(unsafe { (self.functions.gst_event_new_eos)() })?;
            self.receive()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Twelve pictures of 60x44 pixels in two groups, luma 16 + 18 * n. Made for this test.
    /// High profile with two B frames in a row.
    const REORDERED: &str = "000000016764000aacd1047eef016a04040280000003008000001e078912890000000168ebe3cb22\
         c00000016588840067fffedf32f814d85321045532d612e3b1b8b5fc1814310f81f5bd5d00000001\
         419a26c73c0fc06c808081f83885fffe8dc300000001019e42f213ff181100000001019e44f213ff\
         fb0150f0af1d99d9c96a52f176e856be25fa47d40400000001419a4c93c21086439e07e037404040\
         fc1c81f80d80433ffe9efc8100000001019e68d484ff181100000001019e6ad484fffb0150f0af1d\
         99d9c96a52f176e856be25fa47d40500000001419a6e97c2108790e781f814404040fc3207e04c01\
         09fffdf50d000000016764000aacd1047eef016a04040280000003008000001e0789128900000001\
         68ebe3cb22c0000001658882001bfffee103f814c8ec392d8c678691cdfcd847ab35bc4e6ffe454c\
         00000001419a26c73c0fc070808081f83884fffdf50c00000001019e42f213ff181100000001019e\
         44f213fffb0150f0af1d99d9c96a52f176e856be25fa47d404";
    /// Baseline profile.
    const PLAIN: &str = "000000016742c00ad9047eef016a04040280000003008000001e078913240000000168cb83cb2000\
         00016588840bf118a0002af34700010bd939393aebaebaebaebc00000001419a3817f37fffc11450\
         00110bf47000109dc4f89f13e7f3f9fcfe7f3f9fcfe000000001419a5405fcdffff04514000434fd\
         1c00041f713e27c4f9fcfe7f3f9fcfe7f3f800000001419a602fe6ffff8228a0002133e8e00020bb\
         89f13e27cfe7f3f9fcfe7f3f9fc000000001419a802fe6ffff8228a00020bfe8e000207b89f13e27\
         cfe7f3f9fcfe7f3f9fc000000001419aa02fe6ffff8228a000204be8e000203b89f13e27cfe7f3f9\
         fcfe7f3f9fc000000001419ac02fe3714000404e8e0007713e27c4f9fcfe7f3f9fcfe7f3f8000000\
         01419ae02fe2714000424b13e27c4f9fcfe7f3f9fcfe7f3f80000000016742c00ad9047eef016a04\
         040280000003008000001e078913240000000168cb83cb20000001658882037c46280008ef51c000\
         400a4e4e4ebaebaebaebaf00000001419a3817f37fffc1145000107ef47000101ac4f89f13e7f3f9\
         fcfe7f3f9fcfe000000001419a5405fcdffff0451400042e3d1c00040eb13e27c4f9fcfe7f3f9fcf\
         e7f3f800000001419a602be6ffff8228a00021b1e8e000209d89f13e27cfe7f3f9fcfe7f3f9fc0";

    const WORK: u32 = 0x0200_0000;
    const INPUT: u32 = 0x0300_0000;
    const OUT: u32 = 0x0310_0000;
    const FRAMES: u32 = 0x0400_0000;
    const PITCH: u32 = 256;

    fn stream(hex: &str) -> Vec<u8> {
        let digits: Vec<u8> = hex.chars().map(|c| c.to_digit(16).unwrap() as u8).collect();
        digits
            .chunks(2)
            .map(|pair| pair[0] << 4 | pair[1])
            .collect()
    }

    /// Gives pictures back in the order of `ORDER`, with the luma of their number.
    struct Fake(Vec<u64>);

    /// Numbers of the pictures of `REORDERED` in display order.
    const ORDER: [u64; 12] = [0, 2, 3, 1, 5, 6, 4, 7, 8, 10, 11, 9];

    impl Host for Fake {
        fn decode(&mut self, unit: &[u8], number: u64) -> Result<Vec<Picture>, Failure> {
            // The first unit of a decoder has everything it needs.
            let all = nals(unit);
            if self.0.is_empty() {
                assert_eq!(all[0].kind, Nal::SPS);
                assert!(all.iter().any(|nal| nal.kind == Nal::KEY));
            }
            assert_eq!(all.iter().filter(|nal| nal.is_slice()).count(), 1);
            self.0.push(number);
            Ok(self.output(1))
        }

        fn finish(&mut self) -> Result<Vec<Picture>, Failure> {
            Ok(self.output(0))
        }
    }

    impl Fake {
        /// Outputs what is next in order, up to a number of pictures that stay.
        fn output(&mut self, delay: usize) -> Vec<Picture> {
            let first = self.0.iter().min().copied().unwrap();
            let last = *self.0.iter().max().unwrap();
            let done = |last: u64| {
                let known = ORDER.iter().filter(move |&&n| n >= first);
                let count = known.clone().take_while(|&&n| n <= last).count();
                known.take(count.saturating_sub(delay)).copied()
            };
            let before = if last > first && delay != 0 {
                done(last - 1).count()
            } else if delay == 0 {
                done(last).count().saturating_sub(1)
            } else {
                0
            };
            let numbers: Vec<_> = done(last).skip(before).collect();
            let picture = |number| Picture {
                number,
                width: 60,
                height: 44,
                stride: 64,
                rows: 46,
                data: [
                    vec![number as u8; 64 * 46],
                    vec![100 + number as u8; 64 * 22],
                ]
                .concat(),
            };
            numbers.into_iter().map(picture).collect()
        }
    }

    fn fake() -> Result<Box<dyn Host>, Failure> {
        Ok(Box::new(Fake(vec![])))
    }

    fn missing() -> Result<Box<dyn Host>, Failure> {
        Err("missing in this test".into())
    }

    /// Holds the value for the callbacks.
    const USER: u32 = WORK - 0x100;

    struct Player {
        movie: Movie,
        m: Memory,
        open: fn() -> Result<Box<dyn Host>, Failure>,
        /// Luma, first byte of chroma and time of all pictures in order of their output.
        shown: Vec<(u32, u32, f64)>,
        /// Pictures of each callback.
        counts: Vec<u32>,
    }

    impl Player {
        fn new(open: fn() -> Result<Box<dyn Host>, Failure>) -> Self {
            let mut player = Self {
                movie: Movie::default(),
                m: Memory::new(),
                open,
                shown: vec![],
                counts: vec![],
            };
            player.m.set(USER, 0x5678);
            for (name, args) in [
                ("H264DECInitParam", [0x10_0000, WORK, 0, 0, 0]),
                ("H264DECSetParam_FPTR_OUTPUT", [WORK, 0x1234, 0, 0, 0]),
                ("H264DECSetParam_USER_MEMORY", [WORK, USER, 0, 0, 0]),
                ("H264DECOpen", [WORK, 0, 0, 0, 0]),
                ("H264DECBegin", [WORK, 0, 0, 0, 0]),
            ] {
                assert_eq!(player.call(name, args), OK, "{name}");
            }
            player
        }

        fn call(&mut self, name: &str, args: [u32; 5]) -> u32 {
            self.timed(name, args, 0.0)
        }

        /// Takes the part of the callback too.
        fn timed(&mut self, name: &str, args: [u32; 5], time: f64) -> u32 {
            let m = &mut self.m;
            let reply = self
                .movie
                .call_at(name, args, time.to_bits(), m, self.open)
                .unwrap();
            for (function, output) in reply.callbacks {
                assert_eq!(function, 0x1234);
                self.counts.push(m.word(output));
                assert_eq!(m.word(output + 8), 0x5678);
                for i in 0..m.word(output) {
                    let list = m.word(output + 4);
                    let result = m.word(list + 4 * i);
                    assert_eq!(
                        [0x10, 0x14, 0x18].map(|at| m.word(result + at)),
                        [64, 48, PITCH]
                    );
                    // The streams have both or neither.
                    let flags = [0x1c, 0x48].map(|at| m.read(result + at, 1));
                    assert_eq!(flags[0], flags[1]);
                    if flags[0] == 1 {
                        let crop = [0x20, 0x24, 0x28, 0x2c].map(|at| m.word(result + at));
                        assert_eq!(crop, [0, 4, 0, 4]);
                        let vui = m.word(result + 0x4c);
                        assert_eq!((m.word(vui + 0x14), m.word(vui + 0x18)), (1, 60));
                    }
                    let mut time = [0; 8];
                    m.bytes(result + 8, &mut time).unwrap();
                    let buffer = m.word(result + 0x44);
                    // Corners of the coded size, the space behind a row is not touched.
                    let luma = m.read(buffer, 1);
                    let chroma = m.read(buffer + 48 * PITCH, 1);
                    let near = |a: u32, b: u32| a.abs_diff(b) <= 2;
                    let corner = m.read(buffer + 47 * PITCH + 63, 1);
                    assert!(near(corner, luma), "{corner} {luma} at {i} {:x}", buffer);
                    assert!(near(m.read(buffer + 71 * PITCH + 62, 1), chroma));
                    assert_eq!(m.word(buffer + 47 * PITCH + 64), 0);
                    self.shown.push((luma, chroma, f64::from_be_bytes(time)));
                }
            }
            reply.value
        }

        /// Decodes a unit into a buffer of its own. The time is the number.
        fn unit(&mut self, unit: &[u8], number: u32) -> u32 {
            self.m.put(INPUT, unit).unwrap();
            let args = [WORK, INPUT, unit.len() as u32, 0, 0];
            assert_eq!(
                self.timed("H264DECSetBitstream", args, f64::from(number)),
                OK
            );
            self.call(
                "H264DECExecute",
                [WORK, FRAMES + number * 0x1_0000, 0, 0, 0],
            )
        }

        fn reload(&mut self) {
            let state = bincode::serialize(&self.movie).unwrap();
            self.movie = bincode::deserialize(&state).unwrap();
        }
    }

    /// Pictures of 64x48 pixels without compression, as access units of a baseline stream
    /// that says nothing about the order of its output. Luma is 16 + 18 * n.
    fn uncompressed(order: u32) -> Vec<Vec<u8>> {
        let mut sps = Writer::default();
        sps.put(0x42c0_1e, 24);
        // Number, bits of the frame number, kind of the order, references, size.
        sps.unsigned(0);
        sps.unsigned(0);
        sps.unsigned(order);
        if order == 0 {
            sps.unsigned(1);
        }
        sps.unsigned(1);
        sps.put(0, 1);
        sps.unsigned(3);
        sps.unsigned(2);
        sps.put(0b1100, 4);
        let mut pps = Writer::default();
        pps.unsigned(0);
        pps.unsigned(0);
        pps.put(0, 2);
        (0..3).for_each(|_| pps.unsigned(0));
        pps.put(0, 3);
        (0..3).for_each(|_| pps.unsigned(0));
        pps.put(0, 3);
        let mut sets = [sps.unit(0x67), pps.unit(0x68)].concat();
        let picture = |n: u32| {
            let mut slice = Writer::default();
            slice.unsigned(0);
            slice.unsigned(7);
            slice.unsigned(0);
            slice.put(n, 4);
            if n == 0 {
                slice.unsigned(0);
            }
            if order == 0 {
                slice.put(2 * n, 5);
            }
            slice.put(0, if n == 0 { 2 } else { 1 });
            slice.unsigned(0);
            for _ in 0..12 {
                slice.unsigned(25);
                slice.put(0, (8 - slice.bits % 8) % 8);
                (0..256).for_each(|_| slice.put(16 + 18 * n, 8));
                (0..128).for_each(|_| slice.put(128, 8));
            }
            slice.unit(if n == 0 { 0x65 } else { 0x41 })
        };
        sets.extend(picture(0));
        std::iter::once(sets).chain((1..12).map(picture)).collect()
    }

    /// Splits a stream with the guest function for it.
    fn units(player: &mut Player, data: &[u8]) -> Vec<Vec<u8>> {
        player.m.put(INPUT, data).unwrap();
        let mut at = 0;
        let mut all = vec![];
        while at < data.len() {
            let args = [WORK, INPUT, data.len() as u32, at as u32, OUT];
            assert_eq!(player.call("H264DECCheckDecunitLength", args), OK);
            let length = player.m.word(OUT) as usize;
            all.push(data[at..at + length].to_vec());
            at += length;
        }
        assert_eq!(all.len(), 12);
        all
    }

    #[test]
    fn finds_units_and_sizes() {
        let mut player = Player::new(missing);
        let data = [&[1, 2, 3, 0], stream(REORDERED).as_slice()].concat();
        let length = data.len() as u32;
        player.m.put(INPUT, &data).unwrap();
        // The start codes have four bytes, the first zero is filler.
        for name in ["H264DECFindDecstartpoint", "H264DECFindIdrpoint"] {
            assert_eq!(player.call(name, [INPUT, length, OUT, 0, 0]), OK);
            assert_eq!(player.m.word(OUT), 4, "{name}");
        }
        assert_eq!(
            player.call("H264DECGetImageSize", [INPUT, length, 4, OUT, OUT + 4]),
            OK
        );
        assert_eq!([player.m.word(OUT), player.m.word(OUT + 4)], [64, 48]);
        let args = [INPUT, 20, 21, OUT, OUT + 4];
        assert_eq!(player.call("H264DECGetImageSize", args), GENERIC);

        // Only the B frames may be left out.
        let mut skipped = vec![];
        for unit in units(&mut player, &stream(REORDERED)) {
            player.m.put(INPUT, &unit).unwrap();
            let args = [INPUT, unit.len() as u32, OUT, 0, 0];
            assert_eq!(player.call("H264DECCheckSkipableFrame", args), OK);
            skipped.push(player.m.word(OUT));
        }
        assert_eq!(skipped, [0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1]);
    }

    #[test]
    fn reads_sequence_parameters() {
        let data = stream(REORDERED);
        let sps = Sps::parse(&data[nals(&data)[0].body()]).unwrap();
        assert_eq!((sps.width, sps.height, sps.pitch()), (64, 48, 256));
        assert_eq!(sps.crop, Some([0, 4, 0, 4]));
        let vui = sps.vui.unwrap();
        // Limited range and the matrix of BT.709.
        assert_eq!((vui[8], vui[0xa], vui[0xb], vui[0xe]), (1, 0, 1, 1));
        // Restrictions with two pictures out of order.
        assert_eq!((vui[0x21], vui[0x2d]), (1, 1));
        for length in 0..data.len().min(40) {
            // Must not panic.
            Sps::parse(&data[..length]);
        }
        assert_eq!(unescape(&[0, 0, 3, 0, 0, 3, 1, 3]), [0, 0, 0, 0, 1, 3]);
    }

    #[test]
    fn baseline_parameters_can_exclude_a_delay() {
        for order in [2, 0] {
            let data = uncompressed(order)[0].clone();
            let new = prepare(&data, true);
            let read = |data: &[u8]| Sps::parse(&data[nals(data)[0].body()]).unwrap();
            let (old, sps) = (read(&data), read(&new));
            assert_eq!((sps.width, sps.height, sps.references), (64, 48, 1));
            assert_eq!((old.crop, old.vui), (sps.crop, None));
            let mut vui = [0; 0x30];
            // Restricted, vectors, their size, no reordering, one picture.
            for (at, value) in [(0x21, 1), (0x22, 1), (0x29, 16), (0x2b, 16), (0x2f, 1)] {
                vui[at] = value;
            }
            assert_eq!(sps.vui, Some(vui));
            // The rest is the same, and there is nothing left to add.
            let [old, all] = [nals(&data), nals(&new)].map(|all| all[1].start);
            assert_eq!(data[old..], new[all..]);
            assert_eq!(*prepare(&new, true), *new);
            assert_eq!(*prepare(&data, false), *data);
        }
        for data in [REORDERED, PLAIN].map(stream) {
            assert_eq!(*prepare(&data, true), *data);
        }
        for length in 0..40 {
            // Must not panic.
            prepare(&stream(PLAIN)[..length], true);
        }
    }

    #[test]
    fn calculates_the_memory() {
        let mut player = Player::new(missing);
        let mut size = |profile, level, width| {
            let args = [profile, level, width, 720, OUT];
            let error = player.call("H264DECMemoryRequirement", args);
            (error, player.m.word(OUT))
        };
        assert_eq!(size(100, 42, 1280), (OK, 0x220_0000 + 0x48_0000 + 0x3ff));
        assert_eq!(size(110, 42, 1280).0, INVALID_PROFILE);
        assert_eq!(size(77, 42, 0).0, INVALID_PARAMETER);
        assert_eq!(size(77, 7, 1280).0, INVALID_PARAMETER);
    }

    #[test]
    fn outputs_in_display_order_and_reloads() {
        // A state after any number of pictures changes nothing.
        for reload in 0..=12 {
            let mut player = Player::new(fake);
            let units = units(&mut player, &stream(REORDERED));
            for (i, unit) in units.iter().enumerate() {
                if i == reload {
                    player.reload();
                }
                assert_eq!(player.unit(unit, i as u32), TAKEN);
            }
            if reload == 12 {
                player.reload();
            }
            let decoder = &player.movie.decoders[&WORK];
            // The units before the second key frame are not needed any more.
            assert_eq!(decoder.stream.units[0].number, 8, "reload at {reload}");
            assert_eq!(player.call("H264DECEnd", [WORK, 0, 0, 0, 0]), OK);
            let expected: Vec<_> = ORDER
                .iter()
                .map(|&n| (n as u32, 100 + n as u32, n as f64))
                .collect();
            assert_eq!(player.shown, expected, "reload at {reload}");
            assert!(player.movie.decoders[&WORK].stream.pending.is_empty());
        }
    }

    #[test]
    fn callbacks_can_have_one_picture_each() {
        for (per_frame, end) in [(false, false), (true, false), (true, true), (false, true)] {
            let mut player = Player::new(fake);
            let args = [WORK, 0x2000_0002, u32::from(per_frame), 0, 0];
            assert_eq!(player.call("H264DECSetParam", args), OK);
            // This function takes the value itself.
            let args = [WORK, 0x7000_0001, 0x5678, 0, 0];
            assert_eq!(player.call("H264DECSetParam", args), OK);
            let mut units = units(&mut player, &stream(REORDERED));
            if end {
                // The end of the first sequence, and that of the stream in its own unit.
                units[7].extend([0, 0, 1, 10]);
                units.push(vec![0, 0, 0, 1, 11]);
            }
            for (i, unit) in units.iter().enumerate() {
                if i == 7 {
                    player.reload();
                }
                // The end of the stream has no picture of its own.
                let value = if i == 12 { OK } else { TAKEN };
                assert_eq!(player.unit(unit, i as u32), value);
                if end && matches!(i, 7 | 12) {
                    assert_eq!(player.shown.len(), i.min(11) + 1);
                }
            }
            if !end {
                assert_eq!(player.call("H264DECFlush", [WORK, 0, 0, 0, 0]), OK);
            }
            let numbers: Vec<_> = player.shown.iter().map(|s| u64::from(s.0)).collect();
            assert_eq!(numbers, ORDER);
            assert_eq!(player.counts.iter().sum::<u32>(), 12);
            assert_eq!(player.counts.iter().all(|n| *n == 1), per_frame);
        }
    }

    #[test]
    fn pictures_take_the_time_of_the_hardware() {
        // A title that decodes ahead must not get pictures without an end at one moment.
        let mut player = Player::new(fake);
        let one = 12 * CLOCK / SPEED;
        let mut execute = |unit: &[u8], now: u64| {
            player.m.put(INPUT, unit).unwrap();
            let args = [WORK, INPUT, unit.len() as u32, 0, 0];
            player.call("H264DECSetBitstream", args);
            let args = [WORK, FRAMES, 0, 0, 0];
            let (movie, m) = (&mut player.movie, &mut player.m);
            let mut reply = movie.call_at("H264DECExecute", args, 0, m, fake).unwrap();
            movie.charge(&mut reply, now);
            reply.until
        };
        let data = stream(PLAIN);
        let starts: Vec<_> = nals(&data).iter().map(|nal| nal.start).collect();
        // The sets alone cost nothing, the picture of 4x3 macroblocks does.
        assert_eq!(execute(&data[..starts[2]], 0), None);
        assert_eq!(execute(&data[starts[2]..starts[3]], 0), Some(one));
        // The second one waits for the first, a late one starts at once.
        assert_eq!(execute(&data[starts[3]..starts[4]], 5), Some(2 * one));
        let late = 9 * one;
        assert_eq!(execute(&data[starts[4]..starts[5]], late), Some(late + one));
    }

    #[test]
    fn continues_without_a_decoder_and_rejects_bad_calls() {
        let mut player = Player::new(missing);
        let units = units(&mut player, &stream(PLAIN));
        // Nothing to predict from.
        let sets = &units[0][..nals(&units[0])[2].start];
        assert_eq!(player.unit(sets, 0), OK);
        assert_eq!(player.unit(&units[1], 0), GENERIC);
        for (i, unit) in units.iter().enumerate() {
            assert_eq!(player.unit(unit, i as u32), TAKEN);
        }
        let black: Vec<_> = (0..12).map(|i| (16, 128, f64::from(i))).collect();
        assert_eq!(player.shown, black);
        assert_eq!(player.unit(&[1, 2, 3], 0), GENERIC);
        assert_eq!(
            player.call("H264DECExecute", [WORK, FRAMES, 0, 0, 0]),
            INVALID_PARAMETER
        );
        assert_eq!(
            player.call("H264DECExecute", [WORK + 4, FRAMES, 0, 0, 0]),
            INVALID_PARAMETER
        );
        assert_eq!(
            player.call("H264DECInitParam", [64, WORK, 0, 0, 0]),
            OUT_OF_MEMORY
        );
        let unknown = player
            .movie
            .call_at("H264DECOther", [WORK; 5], 0, &mut player.m, missing);
        assert!(unknown.is_err());
    }

    #[cfg(windows)]
    #[test]
    fn waits_only_for_pictures_that_are_due() {
        use super::windows_host::Late;
        let limit = std::time::Duration::from_millis(5);
        let mut late = Late::new();
        let mut asked = 0;
        // Ready at the third question.
        late.inside = 1;
        let got = late.collect(std::time::Duration::from_secs(60), || {
            asked += 1;
            Ok::<_, ()>(if asked == 3 { vec![7] } else { vec![] })
        });
        assert_eq!((got, asked), (Ok(vec![7]), 3));
        assert_eq!((late.inside, late.depth), (0, 0));
        // A stream that holds two pictures back costs two waits, then none.
        for (inside, depth) in [(1, 1), (2, 2), (2, 2)] {
            late.inside = inside;
            assert_eq!(
                late.collect(limit, || Ok::<Vec<u8>, ()>(vec![])),
                Ok(vec![])
            );
            assert_eq!(late.depth, depth);
        }
        // Two fields for each picture must not wait for ever.
        for inside in 3..100 {
            late.inside = inside;
            late.collect(limit, || Ok::<Vec<u8>, ()>(vec![])).unwrap();
        }
        assert_eq!((late.waits, late.depth), (0, 8));
        assert_eq!(late.collect(limit, || Err::<Vec<u8>, _>(5)), Err(5));
    }

    #[test]
    #[ignore = "requires the video decoder of the system"]
    fn plays_with_the_system_decoder() {
        for (data, reordered) in [(REORDERED, true), (PLAIN, false)] {
            for reload in [None, Some(5), Some(9)] {
                let mut player = Player::new(open_host);
                let units = units(&mut player, &stream(data));
                for (i, unit) in units.iter().enumerate() {
                    if Some(i) == reload {
                        player.reload();
                    }
                    assert_eq!(player.unit(unit, i as u32), TAKEN);
                    if !reordered {
                        assert_eq!(player.shown.len(), i + 1, "no delay");
                    }
                }
                assert_eq!(player.call("H264DECFlush", [WORK, 0, 0, 0, 0]), OK);
                assert_eq!(player.shown.len(), 12);
                for (i, &(luma, chroma, time)) in player.shown.iter().enumerate() {
                    assert!(luma.abs_diff(16 + 18 * i as u32) <= 2, "{:?}", player.shown);
                    assert!(chroma.abs_diff(128) <= 2);
                    let number = if reordered { ORDER[i] } else { i as u64 };
                    assert_eq!(time, number as f64);
                    // The second byte of chroma is red.
                    let buffer = FRAMES + number as u32 * 0x1_0000;
                    let red = player.m.read(buffer + 48 * PITCH + 1, 1);
                    assert!(red.abs_diff(100 + 4 * i as u32) <= 2);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires the video decoder of the system"]
    fn plain_streams_have_no_delay() {
        for (order, per_frame) in [(2, 0), (0, 0), (0, 1)] {
            let mut player = Player::new(open_host);
            let args = [WORK, per_frame, 0, 0, 0];
            assert_eq!(player.call("H264DECSetParam_OUTPUT_PER_FRAME", args), OK);
            let units = uncompressed(order);
            assert_eq!(units.len(), 12);
            let mut waiting = vec![];
            for (i, unit) in units.iter().enumerate() {
                assert_eq!(player.unit(unit, i as u32), TAKEN);
                waiting.push(i + 1 - player.shown.len());
            }
            println!("order {order}, output per frame {per_frame}, waiting {waiting:?}");
            assert_eq!(player.unit(&[0, 0, 1, 11], 12), OK);
            let shown: Vec<_> = player.shown.iter().map(|s| (s.0, s.2)).collect();
            let expected: Vec<_> = (0..12).map(|i| (16 + 18 * i, f64::from(i))).collect();
            assert_eq!(shown, expected);
            // Here the order of decoding is that of the output.
            if order == 2 || per_frame == 1 {
                assert!(waiting.iter().all(|n| *n == 0), "{waiting:?}");
            }
        }
    }
}
