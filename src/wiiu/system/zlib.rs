//! zlib 1.2.5 on streams in memory of the application.
//!
//! References: RFC 1950, 1951 and 1952 and the public interface zlib.h, whose `z_stream`
//! has 32-bit fields here: next_in, avail_in, total_in, next_out, avail_out, total_out,
//! msg, state, zalloc, zfree, opaque, data_type, adler and reserved.
//!
//! Decompression is our own decoder because its state has to go into save states. The
//! compressor hands parts of the input to flate2 and keeps nothing but bytes between
//! calls. Matches do not reach across parts, so the output is a little larger than that
//! of zlib. The allocation functions of the stream are never called.
use super::*;
use flate2::{Compress, Compression, FlushCompress, Status};

const OK: i32 = 0;
const STREAM_END: i32 = 1;
const NEED_DICT: i32 = 2;
const STREAM_ERROR: i32 = -2;
const DATA_ERROR: i32 = -3;
const BUF_ERROR: i32 = -5;
const VERSION_ERROR: i32 = -6;
const NO_FLUSH: u32 = 0;
const FINISH: u32 = 4;
const BLOCK: u32 = 5;
const WINDOW: usize = 32768;
/// Input that is compressed at once.
const PART: usize = 256 << 10;

pub(super) fn crc32(start: u32, data: &[u8]) -> u32 {
    let mut hasher = crc32fast::Hasher::new_with_initial(start);
    hasher.update(data);
    hasher.finalize()
}
pub(super) fn adler32(start: u32, data: &[u8]) -> u32 {
    let (mut a, mut b) = (start & 0xffff, start >> 16);
    // The sums of this many bytes fit into 32 bits.
    for part in data.chunks(5552) {
        for v in part {
            a += u32::from(*v);
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    b << 16 | a
}

/// What surrounds the compressed data.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
enum Wrap {
    Raw,
    Zlib,
    Gzip,
    /// Zlib or gzip, by the first bytes.
    Either,
}
impl Wrap {
    fn new(bits: i32, inflate: bool) -> Option<Self> {
        Some(match bits {
            -15..=-8 => Self::Raw,
            8..=15 => Self::Zlib,
            0 if inflate => Self::Zlib,
            24..=31 => Self::Gzip,
            40..=47 if inflate => Self::Either,
            _ => return None,
        })
    }
    fn check(self, old: u32, data: &[u8]) -> u32 {
        match self {
            Self::Raw => old,
            Self::Gzip => crc32(old, data),
            _ => adler32(old, data),
        }
    }
}

#[derive(Serialize, Deserialize)]
pub(super) enum Stream {
    Inflate(Box<Inflate>),
    Deflate(Box<Deflate>),
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    Head,
    /// Bytes of the gzip header that are left, then the optional parts.
    GzipHead(u8),
    GzipExtraSize,
    GzipExtra(u32),
    GzipName,
    GzipComment,
    GzipCheck,
    Dictionary,
    NeedDictionary,
    Block,
    StoredSize,
    Stored(u32),
    Counts,
    CodeLengths(u32),
    Lengths(u32),
    Symbol,
    LengthExtra(u8),
    Distance,
    DistanceExtra(u8),
    Copy,
    Literal(u8),
    Trailer,
    TrailerSize,
    Done,
    Bad,
}

/// Decoder of one prefix code.
#[derive(Default)]
struct Code {
    /// Symbol << 4 | length for each value of the next bits, 0 for longer codes.
    fast: Vec<u16>,
    count: [u16; 16],
    symbols: Vec<u16>,
}
const FAST: u32 = 10;
impl Code {
    /// `strict` refuses a code that leaves values unused, other than a single code.
    fn new(lengths: &[u8], strict: bool) -> Option<Self> {
        let mut count = [0u16; 16];
        for n in lengths {
            count[usize::from(*n)] += 1;
        }
        count[0] = 0;
        let mut left = 1i32;
        for n in &count[1..] {
            left = left * 2 - i32::from(*n);
            if left < 0 {
                return None;
            }
        }
        let used: u16 = count.iter().sum();
        if left > 0 && used > 0 && (strict || used != 1 || count[1] != 1) {
            return None;
        }
        let mut start = [0u16; 17];
        for n in 1..16 {
            start[n + 1] = start[n] + count[n];
        }
        let mut symbols = vec![0; usize::from(used)];
        let mut next = start;
        for (symbol, n) in lengths.iter().enumerate().filter(|(_, n)| **n != 0) {
            let at = &mut next[usize::from(*n)];
            symbols[usize::from(*at)] = symbol as u16;
            *at += 1;
        }
        // Codes of one length are consecutive values, first bit in the lowest place.
        let mut fast = vec![0; 1 << FAST];
        let mut code = 0u32;
        for n in 1..=FAST {
            for i in 0..u32::from(count[n as usize]) {
                let symbol = symbols[usize::from(start[n as usize]) + i as usize];
                let first = code.reverse_bits() >> (32 - n);
                for slot in fast[first as usize..].iter_mut().step_by(1 << n) {
                    *slot = symbol << 4 | n as u16;
                }
                code += 1;
            }
            code <<= 1;
        }
        Some(Self {
            fast,
            count,
            symbols,
        })
    }
    /// The next symbol and its length. `Err(true)` for an invalid code and
    /// `Err(false)` if there are not enough bits.
    #[inline]
    fn symbol(&self, hold: u64, bits: u32) -> Result<(u16, u32), bool> {
        let entry = self.fast[hold as usize & ((1 << FAST) - 1)];
        let n = u32::from(entry & 15);
        if n != 0 {
            return if n <= bits {
                Ok((entry >> 4, n))
            } else {
                Err(false)
            };
        }
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for n in 1..16 {
            if n > bits {
                return Err(false);
            }
            code |= (hold >> (n - 1) & 1) as i32;
            let count = i32::from(self.count[n as usize]);
            if code - first < count {
                return Ok((self.symbols[(index + code - first) as usize], n));
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(true)
    }
}
#[derive(Default)]
struct Codes {
    literal: Code,
    distance: Code,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Inflate {
    wrap: Wrap,
    start: Wrap,
    stage: Stage,
    hold: u64,
    bits: u32,
    last: bool,
    flags: u8,
    /// Numbers of literal, distance and length codes.
    counts: [u16; 3],
    /// Code lengths of the block, those of the literals first.
    lengths: Vec<u8>,
    order: [u8; 19],
    length: u32,
    distance: u32,
    /// The last output.
    window: Vec<u8>,
    check: u32,
    total: u32,
    #[serde(skip)]
    codes: Option<Codes>,
}
/// Input and output of one step.
struct Io<'a> {
    input: &'a [u8],
    at: usize,
    out: &'a mut [u8],
    pos: usize,
}
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

impl Inflate {
    fn new(wrap: Wrap) -> Self {
        Self {
            wrap,
            start: wrap,
            stage: if wrap == Wrap::Raw {
                Stage::Block
            } else {
                Stage::Head
            },
            hold: 0,
            bits: 0,
            last: false,
            flags: 0,
            counts: [0; 3],
            lengths: Vec::new(),
            order: [0; 19],
            length: 0,
            distance: 0,
            window: Vec::new(),
            check: 1,
            total: 0,
            codes: None,
        }
    }
    fn need(&mut self, n: u32, io: &mut Io) -> Option<()> {
        while self.bits < n {
            let byte = *io.input.get(io.at)?;
            io.at += 1;
            self.hold |= u64::from(byte) << self.bits;
            self.bits += 8;
        }
        Some(())
    }
    fn take(&mut self, n: u32) -> u32 {
        let v = self.hold & ((1u64 << n) - 1);
        self.hold >>= n;
        self.bits -= n;
        v as u32
    }
    fn get(&mut self, n: u32, io: &mut Io) -> Option<u32> {
        self.need(n, io)?;
        Some(self.take(n))
    }
    fn symbol(&mut self, distance: bool, io: &mut Io) -> Option<Result<u16, ()>> {
        loop {
            let codes = self.codes.as_ref()?;
            let code = if distance {
                &codes.distance
            } else {
                &codes.literal
            };
            match code.symbol(self.hold, self.bits) {
                Ok((symbol, n)) => {
                    self.take(n);
                    return Some(Ok(symbol));
                }
                Err(true) => return Some(Err(())),
                Err(false) => self.need(self.bits + 1, io)?,
            }
        }
    }
    /// Decoders of the lengths that were read. They are not part of a save state.
    fn build(&mut self) -> bool {
        if self.codes.is_some() {
            return true;
        }
        let literals = usize::from(self.counts[0]);
        if self.lengths.len() < literals || literals < 257 {
            return false;
        }
        let (literal, distance) = self.lengths.split_at(literals);
        let codes = Code::new(literal, false).zip(Code::new(distance, false));
        self.codes = codes.map(|(literal, distance)| Codes { literal, distance });
        self.codes.is_some()
    }
    /// Copies `n` bytes from `distance` behind the output. False if there are too few.
    fn repeat(&self, io: &mut Io, n: usize) -> bool {
        let distance = self.distance as usize;
        if distance > io.pos + self.window.len() {
            return false;
        }
        for _ in 0..n {
            io.out[io.pos] = if distance <= io.pos {
                io.out[io.pos - distance]
            } else {
                self.window[self.window.len() + io.pos - distance]
            };
            io.pos += 1;
        }
        true
    }
    /// Decodes while there is plenty of input and output.
    fn fast(&mut self, io: &mut Io) -> Result<(), ()> {
        let Some(codes) = self.codes.take() else {
            return Err(());
        };
        let mut result = Ok(());
        while io.at + 8 <= io.input.len() && io.pos + 258 <= io.out.len() {
            // At least 56 bits, more than the longest sequence of 48.
            let next: [u8; 8] = io.input[io.at..io.at + 8].try_into().unwrap();
            self.hold |= u64::from_le_bytes(next) << self.bits;
            let bytes = (63 - self.bits) >> 3;
            io.at += bytes as usize;
            self.bits += bytes * 8;
            self.hold &= u64::MAX >> (64 - self.bits);
            let Ok((symbol, n)) = codes.literal.symbol(self.hold, self.bits) else {
                result = Err(());
                break;
            };
            self.take(n);
            match symbol {
                0..=255 => {
                    io.out[io.pos] = symbol as u8;
                    io.pos += 1;
                }
                256 => {
                    self.end_block();
                    break;
                }
                257..=285 => {
                    let i = usize::from(symbol) - 257;
                    let length = u32::from(LENGTH_BASE[i]) + self.take(LENGTH_EXTRA[i].into());
                    let symbol = codes.distance.symbol(self.hold, self.bits);
                    let Ok((symbol @ 0..30, n)) = symbol else {
                        result = Err(());
                        break;
                    };
                    self.take(n);
                    let i = usize::from(symbol);
                    let extra = self.take(DISTANCE_EXTRA[i].into());
                    self.distance = u32::from(DISTANCE_BASE[i]) + extra;
                    let (distance, length) = (self.distance as usize, length as usize);
                    if distance <= io.pos && distance >= length {
                        let from = io.pos - distance;
                        io.out.copy_within(from..from + length, io.pos);
                        io.pos += length;
                    } else if !self.repeat(io, length) {
                        result = Err(());
                        break;
                    }
                }
                _ => {
                    result = Err(());
                    break;
                }
            }
        }
        // Return the bytes that were not needed.
        let unused = self.bits / 8;
        io.at -= unused as usize;
        self.bits -= unused * 8;
        self.hold &= (1u64 << self.bits) - 1;
        if self.stage == Stage::Symbol {
            self.codes = Some(codes);
        }
        result
    }
    fn end_block(&mut self) {
        self.codes = None;
        self.stage = if self.last {
            Stage::Trailer
        } else {
            Stage::Block
        };
    }
    /// Runs until the input or the space for output ends.
    fn run(&mut self, io: &mut Io) {
        while self.stage != Stage::Bad && self.stage != Stage::Done {
            match self.step(io) {
                Some(Ok(stage)) => self.stage = stage,
                Some(Err(())) => self.stage = Stage::Bad,
                None => break,
            }
        }
    }
    /// One stage. None if it has to wait.
    fn step(&mut self, io: &mut Io) -> Option<Result<Stage, ()>> {
        Some(Ok(match self.stage {
            Stage::Head => {
                self.need(16, io)?;
                let head = self.hold & 0xffff;
                let gzip = head == 0x8b1f;
                if gzip && matches!(self.wrap, Wrap::Gzip | Wrap::Either) {
                    self.take(16);
                    self.wrap = Wrap::Gzip;
                    self.check = 0;
                    Stage::GzipHead(8)
                } else {
                    let (method, flags) = (self.take(8), self.take(8));
                    if self.wrap == Wrap::Gzip
                        || (method << 8 | flags) % 31 != 0
                        || method & 15 != 8
                        || method >> 4 > 7
                    {
                        return Some(Err(()));
                    }
                    self.wrap = Wrap::Zlib;
                    self.check = 1;
                    if flags & 32 != 0 {
                        Stage::Dictionary
                    } else {
                        Stage::Block
                    }
                }
            }
            Stage::GzipHead(0) => {
                if self.flags & 4 != 0 {
                    Stage::GzipExtraSize
                } else {
                    Stage::GzipName
                }
            }
            Stage::GzipHead(n) => {
                let byte = self.get(8, io)?;
                match n {
                    8 if byte != 8 => return Some(Err(())),
                    7 if byte & 0xe0 != 0 => return Some(Err(())),
                    7 => self.flags = byte as u8,
                    _ => {}
                }
                Stage::GzipHead(n - 1)
            }
            Stage::GzipExtraSize => Stage::GzipExtra(self.get(16, io)?),
            Stage::GzipExtra(0) => Stage::GzipName,
            Stage::GzipExtra(n) => {
                self.get(8, io)?;
                Stage::GzipExtra(n - 1)
            }
            Stage::GzipName => {
                if self.flags & 8 == 0 || self.get(8, io)? == 0 {
                    Stage::GzipComment
                } else {
                    Stage::GzipName
                }
            }
            Stage::GzipComment => {
                if self.flags & 16 == 0 || self.get(8, io)? == 0 {
                    Stage::GzipCheck
                } else {
                    Stage::GzipComment
                }
            }
            Stage::GzipCheck => {
                if self.flags & 2 != 0 {
                    self.get(16, io)?;
                }
                Stage::Block
            }
            Stage::Dictionary => {
                self.check = self.get(32, io)?.swap_bytes();
                Stage::NeedDictionary
            }
            Stage::NeedDictionary => return None,
            Stage::Block => {
                if self.last {
                    Stage::Trailer
                } else {
                    let head = self.get(3, io)?;
                    self.last = head & 1 != 0;
                    match head >> 1 {
                        0 => {
                            // The rest of the byte is unused.
                            self.take(self.bits % 8);
                            Stage::StoredSize
                        }
                        1 => {
                            self.counts = [288, 32, 0];
                            self.lengths = [(8, 144), (9, 112), (7, 24), (8, 8), (5, 32)]
                                .iter()
                                .flat_map(|(n, count)| std::iter::repeat_n(*n, *count))
                                .collect();
                            self.codes = None;
                            Stage::Symbol
                        }
                        2 => Stage::Counts,
                        _ => return Some(Err(())),
                    }
                }
            }
            Stage::StoredSize => {
                let v = self.get(32, io)?;
                if v & 0xffff != !v >> 16 {
                    return Some(Err(()));
                }
                Stage::Stored(v & 0xffff)
            }
            Stage::Stored(0) => Stage::Block,
            Stage::Stored(n) => {
                let count = (n as usize)
                    .min(io.input.len() - io.at)
                    .min(io.out.len() - io.pos);
                if count == 0 {
                    return None;
                }
                io.out[io.pos..io.pos + count].copy_from_slice(&io.input[io.at..io.at + count]);
                io.pos += count;
                io.at += count;
                Stage::Stored(n - count as u32)
            }
            Stage::Counts => {
                let v = self.get(14, io)?;
                self.counts = [
                    (v & 31) as u16 + 257,
                    (v >> 5 & 31) as u16 + 1,
                    (v >> 10) as u16 + 4,
                ];
                if self.counts[0] > 286 || self.counts[1] > 30 {
                    return Some(Err(()));
                }
                self.order = [0; 19];
                Stage::CodeLengths(0)
            }
            Stage::CodeLengths(i) => {
                if i == u32::from(self.counts[2]) {
                    self.lengths.clear();
                    let Some(code) = Code::new(&self.order, true) else {
                        return Some(Err(()));
                    };
                    self.codes = Some(Codes {
                        literal: code,
                        ..Default::default()
                    });
                    Stage::Lengths(0)
                } else {
                    self.order[ORDER[i as usize]] = self.get(3, io)? as u8;
                    Stage::CodeLengths(i + 1)
                }
            }
            Stage::Lengths(_) => {
                if self.codes.is_none() {
                    // After a save state was loaded.
                    let literal = Code::new(&self.order, true)?;
                    self.codes = Some(Codes {
                        literal,
                        ..Default::default()
                    });
                }
                let all = usize::from(self.counts[0] + self.counts[1]);
                if self.lengths.len() == all {
                    self.codes = None;
                    if self.lengths[256] == 0 || !self.build() {
                        return Some(Err(()));
                    }
                    return Some(Ok(Stage::Symbol));
                }
                // The symbol and its repeat count are consumed together.
                let (symbol, n) = loop {
                    let code = &self.codes.as_ref()?.literal;
                    match code.symbol(self.hold, self.bits) {
                        Ok(found) => break found,
                        Err(true) => return Some(Err(())),
                        Err(false) => self.need(self.bits + 1, io)?,
                    }
                };
                let (extra, base) = match symbol {
                    16 => (2, 3),
                    17 => (3, 3),
                    18 => (7, 11),
                    _ => (0, 1),
                };
                self.need(n + extra, io)?;
                self.take(n);
                let count = base + self.take(extra) as usize;
                let value = match symbol {
                    16 => match self.lengths.last() {
                        Some(v) => *v,
                        None => return Some(Err(())),
                    },
                    17 | 18 => 0,
                    v => v as u8,
                };
                if self.lengths.len() + count > all {
                    return Some(Err(()));
                }
                self.lengths.extend(std::iter::repeat_n(value, count));
                Stage::Lengths(0)
            }
            Stage::Symbol => {
                if !self.build() {
                    return Some(Err(()));
                }
                if io.at + 8 <= io.input.len() && io.pos + 258 <= io.out.len() {
                    return Some(self.fast(io).map(|_| self.stage));
                }
                match self.symbol(false, io)? {
                    Ok(v @ 0..=255) => Stage::Literal(v as u8),
                    Ok(256) => {
                        self.end_block();
                        self.stage
                    }
                    Ok(v @ 257..=285) => {
                        let i = usize::from(v) - 257;
                        self.length = LENGTH_BASE[i].into();
                        Stage::LengthExtra(LENGTH_EXTRA[i])
                    }
                    _ => return Some(Err(())),
                }
            }
            Stage::LengthExtra(n) => {
                self.length += self.get(n.into(), io)?;
                Stage::Distance
            }
            Stage::Distance => {
                if !self.build() {
                    return Some(Err(()));
                }
                match self.symbol(true, io)? {
                    Ok(v @ 0..30) => {
                        self.distance = DISTANCE_BASE[usize::from(v)].into();
                        Stage::DistanceExtra(DISTANCE_EXTRA[usize::from(v)])
                    }
                    _ => return Some(Err(())),
                }
            }
            Stage::DistanceExtra(n) => {
                self.distance += self.get(n.into(), io)?;
                Stage::Copy
            }
            Stage::Copy => {
                let count = (self.length as usize).min(io.out.len() - io.pos);
                if count == 0 {
                    return None;
                }
                if !self.repeat(io, count) {
                    return Some(Err(()));
                }
                self.length -= count as u32;
                if self.length == 0 {
                    Stage::Symbol
                } else {
                    Stage::Copy
                }
            }
            Stage::Literal(v) => {
                *io.out.get_mut(io.pos)? = v;
                io.pos += 1;
                Stage::Symbol
            }
            Stage::Trailer => {
                if self.wrap == Wrap::Raw {
                    return Some(Ok(Stage::Done));
                }
                self.take(self.bits % 8);
                self.need(32, io)?;
                // Bring the checksum up to date first.
                let v = self.take(32);
                let expected = self.wrap.check(self.check, &io.out[..io.pos]);
                let v = if self.wrap == Wrap::Gzip {
                    v
                } else {
                    v.swap_bytes()
                };
                if v != expected {
                    return Some(Err(()));
                }
                if self.wrap == Wrap::Gzip {
                    Stage::TrailerSize
                } else {
                    Stage::Done
                }
            }
            Stage::TrailerSize => {
                let total = self.total.wrapping_add(io.pos as u32);
                if self.get(32, io)? != total {
                    return Some(Err(()));
                }
                Stage::Done
            }
            Stage::Done | Stage::Bad => return None,
        }))
    }
    /// Decodes a piece of input. Returns the bytes that were read and written.
    fn decode(&mut self, input: &[u8], out: &mut [u8]) -> (usize, usize) {
        let mut io = Io {
            input,
            at: 0,
            out,
            pos: 0,
        };
        self.run(&mut io);
        let (at, pos) = (io.at, io.pos);
        let new = &out[..pos];
        if self.stage != Stage::NeedDictionary {
            self.check = self.wrap.check(self.check, new);
        }
        self.total = self.total.wrapping_add(pos as u32);
        if self.stage == Stage::Done {
            self.window = Vec::new();
        } else if pos >= WINDOW {
            self.window.clear();
            self.window.extend(&new[pos - WINDOW..]);
        } else if pos > 0 {
            let old = (self.window.len() + pos).saturating_sub(WINDOW);
            self.window.drain(..old);
            self.window.extend(new);
        }
        (at, pos)
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Deflate {
    wrap: Wrap,
    level: u32,
    begun: bool,
    input: Vec<u8>,
    output: Vec<u8>,
    /// Bytes of the output that were delivered.
    given: usize,
    check: u32,
    total: u32,
    /// The output ends with a complete flush.
    flushed: bool,
    finished: bool,
}
impl Deflate {
    fn new(wrap: Wrap, level: i32) -> Self {
        Self {
            wrap,
            level: if (0..=9).contains(&level) {
                level as u32
            } else {
                6
            },
            begun: false,
            input: Vec::new(),
            output: Vec::new(),
            given: 0,
            check: if wrap == Wrap::Gzip { 0 } else { 1 },
            total: 0,
            flushed: false,
            finished: false,
        }
    }
    fn pending(&self) -> usize {
        self.output.len() - self.given
    }
    fn begin(&mut self) {
        if std::mem::replace(&mut self.begun, true) {
            return;
        }
        match self.wrap {
            Wrap::Gzip => self.output.extend([0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff]),
            Wrap::Zlib => self.output.extend([0x78, 0x9c]),
            _ => {}
        }
    }
    /// Compresses what is waiting.
    fn part(&mut self, last: bool) -> Result<(), String> {
        self.begin();
        let mut coder = Compress::new(Compression::new(self.level), false);
        let flush = if last {
            FlushCompress::Finish
        } else {
            FlushCompress::Sync
        };
        loop {
            self.output.reserve(self.input.len() / 2 + 1024);
            let at = coder.total_in() as usize;
            let before = coder.total_out();
            let status = coder
                .compress_vec(&self.input[at..], &mut self.output, flush)
                .map_err(|e| e.to_string())?;
            let all = coder.total_in() as usize == self.input.len();
            let room = self.output.len() < self.output.capacity();
            if status == Status::StreamEnd || (!last && all && room) {
                break;
            }
            if status == Status::BufError && before == coder.total_out() && room {
                return Err("compression does not advance".into());
            }
        }
        self.input.clear();
        self.flushed = true;
        if last {
            self.finished = true;
            match self.wrap {
                Wrap::Gzip => {
                    self.output.extend(self.check.to_le_bytes());
                    self.output.extend(self.total.to_le_bytes());
                }
                Wrap::Zlib => self.output.extend(self.check.to_be_bytes()),
                _ => {}
            }
        }
        Ok(())
    }
    fn accept(&mut self, data: &[u8]) {
        self.check = self.wrap.check(self.check, data);
        self.total = self.total.wrapping_add(data.len() as u32);
        self.input.extend(data);
        self.flushed = false;
    }
}

impl Process {
    pub(super) fn zlib_call(
        &mut self,
        name: &str,
        args: [u32; 8],
    ) -> Result<Option<Outcome>, String> {
        let [a, b, c, d, e, f, g, h] = args;
        let status = match name {
            "inflateInit_" => self.open(a, 15, b, c, None),
            "inflateInit2_" => self.open(a, b as i32, c, d, None),
            "deflateInit_" => self.open(a, 15, c, d, Some(b as i32)),
            // Stream, level, method, window bits, memory level, strategy, version, size
            "deflateInit2_" => {
                let _ = (e, f);
                if c == 8 {
                    self.open(a, d as i32, g, h, Some(b as i32))
                } else {
                    STREAM_ERROR
                }
            }
            "inflate" => return self.inflate(a, b).map(value),
            "deflate" => return self.deflate(a, b).map(value),
            "inflateEnd" | "deflateEnd" => {
                self.mem.set(a + 0x1c, 0);
                match self.system.streams.remove(&a) {
                    None => STREAM_ERROR,
                    // Output that was not taken is lost.
                    Some(Stream::Deflate(s)) if !s.finished && s.begun => DATA_ERROR,
                    Some(_) => OK,
                }
            }
            "inflateReset" | "inflateReset2" | "deflateReset" => {
                let stream = match self.system.streams.get(&a) {
                    Some(Stream::Inflate(s)) if name == "inflateReset2" => {
                        let _ = s;
                        match Wrap::new(b as i32, true) {
                            Some(wrap) => Stream::Inflate(Inflate::new(wrap).into()),
                            None => return Ok(value(STREAM_ERROR)),
                        }
                    }
                    Some(Stream::Inflate(s)) => Stream::Inflate(Inflate::new(s.start).into()),
                    Some(Stream::Deflate(s)) => {
                        Stream::Deflate(Deflate::new(s.wrap, s.level as i32).into())
                    }
                    None => return Ok(value(STREAM_ERROR)),
                };
                self.system.streams.insert(a, stream);
                self.clear_totals(a);
                OK
            }
            "inflateSetDictionary" => {
                let data = self.mem.view(b, c as usize)?;
                match self.system.streams.get_mut(&a) {
                    Some(Stream::Inflate(s)) => {
                        if s.stage == Stage::NeedDictionary {
                            if adler32(1, data) != s.check {
                                return Ok(value(DATA_ERROR));
                            }
                            s.check = 1;
                            s.stage = Stage::Block;
                        } else if s.wrap != Wrap::Raw {
                            return Ok(value(STREAM_ERROR));
                        }
                        s.window = data[data.len().saturating_sub(WINDOW)..].to_vec();
                        OK
                    }
                    _ => STREAM_ERROR,
                }
            }
            "deflateBound" => return Ok(Some(Outcome::Value(bound(b)))),
            "compressBound" => return Ok(Some(Outcome::Value(bound(a)))),
            "compress" | "compress2" => {
                let level = if name == "compress2" { e as i32 } else { -1 };
                let mut s = Deflate::new(Wrap::Zlib, level);
                s.accept(self.mem.view(c, d as usize)?);
                s.part(true)?;
                let room = self.mem.word(b) as usize;
                if s.output.len() > room {
                    BUF_ERROR
                } else {
                    self.mem.put(a, &s.output)?;
                    self.mem.set(b, s.output.len() as u32);
                    OK
                }
            }
            "uncompress" => {
                let input = self.mem.view(c, d as usize)?.to_vec();
                let room = self.mem.word(b) as usize;
                let mut s = Inflate::new(Wrap::Zlib);
                let out = if room == 0 {
                    &mut [][..]
                } else {
                    self.mem.view_mut(a, room)?
                };
                let (read, written) = s.decode(&input, out);
                self.mem.set(b, written as u32);
                match s.stage {
                    Stage::Done => OK,
                    Stage::Bad | Stage::NeedDictionary => DATA_ERROR,
                    _ if read == input.len() && written < room => DATA_ERROR,
                    _ => BUF_ERROR,
                }
            }
            _ => return Ok(None),
        };
        Ok(value(status))
    }
    fn clear_totals(&mut self, p: u32) {
        for offset in [8, 0x14, 0x18] {
            self.mem.set(p + offset, 0);
        }
        self.mem.set(p + 0x30, 1);
    }
    fn open(&mut self, p: u32, bits: i32, version: u32, size: u32, level: Option<i32>) -> i32 {
        if !Memory::range(p, 0x38) {
            return STREAM_ERROR;
        }
        if size != 0x38 || self.mem.view(version, 1).is_ok_and(|v| v[0] != b'1') {
            return VERSION_ERROR;
        }
        let Some(wrap) = Wrap::new(bits, level.is_none()) else {
            return STREAM_ERROR;
        };
        let stream = match level {
            Some(level) => Stream::Deflate(Deflate::new(wrap, level).into()),
            None => Stream::Inflate(Inflate::new(wrap).into()),
        };
        self.system.streams.insert(p, stream);
        self.clear_totals(p);
        // Any value but 0 shows that the stream is open.
        self.mem.set(p + 0x1c, p);
        OK
    }
    /// Input and output of a stream: address and size of both.
    fn buffers(&mut self, p: u32) -> Option<[u32; 4]> {
        if !Memory::range(p, 0x38) {
            return None;
        }
        let list = [0, 4, 0xc, 0x10].map(|o| self.mem.word(p + o));
        let ok = |p, n| n == 0 || Memory::range(p, n as usize);
        (ok(list[0], list[1]) && ok(list[2], list[3])).then_some(list)
    }
    fn store_buffers(&mut self, p: u32, new: [u32; 4], old: [u32; 4], check: u32) {
        let m = &mut self.mem;
        for (offset, v) in [0, 4, 0xc, 0x10].into_iter().zip(new) {
            m.set(p + offset, v);
        }
        for (offset, used) in [(8, old[1] - new[1]), (0x14, old[3] - new[3])] {
            let total = m.word(p + offset);
            m.set(p + offset, total.wrapping_add(used));
        }
        m.set(p + 0x30, check);
    }
    fn inflate(&mut self, p: u32, flush: u32) -> Result<i32, String> {
        let Some(old @ [mut from, mut left, mut to, mut room]) = self.buffers(p) else {
            return Ok(STREAM_ERROR);
        };
        let Some(Stream::Inflate(s)) = self.system.streams.get_mut(&p) else {
            return Ok(STREAM_ERROR);
        };
        loop {
            // Input and output share one memory, so the input is copied in parts.
            let input = if left == 0 {
                Vec::new()
            } else {
                self.mem.view(from, left.min(64 << 10) as usize)?.to_vec()
            };
            let out = if room == 0 {
                &mut [][..]
            } else {
                self.mem.view_mut(to, room as usize)?
            };
            let (read, written) = s.decode(&input, out);
            from += read as u32;
            left -= read as u32;
            to += written as u32;
            room -= written as u32;
            let stopped = matches!(s.stage, Stage::Done | Stage::Bad | Stage::NeedDictionary);
            if stopped || (read == 0 && written == 0) || left == 0 {
                break;
            }
        }
        let (check, stage) = (s.check, s.stage);
        self.store_buffers(p, [from, left, to, room], old, check);
        if stage == Stage::Bad {
            self.mem.set(p + 0x18, text_at(1));
        }
        let idle = left == old[1] && room == old[3];
        Ok(match stage {
            Stage::Done => STREAM_END,
            Stage::Bad => DATA_ERROR,
            Stage::NeedDictionary => NEED_DICT,
            _ if idle || flush == FINISH => BUF_ERROR,
            _ => OK,
        })
    }
    fn deflate(&mut self, p: u32, flush: u32) -> Result<i32, String> {
        let Some(old @ [mut from, mut left, mut to, mut room]) = self.buffers(p) else {
            return Ok(STREAM_ERROR);
        };
        let Some(Stream::Deflate(s)) = self.system.streams.get_mut(&p) else {
            return Ok(STREAM_ERROR);
        };
        if flush > BLOCK || (s.finished && (left > 0 || flush != FINISH)) {
            return Ok(STREAM_ERROR);
        }
        loop {
            let count = s.pending().min(room as usize);
            if count > 0 {
                self.mem.put(to, &s.output[s.given..s.given + count])?;
                s.given += count;
                to += count as u32;
                room -= count as u32;
            }
            if s.pending() > 0 {
                break;
            }
            s.output.clear();
            s.given = 0;
            if s.finished {
                break;
            }
            if left > 0 {
                let count = (left as usize).min(PART - s.input.len());
                s.accept(self.mem.view(from, count)?);
                from += count as u32;
                left -= count as u32;
                if left == 0 && flush == FINISH {
                    s.part(true)?;
                } else if s.input.len() == PART {
                    s.part(false)?;
                }
            } else if flush == FINISH {
                s.part(true)?;
            } else if flush != NO_FLUSH && !s.flushed {
                s.part(false)?;
            } else {
                break;
            }
        }
        let (check, end) = (s.check, s.finished && s.pending() == 0);
        self.store_buffers(p, [from, left, to, room], old, check);
        Ok(if end {
            STREAM_END
        } else if left == old[1] && room == old[3] {
            BUF_ERROR
        } else {
            OK
        })
    }
}
fn value(status: i32) -> Option<Outcome> {
    Some(Outcome::Value(status as u32))
}
/// Largest size of compressed data with any wrapping.
fn bound(len: u32) -> u32 {
    len.saturating_add(len >> 8).saturating_add(64)
}
