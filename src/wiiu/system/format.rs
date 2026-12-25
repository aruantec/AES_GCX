//! Text formatting of the C library for printf-like calls.
//!
//! References: ISO C fprintf and the System V PowerPC ABI supplement: integers in r3 to
//! r10, doubles in f1 to f8, 64-bit integers in pairs that begin with an odd register,
//! the rest on the stack from r1 + 8. A `va_list` has the numbers of used registers in
//! two bytes, the address of the stack area and that of the saved registers.
use super::*;

/// Longest result.
const LIMIT: usize = 1 << 16;

/// Where the next argument comes from.
pub(super) struct Args {
    /// Values of r3 to r10 and f1 to f8.
    gpr: [u32; 8],
    fpr: [u64; 8],
    used: [usize; 2],
    stack: u32,
}
impl Args {
    /// `first` is the register of the first argument without a fixed type.
    pub fn registers(cpu: &Cpu, first: usize) -> Self {
        Self {
            gpr: cpu.gpr[3..11].try_into().unwrap(),
            fpr: std::array::from_fn(|i| cpu.fpr[i + 1][0]),
            used: [first - 3, 0],
            stack: cpu.gpr[1].wrapping_add(8),
        }
    }
    pub fn list(m: &mut Memory, p: u32) -> Result<Self, String> {
        let head = m.view(p, 12)?;
        let used = [head[0].min(8).into(), head[1].min(8).into()];
        let (stack, saved) = (m.word(p + 4), m.word(p + 8));
        let mut list = Self {
            gpr: [0; 8],
            fpr: [0; 8],
            used,
            stack,
        };
        if used != [8, 8] && Memory::range(saved, 96) {
            for i in 0..8 {
                list.gpr[i] = m.word(saved + i as u32 * 4);
                list.fpr[i] = m.long(saved + 32 + i as u32 * 8);
            }
        }
        Ok(list)
    }
    fn stacked(&mut self, m: &Memory, size: u32) -> u64 {
        self.stack = self.stack.wrapping_add(size - 1) & !(size - 1);
        let p = self.stack;
        self.stack = p.wrapping_add(size);
        m.view(p, size as usize)
            .map_or(0, |d| d.iter().fold(0, |v, b| v << 8 | u64::from(*b)))
    }
    fn word(&mut self, m: &Memory) -> u32 {
        let i = self.used[0];
        self.used[0] += 1;
        match self.gpr.get(i) {
            Some(v) => *v,
            None => self.stacked(m, 4) as u32,
        }
    }
    fn long(&mut self, m: &Memory) -> u64 {
        let i = self.used[0].next_multiple_of(2);
        self.used[0] = i + 2;
        match self.gpr.get(i..i + 2) {
            Some(v) => u64::from(v[0]) << 32 | u64::from(v[1]),
            None => self.stacked(m, 8),
        }
    }
    fn double(&mut self, m: &Memory) -> f64 {
        let i = self.used[1];
        self.used[1] += 1;
        f64::from_bits(match self.fpr.get(i) {
            Some(v) => *v,
            None => self.stacked(m, 8),
        })
    }
}

#[derive(Default)]
struct Spec {
    left: bool,
    plus: bool,
    space: bool,
    alternate: bool,
    zero: bool,
    width: usize,
    precision: Option<usize>,
}
impl Spec {
    /// Pads a number with its sign or prefix in front.
    fn number(&self, out: &mut Vec<u8>, prefix: &str, digits: &str, zeros: bool) {
        let len = prefix.len() + digits.len();
        let fill = self.width.saturating_sub(len);
        let zeros = zeros && self.zero && !self.left;
        if !self.left && !zeros {
            out.resize(out.len() + fill, b' ');
        }
        out.extend(prefix.bytes());
        if zeros {
            out.resize(out.len() + fill, b'0');
        }
        out.extend(digits.bytes());
        if self.left {
            out.resize(out.len() + fill, b' ');
        }
    }
    fn text(&self, out: &mut Vec<u8>, text: &[u8]) {
        let fill = self.width.saturating_sub(text.len());
        if !self.left {
            out.resize(out.len() + fill, b' ');
        }
        out.extend(text);
        if self.left {
            out.resize(out.len() + fill, b' ');
        }
    }
    fn sign(&self, negative: bool) -> &'static str {
        match (negative, self.plus, self.space) {
            (true, ..) => "-",
            (_, true, _) => "+",
            (.., true) => " ",
            _ => "",
        }
    }
}

/// Bytes up to a zero, at most `limit`.
fn text(m: &Memory, p: u32, limit: usize) -> Vec<u8> {
    let mut out = Vec::new();
    while out.len() < limit.min(LIMIT) {
        match m.view(p.wrapping_add(out.len() as u32), 1) {
            Ok([0]) | Err(_) => break,
            Ok(b) => out.push(b[0]),
        }
    }
    out
}
/// The same for 16-bit characters.
pub(super) fn wide_text(m: &Memory, p: u32, limit: usize) -> String {
    let mut out = Vec::new();
    while out.len() < limit.min(LIMIT) {
        match m.view(p.wrapping_add(out.len() as u32 * 2), 2) {
            Ok([0, 0]) | Err(_) => break,
            Ok(b) => out.push(u16::from_be_bytes([b[0], b[1]])),
        }
    }
    String::from_utf16_lossy(&out)
}

/// Mantissa with an exponent of at least two digits.
fn exponent(v: f64, precision: usize) -> String {
    let s = format!("{v:.precision$e}");
    let (mantissa, e) = s.split_once('e').unwrap_or((&s, "0"));
    let e: i32 = e.parse().unwrap_or(0);
    let sign = if e < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", e.unsigned_abs())
}
fn float(v: f64, conversion: u8, spec: &Spec) -> String {
    let precision = spec.precision.unwrap_or(6).min(500);
    let text = match conversion {
        b'f' => format!("{v:.precision$}"),
        b'e' => exponent(v, precision),
        _ => {
            let precision = precision.max(1);
            let e: i32 = format!("{v:.*e}", precision - 1)
                .split_once('e')
                .and_then(|(_, e)| e.parse().ok())
                .unwrap_or(0);
            let s = if e < -4 || e >= precision as i32 {
                exponent(v, precision - 1)
            } else {
                format!("{v:.*}", (precision as i32 - 1 - e) as usize)
            };
            if spec.alternate || !s.contains('.') {
                s
            } else {
                // No zeros at the end.
                let (number, e) = match s.find('e') {
                    Some(at) => s.split_at(at),
                    None => (s.as_str(), ""),
                };
                let number = number.trim_end_matches('0').trim_end_matches('.');
                format!("{number}{e}")
            }
        }
    };
    if spec.alternate && !text.contains('.') && v.is_finite() {
        match text.find('e') {
            Some(at) => format!("{}.{}", &text[..at], &text[at..]),
            None => text + ".",
        }
    } else {
        text
    }
}

pub(super) fn format(m: &Memory, p: u32, args: &mut Args) -> Vec<u8> {
    let source = text(m, p, LIMIT);
    let mut out = Vec::new();
    let mut chars = source.iter().copied().peekable();
    while let Some(c) = chars.next() {
        if out.len() >= LIMIT {
            break;
        }
        if c != b'%' {
            out.push(c);
            continue;
        }
        let mut spec = Spec::default();
        while let Some(c) = chars.peek() {
            match c {
                b'-' => spec.left = true,
                b'+' => spec.plus = true,
                b' ' => spec.space = true,
                b'#' => spec.alternate = true,
                b'0' => spec.zero = true,
                _ => break,
            }
            chars.next();
        }
        let number = |args: &mut Args, chars: &mut std::iter::Peekable<_>| -> i32 {
            if chars.next_if_eq(&b'*').is_some() {
                return args.word(m) as i32;
            }
            let mut n = 0i32;
            while let Some(d) = chars.next_if(u8::is_ascii_digit) {
                n = n.saturating_mul(10).saturating_add(i32::from(d - b'0'));
            }
            n
        };
        let width = number(args, &mut chars);
        spec.left |= width < 0;
        spec.width = (width.unsigned_abs() as usize).min(LIMIT);
        if chars.next_if_eq(&b'.').is_some() {
            let n = number(args, &mut chars);
            spec.precision = (n >= 0).then_some((n as usize).min(LIMIT));
        }
        // Lengths: only 64-bit integers differ from a register. Narrow types are cut.
        let mut size = 32;
        let mut wide = false;
        while let Some(c) = chars.next_if(|c| b"hlLqjzt".contains(c)) {
            match c {
                b'h' => size = if size == 16 { 8 } else { 16 },
                b'l' if wide => size = 64,
                b'l' => wide = true,
                b'q' | b'j' | b'L' => size = 64,
                _ => {}
            }
        }
        let Some(conversion) = chars.next() else {
            break;
        };
        match conversion {
            b'd' | b'i' | b'u' | b'x' | b'X' | b'o' => {
                let raw = if size == 64 {
                    args.long(m)
                } else {
                    args.word(m).into()
                };
                let signed = matches!(conversion, b'd' | b'i');
                let shift = 64 - size;
                let (negative, value) = if signed {
                    let v = (raw << shift) as i64 >> shift;
                    (v < 0, v.unsigned_abs())
                } else {
                    (false, raw << shift >> shift)
                };
                let mut digits = match conversion {
                    b'x' => format!("{value:x}"),
                    b'X' => format!("{value:X}"),
                    b'o' => format!("{value:o}"),
                    _ => value.to_string(),
                };
                if spec.precision == Some(0) && value == 0 {
                    digits.clear();
                }
                if let Some(n) = spec.precision
                    && digits.len() < n
                {
                    digits.insert_str(0, &"0".repeat(n - digits.len()));
                }
                let prefix = match conversion {
                    b'x' if spec.alternate && value != 0 => "0x",
                    b'X' if spec.alternate && value != 0 => "0X",
                    b'o' if spec.alternate && !digits.starts_with('0') => "0",
                    _ if signed => spec.sign(negative),
                    _ => "",
                };
                spec.number(&mut out, prefix, &digits, spec.precision.is_none());
            }
            b'p' => {
                let digits = format!("{:08x}", args.word(m));
                spec.number(&mut out, "", &digits, false);
            }
            b'c' => {
                let v = args.word(m);
                if wide {
                    let c = char::from_u32(v & 0xffff).unwrap_or('?');
                    spec.text(&mut out, c.to_string().as_bytes());
                } else {
                    spec.text(&mut out, &[v as u8]);
                }
            }
            b's' | b'S' => {
                let p = args.word(m);
                let limit = spec.precision.unwrap_or(LIMIT);
                let bytes = if p == 0 {
                    b"(null)".to_vec()
                } else if wide || conversion == b'S' {
                    wide_text(m, p, limit).into_bytes()
                } else {
                    text(m, p, limit)
                };
                spec.text(&mut out, &bytes);
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' => {
                let v = args.double(m);
                let mut digits = if v.is_nan() {
                    "nan".to_owned()
                } else if v.is_infinite() {
                    "inf".to_owned()
                } else {
                    float(v.abs(), conversion.to_ascii_lowercase(), &spec)
                };
                if conversion.is_ascii_uppercase() {
                    digits = digits.to_uppercase();
                }
                let sign = spec.sign(v.is_sign_negative() && !v.is_nan());
                spec.number(&mut out, sign, &digits, v.is_finite());
            }
            // The count goes to a pointer. Programs do not need it here.
            b'n' => {
                args.word(m);
            }
            b'%' => out.push(b'%'),
            other => out.extend([b'%', other]),
        }
    }
    out.truncate(LIMIT);
    out
}
