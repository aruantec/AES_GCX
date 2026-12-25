//! Original Latin bitmap face for the EXI character-data window.
//! Only the font packet is generated. There is no boot code.
use std::sync::OnceLock;
const BASE: usize = 0x1fcf00;
const SIZE: usize = 0x3000;
const START: usize = 0x110;
const WIDTH: usize = 512;
pub(crate) fn read(offset: usize, dst: &mut [u8]) {
    static LATIN: OnceLock<Vec<u8>> = OnceLock::new();
    let first = offset.max(BASE);
    let last = (offset + dst.len()).min(BASE + SIZE);
    if first < last {
        let packed = LATIN.get_or_init(|| encode(&atlas()));
        dst[first - offset..last - offset].copy_from_slice(&packed[first - BASE..last - BASE])
    }
}
// Five columns by seven rows. The low five bits of each row are ink.
pub(crate) fn glyph(c: u8) -> [u8; 7] {
    match c {
        b'A' => [14, 17, 17, 31, 17, 17, 17],
        b'B' => [30, 17, 17, 30, 17, 17, 30],
        b'C' => [15, 16, 16, 16, 16, 16, 15],
        b'D' => [28, 18, 17, 17, 17, 18, 28],
        b'E' => [31, 16, 16, 30, 16, 16, 31],
        b'F' => [31, 16, 16, 30, 16, 16, 16],
        b'G' => [14, 17, 16, 23, 17, 17, 14],
        b'H' => [17, 17, 17, 31, 17, 17, 17],
        b'I' => [14, 4, 4, 4, 4, 4, 14],
        b'J' => [7, 2, 2, 2, 2, 18, 12],
        b'K' => [17, 18, 20, 24, 20, 18, 17],
        b'L' => [16, 16, 16, 16, 16, 16, 31],
        b'M' => [17, 27, 21, 21, 17, 17, 17],
        b'N' => [17, 25, 25, 21, 19, 19, 17],
        b'O' => [14, 17, 17, 17, 17, 17, 14],
        b'P' => [30, 17, 17, 30, 16, 16, 16],
        b'Q' => [14, 17, 17, 17, 21, 18, 13],
        b'R' => [30, 17, 17, 30, 20, 18, 17],
        b'S' => [15, 16, 16, 14, 1, 1, 30],
        b'T' => [31, 4, 4, 4, 4, 4, 4],
        b'U' => [17, 17, 17, 17, 17, 17, 14],
        b'V' => [17, 17, 17, 17, 17, 10, 4],
        b'W' => [17, 17, 17, 21, 21, 21, 10],
        b'X' => [17, 17, 10, 4, 10, 17, 17],
        b'Y' => [17, 17, 10, 4, 4, 4, 4],
        b'Z' => [31, 1, 2, 4, 8, 16, 31],
        b'a' => [0, 0, 14, 1, 15, 17, 15],
        b'b' => [16, 16, 30, 17, 17, 17, 30],
        b'c' => [0, 0, 15, 16, 16, 16, 15],
        b'd' => [1, 1, 15, 17, 17, 17, 15],
        b'e' => [0, 0, 14, 17, 31, 16, 14],
        b'f' => [6, 9, 8, 28, 8, 8, 8],
        b'g' => [0, 15, 17, 17, 15, 1, 14],
        b'h' => [16, 16, 30, 17, 17, 17, 17],
        b'i' => [4, 0, 12, 4, 4, 4, 14],
        b'j' => [2, 0, 6, 2, 2, 18, 12],
        b'k' => [16, 16, 18, 20, 24, 20, 18],
        b'l' => [12, 4, 4, 4, 4, 4, 14],
        b'm' => [0, 0, 26, 21, 21, 21, 21],
        b'n' => [0, 0, 30, 17, 17, 17, 17],
        b'o' => [0, 0, 14, 17, 17, 17, 14],
        b'p' => [0, 30, 17, 17, 30, 16, 16],
        b'q' => [0, 15, 17, 17, 15, 1, 1],
        b'r' => [0, 0, 22, 25, 16, 16, 16],
        b's' => [0, 0, 15, 16, 14, 1, 30],
        b't' => [8, 8, 30, 8, 8, 9, 6],
        b'u' => [0, 0, 17, 17, 17, 19, 13],
        b'v' => [0, 0, 17, 17, 17, 10, 4],
        b'w' => [0, 0, 17, 17, 21, 21, 10],
        b'x' => [0, 0, 17, 10, 4, 10, 17],
        b'y' => [0, 17, 17, 17, 15, 1, 14],
        b'z' => [0, 0, 31, 2, 4, 8, 31],
        b'0' => [14, 17, 19, 21, 25, 17, 14],
        b'1' => [4, 12, 4, 4, 4, 4, 14],
        b'2' => [14, 17, 1, 2, 4, 8, 31],
        b'3' => [30, 1, 1, 14, 1, 1, 30],
        b'4' => [2, 6, 10, 18, 31, 2, 2],
        b'5' => [31, 16, 16, 30, 1, 1, 30],
        b'6' => [14, 16, 16, 30, 17, 17, 14],
        b'7' => [31, 1, 2, 4, 8, 8, 8],
        b'8' => [14, 17, 17, 14, 17, 17, 14],
        b'9' => [14, 17, 17, 15, 1, 1, 14],
        b' ' | 160 => [0; 7],
        b'!' => [4, 4, 4, 4, 4, 0, 4],
        b'?' => [14, 17, 1, 2, 4, 0, 4],
        b'.' => [0, 0, 0, 0, 0, 6, 6],
        b',' => [0, 0, 0, 0, 6, 6, 4],
        b':' => [0, 6, 6, 0, 6, 6, 0],
        b';' => [0, 6, 6, 0, 6, 6, 4],
        b'-' | 150 | 151 => [0, 0, 0, 31, 0, 0, 0],
        b'_' => [0, 0, 0, 0, 0, 0, 31],
        b'/' => [1, 1, 2, 4, 8, 16, 16],
        92 => [16, 16, 8, 4, 2, 1, 1],
        39 | 145 | 146 => [4, 4, 8, 0, 0, 0, 0],
        34 | 147 | 148 => [10, 10, 10, 0, 0, 0, 0],
        b'(' => [2, 4, 8, 8, 8, 4, 2],
        b')' => [8, 4, 2, 2, 2, 4, 8],
        b'[' => [14, 8, 8, 8, 8, 8, 14],
        b']' => [14, 2, 2, 2, 2, 2, 14],
        b'%' => [25, 25, 2, 4, 8, 19, 19],
        b'+' => [0, 4, 4, 31, 4, 4, 0],
        b'=' => [0, 0, 31, 0, 31, 0, 0],
        b'*' => [0, 17, 10, 31, 10, 17, 0],
        b'&' => [12, 18, 20, 8, 21, 18, 13],
        b'#' => [10, 10, 31, 10, 31, 10, 10],
        b'|' => [4; 7],
        b'<' => [1, 2, 4, 8, 4, 2, 1],
        b'>' => [16, 8, 4, 2, 4, 8, 16],
        b'$' => [4, 15, 20, 14, 5, 30, 4],
        192..=197 => glyph(b'A'),
        199 => glyph(b'C'),
        200..=203 => glyph(b'E'),
        204..=207 => glyph(b'I'),
        209 => glyph(b'N'),
        210..=214 => glyph(b'O'),
        217..=220 => glyph(b'U'),
        224..=229 => glyph(b'a'),
        231 => glyph(b'c'),
        232..=235 => glyph(b'e'),
        236..=239 => glyph(b'i'),
        241 => glyph(b'n'),
        242..=246 => glyph(b'o'),
        249..=252 => glyph(b'u'),
        _ => [31, 17, 17, 21, 17, 17, 31],
    }
}
fn atlas() -> Vec<u8> {
    let mut bytes = vec![0; START + 65536];
    let fields: [u16; 22] = [
        0,
        32,
        255,
        31,
        20,
        4,
        18,
        24,
        24,
        24,
        2,
        0,
        0,
        21,
        21,
        512,
        512,
        48,
        0,
        START as u16,
        2,
        0,
    ];
    for (p, v) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(fields) {
        p.copy_from_slice(&v.to_be_bytes())
    }
    bytes[44..48].copy_from_slice(&[0, 0x55, 0xaa, 255]);
    for c in 32u8..=255 {
        let n = (c - 32) as usize;
        bytes[48 + n] = if c == 32 { 10 } else { 18 };
        for (row, bits) in glyph(c).into_iter().enumerate() {
            for col in 0..5 {
                if bits & (16 >> col) == 0 {
                    continue;
                }
                for dy in 0..3 {
                    for dx in 0..3 {
                        let x = n % 21 * 24 + 1 + col * 3 + dx;
                        let y = n / 21 * 24 + 1 + row * 3 + dy;
                        let tile = (y / 8) * (WIDTH / 8) + x / 8;
                        bytes[START + tile * 16 + y % 8 * 2 + x % 8 / 4] |= 3 << (6 - 2 * (x % 4))
                    }
                }
            }
        }
    }
    bytes
}
// Yay0 stores flag words, distance/length pairs and literal bytes separately.
fn encode(raw: &[u8]) -> Vec<u8> {
    let (mut flags, mut links, mut literals) = (Vec::<u8>::new(), Vec::new(), Vec::new());
    let mut i = 0;
    let mut bit = 0;
    while i < raw.len() {
        if bit % 32 == 0 {
            flags.extend([0; 4])
        }
        let mut len = 2;
        let mut distance = 0;
        for d in 1..=4096.min(i) {
            if i + len >= raw.len() || raw[i + len] != raw[i + len - d] {
                continue;
            }
            let mut k = 0;
            while k < 273 && i + k < raw.len() && raw[i + k] == raw[i + k - d] {
                k += 1
            }
            if k > len {
                len = k;
                distance = d;
                if len == 273 {
                    break;
                }
            }
        }
        if distance == 0 {
            flags[bit / 8] |= 128 >> (bit % 8);
            literals.push(raw[i]);
            i += 1
        } else {
            let tag = if len < 18 {
                len - 2
            } else {
                literals.push((len - 18) as u8);
                0
            };
            links.extend((((tag << 12) | (distance - 1)) as u16).to_be_bytes());
            i += len
        }
        bit += 1;
    }
    let mut out = b"Yay0".to_vec();
    for x in [raw.len(), 16 + flags.len(), 16 + flags.len() + links.len()] {
        out.extend((x as u32).to_be_bytes())
    }
    out.extend(flags);
    out.extend(links);
    out.extend(literals);
    assert!(out.len() <= SIZE);
    out.resize(SIZE, 0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exi_window_round_trips_font_packet() {
        let mut dst = vec![0x33; SIZE + 8];
        read(BASE - 4, &mut dst);
        assert_eq!(dst[..4], [0x33; 4]);
        assert_eq!(dst[SIZE + 4..], [0x33; 4]);
        let data = &dst[4..SIZE + 4];
        assert_eq!(&data[..4], b"Yay0");
        let word = |i: usize| u32::from_be_bytes(data[i..i + 4].try_into().unwrap()) as usize;
        let (mut links, mut literals) = (word(8), word(12));
        let mut decoded = Vec::new();
        let mut bit = 0;
        while decoded.len() < word(4) {
            if data[16 + bit / 8] & (128 >> (bit % 8)) != 0 {
                decoded.push(data[literals]);
                literals += 1;
            } else {
                let tag = u16::from_be_bytes(data[links..links + 2].try_into().unwrap()) as usize;
                links += 2;
                let n = if tag >> 12 == 0 {
                    literals += 1;
                    data[literals - 1] as usize + 18
                } else {
                    (tag >> 12) + 2
                };
                for _ in 0..n {
                    decoded.push(decoded[decoded.len() - 1 - (tag & 4095)])
                }
            }
            bit += 1;
        }
        assert!(decoded == atlas());
        assert_eq!(decoded.len(), 0x10110);
        assert!(decoded[START..].iter().any(|b| *b != 0))
    }
}
