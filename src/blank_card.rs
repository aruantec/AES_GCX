//! Blank formatted GameCube memory card images.
//!
//! Layout from the public memory card description, YAGCD chapter 12
//! (https://hitmen.c02.at/files/yagcd/yagcd/chap12.html). 8 KiB blocks: block 0
//! header, blocks 1 and 2 directory and backup, blocks 3 and 4 block allocation
//! map and backup, file data from block 5. Each system block carries an
//! additive and an inverted additive checksum of big-endian 16-bit words.
//!
//! Assumptions: zero serial, format time, RTC bias, language, DTV status and
//! device id, matching a zero-serial device. Both directory and both allocation
//! map copies are identical with update counter 0. The last allocated block
//! starts at 4, the final system block. Unused system bytes and the data area
//! hold the erased value 0xFF, except the allocation map, which is zero.

const BLOCK: usize = 0x2000;
const SYSTEM_BLOCKS: usize = 5;
const HEADER_CHECKED: usize = 0x1FC;
const DIR_COUNTER: usize = 0x1FFA;
const DIR_CHECKSUM: usize = 0x1FFC;
const BAM_COUNTER: usize = 4;
const BAM_FREE: usize = 6;
const BAM_LAST: usize = 8;

/// Builds a formatted, empty card of `bytes` bytes. `japanese` selects the
/// Shift-JIS encoding flag instead of ANSI.
pub fn formatted_card(bytes: usize, japanese: bool) -> Result<Vec<u8>, String> {
    if !crate::card::valid_size(bytes) {
        return Err(format!("unsupported memory card size {bytes:#x}"));
    }
    let blocks = bytes / BLOCK;
    let mut card = vec![0xFF; bytes];

    let header = &mut card[..BLOCK];
    header[..0x26].fill(0);
    put16(header, 0x22, (bytes / 0x2_0000) as u16);
    put16(header, 0x24, u16::from(japanese));
    let (sum, inverse) = checksums(&header[..HEADER_CHECKED]);
    put16(header, HEADER_CHECKED, sum);
    put16(header, HEADER_CHECKED + 2, inverse);

    for copy in 1..=2 {
        let dir = &mut card[copy * BLOCK..(copy + 1) * BLOCK];
        put16(dir, DIR_COUNTER, 0);
        let (sum, inverse) = checksums(&dir[..DIR_CHECKSUM]);
        put16(dir, DIR_CHECKSUM, sum);
        put16(dir, DIR_CHECKSUM + 2, inverse);
    }

    for copy in 3..=4 {
        let bam = &mut card[copy * BLOCK..(copy + 1) * BLOCK];
        bam.fill(0);
        put16(bam, BAM_COUNTER, 0);
        put16(bam, BAM_FREE, (blocks - SYSTEM_BLOCKS) as u16);
        put16(bam, BAM_LAST, (SYSTEM_BLOCKS - 1) as u16);
        let (sum, inverse) = checksums(&bam[BAM_COUNTER..]);
        put16(bam, 0, sum);
        put16(bam, 2, inverse);
    }
    Ok(card)
}

fn put16(block: &mut [u8], at: usize, value: u16) {
    block[at..at + 2].copy_from_slice(&value.to_be_bytes());
}

/// Additive and inverted additive sums of big-endian words. A result of
/// 0xFFFF is stored as zero.
fn checksums(data: &[u8]) -> (u16, u16) {
    let (mut sum, mut inverse) = (0u16, 0u16);
    for word in data.chunks_exact(2) {
        let value = u16::from_be_bytes([word[0], word[1]]);
        sum = sum.wrapping_add(value);
        inverse = inverse.wrapping_add(!value);
    }
    let fold = |v: u16| if v == 0xFFFF { 0 } else { v };
    (fold(sum), fold(inverse))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZES: [usize; 6] = [
        0x8_0000, 0x10_0000, 0x20_0000, 0x40_0000, 0x80_0000, 0x100_0000,
    ];

    fn get16(data: &[u8], at: usize) -> u16 {
        u16::from_be_bytes([data[at], data[at + 1]])
    }

    /// Independent wide-sum recomputation of an additive / inverted pair.
    fn expected_pair(data: &[u8]) -> (u16, u16) {
        let (mut sum, mut inverse) = (0u32, 0u32);
        for word in data.chunks_exact(2) {
            let value = u32::from(get16(word, 0));
            sum += value;
            inverse += 0xFFFF - value;
        }
        let fold = |v: u32| match (v & 0xFFFF) as u16 {
            0xFFFF => 0,
            v => v,
        };
        (fold(sum), fold(inverse))
    }

    #[test]
    fn formats_every_valid_size() {
        for bytes in SIZES {
            for japanese in [false, true] {
                let card = formatted_card(bytes, japanese).unwrap();
                assert_eq!(card.len(), bytes);
                let blocks = bytes / BLOCK;

                let header = &card[..BLOCK];
                assert!(header[..0x22].iter().all(|&b| b == 0));
                assert_eq!(usize::from(get16(header, 0x22)), bytes * 8 / (1 << 20));
                assert_eq!(get16(header, 0x24), u16::from(japanese));
                assert!(header[0x26..0x1FC].iter().all(|&b| b == 0xFF));
                assert!(header[0x200..].iter().all(|&b| b == 0xFF));
                let stored = (get16(header, 0x1FC), get16(header, 0x1FE));
                assert_eq!(stored, expected_pair(&header[..0x1FC]), "header {bytes:#x}");

                let dir = &card[BLOCK..2 * BLOCK];
                assert_eq!(dir, &card[2 * BLOCK..3 * BLOCK]);
                assert!(dir[..127 * 0x40].iter().all(|&b| b == 0xFF));
                assert_eq!(get16(dir, 0x1FFA), 0);
                let stored = (get16(dir, 0x1FFC), get16(dir, 0x1FFE));
                assert_eq!(
                    stored,
                    expected_pair(&dir[..0x1FFC]),
                    "directory {bytes:#x}"
                );

                let bam = &card[3 * BLOCK..4 * BLOCK];
                assert_eq!(bam, &card[4 * BLOCK..5 * BLOCK]);
                assert_eq!(get16(bam, 4), 0);
                assert_eq!(usize::from(get16(bam, 6)), blocks - 5);
                assert_eq!(get16(bam, 8), 4);
                assert!(bam[0x0A..].iter().all(|&b| b == 0), "all data blocks free");
                let stored = (get16(bam, 0), get16(bam, 2));
                assert_eq!(
                    stored,
                    expected_pair(&bam[4..]),
                    "allocation map {bytes:#x}"
                );

                assert!(card[5 * BLOCK..].iter().all(|&b| b == 0xFF));
            }
        }
    }

    #[test]
    fn encoding_changes_only_its_word_and_header_checksums() {
        let ansi = formatted_card(0x20_0000, false).unwrap();
        let sjis = formatted_card(0x20_0000, true).unwrap();
        let differing: Vec<usize> = (0..ansi.len()).filter(|&i| ansi[i] != sjis[i]).collect();
        assert!(differing.contains(&0x25));
        assert!(
            differing
                .iter()
                .all(|&i| (0x24..0x26).contains(&i) || (0x1FC..0x200).contains(&i)),
            "{differing:x?}"
        );
    }

    #[test]
    fn rejects_unsupported_sizes() {
        for bytes in [0, 0x4_0000, 0x8_0001, 0x30_0000, 0x200_0000] {
            assert!(formatted_card(bytes, false).is_err(), "{bytes:#x}");
        }
    }

    #[test]
    fn checksum_folds_all_ones() {
        assert_eq!(checksums(&[0xFF, 0xFF]), (0, 0));
        assert_eq!(checksums(&[0, 1, 0, 2]), (3, 0xFFFB));
        assert_eq!(checksums(&[]), (0, 0));
    }
}
