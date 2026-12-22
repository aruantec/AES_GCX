//! AES-128 for the Wii partition format, from FIPS-197.
//!
//! https://csrc.nist.gov/pubs/fips/197/final
//!
//! Only decryption is used by the emulator. Block encryption and CBC
//! encryption build the synthetic test images.

// GF(2^8) multiplication modulo x^8 + x^4 + x^3 + x + 1.
const fn multiply(mut a: u8, mut b: u8) -> u8 {
    let mut product = 0u8;
    let mut i = 0;
    while i < 8 {
        if b & 1 != 0 {
            product ^= a;
        }
        let high = a & 0x80;
        a <<= 1;
        if high != 0 {
            a ^= 0x1b;
        }
        b >>= 1;
        i += 1;
    }
    product
}

// Multiplicative inverse with 0 mapped to 0, as a^254.
const fn inverse(a: u8) -> u8 {
    let (mut result, mut base, mut exponent) = (1u8, a, 254u32);
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = multiply(result, base);
        }
        base = multiply(base, base);
        exponent >>= 1;
    }
    result
}

// SubBytes: the inverse followed by the FIPS-197 affine transform.
const fn substitution() -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let b = inverse(i as u8);
        table[i] =
            b ^ b.rotate_left(1) ^ b.rotate_left(2) ^ b.rotate_left(3) ^ b.rotate_left(4) ^ 0x63;
        i += 1;
    }
    table
}

const fn inverse_substitution() -> [u8; 256] {
    let forward = substitution();
    let mut table = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        table[forward[i] as usize] = i as u8;
        i += 1;
    }
    table
}

const SBOX: [u8; 256] = substitution();
const INV_SBOX: [u8; 256] = inverse_substitution();
const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

#[inline]
fn xtime(a: u8) -> u8 {
    (a << 1) ^ ((a >> 7) * 0x1b)
}

// The state is the 16 block bytes in column-major order: index r + 4 * c.
fn substitute(state: &mut [u8; 16], table: &[u8; 256]) {
    for byte in state.iter_mut() {
        *byte = table[*byte as usize];
    }
}

#[cfg(test)]
fn shift_rows(state: &mut [u8; 16]) {
    let old = *state;
    for row in 0..4 {
        for column in 0..4 {
            state[row + 4 * column] = old[row + 4 * ((column + row) % 4)];
        }
    }
}

fn inverse_shift_rows(state: &mut [u8; 16]) {
    let old = *state;
    for row in 0..4 {
        for column in 0..4 {
            state[row + 4 * column] = old[row + 4 * ((column + 4 - row) % 4)];
        }
    }
}

#[cfg(test)]
fn mix_columns(state: &mut [u8; 16]) {
    for column in state.chunks_exact_mut(4) {
        let [a, b, c, d] = [column[0], column[1], column[2], column[3]];
        let total = a ^ b ^ c ^ d;
        column[0] = a ^ total ^ xtime(a ^ b);
        column[1] = b ^ total ^ xtime(b ^ c);
        column[2] = c ^ total ^ xtime(c ^ d);
        column[3] = d ^ total ^ xtime(d ^ a);
    }
}

fn inverse_mix_columns(state: &mut [u8; 16]) {
    for column in state.chunks_exact_mut(4) {
        let [a, b, c, d] = [column[0], column[1], column[2], column[3]];
        let doubles = [a, b, c, d].map(|x| [x, xtime(x), xtime(xtime(x)), xtime(xtime(xtime(x)))]);
        let [
            [a, a2, a4, a8],
            [b, b2, b4, b8],
            [c, c2, c4, c8],
            [d, d2, d4, d8],
        ] = doubles;
        column[0] = (a8 ^ a4 ^ a2) ^ (b8 ^ b2 ^ b) ^ (c8 ^ c4 ^ c) ^ (d8 ^ d);
        column[1] = (a8 ^ a) ^ (b8 ^ b4 ^ b2) ^ (c8 ^ c2 ^ c) ^ (d8 ^ d4 ^ d);
        column[2] = (a8 ^ a4 ^ a) ^ (b8 ^ b) ^ (c8 ^ c4 ^ c2) ^ (d8 ^ d2 ^ d);
        column[3] = (a8 ^ a2 ^ a) ^ (b8 ^ b4 ^ b) ^ (c8 ^ c) ^ (d8 ^ d4 ^ d2);
    }
}

pub(super) struct Aes128 {
    rounds: [[u8; 16]; 11],
}

impl Aes128 {
    pub(super) fn new(key: &[u8; 16]) -> Self {
        let mut words = [[0u8; 4]; 44];
        for (i, word) in words[..4].iter_mut().enumerate() {
            word.copy_from_slice(&key[4 * i..4 * i + 4]);
        }
        for i in 4..44 {
            let temp = if i % 4 == 0 {
                let last = words[i - 1];
                // RotWord, SubWord and the round constant.
                [
                    SBOX[last[1] as usize] ^ RCON[i / 4 - 1],
                    SBOX[last[2] as usize],
                    SBOX[last[3] as usize],
                    SBOX[last[0] as usize],
                ]
            } else {
                words[i - 1]
            };
            let previous = words[i - 4];
            words[i] = std::array::from_fn(|b| previous[b] ^ temp[b]);
        }
        let mut rounds = [[0u8; 16]; 11];
        for (round, chunk) in rounds.iter_mut().enumerate() {
            for (word, value) in chunk
                .chunks_exact_mut(4)
                .zip(&words[4 * round..4 * round + 4])
            {
                word.copy_from_slice(value);
            }
        }
        Self { rounds }
    }

    fn add_round_key(state: &mut [u8; 16], key: &[u8; 16]) {
        for (byte, k) in state.iter_mut().zip(key) {
            *byte ^= *k;
        }
    }

    pub(super) fn decrypt_block(&self, block: &mut [u8; 16]) {
        Self::add_round_key(block, &self.rounds[10]);
        for round in (1..10).rev() {
            inverse_shift_rows(block);
            substitute(block, &INV_SBOX);
            Self::add_round_key(block, &self.rounds[round]);
            inverse_mix_columns(block);
        }
        inverse_shift_rows(block);
        substitute(block, &INV_SBOX);
        Self::add_round_key(block, &self.rounds[0]);
    }

    #[cfg(test)]
    pub(super) fn encrypt_block(&self, block: &mut [u8; 16]) {
        Self::add_round_key(block, &self.rounds[0]);
        for round in 1..10 {
            substitute(block, &SBOX);
            shift_rows(block);
            mix_columns(block);
            Self::add_round_key(block, &self.rounds[round]);
        }
        substitute(block, &SBOX);
        shift_rows(block);
        Self::add_round_key(block, &self.rounds[10]);
    }
}

/// In-place CBC decryption. The data length must be a multiple of 16.
pub(super) fn cbc_decrypt(key: &Aes128, iv: &[u8; 16], data: &mut [u8]) {
    debug_assert!(data.len().is_multiple_of(16));
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("aes") {
        // SAFETY: the processor has the AES instructions.
        unsafe { native::cbc_decrypt(&key.rounds, iv, data) };
        return;
    }
    cbc_decrypt_reference(key, iv, data)
}

/// The processor's AES instructions compute the equivalent inverse cipher of
/// FIPS-197 section 5.3.5, whose inner round keys go through InvMixColumns.
#[cfg(target_arch = "x86_64")]
mod native {
    use std::arch::x86_64::*;

    #[target_feature(enable = "aes")]
    pub(super) fn cbc_decrypt(rounds: &[[u8; 16]; 11], iv: &[u8; 16], data: &mut [u8]) {
        // SAFETY: unaligned loads and stores of whole 16-byte arrays.
        let load = |b: &[u8; 16]| unsafe { _mm_loadu_si128(b.as_ptr().cast()) };
        let mut keys = rounds.each_ref().map(load);
        for key in &mut keys[1..10] {
            *key = _mm_aesimc_si128(*key);
        }
        let mut previous = load(iv);
        // Every block only needs the ciphertext before it, so eight of them
        // fill the pipeline of the AES unit.
        for chunk in data.as_chunks_mut::<16>().0.chunks_mut(8) {
            let mut cipher = [_mm_setzero_si128(); 8];
            for (c, block) in cipher.iter_mut().zip(chunk.iter()) {
                *c = load(block);
            }
            let mut state = cipher.map(|c| _mm_xor_si128(c, keys[10]));
            for key in keys[1..10].iter().rev() {
                for s in &mut state {
                    *s = _mm_aesdec_si128(*s, *key);
                }
            }
            for ((block, s), c) in chunk.iter_mut().zip(state).zip(cipher) {
                let plain = _mm_xor_si128(_mm_aesdeclast_si128(s, keys[0]), previous);
                // SAFETY: as above.
                unsafe { _mm_storeu_si128(block.as_mut_ptr().cast(), plain) };
                previous = c;
            }
        }
    }
}

fn cbc_decrypt_reference(key: &Aes128, iv: &[u8; 16], data: &mut [u8]) {
    let mut previous = *iv;
    for block in data.chunks_exact_mut(16) {
        let block: &mut [u8; 16] = block.try_into().unwrap();
        let ciphertext = *block;
        key.decrypt_block(block);
        for (byte, chaining) in block.iter_mut().zip(previous) {
            *byte ^= chaining;
        }
        previous = ciphertext;
    }
}

/// In-place CBC encryption, used to build the synthetic encrypted test images.
#[cfg(test)]
pub(super) fn cbc_encrypt(key: &Aes128, iv: &[u8; 16], data: &mut [u8]) {
    debug_assert!(data.len().is_multiple_of(16));
    let mut previous = *iv;
    for block in data.chunks_exact_mut(16) {
        let block: &mut [u8; 16] = block.try_into().unwrap();
        for (byte, chaining) in block.iter_mut().zip(previous) {
            *byte ^= chaining;
        }
        key.encrypt_block(block);
        previous = *block;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(text: &str) -> Vec<u8> {
        (0..text.len() / 2)
            .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    fn block(text: &str) -> [u8; 16] {
        hex(text).try_into().unwrap()
    }

    #[test]
    fn fips_197_appendix_b() {
        let aes = Aes128::new(&block("2b7e151628aed2a6abf7158809cf4f3c"));
        let mut state = block("3243f6a8885a308d313198a2e0370734");
        aes.encrypt_block(&mut state);
        assert_eq!(state, block("3925841d02dc09fbdc118597196a0b32"));
        aes.decrypt_block(&mut state);
        assert_eq!(state, block("3243f6a8885a308d313198a2e0370734"));
    }

    #[test]
    fn fips_197_appendix_c1() {
        let aes = Aes128::new(&block("000102030405060708090a0b0c0d0e0f"));
        let mut state = block("00112233445566778899aabbccddeeff");
        aes.encrypt_block(&mut state);
        assert_eq!(state, block("69c4e0d86a7b0430d8cdb78070b4c55a"));
        aes.decrypt_block(&mut state);
        assert_eq!(state, block("00112233445566778899aabbccddeeff"));
    }

    #[test]
    fn accelerated_cbc_matches_the_reference() {
        let aes = Aes128::new(&block("2b7e151628aed2a6abf7158809cf4f3c"));
        let iv = block("0f0e0d0c0b0a09080706050403020100");
        // Whole groups of eight blocks and every remainder.
        for blocks in 0..=25 {
            let mut fast: Vec<u8> = (0..blocks * 16)
                .map(|i| (i as u8).wrapping_mul(113) ^ (i >> 8) as u8)
                .collect();
            let mut slow = fast.clone();
            cbc_decrypt(&aes, &iv, &mut fast);
            cbc_decrypt_reference(&aes, &iv, &mut slow);
            assert_eq!(fast, slow, "{blocks} blocks");
        }
    }

    #[test]
    fn cbc_round_trip_chains_blocks() {
        let aes = Aes128::new(&block("000102030405060708090a0b0c0d0e0f"));
        let iv = block("0f0e0d0c0b0a09080706050403020100");
        let plain: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(37) ^ 0x5a).collect();
        let mut data = plain.clone();
        cbc_encrypt(&aes, &iv, &mut data);
        assert_ne!(data, plain);
        // The first block is the plaintext block XORed with the IV, encrypted.
        let mut single: [u8; 16] = plain[..16].try_into().unwrap();
        for (byte, chaining) in single.iter_mut().zip(iv) {
            *byte ^= chaining;
        }
        aes.encrypt_block(&mut single);
        assert_eq!(&data[..16], &single[..]);
        cbc_decrypt(&aes, &iv, &mut data);
        assert_eq!(data, plain);
    }
}
