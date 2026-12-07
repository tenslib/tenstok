//! # The GPT-2 byte-level table
//!
//! Byte-level BPE tokenisers (GPT-2, Llama 3, Qwen) work on bytes, not characters, so that any text,
//! in any language, can be tokenised without an "unknown" token. But their vocabularies are stored as
//! text. To make every byte printable, GPT-2 maps each of the 256 byte values to one Unicode character:
//!
//! ```text
//!   bytes 0x21..=0x7E, 0xA1..=0xAC, 0xAE..=0xFF  ->  the character with the same number ('A' is 'A')
//!   the other 68 bytes (controls, space, ...)     ->  U+0100, U+0101, ... in byte order
//! ```
//!
//! So the space byte 0x20 becomes '\u{120}' (U+0120), which is why byte-level vocabularies are full of '\u{120}'.
//!
//! The table is GPT-2's `bytes_to_unicode`, which the byte-level pre-tokenizer and decoder of tokenizer.json use;
//! decoding a GGUF byte-level BPE vocabulary uses its inverse.

/// The character that stands for each byte value.
pub fn byte_to_char(byte: u8) -> char {
    BYTE_TO_CHAR.with(|table| table[usize::from(byte)])
}

/// The byte a table character stands for, or `None` for a character outside the table.
pub fn char_to_byte(c: char) -> Option<u8> {
    let code = u32::from(c);
    // Characters 0x21..=0xFF that are their own bytes.
    if is_printable_byte(code) {
        return Some(code as u8);
    }
    // U+0100 + n is the n-th byte (in byte order) that is not printable.
    let n = code.checked_sub(0x100)?;
    (0u32..256).filter(|&b| !is_printable_byte(b)).nth(n as usize).map(|b| b as u8)
}

/// Encodes UTF-8 text byte by byte into table characters.
pub fn encode(text: &str) -> String {
    text.bytes().map(byte_to_char).collect()
}

/// True for the byte values that map to the character with the same number.
fn is_printable_byte(b: u32) -> bool {
    (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b)
}

thread_local! {
    /// The table, built once per thread: 256 entries is too small to be worth sharing.
    static BYTE_TO_CHAR: [char; 256] = {
        let mut table = ['\0'; 256];
        let mut next = 0x100u32;
        for b in 0u32..256 {
            table[b as usize] = if is_printable_byte(b) {
                char::from_u32(b).expect("below 0x100")
            } else {
                let c = char::from_u32(next).expect("U+0100..U+0143 are characters");
                next += 1;
                c
            };
        }
        table
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_entries_and_round_trip() {
        assert_eq!(byte_to_char(b' '), 'Ġ');
        assert_eq!(byte_to_char(b'\n'), 'Ċ');
        assert_eq!(byte_to_char(b'A'), 'A');
        for b in 0..=255u8 {
            assert_eq!(char_to_byte(byte_to_char(b)), Some(b));
        }
        assert_eq!(char_to_byte('€'), None);
        assert_eq!(encode("é"), "Ã©");
    }
}
