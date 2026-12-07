//! # Splitting text into words before BPE
//!
//! Byte-level BPE is never run over a whole text at once. The text is first cut into "words", and BPE
//! then merges within each word only. Which cuts are made depends on the *pre type* of the vocabulary
//! (chosen by the GGUF key `tokenizer.ggml.pre`): each pre type has a list of patterns.
//!
//! ```text
//!   raw text fragment
//!        | pattern 1 cuts it into its matches and the gaps between them
//!        v
//!   pieces
//!        | pattern 2 cuts every piece the same way, and so on
//!        v
//!   words -- byte-encoded with the GPT-2 table (unless the pre type says not to) --> BPE
//! ```
//!
//! Nothing is removed: the words, joined, are the text. A pattern only ever sees one piece, so a
//! lookahead or `$` at the end of a piece behaves as at the end of the text.
//!
//! A pattern is answered in one of two ways:
//!
//! | file | answers |
//! |---|---|
//! | `custom.rs` | the patterns that have a hand-written function (Llama 3, Qwen, GPT-2, line feeds) |
//! | `stl.rs` | every other pattern, through a regex engine for the ECMAScript grammar of C++ `std::regex` |
//!
//! This file holds what the two share (the character classes) and [`Splitter`], which applies the
//! patterns of one pre type in order.
//!
//! The patterns come in one list for each pre type ([`crate::pre`]).
//!
//! ## Character classes
//!
//! - *letter*, *number*, *mark*: Unicode general category L*, N*, M*.
//! - *whitespace*: a fixed set of 25 code points: U+0009..U+000D, U+0020, U+0085, U+00A0, U+1680,
//!   U+2000..U+200A, U+2028, U+2029, U+202F, U+205F, U+3000.
//! - *lowercase*: UnicodeData's simple mapping, one code point to one.
//!
//! All three come from fixed tables (`src/generated/unicode.rs`, made from Unicode's own database), not from the
//! system or the Rust standard library. So the answer for a code point never changes with the machine, and a code
//! point assigned after the tables' Unicode version is unassigned here. The classes are those of Unicode 15.1.0.
//!
//! ## Not covered
//!
//! - Patterns outside the part of the ECMAScript grammar that `stl.rs` knows; see its header.

mod custom;
mod stl;

use crate::bytes;
use crate::generated::unicode::{CATEGORIES, LOWERCASE, WHITESPACE};
use crate::pre::PreType;

/// The classes of one position, or of a position past the end of the text (`any` false).
#[derive(Debug, Clone, Copy, Default)]
struct Flags {
    letter: bool,
    number: bool,
    mark: bool,
    whitespace: bool,
    /// False only past the end of the text: every real character has some category.
    any: bool,
}

/// A Unicode general category, as far as the regex path tells them apart: the first letter of its name, but for the
/// letters, which are three (llama.cpp's tables from a9d9b7e28652).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Category {
    /// N*: Nd, Nl, No.
    Number,
    /// Lu: an uppercase letter.
    Upper,
    /// Ll: a lowercase letter.
    Lower,
    /// Lt, Lm, Lo: any other letter.
    Letter,
    /// P*: Pc, Pd, Ps, Pe, Pi, Pf, Po.
    Punctuation,
    /// M*: Mn, Mc, Me.
    Mark,
    /// S*: Sm, Sc, Sk, So.
    Symbol,
    /// Z* and C*: separators, controls, unassigned codepoints.
    Other,
}

/// The class of one character in the Unicode tables.
fn category(c: char) -> Category {
    // The run that holds `c` is the last one starting at or before it. There always is one: the
    // first run starts at 0 (a test checks that).
    let after = CATEGORIES.partition_point(|&(start, _)| start <= u32::from(c));
    match CATEGORIES[after - 1].1 {
        b'N' => Category::Number,
        b'u' => Category::Upper,
        b'l' => Category::Lower,
        b'L' => Category::Letter,
        b'P' => Category::Punctuation,
        b'M' => Category::Mark,
        b'S' => Category::Symbol,
        // Z, C and U: separators, controls and code points llama.cpp has no entry for.
        _ => Category::Other,
    }
}

fn flags(c: char) -> Flags {
    let category = category(c);
    Flags {
        letter: matches!(category, Category::Upper | Category::Lower | Category::Letter),
        number: category == Category::Number,
        mark: category == Category::Mark,
        whitespace: is_llama_whitespace(c),
        any: true,
    }
}

/// Whether `c` is in the whitespace set (see the module header).
pub(crate) fn is_llama_whitespace(c: char) -> bool {
    WHITESPACE.binary_search(&u32::from(c)).is_ok()
}

/// The lowercase of one character, by UnicodeData's simple mapping. A character
/// with no entry is its own lowercase.
pub(crate) fn lower(c: char) -> char {
    match LOWERCASE.binary_search_by_key(&u32::from(c), |&(from, _)| from) {
        // Every entry of the table is a code point; a value that is not would be left as it is.
        Ok(i) => char::from_u32(LOWERCASE[i].1).unwrap_or(c),
        Err(_) => c,
    }
}

/// How one pattern of a pre type is answered.
#[derive(Debug, Clone)]
enum Cutter {
    /// `unicode_regex_split_custom_llama3`, `_qwen2`, `_qwen35` and `_k2_horizon`.
    Llama3Qwen2 { max_digits: usize, marks: bool, k2: bool },
    /// `unicode_regex_split_custom_kimi_k2`.
    KimiK2,
    /// `unicode_regex_split_custom_afmoe`.
    Afmoe,
    /// `unicode_regex_split_custom_gpt2`.
    Gpt2,
    /// `unicode_regex_split_custom_newlines`.
    Newlines,
    /// `unicode_regex_split_custom_raon`.
    Raon,
    /// Any other pattern, run by the regex engine of `stl.rs`.
    Stl(stl::Pattern),
}

impl Cutter {
    /// Chooses the cutter for one pattern: a hand-written splitter when its text is on the list, else the regex.
    fn new(pattern: &str) -> Result<Self, String> {
        // A pattern whose exact text is on a fixed list is not
        // given to a regex engine; a hand-written function runs.
        let Some(function) = crate::pre::custom_splitter(pattern) else {
            return stl::Pattern::compile(pattern).map(Cutter::Stl);
        };
        match function {
            "unicode_regex_split_custom_llama3" => Ok(Cutter::Llama3Qwen2 { max_digits: 3, marks: false, k2: false }),
            "unicode_regex_split_custom_qwen2" => Ok(Cutter::Llama3Qwen2 { max_digits: 1, marks: false, k2: false }),
            "unicode_regex_split_custom_qwen35" => Ok(Cutter::Llama3Qwen2 { max_digits: 1, marks: true, k2: false }),
            "unicode_regex_split_custom_k2_horizon" => {
                Ok(Cutter::Llama3Qwen2 { max_digits: 3, marks: false, k2: true })
            }
            "unicode_regex_split_custom_kimi_k2" => Ok(Cutter::KimiK2),
            "unicode_regex_split_custom_afmoe" => Ok(Cutter::Afmoe),
            "unicode_regex_split_custom_gpt2" => Ok(Cutter::Gpt2),
            "unicode_regex_split_custom_newlines" => Ok(Cutter::Newlines),
            "unicode_regex_split_custom_raon" => Ok(Cutter::Raon),
            // This arm catches a function a later pin adds to the list.
            // DECISION: refuse, and do not run the pattern as a regex instead. The functions are
            // not always the regex (two of the patterns are not regexes at all), so that
            // could split differently from llama.cpp without saying so.
            other => Err(format!("its words are split by llama.cpp's function {other}, which is not implemented here")),
        }
    }

    /// Cuts one piece into consecutive words that together are all of it.
    fn cut<'a>(&self, piece: &'a str) -> Result<Vec<&'a str>, String> {
        match self {
            Cutter::Llama3Qwen2 { max_digits, marks, k2 } => {
                Ok(custom::split_llama3_qwen2(piece, *max_digits, *marks, *k2))
            }
            Cutter::KimiK2 => Ok(custom::split_kimi_k2(piece)),
            Cutter::Afmoe => Ok(custom::split_afmoe(piece)),
            Cutter::Gpt2 => Ok(custom::split_gpt2(piece)),
            Cutter::Newlines => Ok(custom::split_newlines(piece)),
            Cutter::Raon => Ok(custom::split_raon(piece)),
            Cutter::Stl(pattern) => {
                // The regex path answers in codepoint lengths, as llama.cpp's does.
                let mut words = Vec::new();
                let mut rest = piece;
                for length in pattern.cut(piece)? {
                    // DECISION: a zero length (an empty match) is not kept as an empty
                    // word. llama.cpp keeps it, but an empty word gives no tokens and no
                    // later pattern can find anything in it, so the token ids are the same.
                    if length == 0 {
                        continue;
                    }
                    let end = rest.char_indices().nth(length).map_or(rest.len(), |(offset, _)| offset);
                    words.push(&rest[..end]);
                    rest = &rest[end..];
                }
                Ok(words)
            }
        }
    }
}

/// The word splitter of one pre type: its patterns, ready to run.
#[derive(Debug, Clone)]
pub struct Splitter {
    /// One per pattern, in the order of the table.
    cutters: Vec<Cutter>,
    byte_encode: bool,
}

impl Splitter {
    /// Prepares the patterns of `pre_type`.
    ///
    /// # Errors
    ///
    /// A sentence fragment that says why the pre type cannot be split here, for the caller to put
    /// after the name of the pre type: one of its patterns goes to a hand-written splitter that
    /// is not implemented here, mixes Unicode classes with non-ASCII characters (which the collapsed
    /// text of `stl.rs` cannot match), or uses a regex construct `stl.rs` does not know.
    pub fn new(pre_type: &PreType) -> std::result::Result<Self, String> {
        let cutters = pre_type.regex_exprs.iter().map(|pattern| Cutter::new(pattern)).collect::<Result<_, _>>()?;
        Ok(Self { cutters, byte_encode: pre_type.byte_encode })
    }

    /// Whether the words are byte-encoded with the GPT-2 table (`bytes.rs`). When false they stay raw
    /// UTF-8, and the vocabulary's byte tokens are spelled `<0xNN>`.
    pub fn byte_encode(&self) -> bool {
        self.byte_encode
    }

    /// Cuts `text` into words, in order, ready for the BPE merges: byte-encoded when
    /// [`byte_encode`](Self::byte_encode) is true, raw otherwise.
    ///
    /// # Errors
    ///
    /// A description of the failure when the regex engine gives up on a pattern (it bounds the work
    /// it does on one text). The hand-written splitters cannot fail.
    pub fn split(&self, text: &str) -> std::result::Result<Vec<String>, String> {
        // The patterns are applied in order, and each one cuts
        // every piece the earlier ones left into its matches and the gaps between them.
        let mut pieces: Vec<&str> = if text.is_empty() { Vec::new() } else { vec![text] };
        for cutter in &self.cutters {
            let mut next = Vec::with_capacity(pieces.len());
            for piece in pieces {
                next.extend(cutter.cut(piece)?);
            }
            pieces = next;
        }
        // The words are then byte-encoded with the GPT-2
        // table, unless the pre type sets byte_encode false.
        Ok(pieces
            .into_iter()
            .map(|word| if self.byte_encode { bytes::encode(word) } else { word.to_owned() })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated::pre::PRE_TYPES;
    /// The pre type of this name, which the table has.
    fn gguf_pre_type(name: &str) -> &'static crate::pre::PreType {
        crate::pre::pre_type(name).expect("a pre type of the table")
    }

    fn split(pre_type: &str, text: &str) -> Vec<String> {
        Splitter::new(gguf_pre_type(pre_type)).unwrap().split(text).unwrap()
    }

    /// The tables are in the order the look-ups need: `category` and `lower` search them.
    #[test]
    fn the_tables_are_in_rising_order() {
        assert_eq!(CATEGORIES[0].0, 0);
        assert!(CATEGORIES.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert!(CATEGORIES.iter().all(|&(_, class)| b"ulLNMPSZCU".contains(&class)));
        assert!(LOWERCASE.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert!(WHITESPACE.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn classes_come_from_llama_cpps_tables() {
        assert_eq!(
            (category('a'), category('A'), category('\u{01C5}')),
            (Category::Lower, Category::Upper, Category::Letter)
        );
        assert_eq!(category('5'), Category::Number);
        assert_eq!(category('\u{0301}'), Category::Mark);
        assert_eq!(category('!'), Category::Punctuation);
        assert_eq!(category('+'), Category::Symbol);
        assert_eq!(category(' '), Category::Other);
        assert_eq!(category(char::MAX), Category::Other);
        // What tells the Unicode versions apart: CJK Extension I came with 15.1, the Garay digits
        // with 16.0. llama.cpp has the first as letters and the second as unassigned.
        assert_eq!(category('\u{2EBF0}'), Category::Letter);
        assert_eq!(category('\u{10D40}'), Category::Other);

        assert!(is_llama_whitespace('\u{3000}') && is_llama_whitespace('\t') && !is_llama_whitespace('\u{200B}'));
        assert_eq!((lower('A'), lower('É'), lower('a'), lower('1')), ('a', 'é', 'a', '1'));
        // The simple mapping: one code point, where Rust's full mapping gives two.
        assert_eq!(lower('\u{0130}'), 'i');
    }

    #[test]
    fn llama3_and_qwen2_use_the_hand_written_splitter() {
        // \u{120} is how the GPT-2 byte table spells a space.
        assert_eq!(split("LLAMA3", "Hello world 12345"), ["Hello", "Ġworld", "Ġ", "123", "45"]);
        assert_eq!(split("QWEN2", "a 12"), ["a", "Ġ", "1", "2"]);
        assert!(split("LLAMA3", "").is_empty());
    }

    #[test]
    fn patterns_cut_the_pieces_of_earlier_patterns() {
        // DEFAULT: punctuation runs, then digit runs, then the GPT-2 function on what is left, then
        // three digits at a time.
        assert_eq!(split("DEFAULT", "ab, cd 1234567!"), ["ab", ",", "Ġcd", "Ġ", "123", "456", "7", "!"]);
    }

    #[test]
    fn words_stay_raw_when_the_pre_type_says_so() {
        // GEMMA4 only separates runs of line feeds, and does not byte-encode.
        assert_eq!(split("GEMMA4", "a b\n\nc é"), ["a b", "\n\n", "c é"]);
        assert!(!Splitter::new(gguf_pre_type("GEMMA4")).unwrap().byte_encode());
    }

    #[test]
    fn every_pre_type_of_the_table_is_ready() {
        // A pattern the regex translator does not know, or a hand-written function this module does
        // not have, would be refused at load. None of the pin's may be, or a file llama.cpp reads
        // would not load here.
        for pre_type in &PRE_TYPES {
            if let Err(error) = Splitter::new(pre_type) {
                panic!("{}: {error}", pre_type.name);
            }
        }
    }

    #[test]
    fn words_cover_the_text_for_every_pre_type() {
        let text = "Zażółć gęślą jaźń — 東京 2025! \t\r\nI'm e\u{301} 1234567 <sentinel:12>  x\u{3000}y $+= 'LL  ";
        for pre_type in &PRE_TYPES {
            let Ok(splitter) = Splitter::new(pre_type) else { continue };
            // The byte table maps byte by byte, so the encoded words join to the encoded text.
            let whole = if splitter.byte_encode() { bytes::encode(text) } else { text.to_owned() };
            assert_eq!(splitter.split(text).unwrap().concat(), whole, "{}", pre_type.name);
        }
    }
}
