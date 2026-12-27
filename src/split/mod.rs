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
//! | `custom.rs` | the most used ones, by a hand-written function that gives the same pieces faster (Llama 3, Qwen, GPT-2, line feeds) |
//! | `pattern.rs` | every other pattern, through a regex engine with these classes |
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
//! - Patterns with constructs that `pattern.rs` does not know; see its header.

mod custom;
mod pattern;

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

/// A Unicode general category, as far as the patterns tell them apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Category {
    /// Nd: a decimal digit.
    Digit,
    /// Nl, No: any other number.
    Number,
    /// Lu: an uppercase letter.
    Upper,
    /// Ll: a lowercase letter.
    Lower,
    /// Lt: a titlecase letter.
    Title,
    /// Lm, Lo: any other letter.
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

impl Category {
    /// The category a run of the table names.
    fn of(class: u8) -> Self {
        match class {
            b'd' => Category::Digit,
            b'N' => Category::Number,
            b'u' => Category::Upper,
            b'l' => Category::Lower,
            b't' => Category::Title,
            b'L' => Category::Letter,
            b'P' => Category::Punctuation,
            b'M' => Category::Mark,
            b'S' => Category::Symbol,
            // Z, C and U: separators, controls and code points the tables have no entry for.
            _ => Category::Other,
        }
    }
}

/// The class of one character in the Unicode tables.
fn category(c: char) -> Category {
    // The run that holds `c` is the last one starting at or before it. There always is one: the
    // first run starts at 0 (a test checks that).
    let after = CATEGORIES.partition_point(|&(start, _)| start <= u32::from(c));
    Category::of(CATEGORIES[after - 1].1)
}

fn flags(c: char) -> Flags {
    let category = category(c);
    Flags {
        letter: matches!(category, Category::Upper | Category::Lower | Category::Title | Category::Letter),
        number: matches!(category, Category::Digit | Category::Number),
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
    /// The patterns of Llama 3, Qwen2, Qwen3.5 and K2 Horizon, which differ in a few alternatives.
    Llama3Qwen2(custom::Llama3Qwen2),
    /// GPT-2's.
    Gpt2,
    /// Runs of line feeds and runs of anything else.
    Newlines,
    /// Any other pattern.
    Pattern(pattern::Pattern),
}

impl Cutter {
    /// Chooses the cutter for one pattern: a hand-written splitter where there is one, else the regex.
    fn new(pattern: &str) -> Result<Self, String> {
        use custom::Llama3Qwen2;
        // The table names the function llama.cpp has for a pattern. Each gives the pattern's own pieces, so one that has
        // none here is run as the regex it is.
        Ok(match crate::pre::custom_splitter(pattern) {
            Some("unicode_split_llama3") => Cutter::Llama3Qwen2(Llama3Qwen2::LLAMA3),
            Some("unicode_split_llama3_nc") => Cutter::Llama3Qwen2(Llama3Qwen2::LLAMA3_NC),
            Some("unicode_split_qwen2") => Cutter::Llama3Qwen2(Llama3Qwen2::QWEN2),
            Some("unicode_split_qwen35") => Cutter::Llama3Qwen2(Llama3Qwen2::QWEN35),
            Some("unicode_split_k2_horizon") => Cutter::Llama3Qwen2(Llama3Qwen2::K2_HORIZON),
            Some("unicode_split_gpt2") => Cutter::Gpt2,
            Some("unicode_split_newlines") => Cutter::Newlines,
            _ => Cutter::Pattern(pattern::Pattern::compile(pattern)?),
        })
    }

    /// Cuts one piece into consecutive words that together are all of it.
    fn cut<'a>(&self, piece: &'a str) -> Result<Vec<&'a str>, String> {
        match self {
            Cutter::Llama3Qwen2(kind) => Ok(custom::split_llama3_qwen2(piece, *kind)),
            Cutter::Gpt2 => Ok(custom::split_gpt2(piece)),
            Cutter::Newlines => Ok(custom::split_newlines(piece)),
            Cutter::Pattern(pattern) => pattern.cut(piece),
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
    /// after the name of the pre type: one of its patterns has a construct `pattern.rs` does not know.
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
        assert!(CATEGORIES.iter().all(|&(_, class)| b"ultLdNMPSZCU".contains(&class)));
        assert!(LOWERCASE.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert!(WHITESPACE.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn classes_come_from_llama_cpps_tables() {
        assert_eq!(
            (category('a'), category('A'), category('\u{01C5}')),
            (Category::Lower, Category::Upper, Category::Title)
        );
        assert_eq!((category('5'), category('\u{bd}')), (Category::Digit, Category::Number));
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

    /// Letters outside ASCII are upper or lower case like any other, marks stay in their word, and each script and digit
    /// group is cut as the pattern of the pre type says.
    #[test]
    fn the_patterns_see_unicode() {
        let raw = |pre_type: &str, text: &str| -> Vec<String> {
            let mut pieces = vec![text];
            for cutter in &Splitter::new(gguf_pre_type(pre_type)).unwrap().cutters {
                pieces = pieces.into_iter().flat_map(|piece| cutter.cut(piece).unwrap()).collect();
            }
            pieces.into_iter().map(str::to_owned).collect()
        };
        // An accented capital starts a word as a plain one does.
        assert_eq!(raw("TEKKEN", "l'\u{c9}cole mainE\u{c9}t\u{e9}"), ["l", "'\u{c9}cole", " main", "E\u{c9}t\u{e9}"]);
        assert_eq!(raw("TEKKEN", "mainEAt"), ["main", "EAt"]);
        assert_eq!(raw("GPT4O", "\u{dc}BERgro\u{df}'s 2025"), ["\u{dc}BERgro\u{df}'s", " ", "202", "5"]);
        assert_eq!(
            raw("KIMI_K2", "\u{4f60}\u{597d}world's 1234!"),
            ["\u{4f60}\u{597d}", "world's", " ", "123", "4", "!"]
        );
        assert_eq!(raw("AFMOE", "ab1234567cd"), ["ab", "1", "234", "567", "cd"]);
        assert_eq!(
            raw("RAON", "Hello world \u{4f60}\u{597d} 12345!!/\n"),
            ["Hello world", " \u{4f60}\u{597d}", " ", "12", "345", "!!/\n"]
        );
        assert_eq!(raw("LLAMA3", "it'\u{17f}"), ["it", "'\u{17f}"]);
    }

    #[test]
    fn words_stay_raw_when_the_pre_type_says_so() {
        // GEMMA4 only separates runs of line feeds, and does not byte-encode.
        assert_eq!(split("GEMMA4", "a b\n\nc é"), ["a b", "\n\n", "c é"]);
        assert!(!Splitter::new(gguf_pre_type("GEMMA4")).unwrap().byte_encode());
    }

    #[test]
    fn every_pre_type_of_the_table_is_ready() {
        // A pattern `pattern.rs` does not know would be refused at load. None of the table's may be, or a file
        // llama.cpp reads would not load here.
        for pre_type in &PRE_TYPES {
            if let Err(error) = Splitter::new(pre_type) {
                panic!("{}: {error}", pre_type.name);
            }
        }
    }

    /// Every hand-written splitter gives the pieces of the pattern it stands for, on texts made of the characters that
    /// the alternatives tell apart, in every short order and in long random ones.
    #[test]
    fn the_hand_written_splitters_are_their_patterns() {
        let parts = [
            "a",
            "S",
            "s",
            "\'",
            "t",
            "l",
            "L",
            "r",
            "E",
            "\u{17f}",
            "\u{212a}",
            "\u{e9}",
            "\u{c9}",
            "\u{1c5}",
            "\u{4e2d}",
            "1",
            "\u{663}",
            "\u{bd}",
            "\u{301}",
            "\u{200d}",
            " ",
            "\u{a0}",
            "\t",
            "\n",
            "\r",
            "!",
            "/",
            "+",
            "\u{2026}",
            "\u{7f}",
            "\u{378}",
            "\u{1f680}",
        ];
        let mut texts: Vec<String> = Vec::new();
        for a in parts {
            for b in parts {
                texts.extend(parts.iter().map(|c| format!("{a}{b}{c}")));
            }
        }
        let mut state = 1u64;
        for _ in 0..3000 {
            let mut text = String::new();
            for _ in 0..24 {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                text.push_str(parts[(state >> 33) as usize % parts.len()]);
            }
            texts.push(text);
        }
        let mut seen = 0;
        for &(pattern, function) in &crate::generated::pre::CUSTOM_SPLITTERS {
            let cutter = Cutter::new(pattern).unwrap();
            if matches!(cutter, Cutter::Pattern(_)) {
                continue;
            }
            seen += 1;
            let regex = pattern::Pattern::compile(pattern).unwrap();
            for text in &texts {
                assert_eq!(cutter.cut(text).unwrap(), regex.cut(text).unwrap(), "{function} on {text:?}");
            }
        }
        assert_eq!(seen, 7);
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
