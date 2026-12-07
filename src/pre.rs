//! # The pre-tokenizers of GGUF files
//!
//! A GGUF file names its BPE tokenizer's way of cutting text with one word, the key `tokenizer.ggml.pre`
//! (`"llama-bpe"`, `"qwen2"`). The word stands for a *pre type* (the patterns text is cut with before the merges)
//! and for some of the vocabulary's flags. This module has the types of that table and the look-ups into it; the
//! table itself is `src/generated/pre.rs`, a generated list of every pre type and value.
//!
//! ```text
//!   tokenizer.ggml.pre = "llama-bpe" --by_name--> Pre { pre_type: "LLAMA3", ignore_merges: Some(true), ... }
//!                                     --pre_type--> PreType { regex_exprs: [...], byte_encode: true }
//! ```

use crate::generated::pre::{CUSTOM_SPLITTERS, PRE, PRE_TYPES};

/// What one value of `tokenizer.ggml.pre` means.
///
/// The value selects a pre type (the split patterns, see [`PreType`]) and may set some of the vocabulary's flags. A
/// flag that is `None` is left as it was: at the BPE default, or at whatever a GGUF key sets it to later.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pre {
    /// The key's value, for example `"llama-bpe"`.
    pub name: &'static str,
    /// The pre type it selects, for example `"LLAMA3"`: a `name` in the pre-type table.
    pub pre_type: &'static str,
    /// A word that is itself a vocabulary entry is emitted whole, without merging.
    pub ignore_merges: Option<bool>,
    /// BOS is added when encoding with special tokens.
    pub add_bos: Option<bool>,
    /// Spaces before punctuation are removed when decoding.
    pub clean_spaces: Option<bool>,
    /// Spaces become U+2581 before splitting, and back when decoding.
    pub escape_whitespaces: Option<bool>,
    /// A separator token is added. Read by the WordPiece and Unigram tokenizers only; the BPE tokenizer
    /// does not look at it.
    pub add_sep: Option<bool>,
    /// The default BOS id is cleared, so the vocabulary has no BOS unless a key names one.
    pub clears_bos_id: bool,
    /// The lower-casing normalizer option, used by the `whitespace` tokenizer model only.
    pub lowercase: Option<bool>,
    /// The metaspace prepend scheme the pre type sets (`"always"` for MMBERT), as the value of
    /// `tokenizer.ggml.metaspace.prepend_scheme` spells it; that key, when present, overrides it.
    pub prepend_scheme: Option<&'static str>,
}

/// One of the BPE pre types a GGUF vocabulary can select.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreType {
    /// The name, for example `"LLAMA3"`.
    pub name: &'static str,
    /// The split patterns, applied in order: each cuts the pieces the earlier ones left. They are in the ECMAScript
    /// grammar of C++ `std::regex`, with `\p{..}` classes that are rewritten before they run ([`crate::split`]).
    pub regex_exprs: &'static [&'static str],
    /// True when the words are byte-encoded with the GPT-2 table before merging; false when they stay raw UTF-8.
    pub byte_encode: bool,
}

/// Every value of `tokenizer.ggml.pre` that is known, with what it means.
pub fn all() -> &'static [Pre] {
    &PRE
}

/// Every pre type.
pub fn types() -> &'static [PreType] {
    &PRE_TYPES
}

/// What the value `name` of `tokenizer.ggml.pre` means, such as `"llama-bpe"`; `None` for a value not in the
/// table (a GGUF file with such a value does not load).
pub fn by_name(name: &str) -> Option<&'static Pre> {
    PRE.iter().find(|pre| pre.name == name)
}

/// The pre type called `name`, such as `"LLAMA3"`; `None` for a name that is not in the table.
pub fn pre_type(name: &str) -> Option<&'static PreType> {
    PRE_TYPES.iter().find(|pre_type| pre_type.name == name)
}

/// The hand-written splitter that answers a split pattern, when there is one: the whole pattern text is compared
/// with a fixed list before a regex engine is used. The result is the splitter's name, such as
/// `"unicode_regex_split_custom_llama3"`.
pub fn custom_splitter(pattern: &str) -> Option<&'static str> {
    CUSTOM_SPLITTERS.iter().find(|(text, _)| *text == pattern).map(|(_, function)| *function)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every value names a pre type that is in the table, and so does the type of a file without the key.
    #[test]
    fn every_pre_names_a_pre_type() {
        for pre in &PRE {
            assert!(pre_type(pre.pre_type).is_some(), "{} names {}", pre.name, pre.pre_type);
        }
        assert!(pre_type(crate::generated::pre::ABSENT_PRE_TYPE).is_some());
        assert!(by_name("llama-bpe").is_some() && by_name("no-such-pre").is_none());
    }
}
