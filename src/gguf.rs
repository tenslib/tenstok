//! # Tokenising with a GGUF vocabulary
//!
//! A GGUF file carries its own tokenizer in metadata: `tokenizer.ggml.tokens` (the text of every
//! token), `token_type`, `scores`, `merges`, and settings such as `add_bos_token`. This module builds
//! a tokenizer from those keys and tokenises with it.
//!
//! | `tokenizer.ggml.model` | the tokenizer |
//! |---|---|
//! | `"gpt2"`, `"gemma4"` | BPE (Llama 3, Qwen, GPT-2, DeepSeek, ...) |
//! | `"llama"` | SentencePiece-style (Llama 2, Mistral) |
//! | `"t5"` | SentencePiece Unigram with a charsmap (XLM-RoBERTa, bge-m3) |
//! | `"bert"` | WordPiece (BERT, bge) |
//!
//! Beside them: ids back to text for all of them (`decode`), which tokens end a reply and the token attributes
//! corrected on loading, how a BPE vocabulary cuts text into words ([`crate::split`]), and the vocabulary
//! arrays and special-token ids as they are loaded (each vocabulary type's defaults, the keys passed over).
//!
//! ```text
//!   text -> carve out special tokens (longest first) -> for each plain-text fragment:
//!              BPE: split into words -> byte-encode -> merge by rank
//!              SPM: prefix space, ' ' -> '\u{2581}' -> merge by score -> byte fallback
//! ```
//!
//! ## What `tokenizer.ggml.pre` decides
//!
//! A BPE vocabulary names its *pre-tokenizer* in `tokenizer.ggml.pre`, for example `"llama-bpe"`.
//! There is a fixed list of names. Each selects a *pre type* (the patterns that cut text into
//! words) and may set flags. The list is a table ([`crate::pre`]); nothing about a particular name is
//! written in this file.
//!
//! ```text
//!   the BPE defaults -> the flags the pre name sets -> the flags the file's keys set -> one forced value
//!   (table)             (table)                        (add_bos_token, clean_spaces, ...)   (GEMMA4: add_bos)
//! ```
//!
//! ## Text that cannot be tokenised
//!
//! For a few inputs a GGUF vocabulary defines no result.
//! [`GgufTokenizer::encode`] gives an error there, [`Error::CannotTokenize`]:
//!
//! - a word of two or more characters that holds a space, which only the pre types that keep words in
//!   raw UTF-8 without escaping spaces can produce (WHITESPACE, SOPRANO);
//! - with SOPRANO, a piece of a word that is not in the vocabulary, when the vocabulary has no unknown
//!   token;
//! - adding special tokens when the vocabulary is set to add a BOS or EOS token and has no id for it.
//!
//! DECISION: an error for the text, never the end of the program and never made-up tokens. The pre types
//! concerned are not those of chat models, so this does not stop a chat.
//!
//! ## Not covered
//!
//! - Other vocabulary types (`rwkv`, `plamo2`, `plamo3`, `hybriddna`, `whitespace`). Refused when loading.
//! - A warning when a text already starts with BOS, or ends with EOS, and another is added. The second token is
//!   added; only the warning is missing.
//! - The NORMALIZED and SINGLE_WORD token attributes, which are defined but never set when a GGUF file is
//!   loaded.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};

use crate::canonical::{ArrayValue, Metadata, TypedValue, Warning};
use crate::error::{Error, Result};
use crate::generated::pre as gguf_pre;
use crate::split::Splitter;
use crate::{bytes, eog};

/// The kind of each vocabulary entry in a GGUF file's `tokenizer.ggml.token_type`.
// UPSTREAM llama.cpp f6d944f6d5d3 include/llama.h enum llama_token_type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum GgufTokenType {
    /// Ordinary text.
    Normal = 1,
    /// The token that stands for anything unknown.
    Unknown = 2,
    /// A control token (the beginning of a text, the end of a turn): not text a user writes.
    Control = 3,
    /// A token a model's publisher added to the vocabulary.
    UserDefined = 4,
    /// A place in the vocabulary that is not used.
    Unused = 5,
    /// One byte, for text the vocabulary has no other token for.
    Byte = 6,
}

impl GgufTokenType {
    /// The kind with this code, or `None` for a code that is none of them.
    pub fn from_code(code: i32) -> Option<Self> {
        match code {
            1 => Some(GgufTokenType::Normal),
            2 => Some(GgufTokenType::Unknown),
            3 => Some(GgufTokenType::Control),
            4 => Some(GgufTokenType::UserDefined),
            5 => Some(GgufTokenType::Unused),
            6 => Some(GgufTokenType::Byte),
            _ => None,
        }
    }
}

/// The attributes of a vocabulary entry: a set of flags.
///
/// A token starts with the one attribute its `tokenizer.ggml.token_type` names. Loading can then add
/// more: `<|im_end|>` stored as NORMAL becomes NORMAL and CONTROL, for example. A test for either of two
/// attributes is written `attrs.has(TokenAttrs::CONTROL | TokenAttrs::UNKNOWN)`.
///
/// The bit values are fixed (UNKNOWN is bit 0, RSTRIP bit 8), so [`bits`](Self::bits) can be stored and
/// compared.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub struct TokenAttrs(u16);

impl TokenAttrs {
    /// The unknown token.
    pub const UNKNOWN: Self = Self(1 << 0);
    /// Reserved, never used.
    pub const UNUSED: Self = Self(1 << 1);
    /// Ordinary text.
    pub const NORMAL: Self = Self(1 << 2);
    /// A control token such as `<|im_start|>`: found in text only when special parsing is on, and
    /// printed only on request.
    pub const CONTROL: Self = Self(1 << 3);
    /// A token the model's authors added, found in text even without special parsing.
    pub const USER_DEFINED: Self = Self(1 << 4);
    /// A single raw byte, written `<0xNN>`.
    pub const BYTE: Self = Self(1 << 5);
    /// Whitespace before the token is dropped when the token is found in text.
    pub const LSTRIP: Self = Self(1 << 7);
    /// Whitespace after the token is dropped when the token is found in text.
    pub const RSTRIP: Self = Self(1 << 8);

    /// The names of the attributes, in bit order, for [`fmt::Debug`].
    const NAMES: [(Self, &'static str); 8] = [
        (Self::UNKNOWN, "UNKNOWN"),
        (Self::UNUSED, "UNUSED"),
        (Self::NORMAL, "NORMAL"),
        (Self::CONTROL, "CONTROL"),
        (Self::USER_DEFINED, "USER_DEFINED"),
        (Self::BYTE, "BYTE"),
        (Self::LSTRIP, "LSTRIP"),
        (Self::RSTRIP, "RSTRIP"),
    ];

    /// The set as a number, one bit per attribute.
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// True if the set has at least one of the attributes in `other`.
    pub const fn has(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    /// Adds the attributes in `other`.
    pub const fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Takes the attributes in `other` away.
    pub const fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }

    /// The attribute a `tokenizer.ggml.token_type` code stands for.
    fn from_gguf(code: i32) -> Option<Self> {
        Some(match GgufTokenType::from_code(code)? {
            GgufTokenType::Normal => Self::NORMAL,
            GgufTokenType::Unknown => Self::UNKNOWN,
            GgufTokenType::Control => Self::CONTROL,
            GgufTokenType::UserDefined => Self::USER_DEFINED,
            GgufTokenType::Unused => Self::UNUSED,
            GgufTokenType::Byte => Self::BYTE,
        })
    }
}

impl std::ops::BitOr for TokenAttrs {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Prints the names joined with `|`, for example `NORMAL|CONTROL`; the empty set prints as `0`.
impl fmt::Debug for TokenAttrs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&str> = Self::NAMES.iter().filter(|(attr, _)| self.has(*attr)).map(|(_, name)| *name).collect();
        if names.is_empty() { f.write_str("0") } else { f.write_str(&names.join("|")) }
    }
}

/// The kind of a vocabulary entry: its attributes ([`TokenAttrs`]) reduced to the one that decides how
/// the token is treated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    /// Ordinary text.
    Normal,
    /// The unknown token.
    Unknown,
    /// A control token such as `<|im_start|>`: never produced from text unless special parsing is on,
    /// and printed only on request.
    Control,
    /// A token the model's authors added, matched in text even without special parsing.
    UserDefined,
    /// Reserved, never used.
    Unused,
    /// A single raw byte, written `<0xNN>`.
    Byte,
}

impl TokenKind {
    /// The kind of a token with these attributes. Decoding asks
    /// about the attributes in this order, so the first one found is the one that takes effect.
    fn of(attrs: TokenAttrs) -> Self {
        if attrs.has(TokenAttrs::CONTROL) {
            TokenKind::Control
        } else if attrs.has(TokenAttrs::UNKNOWN) {
            TokenKind::Unknown
        } else if attrs.has(TokenAttrs::USER_DEFINED) {
            TokenKind::UserDefined
        } else if attrs.has(TokenAttrs::NORMAL) {
            TokenKind::Normal
        } else if attrs.has(TokenAttrs::BYTE) {
            TokenKind::Byte
        } else {
            TokenKind::Unused
        }
    }
}

/// What a BPE vocabulary needs beyond its token list.
#[derive(Debug, Clone)]
struct Bpe {
    /// The name of the pre type, such as `"LLAMA3"`. Two steps below apply to GEMMA4 alone.
    pre_type: &'static str,
    /// Cuts text into words.
    splitter: Splitter,
    /// Merge ranks keyed by `left + "\0" + right`; lower ranks merge first.
    ranks: HashMap<String, u32>,
    /// A word that is itself a token is emitted whole.
    ignore_merges: bool,
    /// Spaces are written U+2581 in the token texts (SentencePiece's convention, in a BPE vocabulary).
    escape_whitespaces: bool,
    /// `tokenizer.ggml.unknown_token_id`, which only the SOPRANO pre type uses when encoding.
    unk: Option<u32>,
}

/// Which tokenisation algorithm a vocabulary uses.
#[derive(Debug, Clone)]
enum Model {
    /// `"gpt2"` and `"gemma4"`: BPE, merging by rank.
    Bpe(Bpe),
    /// `"llama"`: SentencePiece-style merging by score.
    Spm,
    /// `"t5"`: SentencePiece Unigram, the best-scoring path over the normalized text.
    Ugm(Box<Ugm>),
    /// `"bert"`: WordPiece, the longest token at each place of a word.
    Wpm {
        /// `tokenizer.ggml.normalizer.lowercase` (true when absent).
        lowercase: bool,
        /// `tokenizer.ggml.normalizer.strip_accents` (the value of `lowercase` when absent).
        strip_accents: bool,
    },
}

/// A Unigram vocabulary's settings and, once it is first used, its lookup tables (`ugm_tables`).
#[derive(Debug, Clone)]
struct Ugm {
    /// `tokenizer.ggml.precompiled_charsmap`: a u32 byte count, a double array of u32 units, then NUL-terminated
    /// replacement strings; empty when the key is absent.
    charsmap: Vec<u8>,
    /// `tokenizer.ggml.normalizer.nfc`: the text is put in NFC first.
    nfc: bool,
    /// Spaces are written U+2581 (`tokenizer.ggml.escape_whitespaces`, true when absent).
    escape_whitespaces: bool,
    /// A run of spaces becomes one, leading and trailing spaces go, and U+2581 begins every word.
    remove_extra_whitespaces: bool,
    tables: std::sync::OnceLock<UgmTables>,
}

/// What the Unigram encoder looks tokens up in.
#[derive(Debug, Clone)]
struct UgmTables {
    /// The NORMAL, USER_DEFINED and UNUSED tokens by their bytes.
    matches: HashMap<Vec<u8>, u32>,
    /// The USER_DEFINED tokens' bytes as a trie (node 0 is the root, each node maps a byte to its child): the
    /// start of such a text is kept as it is. A trie and not a set of every beginning, which takes memory square in
    /// a token's length.
    user: Vec<HashMap<u8, u32>>,
    /// The longest token, in bytes.
    longest: usize,
    /// The score of an unknown character: the lowest NORMAL score minus 10, in float32.
    unk_score: f32,
    /// The byte count of the charsmap's double array (0 without a charsmap).
    blob: usize,
    /// The token of each byte, for a vocabulary with exactly 256 BYTE tokens: a text it has no piece for is then written
    /// in those, and not as unknown.
    // UPSTREAM llama.cpp 9835ebd03ce7 src/llama-vocab.cpp llm_tokenizer_ugm (518320e0f0)
    bytes: Option<Vec<u32>>,
}

/// A tokenizer built from GGUF metadata.
#[derive(Debug, Clone)]
pub struct GgufTokenizer {
    /// The file the vocabulary came from, for error messages.
    path: PathBuf,
    texts: Vec<String>,
    /// The attributes of each token, after the corrections made on loading ([`crate::eog`]).
    attrs: Vec<TokenAttrs>,
    scores: Vec<f32>,
    by_text: HashMap<String, u32>,
    /// The length in bytes of the longest token text: no longer piece of a word can be a token.
    longest: usize,
    model: Model,
    /// Tokens carved out of text before tokenising, longest text first.
    specials: Vec<u32>,
    bos: Option<u32>,
    eos: Option<u32>,
    /// `tokenizer.ggml.seperator_token_id` (the key is spelled so): the token that ends a WordPiece text.
    sep: Option<u32>,
    /// `tokenizer.ggml.unknown_token_id`: what a WordPiece word that matches nothing becomes.
    unk_id: Option<u32>,
    /// `tokenizer.ggml.add_sep_token`: whether a text for reranking has a separator after its query.
    add_sep: bool,
    /// The tokens that end a reply, in id order.
    end_of_generation: Vec<u32>,
    add_bos: bool,
    add_eos: bool,
    add_space_prefix: bool,
    clean_spaces: bool,
    /// `tokenizer.ggml.metaspace.prepend_scheme`, or what the pre type sets.
    prepend: Prepend,
    warnings: Vec<Warning>,
}

/// The metaspace prepend scheme (`tokenizer.ggml.metaspace.prepend_scheme`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Prepend {
    /// `"never"`, or no key: nothing beyond `add_space_prefix`.
    Never,
    /// U+2581 before the first fragment of the input only.
    First,
    /// BPE only: U+2581 before every word, and a word is cut before each later U+2581.
    Always,
}

/// The whitespace that LSTRIP and RSTRIP drop: the characters of C's `isspace` in the "C" locale.
const STRIPPED: [char; 6] = [' ', '\t', '\n', '\x0B', '\x0C', '\r'];

impl GgufTokenizer {
    /// Builds the tokenizer from a GGUF file's metadata. `path` is for messages.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for vocabulary or pre-tokenizer types not covered (see the module
    /// header), and [`Error::Malformed`] when the tokenizer keys are missing or inconsistent.
    pub fn from_metadata(metadata: &Metadata, path: &Path) -> Result<Self> {
        let malformed =
            |detail: String| Error::Malformed { path: path.to_path_buf(), format: "gguf tokenizer", detail };
        let unsupported = |detail: String| Error::Unsupported { path: path.to_path_buf(), detail };
        let string = |key: &str| metadata.get(key).and_then(TypedValue::as_str);
        let id = |key: &str| metadata.get(key).and_then(TypedValue::as_u64).and_then(|v| u32::try_from(v).ok());
        let flag = |key: &str| metadata.get(key).and_then(TypedValue::as_bool);
        let mut warnings = Vec::new();

        // Without tokenizer.ggml.model the file has no tokenizer.
        let model_name = string("tokenizer.ggml.model")
            .ok_or_else(|| malformed("tokenizer.ggml.model is missing, so the file has no tokenizer".into()))?;

        let mut texts = match metadata.get("tokenizer.ggml.tokens").and_then(TypedValue::as_array) {
            Some(ArrayValue::String(t)) => t.clone(),
            _ => return Err(malformed("tokenizer.ggml.tokens is missing or not an array of strings".into())),
        };
        let n = texts.len();
        // The token types are an INT32 array and the scores an INT32 or FLOAT32 array, each with at least one entry
        // for each token: llama.cpp fails the load for a shorter array or another type, and leaves a longer one's
        // extra entries unused. Either may be missing: then every score is 0, or every token NORMAL. A type code
        // that is not 1 to 6 (0 too) leaves its token without an attribute.
        let mut attrs = match metadata.get("tokenizer.ggml.token_type") {
            None => vec![TokenAttrs::NORMAL; n],
            Some(value) => match value.as_array() {
                Some(ArrayValue::I32(codes)) if codes.len() >= n => {
                    codes[..n].iter().map(|&c| TokenAttrs::from_gguf(c).unwrap_or_default()).collect()
                }
                _ => {
                    return Err(malformed(format!(
                        "tokenizer.ggml.token_type is not an INT32 array of at least {n} values"
                    )));
                }
            },
        };
        let scores = match metadata.get("tokenizer.ggml.scores") {
            None => vec![0.0; n],
            Some(value) => match value.as_array() {
                Some(ArrayValue::F32(s)) if s.len() >= n => s[..n].to_vec(),
                // llama.cpp converts each INT32 score to float.
                Some(ArrayValue::I32(s)) if s.len() >= n => s[..n].iter().map(|&v| v as f32).collect(),
                _ => {
                    return Err(malformed(format!(
                        "tokenizer.ggml.scores is not an INT32 or FLOAT32 array of at least {n} values"
                    )));
                }
            },
        };
        // A token whose text is empty is given the text "[EMPTY_<its id>]", and after that no two tokens may have
        // the same text: llama.cpp ends the program on such a file. Here it is an error that names the two ids.
        let mut by_text: HashMap<String, u32> = HashMap::with_capacity(n);
        for (i, text) in texts.iter_mut().enumerate() {
            if text.is_empty() {
                *text = format!("[EMPTY_{i}]");
            }
            if let Some(first) = by_text.insert(text.clone(), i as u32) {
                return Err(malformed(format!(
                    "tokens {first} and {i} have the same text {text:?}; llama.cpp refuses such a vocabulary"
                )));
            }
        }

        // The vocabulary type gives the starting flags and the default special-token ids; the keys
        // read further down override them.
        // An empty tokenizer.ggml.pre counts as no key: the default pre type, with a warning.
        let pre_key = string("tokenizer.ggml.pre").filter(|pre| !pre.is_empty());
        let mut pre_type = None;
        let (model, mut add_bos, mut clean_spaces, mut add_space_prefix, default_bos, default_eos) = match model_name {
            "gpt2" | "gemma4" => {
                // Model 'gemma4' is the same tokenizer, with the pre name 'gemma4' whatever the file says.
                let pre_name = if model_name == "gemma4" { Some("gemma4") } else { pre_key };
                let pre = match pre_name {
                    Some(name) => Some(crate::pre::by_name(name).ok_or_else(|| {
                        unsupported(format!(
                            "tokenizer.ggml.pre {name:?} is not a pre-tokenizer this library knows (llama.cpp's list \
                             at its commit f6d944f6d5d3); llama.cpp fails to load a file whose pre-tokenizer it \
                             does not know too"
                        ))
                    })?),
                    None => {
                        // An absent key means the default pre
                        // type, with a warning.
                        warnings.push(Warning {
                            rule: Some(crate::rules::GGUF_PRE.id),
                            message: format!(
                                "tokenizer.ggml.pre is absent or empty: the {} pre-tokenizer is used, as llama.cpp \
                                 does, which may not be the one the model was trained with",
                                gguf_pre::ABSENT_PRE_TYPE
                            ),
                        });
                        None
                    }
                };
                let type_name = pre.map_or(gguf_pre::ABSENT_PRE_TYPE, |pre| pre.pre_type);
                let named = pre_name.map_or(String::new(), |name| format!(" (tokenizer.ggml.pre {name:?})"));
                // The splitter is built before the merges are read, so that a pre type that cannot
                // be split is reported as such whatever else the file lacks.
                // Every name of the table has its pre type (a test checks that), so this error is not reached.
                let table_entry = crate::pre::pre_type(type_name)
                    .ok_or_else(|| unsupported(format!("pre-tokenizer type {type_name}{named}: not in the table")))?;
                let splitter = Splitter::new(table_entry)
                    .map_err(|why| unsupported(format!("pre-tokenizer type {type_name}{named}: {why}")))?;
                let ranks = parse_merges(metadata).map_err(malformed)?;
                // A BPE vocabulary starts from the table's
                // defaults, and the pre name then sets the flags its entry lists.
                let set =
                    |pick: fn(&crate::pre::Pre) -> Option<bool>, default: bool| pre.and_then(pick).unwrap_or(default);
                let bpe = Bpe {
                    pre_type: type_name,
                    splitter,
                    ranks,
                    ignore_merges: set(|pre| pre.ignore_merges, false),
                    escape_whitespaces: set(|pre| pre.escape_whitespaces, gguf_pre::DEFAULT_ESCAPE_WHITESPACES),
                    unk: None,
                };
                // The special ids before any key is read: BOS and EOS are 11 for 'gpt2' and the others are unset;
                // 'gemma4' has none at all. Three pre names clear the default BOS id.
                let default_id = if model_name == "gemma4" { None } else { Some(BPE_DEFAULT_BOS_EOS) };
                let default_bos = if pre.is_some_and(|pre| pre.clears_bos_id) { None } else { default_id };
                pre_type = Some(type_name);
                (
                    Model::Bpe(bpe),
                    set(|pre| pre.add_bos, false),
                    set(|pre| pre.clean_spaces, gguf_pre::DEFAULT_CLEAN_SPACES),
                    gguf_pre::DEFAULT_ADD_SPACE_PREFIX,
                    default_bos,
                    default_id,
                )
            }
            // SPM defaults: BOS 1, EOS 2, add_bos true,
            // add_eos false, add_space_prefix true. clean_spaces defaults to false.
            "llama" => (Model::Spm, true, false, true, Some(1), Some(2)),
            // A Unigram vocabulary starts with EOS 1, UNK 2 and PAD 0, and no BOS, SEP or MASK; it adds EOS and not
            // BOS, puts no space before the text, keeps extra white space and escapes spaces. The file's keys for
            // those flags and ids override them. The charsmap, when there is one, is an INT8 or UINT8 array;
            // llama.cpp fails the load for another type.
            "t5" => {
                let charsmap = match metadata.get("tokenizer.ggml.precompiled_charsmap") {
                    None => Vec::new(),
                    Some(TypedValue::Array(ArrayValue::U8(bytes))) => bytes.clone(),
                    Some(TypedValue::Array(ArrayValue::I8(bytes))) => bytes.iter().map(|&b| b as u8).collect(),
                    Some(_) => {
                        return Err(malformed(
                            "tokenizer.ggml.precompiled_charsmap is not an array of int8 or uint8".into(),
                        ));
                    }
                };
                // Checked at load, as llama.cpp checks it (its message: the charsmap is too small).
                if !charsmap.is_empty()
                    && (charsmap.len() < 4
                        || u32::from_le_bytes([charsmap[0], charsmap[1], charsmap[2], charsmap[3]]) as usize + 4
                            >= charsmap.len())
                {
                    return Err(malformed("tokenizer.ggml.precompiled_charsmap is too small".into()));
                }
                let ugm = Ugm {
                    charsmap,
                    nfc: flag("tokenizer.ggml.normalizer.nfc").unwrap_or(false),
                    escape_whitespaces: flag("tokenizer.ggml.escape_whitespaces").unwrap_or(true),
                    remove_extra_whitespaces: flag("tokenizer.ggml.remove_extra_whitespaces").unwrap_or(false),
                    tables: std::sync::OnceLock::new(),
                };
                (Model::Ugm(Box::new(ugm)), false, false, false, None, Some(1))
            }
            // A WordPiece vocabulary starts with BOS 101, UNK 100, SEP 102, PAD 0 and MASK 103, and no EOS; it adds
            // BOS and SEP and not EOS, puts no space before the text and cleans spaces when decoding. Without the
            // key, lowercase is on, and strip_accents is whatever lowercase is.
            "bert" => {
                let lowercase = flag("tokenizer.ggml.normalizer.lowercase").unwrap_or(true);
                let strip_accents = flag("tokenizer.ggml.normalizer.strip_accents").unwrap_or(lowercase);
                (Model::Wpm { lowercase, strip_accents }, true, true, false, Some(101), None)
            }
            other => {
                return Err(unsupported(format!(
                    "tokenizer.ggml.model {other:?}: \"gpt2\" and \"gemma4\" (BPE), \"llama\" (SentencePiece \
                     style), \"bert\" (WordPiece) and \"t5\" (Unigram) are implemented"
                )));
            }
        };
        // An id that is not inside the vocabulary is not used, and the file still loads: a default is dropped with a
        // warning, and a key's value is passed over with a warning, the default staying.
        let mut special_id = |name: &str, default: Option<u32>| -> Option<u32> {
            let key = format!("tokenizer.ggml.{name}_token_id");
            let default = default.filter(|&d| {
                let inside = (d as usize) < n;
                if !inside && metadata.get(&key).is_none() {
                    warnings.push(Warning {
                        rule: Some(crate::rules::GGUF_SPECIAL_TOKEN_IDS.id),
                        message: format!(
                            "the default {name} token id {d} is outside the {n}-token vocabulary, so there is no \
                             {name} token"
                        ),
                    });
                }
                inside
            });
            match id(&key) {
                Some(value) if (value as usize) < n => Some(value),
                Some(value) => {
                    warnings.push(Warning {
                        rule: Some(crate::rules::GGUF_SPECIAL_TOKEN_IDS.id),
                        message: format!(
                            "{key} is {value}, outside the {n}-token vocabulary: it is ignored, as llama.cpp does"
                        ),
                    });
                    default
                }
                None => default,
            }
        };
        let bos = special_id("bos", default_bos);
        let eos = special_id("eos", default_eos);
        let unk = special_id(
            "unknown",
            match model {
                Model::Spm => Some(0),
                Model::Wpm { .. } => Some(100),
                Model::Ugm(_) => Some(2),
                Model::Bpe(_) => None,
            },
        );
        // llama.cpp spells the key "seperator".
        let sep = special_id("seperator", if matches!(model, Model::Wpm { .. }) { Some(102) } else { None });
        let eot = special_id("eot", None);
        let eom = special_id("eom", None);
        let mut fim =
            ["fim_pre", "fim_suf", "fim_mid", "fim_pad", "fim_rep", "fim_sep"].map(|name| special_id(name, None));
        // llama.cpp reads the current keys first and the deprecated ones after them, so a file with both ends up
        // with the deprecated key's value; one that is out of range is passed over, and the current key's stays.
        for (i, deprecated) in ["prefix", "suffix", "middle"].into_iter().enumerate() {
            fim[i] = special_id(deprecated, fim[i]);
        }
        let mut model = model;
        if let Model::Bpe(bpe) = &mut model {
            bpe.unk = unk;
        }
        add_bos = flag("tokenizer.ggml.add_bos_token").unwrap_or(add_bos);
        // A Unigram vocabulary adds EOS unless the file says it does not.
        let add_eos = flag("tokenizer.ggml.add_eos_token").unwrap_or(matches!(model, Model::Ugm(_)));
        let add_sep = flag("tokenizer.ggml.add_sep_token").unwrap_or(matches!(model, Model::Wpm { .. }));
        add_space_prefix = flag("tokenizer.ggml.add_space_prefix").unwrap_or(add_space_prefix);
        clean_spaces = flag("tokenizer.ggml.clean_spaces").unwrap_or(clean_spaces);
        // For the GEMMA4 pre type llama.cpp sets add_bos after the keys are read, whatever they said.
        if pre_type == Some("GEMMA4") && !add_bos {
            add_bos = true;
            warnings.push(Warning {
                rule: Some(crate::rules::GGUF_PRE.id),
                message: "tokenizer.ggml.add_bos_token is taken as true: llama.cpp forces it for the GEMMA4 \
                          pre-tokenizer type"
                    .into(),
            });
        }
        // 'never' does nothing, 'first' puts U+2581 before the first fragment, 'always' puts it before every BPE
        // word, and any other value fails the load. The MMBERT pre type sets 'always'; the file's
        // tokenizer.ggml.metaspace.prepend_scheme key overrides it. A SentencePiece-style vocabulary honours
        // 'first'; with 'never', 'always' or no key it keeps add_space_prefix's rule.
        let pre_scheme = if pre_type.is_some() {
            pre_key.and_then(crate::pre::by_name).and_then(|pre| pre.prepend_scheme)
        } else {
            None
        };
        let prepend = match string("tokenizer.ggml.metaspace.prepend_scheme").or(pre_scheme) {
            None | Some("never") => Prepend::Never,
            Some("first") => Prepend::First,
            Some("always") if pre_type.is_some() => Prepend::Always,
            Some("always") => Prepend::Never,
            Some(other) => {
                return Err(malformed(format!(
                    "tokenizer.ggml.metaspace.prepend_scheme is {other:?}; the values are \"never\", \"first\" and \
                     \"always\""
                )));
            }
        };

        if add_bos && bos.is_none() {
            warnings.push(Warning {
                rule: Some(crate::rules::GGUF_SPECIAL_TOKEN_IDS.id),
                message: "add_bos_token is set but there is no BOS token id: text cannot be encoded with special \
                          tokens added"
                    .into(),
            });
        }

        // Tencent's own GGUF of Hy-MT2-7B names the ordinary token '$' as eos. It is in the end-of-generation set below all the same, as
        // llama.cpp has it, so the reply stops at the first '$'; the warning says why. The attributes are
        // read before eog::load, which may change them.
        if string("general.architecture") == Some("hunyuan-dense")
            && let Some(id) = eos
            && attrs.get(id as usize).is_some_and(|a| a.has(TokenAttrs::NORMAL))
        {
            warnings.push(Warning {
                rule: Some(crate::rules::GGUF_EOS_IS_CONTROL.id),
                message: format!(
                    "the file's eos token {id} is the ordinary token {:?}: a reply stops at its first occurrence. \
                     A conversion of the model's own directory names <|eos|> instead",
                    texts[id as usize]
                ),
            });
        }

        // Find the end-of-generation tokens and correct the
        // token attributes, before the attributes are used below.
        let end_of_generation = eog::load(
            &mut attrs,
            &by_text,
            eog::KeyIds {
                eos,
                eot,
                eom,
                fim_pre_suf_mid: [fim[0], fim[1], fim[2]],
                fim_pad: fim[3],
                fim_rep: fim[4],
                fim_sep: fim[5],
            },
            pre_type,
        );
        // Then LSTRIP and RSTRIP, by the model's names; each
        // name is the empty string when its key is absent.
        let names = eog::Names {
            pre: pre_key.unwrap_or(""),
            architecture: string("general.architecture").unwrap_or(""),
            name: string("general.name").unwrap_or(""),
        };
        if let Some(message) = eog::strip_attributes(&mut attrs, &by_text, names).map_err(malformed)? {
            warnings.push(Warning { rule: Some(crate::rules::GGUF_TOKEN_ATTRIBUTES.id), message: message.into() });
        }

        // The special-token candidates are CONTROL,
        // USER_DEFINED and UNKNOWN tokens, longest text in bytes first (`str::len` counts bytes).
        // llama.cpp's sort is not stable, so the order of equal lengths is not defined; this one is
        // stable (by id), which is one of the orders llama.cpp may produce.
        let special = TokenAttrs::CONTROL | TokenAttrs::USER_DEFINED | TokenAttrs::UNKNOWN;
        let mut specials: Vec<u32> = (0..n as u32).filter(|&t| attrs[t as usize].has(special)).collect();
        specials.sort_by_key(|&t| std::cmp::Reverse(texts[t as usize].len()));

        let longest = by_text.keys().map(String::len).max().unwrap_or(0);
        Ok(GgufTokenizer {
            path: path.to_path_buf(),
            longest,
            texts,
            attrs,
            scores,
            by_text,
            model,
            specials,
            bos,
            eos,
            sep,
            unk_id: unk,
            add_sep,
            end_of_generation,
            add_bos,
            add_eos,
            add_space_prefix,
            clean_spaces,
            prepend,
            warnings,
        })
    }

    /// Warnings collected while building the tokenizer.
    pub fn warnings(&self) -> &[Warning] {
        &self.warnings
    }

    /// Whether decoding takes out the spaces before punctuation and contractions (`clean_spaces`).
    pub(crate) fn cleans_spaces(&self) -> bool {
        self.clean_spaces
    }

    /// The number of tokens in the vocabulary.
    pub fn n_vocab(&self) -> usize {
        self.texts.len()
    }

    /// The stored text of token `id`.
    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.texts.get(id as usize).map(String::as_str)
    }

    /// The attributes of token `id`, after the corrections made when loading.
    pub fn token_attrs(&self, id: u32) -> Option<TokenAttrs> {
        self.attrs.get(id as usize).copied()
    }

    /// The kind of token `id`: [`token_attrs`](Self::token_attrs) reduced to the attribute that
    /// decides how the token is treated.
    pub fn token_kind(&self, id: u32) -> Option<TokenKind> {
        self.token_attrs(id).map(TokenKind::of)
    }

    /// The id of the token whose stored text is exactly `text`.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.by_text.get(text).copied()
    }

    /// The BOS (beginning of sequence) token, if the vocabulary has one.
    pub fn bos(&self) -> Option<u32> {
        self.bos
    }

    /// The EOS (end of sequence) token, if the vocabulary has one.
    pub fn eos(&self) -> Option<u32> {
        self.eos
    }

    /// True if BOS is added at the start when encoding with `add_special`.
    pub fn add_bos(&self) -> bool {
        self.add_bos
    }

    /// True if EOS is added at the end when encoding with `add_special`.
    pub fn add_eos(&self) -> bool {
        self.add_eos
    }

    /// The separator token (`tokenizer.ggml.seperator_token_id`, the key spelled so), if the vocabulary has one.
    pub fn sep(&self) -> Option<u32> {
        self.sep
    }

    /// Whether `add_sep_token` is set: a pair of texts for reranking has a separator after its query.
    pub fn add_sep(&self) -> bool {
        self.add_sep
    }

    /// The tokens that end a model's reply: EOS, EOT, EOM, and the tokens recognised by
    /// their text, such as `<|im_end|>` and `<|eot_id|>`.
    pub fn end_of_generation(&self) -> &[u32] {
        &self.end_of_generation
    }

    /// Encodes `text` to token ids.
    ///
    /// - `add_special`: add BOS and EOS where the vocabulary's settings say to.
    /// - `parse_special`: recognise CONTROL tokens such as `<|im_start|>` written in the text.
    ///   USER_DEFINED tokens are always recognised.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] if an SPM byte fallback needs a byte token the vocabulary does not have,
    /// or if the regex engine gives up on a BPE split pattern for this text (it bounds the work it does; see
    /// `src/split/pattern.rs`). [`Error::CannotTokenize`] for the inputs that have no result (see the module header).
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Result<Vec<u32>> {
        let fragments = self.carve_specials(text, parse_special);
        let mut out = Vec::new();
        // llama.cpp ends the program (GGML_ASSERT) when special tokens are asked for and the vocabulary is set to
        // add a BOS or EOS it has no id for. Here it is an error.
        if add_special && ((self.add_bos && self.bos.is_none()) || (self.add_eos && self.eos.is_none())) {
            return Err(self.cannot_tokenize(
                "the vocabulary is set to add a BOS or EOS token and has no id for it; llama.cpp stops the \
                 program here"
                    .into(),
            ));
        }
        // A WordPiece vocabulary's result with special tokens starts with BOS and ends with SEP, whatever add_bos and
        // add_sep say; llama.cpp ends the program when either id is missing.
        let wpm = matches!(self.model, Model::Wpm { .. });
        if wpm && add_special && (self.bos.is_none() || self.sep.is_none()) {
            return Err(self.cannot_tokenize(
                "a WordPiece vocabulary with no BOS or no separator id: llama.cpp stops the program here".into(),
            ));
        }
        if add_special && (self.add_bos || wpm) {
            out.extend(self.bos);
        }
        match &self.model {
            // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-vocab.cpp llm_tokenizer_ugm_session::tokenize.
            Model::Ugm(ugm) => {
                for fragment in fragments {
                    match fragment {
                        Fragment::Token(t) => out.push(t),
                        Fragment::Text(x) => self.ugm_encode(ugm, x, &mut out),
                    }
                }
            }
            // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-vocab.cpp llm_tokenizer_wpm_session::tokenize.
            Model::Wpm { lowercase, strip_accents } => {
                for fragment in fragments {
                    match fragment {
                        Fragment::Token(t) => out.push(t),
                        Fragment::Text(x) => {
                            for word in wpm_words(x, *lowercase, *strip_accents) {
                                self.wpm_word(&word, &mut out);
                            }
                        }
                    }
                }
            }
            // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-vocab.cpp llm_tokenizer_bpe_session::tokenize.
            Model::Bpe(bpe) => {
                for (i, fragment) in fragments.into_iter().enumerate() {
                    let x = match fragment {
                        Fragment::Token(t) => {
                            out.push(t);
                            continue;
                        }
                        Fragment::Text(x) => x,
                    };
                    let mut x = Cow::Borrowed(x);
                    // Only U+0020 is escaped; a tab or a line feed stays as it is.
                    if bpe.escape_whitespaces {
                        x = Cow::Owned(x.replace(' ', "\u{2581}"));
                    }
                    // `i` counts tokens too: a text that starts with a special token gets no prefix.
                    if self.prepend == Prepend::First && i == 0 && !x.starts_with('\u{2581}') {
                        x = Cow::Owned(format!("\u{2581}{x}"));
                    }
                    for word in &self.bpe_words(bpe, &x)? {
                        self.bpe_word(bpe, word, &mut out)?;
                    }
                }
            }
            // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-vocab.cpp llm_tokenizer_spm_session::tokenize.
            // Every space becomes U+2581. With add_space_prefix, a U+2581 goes before the first fragment of text and
            // before each fragment that follows a special token; the prepend scheme 'first' keeps only the one
            // before the input's first fragment, and only when that does not start with U+2581 already.
            Model::Spm => {
                let first = self.prepend == Prepend::First;
                let mut prepend = self.add_space_prefix;
                for fragment in fragments {
                    match fragment {
                        Fragment::Token(t) => {
                            out.push(t);
                            prepend = self.add_space_prefix && !first;
                        }
                        Fragment::Text(x) => {
                            let mut text = x.replace(' ', "\u{2581}");
                            if prepend && (!first || !text.starts_with('\u{2581}')) {
                                text.insert(0, '\u{2581}');
                            }
                            self.spm_merge(&text, &mut out)?;
                            prepend = false;
                        }
                    }
                }
            }
        }
        if add_special && wpm {
            out.extend(self.sep);
        }
        // WordPiece's algorithm adds no EOS, whatever add_eos_token says (a bge file's EOS is its separator).
        if add_special && self.add_eos && !wpm {
            out.extend(self.eos);
        }
        Ok(out)
    }

    /// The Unigram encoder's tables, made when the vocabulary is first used.
    fn ugm_tables<'a>(&self, ugm: &'a Ugm) -> &'a UgmTables {
        ugm.tables.get_or_init(|| {
            let mut matches = HashMap::new();
            let mut user: Vec<HashMap<u8, u32>> = vec![HashMap::new()];
            let mut lowest = f32::MAX;
            for (t, text) in self.texts.iter().enumerate() {
                let attrs = self.attrs[t];
                if attrs.has(TokenAttrs::NORMAL) {
                    lowest = lowest.min(self.scores[t]);
                }
                if attrs.has(TokenAttrs::NORMAL | TokenAttrs::USER_DEFINED | TokenAttrs::UNUSED) {
                    matches.insert(text.as_bytes().to_vec(), t as u32);
                }
                if attrs.has(TokenAttrs::USER_DEFINED) {
                    let mut node = 0usize;
                    for &byte in text.as_bytes() {
                        let next = user.len() as u32;
                        let child = *user[node].entry(byte).or_insert(next);
                        if child == next {
                            user.push(HashMap::new());
                        }
                        node = child as usize;
                    }
                }
            }
            let longest = matches.keys().map(Vec::len).max().unwrap_or(0);
            let blob = match ugm.charsmap.as_slice() {
                [a, b, c, d, ..] => u32::from_le_bytes([*a, *b, *c, *d]) as usize,
                _ => 0,
            };
            // DECISION: a vocabulary whose 256 BYTE tokens are not the 256 bytes keeps its unknown token, where llama.cpp
            // would stop at the first byte it does not find.
            let bytes = (self.attrs.iter().filter(|a| a.has(TokenAttrs::BYTE)).count() == 256)
                .then(|| (0..=255u8).map(|b| self.by_text.get(&format!("<0x{b:02X}>")).copied()).collect())
                .flatten();
            UgmTables { matches, user, longest, unk_score: lowest - 10.0, blob, bytes }
        })
    }

    /// The tokens of one fragment of text of a Unigram vocabulary (`ugm_encode`): the text normalized, then the
    /// path of the highest total score over it, with unknown characters at the lowest NORMAL score minus 10.
    fn ugm_encode(&self, ugm: &Ugm, text: &str, out: &mut Vec<u32>) {
        let tables = self.ugm_tables(ugm);
        let unk = self.unk_id;
        let data: Vec<u8> = if ugm.nfc {
            use unicode_normalization::UnicodeNormalization;
            text.nfc().collect::<String>().into_bytes()
        } else {
            text.as_bytes().to_vec()
        };
        let s = self.ugm_normalize(ugm, tables, &data);
        let n = s.len();
        if n == 0 {
            return;
        }
        // best[j] = (token, start, score sum) of the best path to byte j; None: not reached. A tie keeps the earlier.
        let none = (unk, 0usize, None::<f64>);
        let mut best = vec![none; n + 1];
        best[0] = (unk, 0, Some(0.0));
        let mut i = 0;
        while i < n {
            // unicode_len_utf8: by the high four bits.
            const UTF8_LEN: [usize; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4];
            let step = UTF8_LEN[(s[i] >> 4) as usize].min(n - i);
            let base = best[i].2.unwrap_or(0.0);
            let mut single = false;
            for j in i + 1..=n.min(i + tables.longest) {
                let Some(&t) = tables.matches.get(&s[i..j]) else { continue };
                if j - i == step {
                    single = true;
                }
                let score = if self.attrs[t as usize].has(TokenAttrs::USER_DEFINED) {
                    0.0
                } else {
                    f64::from(self.scores[t as usize])
                };
                let sum = base + score;
                if best[j].2.is_none_or(|b| sum > b) {
                    best[j] = (Some(t), i, Some(sum));
                }
            }
            // No token is exactly this character: it may be unknown.
            if !single {
                let sum = base + f64::from(tables.unk_score);
                if best[i + step].2.is_none_or(|b| sum > b) {
                    best[i + step] = (unk, i, Some(sum));
                }
            }
            i += step;
        }
        // Backtrack; a run of unknown tokens becomes one, or each its bytes.
        let mut tokens = Vec::new();
        let (mut j, mut prev_unk) = (n, false);
        loop {
            let (t, start, _) = best[j];
            match &tables.bytes {
                Some(bytes) if t == unk => tokens.extend(s[start..j].iter().rev().map(|&b| bytes[usize::from(b)])),
                _ if prev_unk && t == unk => {}
                _ => tokens.extend(t),
            }
            if start == 0 {
                break;
            }
            prev_unk = t == unk;
            j = start;
        }
        out.extend(tokens.into_iter().rev());
    }

    /// The Unigram normalisation: the charsmap's replacements, spaces escaped, extra spaces dropped.
    fn ugm_normalize(&self, ugm: &Ugm, tables: &UgmTables, data: &[u8]) -> Vec<u8> {
        let space: &[u8] = if ugm.escape_whitespaces { "\u{2581}".as_bytes() } else { b" " };
        let merge = ugm.remove_extra_whitespaces;
        let (mut out, mut prepended, mut in_word, mut i) = (Vec::new(), false, false, 0);
        while i < data.len() {
            let (replacement, used) = self.ugm_normalize_prefix(ugm, tables, data, i);
            for &c in &replacement {
                if c != 0x20 {
                    if !in_word {
                        in_word = true;
                        if (self.add_space_prefix && !prepended) || merge {
                            out.extend_from_slice(space);
                            prepended = true;
                        }
                    }
                    out.push(c);
                } else {
                    in_word = false;
                    if !merge {
                        out.extend_from_slice(space);
                    }
                }
            }
            i += used;
        }
        out
    }

    /// `ugm_normalize_prefix`: the replacement for the text at `i` and the input bytes it used.
    fn ugm_normalize_prefix(&self, ugm: &Ugm, tables: &UgmTables, data: &[u8], i: usize) -> (Vec<u8>, usize) {
        // The start of a USER_DEFINED text is kept as it is.
        let (mut k, mut node) = (0, 0usize);
        while i + k < data.len()
            && let Some(&child) = tables.user[node].get(&data[i + k])
        {
            node = child as usize;
            k += 1;
        }
        if k > 0 {
            return (data[i..i + k].to_vec(), k);
        }
        if tables.blob > 0 {
            let units = &ugm.charsmap[4..];
            let node = |x: usize| -> Option<u32> {
                // "index out of bounds in the XCDA array" is a malformed file; the walk then finds nothing.
                (x < tables.blob / 4)
                    .then(|| u32::from_le_bytes([units[4 * x], units[4 * x + 1], units[4 * x + 2], units[4 * x + 3]]))
            };
            let base = |x: usize| node(x).map(|n| ((n >> 10) as usize) << ((n & 0x200) >> 6));
            let (mut x, mut length, mut offset) = (base(0).unwrap_or(0), 0usize, 0usize);
            for (p, &c) in data.iter().enumerate().skip(i) {
                if c == 0 {
                    break;
                }
                x ^= c as usize;
                match node(x) {
                    // LCHECK: a child of the previous node.
                    Some(n) if n & 0x8000_00FF == u32::from(c) => {
                        let leaf = (n >> 8) & 1 == 1;
                        x ^= base(x).unwrap_or(0);
                        if leaf {
                            length = p - i + 1;
                            offset = node(x).map_or(0, |n| (n & 0x7FFF_FFFF) as usize);
                        }
                    }
                    _ => break,
                }
            }
            if length > 0 {
                let replacements = &ugm.charsmap[4 + tables.blob..];
                if let Some(end) = replacements.get(offset..).and_then(|r| r.iter().position(|&b| b == 0)) {
                    return (replacements[offset..offset + end].to_vec(), length);
                }
            }
        }
        match utf8_seq_len(data, i) {
            0 => (vec![0xEF, 0xBF, 0xBD], 1),
            k => (data[i..i + k].to_vec(), k),
        }
    }

    /// The tokens of one word of a WordPiece vocabulary: the word with U+2581 in front, matched greedily, the longest
    /// token first, on bytes. A place where nothing matches makes the whole word the unknown token.
    fn wpm_word(&self, word: &str, out: &mut Vec<u32>) {
        let bytes = format!("\u{2581}{word}").into_bytes();
        let mut found = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            // From the longest piece that can be a token down (llama.cpp tries from the end of the word, which
            // finds the same token, but takes time cubic in a word's length).
            let last = bytes.len().min(i.saturating_add(self.longest));
            let token = (i + 1..=last).rev().find_map(|j| {
                std::str::from_utf8(&bytes[i..j]).ok().and_then(|text| self.by_text.get(text)).map(|&t| (t, j))
            });
            match token {
                Some((t, j)) => {
                    found.push(t);
                    i = j;
                }
                None => {
                    out.extend(self.unk_id);
                    return;
                }
            }
        }
        out.extend(found);
    }

    /// The error for a text that has no result.
    fn cannot_tokenize(&self, detail: String) -> Error {
        Error::CannotTokenize { path: self.path.clone(), detail }
    }

    /// Cuts one fragment of text into the words that are then merged: the
    /// split of the pre type, with the step three pre types add before or after it.
    fn bpe_words(&self, bpe: &Bpe, x: &str) -> Result<Vec<String>> {
        // Four pre types change the text before it is cut.
        let x: Cow<str> = match bpe.pre_type {
            // RAON: the fragment is normalised to NFC, whatever tokenizer.ggml.normalizer.nfc says.
            "RAON" => {
                use unicode_normalization::UnicodeNormalization;
                Cow::Owned(x.nfc().collect())
            }
            // NEMOTRON_3_5_EMBD: a U+200C straight after '[' or '<' is removed.
            "NEMOTRON_3_5_EMBD" => Cow::Owned(x.replace("[\u{200C}", "[").replace("<\u{200C}", "<")),
            // SOPRANO: each run of white space becomes one U+0020 and the rest is lower-cased (U+0130 becomes 'i' and
            // U+0307).
            "SOPRANO" => {
                let mut y = String::with_capacity(x.len());
                let mut in_space = false;
                for c in x.chars() {
                    if super::split::is_llama_whitespace(c) {
                        if !in_space {
                            y.push(' ');
                        }
                        in_space = true;
                    } else {
                        match c {
                            '\u{0130}' => y.push_str("i\u{0307}"),
                            c => y.push(super::split::lower(c)),
                        }
                        in_space = false;
                    }
                }
                Cow::Owned(y)
            }
            _ => Cow::Borrowed(x),
        };
        let words = bpe.splitter.split(&x).map_err(|why| Error::Unsupported {
            path: self.path.clone(),
            detail: format!("splitting the text into words for pre-tokenizer type {}: {why}", bpe.pre_type),
        })?;
        if self.prepend != Prepend::Always {
            return Ok(words);
        }
        // With the scheme 'always', a word that does not start with U+2581 gets one, and is cut before each later
        // U+2581; a word of newlines alone is left as it is.
        let mut out = Vec::with_capacity(words.len());
        for word in words {
            if word.bytes().all(|b| b == b'\n') {
                out.push(word);
                continue;
            }
            let word = if word.starts_with('\u{2581}') { word } else { format!("\u{2581}{word}") };
            let mut start = 0;
            while start < word.len() {
                // The mark is three bytes long, so the search starts after the one at `start`.
                let end = word[start + 3..].find('\u{2581}').map_or(word.len(), |i| start + 3 + i);
                out.push(word[start..end].to_owned());
                start = end;
            }
        }
        Ok(out)
    }

    /// Splits `text` around every occurrence of a special token, each candidate in turn, longest first.
    fn carve_specials<'a>(&self, text: &'a str, parse_special: bool) -> Vec<Fragment<'a>> {
        let mut fragments = if text.is_empty() { Vec::new() } else { vec![Fragment::Text(text)] };
        for &t in &self.specials {
            let attrs = self.attrs[t as usize];
            if !parse_special && attrs.has(TokenAttrs::CONTROL | TokenAttrs::UNKNOWN) {
                continue;
            }
            let needle = self.texts[t as usize].as_str();
            let mut next = Vec::with_capacity(fragments.len());
            for fragment in fragments {
                let Fragment::Text(s) = fragment else {
                    next.push(fragment);
                    continue;
                };
                let mut pos = 0;
                while let Some(found) = s[pos..].find(needle) {
                    let start = pos + found;
                    // LSTRIP drops the whitespace that ends
                    // the text before the token; RSTRIP the whitespace that follows the token.
                    let mut left = &s[pos..start];
                    if attrs.has(TokenAttrs::LSTRIP) {
                        left = left.trim_end_matches(STRIPPED);
                    }
                    if !left.is_empty() {
                        next.push(Fragment::Text(left));
                    }
                    next.push(Fragment::Token(t));
                    pos = start + needle.len();
                    if attrs.has(TokenAttrs::RSTRIP) {
                        pos = s.len() - s[pos..].trim_start_matches(STRIPPED).len();
                    }
                }
                if pos < s.len() {
                    next.push(Fragment::Text(&s[pos..]));
                }
            }
            fragments = next;
        }
        fragments
    }

    /// BPE-merges one word from the splitter: repeatedly merge the adjacent
    /// pair with the lowest rank, leftmost on a tie, until no pair has a rank.
    fn bpe_word(&self, bpe: &Bpe, word: &str, out: &mut Vec<u32>) -> Result<()> {
        if bpe.ignore_merges
            && let Some(&id) = self.by_text.get(word)
        {
            out.push(id);
            return Ok(());
        }
        // For GEMMA4, a word of line feeds only that is a
        // vocabulary entry is emitted whole. Gemma's vocabulary has a token for each run length of
        // line feeds and no merges that build them.
        if matches!(bpe.pre_type, "GEMMA4" | "MMBERT")
            && word.bytes().all(|b| b == b'\n')
            && let Some(&id) = self.by_text.get(word)
        {
            out.push(id);
            return Ok(());
        }
        // llama.cpp ends the program (GGML_ASSERT in find_bpe_rank) on a word of two or more characters that holds a
        // U+0020. Only words kept as raw UTF-8 with spaces not escaped can be such a word: the SOPRANO and
        // WHITESPACE pre types.
        // DECISION: an error for this text, and no tokens. llama.cpp gives no result here to agree
        // with. Carrying on past the check (as an early version of this code did) returned ids that
        // were compared with nothing; an error can be seen, and can be
        // relaxed if a real model ever needs it. Unlike llama.cpp, the program goes on: a library
        // must not end its host.
        if word.contains(' ') && word.chars().nth(1).is_some() {
            return Err(self.cannot_tokenize(format!(
                "with the {} pre-tokenizer a run of whitespace that holds a space is a word of its own, and \
                 llama.cpp stops the program on such a word",
                bpe.pre_type
            )));
        }
        // The pair of lowest rank merges first, the leftmost on a tie.
        let mut symbols: Vec<String> = word.chars().map(String::from).collect();
        let mut key = String::new();
        crate::merge::merge(&mut symbols, |left, right| {
            key.clear();
            key.push_str(left);
            key.push('\0');
            key.push_str(right);
            bpe.ranks.get(&key).map(|&rank| (rank, format!("{left}{right}")))
        });
        for symbol in symbols {
            if let Some(&id) = self.by_text.get(&symbol) {
                out.push(id);
                continue;
            }
            // For SOPRANO a merged symbol that is not in the vocabulary becomes the UNK id, with no fallback to
            // bytes; llama.cpp gives -1 when there is no UNK id, and its detokenize throws on that.
            // DECISION: without an UNK id this is an error, for the reason given above: a token id
            // of -1 is not a result.
            if bpe.pre_type == "SOPRANO" {
                let unk = bpe.unk.ok_or_else(|| {
                    self.cannot_tokenize(format!(
                        "{symbol:?} is not in the vocabulary, and the vocabulary has no unknown token to stand \
                         for it"
                    ))
                })?;
                out.push(unk);
                continue;
            }
            // A merged symbol that is not in the vocabulary
            // falls back to one token per byte of its UTF-8 form, and a byte without a token is
            // dropped silently. How a byte token is spelled depends on the pre type.
            for b in symbol.bytes() {
                let id = if bpe.splitter.byte_encode() {
                    // The key is the raw byte. Token texts here are valid UTF-8, in which a byte of
                    // 0x80 or above never stands alone, so only ASCII bytes can match.
                    if b.is_ascii() { self.by_text.get(char::from(b).encode_utf8(&mut [0; 4]) as &str) } else { None }
                } else {
                    // SentencePiece's spelling, with upper-case hex digits.
                    self.by_text.get(&format!("<0x{b:02X}>"))
                };
                out.extend(id);
            }
        }
        Ok(())
    }

    /// SentencePiece-style merge of one fragment.
    fn spm_merge(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut symbols: Vec<String> = text.chars().map(String::from).collect();
        // rev_merge: what each merged text was made from, written when the pair is queued; the last write wins.
        let mut pairs: HashMap<String, (String, String)> = HashMap::new();
        // The pair whose merged text has the highest score merges first, the leftmost on a tie.
        crate::merge::merge(&mut symbols, |left, right| {
            let joined = format!("{left}{right}");
            let &id = self.by_text.get(&joined)?;
            pairs.insert(joined.clone(), (left.clone(), right.clone()));
            Some((Higher(self.scores[id as usize]), joined))
        });
        for symbol in &symbols {
            self.resegment(symbol, &pairs, out)?;
        }
        Ok(())
    }

    /// Emits `symbol` as tokens: itself if it is in the vocabulary, else the pair it was merged from,
    /// else its bytes as `<0xNN>` tokens.
    fn resegment(&self, symbol: &str, pairs: &HashMap<String, (String, String)>, out: &mut Vec<u32>) -> Result<()> {
        if let Some(&id) = self.by_text.get(symbol) {
            out.push(id);
            return Ok(());
        }
        if let Some((left, right)) = pairs.get(symbol) {
            self.resegment(left, pairs, out)?;
            return self.resegment(right, pairs, out);
        }
        for b in symbol.bytes() {
            let hex = format!("<0x{b:02X}>");
            // Without a `<0xNN>` token, the raw one-byte string is looked
            // up, which is the empty string for a zero byte. As in bpe_word, only ASCII can match.
            let raw = match b {
                0 => self.by_text.get(""),
                1..=0x7F => self.by_text.get(char::from(b).encode_utf8(&mut [0; 4]) as &str),
                _ => None,
            };
            match self.by_text.get(&hex).or(raw) {
                Some(&id) => out.push(id),
                None => {
                    return Err(Error::Unsupported {
                        path: self.path.clone(),
                        detail: format!("byte 0x{b:02X} has no token in this vocabulary (llama.cpp throws here too)"),
                    });
                }
            }
        }
        Ok(())
    }

    /// Turns ids back into text bytes.
    ///
    /// - `remove_special`: drop a leading BOS and trailing EOS that encoding would have added.
    /// - `unparse_special`: include the text of CONTROL and UNKNOWN tokens.
    ///
    /// The result is bytes, because a byte-level token can end in the middle of a UTF-8 character.
    pub fn decode(&self, ids: &[u32], remove_special: bool, unparse_special: bool) -> Vec<u8> {
        self.decode_keeping(ids, remove_special, unparse_special, &[])
    }

    /// [`GgufTokenizer::decode`], with the tokens `kept` given as their text whatever `unparse_special` says.
    #[doc(hidden)]
    pub fn decode_keeping(&self, ids: &[u32], remove_special: bool, unparse_special: bool, kept: &[u32]) -> Vec<u8> {
        let mut ids = ids;
        let mut remove_space = self.add_space_prefix;
        if remove_special && self.add_bos && ids.first().is_some_and(|&t| Some(t) == self.bos) {
            remove_space = false;
            ids = &ids[1..];
        }
        if remove_special && self.add_eos && ids.last().is_some_and(|&t| Some(t) == self.eos) {
            ids = &ids[..ids.len() - 1];
        }
        // With prepend_scheme 'first', encoding put a U+2581 before the text, which decodes to a
        // space the text never had; it is taken off the first token that prints anything.
        // For BPE, and for SPM from llama.cpp f6d944f6d5d3.
        let mut first_space = matches!(self.model, Model::Bpe(_) | Model::Spm) && self.prepend == Prepend::First;
        let mut out = Vec::new();
        for &t in ids {
            let unparse_special = unparse_special || kept.contains(&t);
            out.extend(self.piece(t, remove_space || first_space, unparse_special));
            remove_space = false;
            let attrs = self.attrs.get(t as usize).copied().unwrap_or(TokenAttrs::NORMAL);
            if unparse_special || !attrs.has(TokenAttrs::UNKNOWN | TokenAttrs::CONTROL) {
                first_space = false;
            }
        }
        if self.clean_spaces { clean_spaces(&out) } else { out }
    }

    /// The bytes of one token on its own, a special token as its text, with no leading space stripped: what a
    /// grammar reads a token as.
    pub fn token_piece(&self, id: u32) -> Vec<u8> {
        self.piece(id, false, true)
    }

    /// The bytes of one token. The attributes are asked about in a fixed
    /// order: a token that is both NORMAL and CONTROL is treated as CONTROL.
    fn piece(&self, t: u32, lstrip: bool, special: bool) -> Vec<u8> {
        let (Some(&attrs), Some(text)) = (self.attrs.get(t as usize), self.texts.get(t as usize)) else {
            return Vec::new();
        };
        let hidden = TokenAttrs::UNKNOWN | TokenAttrs::CONTROL;
        let bytes: Vec<u8> = if !special && attrs.has(hidden) {
            Vec::new()
        } else if attrs.has(hidden | TokenAttrs::USER_DEFINED) {
            text.as_bytes().to_vec()
        } else if attrs.has(TokenAttrs::NORMAL) {
            match &self.model {
                // A NORMAL token of a SOPRANO vocabulary gives its text as it is stored.
                Model::Bpe(bpe) if bpe.pre_type == "SOPRANO" => text.as_bytes().to_vec(),
                // A WordPiece vocabulary is detokenised like a SentencePiece one: U+2581 becomes a space.
                Model::Spm | Model::Wpm { .. } | Model::Ugm(_) => text.replace('\u{2581}', " ").into_bytes(),
                // With escape_whitespaces the text is raw
                // UTF-8 with U+2581 for a space, as in SPM.
                Model::Bpe(bpe) if bpe.escape_whitespaces => text.replace('\u{2581}', " ").into_bytes(),
                // Otherwise every character stands for one byte (the GPT-2 table), and a character
                // outside the table is written out as a marker.
                Model::Bpe(_) => {
                    let mut out = Vec::new();
                    for c in text.chars() {
                        match bytes::char_to_byte(c) {
                            Some(b) => out.push(b),
                            None => {
                                out.extend(b"[UNK_BYTE_0x");
                                out.extend(
                                    c.to_string().bytes().map(|b| format!("{b:02x}")).collect::<String>().bytes(),
                                );
                                out.extend(text.bytes());
                                out.push(b']');
                            }
                        }
                    }
                    out
                }
            }
        } else if attrs.has(TokenAttrs::BYTE) {
            token_to_byte(text).map(|b| vec![b]).unwrap_or_default()
        } else {
            Vec::new()
        };
        if lstrip && bytes.first() == Some(&b' ') { bytes[1..].to_vec() } else { bytes }
    }
}

/// The byte a BYTE token stands for. Its text is normally `<0xNN>`.
///
/// The two characters at offset 3 of the text are read as hex as C's `strtol` reads them, and the `<0x` and `>`
/// around them are not checked. `strtol` skips leading whitespace, takes an optional sign and an optional `0x`,
/// reads hex digits until something else, gives 0 when there are none, and the result is cut to 8 bits.
///
/// DECISION: `None`, and so no bytes, for a text shorter than three bytes:
/// decoding cannot fail, and such a token has no byte to give.
fn token_to_byte(text: &str) -> Option<u8> {
    let raw = text.as_bytes();
    if raw.len() < 3 {
        return None;
    }
    let mut s = &raw[3..raw.len().min(5)];
    while let [b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r', rest @ ..] = s {
        s = rest;
    }
    let negative = s.first() == Some(&b'-');
    if let [b'+' | b'-', rest @ ..] = s {
        s = rest;
    }
    if let [b'0', b'x' | b'X', rest @ ..] = s {
        s = rest;
    }
    let mut value: i32 = 0;
    for &c in s {
        let Some(digit) = char::from(c).to_digit(16) else { break };
        value = value * 16 + digit as i32;
    }
    Some((if negative { -value } else { value }) as u8)
}

/// A piece of the input: plain text still to tokenise, or a special token already found.
#[derive(Debug, Clone, Copy)]
enum Fragment<'a> {
    Text(&'a str),
    Token(u32),
}

/// The BOS and EOS id a `gpt2` vocabulary starts from before the keys are read.
const BPE_DEFAULT_BOS_EOS: u32 = 11;

/// Reads `tokenizer.ggml.merges` ("left right" strings) into ranks: a merge's rank is its index.
fn parse_merges(metadata: &Metadata) -> std::result::Result<HashMap<String, u32>, String> {
    let Some(ArrayValue::String(merges)) = metadata.get("tokenizer.ggml.merges").and_then(TypedValue::as_array) else {
        return Err("tokenizer.ggml.merges is missing or not an array of strings".into());
    };
    let mut ranks = HashMap::with_capacity(merges.len());
    for (rank, merge) in merges.iter().enumerate() {
        // A merges entry is cut at the first space after its first character; one with no such space is a pair of
        // two empty strings.
        //
        // The search is over bytes, from byte 1: byte 1 may fall inside a multi-byte first character
        // such as '\u{120}', and a space byte is always a character boundary. A first symbol that is
        // itself a space is still split correctly.
        let split = merge.as_bytes().iter().skip(1).position(|&b| b == b' ').map(|i| i + 1);
        // The pair of two empty strings has the key "\0". No two symbols of a word are both empty,
        // so that entry never merges anything; it is kept so that the ranks are those of llama.cpp.
        let (left, right) = split.map_or(("", ""), |split| (&merge[..split], &merge[split + 1..]));
        // When a pair is listed twice, the first rank stays.
        ranks.entry(format!("{left}\0{right}")).or_insert(rank as u32);
    }
    Ok(ranks)
}

/// The length in bytes of the UTF-8 sequence that starts at `i`, or 0 when there is none (a bad lead or continuation
/// byte, a truncated or overlong sequence, a value past U+10FFFF). Surrogates count as characters.
fn utf8_seq_len(data: &[u8], i: usize) -> usize {
    let b = data[i];
    if b < 0x80 {
        return 1;
    }
    let k = if b & 0xE0 == 0xC0 {
        2
    } else if b & 0xF0 == 0xE0 {
        3
    } else if b & 0xF8 == 0xF0 {
        4
    } else {
        return 0;
    };
    if i + k > data.len() || data[i + 1..i + k].iter().any(|&x| x & 0xC0 != 0x80) {
        return 0;
    }
    let mut cp = u32::from(b & (0xFF >> (k + 1)));
    for &x in &data[i + 1..i + k] {
        cp = (cp << 6) | u32::from(x & 0x3F);
    }
    // Overlong forms are rejected; surrogates are accepted.
    if [0x80u32, 0x800, 0x10000][k - 2] <= cp && cp <= 0x10FFFF { k } else { 0 }
}

/// The words of a text for a WordPiece vocabulary.
///
/// With `strip_accents`, each code point is first replaced by the first code
/// point of its canonical decomposition, and marks (category M) are dropped. Whitespace ends a word. U+0000, U+FFFD and
/// control code points (Cc, Cf, Co, Cs) are dropped. With `lowercase` each remaining code point takes its lowercase. A
/// punctuation code point (P), an ASCII symbol (S below U+007F) or a code point in one of eight CJK ranges is a word
/// of its own; the sixth CJK range starts at U+2B920 here, where the Unicode block starts at U+2B820.
fn wpm_words(text: &str, lowercase: bool, strip_accents: bool) -> Vec<String> {
    use unicode_general_category::{GeneralCategory as C, get_general_category};
    const CJK: [(u32, u32); 8] = [
        (0x4E00, 0x9FFF),
        (0x3400, 0x4DBF),
        (0x20000, 0x2A6DF),
        (0x2A700, 0x2B73F),
        (0x2B740, 0x2B81F),
        (0x2B920, 0x2CEAF),
        (0xF900, 0xFAFF),
        (0x2F800, 0x2FA1F),
    ];
    let mut words = vec![String::new()];
    for original in text.chars() {
        let mut c = original;
        if strip_accents {
            // The first code point of the canonical decomposition, and no other.
            let mut first = None;
            unicode_normalization::char::decompose_canonical(c, |d| {
                first.get_or_insert(d);
            });
            c = first.unwrap_or(c);
        }
        let category = get_general_category(c);
        if super::split::is_llama_whitespace(c) {
            if words.last().is_some_and(|w| !w.is_empty()) {
                words.push(String::new());
            }
            continue;
        }
        let control = matches!(category, C::Control | C::Format | C::PrivateUse | C::Surrogate);
        if c == '\0' || c == '\u{FFFD}' || control {
            continue;
        }
        if strip_accents && matches!(category, C::NonspacingMark | C::SpacingMark | C::EnclosingMark) {
            continue;
        }
        let cp = u32::from(c);
        let c = if lowercase { super::split::lower(c) } else { c };
        let punct = matches!(
            category,
            C::ConnectorPunctuation
                | C::DashPunctuation
                | C::OpenPunctuation
                | C::ClosePunctuation
                | C::InitialPunctuation
                | C::FinalPunctuation
                | C::OtherPunctuation
        );
        let symbol = matches!(category, C::MathSymbol | C::CurrencySymbol | C::ModifierSymbol | C::OtherSymbol);
        if punct || (cp < 0x7F && symbol) || CJK.iter().any(|&(a, b)| (a..=b).contains(&cp)) {
            if words.last().is_some_and(|w| !w.is_empty()) {
                words.push(String::new());
            }
            if let Some(last) = words.last_mut() {
                last.push(c);
            }
            words.push(String::new());
        } else if let Some(last) = words.last_mut() {
            last.push(c);
        }
    }
    words.retain(|w| !w.is_empty());
    words
}

/// A score that comes first in a merge queue when it is higher. Two scores that compare equal (0.0 and -0.0 too)
/// are a tie.
struct Higher(f32);

impl PartialEq for Higher {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for Higher {}

impl PartialOrd for Higher {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Higher {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.0.partial_cmp(&self.0).unwrap_or(std::cmp::Ordering::Equal)
    }
}

/// Undoes the spaces a tokenizer put before punctuation and contractions.
fn clean_spaces(text: &[u8]) -> Vec<u8> {
    let mut out = text.to_vec();
    for (pattern, replacement) in [(&b" ?"[..], &b"?"[..]), (b" !", b"!"), (b" .", b"."), (b" ,", b",")] {
        out = replace_bytes(&out, pattern, replacement);
    }
    out = replace_bytes(&out, b" ' ", b"'");
    for suffix in [&b"'s"[..], b"'m", b"'re", b"'ve"] {
        let mut pattern = vec![b' '];
        pattern.extend_from_slice(suffix);
        out = replace_bytes(&out, &pattern, suffix);
    }
    out
}

/// Replaces every non-overlapping occurrence of `pattern`, left to right, as Python's bytes.replace.
fn replace_bytes(haystack: &[u8], pattern: &[u8], replacement: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(haystack.len());
    let mut i = 0;
    while i < haystack.len() {
        if haystack[i..].starts_with(pattern) {
            out.extend_from_slice(replacement);
            i += pattern.len();
        } else {
            out.push(haystack[i]);
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    /// The words of WordPiece: lower-cased, accents taken off, punctuation and ASCII symbols and CJK
    /// characters each a word of their own, whitespace and control characters gone.
    #[test]
    fn wordpiece_words_are_cut_as_llama_cpp_cuts_them() {
        let words = |text: &str, lowercase, strip| super::wpm_words(text, lowercase, strip);
        assert_eq!(words("Hello, World! Café", true, true), ["hello", ",", "world", "!", "cafe"]);
        assert_eq!(words("Hello, World! Café", false, false), ["Hello", ",", "World", "!", "Café"]);
        assert_eq!(words("a+b=c", true, true), ["a", "+", "b", "=", "c"]);
        assert_eq!(words("日本語 text\u{200B}\ttab", true, true), ["日", "本", "語", "text", "tab"]);
        assert_eq!(words("  \n ", true, true), Vec::<String>::new());
        // A decomposition keeps only its first code point; the marks go.
        assert_eq!(words("ñandú", true, true), ["nandu"]);
    }
    use super::*;

    fn strings<const N: usize>(texts: [&str; N]) -> TypedValue {
        TypedValue::Array(ArrayValue::String(texts.map(String::from).to_vec()))
    }

    fn string(text: &str) -> TypedValue {
        TypedValue::String(text.into())
    }

    fn load(metadata: &Metadata) -> Result<GgufTokenizer> {
        GgufTokenizer::from_metadata(metadata, Path::new("t.gguf"))
    }

    /// A byte-level vocabulary of 19 tokens: "Hello" is 11, "\u{120}world" (" world") is 16, and the
    /// CONTROL token `<|end|>` is 17.
    fn bpe_vocab() -> Metadata {
        let tokens = [
            "H", "e", "l", "o", "Ġ", "w", "r", "d", "He", "ll", "Hell", "Hello", "Ġw", "or", "Ġwor", "ld", "Ġworld",
            "<|end|>", "!",
        ];
        let merges = ["H e", "l l", "He ll", "Hell o", "Ġ w", "o r", "Ġw or", "l d", "Ġwor ld"];
        let mut types = vec![1i32; tokens.len()];
        types[17] = 3; // <|end|> is CONTROL
        let mut m = Metadata::new();
        m.insert("tokenizer.ggml.model".into(), string("gpt2"));
        m.insert("tokenizer.ggml.pre".into(), string("qwen2"));
        m.insert("tokenizer.ggml.tokens".into(), strings(tokens));
        m.insert("tokenizer.ggml.token_type".into(), TypedValue::Array(ArrayValue::I32(types)));
        m.insert("tokenizer.ggml.merges".into(), strings(merges));
        m.insert("tokenizer.ggml.eos_token_id".into(), TypedValue::U32(17));
        m
    }

    /// A Unigram vocabulary: `<unk>` is 2, `</s>` is the end token 1, and the pieces carry scores.
    fn ugm_vocab(extra: &[(&str, f32)]) -> Metadata {
        let mut tokens = vec!["<pad>".to_string(), "</s>".to_string(), "<unk>".to_string()];
        let mut scores = vec![0.0f32; 3];
        let mut types = vec![3i32, 3, 2];
        for (text, score) in extra {
            tokens.push((*text).to_string());
            scores.push(*score);
            types.push(1);
        }
        let mut m = Metadata::new();
        m.insert("tokenizer.ggml.model".into(), string("t5"));
        m.insert("tokenizer.ggml.add_space_prefix".into(), TypedValue::Bool(true));
        m.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(tokens)));
        m.insert("tokenizer.ggml.scores".into(), TypedValue::Array(ArrayValue::F32(scores)));
        m.insert("tokenizer.ggml.token_type".into(), TypedValue::Array(ArrayValue::I32(types)));
        m
    }

    /// The best path wins, not the longest piece: "\u{2581}ab" + "c" (-1 + -1) beats "\u{2581}a" + "bc" (-3 + -1), and an unknown
    /// character costs the lowest score minus 10; a run of unknowns is one token.
    #[test]
    fn unigram_takes_the_best_scoring_path() {
        let m = ugm_vocab(&[("\u{2581}ab", -1.0), ("c", -1.0), ("\u{2581}a", -2.0), ("bc", -2.0), ("\u{2581}", -5.0)]);
        let tok = load(&m).unwrap();
        // ids: 3 = "\u{2581}ab", 4 = "c", 5 = "\u{2581}a", 6 = "bc", 7 = "\u{2581}". Spaces are escaped, and the end token is added.
        assert_eq!(tok.encode("abc", true, false).unwrap(), [3, 4, 1]);
        // Two characters nothing matches: one unknown for the run, after the prefix "\u{2581}".
        assert_eq!(tok.encode("xy", false, false).unwrap(), [7, 2]);
        // The prefix space is dropped on the way back, as for SentencePiece.
        assert_eq!(tok.decode(&[3, 4], false, false), b"abc");
        // A space is U+2581, a token of its own here, and a word starts with one only after it.
        assert_eq!(tok.encode("c c", false, false).unwrap(), [7, 4, 7, 4]);
    }

    /// With a token for each byte, what no piece matches is written in bytes, every character of it.
    #[test]
    fn unigram_writes_unknown_text_in_bytes_where_it_can() {
        let mut m = ugm_vocab(&[]);
        let bytes = |m: &mut Metadata, count: usize| {
            let tokens = ["<pad>", "</s>", "<unk>", "\u{2581}", "c"].map(str::to_owned).into_iter();
            let tokens = tokens.chain((0..count).map(|b| format!("<0x{b:02X}>"))).collect();
            let scores = [0.0, 0.0, 0.0, -5.0, -1.0].into_iter().chain(vec![0.0; count]).collect();
            let types = [3, 3, 2, 1, 1].into_iter().chain(vec![6; count]).collect();
            m.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(tokens)));
            m.insert("tokenizer.ggml.scores".into(), TypedValue::Array(ArrayValue::F32(scores)));
            m.insert("tokenizer.ggml.token_type".into(), TypedValue::Array(ArrayValue::I32(types)));
        };
        let mut fewer = m.clone();
        bytes(&mut fewer, 255);
        assert_eq!(load(&fewer).unwrap().encode("x\u{e9}c", false, false).unwrap(), [3, 2, 4]);
        bytes(&mut m, 256);
        let tok = load(&m).unwrap();
        let ids = tok.encode("x\u{e9}c", false, false).unwrap();
        assert_eq!(ids, [3, 5 + 0x78, 5 + 0xC3, 5 + 0xA9, 4]);
        assert_eq!(tok.decode(&ids, false, false), "x\u{e9}c".as_bytes());
    }

    #[test]
    fn bpe_merges_and_specials() {
        let tok = load(&bpe_vocab()).unwrap();
        assert_eq!(tok.encode("Hello world", false, false).unwrap(), [11, 16]);
        // Without parse_special, <|end|> is plain text; with it, one token.
        assert_eq!(tok.encode("Hello<|end|>", false, true).unwrap(), [11, 17]);
        assert_ne!(tok.encode("Hello<|end|>", false, false).unwrap(), [11, 17]);
        assert_eq!(tok.decode(&[11, 16, 18], false, false), b"Hello world!");
        assert_eq!(tok.decode(&[11, 17], false, false), b"Hello");
        assert_eq!(tok.decode(&[11, 17], false, true), b"Hello<|end|>");
        // <|end|> is on the end-of-generation list, which leaves it CONTROL.
        assert_eq!(tok.token_attrs(17), Some(TokenAttrs::CONTROL));
        assert_eq!(tok.token_kind(17), Some(TokenKind::Control));
        assert_eq!(tok.token_kind(11), Some(TokenKind::Normal));
        assert_eq!(format!("{:?}", TokenAttrs::NORMAL | TokenAttrs::CONTROL), "NORMAL|CONTROL");
    }

    /// `bpe_vocab` with the texts of the given ids replaced.
    fn with_texts(changes: &[(usize, &str)]) -> Metadata {
        let mut m = bpe_vocab();
        let Some(TypedValue::Array(ArrayValue::String(tokens))) = m.get("tokenizer.ggml.tokens") else {
            unreachable!("bpe_vocab has a token list")
        };
        let mut tokens = tokens.clone();
        for &(id, text) in changes {
            tokens[id] = text.into();
        }
        m.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(tokens)));
        m
    }

    #[test]
    fn empty_texts_are_renamed_and_repeated_texts_refused() {
        // Two empty entries get different names, so they load.
        let tok = load(&with_texts(&[(7, ""), (18, "")])).unwrap();
        assert_eq!(tok.decode(&[7, 18], false, false), b"[EMPTY_7][EMPTY_18]");
        // A repeated text is refused, and so is an empty entry beside its own replacement name.
        for changes in [&[(18, "d")][..], &[(7, ""), (18, "[EMPTY_7]")][..]] {
            let error = load(&with_texts(changes)).unwrap_err();
            assert!(error.to_string().contains("have the same text"), "{error}");
        }
    }

    #[test]
    fn the_pre_name_sets_the_flags_and_keys_override_them() {
        // 'qwen2': no BOS, and clean_spaces off; 'llama-bpe': BOS, ignore_merges, clean_spaces on.
        let mut m = bpe_vocab();
        m.insert("tokenizer.ggml.bos_token_id".into(), TypedValue::U32(18));
        let qwen = load(&m).unwrap();
        assert!(!qwen.add_bos());
        assert_eq!(qwen.decode(&[11, 4, 18], false, false), b"Hello !");
        m.insert("tokenizer.ggml.pre".into(), string("llama-bpe"));
        let llama = load(&m).unwrap();
        assert_eq!(llama.encode("Hello", true, false).unwrap(), [18, 11]);
        assert_eq!(llama.decode(&[11, 4, 18], false, false), b"Hello!");
        // The keys are read after the pre name.
        m.insert("tokenizer.ggml.add_bos_token".into(), TypedValue::Bool(false));
        m.insert("tokenizer.ggml.clean_spaces".into(), TypedValue::Bool(false));
        let keyed = load(&m).unwrap();
        assert_eq!(keyed.encode("Hello", true, false).unwrap(), [11]);
        assert_eq!(keyed.decode(&[11, 4, 18], false, false), b"Hello !");
    }

    #[test]
    fn an_absent_pre_is_the_default_type_with_a_warning() {
        let mut m = bpe_vocab();
        m.remove("tokenizer.ggml.pre");
        let tok = load(&m).unwrap();
        assert!(tok.warnings().iter().any(|w| w.message.contains("DEFAULT")), "{:?}", tok.warnings());
        assert_eq!(tok.encode("Hello world", false, false).unwrap(), [11, 16]);
        // The key written out as 'default' is the same pre type, without the warning.
        m.insert("tokenizer.ggml.pre".into(), string("default"));
        assert!(load(&m).unwrap().warnings().is_empty());
    }

    #[test]
    fn prepend_scheme_always_marks_every_bpe_word() {
        // From llama.cpp f6d944f6d5d3: 'always' is accepted for any BPE pre type.
        let mut m = bpe_vocab();
        m.insert("tokenizer.ggml.metaspace.prepend_scheme".into(), string("always"));
        let tok = load(&m).unwrap();
        assert_eq!(tok.prepend, Prepend::Always);
        // A key overrides what the pre type sets.
        let mut m = raw_vocab("mmbert");
        m.insert("tokenizer.ggml.metaspace.prepend_scheme".into(), string("never"));
        assert_eq!(load(&m).unwrap().prepend, Prepend::Never);
        assert_eq!(load(&raw_vocab("mmbert")).unwrap().prepend, Prepend::Always);
    }

    #[test]
    fn what_cannot_be_tokenised_is_refused_when_loading() {
        let refused = |key: &str, value: &str| {
            let mut m = bpe_vocab();
            m.insert(key.into(), string(value));
            load(&m).unwrap_err()
        };
        // A name llama.cpp does not know.
        assert!(matches!(refused("tokenizer.ggml.pre", "no-such-pre"), Error::Unsupported { .. }));
        for model in ["whitespace", "hybriddna", "rwkv"] {
            assert!(matches!(refused("tokenizer.ggml.model", model), Error::Unsupported { .. }), "{model}");
        }
        let scheme = "tokenizer.ggml.metaspace.prepend_scheme";
        assert!(matches!(refused(scheme, "sometimes"), Error::Malformed { .. }));
        let mut m = bpe_vocab();
        m.remove("tokenizer.ggml.merges");
        assert!(matches!(load(&m).unwrap_err(), Error::Malformed { .. }));
    }

    #[test]
    fn every_pre_name_of_the_table_loads() {
        for pre in &crate::generated::pre::PRE {
            let mut m = bpe_vocab();
            m.insert("tokenizer.ggml.pre".into(), string(pre.name));
            if let Err(error) = load(&m) {
                panic!("{}: {error}", pre.name);
            }
        }
    }

    #[test]
    fn special_ids_have_llama_cpps_defaults() {
        // No BOS key: a gpt2 vocabulary starts from id 11 for BOS and EOS; the EOS key overrides.
        let tok = load(&bpe_vocab()).unwrap();
        assert_eq!((tok.bos(), tok.eos()), (Some(11), Some(17)));
        // A key outside the vocabulary is ignored with a warning, and the default stays.
        let mut m = bpe_vocab();
        m.insert("tokenizer.ggml.bos_token_id".into(), TypedValue::U32(999));
        m.insert("tokenizer.ggml.eos_token_id".into(), TypedValue::U32(19));
        let tok = load(&m).unwrap();
        assert_eq!((tok.bos(), tok.eos()), (Some(11), Some(11)));
        assert_eq!(
            tok.warnings().iter().filter(|w| w.rule == Some(crate::rules::GGUF_SPECIAL_TOKEN_IDS.id)).count(),
            2
        );
        // A default outside the vocabulary is disabled: ten tokens have no id 11.
        let mut m = gemma_vocab();
        m.insert("tokenizer.ggml.model".into(), string("gpt2"));
        m.remove("tokenizer.ggml.bos_token_id");
        let tok = load(&m).unwrap();
        assert_eq!((tok.bos(), tok.eos()), (None, None));
        // gemma4 has no default at all, and its add_bos is forced on: adding special tokens is then
        // what llama.cpp aborts on.
        m.insert("tokenizer.ggml.model".into(), string("gemma4"));
        let tok = load(&m).unwrap();
        assert!(tok.encode("a", false, false).is_ok());
        assert!(matches!(tok.encode("a", true, false).unwrap_err(), Error::CannotTokenize { .. }));
    }

    #[test]
    fn an_ordinary_eos_in_a_hunyuan_dense_file_is_warned_of() {
        let warned = |eos: u32| {
            let mut m = bpe_vocab();
            m.insert("general.architecture".into(), string("hunyuan-dense"));
            m.insert("tokenizer.ggml.eos_token_id".into(), TypedValue::U32(eos));
            let tok = load(&m).unwrap();
            // The token ends a reply all the same.
            assert!(tok.end_of_generation().contains(&eos));
            tok.warnings().iter().any(|w| w.rule == Some(crate::rules::GGUF_EOS_IS_CONTROL.id))
        };
        // Token 5 is an ordinary one, token 17 a control token (bpe_vocab).
        assert!(warned(5));
        assert!(!warned(17));
    }

    #[test]
    fn a_deprecated_fim_key_wins_over_the_current_one() {
        // The fim ids are only visible through the end-of-generation set, which has no fim_pre in
        // it; so this looks at the CONTROL attribute that detection would otherwise have added.
        let key = |name: &str| format!("tokenizer.ggml.{name}_token_id");
        let mut m = bpe_vocab();
        m.insert(key("fim_pad"), TypedValue::U32(3));
        let tok = load(&m).unwrap();
        assert!(tok.end_of_generation().contains(&3));
        // No key for it under the old names, and an out-of-range old key changes nothing.
        m.insert(key("prefix"), TypedValue::U32(999));
        let tok = load(&m).unwrap();
        assert_eq!(
            tok.warnings().iter().filter(|w| w.rule == Some(crate::rules::GGUF_SPECIAL_TOKEN_IDS.id)).count(),
            1
        );
        assert!(tok.end_of_generation().contains(&3));
    }

    #[test]
    fn vocabulary_arrays_are_read_as_llama_cpp_reads_them() {
        let n = 19;
        let types = |codes: Vec<i32>| TypedValue::Array(ArrayValue::I32(codes));
        // Codes 0 and 9 give a token no attribute, so it decodes to nothing. Extra entries are unused.
        let mut codes = vec![1i32; n + 3];
        (codes[0], codes[1], codes[17]) = (0, 9, 3);
        let mut m = bpe_vocab();
        m.insert("tokenizer.ggml.token_type".into(), types(codes));
        m.insert("tokenizer.ggml.scores".into(), TypedValue::Array(ArrayValue::I32(vec![-2; n + 1])));
        let tok = load(&m).unwrap();
        assert_eq!(tok.token_attrs(0), Some(TokenAttrs::default()));
        assert_eq!(tok.token_attrs(2), Some(TokenAttrs::NORMAL));
        assert_eq!(tok.decode(&[0, 1, 2], false, true), b"l");
        assert_eq!(tok.scores, vec![-2.0; n]);
        // Without the keys: every token NORMAL, every score 0.
        m.remove("tokenizer.ggml.token_type");
        m.remove("tokenizer.ggml.scores");
        let tok = load(&m).unwrap();
        assert_eq!(tok.token_attrs(0), Some(TokenAttrs::NORMAL));
        assert_eq!(tok.scores, vec![0.0; n]);
        // Too short, or of another type, fails the load.
        m.insert("tokenizer.ggml.token_type".into(), types(vec![1; n - 1]));
        assert!(matches!(load(&m).unwrap_err(), Error::Malformed { .. }));
        m.insert("tokenizer.ggml.token_type".into(), string("normal"));
        assert!(matches!(load(&m).unwrap_err(), Error::Malformed { .. }));
        m.remove("tokenizer.ggml.token_type");
        m.insert("tokenizer.ggml.scores".into(), TypedValue::Array(ArrayValue::F32(vec![0.0; n - 1])));
        assert!(matches!(load(&m).unwrap_err(), Error::Malformed { .. }));
    }

    #[test]
    fn an_empty_pre_is_an_absent_one() {
        let mut m = bpe_vocab();
        m.insert("tokenizer.ggml.pre".into(), string(""));
        let tok = load(&m).unwrap();
        let Model::Bpe(bpe) = &tok.model else { panic!("a BPE vocabulary") };
        assert_eq!(bpe.pre_type, "DEFAULT");
        assert!(tok.warnings().iter().any(|w| w.rule == Some(crate::rules::GGUF_PRE.id)));
    }

    /// [`gemma_vocab`] read as a `gpt2` vocabulary with the given pre name: raw UTF-8 words.
    fn raw_vocab(pre: &str) -> Metadata {
        let mut m = gemma_vocab();
        m.insert("tokenizer.ggml.model".into(), string("gpt2"));
        m.insert("tokenizer.ggml.pre".into(), string(pre));
        m
    }

    #[test]
    fn a_word_with_a_space_is_an_error_not_tokens() {
        // WHITESPACE leaves the whitespace between words as words of their own, in raw UTF-8.
        let tok = load(&raw_vocab("whitespace")).unwrap();
        // One space is a one-character word: no pair is looked up. It has no token and is dropped.
        assert_eq!(tok.encode("a b", false, false).unwrap(), [2, 3]);
        assert_eq!(tok.encode("a\n\nb", false, false).unwrap(), [2, 5, 5, 3]);
        // Two characters with a space among them: llama.cpp ends the program; this is an error.
        for text in ["a  b", "a \nb", "  leading"] {
            let error = tok.encode(text, false, false).unwrap_err();
            assert!(matches!(error, Error::CannotTokenize { .. }), "{text:?}: {error}");
            assert!(error.to_string().contains("llama.cpp stops the program"), "{error}");
        }
    }

    #[test]
    fn soprano_lowers_the_text_and_has_no_byte_fallback() {
        let mut m = raw_vocab("soprano");
        // Without an unknown token, a symbol outside the vocabulary has nothing to become.
        let tok = load(&m).unwrap();
        assert_eq!(tok.encode("AB", false, false).unwrap(), [2, 3]);
        assert!(matches!(tok.encode("A B", false, false).unwrap_err(), Error::CannotTokenize { .. }));
        // With one: whitespace runs become one space, which is not a token here, so it is unknown.
        m.insert("tokenizer.ggml.unknown_token_id".into(), TypedValue::U32(0));
        let tok = load(&m).unwrap();
        assert_eq!(tok.encode("A \t\n B", false, false).unwrap(), [2, 0, 3]);
        // A NORMAL token decodes to its text as stored, U+2581 included.
        assert_eq!(tok.decode(&[4], false, false), "\u{2581}a".as_bytes());
    }

    #[test]
    fn mmbert_starts_every_word_with_the_space_mark() {
        let tok = load(&raw_vocab("mmbert")).unwrap();
        // "a b" is escaped to "a\u{2581}b", given a leading mark, and cut before each mark: "\u{2581}a", "\u{2581}b". The
        // vocabulary merges "\u{2581}a" (4) and has no merge for "\u{2581}b", which stays "\u{2581}" (1) and "b" (3). A run
        // of line feeds that is a token stays whole and gets no mark.
        assert_eq!(tok.encode("a b\n\nb", false, false).unwrap(), [4, 1, 3, 6, 1, 3]);
        assert_eq!(tok.decode(&[4, 1, 3], false, false), b" a b");
    }

    #[test]
    fn nemotron_drops_a_joiner_after_an_opening_bracket() {
        let mut m = bpe_vocab();
        m.insert("tokenizer.ggml.pre".into(), string("nemotron-3.5-embed"));
        let tok = load(&m).unwrap();
        let Model::Bpe(bpe) = &tok.model else { panic!("a BPE vocabulary") };
        let joiner = bytes::encode("\u{200C}");
        let words = |text: &str| tok.bpe_words(bpe, text).unwrap().concat();
        assert!(!words("[\u{200C}Hello <\u{200C}Hello").contains(&joiner));
        assert!(words("(\u{200C}Hello").contains(&joiner));
    }

    #[test]
    fn a_merge_without_a_space_is_a_pair_of_empty_strings() {
        let mut m = bpe_vocab();
        m.insert("tokenizer.ggml.merges".into(), strings(["H e", "nospace", "", "l l", "He ll", "Hell o"]));
        let tok = load(&m).unwrap();
        // The ranks after the two odd entries still apply.
        assert_eq!(tok.encode("Hello", false, false).unwrap(), [11]);
    }

    #[test]
    fn strip_attributes_drop_whitespace_around_a_special_token() {
        // 'modern-bert' in the name gives [MASK] the LSTRIP attribute.
        let mut m = with_texts(&[(17, "[MASK]")]);
        let plain = load(&m).unwrap();
        assert_eq!(plain.encode("Hello [MASK] world", false, true).unwrap(), [11, 4, 17, 16]);
        m.insert("general.name".into(), string("Modern-BERT base"));
        let mut tok = load(&m).unwrap();
        assert_eq!(tok.token_attrs(17), Some(TokenAttrs::CONTROL | TokenAttrs::LSTRIP));
        assert_eq!(tok.encode("Hello \t\n[MASK] world", false, true).unwrap(), [11, 17, 16]);
        // Only whitespace is dropped, and a text that was all whitespace leaves no fragment.
        assert_eq!(tok.encode(" [MASK]", false, true).unwrap(), [17]);
        // RSTRIP, set by hand here; `eog.rs` tests the one case (Phi-3) that sets it.
        tok.attrs[17].insert(TokenAttrs::RSTRIP);
        assert_eq!(tok.encode("Hello[MASK] \r\n world", false, true).unwrap(), [11, 17, 5, 13, 15]);
        assert_eq!(tok.encode("[MASK]  ", false, true).unwrap(), [17]);
    }

    /// A vocabulary in Gemma 4's style: raw UTF-8 texts, U+2581 for a space, `<0xNN>` byte tokens.
    fn gemma_vocab() -> Metadata {
        let tokens = ["<bos>", "\u{2581}", "a", "b", "\u{2581}a", "\n", "\n\n", "<0xC3>", "<0xA9>", "\u{2581}b"];
        let types = vec![3, 1, 1, 1, 1, 1, 1, 6, 6, 1];
        let mut m = Metadata::new();
        m.insert("tokenizer.ggml.model".into(), string("gemma4"));
        // Not looked at: the model name decides.
        m.insert("tokenizer.ggml.pre".into(), string("qwen2"));
        m.insert("tokenizer.ggml.tokens".into(), strings(tokens));
        m.insert("tokenizer.ggml.token_type".into(), TypedValue::Array(ArrayValue::I32(types)));
        m.insert("tokenizer.ggml.merges".into(), strings(["\u{2581} a"]));
        m.insert("tokenizer.ggml.bos_token_id".into(), TypedValue::U32(0));
        m.insert("tokenizer.ggml.add_bos_token".into(), TypedValue::Bool(false));
        m
    }

    #[test]
    fn gemma4_escapes_spaces_and_spells_bytes_in_hex() {
        let tok = load(&gemma_vocab()).unwrap();
        // add_bos is forced on, with a warning.
        assert!(tok.add_bos());
        assert!(tok.warnings().iter().any(|w| w.message.contains("GEMMA4")), "{:?}", tok.warnings());
        // "b a\n\n\u{e9}": the space becomes U+2581 and merges with the 'a'; the two line feeds are one
        // word and one token, though no merge builds it; '\u{e9}' has no token and falls back to its two
        // UTF-8 bytes.
        let ids = tok.encode("b a\n\n\u{e9}", true, false).unwrap();
        assert_eq!(ids, [0, 3, 4, 6, 7, 8]);
        // A space before 'b' has no merge: two tokens, though "\u{2581}b" is in the vocabulary.
        assert_eq!(tok.encode(" b", false, false).unwrap(), [1, 3]);
        // Decoding: U+2581 back to a space, the byte tokens to their bytes, clean_spaces off.
        assert_eq!(tok.decode(&ids, true, false), "b a\n\n\u{e9}".as_bytes());
        assert_eq!(tok.decode(&[7], false, false), [0xC3]);
    }

    #[test]
    fn prepend_scheme_first_puts_a_space_before_the_text_only() {
        let mut m = gemma_vocab();
        m.insert("tokenizer.ggml.metaspace.prepend_scheme".into(), string("first"));
        let tok = load(&m).unwrap();
        assert_eq!(tok.encode("a", false, false).unwrap(), [4]);
        // Not twice, and not when the text starts with a special token.
        assert_eq!(tok.encode(" a", false, false).unwrap(), [4]);
        assert_eq!(tok.encode("<bos>a", false, true).unwrap(), [0, 2]);
        // Decoding takes the space off again, from the first token that prints.
        assert_eq!(tok.decode(&[0, 4, 4], false, false), b"a a");
    }

    #[test]
    fn byte_tokens_are_read_as_strtol_reads_them() {
        assert_eq!(token_to_byte("<0x0A>"), Some(0x0A));
        assert_eq!(token_to_byte("<0xff>"), Some(0xFF));
        // Only the two bytes at offset 3 are read, and nothing around them is checked.
        assert_eq!(token_to_byte("abcFF"), Some(0xFF));
        assert_eq!(token_to_byte("<0x123>"), Some(0x12));
        // strtol: fewer digits, a sign, leading whitespace, a second 0x, and 0 for no digits at all.
        assert_eq!(token_to_byte("<0xF>"), Some(0x0F));
        assert_eq!(token_to_byte("<0x+F>"), Some(0x0F));
        assert_eq!(token_to_byte("<0x-1>"), Some(0xFF));
        assert_eq!(token_to_byte("<0x 7>"), Some(0x07));
        assert_eq!(token_to_byte("<0x0x>"), Some(0));
        assert_eq!(token_to_byte("<0xzz>"), Some(0));
        assert_eq!(token_to_byte("abc"), Some(0));
        // Shorter than three bytes: llama.cpp throws.
        assert_eq!(token_to_byte("ab"), None);
    }

    #[test]
    fn clean_spaces_rules() {
        assert_eq!(clean_spaces(b"Hi , you ? it 's done . don 't"), b"Hi, you? it's done. don 't");
    }
}
