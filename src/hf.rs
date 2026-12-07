//! # The Hugging Face `tokenizer.json` tokenizer
//!
//! A Hugging Face model directory keeps its tokenizer in `tokenizer.json`: one JSON document that
//! describes a small pipeline. Text goes through it from top to bottom, and ids come out:
//!
//! ```text
//!   text
//!    |  1. added tokens      "<|im_start|>" and friends are cut out of the text and become their id
//!    |  2. normalizer        the text between them is cleaned up (Unicode NFC, a leading "\u{2581}", ...)
//!    |  3. pre_tokenizer     and cut into words, usually by a regular expression
//!    |  4. model (BPE)       each word starts as single symbols; the listed pairs are merged in order
//!    |  5. post_processor    BOS / EOS are put around the result (only when asked for)
//!    v
//!   token ids
//! ```
//!
//! Decoding runs the other way: ids to token texts, then the `decoder` chain turns those into text.
//!
//! This module reads the document and runs the pipeline as the tokenizers library does (its `tk-serialize` and
//! `tk-encode` crates at commit a73dbb3f65b2, the engine of the 2.0 document), and as transformers 4.57.6 does
//! with the 1.0 documents nearly every model ships. The files beside tokenizer.json are read by
//! [`super::hf_sidecars`].
//!
//! ## Where this differs from the engine
//!
//! The engine leaves some choices to its caller, and fails in some places where transformers does not. What
//! this module does there is a decision of its own:
//!
//! - **Truncation and padding**. The document's `truncation` and `padding` objects are the encoder's defaults,
//!   which a caller may replace or turn off. Both are off here, as transformers turns them off on every call: a chat prompt cut to a stored `max_length` would lose the end of
//!   the conversation without a word. A document that asks for truncation gets a warning.
//! - **Split patterns the engine cannot run**. The engine has hand-written matchers for
//!   eight patterns and fails at the first text for any other Regex Split. Files with other patterns
//!   are common on the Hub and run in transformers 4.57.6, whose tokenizers library compiles them. So
//!   this module runs them as regular expressions (the `fancy-regex` crate) and warns. For the eight
//!   patterns, and for DeepSeek's three-Split sequence, it does what the engine does.
//! - **A byte-level vocabulary without a token for some byte.** The engine refuses the file;
//!   transformers 4.57.6 loads it and drops such a byte, or gives it the unknown token. This module
//!   does the same and warns. SmolLM2's vocabulary is one.
//!
//! ## Two versions of the file
//!
//! The format has a version 2.0 and a version 1.0, which is what nearly every model on the Hub ships. The
//! tokenizers library reads a 1.0 document by rewriting it to 2.0 first (its `tk-convert` crate).
//! [`HfTokenizer::from_json`] applies the same rewrites while it builds its own types, see `Loader`.
//!
//! ## Not covered
//!
//! Each of these is refused with [`Error::Unsupported`] when the file is loaded, never guessed:
//!
//! - The Unigram, WordPiece and WordLevel models, `BertNormalizer`, `BertPreTokenizer` and the
//!   WordPiece decoder: the models that use them are not chat models.
//! - The Precompiled, Nmt, ... normalizers (Lowercase, Strip and StripAccents are implemented, for DeepSeek-V4.1's
//!   Engram token map), the Whitespace, Punctuation, ... pre-tokenizers (Digits is implemented), inverted splits
//!   and BPE dropout above 0.0 (0.0 is no dropout). Not implemented yet.
//! - Three rewrites of a 1.0 document whose result is not settled here: a 1.0 `Metaspace` pre-tokenizer
//!   (which Split behaviour it becomes), a 1.0 `ByteLevel` pre-tokenizer with `add_prefix_space` true,
//!   and the `BertProcessing` and `RobertaProcessing` post-processors.
//! - Encoding a pair of sequences. A chat prompt is one sequence.

// UPSTREAM tokenizers a73dbb3f65b2 tokenizers/tk-serialize (the reader of a 2.0 document), tk-convert (a 1.0 document
// rewritten to 2.0) and tk-encode (the pipeline): the library whose results this module gives. The parts below name
// the file each follows. Where a 1.0 document's result differs between that engine and the tokenizers 0.22 that
// transformers 4.57.6 runs, the comments say which is followed.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use fancy_regex::Regex;
use serde_json::Value;
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::UnicodeNormalization;

use super::bytes;
use crate::canonical::Warning;
use crate::error::{Error, Result};
use crate::generated::hf_split::{DEEPSEEK_SPLITS, SPLIT_GRAMMARS};

/// The largest `tokenizer.json` accepted, in bytes.
///
/// DECISION: a limit, so that a file from the internet cannot exhaust memory before it is even parsed.
///
/// DECISION: 512 MiB. Real files are 2 to 35 MiB (the largest known vocabularies have about a million
/// entries); the cap only has to stop a file that would exhaust memory.
pub const MAX_TOKENIZER_BYTES: u64 = 512 * 1024 * 1024;

/// One entry of `added_tokens`: a string that is cut out of the text before the model sees it.
#[derive(Debug, Clone)]
struct AddedToken {
    id: u32,
    /// The text to look for. For a `normalized` token this is the text after the normalizer.
    content: String,
    /// Only matches when no word character touches it on either side.
    single_word: bool,
    /// The match swallows whitespace to its left.
    lstrip: bool,
    /// The match swallows whitespace to its right.
    rstrip: bool,
    /// Matched in the normalized text rather than in the raw text.
    normalized: bool,
    /// A control token such as BOS; not matched when the caller asks for specials to be plain text.
    special: bool,
}

/// A set of added tokens with an index for searching.
#[derive(Debug, Clone, Default)]
struct AddedSet {
    tokens: Vec<AddedToken>,
    /// The tokens' texts as a byte trie: node 0 is the root; each node lists its children by byte, sorted, and the
    /// first token (in the set's order) whose whole text ends there. Searching from a byte then costs at most the
    /// longest text, however many tokens share their first bytes (5,000 added tokens all starting with `<` made
    /// each `<` of the input try them one by one).
    nodes: Vec<TrieNode>,
}

/// A node of [`AddedSet`]'s trie.
#[derive(Debug, Clone, Default)]
struct TrieNode {
    /// (byte, node), sorted by byte.
    children: Vec<(u8, u32)>,
    /// The first token whose text ends here.
    token: Option<usize>,
}

impl AddedSet {
    fn new(tokens: Vec<AddedToken>) -> Self {
        let mut nodes = vec![TrieNode::default()];
        for (i, token) in tokens.iter().enumerate() {
            // A token with empty content can never match; leaving it out of the trie says so.
            if token.content.is_empty() {
                continue;
            }
            let mut node = 0usize;
            for &byte in token.content.as_bytes() {
                node = match nodes[node].children.binary_search_by_key(&byte, |&(b, _)| b) {
                    Ok(at) => nodes[node].children[at].1 as usize,
                    Err(at) => {
                        let next = nodes.len();
                        nodes[node].children.insert(at, (byte, next as u32));
                        nodes.push(TrieNode::default());
                        next
                    }
                };
            }
            nodes[node].token.get_or_insert(i);
        }
        AddedSet { tokens, nodes }
    }

    /// The first match at or after byte `from`: the one that starts leftmost, and among those at that
    /// position the longest (of two tokens with the same text, the first). Returns the token and the byte range.
    fn leftmost_longest(&self, text: &str, from: usize) -> Option<(&AddedToken, usize, usize)> {
        let haystack = text.as_bytes();
        let root = &self.nodes[0];
        for start in from..haystack.len() {
            if root.children.binary_search_by_key(&haystack[start], |&(b, _)| b).is_err() {
                continue;
            }
            let (mut node, mut longest) = (0usize, None);
            for (end, &byte) in haystack.iter().enumerate().skip(start) {
                let children = &self.nodes[node].children;
                let Ok(at) = children.binary_search_by_key(&byte, |&(b, _)| b) else { break };
                node = children[at].1 as usize;
                if let Some(token) = self.nodes[node].token {
                    longest = Some((token, end + 1));
                }
            }
            if let Some((token, end)) = longest {
                return Some((&self.tokens[token], start, end));
            }
        }
        None
    }
}

/// A piece of the input after added tokens have been cut out (`split_added` returns these).
#[derive(Debug, PartialEq)]
enum Segment<'a> {
    /// An added token, by id.
    Token(u32),
    /// Text between added tokens, and its byte offset in the text it was cut from.
    Text(&'a str, usize),
}

/// A string or regular-expression pattern (`{"String": ...}` or `{"Regex": ...}` in the file).
#[derive(Debug, Clone)]
enum Pattern {
    /// Matches this exact text.
    Literal(String),
    /// A regular expression, compiled by the `fancy-regex` crate (see `Loader::regex`).
    Regex(Regex),
}

impl Pattern {
    /// Replaces every match, left to right and non-overlapping, with `content` taken literally. The result may hold
    /// at most `limit` bytes.
    ///
    /// DECISION: the limit is there because a file can make a Replace grow the text without bound (a pattern that
    /// matches between every two characters, or a chain of Replaces that each double it): such a file is refused
    /// with an error rather than allowed to take all memory. No real tokenizer comes near it.
    fn replace_all(&self, text: &str, content: &str, limit: usize, path: &Path) -> Result<String> {
        let mut out = String::with_capacity(text.len());
        let mut pos = 0;
        let mut put = |out: &mut String, start: usize, end: usize| -> Result<()> {
            out.push_str(&text[pos..start]);
            out.push_str(content);
            pos = end;
            if out.len() > limit { Err(too_long(path)) } else { Ok(()) }
        };
        match self {
            Pattern::Literal(pattern) if pattern.is_empty() => {
                return Err(unsupported(path, "a Replace with an empty pattern"));
            }
            Pattern::Literal(pattern) => {
                for (start, found) in text.match_indices(pattern.as_str()) {
                    put(&mut out, start, start + found.len())?;
                }
            }
            Pattern::Regex(regex) => {
                for found in regex.find_iter(text) {
                    let found = found.map_err(|e| regex_failed(path, &e))?;
                    put(&mut out, found.start(), found.end())?;
                }
            }
        }
        out.push_str(&text[pos..]);
        if out.len() > limit { Err(too_long(path)) } else { Ok(out) }
    }
}

/// How long normalizing may make a text: 32 times its length and 4 KiB more. Unicode's compatibility forms expand
/// one character to at most 18, and the replacements real files make are short.
fn length_limit(text: &str) -> usize {
    text.len().saturating_mul(32).saturating_add(4096)
}

/// The error for a normalizer or decoder that makes text longer than [`length_limit`] allows.
fn too_long(path: &Path) -> Error {
    unsupported(path, "the tokenizer's normalizer or decoder makes the text more than 32 times as long")
}

/// When a `MetaspaceNormalizer` puts its replacement character in front of the text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Prepend {
    Always,
    First,
    Never,
}

/// One normalizer component.
#[derive(Debug, Clone)]
enum Normalizer {
    /// Runs the components in order.
    Sequence(Vec<Normalizer>),
    /// Unicode normalization form C.
    Nfc,
    /// Unicode normalization form D.
    Nfd,
    /// Unicode normalization form KC.
    Nfkc,
    /// Unicode normalization form KD.
    Nfkd,
    /// Puts a fixed string in front.
    Prepend(String),
    /// Replaces every match of the pattern with the content.
    Replace(Pattern, String),
    /// SentencePiece's treatment of spaces: each becomes the replacement character (usually "\u{2581}").
    Metaspace { replacement: String, prepend: Prepend, drop_whitespace: bool },
    /// Each character's full lower-case mapping, without context.
    Lowercase,
    /// Leading and trailing white space removed, on the sides that are set.
    Strip { left: bool, right: bool },
    /// Every character of a Mark category (M*) dropped, without decomposing first.
    StripAccents,
}

/// How a `Split` pre-tokenizer treats the text its pattern matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SplitBehavior {
    /// Each match is a piece of its own.
    Isolated,
    /// The matches are dropped.
    Removed,
    /// A match is joined to the piece after it, unless that is a match too.
    MergedWithNext,
    /// A match is joined to the piece before it, unless that is a match too.
    MergedWithPrevious,
    /// Neighbouring pieces of one kind (matches, or the text between) are joined.
    Contiguous,
}

/// A `Split` pre-tokenizer: cuts text at the matches of a pattern.
#[derive(Debug, Clone)]
struct Split {
    regex: Regex,
    behavior: SplitBehavior,
}

/// One step of the pre-tokenizer: each cuts every piece the step before it left.
#[derive(Debug, Clone)]
enum PreStep {
    /// A `Split`: at the matches of a pattern.
    Split(Split),
    /// A `Digits` pre-tokenizer: numbers apart from everything else. With `individual`, every digit
    /// is a piece of its own; without, a run of digits is one piece.
    Digits { individual: bool },
}

/// One decoder component. Each maps a list of token texts to a new list.
#[derive(Debug, Clone)]
enum Decoder {
    /// Runs the components in order.
    Sequence(Vec<Decoder>),
    /// Joins all texts into one.
    Fuse,
    /// Replaces every match of the pattern, in each text.
    Replace(Pattern, String),
    /// Removes up to `start` leading and `stop` trailing copies of one character from each text.
    Strip { content: char, start: usize, stop: usize },
    /// Turns runs of `<0xNN>` byte tokens back into the characters their bytes spell.
    ByteFallback,
    /// Turns the replacement character back into a space; `keep_first` is false when the first token's
    /// replacement character is dropped instead (it was the one the normalizer prepended).
    Metaspace { replacement: char, keep_first: bool },
}

/// One piece of a `TemplateProcessing` post-processor's `single` template.
#[derive(Debug, Clone, PartialEq)]
enum TemplatePiece {
    /// The encoded text goes here.
    Sequence,
    /// These fixed ids go here.
    Ids(Vec<u32>),
}

/// The byte-pair-encoding model.
#[derive(Debug, Clone)]
struct Bpe {
    /// Token text to id.
    vocab: HashMap<String, u32>,
    /// (left id, right id) to (rank, id of the merged token). The rank is the pair's index in the
    /// file's `merges` array.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// True when the model works on bytes spelled with the GPT-2 table (Llama 3, Qwen); false when it
    /// works on characters (Llama 2, Mistral).
    byte_level: bool,
    /// Byte-level only: the id of the token for each byte value.
    byte_ids: Vec<Option<u32>>,
    /// Character-level only: the ids of the `<0xNN>` tokens, when `byte_fallback` is on.
    byte_fallback_ids: Option<Vec<u32>>,
    /// Character-level only: the id used for a character that is not in the vocabulary.
    unk: Option<u32>,
    /// Character-level only: a run of unknown characters gives one unknown token, not one each.
    fuse_unk: bool,
    /// Byte-level only: a word that is itself a vocabulary entry becomes that entry without merging.
    ignore_merges: bool,
}

/// A tokenizer built from a Hugging Face `tokenizer.json`; behaves as transformers 4.57.6 does.
#[derive(Debug, Clone)]
pub struct HfTokenizer {
    path: PathBuf,
    model: Bpe,
    normalizer: Option<Normalizer>,
    /// The pre-tokenizer as a flat list of splits, applied in order; empty when the file has none.
    splits: Vec<PreStep>,
    /// The `single` template of the post-processor; `None` when the file has none.
    template: Option<Vec<TemplatePiece>>,
    decoder: Option<Decoder>,
    /// Added tokens matched in the raw text (`normalized` false).
    raw_added: AddedSet,
    /// Added tokens matched in the normalized text (`normalized` true).
    normalized_added: AddedSet,
    /// Every added token by id (index into `added`).
    added_by_id: HashMap<u32, usize>,
    added: Vec<AddedToken>,
    /// The model's token text for each id; `None` for ids the model does not have.
    texts: Vec<Option<String>>,
    bos: Option<u32>,
    eos: Option<u32>,
    end_of_generation: Vec<u32>,
    warnings: Vec<Warning>,
}

fn malformed(path: &Path, detail: impl Into<String>) -> Error {
    Error::Malformed { path: path.to_path_buf(), format: "tokenizer.json", detail: detail.into() }
}

fn unsupported(path: &Path, detail: impl Into<String>) -> Error {
    Error::Unsupported { path: path.to_path_buf(), detail: detail.into() }
}

fn regex_failed(path: &Path, error: &fancy_regex::Error) -> Error {
    unsupported(path, format!("a regular expression of the tokenizer could not be run: {error}"))
}

/// The `type` of a component object.
fn type_of<'a>(component: &'a Value, what: &str, path: &Path) -> Result<&'a str> {
    component.get("type").and_then(Value::as_str).ok_or_else(|| malformed(path, format!("a {what} has no type")))
}

fn str_field<'a>(object: &'a Value, key: &str, what: &str, path: &Path) -> Result<&'a str> {
    object.get(key).and_then(Value::as_str).ok_or_else(|| malformed(path, format!("{what} needs a string {key:?}")))
}

fn bool_field(object: &Value, key: &str, default: bool) -> bool {
    object.get(key).and_then(Value::as_bool).unwrap_or(default)
}

/// A token id from JSON; ids are `u32` throughout.
fn id_from(value: &Value, what: &str, path: &Path) -> Result<u32> {
    value
        .as_u64()
        .and_then(|id| u32::try_from(id).ok())
        .ok_or_else(|| malformed(path, format!("{what} is not a token id (an integer from 0 to 2^32 - 1)")))
}

/// Builds an [`HfTokenizer`] from the parsed JSON, applying the 1.0-to-2.0 rewrites to a 1.0 file.
///
/// DECISION: the tokenizers library rewrites the JSON and then reads the 2.0 form. This loader makes the same
/// decisions in one pass while building typed values, because the 2.0 form is only an intermediate here and is
/// never written out. Each rewrite is marked where it is made.
// UPSTREAM tokenizers a73dbb3f65b2 tokenizers/tk-convert/src/convert.rs (`canonicalize_value` and the functions it
// calls: `fill_model_type`, `canonicalize_merges`, `lower_byte_level_pre_tokenizer`, `lower_template_processing`,
// `collapse_sequence`) and tk-serialize/src/from_json/ (one file for each kind of component).
struct Loader<'a> {
    path: &'a Path,
    /// True for a 1.0 file: the legacy components are then accepted and rewritten.
    legacy: bool,
    warnings: Vec<Warning>,
}

impl Loader<'_> {
    fn pattern(&self, component: &Value, what: &str) -> Result<Pattern> {
        let pattern = component.get("pattern").ok_or_else(|| malformed(self.path, format!("{what} has no pattern")))?;
        if let Some(text) = pattern.get("String").and_then(Value::as_str) {
            Ok(Pattern::Literal(text.to_string()))
        } else if let Some(source) = pattern.get("Regex").and_then(Value::as_str) {
            Ok(Pattern::Regex(self.regex(source)?))
        } else {
            Err(malformed(self.path, format!("the pattern of {what} is neither a String nor a Regex")))
        }
    }

    fn regex(&self, source: &str) -> Result<Regex> {
        // A pattern is compiled with fancy-regex, as the 2.0 engine compiles it. Older tokenizers releases used
        // Oniguruma, whose meaning differs for a few constructs; a pattern that relies on one of them is not covered.
        Regex::new(source)
            .map_err(|e| unsupported(self.path, format!("the regular expression {source:?} does not compile: {e}")))
    }

    fn normalizer(&self, component: &Value) -> Result<Option<Normalizer>> {
        if component.is_null() {
            return Ok(None);
        }
        let what = "normalizer";
        let normalizer = match type_of(component, what, self.path)? {
            "Sequence" => {
                let parts = component
                    .get("normalizers")
                    .and_then(Value::as_array)
                    .ok_or_else(|| malformed(self.path, "a Sequence normalizer has no normalizers array"))?;
                let parts: Result<Vec<_>> = parts.iter().map(|part| self.normalizer(part)).collect();
                Normalizer::Sequence(parts?.into_iter().flatten().collect())
            }
            "NFC" => Normalizer::Nfc,
            "NFD" => Normalizer::Nfd,
            "NFKC" => Normalizer::Nfkc,
            "NFKD" => Normalizer::Nfkd,
            "Prepend" => {
                Normalizer::Prepend(str_field(component, "prepend", "a Prepend normalizer", self.path)?.into())
            }
            "Replace" => Normalizer::Replace(
                self.pattern(component, "a Replace normalizer")?,
                str_field(component, "content", "a Replace normalizer", self.path)?.into(),
            ),
            "MetaspaceNormalizer" => {
                // `prepend` is one of three strings: the library's reader rejects the bool that its own format
                // notes sketch, and so does this.
                let prepend = match str_field(component, "prepend", "a MetaspaceNormalizer", self.path)? {
                    "always" => Prepend::Always,
                    "first" => Prepend::First,
                    "never" => Prepend::Never,
                    other => {
                        return Err(malformed(self.path, format!("MetaspaceNormalizer prepend is {other:?}")));
                    }
                };
                Normalizer::Metaspace {
                    replacement: str_field(component, "replacement", "a MetaspaceNormalizer", self.path)?.into(),
                    prepend,
                    drop_whitespace: bool_field(component, "drop_whitespace", false),
                }
            }
            // Lowercase is Rust's `to_lowercase` (each character's full mapping, without context); Strip is Rust's
            // trim_start and trim_end (White_Space), by strip_left and strip_right; StripAccents drops every
            // character of a mark category, and decomposes nothing.
            "Lowercase" => Normalizer::Lowercase,
            "Strip" => Normalizer::Strip {
                left: bool_field(component, "strip_left", true),
                right: bool_field(component, "strip_right", true),
            },
            "StripAccents" => Normalizer::StripAccents,
            // The scope of the algorithms; see the file
            // header for why BertNormalizer is refused too.
            other => return Err(unsupported(self.path, format!("the tokenizer uses the {other} normalizer"))),
        };
        Ok(Some(normalizer))
    }

    /// Reads the pre-tokenizer into a flat list of splits. Returns the list and whether a legacy
    /// `ByteLevel` pre-tokenizer was seen, which makes the model byte-level.
    fn pre_tokenizer(
        &mut self,
        component: &Value,
        splits: &mut Vec<PreStep>,
        byte_level: &mut bool,
        one_pass: bool,
    ) -> Result<()> {
        if component.is_null() {
            return Ok(());
        }
        match type_of(component, "pre-tokenizer", self.path)? {
            // A Sequence applies each member to every piece the one before produced, which is what
            // applying a flat list in order does; so nested Sequences are flattened.
            "Sequence" => {
                let parts = component
                    .get("pretokenizers")
                    .and_then(Value::as_array)
                    .ok_or_else(|| malformed(self.path, "a Sequence pre-tokenizer has no pretokenizers array"))?;
                // The engine knows a Sequence whose first three members are Splits with DeepSeek's three
                // patterns, in its own spelling of them, each Isolated and not inverted: it runs one pass for the
                // whole Sequence, and does not run the members after the third.
                /// The pattern text of a Split that is a Regex, Isolated and not inverted.
                fn isolated_regex(part: &Value) -> Option<&str> {
                    let plain = part.get("type").and_then(Value::as_str) == Some("Split")
                        && part.get("behavior").and_then(Value::as_str) == Some("Isolated")
                        && !bool_field(part, "invert", false);
                    part.get("pattern").and_then(|p| p.get("Regex")).and_then(Value::as_str).filter(|_| plain)
                }
                let deepseek = parts.len() >= DEEPSEEK_SPLITS.len()
                    && parts.iter().zip(DEEPSEEK_SPLITS).all(|(part, pattern)| isolated_regex(part) == Some(pattern));
                for (i, part) in parts.iter().enumerate() {
                    if deepseek && i >= DEEPSEEK_SPLITS.len() {
                        // Not run as a split. It is still read: a 1.0 ByteLevel member is what makes
                        // the model byte-level, whichever members run.
                        self.pre_tokenizer(part, &mut Vec::new(), byte_level, true)?;
                    } else {
                        self.pre_tokenizer(part, splits, byte_level, deepseek)?;
                    }
                }
            }
            "Split" => {
                let regex_text = component.get("pattern").and_then(|p| p.get("Regex")).and_then(Value::as_str);
                let recognised = regex_text.is_some_and(|text| SPLIT_GRAMMARS.iter().any(|&(known, _)| known == text));
                let mut invert = bool_field(component, "invert", false);
                let mut behavior_name = str_field(component, "behavior", "a Split pre-tokenizer", self.path)?;
                // A recognised Regex pattern runs only as Isolated and not inverted; Removed with invert is read as
                // that.
                if recognised && invert && behavior_name == "Removed" {
                    (invert, behavior_name) = (false, "Isolated");
                }
                if invert {
                    return Err(unsupported(self.path, "the tokenizer uses an inverted Split pre-tokenizer"));
                }
                let behavior = match behavior_name {
                    "Isolated" => SplitBehavior::Isolated,
                    "MergedWithNext" => SplitBehavior::MergedWithNext,
                    "Removed" => SplitBehavior::Removed,
                    "MergedWithPrevious" => SplitBehavior::MergedWithPrevious,
                    "Contiguous" => SplitBehavior::Contiguous,
                    other => {
                        return Err(unsupported(self.path, format!("the tokenizer uses the Split behavior {other}")));
                    }
                };
                // In the 2.0 engine any other Regex Split, or one of its eight with another behaviour, loads and
                // then fails when text first reaches it.
                // DECISION: run it as a regular expression, with a warning; see the module header.
                if let Some(text) = regex_text
                    && !one_pass
                    && !(recognised && behavior == SplitBehavior::Isolated)
                {
                    self.warnings.push(Warning {
                        rule: Some(crate::rules::HF_SPLIT_PATTERN.id),
                        message: format!(
                            "the Split pattern {text:?} is not one the tokenizers engine has a grammar for; it is \
                             run as a regular expression, as transformers 4.57.6 does"
                        ),
                    });
                }
                // A String pattern is matched as an escaped regex.
                let regex = match self.pattern(component, "a Split pre-tokenizer")? {
                    Pattern::Literal(text) => self.regex(&fancy_regex::escape(&text))?,
                    Pattern::Regex(regex) => regex,
                };
                splits.push(PreStep::Split(Split { regex, behavior }));
            }
            // Digits: the numeric characters are cut out one by one (individual_digits) or as runs.
            "Digits" => {
                splits.push(PreStep::Digits { individual: bool_field(component, "individual_digits", false) });
            }
            // A 1.0 ByteLevel pre-tokenizer becomes byte_level on the BPE model, and a Split on the GPT-2 pattern
            // (no Split when use_regex is false).
            "ByteLevel" if self.legacy => {
                // The pattern is the one the engine calls Gpt2 ([`SPLIT_GRAMMARS`]).
                let use_regex = bool_field(component, "use_regex", true);
                if bool_field(component, "add_prefix_space", false) {
                    return Err(unsupported(
                        self.path,
                        "the ByteLevel pre-tokenizer has add_prefix_space true; what the upgrade to tokenizer.json 2.0 \
                         makes of it is not known, so it is not run",
                    ));
                }
                if use_regex {
                    let gpt2 =
                        SPLIT_GRAMMARS.iter().find(|(_, grammar)| *grammar == "Gpt2").map(|(pattern, _)| *pattern);
                    let gpt2 = gpt2.ok_or_else(|| {
                        unsupported(self.path, "the table of Split patterns has no pattern named Gpt2")
                    })?;
                    splits.push(PreStep::Split(Split { regex: self.regex(gpt2)?, behavior: SplitBehavior::Isolated }));
                }
                *byte_level = true;
            }
            "Metaspace" if self.legacy => {
                return Err(unsupported(
                    self.path,
                    "the tokenizer uses a Metaspace pre-tokenizer; the Split it becomes in tokenizer.json 2.0 is not \
                     known yet, so it is not run",
                ));
            }
            other => return Err(unsupported(self.path, format!("the tokenizer uses the {other} pre-tokenizer"))),
        }
        Ok(())
    }

    /// Reads the post-processor down to the `single` template with ids.
    ///
    /// A 1.0 document's BertProcessing, RobertaProcessing, Sequence post-processor and SpecialToken template pieces
    /// all become one TemplateProcessing with ids.
    ///
    /// Only the `single` template is read: one text is encoded at a time, never a pair.
    fn post_processor(&mut self, component: &Value) -> Result<Option<Vec<TemplatePiece>>> {
        if component.is_null() {
            return Ok(None);
        }
        match type_of(component, "post-processor", self.path)? {
            "TemplateProcessing" => self.template(component).map(Some),
            // A 1.0 Sequence: each member is rewritten first, and the Sequence becomes its one member that adds
            // tokens. More than one such member is an error (the library's PostProcessorSequenceAmbiguous), an
            // empty Sequence is an error, and when no member adds tokens the first is kept.
            "Sequence" if self.legacy => {
                let parts = component
                    .get("processors")
                    .and_then(Value::as_array)
                    .ok_or_else(|| malformed(self.path, "a Sequence post-processor has no processors array"))?;
                let mut lowered = Vec::with_capacity(parts.len());
                for part in parts {
                    lowered.push(self.post_processor(part)?);
                }
                if lowered.is_empty() {
                    return Err(malformed(self.path, "the post-processor is an empty Sequence"));
                }
                // A member adds no token when it is not a TemplateProcessing, or is one whose templates are
                // just the sequences.
                //
                // The pair template is not read here, so a member that adds tokens only around the second text
                // of a pair counts as adding none. No file seen does that.
                let adds = |member: &Option<Vec<TemplatePiece>>| {
                    member.as_ref().is_some_and(|pieces| pieces.iter().any(|p| matches!(p, TemplatePiece::Ids(_))))
                };
                if lowered.iter().filter(|member| adds(member)).count() > 1 {
                    return Err(malformed(
                        self.path,
                        "the post-processor is a Sequence in which more than one member adds tokens",
                    ));
                }
                let chosen = lowered.iter().position(adds).unwrap_or(0);
                Ok(lowered.swap_remove(chosen))
            }
            // A 1.0 ByteLevel post-processor (Qwen2.5 and Qwen3 files have one) becomes no post-processor: it adds
            // no token, and only trimmed offsets. No warning is needed for it.
            "ByteLevel" if self.legacy => Ok(None),
            other => Err(unsupported(self.path, format!("the tokenizer uses the {other} post-processor"))),
        }
    }

    fn template(&self, component: &Value) -> Result<Vec<TemplatePiece>> {
        let single = component
            .get("single")
            .and_then(Value::as_array)
            .ok_or_else(|| malformed(self.path, "a TemplateProcessing post-processor has no single array"))?;
        let ids_of = |ids: &Value| -> Result<Vec<u32>> {
            let ids = ids.as_array().ok_or_else(|| malformed(self.path, "template piece ids are not an array"))?;
            ids.iter().map(|id| id_from(id, "a template piece id", self.path)).collect()
        };
        let mut pieces = Vec::new();
        for piece in single {
            // 2.0: a piece with "seq" is the sequence; any other is read for its "ids".
            if piece.get("seq").is_some() || piece.get("Sequence").is_some() {
                pieces.push(TemplatePiece::Sequence);
            } else if let Some(ids) = piece.get("ids") {
                pieces.push(TemplatePiece::Ids(ids_of(ids)?));
            } else if let Some(special) = piece.get("SpecialToken") {
                // 1.0: the piece names an entry of `special_tokens`, which holds the ids.
                let name = str_field(special, "id", "a SpecialToken template piece", self.path)?;
                let ids = component
                    .get("special_tokens")
                    .and_then(|tokens| tokens.get(name))
                    .and_then(|token| token.get("ids"))
                    .ok_or_else(|| malformed(self.path, format!("the template names {name:?}, which has no ids")))?;
                pieces.push(TemplatePiece::Ids(ids_of(ids)?));
            } else {
                return Err(malformed(self.path, "a template piece is neither a sequence nor a special token"));
            }
        }
        Ok(pieces)
    }

    fn decoder(&self, component: &Value) -> Result<Option<Decoder>> {
        if component.is_null() {
            return Ok(None);
        }
        let decoder = match type_of(component, "decoder", self.path)? {
            "Sequence" => {
                let parts = component
                    .get("decoders")
                    .and_then(Value::as_array)
                    .ok_or_else(|| malformed(self.path, "a Sequence decoder has no decoders array"))?;
                let parts: Result<Vec<_>> = parts.iter().map(|part| self.decoder(part)).collect();
                Decoder::Sequence(parts?.into_iter().flatten().collect())
            }
            "Fuse" => Decoder::Fuse,
            "Replace" => Decoder::Replace(
                self.pattern(component, "a Replace decoder")?,
                str_field(component, "content", "a Replace decoder", self.path)?.into(),
            ),
            "Strip" => Decoder::Strip {
                content: single_char(str_field(component, "content", "a Strip decoder", self.path)?)
                    .ok_or_else(|| malformed(self.path, "the content of a Strip decoder is not one character"))?,
                start: component.get("start").and_then(Value::as_u64).unwrap_or(0) as usize,
                stop: component.get("stop").and_then(Value::as_u64).unwrap_or(0) as usize,
            },
            "ByteFallback" => Decoder::ByteFallback,
            "Metaspace" => Decoder::Metaspace {
                replacement: single_char(str_field(component, "replacement", "a Metaspace decoder", self.path)?)
                    .ok_or_else(|| {
                        malformed(self.path, "the replacement of a Metaspace decoder is not one character")
                    })?,
                // Prepend_scheme is "'always' when
                // absent".
                keep_first: component.get("prepend_scheme").and_then(Value::as_str) == Some("never"),
            },
            other => return Err(unsupported(self.path, format!("the tokenizer uses the {other} decoder"))),
        };
        Ok(Some(decoder))
    }

    /// Reads the BPE model. `byte_level_from_pre_tokenizer` is the legacy ByteLevel pre-tokenizer flag.
    fn model(&mut self, model: &Value, byte_level_from_pre_tokenizer: bool) -> Result<Bpe> {
        // A 1.0 model with no type gets one by the keys it has, in this order: merges means BPE,
        // continuing_subword_prefix WordPiece, a vocab that is an array Unigram, and otherwise WordLevel.
        let model_type = match model.get("type").and_then(Value::as_str) {
            Some(model_type) => model_type,
            None if !self.legacy => return Err(malformed(self.path, "a 2.0 model has no type")),
            None if model.get("merges").is_some() => "BPE",
            None if model.get("continuing_subword_prefix").is_some() => "WordPiece",
            None if model.get("vocab").is_some_and(Value::is_array) => "Unigram",
            None => "WordLevel",
        };
        if model_type != "BPE" {
            return Err(unsupported(
                self.path,
                format!("the tokenizer model is {model_type}; only BPE is run from a tokenizer.json"),
            ));
        }
        // A vocabulary given as a file path is refused, and the path is never opened: a tokenizer.json must not be
        // able to make its reader open other files.
        if model.get("files").is_some() || model.get("vocab").is_some_and(Value::is_string) {
            return Err(unsupported(self.path, "the vocabulary is named by a file path, not stored in the file"));
        }
        // A BPE model is read without continuing_subword_prefix or end_of_word_suffix. Hub files store "" or
        // null for "none".
        for key in ["continuing_subword_prefix", "end_of_word_suffix"] {
            if model.get(key).and_then(Value::as_str).is_some_and(|text| !text.is_empty()) {
                return Err(unsupported(self.path, format!("the BPE model has a {key}")));
            }
        }
        // A dropout of 0.0 encodes exactly as none: no merge is ever skipped. The engine refuses a value outside
        // 0.0..=1.0 (its InvalidDropout). A value above 0.0 makes encoding random, and is not implemented.
        match model.get("dropout") {
            None | Some(Value::Null) => {}
            Some(value) => match value.as_f64() {
                Some(0.0) => {}
                Some(p) if p > 0.0 && p <= 1.0 => {
                    return Err(unsupported(self.path, format!("the BPE model has a dropout of {p}")));
                }
                _ => {
                    return Err(malformed(
                        self.path,
                        format!("model.dropout is {value}, not a number from 0.0 to 1.0"),
                    ));
                }
            },
        }

        let mut vocab = HashMap::new();
        let entries = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| malformed(self.path, "the BPE model has no vocab"))?;
        vocab.reserve(entries.len());
        for (text, id) in entries {
            vocab.insert(text.clone(), id_from(id, "a vocab value", self.path)?);
        }

        // A BPE model without byte_level is not byte-level.
        let byte_level = byte_level_from_pre_tokenizer || bool_field(model, "byte_level", false);
        let unk = match model.get("unk_token").and_then(Value::as_str) {
            Some(text) => Some(
                *vocab
                    .get(text)
                    .ok_or_else(|| malformed(self.path, format!("unk_token {text:?} is not in the vocab")))?,
            ),
            None => None,
        };

        let merges = self.merges(model, &vocab)?;

        // The engine requires a token for every byte of a byte-level vocabulary, and fails the load without.
        // DECISION: a vocabulary without a token for some byte is loaded, with a warning, and such a
        // byte is then treated as the character-level arm treats a character it does not have: the
        // unknown token if the model names one, and dropped otherwise. That is what tokenizers 0.22
        // does, and files like this are on the Hub (SmolLM2 has no token for 21 bytes, most of which
        // cannot occur in UTF-8). The 2.0 engine refuses them. Checked against
        // tokenizers 0.22.1.
        let mut byte_ids = Vec::new();
        if byte_level {
            byte_ids = (0..=255u8).map(|byte| vocab.get(&String::from(bytes::byte_to_char(byte))).copied()).collect();
            let missing: Vec<String> =
                (0..=255u8).filter(|&b| byte_ids[usize::from(b)].is_none()).map(|b| format!("0x{b:02X}")).collect();
            if !missing.is_empty() {
                self.warnings.push(Warning {
                    rule: Some(crate::rules::HF_BYTE_VOCABULARY.id),
                    message: format!(
                        "the byte-level vocabulary has no token for {} of the 256 bytes ({}); text that holds one \
                         loses it, or gets the unknown token, as in transformers 4.57.6",
                        missing.len(),
                        missing.join(" ")
                    ),
                });
            }
        }
        // DECISION: with byte_fallback, all 256 `<0xNN>` tokens must exist. The engine looks
        // each one up without a fallback, so a missing one would be an error in the middle of encoding;
        // checking when the file is loaded reports it once, before any text is typed.
        let byte_fallback_ids = if !byte_level && bool_field(model, "byte_fallback", false) {
            let ids: Option<Vec<u32>> =
                (0..=255u8).map(|byte| vocab.get(&format!("<0x{byte:02X}>")).copied()).collect();
            Some(ids.ok_or_else(|| malformed(self.path, "byte_fallback is set but a <0xNN> token is missing"))?)
        } else {
            None
        };

        Ok(Bpe {
            vocab,
            merges,
            byte_level,
            byte_ids,
            byte_fallback_ids,
            unk,
            fuse_unk: bool_field(model, "fuse_unk", false),
            ignore_merges: bool_field(model, "ignore_merges", false),
        })
    }

    fn merges(&self, model: &Value, vocab: &HashMap<String, u32>) -> Result<HashMap<(u32, u32), (u32, u32)>> {
        let list = model
            .get("merges")
            .and_then(Value::as_array)
            .ok_or_else(|| malformed(self.path, "the BPE model has no merges"))?;
        let mut merges = HashMap::with_capacity(list.len());
        let mut rank = 0u32;
        for (line, entry) in list.iter().enumerate() {
            let (left, right) = match entry {
                // 2.0, and 1.0 files written by recent tokenizers: a [left, right] pair.
                Value::Array(pair) => match pair.as_slice() {
                    [Value::String(left), Value::String(right)] => (left.as_str(), right.as_str()),
                    _ => return Err(malformed(self.path, format!("merge {line} is not a pair of strings"))),
                },
                // A 1.0 merge is a string "a b": it becomes a pair, a '#version' line is dropped, and a string that
                // does not split into exactly two parts is an error.
                Value::String(text) if self.legacy => {
                    if text.starts_with("#version") {
                        continue;
                    }
                    let mut parts = text.split(' ');
                    match (parts.next(), parts.next(), parts.next()) {
                        (Some(left), Some(right), None) => (left, right),
                        _ => return Err(malformed(self.path, format!("merge {line} ({text:?}) is not two parts"))),
                    }
                }
                _ => return Err(malformed(self.path, format!("merge {line} is not a pair"))),
            };
            // DECISION: both halves and the merged text must be vocabulary entries, checked here. Encoding
            // ends with a look-up of every symbol in the vocabulary, which has no answer for a merged
            // text outside it; the tokenizers library refuses such a file when loading it.
            let merged = format!("{left}{right}");
            let id_of = |text: &str| {
                vocab.get(text).copied().ok_or_else(|| {
                    malformed(self.path, format!("merge {line} uses {text:?}, which is not in the vocab"))
                })
            };
            let key = (id_of(left)?, id_of(right)?);
            // A pair listed twice keeps its last rank, as the engine's does.
            merges.insert(key, (rank, id_of(&merged)?));
            rank += 1;
        }
        Ok(merges)
    }

    fn added_tokens(&self, doc: &Value) -> Result<Vec<AddedToken>> {
        let Some(list) = doc.get("added_tokens") else { return Ok(Vec::new()) };
        if list.is_null() {
            return Ok(Vec::new());
        }
        let list = list.as_array().ok_or_else(|| malformed(self.path, "added_tokens is not an array"))?;
        list.iter()
            .map(|token| {
                Ok(AddedToken {
                    id: id_from(
                        token.get("id").ok_or_else(|| malformed(self.path, "an added token has no id"))?,
                        "an added token id",
                        self.path,
                    )?,
                    content: str_field(token, "content", "an added token", self.path)?.to_string(),
                    single_word: bool_field(token, "single_word", false),
                    lstrip: bool_field(token, "lstrip", false),
                    rstrip: bool_field(token, "rstrip", false),
                    normalized: bool_field(token, "normalized", false),
                    special: bool_field(token, "special", false),
                })
            })
            .collect()
    }
}

/// The ids the tokenizers engine gives added tokens, which are not the ids written in tokenizer.json: the tokens in the
/// order of their written ids (equal ids in the document's order), each given its id in the model's vocabulary when its
/// content is an entry there, the id of an earlier added token with the same content, or else the next id from the
/// vocabulary's size upward. A token with empty content is left out, and a content added twice is one token with the
/// later one's flags. Also returns `(content, written id, id)` for each token whose written id is not its id.
// UPSTREAM tokenizers a73dbb3f65b2 tokenizers/tk-serialize/src/from_json/added_tokens.rs read_added_tokens (the order),
// then add_tokens (the ids)
fn number_added(tokens: Vec<AddedToken>, vocab: &HashMap<String, u32>) -> (Vec<AddedToken>, Vec<(String, u32, u32)>) {
    let mut tokens = tokens;
    tokens.sort_by_key(|token| token.id);
    let mut next = u32::try_from(vocab.len()).unwrap_or(u32::MAX);
    let mut seen: HashMap<String, u32> = HashMap::new();
    let mut kept: std::collections::BTreeMap<u32, AddedToken> = std::collections::BTreeMap::new();
    let mut differs = Vec::new();
    for token in tokens.into_iter().filter(|token| !token.content.is_empty()) {
        let id = match seen.get(&token.content).or_else(|| vocab.get(&token.content)) {
            Some(&id) => id,
            None => {
                let id = next;
                next = next.saturating_add(1);
                id
            }
        };
        seen.insert(token.content.clone(), id);
        if token.id != id {
            differs.push((token.content.clone(), token.id, id));
        }
        kept.insert(id, AddedToken { id, ..token });
    }
    (kept.into_values().collect(), differs)
}

/// The one character of a string, or `None` when it has none or several.
fn single_char(text: &str) -> Option<char> {
    let mut chars = text.chars();
    chars.next().filter(|_| chars.next().is_none())
}

/// Whitespace for added-token stripping.
///
/// The ASCII space and 0x09 to 0x0D, and above 0x7F whatever Rust's `char::is_whitespace` says, as in the engine.
fn is_strip_whitespace(c: char) -> bool {
    matches!(c, ' ' | '\u{09}'..='\u{0D}') || (!c.is_ascii() && c.is_whitespace())
}

/// A word character for the `single_word` test.
///
/// Alphabetic, a decimal digit, connector punctuation, a mark, U+200C or U+200D, as in the engine.
fn is_word_char(c: char) -> bool {
    c.is_alphabetic()
        || matches!(c, '\u{200C}' | '\u{200D}')
        || matches!(
            get_general_category(c),
            GeneralCategory::DecimalNumber
                | GeneralCategory::ConnectorPunctuation
                | GeneralCategory::NonspacingMark
                | GeneralCategory::SpacingMark
                | GeneralCategory::EnclosingMark
        )
}

impl HfTokenizer {
    /// Reads and builds the tokenizer from a `tokenizer.json` file.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] when the file cannot be read, [`Error::Unsupported`] when it is larger than
    /// [`MAX_TOKENIZER_BYTES`], [`Error::Json`] when it is not JSON, and the errors of
    /// [`HfTokenizer::from_json`].
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = crate::read_at_most(path, MAX_TOKENIZER_BYTES)?.ok_or_else(|| {
            unsupported(path, format!("the file holds more than the limit of {MAX_TOKENIZER_BYTES} bytes"))
        })?;
        let doc: Value = serde_json::from_slice(&text)
            .map_err(|e| Error::Json { path: path.to_path_buf(), detail: e.to_string() })?;
        Self::from_json(&doc, path)
    }

    /// Builds the tokenizer from the parsed document. `path` is only used in error messages.
    ///
    /// # Errors
    ///
    /// [`Error::Malformed`] when the document breaks the format, and [`Error::Unsupported`] when it
    /// uses a component this module does not run (see the file header).
    pub fn from_json(doc: &Value, path: &Path) -> Result<Self> {
        if !doc.is_object() {
            return Err(malformed(path, "the document is not a JSON object"));
        }
        // 2.0 is read as 2.0; 1.0 is not read as a hybrid but upgraded first.
        let legacy = match doc.get("version").and_then(Value::as_str) {
            Some("2.0") => false,
            Some("1.0") => true,
            _ if doc.get("model").is_some() => true,
            _ => return Err(malformed(path, "not a tokenizer.json: no version and no model")),
        };
        let mut loader = Loader { path, legacy, warnings: Vec::new() };
        let null = Value::Null;
        let part = |key: &str| doc.get(key).unwrap_or(&null);

        let normalizer = loader.normalizer(part("normalizer"))?;
        let mut splits = Vec::new();
        let mut byte_level = false;
        loader.pre_tokenizer(part("pre_tokenizer"), &mut splits, &mut byte_level, false)?;
        // The document's truncation and padding objects are the encoder's defaults, which its caller may replace.
        // DECISION: both are turned off; see the module header. Padding only concerns batches, which
        // this module does not encode, so only truncation is worth a warning.
        if let Some(max_length) = part("truncation").get("max_length").and_then(Value::as_u64) {
            loader.warnings.push(Warning {
                rule: Some(crate::rules::HF_TRUNCATION.id),
                message: format!(
                    "tokenizer.json asks for truncation to {max_length} tokens; text is not truncated here, as \
                     transformers does not truncate unless asked on the call"
                ),
            });
        }
        let template = loader.post_processor(part("post_processor"))?;
        let model = loader.model(doc.get("model").ok_or_else(|| malformed(path, "no model"))?, byte_level)?;
        // A byte-level model does not use the configured decoder, so one this
        // module could not run is no reason to refuse the file.
        let decoder = if model.byte_level { None } else { loader.decoder(part("decoder"))? };
        // An added token with empty content is ignored, as the engine ignores it; the others are numbered as the engine
        // numbers them, whatever ids are written (`number_added`).
        let (added, renumbered) = number_added(loader.added_tokens(doc)?, &model.vocab);
        let mut warnings = loader.warnings;
        for (content, written, id) in renumbered {
            warnings.push(Warning {
                rule: Some(crate::rules::HF_ADDED_TOKEN_IDS.id),
                message: format!("the added token {content:?} is written with id {written} and gets the id {id}"),
            });
        }

        let mut probe = HfTokenizer {
            path: path.to_path_buf(),
            model,
            normalizer,
            splits,
            template,
            decoder,
            raw_added: AddedSet::default(),
            normalized_added: AddedSet::default(),
            added_by_id: HashMap::new(),
            added: Vec::new(),
            texts: Vec::new(),
            bos: None,
            eos: None,
            end_of_generation: Vec::new(),
            warnings: Vec::new(),
        };
        // The form of an added token that is matched in normalized text is the tokenizer's whole normalizer chain
        // run on the token's content alone, as text that does not open the sequence. With no normalizer the form
        // is the content. A form that comes out empty is put in no matcher and never matches.
        //
        // The matcher gets a copy with the normalized form as its content; `added` keeps the content
        // as written, which is what the token decodes to.
        let mut normalized_added = Vec::new();
        for token in added.iter().filter(|token| token.normalized) {
            let form = probe.normalize(&token.content, 1)?;
            if !form.is_empty() {
                normalized_added.push(AddedToken { content: form, ..token.clone() });
            }
        }

        let top = probe.model.vocab.values().chain(added.iter().map(|token| &token.id)).max().copied();
        // DECISION: ids are dense in real files (a few added tokens may sit beyond the vocabulary). An id far beyond
        // the number of entries would make the table of texts by id take gigabytes, so the file is refused.
        let entries = probe.model.vocab.len() + added.len();
        if let Some(top) = top
            && top as usize > entries.saturating_mul(2).saturating_add(1 << 16)
        {
            return Err(malformed(path, format!("the token id {top} is far beyond the {entries} tokens the file has")));
        }
        let mut texts = vec![None; top.map_or(0, |top| top as usize + 1)];
        for (text, &id) in &probe.model.vocab {
            texts[id as usize] = Some(text.clone());
        }
        probe.added_by_id = added.iter().enumerate().map(|(i, token)| (token.id, i)).collect();
        probe.raw_added = AddedSet::new(added.iter().filter(|token| !token.normalized).cloned().collect());
        probe.normalized_added = AddedSet::new(normalized_added);
        probe.added = added;
        probe.texts = texts;
        probe.warnings = warnings;
        Ok(probe)
    }

    /// Notes made while loading, for the user.
    pub fn warnings(&self) -> &[Warning] {
        &self.warnings
    }

    /// Adds warnings to the tokenizer's own: those of the files read beside it.
    pub(crate) fn warn(&mut self, warnings: Vec<Warning>) {
        self.warnings.extend(warnings);
    }

    /// One more than the highest token id, over the model's vocabulary and the added tokens.
    pub fn n_vocab(&self) -> usize {
        self.texts.len()
    }

    /// The id of the token whose text is exactly `text`: an added token first, then the vocabulary.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.added
            .iter()
            .find(|token| token.content == text)
            .map(|token| token.id)
            .or_else(|| self.model.vocab.get(text).copied())
    }

    /// The stored text of a token: an added token's content, else the vocabulary entry.
    pub fn token_text(&self, id: u32) -> Option<&str> {
        match self.added_by_id.get(&id) {
            Some(&i) => Some(self.added[i].content.as_str()),
            None => self.texts.get(id as usize)?.as_deref(),
        }
    }

    /// The BOS token, when the directory's tokenizer_config.json names one.
    pub fn bos(&self) -> Option<u32> {
        self.bos
    }

    /// The EOS token, when the directory's tokenizer_config.json names one.
    pub fn eos(&self) -> Option<u32> {
        self.eos
    }

    /// The tokens that end the model's reply, in id order.
    pub fn end_of_generation(&self) -> &[u32] {
        &self.end_of_generation
    }

    /// Sets the BOS and EOS tokens. tokenizer.json does not name them; the files beside it do.
    #[doc(hidden)]
    pub fn set_bos_eos(&mut self, bos: Option<u32>, eos: Option<u32>) {
        self.bos = bos;
        self.eos = eos;
    }

    /// Sets the tokens that end the model's reply.
    pub fn set_end_of_generation(&mut self, mut ids: Vec<u32>) {
        ids.sort_unstable();
        ids.dedup();
        self.end_of_generation = ids;
    }

    /// Replaces the post-processor with "BOS if `add_bos`, the text, EOS if `add_eos`".
    ///
    /// LlamaTokenizerFast "rebuilds tokenizer.json's
    /// post_processor as a TemplateProcessing from them (update_post_processor), so for that class the
    /// config flags win over the stored post_processor."
    ///
    /// A flag that is set while its token is unknown adds nothing.
    #[doc(hidden)]
    pub fn rebuild_template(&mut self, add_bos: bool, add_eos: bool) {
        let mut pieces = Vec::new();
        if let Some(bos) = self.bos.filter(|_| add_bos) {
            pieces.push(TemplatePiece::Ids(vec![bos]));
        }
        pieces.push(TemplatePiece::Sequence);
        if let Some(eos) = self.eos.filter(|_| add_eos) {
            pieces.push(TemplatePiece::Ids(vec![eos]));
        }
        self.template = Some(pieces);
    }

    /// Encodes text into token ids.
    ///
    /// - `add_special`: run the post-processor, which usually puts BOS in front. A chat prompt is
    ///   encoded without, because the chat template writes BOS itself.
    /// - `parse_special`: text such as `<|im_end|>` becomes the special token. With `false`, special
    ///   tokens are treated as ordinary text (the engine's `encode_special_tokens`), so that text typed
    ///   by a user cannot inject control tokens.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when a regular expression of the tokenizer fails at run time (it hit
    /// fancy-regex's backtracking limit).
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Result<Vec<u32>> {
        let encode_special_tokens = !parse_special;
        let mut ids = Vec::new();
        // Added tokens with normalized false are matched on the raw input first. The text between them is
        // normalized, and the tokens with normalized true are then matched on that normalized text.
        for segment in split_added(text, &self.raw_added, encode_special_tokens) {
            let (raw, at) = match segment {
                Segment::Token(id) => {
                    ids.push(id);
                    continue;
                }
                Segment::Text(raw, at) => (raw, at),
            };
            let normalized = self.normalize(raw, at)?;
            for segment in split_added(&normalized, &self.normalized_added, encode_special_tokens) {
                match segment {
                    Segment::Token(id) => ids.push(id),
                    Segment::Text(piece, _) => {
                        for word in self.pre_tokenize(piece)? {
                            self.bpe(word, &mut ids);
                        }
                    }
                }
            }
        }
        // The post-processor.
        match &self.template {
            Some(template) if add_special => {
                let mut out = Vec::with_capacity(ids.len() + 2);
                for piece in template {
                    match piece {
                        TemplatePiece::Sequence => out.extend_from_slice(&ids),
                        TemplatePiece::Ids(fixed) => out.extend_from_slice(fixed),
                    }
                }
                Ok(out)
            }
            _ => Ok(ids),
        }
    }

    /// Normalizes one text segment; `at` is its byte offset in the whole input. Each segment is normalized on its own, so a Prepend adds its string to every segment.
    fn normalize(&self, text: &str, at: usize) -> Result<String> {
        match &self.normalizer {
            Some(normalizer) if !text.is_empty() => self.normalize_with(normalizer, text.to_string(), at),
            _ => Ok(text.to_string()),
        }
    }

    fn normalize_with(&self, normalizer: &Normalizer, text: String, at: usize) -> Result<String> {
        let limit = length_limit(&text);
        apply_normalizer(normalizer, text, at, limit, &self.path)
    }

    /// Runs a normalizer given as tokenizer.json gives it (a `Sequence` and its members) on `text`, outside any
    /// tokenizer: DeepSeek-V4.1's Engram token map is made by normalizing each token's text with a normalizer of
    /// its own.
    ///
    /// # Errors
    ///
    /// As [`HfTokenizer::from_json`] for a normalizer it does not read.
    #[doc(hidden)]
    pub fn normalize_str(normalizer: &Value, text: &str, path: &Path) -> Result<String> {
        let loader = Loader { path, legacy: false, warnings: Vec::new() };
        match loader.normalizer(normalizer)? {
            Some(n) if !text.is_empty() => apply_normalizer(&n, text.to_string(), 0, length_limit(text), path),
            _ => Ok(text.to_string()),
        }
    }

    /// Cuts normalized text into the pieces the model encodes one by one.
    // UPSTREAM tokenizers a73dbb3f65b2 tokenizers/tk-encode/src/pre_tokenizers/ (split.rs, sequence.rs, digits.rs) and
    // tk-encode/src/utils/unrolled_regex.rs (the patterns it has a matcher for, `Grammar`).
    fn pre_tokenize<'a>(&self, text: &'a str) -> Result<Vec<&'a str>> {
        let mut pieces = if text.is_empty() { Vec::new() } else { vec![text] };
        for step in &self.splits {
            let mut next = Vec::with_capacity(pieces.len());
            for piece in pieces {
                match step {
                    PreStep::Split(split) => self.split(split, piece, &mut next)?,
                    PreStep::Digits { individual } => digit_runs(piece, *individual, &mut next),
                }
            }
            pieces = next;
        }
        Ok(pieces)
    }

    /// Cuts `text` at the matches of one Split, by its behaviour.
    fn split<'a>(&self, split: &Split, text: &'a str, out: &mut Vec<&'a str>) -> Result<()> {
        // Segments that cover the text: (start, end, is a match). Empty matches are skipped.
        let mut segments = Vec::new();
        let mut pos = 0;
        for found in split.regex.find_iter(text) {
            let found = found.map_err(|e| regex_failed(&self.path, &e))?;
            if found.start() == found.end() {
                continue;
            }
            if found.start() > pos {
                segments.push((pos, found.start(), false));
            }
            segments.push((found.start(), found.end(), true));
            pos = found.end();
        }
        if pos < text.len() {
            segments.push((pos, text.len(), false));
        }
        match split.behavior {
            SplitBehavior::Isolated => out.extend(segments.iter().map(|&(start, end, _)| &text[start..end])),
            SplitBehavior::MergedWithNext => {
                // Walking from the end: a match joins the piece after it unless that was itself a match. Segments are adjacent, so joining two is extending a byte range.
                let mut ranges: Vec<(usize, usize)> = Vec::new();
                let mut previous_was_match = false;
                for &(start, end, is_match) in segments.iter().rev() {
                    match ranges.last_mut() {
                        Some(last) if is_match && !previous_was_match => last.0 = start,
                        _ => ranges.push((start, end)),
                    }
                    previous_was_match = is_match;
                }
                out.extend(ranges.iter().rev().map(|&(start, end)| &text[start..end]));
            }
            SplitBehavior::Removed => {
                out.extend(
                    segments.iter().filter(|&&(_, _, is_match)| !is_match).map(|&(start, end, _)| &text[start..end]),
                );
            }
            // Walking forward: with MergedWithPrevious a match joins the piece before it unless that was a match
            // too, and with Contiguous neighbours of one kind join. Segments are adjacent, so joining two is extending a byte range.
            SplitBehavior::MergedWithPrevious | SplitBehavior::Contiguous => {
                let mut ranges: Vec<(usize, usize)> = Vec::new();
                let mut previous_was_match = false;
                for &(start, end, is_match) in &segments {
                    let join = if split.behavior == SplitBehavior::Contiguous {
                        is_match == previous_was_match
                    } else {
                        is_match && !previous_was_match
                    };
                    match ranges.last_mut() {
                        Some(last) if join => last.1 = end,
                        _ => ranges.push((start, end)),
                    }
                    previous_was_match = is_match;
                }
                out.extend(ranges.iter().map(|&(start, end)| &text[start..end]));
            }
        }
        Ok(())
    }

    /// Encodes one piece with the BPE model, appending its ids to `out`.
    // UPSTREAM tokenizers a73dbb3f65b2 tokenizers/tk-encode/src/models/bpe/model.rs (`tokenize_pipeline`): the same ids,
    // by the plain method (the lowest-ranked pair merged first, over and over), not by its tables.
    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        let model = &self.model;
        let mut symbols: Vec<u32> = Vec::with_capacity(piece.len());
        if model.byte_level {
            // With ignore_merges, a piece that is itself a vocabulary entry comes out as that entry, without
            // merging. The 2.0 engine, tokenizers 0.22 and llama.cpp agree on this.
            if model.ignore_merges
                && let Some(&id) = model.vocab.get(&bytes::encode(piece))
            {
                out.push(id);
                return;
            }
            // A byte without a token: the unknown token or nothing (see the DECISION where the
            // vocabulary is loaded).
            let mut in_unknown_run = false;
            for byte in piece.bytes() {
                if let Some(id) = model.byte_ids[usize::from(byte)] {
                    symbols.push(id);
                    in_unknown_run = false;
                } else if let Some(unk) = model.unk {
                    if !(model.fuse_unk && in_unknown_run) {
                        symbols.push(unk);
                    }
                    in_unknown_run = true;
                }
            }
        } else {
            // `convert_chars`: one symbol per character, with three fallbacks for a character the
            // vocabulary does not have.
            let mut in_unknown_run = false;
            let mut buffer = [0u8; 4];
            for c in piece.chars() {
                let text: &str = c.encode_utf8(&mut buffer);
                if let Some(&id) = model.vocab.get(text) {
                    symbols.push(id);
                    in_unknown_run = false;
                } else if let Some(byte_ids) = &model.byte_fallback_ids {
                    symbols.extend(text.bytes().map(|byte| byte_ids[usize::from(byte)]));
                    in_unknown_run = false;
                } else if let Some(unk) = model.unk {
                    if !(model.fuse_unk && in_unknown_run) {
                        symbols.push(unk);
                    }
                    in_unknown_run = true;
                }
                // Otherwise the character is dropped.
            }
        }
        // Merge the adjacent pair of lowest rank, the leftmost on a tie, until no pair merges.
        crate::merge::merge(&mut symbols, |&left, &right| model.merges.get(&(left, right)).copied());
        out.extend(symbols);
    }

    /// Decodes ids to text bytes.
    ///
    /// The result of a byte-level model can end inside a UTF-8 character, because one character may be
    /// spread over several tokens; the caller decides what to do with an incomplete tail (the engine
    /// replaces invalid bytes with U+FFFD at this point, which [`String::from_utf8_lossy`] does).
    ///
    /// - `unparse_special`: print special tokens such as `<|im_end|>` as their text. `false` is the
    ///   engine's `skip_special_tokens`.
    /// - `remove_special` has no meaning here and is ignored: it exists for the GGUF tokenizer, whose
    ///   decoder can drop a leading BOS and trailing EOS. Here `unparse_special = false` drops every
    ///   special token already.
    pub fn decode(&self, ids: &[u32], remove_special: bool, unparse_special: bool) -> Vec<u8> {
        self.decode_keeping(ids, remove_special, unparse_special, &[])
    }

    /// [`HfTokenizer::decode`], with the tokens `kept` given as their text whatever `unparse_special` says.
    #[doc(hidden)]
    pub fn decode_keeping(&self, ids: &[u32], _remove_special: bool, unparse_special: bool, kept: &[u32]) -> Vec<u8> {
        let skip_special_tokens = !unparse_special;
        let added = |id: u32| self.added_by_id.get(&id).map(|&i| &self.added[i]);
        if self.model.byte_level {
            // `decode_byte_level`: "the configured decoder is not used".
            let mut out = Vec::new();
            for &id in ids {
                if let Some(token) = added(id) {
                    if !(skip_special_tokens && token.special && !kept.contains(&id)) {
                        out.extend_from_slice(token.content.as_bytes());
                    }
                } else if let Some(Some(text)) = self.texts.get(id as usize) {
                    for c in text.chars() {
                        match bytes::char_to_byte(c) {
                            Some(byte) => out.push(byte),
                            // DECISION: a vocabulary entry with a character outside the byte table
                            // cannot come out of byte-level merging, but a file may list one. The
                            // byte table has no answer for it; the character is printed as
                            // itself rather than dropped, so that the oddity is visible.
                            None => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
                        }
                    }
                }
            }
            return out;
        }
        let mut tokens: Vec<String> = Vec::with_capacity(ids.len());
        for &id in ids {
            match added(id) {
                Some(token) if skip_special_tokens && token.special && !kept.contains(&id) => {}
                Some(token) => tokens.push(token.content.clone()),
                None => tokens.extend(self.texts.get(id as usize).cloned().flatten()),
            }
        }
        match &self.decoder {
            None => tokens.join(" ").into_bytes(),
            Some(decoder) => {
                // A regex of a Replace decoder that fails at run time leaves the texts unchanged:
                // decoding has no error path, and the streaming caller could not act on one.
                decode_chain(decoder, tokens, &self.path).concat().into_bytes()
            }
        }
    }
}

impl HfTokenizer {
    /// The bytes of one token on its own, a special token as its text: what a grammar reads a token as
    /// ([`crate::grammar::Vocabulary`]; for a GGUF file, [`crate::gguf::GgufTokenizer::token_piece`]).
    ///
    /// DECISION: a grammar reads each token's own text, and a `tokenizer.json` has no text of one token for a
    /// decoder that works on the whole list: Metaspace and Strip take the space off the first token, Fuse joins
    /// before that. A token's text is taken as what it adds after another token (the decoding of the token twice,
    /// less its decoding once), and a `<0xNN>` token of a ByteFallback decoder as its byte. For the vocabularies
    /// that exist as both, this gives the GGUF file's pieces.
    pub fn token_piece(&self, id: u32) -> Vec<u8> {
        let Some(decoder) = &self.decoder else { return self.decode(&[id], false, true) };
        if self.model.byte_level || self.added_by_id.contains_key(&id) {
            return self.decode(&[id], false, true);
        }
        fn falls_back(decoder: &Decoder) -> bool {
            match decoder {
                Decoder::Sequence(parts) => parts.iter().any(falls_back),
                other => matches!(other, Decoder::ByteFallback),
            }
        }
        let byte = self.texts.get(id as usize).and_then(|text| text.as_deref()).and_then(byte_token);
        if let Some(byte) = byte.filter(|_| falls_back(decoder)) {
            return vec![byte];
        }
        let once = self.decode(&[id], false, true);
        let twice = self.decode(&[id, id], false, true);
        match twice.strip_prefix(once.as_slice()) {
            Some(added) => added.to_vec(),
            None => once,
        }
    }
}

/// Cuts added tokens out of `text` (the engine's SpecialSegmentIterator and extract_next). Offsets are bytes of
/// the UTF-8 text.
// UPSTREAM tokenizers a73dbb3f65b2 tokenizers/tk-encode/src/tokenizer/pipeline/mod.rs (`SpecialSegmentIterator`,
// `extract_next`) and tk-encode/src/vocab/bucket_added_vocabulary.rs (`is_single_word`).
fn split_added<'a>(text: &'a str, set: &AddedSet, encode_special_tokens: bool) -> Vec<Segment<'a>> {
    let mut out = Vec::new();
    let mut offset = 0;
    while offset < text.len() {
        let mut found = None;
        let mut search = offset;
        while let Some((token, mut start, mut end)) = set.leftmost_longest(text, search) {
            // With encode_special_tokens a special token is not cut out, and its text goes through the model.
            if encode_special_tokens && token.special {
                search = end;
                continue;
            }
            // single_word refuses a match with a word character on either side of it, and the search then
            // starts again one byte after where the match started. The look
            // backwards goes no further than where this search started.
            if token.single_word {
                let before = if start > search { text[..start].chars().next_back() } else { None };
                let after = text[end..].chars().next();
                if before.is_some_and(is_word_char) || after.is_some_and(is_word_char) {
                    search = start + 1;
                    continue;
                }
            }
            // lstrip widens the match to the left over whitespace, but not past the end of the match before;
            // rstrip widens it to the right over whitespace.
            if token.lstrip {
                start = text[..start].trim_end_matches(is_strip_whitespace).len().max(offset);
            }
            if token.rstrip {
                end = text.len() - text[end..].trim_start_matches(is_strip_whitespace).len();
            }
            found = Some((token.id, start, end));
            break;
        }
        let Some((id, start, end)) = found else {
            out.push(Segment::Text(&text[offset..], offset));
            break;
        };
        if start > offset {
            out.push(Segment::Text(&text[offset..start], offset));
        }
        out.push(Segment::Token(id));
        offset = end;
    }
    out
}

/// Runs one decoder component over the token texts.
// UPSTREAM tokenizers a73dbb3f65b2 tokenizers/tk-encode/src/decoders/ (one file for each decoder).
fn decode_chain(decoder: &Decoder, tokens: Vec<String>, path: &Path) -> Vec<String> {
    match decoder {
        Decoder::Sequence(parts) => parts.iter().fold(tokens, |tokens, part| decode_chain(part, tokens, path)),
        Decoder::Fuse => vec![tokens.concat()],
        Decoder::Replace(pattern, content) => {
            // A decoder works on one token's text at a time: 64 KiB is far beyond any token.
            tokens
                .into_iter()
                .map(|token| pattern.replace_all(&token, content, 1 << 16, path).unwrap_or(token))
                .collect()
        }
        Decoder::Strip { content, start, stop } => tokens
            .into_iter()
            .map(|token| {
                let chars: Vec<char> = token.chars().collect();
                let mut from = 0;
                while from < (*start).min(chars.len()) && chars[from] == *content {
                    from += 1;
                }
                let mut to = chars.len();
                for _ in 0..*stop {
                    if to > from && chars[to - 1] == *content {
                        to -= 1;
                    } else {
                        break;
                    }
                }
                chars[from..to].iter().collect()
            })
            .collect(),
        Decoder::ByteFallback => {
            // A run of <0xNN> tokens becomes its UTF-8 text, or one U+FFFD for each byte when the run is not
            // valid UTF-8.
            fn flush(run: &mut Vec<u8>, out: &mut Vec<String>) {
                if run.is_empty() {
                    return;
                }
                match std::str::from_utf8(run) {
                    Ok(text) => out.push(text.to_string()),
                    Err(_) => out.extend(run.iter().map(|_| String::from('\u{FFFD}'))),
                }
                run.clear();
            }
            let mut out = Vec::with_capacity(tokens.len());
            let mut run = Vec::new();
            for token in tokens {
                match byte_token(&token) {
                    Some(byte) => run.push(byte),
                    None => {
                        flush(&mut run, &mut out);
                        out.push(token);
                    }
                }
            }
            flush(&mut run, &mut out);
            out
        }
        Decoder::Metaspace { replacement, keep_first } => tokens
            .into_iter()
            .enumerate()
            .map(|(k, token)| {
                let mut out = String::with_capacity(token.len());
                for c in token.chars() {
                    if c != *replacement {
                        out.push(c);
                    } else if k != 0 || *keep_first {
                        out.push(' ');
                    }
                }
                out
            })
            .collect(),
    }
}

/// The byte a `<0xNN>` token stands for; `None` for any other text.
fn byte_token(text: &str) -> Option<u8> {
    let hex = text.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// The `Digits` pre-tokenizer: cuts `text` into
/// numbers and everything else. A number is a character of general category Nd, Nl or No.
///
/// With `individual` every such character is a piece by itself; without, a run of them is one piece.
/// What lies between is one piece per run either way.
///
/// The engine has Unicode tables of its own. The categories here come from the `unicode-general-category` crate,
/// as elsewhere in this file. A
/// character whose category differs between Unicode versions may be cut differently.
fn digit_runs<'a>(text: &'a str, individual: bool, out: &mut Vec<&'a str>) {
    let numeric = |c: char| {
        matches!(
            get_general_category(c),
            GeneralCategory::DecimalNumber | GeneralCategory::LetterNumber | GeneralCategory::OtherNumber
        )
    };
    let mut start = 0;
    let mut previous: Option<bool> = None;
    for (offset, c) in text.char_indices() {
        let is_number = numeric(c);
        // A piece ends where the kind changes, and before and after every isolated digit.
        if previous.is_some_and(|p| p != is_number || (individual && is_number)) {
            out.push(&text[start..offset]);
            start = offset;
        }
        previous = Some(is_number);
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
}

/// One normalizer component applied; `at` is the segment's byte offset in the whole input.
/// `limit` is the most bytes the text may grow to ([`length_limit`] of the text before any normalizer ran).
fn apply_normalizer(normalizer: &Normalizer, text: String, at: usize, limit: usize, path: &Path) -> Result<String> {
    let text = match normalizer {
        Normalizer::Sequence(parts) => {
            let mut text = text;
            for part in parts {
                text = apply_normalizer(part, text, at, limit, path)?;
            }
            return Ok(text);
        }
        Normalizer::Nfc => text.nfc().collect(),
        Normalizer::Nfd => text.nfd().collect(),
        Normalizer::Nfkc => text.nfkc().collect(),
        Normalizer::Nfkd => text.nfkd().collect(),
        Normalizer::Prepend(prefix) => format!("{prefix}{text}"),
        Normalizer::Replace(pattern, content) => pattern.replace_all(&text, content, limit, path)?,
        Normalizer::Metaspace { replacement, prepend, drop_whitespace: true } => {
            // Only the first word of the very first segment counts as "first",
            // and only when no whitespace comes before it.
            let mut opens = at == 0 && !text.chars().next().is_some_and(char::is_whitespace);
            let mut out = String::with_capacity(text.len() + replacement.len());
            for word in text.split_whitespace() {
                let lead = *prepend == Prepend::Always || (*prepend == Prepend::First && opens);
                if lead && !word.starts_with(replacement.as_str()) {
                    out.push_str(replacement);
                }
                opens = false;
                out.push_str(word);
            }
            out
        }
        Normalizer::Metaspace { replacement, prepend, drop_whitespace: false } => {
            let lead = *prepend == Prepend::Always || (*prepend == Prepend::First && at == 0);
            let head = lead && !text.starts_with(' ') && !text.starts_with(replacement.as_str());
            // Only spaces are replaced; tabs and newlines stay.
            format!("{}{}", if head { replacement.as_str() } else { "" }, text.replace(' ', replacement))
        }
        Normalizer::Lowercase => text.chars().flat_map(char::to_lowercase).collect(),
        Normalizer::Strip { left, right } => {
            let t = if *left { text.trim_start() } else { text.as_str() };
            (if *right { t.trim_end() } else { t }).to_string()
        }
        Normalizer::StripAccents => text
            .chars()
            .filter(|&c| {
                !matches!(
                    get_general_category(c),
                    GeneralCategory::NonspacingMark | GeneralCategory::SpacingMark | GeneralCategory::EnclosingMark
                )
            })
            .collect(),
    };
    if text.len() > limit { Err(too_long(path)) } else { Ok(text) }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use serde_json::json;

    /// A byte-level tokenizer in the 1.0 shape Qwen and Llama 3 ship: every byte, three merges, and
    /// three added tokens. Also the fixture of the sidecar tests.
    pub(crate) fn byte_level_doc() -> Value {
        let mut vocab = serde_json::Map::new();
        for byte in 0..=255u8 {
            vocab.insert(String::from(bytes::byte_to_char(byte)), json!(byte));
        }
        for (i, merged) in ["he", "ll", "hell", "Ġw"].iter().enumerate() {
            vocab.insert((*merged).to_string(), json!(256 + i));
        }
        json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 260, "content": "<|end|>", "single_word": false, "lstrip": false, "rstrip": false,
                 "normalized": false, "special": true},
                {"id": 261, "content": "<tool>", "single_word": false, "lstrip": true, "rstrip": true,
                 "normalized": false, "special": false},
                {"id": 262, "content": "word", "single_word": true, "lstrip": false, "rstrip": false,
                 "normalized": false, "special": false},
            ],
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "\\s?\\p{L}+|\\s+(?!\\S)|\\s+|."}, "behavior": "Isolated",
                 "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            ]},
            "post_processor": {"type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "<|end|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
                "special_tokens": {"<|end|>": {"id": "<|end|>", "ids": [260], "tokens": ["<|end|>"]}}},
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": vocab, "merges": ["#version: 0.2", "h e", "l l", "he ll", "Ġ w"],
                      "ignore_merges": false},
        })
    }

    fn load(doc: &Value) -> HfTokenizer {
        HfTokenizer::from_json(doc, Path::new("test/tokenizer.json")).expect("loads")
    }

    #[test]
    fn bpe_dropout_of_zero_is_no_dropout() {
        // 0.0 is as no dropout; above 0.0 is not implemented; outside 0.0..=1.0 the engine refuses it.
        let plain = load(&byte_level_doc());
        for (dropout, outcome) in [
            (serde_json::json!(0.0), "loads"),
            (serde_json::json!(0), "loads"),
            (serde_json::json!(0.1), "unsupported"),
            (serde_json::json!(1.5), "malformed"),
            (serde_json::json!("0"), "malformed"),
        ] {
            let mut doc = byte_level_doc();
            doc["model"]["dropout"] = dropout.clone();
            match (HfTokenizer::from_json(&doc, Path::new("test/tokenizer.json")), outcome) {
                (Ok(tokenizer), "loads") => {
                    assert_eq!(
                        tokenizer.encode("hello world", false, false).unwrap(),
                        plain.encode("hello world", false, false).unwrap()
                    )
                }
                (Err(Error::Unsupported { .. }), "unsupported") | (Err(Error::Malformed { .. }), "malformed") => {}
                (result, _) => panic!("dropout {dropout}: expected {outcome}, got {:?}", result.err()),
            }
        }
    }

    #[test]
    fn byte_level_merges_in_rank_order() {
        let tokenizer = load(&byte_level_doc());
        // "hello" -> h e l l o -> he l l o -> he ll o -> hell o.
        assert_eq!(tokenizer.encode("hello", false, true).unwrap(), [258, u32::from(b'o')]);
        // " w" is one pre-token with its space, spelled \u{120}w.
        assert_eq!(tokenizer.encode("hello w", false, true).unwrap(), [258, u32::from(b'o'), 259]);
        assert_eq!(tokenizer.decode(&[258, u32::from(b'o'), 259], false, false), b"hello w");
    }

    #[test]
    fn template_only_with_add_special() {
        let tokenizer = load(&byte_level_doc());
        assert_eq!(tokenizer.encode("he", true, true).unwrap(), [260, 256]);
        assert_eq!(tokenizer.encode("he", false, true).unwrap(), [256]);
    }

    #[test]
    fn special_tokens_parse_or_stay_text() {
        let tokenizer = load(&byte_level_doc());
        assert_eq!(tokenizer.encode("he<|end|>", false, true).unwrap(), [256, 260]);
        let plain = tokenizer.encode("he<|end|>", false, false).unwrap();
        assert!(!plain.contains(&260), "with parse_special false the text goes through the model");
        assert_eq!(tokenizer.decode(&plain, false, false), b"he<|end|>");
        // Decoding skips specials unless asked to print them.
        assert_eq!(tokenizer.decode(&[256, 260], false, false), b"he");
        assert_eq!(tokenizer.decode(&[256, 260], false, true), b"he<|end|>");
    }

    #[test]
    fn strip_and_single_word() {
        let tokenizer = load(&byte_level_doc());
        // lstrip and rstrip swallow the whitespace around <tool>.
        assert_eq!(tokenizer.encode("he \t<tool>\n he", false, true).unwrap(), [256, 261, 256]);
        // single_word: "word" alone matches, inside "swordy" it does not.
        assert_eq!(tokenizer.encode("word", false, true).unwrap(), [262]);
        assert!(!tokenizer.encode("swordy", false, true).unwrap().contains(&262));
        assert_eq!(tokenizer.encode("a word.", false, true).unwrap()[2], 262);
    }

    #[test]
    fn ignore_merges_takes_the_whole_word() {
        let mut doc = byte_level_doc();
        // "hello" as an entry that merging cannot reach.
        doc["model"]["vocab"]["hello"] = json!(270);
        assert_eq!(load(&doc).encode("hello", false, true).unwrap(), [258, u32::from(b'o')]);
        doc["model"]["ignore_merges"] = json!(true);
        assert_eq!(load(&doc).encode("hello", false, true).unwrap(), [270]);
    }

    /// A character-level tokenizer in the shape Llama 2 ships.
    fn char_level_doc() -> Value {
        let mut vocab = serde_json::Map::new();
        vocab.insert("<unk>".into(), json!(0));
        vocab.insert("<s>".into(), json!(1));
        for byte in 0..=255u8 {
            vocab.insert(format!("<0x{byte:02X}>"), json!(2 + u32::from(byte)));
        }
        for (i, text) in ["▁", "h", "i", "▁h", "▁hi"].iter().enumerate() {
            vocab.insert((*text).to_string(), json!(300 + i));
        }
        json!({
            "version": "1.0",
            "added_tokens": [{"id": 1, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false,
                              "normalized": false, "special": true}],
            "normalizer": {"type": "Sequence", "normalizers": [
                {"type": "Prepend", "prepend": "▁"},
                {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]},
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"}, {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
            "model": {"type": "BPE", "vocab": vocab, "merges": [["▁", "h"], ["▁h", "i"]], "unk_token": "<unk>",
                      "fuse_unk": true, "byte_fallback": true},
        })
    }

    #[test]
    fn char_level_with_byte_fallback_round_trips() {
        let tokenizer = load(&char_level_doc());
        // "hi \u{e9}" -> "\u{2581}hi\u{2581}\u{e9}": \u{e9} is not in the vocab and becomes its two UTF-8 bytes.
        let ids = tokenizer.encode("hi é", false, true).unwrap();
        assert_eq!(ids, [304, 300, 2 + 0xC3, 2 + 0xA9]);
        assert_eq!(tokenizer.decode(&ids, false, false), "hi é".as_bytes());
        // Half a character decodes to U+FFFD.
        assert_eq!(tokenizer.decode(&[304, 2 + 0xC3], false, false), "hi\u{FFFD}".as_bytes());
    }

    #[test]
    fn prepend_applies_to_each_segment() {
        let tokenizer = load(&char_level_doc());
        // The text after <s> is a segment of its own and gets its own "\u{2581}".
        assert_eq!(tokenizer.encode("hi<s>hi", false, true).unwrap(), [304, 1, 304]);
    }

    #[test]
    fn normalized_added_tokens_match_their_normalized_form() {
        let mut doc = char_level_doc();
        doc["added_tokens"] = json!([
            {"id": 263, "content": "hi", "normalized": true, "special": false},
            {"id": 264, "content": "", "normalized": false, "special": false},
        ]);
        let tokenizer = load(&doc);
        // Prepend adds its string to the content, so the form is "\u{2581}hi", which is what the
        // normalized text "\u{2581}hi" holds. The token keeps its own text for decoding.
        assert_eq!(tokenizer.encode("hi", false, true).unwrap(), [263]);
        assert_eq!(tokenizer.token_id("hi"), Some(263));
        // The token with empty content is ignored: it has no id. (The vocabulary's own ids reach 304.)
        assert_eq!(tokenizer.n_vocab(), 305);
    }

    /// Added tokens get the ids the engine gives them, in the order of their written ids, from the vocabulary's size
    /// upward, and a written id that differs is a warning: on a vocabulary of 260, one token written 300, and two
    /// written in falling order.
    #[test]
    fn added_tokens_are_numbered_as_the_engine_numbers_them() {
        let token = |id: u32, content: &str| {
            json!({"id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
                   "normalized": false, "special": true})
        };
        let ids = |added: Value| {
            let mut doc = byte_level_doc();
            doc["added_tokens"] = added;
            doc["post_processor"] = Value::Null;
            let tokenizer = load(&doc);
            let warned =
                tokenizer.warnings().iter().filter(|w| w.rule == Some(crate::rules::HF_ADDED_TOKEN_IDS.id)).count();
            (tokenizer.token_id("<a>"), tokenizer.token_id("<b>"), warned)
        };
        // One token written as 300 gets 260.
        assert_eq!(ids(json!([token(300, "<a>")])), (Some(260), None, 1));
        // Written 301 and 300, in that order: ordered by the written ids, <b> (300) gets 260 and <a> (301) 261.
        assert_eq!(ids(json!([token(301, "<a>"), token(300, "<b>")])), (Some(261), Some(260), 2));
        // Written 261 and 260, in that order: the same, and the ids written for both are the ones they get.
        assert_eq!(ids(json!([token(261, "<a>"), token(260, "<b>")])), (Some(261), Some(260), 0));
        // A token whose content is in the vocabulary takes the vocabulary's id; the same content twice is one token.
        assert_eq!(ids(json!([token(260, "he"), token(262, "<a>"), token(263, "<a>")])).0, Some(260));
    }

    #[test]
    fn sequence_post_processor_keeps_the_member_that_adds_tokens() {
        let template = json!({"type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}}});
        let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false});
        let sequence = |members: Vec<&Value>| json!({"type": "Sequence", "processors": members});
        let mut doc = char_level_doc();

        doc["post_processor"] = sequence(vec![&byte_level, &template]);
        assert_eq!(load(&doc).encode("hi", true, true).unwrap(), [1, 304]);
        // A 1.0 ByteLevel post-processor is none, alone or as the only kind in a Sequence.
        doc["post_processor"] = sequence(vec![&byte_level, &byte_level]);
        let tokenizer = load(&doc);
        assert_eq!(tokenizer.encode("hi", true, true).unwrap(), [304]);
        assert!(tokenizer.warnings().is_empty());
        // Two members that add tokens, and an empty Sequence, are errors of the upgrade pass.
        for members in [vec![&template, &template], vec![]] {
            doc["post_processor"] = sequence(members);
            assert!(HfTokenizer::from_json(&doc, Path::new("t.json")).is_err());
        }
    }

    #[test]
    fn split_patterns_run_as_the_engine_runs_them_or_warn() {
        let split = |pattern: &str, behavior: &str, invert: bool| json!({"type": "Split", "pattern": {"Regex": pattern}, "behavior": behavior, "invert": invert});
        let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
                                "use_regex": false});
        let with = |members: Vec<Value>| {
            let mut doc = byte_level_doc();
            doc["pre_tokenizer"] = json!({"type": "Sequence", "pretokenizers": members});
            load(&doc)
        };
        let warned = |tokenizer: &HfTokenizer| {
            tokenizer.warnings().iter().filter(|w| w.rule == Some(crate::rules::HF_SPLIT_PATTERN.id)).count()
        };
        // The fixture's own pattern is not one the engine recognises: it runs, with a warning.
        assert_eq!(warned(&load(&byte_level_doc())), 1);
        // A recognised pattern runs without one, as Isolated, and as Removed with invert.
        let gpt2 = SPLIT_GRAMMARS.iter().find(|(_, grammar)| *grammar == "Gpt2").unwrap().0;
        for (behavior, invert) in [("Isolated", false), ("Removed", true)] {
            let tokenizer = with(vec![split(gpt2, behavior, invert), byte_level.clone()]);
            assert_eq!(warned(&tokenizer), 0, "{behavior}");
            assert_eq!(tokenizer.encode("hello w", false, true).unwrap(), [258, u32::from(b'o'), 259]);
        }
        // With another behaviour the engine fails on it; here it runs with a warning.
        assert_eq!(warned(&with(vec![split(gpt2, "MergedWithNext", false), byte_level.clone()])), 1);

        // DeepSeek's three Splits: the members after the third are not run as splits. The fourth here
        // would cut every character apart, and "he" would not merge; the ByteLevel member still
        // makes the model byte-level.
        let mut members: Vec<Value> = DEEPSEEK_SPLITS.iter().map(|pattern| split(pattern, "Isolated", false)).collect();
        members.push(split(".", "Isolated", false));
        members.push(byte_level.clone());
        let tokenizer = with(members.clone());
        assert_eq!(warned(&tokenizer), 0);
        assert_eq!(tokenizer.encode("he", false, true).unwrap(), [256]);
        // The same members in another order are an ordinary Sequence: every member runs.
        members.swap(0, 3);
        assert_eq!(with(members).encode("he", false, true).unwrap(), [u32::from(b'h'), u32::from(b'e')]);
    }

    #[test]
    fn a_byte_level_pre_tokenizer_brings_the_gpt2_split() {
        // A 1.0 ByteLevel pre-tokenizer becomes byte_level on the model plus a Split on the
        // GPT-2 pattern, unless use_regex is false. The field's default is true.
        let mut doc = byte_level_doc();
        doc["pre_tokenizer"] = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true});
        let tokenizer = load(&doc);
        assert!(tokenizer.warnings().iter().all(|w| w.rule != Some(crate::rules::HF_SPLIT_PATTERN.id)));
        // " w" is a word of its own, so "\u{120}w" merges; without the split the whole text is one piece.
        assert_eq!(tokenizer.encode("hello w", false, true).unwrap(), [258, u32::from(b'o'), 259]);
        assert_eq!(tokenizer.encode("don't", false, true).unwrap().len(), 5);
    }

    #[test]
    fn digits_are_cut_from_the_rest() {
        fn cut(text: &str, individual: bool) -> Vec<&str> {
            let mut out = Vec::new();
            digit_runs(text, individual, &mut out);
            out
        }
        assert_eq!(cut("ab123 4\u{00BD}c", true), ["ab", "1", "2", "3", " ", "4", "\u{00BD}", "c"]);
        assert_eq!(cut("ab123 4\u{00BD}c", false), ["ab", "123", " ", "4\u{00BD}", "c"]);
        assert_eq!(cut("7", true), ["7"]);
        assert!(cut("", true).is_empty());
    }

    #[test]
    fn a_stored_truncation_is_not_applied() {
        let mut doc = byte_level_doc();
        doc["truncation"] = json!({"direction": "Right", "max_length": 1, "strategy": "LongestFirst", "stride": 0});
        let tokenizer = load(&doc);
        assert!(tokenizer.warnings().iter().any(|w| w.rule == Some(crate::rules::HF_TRUNCATION.id)));
        assert_eq!(tokenizer.encode("hello w", false, true).unwrap().len(), 3);
    }

    #[test]
    fn the_other_split_behaviours() {
        let tokenizer = load(&byte_level_doc());
        let cut = |behavior: SplitBehavior, text: &'static str| {
            let split = Split { regex: Regex::new("-").unwrap(), behavior };
            let mut out = Vec::new();
            tokenizer.split(&split, text, &mut out).unwrap();
            out
        };
        // A match joins the piece before it, unless that is a match too. Gemma splits at spaces so.
        assert_eq!(cut(SplitBehavior::MergedWithPrevious, "a-b--c-"), ["a-", "b-", "-", "c-"]);
        assert_eq!(cut(SplitBehavior::MergedWithPrevious, "-a"), ["-", "a"]);
        assert_eq!(cut(SplitBehavior::Removed, "a-b--c-"), ["a", "b", "c"]);
        // Neighbouring matches join; a piece between matches is its own kind.
        assert_eq!(cut(SplitBehavior::Contiguous, "a-b--c-"), ["a", "-", "b", "--", "c", "-"]);
    }

    #[test]
    fn merged_with_next_glues_matches_forward() {
        let tokenizer = load(&byte_level_doc());
        let split = Split { regex: Regex::new("-").unwrap(), behavior: SplitBehavior::MergedWithNext };
        let mut out = Vec::new();
        tokenizer.split(&split, "a-b--c-", &mut out).unwrap();
        // The walk from the end: of two matches in a row only the second joins what follows.
        assert_eq!(out, ["a", "-b", "-", "-c", "-"]);
    }

    #[test]
    fn metaspace_normalizer_and_decoder() {
        let mut doc = char_level_doc();
        doc["version"] = json!("2.0");
        doc["normalizer"] =
            json!({"type": "MetaspaceNormalizer", "replacement": "▁", "prepend": "first", "drop_whitespace": false});
        doc["decoder"] = json!({"type": "Sequence", "decoders": [
            {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first"}, {"type": "Fuse"}]});
        let tokenizer = load(&doc);
        assert_eq!(tokenizer.normalize("hi hi", 0).unwrap(), "▁hi▁hi");
        assert_eq!(tokenizer.normalize("hi hi", 7).unwrap(), "hi▁hi", "only the first segment gets the lead");
        assert_eq!(tokenizer.normalize(" hi", 0).unwrap(), "▁hi");
        assert_eq!(tokenizer.decode(&[304, 304], false, false), b"hi hi");
    }

    #[test]
    fn refusals() {
        let path = Path::new("t.json");
        let refuse = |doc: &Value| HfTokenizer::from_json(doc, path).unwrap_err().to_string();
        // The document is a JSON object.
        assert!(refuse(&json!([])).contains("not a JSON object"));
        // A 2.0 file must not carry 1.0 components.
        let mut doc = byte_level_doc();
        doc["version"] = json!("2.0");
        assert!(refuse(&doc).contains("ByteLevel pre-tokenizer"));
        // A model outside the scope.
        let mut doc = byte_level_doc();
        doc["model"] = json!({"type": "Unigram", "vocab": []});
        assert!(refuse(&doc).contains("Unigram"));
        // A merge that is not two parts.
        let mut doc = byte_level_doc();
        doc["model"]["merges"] = json!(["h e l"]);
        assert!(refuse(&doc).contains("not two parts"));
        // A vocab by file path is never opened.
        let mut doc = byte_level_doc();
        doc["model"]["files"] = json!("/etc/passwd");
        assert!(refuse(&doc).contains("file path"));
    }

    /// The converter's Engram normalizer for DeepSeek-V4.1 gives what the
    /// tokenizers library gives (0.23.3 under transformers 5.22.2, run 2026-12-03): accents stripped after NFD, the
    /// full lower-case mapping of each character, white space runs to one space, a lone space kept.
    #[test]
    fn the_engram_normalizer_matches_the_tokenizers_library() {
        let n = serde_json::json!({"type": "Sequence", "normalizers": [
            {"type": "NFKC"}, {"type": "NFD"}, {"type": "StripAccents"}, {"type": "Lowercase"},
            {"type": "Replace", "pattern": {"Regex": "[ \t\r\n]+"}, "content": " "},
            {"type": "Replace", "pattern": {"Regex": "^ $"}, "content": "\u{e000}"},
            {"type": "Strip", "strip_left": true, "strip_right": true},
            {"type": "Replace", "pattern": {"String": "\u{e000}"}, "content": " "}]});
        let path = Path::new("engram");
        for (text, want) in [
            ("  H\u{e9}llo\tW\u{d6}RLD  ", "hello world"),
            (" ", " "),
            ("\u{fb01} \u{130}stanbul \u{3a3}", "fi istanbul \u{3c3}"),
            ("\n\n", " "),
        ] {
            assert_eq!(HfTokenizer::normalize_str(&n, text, path).unwrap(), want, "{text:?}");
        }
    }

    /// The added tokens' trie finds what a search of every token at every position finds: the leftmost start, the
    /// longest token there, the first of tokens with the same text; and 5,000 tokens sharing their first byte cost
    /// nothing like 5,000 tries for each byte of the input.
    #[test]
    fn added_tokens_are_found_leftmost_and_longest() {
        let token = |id: u32, content: &str| AddedToken {
            id,
            content: content.into(),
            single_word: false,
            lstrip: false,
            rstrip: false,
            normalized: false,
            special: true,
        };
        let tokens = vec![
            token(0, "<a>"),
            token(1, "<a>b"),
            token(2, "<"),
            token(3, "<a>"),
            token(4, ""),
            token(5, "b<"),
            token(6, "<ab"),
        ];
        let set = AddedSet::new(tokens.clone());
        let direct = |text: &str, from: usize| -> Option<(u32, usize, usize)> {
            (from..text.len()).find_map(|start| {
                let mut best: Option<(u32, usize)> = None;
                for t in &tokens {
                    if !t.content.is_empty()
                        && text.as_bytes()[start..].starts_with(t.content.as_bytes())
                        && best.is_none_or(|(_, len)| t.content.len() > len)
                    {
                        best = Some((t.id, t.content.len()));
                    }
                }
                best.map(|(id, len)| (id, start, start + len))
            })
        };
        for text in ["x<a>by", "<ab<a><", "b<a>b", "nothing", "<<a", ""] {
            for from in 0..=text.len() {
                let found = set.leftmost_longest(text, from).map(|(t, s, e)| (t.id, s, e));
                assert_eq!(found, direct(text, from), "{text:?} from {from}");
            }
        }
        let many: Vec<AddedToken> = (0..5000).map(|i| token(i, &format!("<tok{i}>"))).collect();
        let set = AddedSet::new(many);
        let text = "<".repeat(100_000);
        let started = std::time::Instant::now();
        assert!(set.leftmost_longest(&text, 0).is_none());
        assert!(started.elapsed() < std::time::Duration::from_millis(500), "{:?}", started.elapsed());
    }
}
