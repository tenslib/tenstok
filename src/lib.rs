//! # tenstok: tokenizers, text to token ids and back
//!
//! A language model reads and writes numbers ("token ids"), not text. A tokenizer converts between the
//! two. Every model comes with its own tokenizer, stored either in the GGUF file's metadata or in a
//! Hugging Face `tokenizer.json`.
//!
//! | source | module | gives the ids of |
//! |---|---|---|
//! | GGUF `tokenizer.ggml.*` keys | [`gguf`] | the GGUF vocabulary, by its model and pre type |
//! | Hugging Face `tokenizer.json` | [`hf`] | transformers (the tokenizers library) |
//! | its sidecar files (`tokenizer_config.json`, ...) | [`hf_sidecars`] | transformers |
//! | a directory with only a SentencePiece `tokenizer.model` | [`hf_vocab`], then [`gguf`] | the GGUF vocabulary a conversion of the directory holds |
//!
//! The helpers [`bytes`] (the GPT-2 byte table) and [`split`] (cutting text into words before BPE, with
//! the patterns of each GGUF pre type) are shared by the byte-level BPE
//! implementations.
//!
//! [`Tokenizer`] is the one type over all of them, and [`Tokenizer::open`] makes it from a GGUF file or a model
//! directory:
//!
//! ```no_run
//! use tenstok::Tokenizer;
//!
//! let tokenizer = Tokenizer::open("model.gguf".as_ref())?;
//! // With the model's own special tokens around the text (BOS, if it adds one), and `<|...|>` in the text read
//! // as text, not as control tokens.
//! let ids = tokenizer.encode("Hello, world!", true, false)?;
//! let text = String::from_utf8_lossy(&tokenizer.decode(&ids, true, false)).into_owned();
//! println!("{ids:?} {text:?}");
//! # Ok::<(), tenstok::Error>(())
//! ```

pub mod bytes;
mod eog;
// The tables are data, not an interface: their sizes change with the llama.cpp commit they are made from. `pre` is
// the way to them.
#[doc(hidden)]
pub mod generated;
pub mod gguf;
pub mod hf;
pub mod hf_sidecars;
pub mod hf_vocab;
mod merge;
pub mod pre;
pub mod rules;
pub mod split;

// The libraries this one builds on, as the code names them: tensformats' readers, canonical model and error type,
// tensgrammar's vocabulary.
use tensformats as formats;
use tensformats::{canonical, error};
use tensgrammar as grammar;

pub use crate::canonical::Warning;
pub use crate::error::{Error, Result};

// The README's example is compiled with the documentation tests, so that it cannot go stale.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeExample;

/// The whole of the file at `path`, or `None` when it holds more than `max_bytes`. What is read is limited, not only
/// the size the file system reports: a special file (a pipe, a device) can report none and never end.
pub(crate) fn read_at_most(path: &std::path::Path, max_bytes: u64) -> Result<Option<Vec<u8>>> {
    use std::io::Read as _;
    let io = |source| Error::Io { path: path.to_path_buf(), source };
    let mut bytes = Vec::new();
    std::fs::File::open(path).map_err(io)?.take(max_bytes.saturating_add(1)).read_to_end(&mut bytes).map_err(io)?;
    Ok((bytes.len() as u64 <= max_bytes).then_some(bytes))
}

/// A tokenizer, from whichever source the model provides.
#[derive(Debug, Clone)]
pub enum Tokenizer {
    /// Built from a GGUF file's metadata.
    Gguf(Box<gguf::GgufTokenizer>),
    /// Built from a Hugging Face `tokenizer.json`; behaves as the `tokenizers` library.
    Hf(Box<hf::HfTokenizer>),
}

impl Tokenizer {
    /// Opens a model's tokenizer: a GGUF file's (its `tokenizer.ggml.*` keys), or a Hugging Face model directory's
    /// (`tokenizer.json` and the files beside it). `path` is the GGUF file, the directory, or the `tokenizer.json`
    /// in it. What the files say that a user should know is in [`Tokenizer::warnings`].
    ///
    /// A GGUF file is read whole into its description (mapped, not copied), strictly. A program that has the
    /// file's metadata already uses [`gguf::GgufTokenizer::from_metadata`].
    ///
    /// # Errors
    ///
    /// - What the file's reader gives for a file that cannot be read or breaks its format, and
    ///   [`Error::UnknownFormat`] for a file that is not a model file at all.
    /// - [`Error::Unsupported`] for a model file of another format, for a directory without a `tokenizer.json`
    ///   (one with a SentencePiece `tokenizer.model` alone is read through [`hf_vocab`], which needs to know the
    ///   model's kind), and for a tokenizer with a part that is not implemented.
    /// - [`Error::Malformed`] for a GGUF file without a tokenizer, and for a tokenizer that breaks its format or
    ///   contradicts itself.
    pub fn open(path: &std::path::Path) -> Result<Self> {
        let unsupported = |detail: &str| Error::Unsupported { path: path.to_path_buf(), detail: detail.to_string() };
        let json = if path.is_dir() {
            path.join("tokenizer.json")
        } else if path.file_name().is_some_and(|name| name == "tokenizer.json") {
            path.to_path_buf()
        } else {
            return match formats::detect(path)? {
                formats::Detected::Gguf => {
                    let file = formats::read_file(path, &formats::policy::ReadOptions::default())?;
                    Ok(Tokenizer::Gguf(Box::new(gguf::GgufTokenizer::from_metadata(&file.metadata, path)?)))
                }
                _ => Err(unsupported("a tokenizer is read from a GGUF file, a model directory or a tokenizer.json")),
            };
        };
        if !json.is_file() {
            return Err(unsupported("there is no tokenizer.json file there"));
        }
        let mut tokenizer = hf::HfTokenizer::from_file(&json)?;
        let mut sidecars = hf_sidecars::load(json.parent().unwrap_or(std::path::Path::new(".")))?;
        sidecars.apply(&mut tokenizer);
        tokenizer.warn(std::mem::take(&mut sidecars.warnings));
        Ok(Tokenizer::Hf(Box::new(tokenizer)))
    }

    /// What the user should know about the tokenizer's files: a default taken, a key passed over, a part run in
    /// another way than its own library runs it.
    pub fn warnings(&self) -> &[Warning] {
        match self {
            Tokenizer::Gguf(t) => t.warnings(),
            Tokenizer::Hf(t) => t.warnings(),
        }
    }

    /// Encodes text. See [`gguf::GgufTokenizer::encode`] for `add_special` and `parse_special`.
    ///
    /// # Errors
    ///
    /// As for the underlying tokenizer.
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Result<Vec<u32>> {
        match self {
            Tokenizer::Gguf(t) => t.encode(text, add_special, parse_special),
            Tokenizer::Hf(t) => t.encode(text, add_special, parse_special),
        }
    }

    /// Decodes ids to text bytes (possibly ending inside a UTF-8 character).
    pub fn decode(&self, ids: &[u32], remove_special: bool, unparse_special: bool) -> Vec<u8> {
        match self {
            Tokenizer::Gguf(t) => t.decode(ids, remove_special, unparse_special),
            Tokenizer::Hf(t) => t.decode(ids, remove_special, unparse_special),
        }
    }

    /// The text of one token on its own, special tokens included: what a grammar
    /// reads a token as ([`crate::grammar::Vocabulary`]). Bytes, as a token can end inside a UTF-8 character.
    pub fn piece(&self, id: u32) -> Vec<u8> {
        match self {
            Tokenizer::Gguf(t) => t.token_piece(id),
            Tokenizer::Hf(t) => t.token_piece(id),
        }
    }

    /// The vocabulary as a grammar's matcher reads it: every token's [`Tokenizer::piece`], where the tokens
    /// `end_of_generation` end the model's turn.
    pub fn grammar_vocabulary(&self, end_of_generation: &[u32]) -> crate::grammar::Vocabulary {
        let pieces: Vec<Vec<u8>> = (0..self.n_vocab()).map(|id| self.piece(id as u32)).collect();
        crate::grammar::Vocabulary::from_pieces(pieces, end_of_generation)
    }

    /// The number of tokens in the vocabulary.
    pub fn n_vocab(&self) -> usize {
        match self {
            Tokenizer::Gguf(t) => t.n_vocab(),
            Tokenizer::Hf(t) => t.n_vocab(),
        }
    }

    /// The id of the token whose stored text is exactly `text`.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        match self {
            Tokenizer::Gguf(t) => t.token_id(text),
            Tokenizer::Hf(t) => t.token_id(text),
        }
    }

    /// The stored text of a token.
    pub fn token_text(&self, id: u32) -> Option<&str> {
        match self {
            Tokenizer::Gguf(t) => t.token_text(id),
            Tokenizer::Hf(t) => t.token_text(id),
        }
    }

    /// The BOS token.
    pub fn bos(&self) -> Option<u32> {
        match self {
            Tokenizer::Gguf(t) => t.bos(),
            Tokenizer::Hf(t) => t.bos(),
        }
    }

    /// The EOS token.
    pub fn eos(&self) -> Option<u32> {
        match self {
            Tokenizer::Gguf(t) => t.eos(),
            Tokenizer::Hf(t) => t.eos(),
        }
    }

    /// The tokens that end the model's reply.
    pub fn end_of_generation(&self) -> &[u32] {
        match self {
            Tokenizer::Gguf(t) => t.end_of_generation(),
            Tokenizer::Hf(t) => t.end_of_generation(),
        }
    }
}

/// Turns a growing list of generated ids into text as it becomes final, for streaming output.
///
/// Decoding token by token does not work in general: a byte-level token can end inside a UTF-8
/// character, and the clean-up rules (`clean_spaces`) can remove a space once the next token
/// is known. So this decodes the recent tokens together each time and releases only the part that cannot change:
/// up to the last complete character, holding back trailing spaces and, where spaces are cleaned up, the end of a
/// text that the next token may still change (`" '"`).
///
/// The work for each token is bounded: only the tokens since a point well behind the last one are decoded. That
/// point moves on when the text of the tokens after it is what the whole list's text ends with, so the result is
/// the whole list's decoding.
#[derive(Debug, Default)]
pub struct StreamDecoder {
    ids: Vec<u32>,
    /// The first token decoded; the text of the tokens before it has been given out.
    start: usize,
    /// Where the text of the tokens from `start` begins in the whole text, in bytes.
    offset: usize,
    /// How many bytes of the whole text have been given out.
    emitted: usize,
    /// Tokens whose text is given though they are control tokens ([`StreamDecoder::keep`]).
    kept: Vec<u32>,
}

/// How many tokens of context are decoded before the newest ones; the window starts again when it holds twice as
/// many.
const STREAM_CONTEXT: usize = 16;

/// A grammar's tokens written as text (`<text>` in a GBNF grammar) are read with the model's tokenizer.
impl crate::grammar::TokenText for Tokenizer {
    fn encode_special(&self, text: &str) -> std::result::Result<Vec<u32>, String> {
        self.encode(text, false, true).map_err(|e| e.to_string())
    }
}

impl StreamDecoder {
    /// An empty decoder.
    pub fn new() -> Self {
        StreamDecoder::default()
    }

    /// The tokens `ids` are given as their text though they are control tokens, which are otherwise left out: the
    /// markers a reply format reads (a chat format's preserved tokens).
    pub fn keep(&mut self, ids: Vec<u32>) {
        self.kept = ids;
    }

    /// The text of the tokens from `from` on.
    fn decode(&self, tokenizer: &Tokenizer, from: usize) -> Vec<u8> {
        let ids = &self.ids[from..];
        match tokenizer {
            Tokenizer::Gguf(t) => t.decode_keeping(ids, false, false, &self.kept),
            Tokenizer::Hf(t) => t.decode_keeping(ids, false, false, &self.kept),
        }
    }

    /// Adds one generated token and returns the text that is now final.
    ///
    /// # Panics
    ///
    /// Never in practice: the `expect` is on a prefix already checked to be valid UTF-8.
    pub fn push(&mut self, tokenizer: &Tokenizer, id: u32) -> String {
        self.ids.push(id);
        let bytes = self.decode(tokenizer, self.start);
        // The longest valid UTF-8 prefix.
        let valid = match std::str::from_utf8(&bytes) {
            Ok(s) => s.len(),
            Err(e) => e.valid_up_to(),
        };
        let text = std::str::from_utf8(&bytes[..valid]).expect("checked valid above");
        // A Hugging Face ByteFallback decoder has already turned the bytes of an unfinished character
        // into U+FFFD, one per byte (as the tokenizers library does), so there the unfinished character is
        // a run of U+FFFD at the end. It is held back like an incomplete byte sequence. A model that
        // really writes U+FFFD gets it shown once the next token arrives.
        let mut stable = match tokenizer {
            Tokenizer::Gguf(_) => text.trim_end_matches(' ').len(),
            Tokenizer::Hf(_) => text.trim_end_matches([' ', '\u{FFFD}']).len(),
        };
        // Where spaces are cleaned up, the next token can still change the text around an apostrophe: " ' " loses
        // both spaces, " 's", " 're" and " 've" the one before, and " ' " followed by "!" gets its first space back
        // (" !" is cleaned first); the rules apply one after another, so "  ' re" ends as "'re". So a text that ends
        // in an apostrophe, or in "'r" or "'v", is held back from it and from the spaces before it.
        if let Tokenizer::Gguf(t) = tokenizer
            && t.cleans_spaces()
            && let Some(cut) = ["'", "'r", "'v"].iter().find_map(|end| text[..stable].strip_suffix(end))
        {
            stable = cut.trim_end_matches(' ').len();
        }
        let out = self.release(text, stable);
        self.move_start(tokenizer, &bytes);
        out
    }

    /// Returns whatever is still held back, at the end of generation.
    pub fn finish(&mut self, tokenizer: &Tokenizer) -> String {
        let bytes = self.decode(tokenizer, self.start);
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let end = text.len();
        self.release(&text, end)
    }

    /// Gives out the window's text (`text`, from `offset` in the whole text) up to `upto`, past what was given.
    fn release(&mut self, text: &str, upto: usize) -> String {
        let at = self.emitted - self.offset;
        if upto <= at || !text.is_char_boundary(at) || !text.is_char_boundary(upto) {
            return String::new();
        }
        let out = text[at..upto].to_string();
        self.emitted = self.offset + upto;
        out
    }

    /// Moves the window's start on when it holds more than twice [`STREAM_CONTEXT`] tokens: to that many tokens
    /// before the last, when their text is how the window's text (`bytes`) ends, starts with a whole character, and
    /// joins on to what was given out.
    fn move_start(&mut self, tokenizer: &Tokenizer, bytes: &[u8]) {
        if self.ids.len() - self.start <= 2 * STREAM_CONTEXT {
            return;
        }
        let start = self.ids.len() - STREAM_CONTEXT;
        let tail = self.decode(tokenizer, start);
        // Not inside a character whose bytes are several tokens: a text that starts there is not UTF-8, and nothing more
        // would be given out until the end.
        let inside = tail.first().is_some_and(|b| b & 0xC0 == 0x80);
        if !inside && bytes.ends_with(&tail) {
            let offset = self.offset + bytes.len() - tail.len();
            if offset <= self.emitted {
                (self.start, self.offset) = (start, offset);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canonical::{ArrayValue, Metadata, TypedValue};

    /// A GGUF tokenizer of `model` with these token texts, every token normal.
    fn gguf(model: &str, tokens: &[&str], merges: &[&str]) -> Tokenizer {
        let strings =
            |texts: &[&str]| TypedValue::Array(ArrayValue::String(texts.iter().map(|t| t.to_string()).collect()));
        let mut m = Metadata::new();
        m.insert("tokenizer.ggml.model".into(), TypedValue::String(model.into()));
        m.insert("tokenizer.ggml.tokens".into(), strings(tokens));
        if model == "gpt2" {
            m.insert("tokenizer.ggml.pre".into(), TypedValue::String("qwen2".into()));
            m.insert("tokenizer.ggml.merges".into(), strings(merges));
        }
        Tokenizer::Gguf(Box::new(gguf::GgufTokenizer::from_metadata(&m, std::path::Path::new("t.gguf")).unwrap()))
    }

    /// What a stream gives for `ids`, token by token and then the rest.
    fn streamed(tokenizer: &Tokenizer, ids: &[u32]) -> String {
        let mut decoder = StreamDecoder::new();
        let mut out: String = ids.iter().map(|&id| decoder.push(tokenizer, id)).collect();
        out.push_str(&decoder.finish(tokenizer));
        out
    }

    /// The whole list decoded at once.
    fn whole(tokenizer: &Tokenizer, ids: &[u32]) -> String {
        String::from_utf8_lossy(&tokenizer.decode(ids, false, false)).into_owned()
    }

    /// A space the clean-up takes out once the next token is known is not given out before it.
    #[test]
    fn a_space_before_an_apostrophe_waits_for_the_next_token() {
        let wordpiece = gguf("bert", &["[UNK]", "\u{2581}it", "\u{2581}'", "s", "\u{2581}x"], &[]);
        for ids in [[1, 2, 3], [1, 2, 4]] {
            assert_eq!(streamed(&wordpiece, &ids), whole(&wordpiece, &ids), "{ids:?}");
        }
    }

    /// Random replies, long enough for the window to move many times, stream to the whole list's text: a
    /// byte-level vocabulary whose tokens split characters, and a WordPiece one with clean-ups.
    #[test]
    fn a_stream_gives_the_whole_text() {
        let bytes: Vec<String> = (0..=255u8).map(|b| bytes::byte_to_char(b).to_string()).collect();
        let mut texts: Vec<&str> = bytes.iter().map(String::as_str).collect();
        texts.extend(["\u{120}'", "'s", "\u{120}?", "\u{120}it", "\u{120}\u{120}"]);
        let byte_level = gguf("gpt2", &texts, &[]);
        let wordpiece = gguf(
            "bert",
            &[
                "[UNK]",
                "\u{2581}it",
                "\u{2581}'",
                "s",
                "\u{2581}x",
                "'",
                "\u{2581}?",
                "re",
                "\u{2581}'r",
                "e",
                "!",
                "\u{2581}",
            ],
            &[],
        );
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as u32
        };
        for (tokenizer, n, choose) in [(&byte_level, texts.len(), 200usize), (&wordpiece, 12, 12)] {
            for _ in 0..3000 {
                let len = 1 + next(120) as usize;
                // For the byte-level vocabulary, mostly the bytes of letters, spaces and a few multi-byte characters.
                let ids: Vec<u32> = (0..len)
                    .map(|_| {
                        let pick = next(choose);
                        if n > 256 && pick < 40 { 256 + next(5) } else { pick % n as u32 }
                    })
                    .collect();
                assert_eq!(streamed(tokenizer, &ids), whole(tokenizer, &ids), "{ids:?}");
            }
        }
    }

    /// A character of several tokens anywhere in a reply: the text after it is given as it comes, each byte once.
    #[test]
    fn a_split_character_does_not_stop_the_stream() {
        let bytes: Vec<String> = (0..=255u8).map(|b| bytes::byte_to_char(b).to_string()).collect();
        let tokenizer = gguf("gpt2", &bytes.iter().map(String::as_str).collect::<Vec<_>>(), &[]);
        for character in ["\u{e9}", "\u{2705}", "\u{1f600}"] {
            for before in 0..40 {
                let text = format!("{}{character}{}", "a".repeat(before), "bcdefghij".repeat(12));
                let mut decoder = StreamDecoder::new();
                let mut out = String::new();
                for (i, b) in text.bytes().enumerate() {
                    out.push_str(&decoder.push(&tokenizer, u32::from(b)));
                    if text.is_char_boundary(i + 1) {
                        assert_eq!(out, text[..=i], "{character} after {before}");
                    }
                }
                out.push_str(&decoder.finish(&tokenizer));
                assert_eq!(out, text, "{character} after {before}");
            }
        }
    }

    /// A long reply costs time in proportion to its length, not to its square.
    #[test]
    fn a_long_stream_is_not_decoded_again_from_its_start() {
        let wordpiece = gguf("bert", &["[UNK]", "\u{2581}it", "\u{2581}'", "s", "\u{2581}x"], &[]);
        let ids: Vec<u32> = (0..30_000).map(|i| [1, 4, 2, 3][i % 4]).collect();
        let started = std::time::Instant::now();
        assert_eq!(streamed(&wordpiece, &ids), whole(&wordpiece, &ids));
        assert!(started.elapsed() < std::time::Duration::from_secs(5), "{:?}", started.elapsed());
    }
}
