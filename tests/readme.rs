//! The README's use, on files these tests write: a tokenizer opened from a GGUF file and from a model directory,
//! text encoded and decoded, a reply decoded token by token, and what is refused.

use std::path::{Path, PathBuf};

use tenstok::{Error, StreamDecoder, Tokenizer};

/// A directory of a test's own under the system's temporary one, removed with what it holds when the test ends.
struct TempDir(PathBuf);

impl std::ops::Deref for TempDir {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for TempDir {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// An empty directory of this test's own ([`TempDir`]).
fn directory(name: &str) -> TempDir {
    let dir = std::env::temp_dir().join(format!("tenstok-readme-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    TempDir(dir)
}

/// A GGUF string: its length in bytes as 64 bits, then the bytes.
fn gguf_string(out: &mut Vec<u8>, text: &str) {
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

/// A GGUF file (version 3) with no tensors and a byte-level BPE vocabulary of 19 tokens: "Hello" is 11,
/// " world" is 16 (the GPT-2 byte table writes the space as U+0120), `<|end|>` is 17, a control token and the EOS.
fn gguf_vocabulary() -> Vec<u8> {
    let tokens = [
        "H",
        "e",
        "l",
        "o",
        "\u{120}",
        "w",
        "r",
        "d",
        "He",
        "ll",
        "Hell",
        "Hello",
        "\u{120}w",
        "or",
        "\u{120}wor",
        "ld",
        "\u{120}world",
        "<|end|>",
        "!",
    ];
    let merges = ["H e", "l l", "He ll", "Hell o", "\u{120} w", "o r", "\u{120}w or", "l d", "\u{120}wor ld"];
    // The value types of GGUF: 4 is UINT32, 5 INT32, 8 a string and 9 an array.
    let strings = |out: &mut Vec<u8>, key: &str, texts: &[&str]| {
        gguf_string(out, key);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(texts.len() as u64).to_le_bytes());
        for text in texts {
            gguf_string(out, text);
        }
    };
    let string = |out: &mut Vec<u8>, key: &str, text: &str| {
        gguf_string(out, key);
        out.extend_from_slice(&8u32.to_le_bytes());
        gguf_string(out, text);
    };

    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // tensors
    out.extend_from_slice(&6u64.to_le_bytes()); // keys
    string(&mut out, "tokenizer.ggml.model", "gpt2");
    string(&mut out, "tokenizer.ggml.pre", "qwen2");
    strings(&mut out, "tokenizer.ggml.tokens", &tokens);
    gguf_string(&mut out, "tokenizer.ggml.token_type");
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&5u32.to_le_bytes());
    out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for id in 0..tokens.len() {
        // 1 is a normal token and 3 a control token.
        out.extend_from_slice(&(if id == 17 { 3i32 } else { 1 }).to_le_bytes());
    }
    strings(&mut out, "tokenizer.ggml.merges", &merges);
    gguf_string(&mut out, "tokenizer.ggml.eos_token_id");
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&17u32.to_le_bytes());
    out
}

/// A `tokenizer.json` with a byte-level BPE vocabulary: a token for each byte, four merged ones ("he", "ll",
/// "hell" and " w" are 256 to 259), and the special token `<|end|>` (260).
fn tokenizer_json() -> String {
    // The GPT-2 byte table: a byte that prints is the character of the same number, and the 68 others are U+0100,
    // U+0101 and so on in their order.
    let mut vocab = Vec::new();
    let mut next = 0x100u32;
    for byte in 0u32..256 {
        let prints = (0x21..=0x7E).contains(&byte) || (0xA1..=0xAC).contains(&byte) || (0xAE..=0xFF).contains(&byte);
        let code = if prints { byte } else { next };
        next += u32::from(!prints);
        let text = serde_json::to_string(&char::from_u32(code).unwrap().to_string()).unwrap();
        vocab.push(format!("{text}: {byte}"));
    }
    for (i, merged) in ["he", "ll", "hell", "\u{120}w"].iter().enumerate() {
        vocab.push(format!("\"{merged}\": {}", 256 + i));
    }
    format!(
        r#"{{
  "version": "1.0",
  "added_tokens": [{{"id": 260, "content": "<|end|>", "single_word": false, "lstrip": false, "rstrip": false,
                    "normalized": false, "special": true}}],
  "normalizer": {{"type": "NFC"}},
  "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true}},
  "post_processor": null,
  "decoder": {{"type": "ByteLevel"}},
  "model": {{"type": "BPE", "vocab": {{{}}}, "merges": ["h e", "l l", "he ll", "{} w"]}}
}}"#,
        vocab.join(", "),
        '\u{120}'
    )
}

#[test]
fn a_gguf_files_tokenizer_encodes_and_decodes() -> Result<(), Error> {
    let dir = directory("gguf");
    let path = dir.join("vocabulary.gguf");
    std::fs::write(&path, gguf_vocabulary()).unwrap();
    let tokenizer = Tokenizer::open(&path)?;
    assert!(matches!(tokenizer, Tokenizer::Gguf(_)));
    assert_eq!(tokenizer.n_vocab(), 19);

    let ids = tokenizer.encode("Hello world!", true, false)?;
    assert_eq!(ids, [11, 16, 18]);
    assert_eq!(tokenizer.decode(&ids, true, false), b"Hello world!");
    assert_eq!((tokenizer.eos(), tokenizer.end_of_generation()), (Some(17), &[17u32][..]));

    // Text that spells a control token is that token only when the caller says the text may hold them: what a
    // chat template writes may, and what a user types may not.
    assert_eq!(tokenizer.encode("<|end|>", false, true)?, [17]);
    assert_ne!(tokenizer.encode("<|end|>", false, false).ok(), Some(vec![17]));
    Ok(())
}

#[test]
fn a_directorys_tokenizer_encodes_and_decodes() -> Result<(), Error> {
    let dir = directory("directory");
    std::fs::write(dir.join("tokenizer.json"), tokenizer_json()).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"eos_token": "<|end|>"}"#).unwrap();
    // The directory, or the tokenizer.json in it.
    for path in [dir.to_path_buf(), dir.join("tokenizer.json")] {
        let tokenizer = Tokenizer::open(&path)?;
        assert!(matches!(tokenizer, Tokenizer::Hf(_)));
        assert!(tokenizer.warnings().is_empty(), "{:?}", tokenizer.warnings());

        let ids = tokenizer.encode("hello w<|end|>", false, true)?;
        assert_eq!(ids, [258, u32::from(b'o'), 259, 260]);
        assert_eq!(tokenizer.decode(&ids, false, true), b"hello w<|end|>");
        // The files beside tokenizer.json name the token that ends a reply.
        assert_eq!((tokenizer.eos(), tokenizer.token_text(260)), (Some(260), Some("<|end|>")));
    }
    Ok(())
}

#[test]
fn a_reply_is_decoded_as_its_tokens_arrive() -> Result<(), Error> {
    let dir = directory("stream");
    std::fs::write(dir.join("tokenizer.json"), tokenizer_json()).unwrap();
    let tokenizer = Tokenizer::open(&dir)?;
    // A character of two bytes comes as two tokens: nothing is given out for the first of them.
    let ids = tokenizer.encode("h\u{e9}llo", false, false)?;
    assert_eq!(ids.len(), 5);
    let mut decoder = StreamDecoder::new();
    let mut pieces: Vec<String> = ids.iter().map(|&id| decoder.push(&tokenizer, id)).collect();
    pieces.push(decoder.finish(&tokenizer));
    assert_eq!(pieces, ["h", "", "\u{e9}", "ll", "o", ""]);
    Ok(())
}

#[test]
fn what_is_not_a_tokenizer_is_refused() {
    let dir = directory("refused");
    // A directory without a tokenizer.json.
    assert!(matches!(Tokenizer::open(&dir), Err(Error::Unsupported { .. })));
    // A tokenizer.json that is not one.
    std::fs::write(dir.join("tokenizer.json"), "[]").unwrap();
    assert!(matches!(Tokenizer::open(&dir), Err(Error::Malformed { .. })));
    // A file of another kind.
    let path = dir.join("notes.txt");
    std::fs::write(&path, "not a model file at all").unwrap();
    assert!(Tokenizer::open(&path).is_err());
    // A GGUF file that says nothing of a tokenizer.
    let mut empty = b"GGUF".to_vec();
    empty.extend_from_slice(&3u32.to_le_bytes());
    empty.extend_from_slice(&[0; 16]);
    let path = dir.join("empty.gguf");
    std::fs::write(&path, empty).unwrap();
    assert!(Tokenizer::open(&path).is_err());
}
