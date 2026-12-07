//! Files and text from a hostile source: each is refused with an error, or handled in bounded time and memory,
//! never by ending the process.

use std::path::Path;
use std::time::{Duration, Instant};

use serde_json::json;
use tenstok::Error;
use tenstok::hf::HfTokenizer;

fn load(doc: &serde_json::Value) -> Result<HfTokenizer, Error> {
    HfTokenizer::from_json(doc, Path::new("tokenizer.json"))
}

/// An id far beyond the vocabulary would make the table of texts by id take gigabytes: a vocabulary's is refused. An
/// added token's written id is not the id it gets (it is numbered after the vocabulary), so a far one costs nothing.
#[test]
fn an_id_far_beyond_the_vocabulary_is_refused() {
    let doc = json!({"version": "1.0", "model": {"type": "BPE", "vocab": {"a": 4_294_967_295u64}, "merges": []}});
    assert!(matches!(load(&doc), Err(Error::Malformed { .. })));
    let doc = json!({"version": "1.0", "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
        "added_tokens": [{"id": 100_000_000, "content": "<x>", "special": true}]});
    let tokenizer = load(&doc).unwrap();
    assert_eq!((tokenizer.token_id("<x>"), tokenizer.n_vocab()), (Some(1), 2));
}

/// Replaces that each double the text, thirty of them, would make a letter a gigabyte.
#[test]
fn a_normalizer_that_grows_the_text_without_bound_is_refused() {
    let doubling: Vec<_> =
        (0..30).map(|_| json!({"type": "Replace", "pattern": {"String": "x"}, "content": "xx"})).collect();
    let doc = json!({"version": "1.0", "normalizer": {"type": "Sequence", "normalizers": doubling},
        "model": {"type": "BPE", "vocab": {"x": 0}, "merges": []}});
    let tokenizer = load(&doc).unwrap();
    assert!(matches!(tokenizer.encode("x", false, false), Err(Error::Unsupported { .. })));
    // An empty pattern matches between every two characters.
    let empty = json!({"type": "Replace", "pattern": {"String": ""}, "content": "xy"});
    let doc = json!({"version": "1.0", "normalizer": empty, "model": {"type": "BPE", "vocab": {"x": 0}, "merges": []}});
    assert!(matches!(load(&doc).unwrap().encode("x", false, false), Err(Error::Unsupported { .. })));
}

/// A long word with a vocabulary of one-letter merges is merged in time near its length.
#[test]
fn a_long_word_is_merged_quickly() {
    let mut vocab = serde_json::Map::new();
    let mut merges = Vec::new();
    vocab.insert("a".into(), json!(0));
    let mut text = "a".to_string();
    for i in 1..12 {
        merges.push(format!("{text} {text}"));
        text = text.repeat(2);
        vocab.insert(text.clone(), json!(i));
    }
    let doc = json!({"version": "1.0", "model": {"type": "BPE", "vocab": vocab, "merges": merges}});
    let tokenizer = load(&doc).unwrap();
    let started = Instant::now();
    let ids = tokenizer.encode(&"a".repeat(200_000), false, false).unwrap();
    assert!(started.elapsed() < Duration::from_secs(5), "{:?}", started.elapsed());
    // 97 tokens of 2048 letters, then 1024, 256 and 64.
    assert_eq!(ids.len(), 100);
}

/// A tokenizer.json that is a pipe or a device is not read without end.
#[cfg(unix)]
#[test]
fn a_special_file_is_not_read_without_end() {
    let result = HfTokenizer::from_file(Path::new("/dev/zero"));
    assert!(matches!(result, Err(Error::Unsupported { .. })), "{result:?}");
}
