//! # A Hugging Face directory's tokenizer, as a GGUF conversion of it would hold it
//!
//! llama.cpp's converter turns a Hugging Face model directory into a GGUF file, and with it the tokenizer into GGUF
//! keys (`tokenizer.ggml.tokens`, `token_type`, `merges` or `scores`, the special ids, the chat template, ...). This
//! module writes the same keys, following the converter step by step, for two kinds of directory:
//!
//! ```text
//!   tokenizer.model, added_tokens.json, ... --> sentencepiece_keys --> "tokenizer.ggml.model" = "llama"
//!   tokenizer.json (byte-level BPE) ---------> bpe_keys -----------> "tokenizer.ggml.model" = "gpt2"
//!   tokenizer_config.json, config.json,        (both)                 special ids, flags, chat template
//!   chat_template.jinja, merges.txt -----------^
//! ```
//!
//! `tokenizer::gguf` tokenises with such keys as it does for any GGUF file; a converter writes them into the file it
//! makes.
//!
//! The pre-tokenizer of a BPE vocabulary (`tokenizer.ggml.pre`) is named as the converter names it: the tokenizer
//! encodes a fixed text, and the hash of the ids is looked up in the converter's table (`generated::vocab`). A
//! tokenizer that hashes to no entry is refused, as the converter refuses it.
//!
//! ## Why the converter's way, and not the SentencePiece library's
//!
//! DECISION: a directory without `tokenizer.json` is tokenised as the GGUF file the converter makes from
//! the directory is tokenised, not as transformers tokenises the directory.
//!
//! - It can be checked end to end: the keys against the converter's own output, and the token ids against
//!   those of the converted file.
//! - It is how such a directory is used in practice: converted to a GGUF file, then run.
//! - transformers' way would need the tokenizer classes it wraps around the SentencePiece library, which decide
//!   how special tokens, the leading space and the `legacy` flag are handled, each class in its own way.
//!
//! The two ways can give different ids for the same text (a GGUF vocabulary's SentencePiece-style merging makes
//! no claim to equal the SentencePiece library's). For running a directory that has a `tokenizer.json`, that file
//! is read by [`crate::hf`], as transformers reads it; [`bpe_keys`] is for writing GGUF keys.
//!
//! ## Not covered
//!
//! - Which of the converter's writers a model class uses, and the keys a class adds or changes after it: the
//!   caller's (it knows the class). [`BaseKind`] holds the variants of the base writer that classes choose.
//! - Converter classes other than LlamaModel, Qwen2Model, Qwen3Model, Gemma3Model and Phi3MiniModel for SentencePiece, and LlamaModel's
//!   `tekken.json` branch (Mistral's Hugging Face directories that people run have a `tokenizer.json`).
//!   (Phi3MiniModel's own SentencePiece writer is followed; so are LlamaHfVocab, [`llama_hf_keys`], and Gemma 4's
//!   writer on it, [`gemma4_keys`].)
//! - A tokenizer class named only in config.json that transformers rebuilds the post-processor for: refused by
//!   [`bpe_keys`].

// UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py (`_set_vocab_sentencepiece`, `_create_vocab_sentencepiece`),
// conversion/bert.py (`_xlmroberta_set_vocab`) and gguf-py/gguf/vocab.py (`SpecialVocab`): the converter's
// vocabulary writers, which the functions below follow in their order.

use std::path::Path;

use serde_json::Value;

use crate::canonical::{ArrayValue, Metadata, TypedValue};
use crate::error::{Error, Result};
use crate::formats::hf_dir::read_json;
use crate::formats::sentencepiece::{self, PieceType};
use crate::gguf::GgufTokenType;

/// The largest JSON or template file read here, in bytes. `tokenizer_config.json` with a long
/// `added_tokens_decoder` is a few hundred kilobytes.
const MAX_SIDECAR_BYTES: u64 = 64 * 1024 * 1024;

/// The score the converter gives a token that comes from a JSON file, not from the model.
const ADDED_SCORE: f32 = -1000.0;
/// The score of a `[PADn]` entry: an id below the vocabulary size that has no piece.
const PAD_SCORE: f32 = -10000.0;

/// The GGUF key of each special-token type. `cls` has none.
const SPECIAL_KEYS: [(&str, &str); 8] = [
    ("bos", "bos_token_id"),
    ("eos", "eos_token_id"),
    ("unk", "unknown_token_id"),
    ("sep", "seperator_token_id"),
    ("pad", "padding_token_id"),
    ("mask", "mask_token_id"),
    ("eot", "eot_token_id"),
    ("eom", "eom_token_id"),
];

/// The special-token types the converter looks for unless told otherwise.
const DEFAULT_TYPES: [&str; 7] = ["bos", "eos", "unk", "sep", "pad", "cls", "mask"];

/// `does_token_look_special` of the converter: a text that is marked as a control token whatever its
/// `special` flag says.
fn looks_special(token: &str) -> bool {
    matches!(token, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]")
        || (token.starts_with("<|") && token.ends_with("|>"))
        || (token.starts_with("<\u{FF5C}") && token.ends_with("\u{FF5C}>"))
        || (token.starts_with("<unused") && token.ends_with('>'))
}

/// A JSON file of the directory, or `None` if it is not there.
fn json(root: &Path, name: &str) -> Result<Option<Value>> {
    let path = root.join(name);
    if path.is_file() { read_json(&path, MAX_SIDECAR_BYTES).map(Some) } else { Ok(None) }
}

/// A text file, or `None` if it is not there.
fn text(path: &Path) -> Result<Option<String>> {
    if !path.is_file() {
        return Ok(None);
    }
    let bytes = crate::read_at_most(path, MAX_SIDECAR_BYTES)?.ok_or_else(|| Error::Unsupported {
        path: path.to_path_buf(),
        detail: "the file is too large to be a template".into(),
    })?;
    String::from_utf8(bytes).map(Some).map_err(|_| Error::Malformed {
        path: path.to_path_buf(),
        format: "text",
        detail: "it is not UTF-8".into(),
    })
}

/// Python's truthiness for the values the converter joins with `or`: an integer that is not zero.
fn truthy_usize(value: Option<&Value>) -> Option<usize> {
    value.and_then(Value::as_u64).filter(|&v| v != 0).and_then(|v| usize::try_from(v).ok())
}

/// The GGUF tokenizer keys the converter would write for a directory that has a `tokenizer.model`
/// and no `tokenizer.json`.
///
/// `root` is the directory, `config` its parsed `config.json`, and `class` the converter class of the
/// model: `LlamaModel`, `Qwen2Model` or `Qwen3Model`.
///
/// # Errors
///
/// [`Error::Unsupported`] for another class, for a directory with `tekken.json`, and for one without
/// `tokenizer.model`; [`Error::Malformed`] when a file does not have the shape the converter needs
/// (it would stop with a Python exception); and any error reading the files.
pub fn sentencepiece_keys(root: &Path, config: &Value, class: &str) -> Result<Metadata> {
    let unsupported = |detail: String| Error::Unsupported { path: root.to_path_buf(), detail };
    let mut out = Metadata::new();
    let tokenizer_config = json(root, "tokenizer_config.json")?;
    match class {
        // LlamaModel's vocabulary.
        "LlamaModel" => {
            if root.join("tekken.json").is_file() {
                return Err(unsupported(
                    "the directory has a tekken.json and no tokenizer.json: the vocabulary llama.cpp's converter \
                     writes for Mistral's own tokenizer files is not implemented yet"
                        .into(),
                ));
            }
            // Only when tokenizer_config.json is there and has the key, with a value that is not null.
            if let Some(value) = tokenizer_config.as_ref().and_then(|tc| tc.get("add_prefix_space"))
                && !value.is_null()
            {
                let flag = value.as_bool().ok_or_else(|| {
                    malformed(root, "tokenizer_config.json add_prefix_space is not true or false".into())
                })?;
                out.insert("tokenizer.ggml.add_space_prefix".into(), TypedValue::Bool(flag));
            }
            vocab_sentencepiece(root, config, tokenizer_config.as_ref(), &mut out)?;
            // CodeLlama, which the converter knows by its vocabulary size: it reads the types prefix, suffix, middle
            // and eot as well, of which only eot has a GGUF key.
            let vocab_size = config.get("vocab_size").and_then(Value::as_u64).unwrap_or(32000);
            if vocab_size == 32016 {
                special_vocab(
                    root,
                    config,
                    tokenizer_config.as_ref(),
                    None,
                    false,
                    None,
                    &["prefix", "suffix", "middle", "eot"],
                    &mut out,
                )?;
                if out.get("tokenizer.ggml.eot_token_id").is_none() {
                    out.insert("tokenizer.ggml.eot_token_id".into(), TypedValue::U32(32010));
                }
            }
            if vocab_size == 49152 {
                out.insert("tokenizer.ggml.add_bos_token".into(), TypedValue::Bool(false));
            }
        }
        // Qwen2Model, and Qwen3Model through it, use the SentencePiece writer when tokenizer.model exists.
        "Qwen2Model" | "Qwen3Model" => vocab_sentencepiece(root, config, tokenizer_config.as_ref(), &mut out)?,
        "Phi3MiniModel" => vocab_phi3(root, config, tokenizer_config.as_ref(), &mut out)?,
        // Gemma3Model: the SentencePiece writer, then no space added before the text.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/gemma.py Gemma3Model.set_vocab
        "Gemma3Model" => {
            vocab_sentencepiece(root, config, tokenizer_config.as_ref(), &mut out)?;
            out.insert("tokenizer.ggml.add_space_prefix".into(), TypedValue::Bool(false));
        }
        other => {
            return Err(unsupported(format!(
                "the vocabulary that the converter class {other} writes is not implemented"
            )));
        }
    }
    Ok(out)
}

/// added_tokens.json maps text to id; an id inside the vocabulary gets that text, the score -1000 and the type
/// USER_DEFINED.
///
/// The converter takes the entries in the order of the file, so if two texts name the same id the later one stays.
/// So does this: serde_json keeps the file's order here (its `preserve_order` feature).
fn added_tokens_json(
    root: &Path,
    size: usize,
    tokens: &mut [String],
    scores: &mut [f32],
    types: &mut [GgufTokenType],
) -> Result<()> {
    if let Some(added) = json(root, "added_tokens.json")? {
        let entries = added.as_object().ok_or_else(|| malformed(root, "added_tokens.json is not an object".into()))?;
        for (text, id) in entries {
            let id = id
                .as_u64()
                .ok_or_else(|| malformed(root, format!("added_tokens.json: the id of {text:?} is not a number")))?;
            if let Some(i) = usize::try_from(id).ok().filter(|&i| i < size) {
                (tokens[i], scores[i], types[i]) = (text.clone(), ADDED_SCORE, GgufTokenType::UserDefined);
            }
        }
    }
    Ok(())
}

/// Phi3MiniModel's own SentencePiece writer: the pieces, added_tokens.json, then tokenizer_config.json's
/// `added_tokens_decoder` and tokenizer.json's added tokens, in that order, each a control token when marked special
/// (its text is not looked at) and user-defined otherwise, written as they are (U+2581 kept), score -1000.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/phi.py Phi3MiniModel.set_vocab
fn vocab_phi3(root: &Path, config: &Value, tokenizer_config: Option<&Value>, out: &mut Metadata) -> Result<()> {
    if tokenizer_config.is_some_and(|tc| tc.get("tokenizer_class").is_none()) {
        return Err(malformed(root, "tokenizer_config.json has no tokenizer_class; the converter stops there".into()));
    }
    let model_path = root.join("tokenizer.model");
    if !model_path.is_file() {
        return Err(malformed(root, "no tokenizer.model; the converter refuses the directory".into()));
    }
    let model = sentencepiece::read(&model_path)?;
    let size = config.get("vocab_size").and_then(Value::as_u64).map_or(model.pieces.len(), |n| n as usize);
    let (mut tokens, mut scores, mut types) = sp_pieces(&model, size, root)?;
    added_tokens_json(root, size, &mut tokens, &mut scores, &mut types)?;
    let tokenizer_json = json(root, "tokenizer.json")?;
    let mut entries: Vec<(u64, &Value)> = Vec::new();
    for (key, entry) in
        tokenizer_config.and_then(|tc| tc.get("added_tokens_decoder")).and_then(Value::as_object).into_iter().flatten()
    {
        let id = key.parse().map_err(|_| malformed(root, format!("added_tokens_decoder key {key:?} is not an id")))?;
        entries.push((id, entry));
    }
    for entry in
        tokenizer_json.as_ref().and_then(|tj| tj.get("added_tokens")).and_then(Value::as_array).into_iter().flatten()
    {
        let id = entry["id"].as_u64().ok_or_else(|| malformed(root, "an added token without an id".into()))?;
        entries.push((id, entry));
    }
    for (id, entry) in entries {
        let content =
            entry["content"].as_str().ok_or_else(|| malformed(root, format!("added token {id} has no text")))?;
        let i = usize::try_from(id).ok().filter(|&i| i < size).ok_or_else(|| {
            malformed(root, format!("added token {id} is outside the vocabulary of {size}; the converter stops there"))
        })?;
        let special = entry.get("special").is_some_and(|v| v.as_bool().unwrap_or(!v.is_null()));
        tokens[i] = content.to_string();
        scores[i] = ADDED_SCORE;
        types[i] = if special { GgufTokenType::Control } else { GgufTokenType::UserDefined };
    }
    out.insert("tokenizer.ggml.model".into(), TypedValue::String("llama".into()));
    out.insert("tokenizer.ggml.pre".into(), TypedValue::String("default".into()));
    out.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(tokens)));
    out.insert("tokenizer.ggml.scores".into(), TypedValue::Array(ArrayValue::F32(scores)));
    let codes = types.into_iter().map(|t| t as i32).collect();
    out.insert("tokenizer.ggml.token_type".into(), TypedValue::Array(ArrayValue::I32(codes)));
    special_vocab(root, config, tokenizer_config, tokenizer_json.as_ref(), false, Some(size), &DEFAULT_TYPES, out)
}

/// The tokens and types the converter's LlamaHfVocab gives a Llama 2 style tokenizer.json (BPE with byte fallback and
/// a Sequence decoder, no tokenizer.model): the model vocabulary by id (a byte token `<0xHH>` BYTE, a named special
/// token CONTROL, else NORMAL), then the added tokens above it in id order (CONTROL when named special, else
/// USER_DEFINED). The named special tokens are tokenizer_config.json's bos, eos, unk, sep, pad, cls, mask and
/// additional ones.
// UPSTREAM llama.cpp f6d944f6d5d3 gguf-py/gguf/vocab.py LlamaHfVocab, conversion/base.py _set_vocab_llama_hf
fn llama_hf_tokens(root: &Path, tj: &Value, tc: Option<&Value>) -> Result<(Vec<String>, Vec<GgufTokenType>)> {
    let refuse = |detail: &str| Error::Unsupported { path: root.join("tokenizer.json"), detail: detail.to_string() };
    let m = &tj["model"];
    let bpe = m["type"] == "BPE";
    let flag = |key: &str, default: bool| m.get(key).and_then(Value::as_bool).unwrap_or(default);
    if bpe && flag("ignore_merges", false) && !flag("byte_fallback", true) {
        return Err(refuse("a Llama 3 style tokenizer, which the converter's LlamaHfVocab refuses"));
    }
    if !bpe || !flag("byte_fallback", false) || tj["decoder"]["type"] != "Sequence" {
        return Err(refuse("not a Llama 2 style tokenizer (BPE with byte fallback and a Sequence decoder)"));
    }
    let vocab = m["vocab"].as_object().ok_or_else(|| refuse("the model vocabulary is not a map"))?;
    let base = vocab.len();
    let mut ids: Vec<(String, u64)> = vocab.iter().filter_map(|(t, i)| Some((t.clone(), i.as_u64()?))).collect();
    let added: Vec<(u64, String)> = tj["added_tokens"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|a| Some((a["id"].as_u64()?, a["content"].as_str()?.to_string())))
        .collect();
    ids.extend(added.iter().map(|(i, t)| (t.clone(), *i)));
    let id_of = |text: &str| ids.iter().rev().find(|(t, _)| t == text).map(|&(_, i)| i);
    let mut named: Vec<&Value> = ["bos", "eos", "unk", "sep", "pad", "cls", "mask"]
        .iter()
        .filter_map(|k| tc?.get(format!("{k}_token").as_str()))
        .collect();
    named.extend(tc.and_then(|tc| tc.get("additional_special_tokens")).and_then(Value::as_array).into_iter().flatten());
    let special: Vec<u64> = named
        .iter()
        .filter_map(|n| match n {
            Value::String(s) => Some(s.as_str()),
            Value::Object(o) => o.get("content").and_then(Value::as_str),
            _ => None,
        })
        .filter_map(id_of)
        .collect();
    // id -> text, the later entry of the dict winning.
    let mut by_id: std::collections::HashMap<u64, &str> = std::collections::HashMap::new();
    for (t, i) in &ids {
        by_id.insert(*i, t.as_str());
    }
    let mut tokens = Vec::with_capacity(base + added.len());
    let mut types = Vec::with_capacity(base + added.len());
    for i in 0..base as u64 {
        let text = by_id
            .get(&i)
            .ok_or_else(|| malformed(root, format!("no token has the id {i}; the converter stops there")))?;
        let b = text.as_bytes();
        let byte = b.len() == 6 && b.starts_with(b"<0x") && b[5] == b'>' && b[3..5].iter().all(u8::is_ascii_hexdigit);
        tokens.push(text.to_string());
        types.push(if byte {
            GgufTokenType::Byte
        } else if special.contains(&i) {
            GgufTokenType::Control
        } else {
            GgufTokenType::Normal
        });
    }
    let mut above: Vec<&(u64, String)> = added.iter().filter(|(i, _)| *i >= base as u64).collect();
    above.sort();
    for (i, text) in above {
        tokens.push(text.clone());
        types.push(if special.contains(i) { GgufTokenType::Control } else { GgufTokenType::UserDefined });
    }
    Ok((tokens, types))
}

/// The keys the converter writes for a Llama 2 style tokenizer.json without tokenizer.model (LlamaHfVocab):
/// `tokenizer.ggml.model` "llama", pre "default", every score -1000, and the special vocabulary without merges.
///
/// # Errors
///
/// [`Error::Unsupported`] for another kind of tokenizer.json, or none; as [`bpe_keys`] otherwise.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py _set_vocab_llama_hf
pub fn llama_hf_keys(root: &Path, config: &Value) -> Result<Metadata> {
    let tj = json(root, "tokenizer.json")?
        .ok_or_else(|| Error::Unsupported { path: root.to_path_buf(), detail: "no tokenizer.json".into() })?;
    let tc = json(root, "tokenizer_config.json")?;
    let (tokens, types) = llama_hf_tokens(root, &tj, tc.as_ref())?;
    let n = tokens.len();
    let mut out = Metadata::new();
    out.insert("tokenizer.ggml.model".into(), TypedValue::String("llama".into()));
    out.insert("tokenizer.ggml.pre".into(), TypedValue::String("default".into()));
    out.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(tokens)));
    out.insert("tokenizer.ggml.scores".into(), TypedValue::Array(ArrayValue::F32(vec![ADDED_SCORE; n])));
    out.insert(
        "tokenizer.ggml.token_type".into(),
        TypedValue::Array(ArrayValue::I32(types.into_iter().map(|t| t as i32).collect())),
    );
    special_vocab(root, config, tc.as_ref(), Some(&tj), false, Some(n), &DEFAULT_TYPES, &mut out)?;
    Ok(out)
}

/// The keys the converter writes for a Gemma 4 directory: LlamaHfVocab's tokens and scores, with the seven tokens the
/// chat parser must see (`<|channel>`, `<channel|>`, `<|tool_call>`, `<tool_call|>`, `<|tool_response>`,
/// `<tool_response|>`, `<|"|>`) user-defined, and every token tokenizer_config.json names in a key ending `_token` or
/// in `extra_special_tokens` a control token where it was normal or user-defined; `tokenizer.ggml.model` "gemma4"
/// with no pre key, the merges, no space prefix, and a BOS added.
///
/// # Errors
///
/// As [`llama_hf_keys`].
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/gemma.py Gemma4Model.set_vocab
pub fn gemma4_keys(root: &Path, config: &Value) -> Result<Metadata> {
    let tj = json(root, "tokenizer.json")?
        .ok_or_else(|| Error::Unsupported { path: root.to_path_buf(), detail: "no tokenizer.json".into() })?;
    let tc = json(root, "tokenizer_config.json")?;
    let (tokens, types) = llama_hf_tokens(root, &tj, tc.as_ref())?;
    let text_of = |v: &Value| match v {
        Value::String(s) => Some(s.clone()),
        Value::Object(o) => o.get("content").and_then(Value::as_str).map(str::to_string),
        _ => None,
    };
    let mut special: Vec<String> = Vec::new();
    if let Some(tc) = tc.as_ref().and_then(Value::as_object) {
        // Python's truthiness: a value that is not empty.
        let truthy =
            |v: &Value| !matches!(v, Value::Null | Value::Bool(false)) && v != "" && v != &serde_json::json!({});
        special.extend(tc.iter().filter(|(k, v)| k.ends_with("_token") && truthy(v)).filter_map(|(_, v)| text_of(v)));
        match tc.get("extra_special_tokens") {
            Some(Value::Array(list)) => special.extend(list.iter().filter_map(text_of)),
            // list() of a dict is its keys.
            Some(Value::Object(map)) => special.extend(map.keys().cloned()),
            _ => {}
        }
    }
    const VISIBLE: [&str; 7] =
        ["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", "<|\"|>"];
    let codes: Vec<i32> = tokens
        .iter()
        .zip(types)
        .map(|(t, ty)| {
            let ty = if VISIBLE.contains(&t.as_str()) {
                GgufTokenType::UserDefined
            } else if special.iter().any(|s| s == t) && matches!(ty, GgufTokenType::Normal | GgufTokenType::UserDefined)
            {
                GgufTokenType::Control
            } else {
                ty
            };
            ty as i32
        })
        .collect();
    let n = tokens.len();
    let mut out = Metadata::new();
    out.insert("tokenizer.ggml.model".into(), TypedValue::String("gemma4".into()));
    out.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(tokens)));
    out.insert("tokenizer.ggml.scores".into(), TypedValue::Array(ArrayValue::F32(vec![ADDED_SCORE; n])));
    out.insert("tokenizer.ggml.token_type".into(), TypedValue::Array(ArrayValue::I32(codes)));
    special_vocab(root, config, tc.as_ref(), Some(&tj), true, Some(n), &DEFAULT_TYPES, &mut out)?;
    out.insert("tokenizer.ggml.add_space_prefix".into(), TypedValue::Bool(false));
    out.insert("tokenizer.ggml.add_bos_token".into(), TypedValue::Bool(true));
    Ok(out)
}

/// The pieces of a SentencePiece model, laid over `size` entries of `[PADn]` (UNUSED, score -10000). A USER_DEFINED
/// piece becomes NORMAL.
///
/// # Errors
///
/// [`Error::Malformed`] when `size` is more than 65,536 beyond the number of pieces.
// DECISION: config.json pads a vocabulary by a few entries (32,016 for 32,000 pieces); a size far beyond the pieces
// would only make millions of padding entries, so it is refused.
fn sp_pieces(
    model: &sentencepiece::SentencePieceModel,
    size: usize,
    root: &Path,
) -> Result<(Vec<String>, Vec<f32>, Vec<GgufTokenType>)> {
    if size > model.pieces.len().saturating_add(1 << 16) {
        return Err(malformed(
            root,
            format!("config.json's vocabulary size {size} is far beyond the model's {} pieces", model.pieces.len()),
        ));
    }
    let mut tokens: Vec<String> = (0..size).map(|i| format!("[PAD{i}]")).collect();
    let mut scores = vec![PAD_SCORE; size];
    let mut types = vec![GgufTokenType::Unused; size];
    for (i, piece) in model.pieces.iter().enumerate().take(size) {
        tokens[i].clone_from(&piece.text);
        scores[i] = piece.score;
        types[i] = match piece.kind {
            PieceType::Unknown => GgufTokenType::Unknown,
            PieceType::Control => GgufTokenType::Control,
            PieceType::Unused => GgufTokenType::Unused,
            PieceType::Byte => GgufTokenType::Byte,
            PieceType::Normal | PieceType::UserDefined => GgufTokenType::Normal,
        };
    }
    Ok((tokens, scores, types))
}

/// `vocab_xlmroberta`: the vocabulary of an XLM-RoBERTa model (`_xlmroberta_set_vocab`, bge-m3, bge-reranker-v2-m3 and, with
/// `moe`, nomic-embed-text-v2-moe), from `sentencepiece.bpe.model`, a Unigram model.
///
/// The ids are fairseq's, the model's shifted by one: the first four become `<s>`, `<pad>`, `</s>`, `<unk>`, the
/// model's pieces from the fourth on follow, and the last entry is dropped. Then come the normalizer's
/// `add_dummy_prefix` and `remove_extra_whitespaces`, the `precompiled_charsmap` when there is one, and the special
/// tokens without merges. The converter's branch that reads `tokenizer.json` when the `.model` file is absent is
/// not implemented.
///
/// # Errors
///
/// [`Error::Unsupported`] without `sentencepiece.bpe.model`; [`Error::Malformed`] when it is not a Unigram model (the
/// converter asserts that); the readers' errors.
pub fn vocab_xlmroberta(root: &Path, config: &Value, moe: bool) -> Result<Metadata> {
    let path = root.join("sentencepiece.bpe.model");
    if !path.is_file() {
        return Err(Error::Unsupported {
            path: root.to_path_buf(),
            detail: "no sentencepiece.bpe.model: the converter's tokenizer.json branch is not implemented".into(),
        });
    }
    let model = sentencepiece::read(&path)?;
    if model.model_type != sentencepiece::ModelType::Unigram {
        return Err(malformed(
            root,
            "sentencepiece.bpe.model is not a Unigram model (the converter asserts it)".into(),
        ));
    }
    let size = truthy_usize(config.get("vocab_size")).unwrap_or(0).max(model.pieces.len());
    let (tokens, scores, types) = sp_pieces(&model, size, root)?;
    let keep = tokens.len().saturating_sub(1);
    let mut all_tokens: Vec<String> = ["<s>", "<pad>", "</s>", "<unk>"].map(String::from).to_vec();
    all_tokens.extend_from_slice(&tokens[3.min(keep)..keep]);
    let mut all_scores = vec![0.0f32; 4];
    all_scores.extend_from_slice(&scores[3.min(keep)..keep]);
    let mut all_types =
        vec![GgufTokenType::Control, GgufTokenType::Control, GgufTokenType::Control, GgufTokenType::Unknown];
    all_types.extend_from_slice(&types[3.min(keep)..keep]);
    // nomic-embed-text-v2-moe: the last of its 250,002 ids is `<mask>`.
    if moe && all_tokens.len() > 250001 {
        (all_tokens[250001], all_scores[250001], all_types[250001]) = ("<mask>".into(), 0.0, GgufTokenType::Control);
    }
    let n_vocab = all_tokens.len();
    let mut out = Metadata::new();
    out.insert("tokenizer.ggml.model".into(), TypedValue::String("t5".into()));
    out.insert("tokenizer.ggml.pre".into(), TypedValue::String("default".into()));
    out.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(all_tokens)));
    out.insert("tokenizer.ggml.scores".into(), TypedValue::Array(ArrayValue::F32(all_scores)));
    out.insert(
        "tokenizer.ggml.token_type".into(),
        TypedValue::Array(ArrayValue::I32(all_types.into_iter().map(|t| t as i32).collect())),
    );
    out.insert("tokenizer.ggml.add_space_prefix".into(), TypedValue::Bool(model.whitespace.add_dummy_prefix));
    out.insert(
        "tokenizer.ggml.token_type_count".into(),
        TypedValue::U32(config.get("type_vocab_size").and_then(Value::as_u64).unwrap_or(1) as u32),
    );
    out.insert(
        "tokenizer.ggml.remove_extra_whitespaces".into(),
        TypedValue::Bool(model.whitespace.remove_extra_whitespaces),
    );
    if !model.precompiled_charsmap.is_empty() {
        out.insert(
            "tokenizer.ggml.precompiled_charsmap".into(),
            TypedValue::Array(ArrayValue::U8(model.precompiled_charsmap.clone())),
        );
    }
    let tokenizer_config = json(root, "tokenizer_config.json")?;
    let tokenizer_json = json(root, "tokenizer.json")?;
    special_vocab(
        root,
        config,
        tokenizer_config.as_ref(),
        tokenizer_json.as_ref(),
        false,
        Some(n_vocab),
        &DEFAULT_TYPES,
        &mut out,
    )?;
    Ok(out)
}

/// `vocab_sentencepiece`: the pieces of `tokenizer.model`, then the tokens two JSON files add, then
/// `special_vocab`.
fn vocab_sentencepiece(
    root: &Path,
    config: &Value,
    tokenizer_config: Option<&Value>,
    out: &mut Metadata,
) -> Result<()> {
    let model_path = root.join("tokenizer.model");
    if !model_path.is_file() {
        return Err(Error::Unsupported {
            path: root.to_path_buf(),
            detail: "the directory has no tokenizer.model".into(),
        });
    }
    let model = sentencepiece::read(&model_path)?;
    // The size is config.json's vocab_size_per_layer_input, else its vocab_size, else the number of pieces (Python's
    // `or`: a zero counts as absent).
    let size = truthy_usize(config.get("vocab_size_per_layer_input"))
        .or_else(|| truthy_usize(config.get("vocab_size")))
        .unwrap_or(model.pieces.len());

    let (mut tokens, mut scores, mut types) = sp_pieces(&model, size, root)?;

    added_tokens_json(root, size, &mut tokens, &mut scores, &mut types)?;

    // tokenizer_config.json added_tokens_decoder: CONTROL when the entry is special or its text looks special,
    // USER_DEFINED otherwise (with U+2581 written as a space), and the score -1000.
    if let Some(decoder) = tokenizer_config.and_then(|tc| tc.get("added_tokens_decoder")).filter(|v| !v.is_null()) {
        let entries = decoder
            .as_object()
            .ok_or_else(|| malformed(root, "tokenizer_config.json added_tokens_decoder is not an object".into()))?;
        for (key, entry) in entries {
            let bad = || {
                malformed(
                    root,
                    format!("tokenizer_config.json added_tokens_decoder entry {key:?} has no id or content"),
                )
            };
            let id: usize = key.parse().map_err(|_| bad())?;
            let content = entry.get("content").and_then(Value::as_str).ok_or_else(bad)?;
            if id >= size {
                continue;
            }
            // Special when the entry's flag is set (by Python's truthiness) or the text looks special.
            let special = entry.get("special").is_some_and(|v| v.as_bool().unwrap_or(!v.is_null()));
            if special || looks_special(content) {
                tokens[id] = content.to_owned();
                types[id] = GgufTokenType::Control;
            } else {
                tokens[id] = content.replace('\u{2581}', " ");
                types[id] = GgufTokenType::UserDefined;
            }
            scores[id] = ADDED_SCORE;
        }
    }

    out.insert("tokenizer.ggml.model".into(), TypedValue::String("llama".into()));
    out.insert("tokenizer.ggml.pre".into(), TypedValue::String("default".into()));
    out.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(tokens)));
    out.insert("tokenizer.ggml.scores".into(), TypedValue::Array(ArrayValue::F32(scores)));
    let codes = types.into_iter().map(|t| t as i32).collect();
    out.insert("tokenizer.ggml.token_type".into(), TypedValue::Array(ArrayValue::I32(codes)));
    // gguf-py's SpecialVocab reads tokenizer.json where there is one, beside tokenizer.model: its special ids, flags
    // and normalizer keys.
    let tokenizer_json = json(root, "tokenizer.json")?;
    special_vocab(root, config, tokenizer_config, tokenizer_json.as_ref(), false, Some(size), &DEFAULT_TYPES, out)
}

/// Python's truthiness of a JSON value: not null, false, zero, or empty.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// The converter's special vocabulary: the chat template, `clean_spaces`, the `add_*_token` flags and the special
/// ids; with `tokenizer_json` (the directory's parsed `tokenizer.json`), also its normalizer and pre-tokenizer keys
/// and what its post-processor says about which special tokens are added; with `load_merges`, the BPE merges
/// (`tokenizer.ggml.merges`), from `tokenizer.json`, else from `merges.txt`.
///
/// `n_vocab` bounds the ids when it is given; `types` are the special-token types looked for.
#[allow(clippy::too_many_arguments)]
fn special_vocab(
    root: &Path,
    config: &Value,
    tokenizer_config: Option<&Value>,
    tokenizer_json: Option<&Value>,
    load_merges: bool,
    n_vocab: Option<usize>,
    types: &[&str],
    out: &mut Metadata,
) -> Result<()> {
    // An empty tokenizer_config.json is as good as no file.
    let mut tc: Option<serde_json::Map<String, Value>> =
        tokenizer_config.and_then(Value::as_object).filter(|tc| !tc.is_empty()).cloned();
    let mut types: Vec<&str> = types.to_vec();
    // (type, value), each type at most once, in the order first set.
    let mut add: Vec<(&str, bool)> = Vec::new();
    // The ids found, the first for each type kept ("set_id").
    let mut ids: Vec<(&str, u32)> = Vec::new();
    let mut added: Vec<Value> = Vec::new();
    let mut merges: Vec<String> = Vec::new();
    if let Some(tj) = tokenizer_json {
        // The merges: a list of "a b" strings, or of [a, b] pairs, which are written as "a b" with each space inside a
        // part made U+0120 (the byte-level alphabet's space), as the vocabulary writes it.
        if let Some(list) = tj["model"]["merges"].as_array().filter(|m| load_merges && !m.is_empty()) {
            let unknown = || {
                malformed(root, "tokenizer.json's merges are in an unknown format; the converter stops there".into())
            };
            if list[0].is_string() {
                merges =
                    list.iter().map(|m| m.as_str().map(str::to_string)).collect::<Option<_>>().ok_or_else(unknown)?;
            } else if list[0].is_array() {
                for pair in list {
                    let parts = pair.as_array().filter(|p| p.len() == 2).ok_or_else(unknown)?;
                    let (a, b) = (parts[0].as_str().ok_or_else(unknown)?, parts[1].as_str().ok_or_else(unknown)?);
                    merges.push(format!("{} {}", a.replace(' ', "\u{120}"), b.replace(' ', "\u{120}")));
                }
            } else {
                return Err(unknown());
            }
        }
        // The normalizer and the pre-tokenizer's Metaspace.
        fn normalizer(x: &Value, out: &mut Metadata) {
            match x["type"].as_str() {
                Some("Lowercase") => {
                    out.insert("tokenizer.ggml.normalizer.lowercase".into(), TypedValue::Bool(true));
                }
                Some("NFC") => {
                    out.insert("tokenizer.ggml.normalizer.nfc".into(), TypedValue::Bool(true));
                }
                Some("StripAccents") => {
                    out.insert("tokenizer.ggml.normalizer.strip_accents".into(), TypedValue::Bool(true));
                }
                Some("BertNormalizer") => {
                    for key in ["lowercase", "strip_accents"] {
                        if let Some(on) = x.get(key).filter(|v| !v.is_null()).and_then(Value::as_bool) {
                            out.insert(format!("tokenizer.ggml.normalizer.{key}"), TypedValue::Bool(on));
                        }
                    }
                }
                Some("Sequence") => {
                    for y in x["normalizers"].as_array().into_iter().flatten() {
                        normalizer(y, out);
                    }
                }
                _ => {}
            }
        }
        fn pre_tokenizer(x: &Value, out: &mut Metadata) {
            match x["type"].as_str() {
                Some("Metaspace") => {
                    if let Some(scheme) = x["prepend_scheme"].as_str() {
                        out.insert("tokenizer.ggml.metaspace.prepend_scheme".into(), TypedValue::String(scheme.into()));
                    }
                }
                Some("Sequence") => {
                    for y in x["pretokenizers"].as_array().into_iter().flatten() {
                        pre_tokenizer(y, out);
                    }
                }
                _ => {}
            }
        }
        if truthy(&tj["normalizer"]) {
            normalizer(&tj["normalizer"], out);
        }
        if truthy(&tj["pre_tokenizer"]) {
            pre_tokenizer(&tj["pre_tokenizer"], out);
        }
        added = tj["added_tokens"].as_array().cloned().unwrap_or_default();
        // CLS stands in for BOS and SEP for EOS in the file's names; the post-processor then says which tokens a text gets.
        let name = |tc: &Option<serde_json::Map<String, Value>>, k: &str| -> Value {
            tc.as_ref().and_then(|t| t.get(k)).cloned().unwrap_or(Value::Null)
        };
        let set = |tc: &mut Option<serde_json::Map<String, Value>>, k: &str, v: &Value| {
            if let Some(t) = tc.as_mut() {
                t.insert(k.into(), v.clone());
            }
        };
        let (mut bos, mut cls, mut eos, mut sep) =
            (name(&tc, "bos_token"), name(&tc, "cls_token"), name(&tc, "eos_token"), name(&tc, "sep_token"));
        if !truthy(&bos) && truthy(&cls) && tc.is_some() {
            bos = cls.clone();
            set(&mut tc, "bos_token", &bos);
        }
        if !truthy(&eos) && truthy(&sep) && tc.is_some() {
            eos = sep.clone();
            set(&mut tc, "eos_token", &eos);
        }
        let set_add = |add: &mut Vec<(&str, bool)>, typ: &'static str, value: bool, keep_first: bool| match add
            .iter_mut()
            .find(|(t, _)| *t == typ)
        {
            Some(entry) if !keep_first => entry.1 = value,
            Some(_) => {}
            None => add.push((typ, value)),
        };
        let pp = &tj["post_processor"];
        let processors: Vec<Value> = if truthy(pp) {
            match pp.get("processors") {
                Some(list) => list.as_array().cloned().unwrap_or_default(),
                None => vec![pp.clone()],
            }
        } else {
            Vec::new()
        };
        let tid = |piece: &Value| piece["SpecialToken"]["id"].as_str().map(str::to_string);
        for p in &processors {
            match p["type"].as_str() {
                Some("ByteLevel") => {
                    set_add(&mut add, "bos", false, true);
                    set_add(&mut add, "eos", false, true);
                }
                Some("RobertaProcessing") => {
                    for typ in ["bos", "eos", "sep"] {
                        set_add(&mut add, typ, true, false);
                    }
                    if !truthy(&cls) && tc.is_some() {
                        cls = p["cls"].get(0).cloned().unwrap_or_else(|| bos.clone());
                        set(&mut tc, "cls_token", &cls);
                    }
                    if !truthy(&sep) && tc.is_some() {
                        sep = p["sep"].get(0).cloned().unwrap_or_else(|| eos.clone());
                        set(&mut tc, "sep_token", &sep);
                    }
                }
                Some("TemplateProcessing") => {
                    let single = p["single"].as_array().cloned().unwrap_or_default();
                    let pair = p["pair"].as_array().cloned().unwrap_or_default();
                    let (mut first, mut last): (Option<String>, Option<String>) = (None, None);
                    let is = |v: &Value, s: &str| v.as_str() == Some(s);
                    if single.len() > 1 {
                        first = tid(&single[0]);
                        if let Some(f) = first.clone().filter(|f| !f.is_empty()) {
                            if tc.is_none() {
                                bos = Value::String(f.clone());
                            } else if !is(&bos, &f) && !is(&cls, &f) {
                                if !truthy(&bos) {
                                    bos = Value::String(f.clone());
                                    set(&mut tc, "bos_token", &bos);
                                }
                                if !truthy(&cls) {
                                    cls = Value::String(f.clone());
                                    set(&mut tc, "cls_token", &cls);
                                }
                            }
                            set_add(&mut add, "bos", is(&bos, &f) || is(&cls, &f), false);
                        }
                        last = tid(&single[single.len() - 1]);
                        if let Some(l) = last.clone().filter(|l| !l.is_empty()) {
                            if tc.is_none() {
                                eos = Value::String(l.clone());
                            } else if !is(&eos, &l) {
                                // The old EOS becomes EOT, or EOM when EOT is taken.
                                if !types.contains(&"eot") {
                                    types.push("eot");
                                    set(&mut tc, "eot_token", &eos);
                                } else if !types.contains(&"eom") {
                                    types.push("eom");
                                    set(&mut tc, "eom_token", &eos);
                                }
                                eos = Value::String(l.clone());
                                set(&mut tc, "eos_token", &eos);
                            }
                            set_add(&mut add, "eos", is(&eos, &l), false);
                        }
                    }
                    if !pair.is_empty() {
                        let a = usize::from(first.as_ref().is_some_and(|f| !f.is_empty()) && tid(&pair[0]) == first);
                        let b = if last.is_some()
                            && last.as_ref().is_some_and(|l| !l.is_empty())
                            && tid(&pair[pair.len() - 1]) == last
                        {
                            pair.len() - 1
                        } else {
                            pair.len()
                        };
                        let mid: Vec<Value> = if a <= b { pair[a..b].to_vec() } else { Vec::new() };
                        let sequence = |v: &Value| v["Sequence"]["id"].as_str().map(str::to_string);
                        if mid.len() > 2
                            && sequence(&mid[0]).as_deref() == Some("A")
                            && sequence(&mid[mid.len() - 1]).as_deref() == Some("B")
                        {
                            let mid = &mid[1..mid.len() - 1];
                            let mut add_sep = false;
                            let in_sep_or_eos =
                                |t: &Option<String>| t.as_deref().is_some_and(|t| is(&sep, t) || is(&eos, t));
                            if tid(&mid[0]).is_some_and(|t| !t.is_empty())
                                && in_sep_or_eos(&tid(&mid[0]))
                                && last.is_none()
                            {
                                add_sep = true;
                            }
                            if mid.len() == 2
                                && tid(&mid[1]).is_some_and(|t| !t.is_empty())
                                && in_sep_or_eos(&tid(&mid[1]))
                            {
                                add_sep = true;
                            }
                            set_add(&mut add, "sep", add_sep, false);
                            if add_sep && !truthy(&sep) && tc.is_some() {
                                set(&mut tc, "sep_token", &eos);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let tc = tc.as_ref();
    if let Some(tc) = tc {
        // The template files win over tokenizer_config.json's `chat_template` (the converter from llama.cpp
        // 7bcbc04fbf47 on): chat_template.jinja is the template, and the default among named ones when
        // additional_chat_templates/ has more; without it, chat_template.json's `chat_template` (none when that file
        // lacks the key). So with a .jinja file the converter takes the template transformers uses.
        let mut named: Vec<(String, String)> = Vec::new();
        let mut template: Option<Value> = tc.get("chat_template").cloned();
        if let Some(jinja) = text(&root.join("chat_template.jinja"))? {
            named = additional_templates(root)?;
            if named.is_empty() {
                template = Some(Value::String(jinja));
            } else {
                named.insert(0, ("default".into(), jinja));
                template = None;
            }
        } else if let Some(file) = json(root, "chat_template.json")? {
            template = file.get("chat_template").cloned();
        }
        match template {
            Some(Value::String(source)) => {
                out.insert("tokenizer.chat_template".into(), TypedValue::String(source));
            }
            // A list of {"name", "template"} objects is the same as the named files.
            Some(Value::Array(entries)) => {
                for entry in &entries {
                    let name = entry.get("name").and_then(Value::as_str).unwrap_or("");
                    if let Some(source) = entry.get("template").and_then(Value::as_str) {
                        named.push((name.to_owned(), source.to_owned()));
                    }
                }
            }
            _ => {}
        }
        // Named templates: the one called default goes under the plain key. A name keeps its ASCII letters and digits;
        // every other character becomes '_'.
        let mut names: Vec<String> = Vec::new();
        for (name, source) in named {
            let name: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
            if name.is_empty() {
                continue;
            }
            if name == "default" {
                out.insert("tokenizer.chat_template".into(), TypedValue::String(source));
            } else {
                out.insert(format!("tokenizer.chat_template.{name}"), TypedValue::String(source));
                if !names.contains(&name) {
                    names.push(name);
                }
            }
        }
        if !names.is_empty() {
            // The converter writes them in the order of a Python set, which is not defined; sorted
            // here.
            names.sort();
            out.insert("tokenizer.chat_templates".into(), TypedValue::Array(ArrayValue::String(names)));
        }

        if let Some(flag) = tc.get("clean_up_tokenization_spaces").and_then(Value::as_bool) {
            out.insert("tokenizer.ggml.clean_spaces".into(), TypedValue::Bool(flag));
        }
        for &typ in &types {
            if let Some(flag) = tc.get(&format!("add_{typ}_token")).and_then(Value::as_bool)
                && !add.iter().any(|(t, _)| *t == typ)
            {
                add.push((typ, flag));
            }
            // The id of the added token with that text (tokenizer.json's added tokens; none without that file).
            let entry = tc.get(&format!("{typ}_token"));
            let content = match entry {
                Some(Value::String(s)) => Some(s.as_str()),
                Some(Value::Object(o)) => o.get("content").and_then(Value::as_str),
                _ => None,
            };
            let found = content
                .and_then(|c| added.iter().find(|a| a["content"].as_str() == Some(c)))
                .and_then(|a| a["id"].as_i64());
            if let Some(id) = found {
                if id < 0 {
                    return Err(malformed(root, "a negative special token id; the converter stops there".into()));
                }
                if n_vocab.is_none_or(|n| (id as usize) < n) && !ids.iter().any(|(t, _)| *t == typ) {
                    ids.push((typ, id as u32));
                }
            }
        }
    }

    // merges.txt, when tokenizer.json gave none: an optional first line starting with '#', then two fields a line
    // (fields split at white space as Python's str.split splits; a line with another number of fields is skipped).
    if load_merges
        && merges.is_empty()
        && let Some(file) = text(&root.join("merges.txt"))?
    {
        let mut lines: Vec<&str> = file.split('\n').collect();
        if lines.first().is_some_and(|l| l.trim().starts_with('#')) {
            lines.remove(0);
        }
        let space = |c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);
        for line in lines {
            let fields: Vec<&str> = line.split(space).filter(|f| !f.is_empty()).collect();
            if let [a, b] = fields[..] {
                merges.push(format!("{a} {b}"));
            }
        }
    }

    // config.json: "<type>_token_id", or the same key under text_config. The first value found for a
    // type is kept, and nothing was found before this.
    for &typ in &types {
        let key = format!("{typ}_token_id");
        let value = match config.get(&key).filter(|v| !v.is_null()) {
            Some(value) => Some(value),
            None => config.get("text_config").and_then(|tc| tc.get(&key)),
        };
        // Only an integer is an id (a boolean is not).
        let Some(id) = value.and_then(Value::as_i64) else { continue };
        if id < 0 {
            return Err(malformed(root, format!("config.json {key} is negative; the converter stops there")));
        }
        let Ok(id) = u32::try_from(id) else { continue };
        if n_vocab.is_some_and(|n| id as usize >= n) {
            continue;
        }
        if !ids.iter().any(|(t, _)| *t == typ) {
            ids.push((typ, id));
        }
    }
    if !merges.is_empty() {
        out.insert("tokenizer.ggml.merges".into(), TypedValue::Array(ArrayValue::String(merges)));
    }
    // The `cls` type has no GGUF key, so it is not written.
    for (typ, id) in ids {
        if let Some((_, gguf_key)) = SPECIAL_KEYS.iter().find(|(t, _)| *t == typ) {
            out.insert(format!("tokenizer.ggml.{gguf_key}"), TypedValue::U32(id));
        }
    }
    for (typ, flag) in add {
        if matches!(typ, "bos" | "eos" | "sep") {
            out.insert(format!("tokenizer.ggml.add_{typ}_token"), TypedValue::Bool(flag));
        }
    }
    Ok(())
}

/// The files `additional_chat_templates/<name>.jinja`, as `(name, text)`, sorted by name.
fn additional_templates(root: &Path) -> Result<Vec<(String, String)>> {
    let dir = root.join("additional_chat_templates");
    let Ok(entries) = std::fs::read_dir(&dir) else { return Ok(Vec::new()) };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = path.file_stem().and_then(|s| s.to_str());
        if path.extension().is_some_and(|e| e == "jinja")
            && let (Some(name), Some(source)) = (name, text(&path)?)
        {
            out.push((name.to_owned(), source));
        }
    }
    out.sort();
    Ok(out)
}

/// Which variant of the converter's base vocabulary writer a class uses (see [`bpe_keys`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BaseKind {
    /// The usual writer: an added token that is not normalised is encoded and decoded once through the tokenizer, and
    /// is a control token when it is special or looks special, else user-defined with U+2581 written as a space.
    Default,
    /// Dream's and LLaDA's: an added token is a control token when it is special, else user-defined, as written.
    Simple,
    /// Nemotron-H's: as the usual writer, without the encoding and decoding.
    NemotronH,
    /// Laguna's: the usual writer, then every `</assistant>` token a control token.
    Laguna,
}

/// The GGUF tokenizer keys the converter writes for a directory with a byte-level BPE `tokenizer.json`
/// (`tokenizer.ggml.model` "gpt2"): the tokens and their types, the pre-tokenizer's name, the merges, and the special
/// vocabulary (ids, `add_*_token` flags, chat template, normalizer keys).
///
/// `vocab_size`, when given, is the vocabulary size to write (a class may pad config.json's); otherwise config.json's
/// `vocab_size` (or its `text_config`'s), else the number of tokens. Ids below it that no token has are written as
/// `[PAD<id>]`, unused. `pre`, when given, is the pre-tokenizer's name (a class that names its own); otherwise it is
/// found as the converter finds it: the tokenizer, as transformers loads it, encodes a fixed text, special tokens
/// included, and the SHA-256 of the ids as Python prints the list is looked up in the converter's table.
///
/// # Errors
///
/// - [`Error::Unsupported`] for a directory without `tokenizer.json`, a tokenizer that hashes to no known
///   pre-tokenizer (the converter refuses it too), or a tokenizer class named only in config.json that transformers
///   would rebuild the post-processor for (not followed here).
/// - [`Error::Malformed`] where the converter stops: a token id at or above the vocabulary size, merges in an unknown
///   format, a negative special id.
/// - As for [`HfTokenizer::from_json`](crate::hf::HfTokenizer::from_json) and [`crate::hf_sidecars::load`] for files
///   that cannot be read.
pub fn bpe_keys(root: &Path, kind: BaseKind, vocab_size: Option<usize>, pre: Option<&str>) -> Result<Metadata> {
    let tj_path = root.join("tokenizer.json");
    let tj = json(root, "tokenizer.json")?.ok_or_else(|| Error::Unsupported {
        path: tj_path.clone(),
        detail: "no tokenizer.json: the vocabulary is built from other files by transformers".into(),
    })?;
    let tc = json(root, "tokenizer_config.json")?;
    let config = json(root, "config.json")?.unwrap_or(Value::Null);
    // The tokenizer as transformers loads it: tokenizer.json, with the post-processor rebuilt where the class asks.
    let mut hf = crate::hf::HfTokenizer::from_json(&tj, &tj_path)?;
    let named_in_config = config.get("tokenizer_class").and_then(Value::as_str);
    let named_in_tc = tc.as_ref().and_then(|tc| tc.get("tokenizer_class")).and_then(Value::as_str);
    if named_in_tc.is_none() && named_in_config.and_then(crate::hf_sidecars::rebuild_defaults).is_some() {
        return Err(Error::Unsupported {
            path: root.join("config.json"),
            detail: "a tokenizer class named only in config.json, whose post-processor transformers rebuilds".into(),
        });
    }
    crate::hf_sidecars::load(root)?.apply(&mut hf);
    // TextModel's set_vocab sees config.json with its text_config's keys on top.
    let mut merged = config.as_object().cloned().unwrap_or_default();
    if let Some(text) = config.get("text_config").and_then(Value::as_object) {
        merged.extend(text.iter().map(|(k, v)| (k.clone(), v.clone())));
    }
    let size = vocab_size.or_else(|| merged.get("vocab_size").and_then(Value::as_u64).map(|n| n as usize));
    let (tokens, types) = vocab_base(root, &tj, tc.as_ref(), kind, size, &hf)?;
    let pre = match pre {
        Some(name) => name.to_string(),
        None => pre_name(root, &hf)?,
    };
    let mut out = Metadata::new();
    out.insert("tokenizer.ggml.model".into(), TypedValue::String("gpt2".into()));
    out.insert("tokenizer.ggml.pre".into(), TypedValue::String(pre));
    out.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(tokens)));
    out.insert("tokenizer.ggml.token_type".into(), TypedValue::Array(ArrayValue::I32(types)));
    special_vocab(root, &config, tc.as_ref(), Some(&tj), true, None, &DEFAULT_TYPES, &mut out)?;
    Ok(out)
}

/// The pre-tokenizer's name the converter gives the tokenizer `hf` (see [`bpe_keys`]).
fn pre_name(root: &Path, hf: &crate::hf::HfTokenizer) -> Result<String> {
    use sha2::{Digest, Sha256};
    let ids = hf.encode(crate::generated::vocab::CHECK_TEXT, true, true)?;
    // Python's str() of a list of ints: "[1, 2, 3]".
    let listed = format!("[{}]", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(", "));
    let hash: String = Sha256::digest(listed.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    let table = &crate::generated::vocab::PRE_HASHES;
    match table.binary_search_by(|(h, _)| (*h).cmp(hash.as_str())) {
        Ok(at) => Ok(table[at].1.to_string()),
        Err(_) => Err(Error::Unsupported {
            path: root.join("tokenizer.json"),
            detail: format!("a pre-tokenizer the converter does not know (its check text hashes to {hash})"),
        }),
    }
}

/// One added token as the base writer keeps it.
#[derive(Debug, Clone)]
struct Added {
    content: String,
    normalized: bool,
    special: bool,
}

/// The converter's base vocabulary (`get_vocab_base`): every id below the vocabulary size with its token text and
/// type. The vocabulary is tokenizer.json's model vocabulary and added tokens, with what transformers adds when it
/// loads the tokenizer: tokenizer_config.json's `added_tokens_decoder` entries in id order (a text already there takes
/// the entry's flags; a new text gets the next id), then the named special tokens (bos, eos, unk, sep, pad, cls, mask
/// and the additional ones), made special or added.
fn vocab_base(
    root: &Path,
    tj: &Value,
    tc: Option<&Value>,
    kind: BaseKind,
    vocab_size: Option<usize>,
    hf: &crate::hf::HfTokenizer,
) -> Result<(Vec<String>, Vec<i32>)> {
    // The vocabulary as a Python dict: text -> id, in first-insertion order (a later id for a text replaces the value
    // in place).
    let mut order: Vec<String> = Vec::new();
    let mut ids: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
    let set = |order: &mut Vec<String>, ids: &mut std::collections::HashMap<String, u64>, text: &str, id: u64| {
        if ids.insert(text.to_string(), id).is_none() {
            order.push(text.to_string());
        }
    };
    match &tj["model"]["vocab"] {
        Value::Object(map) => {
            for (text, id) in map {
                let id = id.as_u64().ok_or_else(|| malformed(root, format!("the vocabulary's id of {text:?}")))?;
                set(&mut order, &mut ids, text, id);
            }
        }
        Value::Array(list) => {
            for (i, entry) in list.iter().enumerate() {
                let text = entry[0].as_str().ok_or_else(|| malformed(root, format!("vocabulary entry {i}")))?;
                set(&mut order, &mut ids, text, i as u64);
            }
        }
        _ => return Err(malformed(root, "tokenizer.json has no model vocabulary".into())),
    }
    let n_model = ids.len() as u64;
    let mut added: std::collections::HashMap<u64, Added> = std::collections::HashMap::new();
    for a in tj["added_tokens"].as_array().into_iter().flatten() {
        let (Some(id), Some(content)) = (a["id"].as_u64(), a["content"].as_str()) else {
            return Err(malformed(root, "an added token without an id or text".into()));
        };
        added.insert(
            id,
            Added {
                content: content.to_string(),
                normalized: a["normalized"].as_bool().unwrap_or(true),
                special: a["special"].as_bool().unwrap_or(false),
            },
        );
        set(&mut order, &mut ids, content, id);
    }
    // transformers' additions. `put` adds or updates the added token with this text.
    let put = |order: &mut Vec<String>,
               ids: &mut std::collections::HashMap<String, u64>,
               added: &mut std::collections::HashMap<u64, Added>,
               entry: &Value,
               special: Option<bool>| {
        let Some(content) = entry["content"].as_str() else { return };
        let mut e = Added {
            content: content.to_string(),
            normalized: entry.get("normalized").and_then(Value::as_bool).unwrap_or(true),
            special: special.unwrap_or_else(|| entry.get("special").and_then(Value::as_bool).unwrap_or(false)),
        };
        let id = match ids.get(content) {
            Some(&id) => id,
            None => {
                let id = n_model + added.len() as u64;
                set(order, ids, content, id);
                id
            }
        };
        if let Some(old) = added.get(&id)
            && entry.get("normalized").is_none()
        {
            e.normalized = old.normalized;
        }
        added.insert(id, e);
    };
    if let Some(decoder) = tc.and_then(|tc| tc.get("added_tokens_decoder")).and_then(Value::as_object) {
        let mut entries: Vec<(u64, &Value)> =
            decoder.iter().filter_map(|(k, v)| k.parse::<u64>().ok().map(|k| (k, v))).collect();
        entries.sort_by_key(|&(k, _)| k);
        for (key, a) in entries {
            let same = added.get(&key).is_some_and(|old| {
                a.get("content").and_then(Value::as_str) == Some(old.content.as_str())
                    && a.get("normalized").and_then(Value::as_bool) == Some(old.normalized)
                    && a.get("special").and_then(Value::as_bool) == Some(old.special)
            });
            if !same {
                put(&mut order, &mut ids, &mut added, a, None);
            }
        }
    }
    if let Some(tc) = tc {
        let mut named: Vec<&Value> = ["bos", "eos", "unk", "sep", "pad", "cls", "mask"]
            .iter()
            .filter_map(|k| tc.get(format!("{k}_token").as_str()))
            .collect();
        named.extend(tc.get("additional_special_tokens").and_then(Value::as_array).into_iter().flatten());
        for n in named {
            let text = match n {
                Value::String(s) if !s.is_empty() => s.as_str(),
                Value::Object(o) if !o.is_empty() => match o.get("content").and_then(Value::as_str) {
                    Some(text) => text,
                    None => continue,
                },
                _ => continue,
            };
            match ids.get(text).copied().filter(|id| added.contains_key(id)) {
                Some(id) => added.get_mut(&id).expect("checked").special = true,
                None => put(
                    &mut order,
                    &mut ids,
                    &mut added,
                    &serde_json::json!({ "content": text, "normalized": false }),
                    Some(true),
                ),
            }
        }
    }
    let size = vocab_size.unwrap_or(ids.len());
    if ids.values().any(|&id| id as usize >= size) {
        return Err(malformed(
            root,
            format!("a token id is not below the vocabulary size {size}; the converter stops there"),
        ));
    }
    // id -> text; where two texts have one id, the later in the dict's order.
    let mut by_id: Vec<Option<&str>> = vec![None; size];
    for text in &order {
        by_id[ids[text] as usize] = Some(text.as_str());
    }
    let (normal, control, user, unused) = (
        GgufTokenType::Normal as i32,
        GgufTokenType::Control as i32,
        GgufTokenType::UserDefined as i32,
        GgufTokenType::Unused as i32,
    );
    let mut tokens = Vec::with_capacity(size);
    let mut types = Vec::with_capacity(size);
    for (i, text) in by_id.iter().enumerate() {
        let Some(text) = text else {
            tokens.push(format!("[PAD{i}]"));
            types.push(unused);
            continue;
        };
        let entry = added.get(&(i as u64)).filter(|a| a.content == *text);
        let (token, ty) = match (entry, kind) {
            (None, _) => (text.to_string(), normal),
            (Some(a), BaseKind::Simple) => (text.to_string(), if a.special { control } else { user }),
            (Some(a), _) => {
                let mut token = text.to_string();
                if kind != BaseKind::NemotronH && !a.normalized {
                    // Encoded and decoded once through the tokenizer.
                    let ids = hf.encode(&token, false, true)?;
                    token = String::from_utf8_lossy(&hf.decode(&ids, false, true)).into_owned();
                }
                if a.special || looks_special(&token) {
                    (token, control)
                } else {
                    (token.replace('\u{2581}', " "), user)
                }
            }
        };
        tokens.push(token);
        types.push(ty);
    }
    if kind == BaseKind::Laguna {
        for (t, ty) in tokens.iter().zip(types.iter_mut()) {
            if t == "</assistant>" {
                *ty = control;
            }
        }
    }
    Ok((tokens, types))
}

fn malformed(path: &Path, detail: String) -> Error {
    Error::Malformed { path: path.to_path_buf(), format: "hf-tokenizer", detail }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::formats::sentencepiece::fixture::model_bytes;
    use crate::gguf::GgufTokenizer;

    /// A directory under the system's temporary directory, removed when the value is dropped.
    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("tenstok-hfvocab-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            TempDir(dir)
        }

        fn write(&self, name: &str, bytes: &[u8]) {
            let path = self.0.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, bytes).unwrap();
        }

        fn write_json(&self, name: &str, value: &Value) {
            self.write(name, value.to_string().as_bytes());
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Six pieces: unknown, BOS, EOS, a byte, a word with its space, and a user-defined piece.
    fn model() -> Vec<u8> {
        model_bytes(
            &[
                ("<unk>", 0.0, Some(2)),
                ("<s>", 0.0, Some(3)),
                ("</s>", 0.0, Some(3)),
                ("<0x41>", 0.0, Some(6)),
                ("\u{2581}hi", -2.5, None),
                ("kept", -3.0, Some(4)),
            ],
            Some(2),
        )
    }

    fn strings(m: &Metadata, key: &str) -> Vec<String> {
        match m.get(key) {
            Some(TypedValue::Array(ArrayValue::String(v))) => v.clone(),
            other => panic!("{key}: {other:?}"),
        }
    }

    fn types(m: &Metadata) -> Vec<i32> {
        match m.get("tokenizer.ggml.token_type") {
            Some(TypedValue::Array(ArrayValue::I32(v))) => v.clone(),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_pieces_are_laid_over_the_vocabulary_size() {
        let dir = TempDir::new("pieces");
        dir.write("tokenizer.model", &model());
        // vocab_size 8: two ids beyond the model's six are padding.
        let m =
            sentencepiece_keys(&dir.0, &json!({"vocab_size": 8, "bos_token_id": 1, "eos_token_id": 2}), "LlamaModel")
                .unwrap();
        assert_eq!(m.get("tokenizer.ggml.model").and_then(TypedValue::as_str), Some("llama"));
        assert_eq!(m.get("tokenizer.ggml.pre").and_then(TypedValue::as_str), Some("default"));
        assert_eq!(
            strings(&m, "tokenizer.ggml.tokens"),
            ["<unk>", "<s>", "</s>", "<0x41>", "\u{2581}hi", "kept", "[PAD6]", "[PAD7]"]
        );
        // UNKNOWN 2, CONTROL 3, BYTE 6, NORMAL 1; a USER_DEFINED piece becomes NORMAL; padding is UNUSED 5.
        assert_eq!(types(&m), [2, 3, 3, 6, 1, 1, 5, 5]);
        let Some(TypedValue::Array(ArrayValue::F32(scores))) = m.get("tokenizer.ggml.scores") else { panic!() };
        assert_eq!(scores, &[0.0, 0.0, 0.0, 0.0, -2.5, -3.0, -10000.0, -10000.0]);
        assert_eq!(m.get("tokenizer.ggml.bos_token_id").and_then(TypedValue::as_u64), Some(1));
        assert_eq!(m.get("tokenizer.ggml.eos_token_id").and_then(TypedValue::as_u64), Some(2));
        // No tokenizer_config.json: no template, no flags.
        assert!(m.get("tokenizer.chat_template").is_none() && m.get("tokenizer.ggml.add_bos_token").is_none());
        // The keys make a tokenizer.
        let tokenizer = GgufTokenizer::from_metadata(&m, &dir.0).unwrap();
        assert_eq!((tokenizer.n_vocab(), tokenizer.bos(), tokenizer.eos()), (8, Some(1), Some(2)));
        assert_eq!(tokenizer.decode(&[1, 4, 3], false, false), b" hiA");

        // Without a vocab_size the model's own size is used; a smaller one cuts the pieces off.
        assert_eq!(
            strings(&sentencepiece_keys(&dir.0, &json!({}), "LlamaModel").unwrap(), "tokenizer.ggml.tokens").len(),
            6
        );
        let cut = sentencepiece_keys(&dir.0, &json!({"vocab_size": 4, "eos_token_id": 5}), "Qwen2Model").unwrap();
        assert_eq!(strings(&cut, "tokenizer.ggml.tokens").len(), 4);
        // An id that is not below the size is not written.
        assert!(cut.get("tokenizer.ggml.eos_token_id").is_none());
    }

    #[test]
    fn the_json_files_add_and_retype_tokens() {
        let dir = TempDir::new("added");
        dir.write("tokenizer.model", &model());
        dir.write_json("added_tokens.json", &json!({"<extra>": 6, "<beyond>": 99}));
        dir.write_json(
            "tokenizer_config.json",
            &json!({
                "add_bos_token": true, "add_eos_token": false, "add_prefix_space": false,
                "clean_up_tokenization_spaces": false, "chat_template": "{{ messages }}",
                "added_tokens_decoder": {
                    "2": {"content": "</s>", "special": true},
                    "5": {"content": "\u{2581}kept one", "special": false},
                    "7": {"content": "<|tool|>", "special": false},
                    "40": {"content": "<late>", "special": true},
                },
            }),
        );
        let m = sentencepiece_keys(&dir.0, &json!({"vocab_size": 8}), "LlamaModel").unwrap();
        // 5: not special, so USER_DEFINED with U+2581 as a space. 6: from added_tokens.json. 7: looks
        // special by its form. Ids 40 and 99 are outside the vocabulary.
        assert_eq!(
            strings(&m, "tokenizer.ggml.tokens"),
            ["<unk>", "<s>", "</s>", "<0x41>", "\u{2581}hi", " kept one", "<extra>", "<|tool|>"]
        );
        assert_eq!(types(&m), [2, 3, 3, 6, 1, 4, 4, 3]);
        assert_eq!(m.get("tokenizer.ggml.add_bos_token").and_then(TypedValue::as_bool), Some(true));
        assert_eq!(m.get("tokenizer.ggml.add_eos_token").and_then(TypedValue::as_bool), Some(false));
        assert_eq!(m.get("tokenizer.ggml.add_space_prefix").and_then(TypedValue::as_bool), Some(false));
        assert_eq!(m.get("tokenizer.ggml.clean_spaces").and_then(TypedValue::as_bool), Some(false));
        assert_eq!(m.get("tokenizer.chat_template").and_then(TypedValue::as_str), Some("{{ messages }}"));
        // Qwen2Model does not look at add_prefix_space.
        let qwen = sentencepiece_keys(&dir.0, &json!({"vocab_size": 8}), "Qwen2Model").unwrap();
        assert!(qwen.get("tokenizer.ggml.add_space_prefix").is_none());
    }

    #[test]
    fn the_chat_template_files_win_over_the_config() {
        let dir = TempDir::new("template");
        dir.write("tokenizer.model", &model());
        dir.write_json("tokenizer_config.json", &json!({"tokenizer_class": "LlamaTokenizer"}));
        dir.write("chat_template.jinja", b"from the file");
        let m = sentencepiece_keys(&dir.0, &json!({}), "LlamaModel").unwrap();
        assert_eq!(m.get("tokenizer.chat_template").and_then(TypedValue::as_str), Some("from the file"));
        // Named files beside it: 'default' is the plain key, the others get keys of their own.
        dir.write("additional_chat_templates/tool-use.jinja", b"for tools");
        let m = sentencepiece_keys(&dir.0, &json!({}), "LlamaModel").unwrap();
        assert_eq!(m.get("tokenizer.chat_template").and_then(TypedValue::as_str), Some("from the file"));
        assert_eq!(m.get("tokenizer.chat_template.tool_use").and_then(TypedValue::as_str), Some("for tools"));
        assert_eq!(strings(&m, "tokenizer.chat_templates"), ["tool_use"]);
        // The files win over tokenizer_config.json's own template (llama.cpp 7bcbc04fbf47).
        dir.write_json("tokenizer_config.json", &json!({"chat_template": "from the config"}));
        let m = sentencepiece_keys(&dir.0, &json!({}), "LlamaModel").unwrap();
        assert_eq!(m.get("tokenizer.chat_template").and_then(TypedValue::as_str), Some("from the file"));
        assert_eq!(strings(&m, "tokenizer.chat_templates"), ["tool_use"]);
        // Without them the config's is used, and a chat_template.json without the key gives none.
        std::fs::remove_file(dir.0.join("chat_template.jinja")).unwrap();
        let m = sentencepiece_keys(&dir.0, &json!({}), "LlamaModel").unwrap();
        assert_eq!(m.get("tokenizer.chat_template").and_then(TypedValue::as_str), Some("from the config"));
        assert!(m.get("tokenizer.chat_templates").is_none());
        dir.write_json("chat_template.json", &json!({"other": 1}));
        let m = sentencepiece_keys(&dir.0, &json!({}), "LlamaModel").unwrap();
        assert!(m.get("tokenizer.chat_template").is_none());
    }

    #[test]
    fn codellama_and_the_49152_vocabulary() {
        let dir = TempDir::new("codellama");
        dir.write("tokenizer.model", &model());
        // CodeLlama is recognised by its size: an EOT id, 32010 unless config.json names one.
        let m = sentencepiece_keys(&dir.0, &json!({"vocab_size": 32016}), "LlamaModel").unwrap();
        assert_eq!(m.get("tokenizer.ggml.eot_token_id").and_then(TypedValue::as_u64), Some(32010));
        let m = sentencepiece_keys(&dir.0, &json!({"vocab_size": 32016, "eot_token_id": 7}), "LlamaModel").unwrap();
        assert_eq!(m.get("tokenizer.ggml.eot_token_id").and_then(TypedValue::as_u64), Some(7));
        let m = sentencepiece_keys(&dir.0, &json!({"vocab_size": 49152}), "LlamaModel").unwrap();
        assert_eq!(m.get("tokenizer.ggml.add_bos_token").and_then(TypedValue::as_bool), Some(false));
    }

    #[test]
    fn refusals() {
        let dir = TempDir::new("refusals");
        let refused = |class: &str, config: Value| sentencepiece_keys(&dir.0, &config, class).unwrap_err();
        // No tokenizer.model.
        assert!(matches!(refused("LlamaModel", json!({})), Error::Unsupported { .. }));
        dir.write("tokenizer.model", &model());
        assert!(matches!(refused("GemmaModel", json!({})), Error::Unsupported { .. }));
        assert!(matches!(refused("LlamaModel", json!({"bos_token_id": -1})), Error::Malformed { .. }));
        dir.write("tekken.json", b"{}");
        assert!(matches!(refused("LlamaModel", json!({})), Error::Unsupported { .. }));
    }

    #[test]
    fn text_that_looks_special() {
        for token in ["<pad>", "<|im_end|>", "<\u{FF5C}end\u{FF5C}>", "<unused12>", "[@BOS@]"] {
            assert!(looks_special(token), "{token}");
        }
        for token in ["<s>", "pad", "<|open", "unused>"] {
            assert!(!looks_special(token), "{token}");
        }
    }

    /// A byte-level BPE directory written here: the 256 byte tokens, "hi" (id 256, from the one merge), three added
    /// tokens (257 special, 258 normalised, 259 not normalised), tokenizer_config.json adding one more and naming a
    /// pad token that is not there, and config.json's vocabulary of 264.
    fn bpe_dir(name: &str, merges: Value, vocab_size: u64) -> TempDir {
        let dir = TempDir::new(name);
        let mut vocab = serde_json::Map::new();
        for b in 0..=255u8 {
            vocab.insert(crate::bytes::byte_to_char(b).to_string(), json!(b));
        }
        vocab.insert("hi".into(), json!(256));
        let added = |id: u64, content: &str, special: bool, normalized: bool| {
            json!({"id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
                   "normalized": normalized, "special": special})
        };
        dir.write_json(
            "tokenizer.json",
            &json!({
                "version": "1.0",
                "truncation": null, "padding": null,
                "added_tokens": [added(257, "<|end|>", true, false), added(258, "Name", false, true),
                                 added(259, "<sep>", false, false)],
                "normalizer": null,
                "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
                "post_processor": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true},
                "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
                "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                          "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                          "vocab": vocab, "merges": merges}
            }),
        );
        dir.write_json(
            "tokenizer_config.json",
            &json!({
                "added_tokens_decoder": {"260": {"content": "<|new|>", "special": true, "normalized": false}},
                "bos_token": "<|end|>",
                "pad_token": "<pad2>",
                "chat_template": "{{ messages }}",
            }),
        );
        dir.write_json("config.json", &json!({"vocab_size": vocab_size}));
        dir
    }

    #[test]
    fn a_bpe_directory_gives_the_converters_keys() {
        let dir = bpe_dir("bpe", json!(["h i"]), 264);
        let m = bpe_keys(&dir.0, BaseKind::Default, None, Some("test-pre")).unwrap();
        assert_eq!(m.get("tokenizer.ggml.model"), Some(&TypedValue::String("gpt2".into())));
        assert_eq!(m.get("tokenizer.ggml.pre"), Some(&TypedValue::String("test-pre".into())));
        let tokens = strings(&m, "tokenizer.ggml.tokens");
        assert_eq!(tokens.len(), 264);
        assert_eq!(&tokens[256..], ["hi", "<|end|>", "Name", "<sep>", "<|new|>", "<pad2>", "[PAD262]", "[PAD263]"]);
        // Normal, control (special), user-defined (normalised, not special), user-defined (not normalised: encoded
        // and decoded, the same text), control (added by the config), control (the named pad token), unused twice.
        assert_eq!(&types(&m)[256..], [1, 3, 4, 4, 3, 3, 5, 5]);
        assert_eq!(strings(&m, "tokenizer.ggml.merges"), ["h i"]);
        assert_eq!(m.get("tokenizer.ggml.bos_token_id"), Some(&TypedValue::U32(257)));
        assert_eq!(m.get("tokenizer.chat_template"), Some(&TypedValue::String("{{ messages }}".into())));
        // The simple writer types added tokens by their flag alone and leaves them as written.
        let simple = bpe_keys(&dir.0, BaseKind::Simple, None, Some("x")).unwrap();
        assert_eq!(&types(&simple)[257..262], [3, 4, 4, 3, 3]);
        // A vocabulary padded by the class.
        let padded = bpe_keys(&dir.0, BaseKind::Default, Some(272), Some("x")).unwrap();
        assert_eq!(strings(&padded, "tokenizer.ggml.tokens").len(), 272);
    }

    #[test]
    fn merges_as_pairs_are_joined() {
        let dir = bpe_dir("pairs", json!([["h", "i"]]), 264);
        let m = bpe_keys(&dir.0, BaseKind::Default, None, Some("x")).unwrap();
        assert_eq!(strings(&m, "tokenizer.ggml.merges"), ["h i"]);
    }

    #[test]
    fn what_the_converter_refuses_is_refused() {
        // This tokenizer's check-text ids hash to no pre-tokenizer the converter knows.
        let dir = bpe_dir("unknown", json!(["h i"]), 264);
        assert!(matches!(bpe_keys(&dir.0, BaseKind::Default, None, None), Err(Error::Unsupported { .. })));
        // A token id at or above the vocabulary size.
        let small = bpe_dir("small", json!(["h i"]), 200);
        assert!(matches!(bpe_keys(&small.0, BaseKind::Default, None, Some("x")), Err(Error::Malformed { .. })));
        // No tokenizer.json.
        let none = TempDir::new("none");
        assert!(matches!(bpe_keys(&none.0, BaseKind::Default, None, Some("x")), Err(Error::Unsupported { .. })));
    }

    #[test]
    fn gemma3_and_a_tokenizer_json_beside_the_model() {
        let dir = TempDir::new("gemma3");
        dir.write("tokenizer.model", &model());
        // gguf-py reads tokenizer.json beside tokenizer.model: here its normalizer.
        dir.write_json(
            "tokenizer.json",
            &json!({"added_tokens": [], "normalizer": {"type": "Lowercase"}, "model": {"type": "Unigram", "vocab": []}}),
        );
        let config = json!({"vocab_size": 6});
        let m = sentencepiece_keys(&dir.0, &config, "Gemma3Model").unwrap();
        assert_eq!(m.get("tokenizer.ggml.add_space_prefix"), Some(&TypedValue::Bool(false)));
        assert_eq!(m.get("tokenizer.ggml.normalizer.lowercase"), Some(&TypedValue::Bool(true)));
        let q = sentencepiece_keys(&dir.0, &config, "Qwen2Model").unwrap();
        assert!(q.get("tokenizer.ggml.add_space_prefix").is_none());
    }

    /// A Llama 2 style tokenizer.json: byte fallback, a Sequence decoder, five model tokens and two added ones.
    fn llama2_dir(name: &str, tc: Value) -> TempDir {
        let dir = TempDir::new(name);
        dir.write_json(
            "tokenizer.json",
            &json!({
                "added_tokens": [
                    {"id": 1, "content": "<s>", "special": true, "normalized": false},
                    {"id": 5, "content": "<extra>", "special": false, "normalized": false},
                    {"id": 6, "content": "<|channel>", "special": true, "normalized": false}
                ],
                "decoder": {"type": "Sequence", "decoders": []},
                "model": {"type": "BPE", "byte_fallback": true, "ignore_merges": false,
                          "vocab": {"<unk>": 0, "<s>": 1, "</s>": 2, "<0x41>": 3, "a": 4}, "merges": ["a a"]}
            }),
        );
        dir.write_json("tokenizer_config.json", &tc);
        dir
    }

    #[test]
    fn llama_hf_and_gemma4() {
        let dir = llama2_dir("llamahf", json!({"bos_token": "<s>", "audio_token": "a"}));
        let config = json!({});
        let m = llama_hf_keys(&dir.0, &config).unwrap();
        assert_eq!(m.get("tokenizer.ggml.model"), Some(&TypedValue::String("llama".into())));
        assert_eq!(
            strings(&m, "tokenizer.ggml.tokens"),
            ["<unk>", "<s>", "</s>", "<0x41>", "a", "<extra>", "<|channel>"]
        );
        // Normal, control (the named BOS), normal, byte, normal, then the added tokens above the vocabulary.
        assert_eq!(types(&m), [1, 3, 1, 6, 1, 4, 4]);
        assert!(m.get("tokenizer.ggml.merges").is_none());
        let g = gemma4_keys(&dir.0, &config).unwrap();
        assert_eq!(g.get("tokenizer.ggml.model"), Some(&TypedValue::String("gemma4".into())));
        assert!(g.get("tokenizer.ggml.pre").is_none());
        // "a" is named by audio_token: control; "<|channel>" is kept visible: user-defined.
        assert_eq!(types(&g), [1, 3, 1, 6, 3, 4, 4]);
        assert_eq!(strings(&g, "tokenizer.ggml.merges"), ["a a"]);
        assert_eq!(g.get("tokenizer.ggml.add_bos_token"), Some(&TypedValue::Bool(true)));
        assert_eq!(g.get("tokenizer.ggml.add_space_prefix"), Some(&TypedValue::Bool(false)));
        // A Llama 3 style tokenizer is not LlamaHfVocab's.
        let l3 = TempDir::new("llama3");
        l3.write_json(
            "tokenizer.json",
            &json!({"added_tokens": [], "decoder": {"type": "ByteLevel"},
                    "model": {"type": "BPE", "byte_fallback": false, "ignore_merges": true, "vocab": {"a": 0}}}),
        );
        assert!(matches!(llama_hf_keys(&l3.0, &config), Err(Error::Unsupported { .. })));
    }

    #[test]
    fn phi3_types_added_tokens_by_their_flag() {
        let dir = TempDir::new("phi3");
        dir.write("tokenizer.model", &model());
        dir.write_json(
            "tokenizer_config.json",
            &json!({"tokenizer_class": "LlamaTokenizer",
                    "added_tokens_decoder": {"5": {"content": "\u{2581}kept", "special": false}, "4": {"content": "hi!", "special": true}}}),
        );
        let m = sentencepiece_keys(&dir.0, &json!({"vocab_size": 6}), "Phi3MiniModel").unwrap();
        let tokens = strings(&m, "tokenizer.ggml.tokens");
        // U+2581 kept; a special entry is control whatever its text.
        assert_eq!(&tokens[4..], ["hi!", "\u{2581}kept"]);
        assert_eq!(&types(&m)[4..], [3, 4]);
        // Without tokenizer_class the converter stops.
        dir.write_json("tokenizer_config.json", &json!({}));
        assert!(matches!(
            sentencepiece_keys(&dir.0, &json!({"vocab_size": 6}), "Phi3MiniModel"),
            Err(Error::Malformed { .. })
        ));
    }
}
