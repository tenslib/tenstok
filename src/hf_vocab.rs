//! # A SentencePiece directory's tokenizer, as a GGUF conversion of it would hold it
//!
//! Some Hugging Face model directories have no `tokenizer.json`, only a SentencePiece
//! `tokenizer.model` and a few JSON files. This module turns such a directory into the GGUF tokenizer
//! keys (`tokenizer.ggml.tokens`, `scores`, `token_type`, the special ids, the chat template, ...)
//! that the usual Hugging Face to GGUF converter would write for it. `tokenizer::gguf` then tokenises with
//! those keys as it does for any GGUF file.
//!
//! ```text
//!   tokenizer.model -----------+
//!   added_tokens.json ---------+
//!   tokenizer_config.json -----+-> sentencepiece_keys (this file) -> Metadata -> GgufTokenizer
//!   config.json ---------------+       "tokenizer.ggml.model" = "llama", ...
//!   chat_template.jinja ... ---+
//! ```
//!
//! This follows the converter step by step, so that the keys are the ones it would write.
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
//! no claim to equal the SentencePiece library's). A directory that has a `tokenizer.json` is not affected: that
//! file is read by [`crate::hf`], as transformers reads it.
//!
//! ## Not covered
//!
//! - A directory with a `tokenizer.json`. The converter would still use `tokenizer.model` for its
//!   vocabulary and read special ids and flags from `tokenizer.json`; this module is only called
//!   when there is none, so that half of `special_vocab` is not here.
//! - Converter classes other than LlamaModel, Qwen2Model and Qwen3Model, and LlamaModel's `tekken.json` branch
//!   (Mistral's Hugging Face directories that people run have a `tokenizer.json`, which is used instead).
//!   Gemma3Model and Phi3MiniModel have vocabulary writers of their own in the converter that are not implemented:
//!   a Gemma or Phi directory needs its `tokenizer.json`, which Google's and Microsoft's directories have.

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
        other => {
            return Err(unsupported(format!(
                "the vocabulary that the converter class {other} writes is not implemented"
            )));
        }
    }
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

    // added_tokens.json maps text to id; an id inside the vocabulary gets that text, the score -1000 and the type
    // USER_DEFINED.
    //
    // The converter takes the entries in the order of the file, so if two texts name the same id the later one
    // stays. So does this: serde_json keeps the file's order here (its `preserve_order` feature).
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
    special_vocab(root, config, tokenizer_config, None, Some(size), &DEFAULT_TYPES, out)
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
/// and what its post-processor says about which special tokens are added (the merges are not loaded: `load_merges`
/// false).
///
/// `n_vocab` bounds the ids when it is given; `types` are the special-token types looked for.
fn special_vocab(
    root: &Path,
    config: &Value,
    tokenizer_config: Option<&Value>,
    tokenizer_json: Option<&Value>,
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
    if let Some(tj) = tokenizer_json {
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
}
