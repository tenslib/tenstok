//! # The files beside tokenizer.json
//!
//! `tokenizer.json` says how text becomes token ids, but not which token is "the BOS token", nor how
//! a conversation is laid out as text. In a Hugging Face model directory those facts are in small
//! files next to it, which transformers reads when it loads the tokenizer:
//!
//! ```text
//!   tokenizer_config.json --+  special tokens (bos, eos, unk, pad), the tokenizer class and its
//!                           |  add_bos_token / add_eos_token flags, and often the chat template
//!   special_tokens_map.json +  legacy: special tokens again; read only when tokenizer_config.json
//!   added_tokens.json       +  has no added_tokens_decoder                       
//!   chat_template.jinja     +  the chat template as a file; wins over the config's
//!            |
//!            v  load()
//!        Sidecars -- apply() --> HfTokenizer knows its BOS and EOS, and its post-processor is
//!            |                   rebuilt when the tokenizer class asks for that  
//!            +--> special-token strings and the template text, for a chat layer
//! ```
//!
//! The files are read as transformers' tokenizer loader reads them (4.57.6): which files there are, which wins for
//! a special token, which chat template is the default, and what `add_bos_token` and `add_eos_token` do.
//!
//! ## Not covered
//!
//! - Named chat templates other than `default` and `tool_use` (`rag`, other files of
//!   `additional_chat_templates/`): transformers picks them only when a caller names them.
//! - Adding tokens. transformers adds the tokens of `added_tokens.json` and of the config's
//!   `added_tokens_decoder` to the tokenizer. Every `tokenizer.json` seen so far already lists them in
//!   its own `added_tokens`, so this module only checks that and warns about a token that is missing.
//! - The special tokens a chat does not need: `sep_token`, `cls_token`, `mask_token` and
//!   `additional_special_tokens`.
//! - `clean_up_tokenization_spaces`, the decode-time clean-up of transformers (not of `tokenizers`).
//! - `chat_template.json`: transformers' tokenizer loader does not read it.
//! - A directory whose tokenizer_config.json names no `tokenizer_class`. AutoTokenizer then takes the class from
//!   config.json, else from the model type. This module does not see
//!   config.json, and uses the stored post-processor for such a directory.

// UPSTREAM transformers v4.57.6 src/transformers/tokenization_utils_base.py (`PreTrainedTokenizerBase.from_pretrained`
// and `_from_pretrained`: which files are read and which wins), models/auto/tokenization_auto.py (the class made for
// a `tokenizer_class` name) and the `*TokenizerFast` classes that rebuild their post-processor
// (`update_post_processor`).

use std::path::Path;

use serde_json::Value;

use super::hf::HfTokenizer;
use crate::canonical::Warning;
use crate::error::{Error, Result};
use crate::formats::hf_dir::{MAX_CONFIG_BYTES, read_json};

/// The special-token strings a chat template may refer to (`bos_token`, `eos_token`, `unk_token`, `pad_token`), as
/// the sidecar files give them.
#[derive(Debug, Clone, Default)]
pub struct SpecialTokens {
    /// `bos_token`.
    pub bos: Option<String>,
    /// `eos_token`.
    pub eos: Option<String>,
    /// `unk_token`.
    pub unk: Option<String>,
    /// `pad_token`.
    pub pad: Option<String>,
}

/// What the sidecar files of one directory say.
#[derive(Debug, Clone, Default)]
pub struct Sidecars {
    /// The special-token strings, from whichever file wins for each.
    pub special: SpecialTokens,
    /// The default chat template, if the directory has one.
    pub chat_template: Option<String>,
    /// The template named `tool_use`, if the directory has one: transformers chooses it when a request has tools,
    /// and the default otherwise.
    pub tool_use_template: Option<String>,
    /// `tokenizer_class` of tokenizer_config.json.
    pub tokenizer_class: Option<String>,
    /// `add_bos_token` of tokenizer_config.json, when given as a bool.
    pub add_bos_token: Option<bool>,
    /// `add_eos_token` of tokenizer_config.json, when given as a bool.
    pub add_eos_token: Option<bool>,
    /// Tokens that `added_tokens.json` or `added_tokens_decoder` list, as (text, id).
    added_tokens: Vec<(String, u64)>,
    /// Things the user should know about; [`Sidecars::apply`] adds to them.
    pub warnings: Vec<Warning>,
}

/// The tokenizer classes whose constructor takes `add_bos_token` and `add_eos_token` and rebuilds the
/// post-processor from them, each with its defaults for the two flags.
///
/// In transformers 4.57.6 five fast classes take the two arguments and rebuild the post-processor from them. Each
/// is listed with its defaults for `add_bos_token` and `add_eos_token`.
const REBUILDING_CLASSES: &[(&str, bool, bool)] = &[
    ("LlamaTokenizerFast", true, false),
    ("CodeLlamaTokenizerFast", true, false),
    ("GemmaTokenizerFast", true, false),
    ("CohereTokenizerFast", true, false),
    ("GPTNeoXTokenizerFast", false, false),
];

/// The `add_bos_token` and `add_eos_token` defaults of the class transformers makes for the
/// `tokenizer_class` name of tokenizer_config.json, or `None` when that class leaves the stored
/// post-processor alone.
///
/// What counts is the class transformers makes, not the name in the file: with `use_fast` (its default) a name
/// that does not end in `Fast` is tried with `Fast` added first, so `LlamaTokenizer` gives LlamaTokenizerFast.
///
/// Every directory this module serves has a tokenizer.json, so the fast class always exists and transformers'
/// fallback to the name as given does not arise.
pub(crate) fn rebuild_defaults(tokenizer_class: &str) -> Option<(bool, bool)> {
    let fast =
        if tokenizer_class.ends_with("Fast") { tokenizer_class.to_string() } else { format!("{tokenizer_class}Fast") };
    REBUILDING_CLASSES.iter().find(|(name, ..)| *name == fast).map(|&(_, bos, eos)| (bos, eos))
}

/// Reads the sidecar files of the directory `root`. Every one of them is optional.
///
/// # Errors
///
/// - [`Error::Io`], [`Error::Json`] or [`Error::Unsupported`] (over the size limit) for a file that is
///   present but cannot be read.
/// - [`Error::Malformed`] when a file is not a JSON object, or a special token is neither a string,
///   an object with a string `content`, nor null.
pub fn load(root: &Path) -> Result<Sidecars> {
    let mut out = Sidecars::default();
    let object = |name: &str| -> Result<Option<(std::path::PathBuf, serde_json::Map<String, Value>)>> {
        let path = root.join(name);
        if !path.is_file() {
            return Ok(None);
        }
        match read_json(&path, MAX_CONFIG_BYTES)? {
            Value::Object(map) => Ok(Some((path, map))),
            _ => Err(malformed(&path, "the file is not a JSON object".into())),
        }
    };

    let config = object("tokenizer_config.json")?;
    let mut legacy_files = true;
    let (mut config_template, mut config_tool_use) = (None, None);
    if let Some((path, config)) = &config {
        for (key, slot) in special_slots(&mut out.special) {
            if let Some(value) = config.get(key) {
                *slot = token_text(value, key, path)?;
            }
        }
        out.tokenizer_class = config.get("tokenizer_class").and_then(Value::as_str).map(str::to_string);
        out.add_bos_token = config.get("add_bos_token").and_then(Value::as_bool);
        out.add_eos_token = config.get("add_eos_token").and_then(Value::as_bool);
        // transformers takes the spaces out before punctuation and in contractions when it decodes, if the
        // directory asks for it; the tokenizers library, whose decoding this is, does not.
        if config.get("clean_up_tokenization_spaces").and_then(Value::as_bool) == Some(true) {
            out.warnings.push(Warning {
                rule: Some(crate::rules::HF_CLEAN_UP_SPACES.id),
                message: "tokenizer_config.json sets clean_up_tokenization_spaces, which transformers applies when \
                          it decodes; decoded text here keeps the spaces before punctuation, as the tokenizers \
                          library's decoding does"
                    .into(),
            });
        }
        // When tokenizer_config.json has added_tokens_decoder, transformers does not read the older files
        // special_tokens_map.json and added_tokens.json.
        if let Some(decoder) = config.get("added_tokens_decoder") {
            legacy_files = false;
            let decoder =
                decoder.as_object().ok_or_else(|| malformed(path, "added_tokens_decoder is not an object".into()))?;
            for (id, token) in decoder {
                // Each key is an id written in decimal, and each value an added token's object.
                let id: u64 =
                    id.parse().map_err(|_| malformed(path, format!("added_tokens_decoder key {id:?} is not an id")))?;
                if let Some(text) = token_text(token, "added_tokens_decoder", path)? {
                    out.added_tokens.push((text, id));
                }
            }
        }
        (config_template, config_tool_use) =
            config_chat_template(config.get("chat_template"), path, &mut out.warnings)?;
    }

    if legacy_files {
        // special_tokens_map.json overrides tokenizer_config.json for each key it has. (transformers' exception, a
        // keyword argument to from_pretrained, cannot happen here.)
        if let Some((path, map)) = object("special_tokens_map.json")? {
            for (key, slot) in special_slots(&mut out.special) {
                if let Some(value) = map.get(key) {
                    *slot = token_text(value, key, &path)?;
                }
            }
        }
        // added_tokens.json then adds tokens. The file maps token text to id.
        if let Some((path, map)) = object("added_tokens.json")? {
            for (text, id) in map {
                let id =
                    id.as_u64().ok_or_else(|| malformed(&path, format!("the id of {text:?} is not an integer")))?;
                out.added_tokens.push((text, id));
            }
        }
    }

    // transformers 4.57.6 loads chat_template.jinja as the default template and each
    // additional_chat_templates/<name>.jinja under its name; these files win over the chat_template of
    // tokenizer_config.json.
    let template_file = root.join("chat_template.jinja");
    let tool_use_file = root.join("additional_chat_templates").join("tool_use.jinja");
    if template_file.is_file() || has_additional_templates(root) {
        // The files are the templates there are: the config's named ones are replaced with its default.
        out.tool_use_template = if tool_use_file.is_file() { Some(read_text(&tool_use_file)?) } else { None };
    } else {
        out.tool_use_template = config_tool_use;
    }
    out.chat_template = if template_file.is_file() {
        Some(read_text(&template_file)?)
    } else if has_additional_templates(root) {
        // When additional_chat_templates/<name>.jinja exists, chat_template.jinja does not, and tokenizer_config.json
        // has a chat_template, the files replace it and there is no default: with no name passed, transformers'
        // apply_chat_template raises. The caller then has to be given a template.
        out.warnings.push(Warning {
            rule: Some(crate::rules::HF_DEFAULT_CHAT_TEMPLATE.id),
            message: "additional_chat_templates/ has templates but there is no chat_template.jinja, so the \
                      directory has no default chat template"
                .into(),
        });
        None
    } else {
        config_template
    };
    Ok(out)
}

impl Sidecars {
    /// Tells the tokenizer what the sidecar files decide: which tokens are BOS and EOS, and (for the
    /// Llama tokenizer classes) what the post-processor adds.
    ///
    /// The end-of-generation set becomes the EOS token alone; the session widens it from
    /// generation_config.json, which is where transformers takes its stop tokens from.
    ///
    /// Problems are added to [`Sidecars::warnings`]; none is an error, because a chat can run without
    /// BOS and EOS when the template does not use them.
    pub fn apply(&mut self, tokenizer: &mut HfTokenizer) {
        let mut id_of = |name: &str, text: &Option<String>| -> Option<u32> {
            let text = text.as_deref()?;
            let id = tokenizer.token_id(text);
            if id.is_none() {
                self.warnings.push(Warning {
                    rule: Some(crate::rules::HF_TOKENS_IN_VOCABULARY.id),
                    message: format!("the {name} {text:?} is not a token of tokenizer.json; it is ignored"),
                });
            }
            id
        };
        let bos = id_of("bos_token", &self.special.bos);
        let eos = id_of("eos_token", &self.special.eos);
        tokenizer.set_bos_eos(bos, eos);
        tokenizer.set_end_of_generation(eos.into_iter().collect());

        // For a class that takes the two flags, they win over the stored post-processor; the other classes use
        // the stored one.
        if let Some((bos_default, eos_default)) = self.tokenizer_class.as_deref().and_then(rebuild_defaults) {
            let add_bos = self.add_bos_token.unwrap_or(bos_default);
            let add_eos = self.add_eos_token.unwrap_or(eos_default);
            // In transformers a flag that is true while its token is unset raises an error.
            //
            // DECISION: transformers cannot load such a tokenizer at all. A chat prompt is encoded
            // without the post-processor, so this warns and adds nothing instead of refusing
            // a directory that can otherwise be used.
            for (flag, name, id) in [(add_bos, "bos", bos), (add_eos, "eos", eos)] {
                if flag && id.is_none() {
                    self.warnings.push(Warning {
                        rule: Some(crate::rules::HF_BOS_EOS_NAMED.id),
                        message: format!(
                            "add_{name}_token is true but the directory names no usable {name}_token; \
                             transformers refuses this; no token is added here"
                        ),
                    });
                }
            }
            tokenizer.rebuild_template(add_bos, add_eos);
        }

        // See "Not covered": tokens are not added, only checked.
        let missing: Vec<&str> = self
            .added_tokens
            .iter()
            .filter(|(text, id)| tokenizer.token_id(text).map(u64::from) != Some(*id))
            .map(|(text, _)| text.as_str())
            .collect();
        if !missing.is_empty() {
            self.warnings.push(Warning {
                rule: Some(crate::rules::HF_TOKENS_IN_VOCABULARY.id),
                message: format!(
                    "{} added token(s) of tokenizer_config.json or added_tokens.json are not in tokenizer.json \
                     with the same id, and are not added (first: {:?})",
                    missing.len(),
                    missing[0]
                ),
            });
        }
    }
}

/// The special-token keys this module reads, each with the field it fills.
fn special_slots(special: &mut SpecialTokens) -> [(&'static str, &mut Option<String>); 4] {
    [
        ("bos_token", &mut special.bos),
        ("eos_token", &mut special.eos),
        ("unk_token", &mut special.unk),
        ("pad_token", &mut special.pad),
    ]
}

/// The text of a special token: "string or AddedToken object or null" (TokenizerConfigJson).
fn token_text(value: &Value, key: &str, path: &Path) -> Result<Option<String>> {
    match value {
        Value::Null => Ok(None),
        Value::String(text) => Ok(Some(text.clone())),
        Value::Object(token) => match token.get("content") {
            Some(Value::String(text)) => Ok(Some(text.clone())),
            _ => Err(malformed(path, format!("{key} is an object without a string \"content\""))),
        },
        _ => Err(malformed(path, format!("{key} is neither a string, an object nor null"))),
    }
}

/// The default template out of tokenizer_config.json's `chat_template`, and the one named `tool_use`.
///
/// The value is a string, or a list of `{name, template}`, which transformers keys by name: without tools the
/// entry called `default` is used; with tools, `tool_use` where there is one.
fn config_chat_template(
    value: Option<&Value>,
    path: &Path,
    warnings: &mut Vec<Warning>,
) -> Result<(Option<String>, Option<String>)> {
    match value {
        None | Some(Value::Null) => Ok((None, None)),
        Some(Value::String(template)) => Ok((Some(template.clone()), None)),
        Some(Value::Array(entries)) => {
            let (mut default, mut tool_use) = (None, None);
            for entry in entries {
                let field = |name: &str| entry.get(name).and_then(Value::as_str);
                let (Some(name), Some(template)) = (field("name"), field("template")) else {
                    return Err(malformed(path, "a chat_template entry lacks a string name or template".into()));
                };
                // A dict built from the list keeps the last entry of a repeated name.
                if name == "default" {
                    default = Some(template.to_string());
                }
                if name == "tool_use" {
                    tool_use = Some(template.to_string());
                }
            }
            if default.is_none() {
                warnings.push(Warning {
                    rule: Some(crate::rules::HF_DEFAULT_CHAT_TEMPLATE.id),
                    message: "chat_template lists named templates but none is called \"default\"".into(),
                });
            }
            Ok((default, tool_use))
        }
        Some(_) => Err(malformed(path, "chat_template is neither a string nor a list".into())),
    }
}

/// True if `additional_chat_templates/` holds at least one `.jinja` file.
fn has_additional_templates(root: &Path) -> bool {
    std::fs::read_dir(root.join("additional_chat_templates"))
        .is_ok_and(|entries| entries.flatten().any(|entry| entry.path().extension().is_some_and(|ext| ext == "jinja")))
}

/// Reads a UTF-8 text file no larger than a config file may be.
fn read_text(path: &Path) -> Result<String> {
    let bytes = crate::read_at_most(path, MAX_CONFIG_BYTES)?.ok_or_else(|| Error::Unsupported {
        path: path.to_path_buf(),
        detail: format!("the file is over the {MAX_CONFIG_BYTES}-byte limit for a chat template"),
    })?;
    String::from_utf8(bytes).map_err(|_| malformed(path, "the chat template is not UTF-8 text".into()))
}

fn malformed(path: &Path, detail: String) -> Error {
    Error::Malformed { path: path.to_path_buf(), format: "tokenizer sidecar", detail }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::tests::byte_level_doc;

    /// A fresh directory holding the given (name, contents) files.
    fn dir(name: &str, files: &[(&str, &str)]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("tenstok-sidecars-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for (file, contents) in files {
            let path = dir.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, contents).unwrap();
        }
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn an_empty_directory_gives_nothing() {
        let sidecars = load(&dir("empty", &[])).unwrap();
        assert!(sidecars.special.bos.is_none() && sidecars.chat_template.is_none());
        assert!(sidecars.warnings.is_empty());
    }

    #[test]
    fn config_gives_tokens_as_strings_objects_or_null() {
        let root = dir(
            "config",
            &[(
                "tokenizer_config.json",
                r#"{"bos_token": null, "eos_token": {"content": "<|end|>", "special": true},
                    "pad_token": "<pad>", "chat_template": "T", "tokenizer_class": "Qwen2Tokenizer",
                    "add_bos_token": false}"#,
            )],
        );
        let sidecars = load(&root).unwrap();
        assert_eq!(sidecars.special.bos, None);
        assert_eq!(sidecars.special.eos.as_deref(), Some("<|end|>"));
        assert_eq!(sidecars.special.pad.as_deref(), Some("<pad>"));
        assert_eq!(sidecars.chat_template.as_deref(), Some("T"));
        assert_eq!(sidecars.add_bos_token, Some(false));
    }

    #[test]
    fn the_legacy_map_overrides_unless_added_tokens_decoder_is_present() {
        // Both halves of which file wins.
        let map = ("special_tokens_map.json", r#"{"eos_token": "<map>"}"#);
        let without =
            dir("legacy", &[("tokenizer_config.json", r#"{"eos_token": "<config>", "unk_token": "<u>"}"#), map]);
        let sidecars = load(&without).unwrap();
        assert_eq!(sidecars.special.eos.as_deref(), Some("<map>"));
        assert_eq!(sidecars.special.unk.as_deref(), Some("<u>"), "a key the map lacks keeps the config's value");

        let with = dir(
            "modern",
            &[("tokenizer_config.json", r#"{"eos_token": "<config>", "added_tokens_decoder": {}}"#), map],
        );
        assert_eq!(load(&with).unwrap().special.eos.as_deref(), Some("<config>"));
    }

    #[test]
    fn template_files_win_over_the_config() {
        // Which chat template.
        let config = (
            "tokenizer_config.json",
            r#"{"chat_template": [{"name": "default", "template": "C"},
                                                                     {"name": "tool_use", "template": "X"}]}"#,
        );
        let from_config = load(&dir("tpl-config", &[config])).unwrap();
        assert_eq!(from_config.chat_template.as_deref(), Some("C"));
        // The template for requests with tools is the one named tool_use.
        assert_eq!(from_config.tool_use_template.as_deref(), Some("X"));
        let both = dir("tpl-file", &[config, ("chat_template.jinja", "F")]);
        let from_files = load(&both).unwrap();
        // The files replace the config's templates, its tool_use with them.
        assert_eq!((from_files.chat_template.as_deref(), from_files.tool_use_template.as_deref()), (Some("F"), None));
        let with_tool_file = dir(
            "tpl-tool-file",
            &[config, ("chat_template.jinja", "F"), ("additional_chat_templates/tool_use.jinja", "T")],
        );
        assert_eq!(load(&with_tool_file).unwrap().tool_use_template.as_deref(), Some("T"));
        let named_only = dir("tpl-named", &[config, ("additional_chat_templates/rag.jinja", "R")]);
        let sidecars = load(&named_only).unwrap();
        assert_eq!(sidecars.chat_template, None);
        assert_eq!(sidecars.warnings[0].rule, Some(crate::rules::HF_DEFAULT_CHAT_TEMPLATE.id));
    }

    #[test]
    fn apply_sets_bos_eos_and_rebuilds_for_llama_classes() {
        let mut tokenizer = HfTokenizer::from_json(&byte_level_doc(), Path::new("test/tokenizer.json")).unwrap();
        // The stored post-processor puts <|end|> (260) in front.
        assert_eq!(tokenizer.encode("h", true, true).unwrap(), [260, u32::from(b'h')]);

        // A class without the argument keeps the stored post-processor, whatever the flags.
        let mut sidecars = Sidecars {
            special: SpecialTokens { bos: Some("<tool>".into()), eos: Some("<|end|>".into()), ..Default::default() },
            tokenizer_class: Some("PreTrainedTokenizerFast".into()),
            add_eos_token: Some(true),
            ..Default::default()
        };
        sidecars.apply(&mut tokenizer);
        assert_eq!((tokenizer.bos(), tokenizer.eos()), (Some(261), Some(260)));
        assert_eq!(tokenizer.end_of_generation(), [260]);
        assert_eq!(tokenizer.encode("h", true, true).unwrap(), [260, u32::from(b'h')]);

        // LlamaTokenizerFast: BOS by default, EOS because the flag says so.
        sidecars.tokenizer_class = Some("LlamaTokenizerFast".into());
        sidecars.apply(&mut tokenizer);
        assert_eq!(tokenizer.encode("h", true, true).unwrap(), [261, u32::from(b'h'), 260]);
        assert!(sidecars.warnings.is_empty());
    }

    #[test]
    fn apply_warns_about_unknown_tokens() {
        let mut tokenizer = HfTokenizer::from_json(&byte_level_doc(), Path::new("test/tokenizer.json")).unwrap();
        let root = dir(
            "unknown",
            &[
                ("tokenizer_config.json", r#"{"bos_token": "<nope>"}"#),
                ("added_tokens.json", r#"{"<|end|>": 260, "<extra>": 999}"#),
            ],
        );
        let mut sidecars = load(&root).unwrap();
        sidecars.apply(&mut tokenizer);
        assert_eq!(tokenizer.bos(), None);
        assert_eq!(sidecars.warnings.len(), 2);
        assert!(sidecars.warnings[1].message.contains("<extra>"));
    }

    #[test]
    fn malformed_values_are_errors() {
        let root = dir("bad", &[("tokenizer_config.json", r#"{"bos_token": 7}"#)]);
        assert!(matches!(load(&root), Err(Error::Malformed { .. })));
        let root = dir("bad-array", &[("tokenizer_config.json", "[]")]);
        assert!(matches!(load(&root), Err(Error::Malformed { .. })));
    }
}
