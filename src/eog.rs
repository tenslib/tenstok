//! # End-of-generation tokens and token-attribute overrides, made when a GGUF vocabulary is loaded
//!
//! A model signals that its reply is finished by producing a special token. A runtime must know which
//! tokens mean that, or the model runs on past the end of its turn. GGUF files name some of them
//! (`tokenizer.ggml.eos_token_id`, `eot_token_id`, `eom_token_id`), but many files leave them out or get
//! the token types wrong. So a fixed list of token *texts* is also recognised when a vocabulary is
//! loaded, and the attributes of those tokens are corrected as it goes.
//!
//! The steps, in their order:
//!
//! ```text
//!   token texts + attributes + ids from keys
//!        |  [`load`]
//!        |  1. find EOT, EOM and the fill-in-the-middle (FIM) ids by text when no key gives them
//!        |  2. a CONTROL token with "unused" in its text gains UNUSED
//!        |  3. every text on the EOG list joins the set and gains CONTROL
//!        |  4. the gpt-oss channel tokens become USER_DEFINED
//!        |  5. EOS, EOT and EOM join the set
//!        |  6. two exceptions take `<|end|>` or `</s>` back out
//!        |  [`strip_attributes`]
//!        |  7. LSTRIP and RSTRIP, set by the model's name: GGUF has no key for them
//!        v
//!   the end-of-generation set, and the corrected token attributes
//! ```
//!
//! The corrected attributes matter beyond stopping: the tokenizer carves CONTROL and USER_DEFINED
//! tokens out of text before tokenising, so this runs before any text is encoded.
//!
//! The SOPRANO pre-tokenizer type also puts its EOS token in the set. Step 5 adds the EOS token for every
//! vocabulary, so that needs no code of its own here.

use std::collections::{BTreeSet, HashMap};

use super::gguf::TokenAttrs;

/// Texts that mark the end of a turn.
const EOT_TEXT: &[&str] = &[
    "<|eot_id|>",
    "<|im_end|>",
    "<|end|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "<｜end▁of▁sentence｜>",
    "<end_of_utterance>",
];

/// Texts that mark the end of a message that expects a tool result (`EOM_TEXT`).
const EOM_TEXT: &[&str] = &["<|eom_id|>"];

/// Fill-in-the-middle padding tokens (`FIM_TEXT["pad"]`).
const FIM_PAD_TEXT: &[&str] = &["<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"];
/// Fill-in-the-middle repository-name tokens (`FIM_TEXT["rep"]`).
const FIM_REP_TEXT: &[&str] = &["<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"];
/// Fill-in-the-middle file-separator tokens (`FIM_TEXT["sep"]`).
const FIM_SEP_TEXT: &[&str] = &["<|file_sep|>", "<|plamo:file_separator|>"];
/// Fill-in-the-middle prefix, suffix and middle tokens (`FIM_TEXT["pre"|"suf"|"mid"]`). These never
/// join the end-of-generation set; they are detected only because detection makes them CONTROL.
const FIM_PRE_SUF_MID_TEXT: [&[&str]; 3] = [
    &[
        "<|fim_prefix|>",
        "<fim-prefix>",
        "<fim_prefix>",
        "<｜fim▁begin｜>",
        "<PRE>",
        "▁<PRE>",
        "<|code_prefix|>",
        "<|prefix|>",
        "<|plamo:fim_prefix|>",
    ],
    &[
        "<|fim_suffix|>",
        "<fim-suffix>",
        "<fim_suffix>",
        "<｜fim▁hole｜>",
        "<SUF>",
        "▁<SUF>",
        "<|code_suffix|>",
        "<|suffix|>",
        "<|plamo:fim_suffix|>",
    ],
    &[
        "<|fim_middle|>",
        "<fim-middle>",
        "<fim_middle>",
        "<｜fim▁end｜>",
        "<MID>",
        "▁<MID>",
        "<|code_middle|>",
        "<|middle|>",
        "<|plamo:fim_middle|>",
    ],
];

/// Every text that ends generation (`EOG_TEXT`).
const EOG_TEXT: &[&str] = &[
    "<|eot_id|>",
    "<|eot|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<｜end▁of▁sentence｜>",
    "[e~[",
    "<|ifm|im_end|>",
];

/// Two more texts that end generation when the pre-tokenizer type is FLINT.
const FLINT_EOG_TEXT: &[&str] = &["<|user|>", "<|observation|>"];

/// The gpt-oss channel markers, which become USER_DEFINED so that they are matched in text and printed.
const USER_DEFINED_TEXT: &[&str] = &["<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"];

/// The special-token ids a GGUF file gives through its keys; `None` where the key is absent.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct KeyIds {
    /// `tokenizer.ggml.eos_token_id` (or the vocabulary type's default).
    pub eos: Option<u32>,
    /// `tokenizer.ggml.eot_token_id`.
    pub eot: Option<u32>,
    /// `tokenizer.ggml.eom_token_id`.
    pub eom: Option<u32>,
    /// `tokenizer.ggml.fim_pre_token_id`, `fim_suf_token_id`, `fim_mid_token_id`.
    pub fim_pre_suf_mid: [Option<u32>; 3],
    /// `tokenizer.ggml.fim_pad_token_id`.
    pub fim_pad: Option<u32>,
    /// `tokenizer.ggml.fim_rep_token_id`.
    pub fim_rep: Option<u32>,
    /// `tokenizer.ggml.fim_sep_token_id`.
    pub fim_sep: Option<u32>,
}

/// Corrects `attrs` in place and returns the end-of-generation set, in id order.
///
/// `by_text` maps each token text to its id (no two tokens share a text). `flint` says that the
/// pre-tokenizer type is FLINT, which has two more end-of-generation texts.
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-vocab.cpp llama_vocab::impl::load (the special tokens found by their
// text, and the set of end-of-generation tokens).
pub(super) fn load(
    attrs: &mut [TokenAttrs],
    by_text: &HashMap<String, u32>,
    keys: KeyIds,
    pre_type: Option<&str>,
) -> Vec<u32> {
    // Step 1. An id no key gives is the first vocabulary entry whose text is on that id's list, and
    // that entry gains CONTROL.
    //
    // DECISION: llama.cpp walks a std::unordered_map here, so when several entries match, which one it
    // picks is not defined. This picks the one with the lowest id, to be repeatable. The
    // end-of-generation set does not depend on the choice for EOT and EOM, because every text on their
    // lists is on the EOG list too.
    let detect = |given: Option<u32>, list: &[&str], attrs: &mut [TokenAttrs]| -> Option<u32> {
        if given.is_some() {
            return given;
        }
        let found = list.iter().filter_map(|text| by_text.get(*text).copied()).min()?;
        attrs[found as usize].insert(TokenAttrs::CONTROL);
        Some(found)
    };
    let eot = detect(keys.eot, EOT_TEXT, attrs);
    let eom = detect(keys.eom, EOM_TEXT, attrs);
    for (given, list) in keys.fim_pre_suf_mid.into_iter().zip(FIM_PRE_SUF_MID_TEXT) {
        detect(given, list, attrs);
    }
    let fim_pad = detect(keys.fim_pad, FIM_PAD_TEXT, attrs);
    let fim_rep = detect(keys.fim_rep, FIM_REP_TEXT, attrs);
    let fim_sep = detect(keys.fim_sep, FIM_SEP_TEXT, attrs);

    // Step 2. "A CONTROL token whose text contains 'unused' gains the UNUSED attribute." This is
    // before step 3, so a token that only becomes CONTROL there does not gain it.
    for (text, &t) in by_text {
        if attrs[t as usize].has(TokenAttrs::CONTROL) && text.contains("unused") {
            attrs[t as usize].insert(TokenAttrs::UNUSED);
        }
    }

    // Step 3. The set starts with FIM pad, rep and sep; then every entry on the EOG list joins and
    // gains CONTROL.
    let mut set: BTreeSet<u32> = [fim_pad, fim_rep, fim_sep].into_iter().flatten().collect();
    let flint_text: &[&str] = if pre_type == Some("FLINT") { FLINT_EOG_TEXT } else { &[] };
    for text in EOG_TEXT.iter().chain(flint_text) {
        if let Some(&t) = by_text.get(*text) {
            set.insert(t);
            attrs[t as usize].insert(TokenAttrs::CONTROL);
        }
    }

    // Step 4. The gpt-oss channel markers become USER_DEFINED, and lose every other attribute.
    for text in USER_DEFINED_TEXT {
        if let Some(&t) = by_text.get(*text) {
            attrs[t as usize] = TokenAttrs::USER_DEFINED;
        }
    }

    // Step 5. EOS, EOT and EOM join when missing.
    set.extend([keys.eos, eot, eom].into_iter().flatten());

    // Step 6. The two exceptions. Both look at the texts of the tokens now in the set, and both
    // replace the token's attributes outright.
    let in_set = |text: &str| by_text.get(text).copied().filter(|t| set.contains(t));
    // gpt-oss: `<|end|>` only ends a channel there, not the reply; `<|return|>` and `<|call|>` end it.
    let calls = in_set("<|call|>").is_some() || in_set("<|calls|>").is_some();
    let returns = in_set("<|return|>").is_some() || in_set("<|flush|>").is_some();
    let end = in_set("<|end|>").filter(|_| calls && returns);
    // Vocabularies where `</s>` is ordinary text (it appears inside tool-call markup).
    let normal_s = by_text.contains_key("<rfl:parameter name=\"")
        || in_set("<|tool_response>").is_some()
        || in_set("<|plamo:eos|>").is_some();
    let slash_s = in_set("</s>").filter(|_| normal_s);
    if let Some(t) = end {
        set.remove(&t);
        attrs[t as usize] = TokenAttrs::USER_DEFINED;
    }
    if let Some(t) = slash_s {
        set.remove(&t);
        attrs[t as usize] = TokenAttrs::NORMAL;
    }

    set.into_iter().collect()
}

/// The three names looked at to decide the strip attributes; each is empty when its key is
/// absent.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Names<'a> {
    /// `tokenizer.ggml.pre`.
    pub pre: &'a str,
    /// `general.architecture`.
    pub architecture: &'a str,
    /// `general.name`.
    pub name: &'a str,
}

/// Sets LSTRIP and RSTRIP on a few tokens, chosen by the model's name. It runs after [`load`]. Returns a warning to
/// pass on, if there is one.
///
/// LSTRIP on a token means that whitespace before it in a text is dropped when the token is carved
/// out; RSTRIP the same for whitespace after it.
///
/// # Errors
///
/// A message when the name says Phi-3 and one of the four tokens that case names is not in the
/// vocabulary.
pub(super) fn strip_attributes(
    attrs: &mut [TokenAttrs],
    by_text: &HashMap<String, u32>,
    names: Names,
) -> Result<Option<&'static str>, String> {
    // The first case that applies is the only one taken.
    // The name is lower-cased in its ASCII letters only (std::tolower in the "C" locale).
    let name = names.name.to_ascii_lowercase();
    let mask = |text: &str, attrs: &mut [TokenAttrs]| match by_text.get(text) {
        Some(&t) => {
            attrs[t as usize].insert(TokenAttrs::LSTRIP);
            None
        }
        None => Some("the model's name calls for a mask token with the LSTRIP attribute, and the vocabulary has none"),
    };
    if ["jina-v2-de", "jina-v2-es", "jina-v2-code", "mmbert"].iter().any(|k| names.pre.contains(k))
        || ["nomic-bert-moe", "jina-bert-v3"].iter().any(|k| names.architecture.contains(k))
    {
        Ok(mask("<mask>", attrs))
    } else if name.contains("phi-3") || name.contains("phi3") {
        // Every special token gains RSTRIP, `</s>` gains it whatever its attributes, and three tokens
        // then lose it again.
        let token = |text: &str| {
            by_text.get(text).copied().ok_or_else(|| {
                format!(
                    "general.name {:?} says Phi-3, whose vocabulary must have the token {text:?}; llama.cpp fails \
                     to load such a file",
                    names.name
                )
            })
        };
        let special = TokenAttrs::CONTROL | TokenAttrs::USER_DEFINED | TokenAttrs::UNKNOWN;
        for attr in attrs.iter_mut().filter(|attr| attr.has(special)) {
            attr.insert(TokenAttrs::RSTRIP);
        }
        attrs[token("</s>")? as usize].insert(TokenAttrs::RSTRIP);
        for text in ["<unk>", "<s>", "<|endoftext|>"] {
            attrs[token(text)? as usize].remove(TokenAttrs::RSTRIP);
        }
        Ok(None)
    } else if names.architecture == "aion" {
        // UPSTREAM llama.cpp 9835ebd03ce7 src/llama-vocab.cpp llama_vocab::impl::load (77aef257b3)
        const TURNS: [&str; 10] = [
            "<|assistant|>",
            "<|end|>",
            "<|user|>",
            "<|system|>",
            "<|tool|>",
            "<|/tool|>",
            "<|tool_call|>",
            "<|/tool_call|>",
            "<|tool_response|>",
            "<|tag|>",
        ];
        for &t in TURNS.iter().filter_map(|text| by_text.get(*text)) {
            attrs[t as usize].insert(TokenAttrs::RSTRIP);
        }
        Ok(None)
    } else if name.contains("modern-bert") {
        Ok(mask("[MASK]", attrs))
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs [`load`] on NORMAL tokens with the given texts; `control` lists the ids that are CONTROL.
    fn run_with(tokens: &[&str], control: &[usize], keys: KeyIds, flint: bool) -> (Vec<u32>, Vec<TokenAttrs>) {
        let (by_text, mut attrs) = vocab(tokens);
        for &t in control {
            attrs[t] = TokenAttrs::CONTROL;
        }
        let set = load(&mut attrs, &by_text, keys, flint.then_some("FLINT"));
        (set, attrs)
    }

    fn run(tokens: &[&str], keys: KeyIds) -> (Vec<u32>, Vec<TokenAttrs>) {
        run_with(tokens, &[], keys, false)
    }

    fn vocab(tokens: &[&str]) -> (HashMap<String, u32>, Vec<TokenAttrs>) {
        let by_text = tokens.iter().enumerate().map(|(i, t)| (t.to_string(), i as u32)).collect();
        (by_text, vec![TokenAttrs::NORMAL; tokens.len()])
    }

    #[test]
    fn qwen_stops_at_both_markers() {
        // For Qwen2 and Qwen3 both <|im_end|> and <|endoftext|> end a generation.
        let (set, attrs) = run(&["a", "<|endoftext|>", "<|im_start|>", "<|im_end|>"], KeyIds::default());
        assert_eq!(set, [1, 3]);
        // CONTROL is gained; NORMAL stays beside it.
        assert_eq!(attrs[1], TokenAttrs::NORMAL | TokenAttrs::CONTROL);
        assert_eq!(attrs[2], TokenAttrs::NORMAL, "only listed texts are corrected");
    }

    #[test]
    fn eos_from_the_key_joins_the_set() {
        let (set, _) = run(&["a", "b", "<|eot_id|>"], KeyIds { eos: Some(1), ..KeyIds::default() });
        assert_eq!(set, [1, 2]);
    }

    #[test]
    fn gpt_oss_end_is_not_a_stop() {
        let (set, attrs) =
            run(&["<|end|>", "<|return|>", "<|call|>", "<|channel|>"], KeyIds { eos: Some(1), ..KeyIds::default() });
        assert_eq!(set, [1, 2]);
        assert_eq!(attrs[0], TokenAttrs::USER_DEFINED);
        assert_eq!(attrs[3], TokenAttrs::USER_DEFINED);
    }

    #[test]
    fn slash_s_is_normal_text_beside_tool_response() {
        let (set, attrs) = run(&["</s>", "<|tool_response>"], KeyIds::default());
        assert_eq!(set, [1]);
        assert_eq!(attrs[0], TokenAttrs::NORMAL);
        // Without such a token, </s> ends generation.
        assert_eq!(run(&["</s>", "x"], KeyIds::default()).0, [0]);
    }

    #[test]
    fn unused_control_tokens_are_marked() {
        // Token 2 is NORMAL, so it is not marked. Token 3 becomes CONTROL only in the EOG step, which
        // is after the marking; no real token is like it, the text is made up to show the order.
        let tokens = ["<unused0>", "<|reserved|>", "unused", "<|eot_id|>"];
        let (_, attrs) = run_with(&tokens, &[0, 1], KeyIds::default(), false);
        assert_eq!(attrs[0], TokenAttrs::CONTROL | TokenAttrs::UNUSED);
        assert_eq!(attrs[1], TokenAttrs::CONTROL);
        assert_eq!(attrs[2], TokenAttrs::NORMAL);
        assert!(!attrs[3].has(TokenAttrs::UNUSED));
    }

    #[test]
    fn flint_has_two_more_stop_texts() {
        let tokens = ["a", "<|user|>", "<|observation|>"];
        assert!(run(&tokens, KeyIds::default()).0.is_empty());
        let (set, attrs) = run_with(&tokens, &[], KeyIds::default(), true);
        assert_eq!(set, [1, 2]);
        assert!(attrs[1].has(TokenAttrs::CONTROL));
    }

    #[test]
    fn strip_attributes_follow_the_names() {
        let tokens = ["<unk>", "<s>", "</s>", "<|endoftext|>", "<|user|>", "a", "<mask>"];
        let phi = |name: &'static str| {
            let (by_text, mut attrs) = vocab(&tokens);
            for t in [0, 1, 3, 4] {
                attrs[t] = TokenAttrs::CONTROL;
            }
            strip_attributes(&mut attrs, &by_text, Names { name, ..Names::default() }).unwrap();
            attrs.iter().map(|a| a.has(TokenAttrs::RSTRIP)).collect::<Vec<_>>()
        };
        // Phi-3: special tokens and </s> (NORMAL here) gain RSTRIP; three named tokens do not keep it.
        assert_eq!(phi("Phi-3 Mini"), [false, false, true, false, true, false, false]);
        assert_eq!(phi("my PHI3 tune"), [false, false, true, false, true, false, false]);
        assert_eq!(phi("Phi 3"), [false; 7]);

        // The Phi-3 case needs its four tokens.
        let (by_text, mut attrs) = vocab(&["<unk>", "<s>", "</s>"]);
        let error = strip_attributes(&mut attrs, &by_text, Names { name: "phi-3", ..Names::default() }).unwrap_err();
        assert!(error.contains("<|endoftext|>"), "{error}");

        // aion's turn tokens, by the architecture's exact name; those the vocabulary lacks are passed over.
        let aion = |architecture: &'static str| {
            let (by_text, mut attrs) = vocab(&["a", "<|user|>", "<|end|>", "<|endoftext|>"]);
            strip_attributes(&mut attrs, &by_text, Names { architecture, ..Names::default() }).unwrap();
            attrs.iter().map(|a| a.has(TokenAttrs::RSTRIP)).collect::<Vec<_>>()
        };
        assert_eq!(aion("aion"), [false, true, true, false]);
        assert_eq!(aion("aion2"), [false; 4]);

        // The mask cases, and that the first case that applies is the only one taken.
        let (by_text, mut attrs) = vocab(&tokens);
        let names = Names { pre: "jina-v2-de", name: "phi-3", ..Names::default() };
        assert_eq!(strip_attributes(&mut attrs, &by_text, names), Ok(None));
        assert!(attrs[6].has(TokenAttrs::LSTRIP));
        assert!(attrs.iter().all(|a| !a.has(TokenAttrs::RSTRIP)));
        let names = Names { name: "Modern-BERT base", ..Names::default() };
        assert!(strip_attributes(&mut attrs, &by_text, names).unwrap().is_some(), "no [MASK] token: a warning");
    }
}
