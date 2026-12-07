//! # What a tokenizer's files are expected to hold, where falling short is only a warning
//!
//! A tokenizer is read from files other tools wrote: a GGUF file's `tokenizer.ggml.*` keys, or a Hugging Face
//! directory's `tokenizer.json` and the files beside it. Some shortfalls stop the load (an error says which). The
//! ones here do not: the tokenizer is built, and a [`Warning`](crate::canonical::Warning) carries the rule's id
//! so that a program can tell the kinds apart. Each is a [`Rule`], the type tensformats states its formats' rules
//! with.

pub use tensformats::rules::{OnFail, Rule};

macro_rules! rules {
    ($($(#[$doc:meta])* $name:ident = $id:literal, $text:literal;)*) => {
        $(
            $(#[$doc])*
            pub static $name: Rule = Rule { id: $id, text: $text, on_fail: OnFail::Warn };
        )*

        /// Every rule a tokenizer warns under.
        pub static ALL: &[&Rule] = &[$(&$name),*];
    };
}

rules! {
    /// GGUF: the pre-tokenizer. Without the key, text is cut with the default patterns, which may not be the
    /// model's, and a warning says so. (The warning that `add_bos_token` is taken as true for the
    /// GEMMA4 pre type carries this name too.)
    GGUF_PRE = "gguf-pre-tokenizer",
        "tokenizer.ggml.pre names the pre-tokenizer the model was trained with";
    /// GGUF: the ids of the special tokens.
    GGUF_SPECIAL_TOKEN_IDS = "gguf-special-token-ids",
        "the ids of the special tokens lie inside the vocabulary, and a token that is to be added to every text has \
         an id";
    /// GGUF: the attributes some tokens are given by the model's name.
    GGUF_TOKEN_ATTRIBUTES = "gguf-token-attributes",
        "the tokens a model's family strips space around are in its vocabulary";
    /// GGUF: the end-of-sequence token. A file converted from a directory that names the wrong token ends replies
    /// at an ordinary word.
    GGUF_EOS_IS_CONTROL = "gguf-eos-is-control",
        "the end-of-sequence token is a control token, not a token of ordinary text";
    /// A model directory: the tokens its other files name.
    HF_TOKENS_IN_VOCABULARY = "hf-tokens-in-vocabulary",
        "the special and added tokens that tokenizer_config.json and added_tokens.json name are tokens of \
         tokenizer.json, with the same ids";
    /// A model directory: its chat templates.
    HF_DEFAULT_CHAT_TEMPLATE = "hf-default-chat-template",
        "a directory with chat templates has one that is the default";
    /// A model directory: BOS and EOS.
    HF_BOS_EOS_NAMED = "hf-bos-eos-named",
        "add_bos_token and add_eos_token come with a bos_token and an eos_token that can be used";
    /// tokenizer.json: a byte-level vocabulary.
    HF_BYTE_VOCABULARY = "hf-byte-vocabulary",
        "a byte-level vocabulary has a token for each of the 256 bytes";
    /// tokenizer.json: Split patterns.
    HF_SPLIT_PATTERN = "hf-split-pattern",
        "a Split pre-tokenizer's pattern is one the tokenizers engine has a grammar for";
    /// A model directory: the clean-up of spaces that transformers adds to decoding, which is not applied.
    HF_CLEAN_UP_SPACES = "hf-clean-up-spaces",
        "tokenizer_config.json asks for no clean-up of spaces when decoding (it is not applied)";
    /// tokenizer.json: the ids of the added tokens, which are given by the tokens' contents and order, not read.
    HF_ADDED_TOKEN_IDS = "hf-added-token-ids",
        "each added token's written id is the one it gets: its id in the vocabulary, or the next after the vocabulary \
         in the order of the written ids";
    /// tokenizer.json: truncation, which is not applied.
    HF_TRUNCATION = "hf-truncation",
        "tokenizer.json asks for no truncation (it is not applied when encoding)";
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique() {
        let mut seen = std::collections::HashSet::new();
        for rule in ALL {
            assert!(seen.insert(rule.id), "{} is there twice", rule.id);
            assert!(rule.id.starts_with("gguf-") || rule.id.starts_with("hf-"), "{}", rule.id);
            assert!(tensformats::rules::by_id(rule.id).is_none(), "{} is a name of tensformats'", rule.id);
        }
    }
}
