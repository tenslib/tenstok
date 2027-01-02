# Changelog

## 0.4.2

- **Text after an emoji no longer comes out wrong.** Where a character was several tokens (many emoji, some letters of scripts other than
  the Latin one), `StreamDecoder` could start again inside it: it gave out nothing more until the end of the reply, and then the rest with
  two or four bytes repeated ("shorterrter"). GGUF vocabularies, in every version so far. A reply put together from the decoder's
  pieces had the same fault, shown as it was written or not.

## 0.4.1

- **Words are cut by the letters, marks and digits of every script**, for GGUF vocabularies whose patterns ask for them. Outside ASCII,
  upper and lower case were not told apart as the patterns mean, so a word with an accented capital could be cut
  differently from how the model was trained. Mistral's vocabularies (`tekken`), gpt-oss's (`gpt-4o`), Kimi K2's (whose words are now also cut at
  capitals) and about twenty others give the tokens that llama.cpp gives from December 2026.
- The patterns run on the text itself, by a regex engine with this library's own Unicode classes (`src/split/pattern.rs`); the
  imitation of C++'s `std::regex` is gone. `pre::custom_splitter` gives llama.cpp's new names of its functions.
- A run of many thousand digits no longer takes seconds or minutes with the vocabularies that group digits from the right.
- New: the `bilge` vocabulary; the turn tokens of `aion` models drop the white space after them; a Unigram vocabulary with a token for
  every byte writes unknown text in bytes.

## 0.4.0

- Built on tensformats 0.4.0 (was 0.3.5): breaking, since tenstok re-exports tensformats' rule types
  (`tenstok::rules::{OnFail, Rule}`). Nothing else in tenstok changed.

## 0.3.5

- `hf_vocab::bpe_keys`: the GGUF tokenizer keys of a Hugging Face directory's byte-level BPE tokenizer
  (`tokenizer.json`, or `vocab.json` with `merges.txt`): the tokens and their types (with the tokens transformers adds
  on loading), padding tokens up to the vocabulary size, the pre-tokenizer recognised by the ids its check text gives,
  the merges and the special tokens. For Qwen, Llama 3, SmolLM3, LFM2, DeepSeek-V2 and the other models of that kind.
- `hf_vocab::llama_hf_keys`, for a Llama 2 style `tokenizer.json` without `tokenizer.model`, and
  `hf_vocab::gemma4_keys`, for Gemma 4 (its chat-control tokens visible, the tokens its configuration names special).
- The SentencePiece writer reads `tokenizer.json` beside `tokenizer.model` for the special tokens and the start and
  end settings, and writes Gemma 3's and Phi-3's vocabularies as their converters do.
- Built on tensformats 0.3.5.

## 0.3.4

- Built on tensformats 0.3.4 (was 0.3.3), with tensmem 0.11.2 and tensmath-cuda 0.2.8 under it. No change to this
  crate's API.

## 0.3.3

- Built on tensformats 0.3.3 and tensgrammar 0.2.5 (was 0.3.0 and 0.2.1). No change to this crate's API or its
  tokenization.

## 0.3.2

- Uppercase and lowercase letters are told apart in the pre-tokenizer patterns that name them (`\p{Lu}`, `\p{Ll}`),
  outside ASCII too; this changes the splitting of the flint, youtu, tiny_aya and cohere2moe pre-tokenizers.
- The `qwen4` pre-tokenizer.
- A tokenizer.json's added tokens get the ids the tokenizers engine gives them (ordered by their written ids, from
  the vocabulary's size upward), with a warning (`hf-added-token-ids`) where a written id differs.
- Added tokens are found through a byte trie: the leftmost and longest, as before, in time bounded by the longest
  token's text. A tokenizer with thousands of added tokens sharing a first byte made each such byte of the input try
  them all (100 KB of `<` against 5,000: 1.7 s; now milliseconds).
- `HfTokenizer::normalize_str`, `set_bos_eos`, `rebuild_template` and the two `decode_keeping` are hidden from the
  documentation: they serve the other tens libraries and are not part of the interface.
- The README example's test removes the directories it writes.
- The documentation describes the library in its own terms.

## 0.3.0

The first public release.

- `Tokenizer`: one type over both sources, opened from a GGUF file, a model directory or a `tokenizer.json`
  (`Tokenizer::open`): `encode`, `decode`, a token's text and id, BOS and EOS, the tokens that end a reply, and a
  grammar's view of the vocabulary.
- `StreamDecoder`: a reply's text as its tokens arrive.
- `gguf`: the tokenizers of GGUF files (BPE with every pre-tokenizer llama.cpp has, SentencePiece-style, Unigram,
  WordPiece), giving llama.cpp's token ids.
- `hf` and `hf_sidecars`: `tokenizer.json` (BPE models, versions 1.0 and 2.0) with `tokenizer_config.json` and the
  other files beside it, giving the tokenizers library's token ids.
- `hf_vocab`: a directory with only a SentencePiece `tokenizer.model`.
- `pre`: what each pre-tokenizer name of a GGUF file means; `split`: text cut into words as each cuts it.
- `rules`: what each kind of warning is about, by name.
