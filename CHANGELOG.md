# Changelog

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
