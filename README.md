# tenstok

Tokenizers for language models: text to token ids and back, with the tokenizer the model's own files describe. A
GGUF file carries its vocabulary in its metadata, and a Hugging Face model directory has a `tokenizer.json`; tenstok
reads either and gives the ids the model was trained with.

One of the [tenslib](https://github.com/tenslib) libraries for running language models in Rust.

- **From a GGUF file:** byte-level BPE (Llama 3, Qwen, DeepSeek, GPT-2 and the many others, each with its own way
  of cutting text into words), SentencePiece-style merging (Llama 2, Mistral), SentencePiece Unigram (XLM-RoBERTa,
  bge-m3) and WordPiece (BERT, bge).
- **From a model directory:** a `tokenizer.json` with a BPE model (its normalizers, pre-tokenizers, added tokens,
  post-processor and decoders), with what `tokenizer_config.json` and the other files beside it change. Version
  1.0 documents, which nearly every model ships, and 2.0.
- **A user's text stays text:** `encode` takes a flag that says whether `<|im_end|>` in the text is the control
  token or seven ordinary characters, so text typed by a user cannot inject control tokens.
- **Replies as they are written:** `StreamDecoder` gives the text of each new token once it can no longer change: a
  character spread over several tokens comes out whole.
- **Refused, not guessed:** a tokenizer with a part that is not implemented is refused when it is opened, with a
  message that names the part. What is read differently from the model's own library is a warning, by name
  (`tenstok::rules`).
- **Pure Rust, no `unsafe` code.**

```toml
[dependencies]
tenstok = "0.3"
```

```rust,no_run
use tenstok::{StreamDecoder, Tokenizer};

// A GGUF file, a model directory, or the tokenizer.json in one.
let tokenizer = Tokenizer::open("model.gguf".as_ref())?;
for warning in tokenizer.warnings() {
    eprintln!("warning: {warning}");
}

// With the model's own special tokens around the text (a BOS, if it adds one), and without reading the text
// for control tokens.
let ids = tokenizer.encode("Hello, world!", true, false)?;
println!("{ids:?}");
println!("{}", String::from_utf8_lossy(&tokenizer.decode(&ids, true, false)));

// A reply, one token at a time.
let mut decoder = StreamDecoder::new();
for &id in &ids {
    print!("{}", decoder.push(&tokenizer, id));
}
println!("{}", decoder.finish(&tokenizer));
# Ok::<(), tenstok::Error>(())
```

`Tokenizer` is one type over both sources: `encode`, `decode`, a token's text and id, the BOS and EOS tokens, and
the tokens that end a reply. The modules beneath it (`gguf`, `hf`, `hf_sidecars`) are public for a program that has
a file's metadata already or wants one source's details: token attributes, a `tokenizer.json` given as JSON.
`hf_vocab` reads a directory that has only a SentencePiece `tokenizer.model`.

For generation under a grammar, `Tokenizer::grammar_vocabulary` gives
[tensgrammar](https://github.com/tenslib/tensgrammar) its view of the vocabulary. Files are read with
[tensformats](https://github.com/tenslib/tensformats), whose error type this library shares: `tenstok::Error`.

## What it does not do

It does not train tokenizers. It encodes one text at a time: no pairs, batches, padding, truncation or offsets. In
a `tokenizer.json` only the BPE model is implemented (a WordPiece or Unigram vocabulary is read from a GGUF file),
and a few of the rarer normalizers and pre-tokenizers are not; such a file is refused. The RWKV and PLaMo-2
tokenizers of GGUF files are not implemented. Decoding a `tokenizer.json` gives the tokenizers library's text: the
clean-up of spaces before punctuation that transformers adds when `clean_up_tokenization_spaces` is set is not
applied, and a warning says so.

## Compatibility

A GGUF file's tokenizer gives the token ids llama.cpp gives, and a `tokenizer.json` gives those of Hugging Face's
tokenizers library as transformers runs it; the tests of the programs built on this library compare them token for
token on real models' vocabularies. Where the two disagree with each other about a file, or have no result at all
(a program that ends, a file that will not load), the module's documentation says what happens here. NOTICE.md
credits the code and data this follows.

## Alternatives

Hugging Face's [tokenizers](https://github.com/huggingface/tokenizers) is the reference implementation for
`tokenizer.json`: it is faster, trains tokenizers, and has every model type and component. Use it if your models
all come with a `tokenizer.json` and you want the whole of its API. tenstok is for a program that must also
tokenize GGUF files, in Rust, with no C++ library linked.

## Checks

`make check`: formatting, clippy, docs and tests. CI runs the same for each push and pull request. The tests build
the vocabularies they use; no model file is needed. It needs Rust 1.99 or later. The comment standard is in
[COMMENTING.md](COMMENTING.md).

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
