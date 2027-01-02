# tenstok

Turns text into tokens and back, using the tokenizer that comes with the model.

A language model doesn't read letters or words. It reads numbers, each standing for a word or a piece of one, and every model has its
own list. That list comes with the model, inside a GGUF file or as a `tokenizer.json` in a Hugging Face folder. tenstok reads either.

It's one of the [tenslib](https://github.com/tenslib) libraries, a spare time project I started to learn how language models work.
It works on its own too.

- **From GGUF files:** byte-level BPE (Llama 3, Qwen, DeepSeek, GPT-2 and many more), SentencePiece (Llama 2, Mistral), SentencePiece
  Unigram (XLM-RoBERTa, bge-m3) and WordPiece (BERT, bge).
- **From Hugging Face folders:** a `tokenizer.json` with a BPE model, along with the settings in the files beside it.
- **What people type stays as text:** `encode` lets you say whether `<|im_end|>` is a control token or just some characters. That way
  someone using your program can't slip control tokens in.
- **Works while a reply is being written:** some characters are spread over several tokens. `StreamDecoder` waits until each one is
  complete, so you never see half of one.
- **Doesn't guess:** if a tokenizer uses something tenstok can't do, it refuses to open it and says what. If it does something
  differently from the original, you get a warning (`tenstok::rules` lists them).
- **All Rust, with no `unsafe` code.**

```toml
[dependencies]
tenstok = "0.4"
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

`Tokenizer` works the same wherever the model came from. Besides encoding and decoding, it can tell you a token's text or number, the
start and end tokens, and which tokens end a reply.

If you want the details of one kind, use the modules underneath: `gguf`, `hf` and `hf_sidecars`. `hf_vocab` reads a folder that only
has a SentencePiece `tokenizer.model`.

`Tokenizer::grammar_vocabulary` gives [tensgrammar](https://github.com/tenslib/tensgrammar) what it needs to hold a model to a
grammar. Files are read by [tensformats](https://github.com/tenslib/tensformats), and `tenstok::Error` is its error type.

## What it doesn't do

- It doesn't train tokenizers.
- It does one text at a time: no pairs, batches, padding, truncation or offsets.
- From a `tokenizer.json` it only reads BPE models, and a few of the rarer normalizers and pre-tokenizers are missing. (WordPiece and
  Unigram work from a GGUF file.)
- It can't read the RWKV and PLaMo-2 tokenizers in GGUF files.
- It doesn't tidy up spaces before punctuation when `clean_up_tokenization_spaces` is set, as transformers does. You get a warning.

## Compared with others

You get the same tokens as llama.cpp from a GGUF file, and the same as Hugging Face's tokenizers library from a `tokenizer.json`.
That's checked token for token on real models' vocabularies, in the programs that use this library. Where those two disagree, or one
of them fails, the module's documentation says what happens here. [NOTICE.md](NOTICE.md) credits the code and data it follows.

If all your models come with a `tokenizer.json`, have a look at Hugging Face's
[tokenizers](https://github.com/huggingface/tokenizers). It's faster, does everything, and can train them too. tenstok is for when you
also need GGUF files, in Rust, without a C++ library.

## Working on it

`make check` runs everything: formatting, clippy, docs and tests. You need Rust 1.99 or later. How comments are written is in
[COMMENTING.md](COMMENTING.md). The tests make their own vocabularies, so you don't need a model.

## Licence

Copyright (c) 2026-2027 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
