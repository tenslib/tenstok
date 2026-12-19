# Notices

tenstok is under the MIT licence or the Apache License 2.0, at your option (LICENSE-MIT, LICENSE-APACHE). It gives
the results of other projects' tokenizers, follows the code of some of them, and holds tables made from their data.
Their notices below go with it.

## llama.cpp

A GGUF file's tokenizer is llama.cpp's (https://github.com/ggml-org/llama.cpp), and this library tokenizes with it
as llama.cpp's code does (`src/llama-vocab.cpp`, `src/unicode.cpp`), so that a text gives the same token ids:
`src/gguf.rs`, `src/eog.rs` and `src/split/`. The table of pre-tokenizers (`src/generated/pre.rs`: the names a
file may give, the flags each sets and the patterns each cuts text with) is llama.cpp's own list, from those two
files. `src/hf_vocab.rs` writes the vocabulary keys that llama.cpp's converter writes for a SentencePiece model
and for a byte-level BPE `tokenizer.json` (`conversion/base.py`, `conversion/bert.py`, `gguf-py/gguf/vocab.py`); the
text the converter encodes to name a BPE pre-tokenizer, and its table of the resulting hashes
(`src/generated/vocab.rs`), are the converter's own (`convert_hf_to_gguf.py`). Each place cites the llama.cpp commit
and file it follows. llama.cpp's licence:

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Unicode

The tables in `src/generated/unicode.rs` (the class of each code point, the white-space set and the lowercase map)
are made from Unicode 15.1.0's character database (UnicodeData.txt and PropList.txt,
https://www.unicode.org/Public/15.1.0/ucd/), which this repository does not hold. They are the tables llama.cpp
compiles in, at the same version. Unicode's licence:

```text
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright (c) 1991-2026 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```

## tokenizers and transformers

`tokenizer.json` is the format of Hugging Face's tokenizers library (https://github.com/huggingface/tokenizers,
Apache License 2.0), and the files beside it are read as transformers reads them
(https://github.com/huggingface/transformers, Apache License 2.0). `src/hf.rs` and `src/hf_sidecars.rs` give the
results of those libraries and cite the commit and files they follow; the code is this library's own. The table
`src/generated/hf_split.rs` holds the texts of the split patterns the tokenizers library has matchers of its own
for, with its names for them, because a pattern is recognised by its exact text. The Apache License 2.0 is in
LICENSE-APACHE.

## Formats and behaviour that are followed, with no code or text taken

- The byte table of byte-level BPE (`src/bytes.rs`) is the one GPT-2 introduced (`bytes_to_unicode` in OpenAI's
  `encoder.py`), which every byte-level vocabulary is written with.
- A SentencePiece vocabulary and its normalization map (`precompiled_charsmap`) are SentencePiece's
  (https://github.com/google/sentencepiece, Apache License 2.0).
- llama.cpp runs some of its split patterns with the C++ standard library's `std::regex`. `src/split/stl.rs` gives
  what GCC's libstdc++ gives for them (its ECMAScript grammar and its match iteration), which was read to find out
  what that is.
