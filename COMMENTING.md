# Commenting standard

How tenstok's code is commented.

The people who maintain this code may never have read llama.cpp's tokenizers or Hugging Face's tokenizers library.
Someone who knows Rust should be able to understand the code from its comments: what each piece is for, why it is
shaped the way it is, and which outside code or documents it follows. The compiler checks some of these rules (see "Lints"
below). The rest is up to review.

## 1. Every file starts with a module header

Use a `//!` block at the top of each file:

```rust
//! # The GPT-2 byte-level table
//!
//! Byte-level BPE tokenisers work on bytes, not characters, so that any text can be tokenised without an
//! "unknown" token. But their vocabularies are stored as text. To make every byte printable, GPT-2 maps each of
//! the 256 byte values to one Unicode character:
//!
//! ```text
//!   bytes 0x21..=0x7E, 0xA1..=0xAC, 0xAE..=0xFF  ->  the character with the same number
//!   the other 68 bytes (controls, space, ...)     ->  U+0100, U+0101, ... in byte order
//! ```
//!
//! ## Not done here
//!
//! - Merging the bytes into tokens: `gguf` and `hf` do that.
```

The header says:

1. What the module is for, in plain English.
2. Where it sits in the flow. Use a small ASCII diagram for the larger modules.
3. What it deliberately does **not** do, so readers don't go looking for it here.

## 2. Every public item has a doc comment

Use `///` doc comments that cover:

- **Purpose**: one sentence first; `cargo doc` uses it as the summary.
- **Units and invariants**: bytes, characters or tokens; whether an offset is into the text as given or as
  normalised; whether text is UTF-8 or may end inside a character; what has already been checked.
- **`# Errors`** for every function that returns `Result`: which errors and when.
- **`# Panics`** if the function can panic, and why that can only happen through a programming error.
- **`# Examples`** where a short example makes the use clearer than prose.

Doc comments describe the tokenizers for the library's users. Where the code follows another project's
source, that goes in a plain comment (rule 3).

Private items get comments when their purpose is not obvious from their name and the module header.

## 3. Upstream citations name the source and its commit

When code follows upstream code, name it, pinned to a commit, in a plain `//` comment beside the code, so a
maintainer can open the same lines:

```rust
/// A token's kind, as a GGUF file's `tokenizer.ggml.token_type` array gives it.
// UPSTREAM llama.cpp f6d944f6d5d3 include/llama.h enum llama_token_type.
pub enum GgufTokenType { Normal, Unknown, Control, ... }
```

What a warning is about is not cited: it is a `Rule` in `src/rules.rs`, with a name and a sentence, and the
warning carries its name (`rule: Some(rules::GGUF_PRE.id)`).

The tables in `src/generated/` are not written by hand; their headers say what they are made from.

State the behaviour itself in the doc comment as well: the reader should not need the upstream source to know what
the code does. Where something is derived rather than stated upstream, say so. NOTICE.md credits what is followed.

## 4. Our own decisions are marked

When we choose between reasonable options, and no upstream source makes the choice, write it down:

```rust
// DECISION: a vocabulary without a token for some byte is loaded, with a warning, and such a byte becomes the
// unknown token. The engine refuses the file; transformers loads it, and files like this are on the Hub.
```

Give the reason and the alternative we rejected. A later maintainer can then revisit the decision knowing what was
weighed.

## 5. No `unsafe`

The crate forbids `unsafe` code (`unsafe_code = "forbid"` in `Cargo.toml`). A change that seems to need it is a
reason to talk first.

## 6. Tone

- Write in full sentences, for a reader who is new to the subject.
- Explain *why*. Don't repeat *what* the next line of code already says.
- Define a term the first time a file uses it (for example, "a *merge* is a pair of tokens that becomes one
  token").
- Keep comments true. When you change the code, change the comment in the same commit.

## 7. ASCII only

Comments, documentation and Markdown files hold ASCII characters only.

- A diagram is drawn with `-`, `|`, `+`, `>` and `v`; an arrow is `->`.
- A character the code handles is written as Rust writes it in a literal, `\u{2581}`, or by its code point, U+2581.

Why: a character that looks like an ASCII one and is not (a minus sign, a curly quote, a non-breaking space) cannot be
told from it by eye, cannot be typed or searched for by the next maintainer, and makes code hosts warn that the file
"contains ambiguous Unicode characters".

Not covered: string literals and test data, which hold what the program reads and writes, and text a licence requires
word for word.

`make check` enforces it (`ascii`): a non-ASCII byte after a comment marker on a line of source, or anywhere in a
Markdown file, fails.

## 8. Lints

`Cargo.toml` sets these, and `make check` enforces them:

| lint | level | why |
|---|---|---|
| `missing_docs` | deny | every public item is documented |
| `unsafe_code` | forbid | rule 5 |
| `clippy::missing_errors_doc` | warn | rule 2, `# Errors` |
| `clippy::missing_panics_doc` | warn | rule 2, `# Panics` |

`make check` turns warnings into errors, so in practice all of them must be clean before a commit.
