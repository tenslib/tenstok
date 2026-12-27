//! # The hand-written word splitters
//!
//! A few split patterns, those of the most used models, are not run through a regex engine: a function here gives the same
//! words faster. A test in the parent module holds each against its pattern.
//!
//! | function | patterns |
//! |---|---|
//! | [`split_llama3_qwen2`] | the Llama 3 pattern below and its relatives ([`Llama3Qwen2`]) |
//! | [`split_gpt2`] | the GPT-2 pattern below |
//! | [`split_newlines`] | `[^\n]+\|\n+` |
//!
//! The Llama 3 pattern (Qwen2 differs only in taking digits one at a time):
//!
//! ```text
//!   (?i:'s|'t|'re|'ve|'m|'ll|'d)        English contractions
//!   | [^\r\n\p{L}\p{N}]?\p{L}+          a word, with one leading non-letter (usually a space)
//!   | \p{N}{1,3}                        digits, in groups of up to 3 (Qwen: \p{N}, one at a time)
//!   | ?[^\s\p{L}\p{N}]+[\r\n]*          punctuation, with one optional leading space
//!   | \s*[\r\n]+                        line breaks with the spaces before them
//!   | \s+(?!\S)                         spaces not followed by a non-space ...
//!   | \s+                               ... and any other spaces
//! ```
//!
//! The GPT-2 pattern:
//!
//! ```text
//!   's|'t|'re|'ve|'m|'ll|'d             English contractions, lower case only
//!   | ?\p{L}+                           a word, with one optional leading space
//!   | ?\p{N}+                           a number, the same
//!   | ?[^\s\p{L}\p{N}]+                 anything else that is not a space, the same
//!   |\s+(?!\S)                          spaces not followed by a non-space
//! ```
//!
//! Each function walks the text character by character, with the character classes of the parent module (Unicode
//! 15.1.0, see its header).

use super::{Flags, flags, lower};

/// A text being cut into words: the positions are characters (code points), not bytes.
struct Scan<'a> {
    text: &'a str,
    chars: Vec<char>,
    /// The byte offset of each character, and of the end of the text.
    offsets: Vec<usize>,
    /// The words cut so far.
    words: Vec<&'a str>,
    /// Where the next word starts.
    prev: usize,
}

impl<'a> Scan<'a> {
    fn new(text: &'a str) -> Self {
        let chars: Vec<char> = text.chars().collect();
        let mut offsets: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        offsets.push(text.len());
        Self { text, chars, offsets, words: Vec::new(), prev: 0 }
    }

    /// The number of characters.
    fn len(&self) -> usize {
        self.chars.len()
    }

    /// The classes of the character at `i`; no class at all past the end.
    fn flag(&self, i: usize) -> Flags {
        self.chars.get(i).map_or_else(Flags::default, |&c| flags(c))
    }

    /// The character at `i`, if there is one.
    fn at(&self, i: usize) -> Option<char> {
        self.chars.get(i).copied()
    }

    /// Whether the character at `i` is a carriage return or a line feed.
    fn is_newline(&self, i: usize) -> bool {
        matches!(self.at(i), Some('\r' | '\n'))
    }

    /// Ends a word before position `end`. An empty word is not recorded.
    fn add(&mut self, end: usize) {
        if end > self.prev {
            self.words.push(&self.text[self.offsets[self.prev]..self.offsets[end]]);
        }
        self.prev = end;
    }
}

/// What tells the Llama 3 pattern and its relatives apart.
#[derive(Debug, Clone, Copy)]
pub(super) struct Llama3Qwen2 {
    /// Whether an English contraction (`'s`, `'LL`) is a word of its own.
    contractions: bool,
    /// How many digits one word may hold.
    max_digits: usize,
    /// Whether a combining mark counts as a letter.
    marks: bool,
    /// Whether a mark, U+200C and U+200D continue a run of letters without being letters for the punctuation
    /// alternative.
    joiners: bool,
}

impl Llama3Qwen2 {
    pub(super) const LLAMA3: Self = Self { contractions: true, max_digits: 3, marks: false, joiners: false };
    pub(super) const LLAMA3_NC: Self = Self { contractions: false, ..Self::LLAMA3 };
    pub(super) const QWEN2: Self = Self { max_digits: 1, ..Self::LLAMA3 };
    pub(super) const QWEN35: Self = Self { marks: true, ..Self::QWEN2 };
    pub(super) const K2_HORIZON: Self = Self { joiners: true, ..Self::LLAMA3 };
}

/// Splits `text` into words by the Llama 3 pattern or a relative of it.
///
/// The words are slices of `text`, in order, and together they are all of it.
pub(super) fn split_llama3_qwen2(text: &str, kind: Llama3Qwen2) -> Vec<&str> {
    // UPSTREAM llama.cpp 9835ebd03ce7 src/unicode.cpp unicode_split_llama3, _llama3_nc, _qwen2, _qwen35 and _k2_horizon: the
    // steps below are theirs, in the same order.
    let Llama3Qwen2 { contractions, max_digits, marks, joiners } = kind;
    let mut scan = Scan::new(text);
    let n = scan.len();
    // What counts as a letter for this function.
    let letter = |f: Flags| f.letter || (marks && f.mark);
    // What a run of letters is made of. A position past the end is in no run.
    let in_run = |scan: &Scan, i: usize| {
        let f = scan.flag(i);
        letter(f) || (joiners && (f.mark || matches!(scan.at(i), Some('\u{200C}' | '\u{200D}'))))
    };

    let mut pos = 0;
    while pos < n {
        let cp = scan.chars[pos];
        let f = scan.flag(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d), where U+017F (long s) is an s too
        if contractions && cp == '\'' && pos + 1 < n {
            let mut a = lower(scan.chars[pos + 1]);
            if a == '\u{017F}' {
                a = 's';
            }
            if matches!(a, 's' | 't' | 'm' | 'd') {
                pos += 2;
                scan.add(pos);
                continue;
            }
            if pos + 2 < n {
                let b = lower(scan.chars[pos + 2]);
                if matches!((a, b), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                    pos += 3;
                    scan.add(pos);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+
        if !(cp == '\r' || cp == '\n' || f.number) && (in_run(&scan, pos) || in_run(&scan, pos + 1)) {
            pos += 1;
            while in_run(&scan, pos) {
                pos += 1;
            }
            scan.add(pos);
            continue;
        }

        // \p{N}{1,max_digits}
        if f.number {
            let mut start = pos;
            while scan.flag(pos).number {
                pos += 1;
                if pos - start >= max_digits {
                    scan.add(pos);
                    start = pos;
                }
            }
            scan.add(pos);
            continue;
        }

        // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
        let mut f2 = if cp == ' ' { scan.flag(pos + 1) } else { f };
        if !(f2.whitespace || letter(f2) || f2.number) && f.any {
            if cp == ' ' {
                pos += 1;
            }
            while !(f2.whitespace || letter(f2) || f2.number) && f2.any {
                pos += 1;
                f2 = scan.flag(pos);
            }
            while scan.is_newline(pos) {
                pos += 1;
            }
            scan.add(pos);
            continue;
        }

        // The whitespace alternatives: count the run, and remember where its last line break ends.
        let (mut k, mut last) = (0, 0);
        while scan.flag(pos + k).whitespace {
            if scan.is_newline(pos + k) {
                last = pos + k + 1;
            }
            k += 1;
        }
        if last > 0 {
            // \s*[\r\n]+
            pos = last;
        } else if k > 1 && scan.at(pos + k).is_some() {
            // \s+(?!\S): leave the last space to start the next word.
            pos += k - 1;
        } else if k > 0 {
            // \s+
            pos += k;
        } else {
            // No alternative matched: one character on its own.
            pos += 1;
        }
        scan.add(pos);
    }
    scan.words
}

/// The three kinds of run the GPT-2 pattern takes after its optional leading space.
#[derive(Debug, Clone, Copy)]
enum Run {
    /// `\p{L}+`
    Letters,
    /// `\p{N}+`
    Numbers,
    /// `[^\s\p{L}\p{N}]+`
    Others,
}

impl Run {
    /// Whether a character with classes `f` belongs to this kind of run. A position past the end of
    /// the text (`f.any` false) belongs to none.
    fn holds(self, f: Flags) -> bool {
        match self {
            Run::Letters => f.letter,
            Run::Numbers => f.number,
            Run::Others => !(f.whitespace || f.letter || f.number) && f.any,
        }
    }
}

/// Splits `text` into words by the GPT-2 pattern.
///
/// The words are slices of `text`, in order, and together they are all of it.
pub(super) fn split_gpt2(text: &str) -> Vec<&str> {
    // UPSTREAM llama.cpp 9835ebd03ce7 src/unicode.cpp unicode_split_gpt2: the steps below are its, in the same order.
    let mut scan = Scan::new(text);
    let n = scan.len();

    let mut pos = 0;
    while pos < n {
        let cp = scan.chars[pos];

        // 's|'t|'re|'ve|'m|'ll|'d: lower case only, unlike the Llama 3 pattern.
        if cp == '\'' && pos + 1 < n {
            if matches!(scan.chars[pos + 1], 's' | 't' | 'm' | 'd') {
                pos += 2;
                scan.add(pos);
                continue;
            }
            if pos + 2 < n && matches!((scan.chars[pos + 1], scan.chars[pos + 2]), ('r', 'e') | ('v', 'e') | ('l', 'l'))
            {
                pos += 3;
                scan.add(pos);
                continue;
            }
        }

        // ' ?\p{L}+', ' ?\p{N}+' and ' ?[^\s\p{L}\p{N}]+': one optional leading space, then a run of
        // the kind of the character after it. The kinds are tried in the order of the pattern.
        let space = cp == ' ';
        let f2 = if space { scan.flag(pos + 1) } else { scan.flag(pos) };
        let run = [Run::Letters, Run::Numbers, Run::Others].into_iter().find(|run| run.holds(f2));
        if let Some(run) = run {
            pos += usize::from(space);
            while run.holds(scan.flag(pos)) {
                pos += 1;
            }
            scan.add(pos);
            continue;
        }

        // Whitespace: count the run.
        let mut k = 0;
        while scan.flag(pos + k).whitespace {
            k += 1;
        }
        if k > 1 && pos + k < n {
            // \s+(?!\S): leave the last space to start the next word.
            pos += k - 1;
        } else if k > 0 {
            pos += k;
        } else {
            // No alternative matched: one character on its own.
            pos += 1;
        }
        scan.add(pos);
    }
    scan.words
}

/// Splits `text` into runs of line feeds (U+000A) and runs of anything else (the
/// pattern `[^\n]+|\n+`).
///
/// The words are slices of `text`, in order, and together they are all of it.
pub(super) fn split_newlines(text: &str) -> Vec<&str> {
    // UPSTREAM llama.cpp 9835ebd03ce7 src/unicode.cpp unicode_split_newlines.
    let mut words = Vec::new();
    let mut start = 0;
    let mut previous: Option<bool> = None;
    for (offset, c) in text.char_indices() {
        let newline = c == '\n';
        if previous.is_some_and(|p| p != newline) {
            words.push(&text[start..offset]);
            start = offset;
        }
        previous = Some(newline);
    }
    if start < text.len() {
        words.push(&text[start..]);
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k2_horizon_keeps_marks_and_joiners_in_a_word() {
        let text = "it'\u{17F} a\u{301}b\u{200D}c";
        assert_eq!(split_llama3_qwen2(text, Llama3Qwen2::K2_HORIZON), ["it", "'\u{17F}", " a\u{301}b\u{200D}c"]);
        // Llama 3 ends the word at the mark and at the joiner; each then leads the next.
        assert_eq!(split_llama3_qwen2(text, Llama3Qwen2::LLAMA3), ["it", "'\u{17F}", " a", "\u{301}b", "\u{200D}c"]);
    }

    #[test]
    fn splits_like_the_llama3_regex() {
        assert_eq!(split_llama3_qwen2("Hello world", Llama3Qwen2::LLAMA3), ["Hello", " world"]);
        assert_eq!(
            split_llama3_qwen2("I'm 12345 ok!!\n\nyes", Llama3Qwen2::LLAMA3),
            ["I", "'m", " ", "123", "45", " ok", "!!\n\n", "yes"]
        );
        assert_eq!(split_llama3_qwen2("a   b", Llama3Qwen2::LLAMA3), ["a", "  ", " b"]);
        assert_eq!(split_llama3_qwen2("x \n y", Llama3Qwen2::LLAMA3), ["x", " \n", " y"]);
        assert_eq!(split_llama3_qwen2("héllo wörld", Llama3Qwen2::LLAMA3), ["héllo", " wörld"]);
        // The contractions are matched without regard to case.
        assert_eq!(split_llama3_qwen2("I'M", Llama3Qwen2::LLAMA3), ["I", "'M"]);
    }

    #[test]
    fn qwen_splits_digits_one_at_a_time() {
        assert_eq!(split_llama3_qwen2("2024", Llama3Qwen2::QWEN2), ["2", "0", "2", "4"]);
    }

    #[test]
    fn qwen35_counts_a_mark_as_a_letter() {
        // U+0301 COMBINING ACUTE ACCENT is category Mn. Without `marks` it ends the word, and is then
        // the one leading non-letter of the next; with `marks` it continues the word.
        let text = "e\u{301}a";
        assert_eq!(split_llama3_qwen2(text, Llama3Qwen2::QWEN2), ["e", "\u{301}a"]);
        assert_eq!(split_llama3_qwen2(text, Llama3Qwen2::QWEN35), [text]);
        // A mark may also start a word, and takes the leading space with it.
        assert_eq!(split_llama3_qwen2("a \u{301}b", Llama3Qwen2::QWEN35), ["a", " \u{301}b"]);
    }

    #[test]
    fn splits_like_the_gpt2_regex() {
        assert_eq!(split_gpt2("Hello world"), ["Hello", " world"]);
        // Digits are not grouped, and a number takes its leading space.
        assert_eq!(split_gpt2("I'm 12345 ok!!"), ["I", "'m", " 12345", " ok", "!!"]);
        // Only the last space of a run starts the next word.
        assert_eq!(split_gpt2("a   b"), ["a", "  ", " b"]);
        // The contractions are lower case only: 'M is punctuation and then a letter.
        assert_eq!(split_gpt2("I'M"), ["I", "'", "M"]);
        // Trailing whitespace is one word: nothing follows it.
        assert_eq!(split_gpt2("a  "), ["a", "  "]);
        // Only U+0020 can lead a word: a line feed before a letter stays on its own.
        assert_eq!(split_gpt2("x\n\ny"), ["x", "\n", "\n", "y"]);
    }

    #[test]
    fn splits_runs_of_line_feeds() {
        assert_eq!(split_newlines("ab\n\ncd\n"), ["ab", "\n\n", "cd", "\n"]);
        assert_eq!(split_newlines("\n"), ["\n"]);
        assert_eq!(split_newlines("a\r\nb"), ["a\r", "\n", "b"]);
        assert!(split_newlines("").is_empty());
    }

    #[test]
    fn words_cover_the_text() {
        let text = "Zażółć gęślą jaźń — 東京 2025! \t\r\nend  ";
        assert_eq!(split_llama3_qwen2(text, Llama3Qwen2::LLAMA3).concat(), text);
        assert_eq!(split_llama3_qwen2(text, Llama3Qwen2::QWEN35).concat(), text);
        assert_eq!(split_gpt2(text).concat(), text);
        assert_eq!(split_newlines(text).concat(), text);
    }
}
