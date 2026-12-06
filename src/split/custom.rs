//! # The hand-written word splitters (llama.cpp's `unicode_regex_split_custom_*`)
//!
//! For a few split patterns llama.cpp does not run a regex engine. It compares the pattern text with a
//! fixed list and, on a match, runs a hand-written function that gives the same words as the pattern
//! would (`src/unicode.cpp`). This file has those functions:
//!
//! | function here | llama.cpp function | pattern |
//! |---|---|---|
//! | [`split_llama3_qwen2`] | `_llama3`, `_qwen2`, `_qwen35`, `_k2_horizon` | the Llama 3 / Qwen pattern below |
//! | [`split_gpt2`] | `_gpt2` | the GPT-2 pattern below |
//! | [`split_newlines`] | `_newlines` | `[^\n]+\|[\n]+` |
//! | [`split_kimi_k2`] | `_kimi_k2` | `\p{Han}+`, which only names the function |
//! | [`split_afmoe`] | `_afmoe` | `\p{AFMoE_digits}` and `\d{1,3}(?=(?:\d{3})*\b)`, likewise |
//!
//! For the last two the pattern text does not say what the function does: the function is
//! the definition.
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
//! Each function follows llama.cpp's function for the same pattern (`unicode_regex_split_custom_gpt2`, `_llama3`,
//! `_qwen2` and the others of its `src/unicode.cpp`) step by step, with llama.cpp's character classes.

use super::{Flags, flags, lower};

/// A text being cut into words: the positions are characters (code points), as in llama.cpp's functions.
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

/// Splits `text` into words the way llama.cpp does for the Llama 3 and Qwen patterns.
///
/// `max_digits` is how many digits one word may hold: 3 for the `_llama3` and `_k2_horizon`
/// functions, 1 for `_qwen2` and `_qwen35`. `marks` is true for `_qwen35` only, where a combining mark
/// (category M) counts as a letter. `k2` is true for `_k2_horizon` only: a mark, U+200C and U+200D
/// continue a run of letters without being letters for the punctuation alternative, and the `s` of
/// a contraction may be U+017F (long s).
///
/// The words are slices of `text`, in order, and together they are all of it.
pub(super) fn split_llama3_qwen2(text: &str, max_digits: usize, marks: bool, k2: bool) -> Vec<&str> {
    // UPSTREAM llama.cpp f6d944f6d5d3 src/unicode.cpp unicode_regex_split_custom_llama3, _qwen2, _qwen35 and _k2_horizon: the steps below are
    // theirs, in the same order (the four differ in the digit run, the marks and one alternative).
    let mut scan = Scan::new(text);
    let n = scan.len();
    // What counts as a letter for this function.
    let letter = |f: Flags| f.letter || (marks && f.mark);
    // What a run of letters is made of. A position past the end is in no run.
    let in_run = |scan: &Scan, i: usize| {
        let f = scan.flag(i);
        letter(f) || (k2 && (f.mark || matches!(scan.at(i), Some('\u{200C}' | '\u{200D}'))))
    };

    let mut pos = 0;
    while pos < n {
        let cp = scan.chars[pos];
        let f = scan.flag(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if cp == '\'' && pos + 1 < n {
            let mut a = lower(scan.chars[pos + 1]);
            if k2 && a == '\u{017F}' {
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

/// The CJK ideograph blocks llama.cpp's `unicode_cpt_is_han` names: the unified ideographs, extensions
/// A to F, and the two compatibility blocks. Inclusive ranges.
const HAN: [(u32, u32); 9] = [
    (0x4E00, 0x9FFF),
    (0x3400, 0x4DBF),
    (0x20000, 0x2A6DF),
    (0x2A700, 0x2B73F),
    (0x2B740, 0x2B81F),
    (0x2B820, 0x2CEAF),
    (0x2CEB0, 0x2EBEF),
    (0xF900, 0xFAFF),
    (0x2F800, 0x2FA1F),
];

/// Splits `text` into words the way llama.cpp's `_kimi_k2` function does: runs of Han characters;
/// words of other letters with one optional leading character and one optional English contraction;
/// numbers in groups of up to three; punctuation; whitespace as in the Llama 3 pattern.
///
/// The words are slices of `text`, in order, and together they are all of it.
pub(super) fn split_kimi_k2(text: &str) -> Vec<&str> {
    // UPSTREAM llama.cpp f6d944f6d5d3 src/unicode.cpp unicode_regex_split_custom_kimi_k2: the steps below are its, in the same order.
    let mut scan = Scan::new(text);
    let n = scan.len();
    let han = |scan: &Scan, i: usize| {
        scan.at(i).is_some_and(|c| HAN.iter().any(|&(first, last)| (first..=last).contains(&u32::from(c))))
    };
    // A letter that is not Han.
    let other_letter = |scan: &Scan, i: usize| scan.flag(i).letter && !han(scan, i);

    let mut pos = 0;
    while pos < n {
        let cp = scan.chars[pos];
        let f = scan.flag(pos);

        // \p{Han}+
        if han(&scan, pos) {
            while han(&scan, pos) {
                pos += 1;
            }
            scan.add(pos);
            continue;
        }

        // [^\r\n\p{L}\p{N}]? + letters that are not Han + an optional contraction.
        let lead = !(cp == '\r' || cp == '\n' || f.letter || f.number);
        if other_letter(&scan, pos) || (lead && other_letter(&scan, pos + 1)) {
            if lead {
                pos += 1;
            }
            while other_letter(&scan, pos) {
                pos += 1;
            }
            if scan.at(pos) == Some('\'') && pos + 1 < n {
                let a = lower(scan.chars[pos + 1]);
                if matches!(a, 's' | 't' | 'm' | 'd') {
                    pos += 2;
                } else if pos + 2 < n && matches!((a, lower(scan.chars[pos + 2])), ('r', 'e') | ('v', 'e') | ('l', 'l'))
                {
                    pos += 3;
                }
            }
            scan.add(pos);
            continue;
        }

        // \p{N}{1,3}
        if f.number {
            let mut start = pos;
            while scan.flag(pos).number {
                pos += 1;
                if pos - start >= 3 {
                    scan.add(pos);
                    start = pos;
                }
            }
            scan.add(pos);
            continue;
        }

        // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
        let mut f2 = if cp == ' ' { scan.flag(pos + 1) } else { f };
        if !(f2.whitespace || f2.letter || f2.number) && f2.any {
            if cp == ' ' {
                pos += 1;
            }
            while !(f2.whitespace || f2.letter || f2.number) && f2.any {
                pos += 1;
                f2 = scan.flag(pos);
            }
            while scan.is_newline(pos) {
                pos += 1;
            }
            scan.add(pos);
            continue;
        }

        // The whitespace alternatives, as in `split_llama3_qwen2`.
        let (mut k, mut last) = (0, 0);
        while scan.flag(pos + k).whitespace {
            if scan.is_newline(pos + k) {
                last = pos + k + 1;
            }
            k += 1;
        }
        if last > 0 {
            pos = last;
        } else if k > 1 && scan.at(pos + k).is_some() {
            pos += k - 1;
        } else if k > 0 {
            pos += k;
        } else {
            pos += 1;
        }
        scan.add(pos);
    }
    scan.words
}

/// Splits `text` the way llama.cpp's `_afmoe` function does: a run of numbers is cut into groups of
/// three counted from its right end, so the first group has one to three. Nothing else is cut: text
/// that is not a number stays joined to the first group of the run that follows it, and what follows
/// the last run is one piece.
///
/// The words are slices of `text`, in order, and together they are all of it.
pub(super) fn split_afmoe(text: &str) -> Vec<&str> {
    // UPSTREAM llama.cpp f6d944f6d5d3 src/unicode.cpp unicode_regex_split_custom_afmoe.
    let mut scan = Scan::new(text);
    let n = scan.len();
    let mut pos = 0;
    while pos < n {
        if !scan.flag(pos).number {
            pos += 1;
            continue;
        }
        let start = pos;
        while pos < n && scan.flag(pos).number {
            pos += 1;
        }
        let mut cut = start + (pos - start) % 3;
        if cut > start {
            scan.add(cut);
        }
        while cut < pos {
            cut += 3;
            scan.add(cut);
        }
    }
    scan.add(n);
    scan.words
}

/// Splits `text` into words the way llama.cpp does for the RAON pre type's pattern, whose CJK ranges
/// are U+4E00..=U+9FA5 and U+3040..=U+30FF.
///
/// The words are slices of `text`, in order, and together they are all of it.
pub(super) fn split_raon(text: &str) -> Vec<&str> {
    // UPSTREAM llama.cpp f6d944f6d5d3 src/unicode.cpp unicode_regex_split_custom_raon.
    let mut scan = Scan::new(text);
    let n = scan.len();
    let cjk =
        |scan: &Scan, i: usize| scan.at(i).is_some_and(|c| matches!(u32::from(c), 0x4E00..=0x9FA5 | 0x3040..=0x30FF));
    let letter = |scan: &Scan, i: usize| scan.flag(i).letter && !cjk(scan, i);
    let punct = |scan: &Scan, i: usize| {
        let f = scan.flag(i);
        i < n && !(f.whitespace || f.letter || f.number)
    };
    let mut pos = 0;
    while pos < n {
        // One optional leading space.
        let mut p2 = pos + usize::from(scan.at(pos) == Some(' '));
        if cjk(&scan, p2) {
            while cjk(&scan, p2) {
                p2 += 1;
            }
            scan.add(p2);
            pos = p2;
            continue;
        }
        if letter(&scan, p2) {
            loop {
                p2 += 1;
                while scan.flag(p2).mark {
                    p2 += 1;
                }
                if letter(&scan, p2) {
                    continue;
                }
                // One space joins two runs of letters.
                if scan.at(p2) == Some(' ') && letter(&scan, p2 + 1) {
                    p2 += 1;
                    continue;
                }
                break;
            }
            scan.add(p2);
            pos = p2;
            continue;
        }
        if scan.flag(pos).number {
            // No leading space; groups of three from the right.
            let start = pos;
            while pos < n && scan.flag(pos).number {
                pos += 1;
            }
            let mut cut = start + (pos - start) % 3;
            if cut > start {
                scan.add(cut);
            }
            while cut < pos {
                cut += 3;
                scan.add(cut);
            }
            continue;
        }
        if punct(&scan, p2) {
            while punct(&scan, p2) {
                p2 += 1;
            }
            while matches!(scan.at(p2), Some('\r' | '\n' | '/')) {
                p2 += 1;
            }
            scan.add(p2);
            pos = p2;
            continue;
        }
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
        } else if k > 1 && pos + k < n {
            // \s+(?!\S)
            pos += k - 1;
        } else if k > 0 {
            // \s+
            pos += k;
        } else {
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

/// Splits `text` into words the way llama.cpp does for the GPT-2 pattern (`_gpt2`).
///
/// The words are slices of `text`, in order, and together they are all of it.
pub(super) fn split_gpt2(text: &str) -> Vec<&str> {
    // UPSTREAM llama.cpp f6d944f6d5d3 src/unicode.cpp unicode_regex_split_custom_gpt2: the steps below are its, in the same order.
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

/// Splits `text` into runs of line feeds (U+000A) and runs of anything else (`_newlines`, for the
/// pattern `[^\n]+|[\n]+`).
///
/// The words are slices of `text`, in order, and together they are all of it.
pub(super) fn split_newlines(text: &str) -> Vec<&str> {
    // UPSTREAM llama.cpp f6d944f6d5d3 src/unicode.cpp unicode_regex_split_custom_newlines.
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
        assert_eq!(split_llama3_qwen2(text, 3, false, true), ["it", "'\u{17F}", " a\u{301}b\u{200D}c"]);
        // The Llama 3 function ends the word at the mark and at the joiner; each then leads the next.
        assert_eq!(split_llama3_qwen2(text, 3, false, false), ["it", "'\u{17F}", " a", "\u{301}b", "\u{200D}c"]);
    }

    #[test]
    fn kimi_k2_takes_han_runs_apart_from_other_letters() {
        assert_eq!(split_kimi_k2("你好world's 1234!"), ["你好", "world's", " ", "123", "4", "!"]);
        assert_eq!(split_kimi_k2(" héllo中文 x"), [" héllo", "中文", " x"]);
        assert_eq!(split_kimi_k2("a  \n b"), ["a", "  \n", " b"]);
        assert_eq!(split_kimi_k2("We'LL go"), ["We'LL", " go"]);
    }

    #[test]
    fn afmoe_groups_digits_from_the_right_and_cuts_nothing_else() {
        assert_eq!(split_afmoe("ab1234567cd89"), ["ab1", "234", "567", "cd89"]);
        assert_eq!(split_afmoe("123456"), ["123", "456"]);
        assert_eq!(split_afmoe("12 x"), ["12", " x"]);
        assert_eq!(split_afmoe("no digits"), ["no digits"]);
        assert!(split_afmoe("").is_empty());
    }

    #[test]
    fn splits_like_the_llama3_regex() {
        assert_eq!(split_llama3_qwen2("Hello world", 3, false, false), ["Hello", " world"]);
        assert_eq!(
            split_llama3_qwen2("I'm 12345 ok!!\n\nyes", 3, false, false),
            ["I", "'m", " ", "123", "45", " ok", "!!\n\n", "yes"]
        );
        assert_eq!(split_llama3_qwen2("a   b", 3, false, false), ["a", "  ", " b"]);
        assert_eq!(split_llama3_qwen2("x \n y", 3, false, false), ["x", " \n", " y"]);
        assert_eq!(split_llama3_qwen2("héllo wörld", 3, false, false), ["héllo", " wörld"]);
        // The contractions are matched without regard to case.
        assert_eq!(split_llama3_qwen2("I'M", 3, false, false), ["I", "'M"]);
    }

    #[test]
    fn qwen_splits_digits_one_at_a_time() {
        assert_eq!(split_llama3_qwen2("2024", 1, false, false), ["2", "0", "2", "4"]);
    }

    #[test]
    fn qwen35_counts_a_mark_as_a_letter() {
        // U+0301 COMBINING ACUTE ACCENT is category Mn. Without `marks` it ends the word, and is then
        // the one leading non-letter of the next; with `marks` it continues the word.
        let text = "e\u{301}a";
        assert_eq!(split_llama3_qwen2(text, 1, false, false), ["e", "\u{301}a"]);
        assert_eq!(split_llama3_qwen2(text, 1, true, false), [text]);
        // A mark may also start a word, and takes the leading space with it.
        assert_eq!(split_llama3_qwen2("a \u{301}b", 1, true, false), ["a", " \u{301}b"]);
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
    fn raon_keeps_cjk_runs_and_joins_letter_runs_with_one_space() {
        assert_eq!(
            split_raon("Hello world 你好 12345 ok!!/\n  x"),
            ["Hello world", " 你好", " ", "12", "345", " ok", "!!/\n", " ", " x"]
        );
    }

    #[test]
    fn words_cover_the_text() {
        let text = "Zażółć gęślą jaźń — 東京 2025! \t\r\nend  ";
        assert_eq!(split_llama3_qwen2(text, 3, false, false).concat(), text);
        assert_eq!(split_llama3_qwen2(text, 1, true, false).concat(), text);
        assert_eq!(split_gpt2(text).concat(), text);
        assert_eq!(split_newlines(text).concat(), text);
    }
}
