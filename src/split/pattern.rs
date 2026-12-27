//! # The split patterns, run by a regex engine with fixed Unicode classes
//!
//! A pattern of the pre-type table is an ordinary regular expression over code points. It is run with the
//! `fancy-regex` crate, but not as it is written: the crate brings a Unicode version of its own, which moves with
//! its releases. So the pattern is read here and written out again with every class spelled out as ranges
//! from this library's tables:
//!
//! | in the pattern | written out as |
//! |---|---|
//! | a character, `\n \r \t`, `\uHHHH`, an escaped punctuation character | `\x{...}` |
//! | `\p{L}` `\p{Lu}` `\p{Ll}` `\p{Lt}` `\p{M}` `\p{N}` `\p{Nd}` `\p{P}` `\p{S}` | the ranges of the class |
//! | `\p{Lm}` and `\p{Lo}` | the ranges of both: the tables have them as one class |
//! | `\p{Han}` | the ideograph blocks ([`HAN`]), which are not Unicode's Script property |
//! | `\s`, `\S` | the 25 white-space code points, and all others |
//! | `[...]`, `[^...]` | the same set |
//! | `\b` | a change between a word character (a letter, mark, number or `_`) and anything else |
//! | `$` | `\z`: the end of the piece, never a line end |
//! | `(?:...)` `(?=...)` `(?!...)` `\|` `?` `*` `+` `{n}` `{n,}` `{n,m}` | the same |
//!
//! Alternatives are tried left to right and repeats are greedy: the first match found is the match.
//!
//! DECISION: anything else (`^`, `.`, a capturing group, a lazy or possessive repeat, `\d`, `\w`) is refused when the pattern is
//! compiled. No pattern of the table has one; a test compiles them all. A new pattern with such a construct then
//! fails at load, where a guess at its meaning could split text wrongly without anyone noticing.
//!
//! ## Empty matches
//!
//! One pattern of the table (SUPERBPE's `(?=(?:\p{Nd}{3})+(?!\p{Nd}))`) matches only the empty string: it cuts the text there and
//! takes nothing. After an empty match the search goes on from the next character, which is right for a pattern
//! that matches nothing else; one that could match some text at the same place would have to be tried there again,
//! and is refused.
//!
//! ## Limits
//!
//! The engine bounds the backtracking it does for one search, and gives up with an error beyond it.

use fancy_regex::Regex;

use super::{Category, category};
use crate::generated::unicode::{CATEGORIES, WHITESPACE};

/// The CJK ideograph blocks that count as Han here: the unified ideographs, extensions A to F, and the two
/// compatibility blocks. Inclusive ranges, rising.
const HAN: [(u32, u32); 9] = [
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0x20000, 0x2A6DF),
    (0x2A700, 0x2B73F),
    (0x2B740, 0x2B81F),
    (0x2B820, 0x2CEAF),
    (0x2CEB0, 0x2EBEF),
    (0x2F800, 0x2FA1F),
];

/// Inclusive ranges of code points.
type Ranges = Vec<(u32, u32)>;

/// One split pattern, ready to run.
#[derive(Debug, Clone)]
pub(super) struct Pattern {
    regex: Regex,
    /// For a pattern that groups digits in threes from a run's right end: what a digit is ([`Pattern::cut`]).
    thirds: Option<fn(Category) -> bool>,
}

impl Pattern {
    /// Compiles `pattern`.
    ///
    /// # Errors
    ///
    /// A sentence that says which construct of the pattern is not known here, or what the engine refused.
    pub(super) fn compile(pattern: &str) -> Result<Self, String> {
        let regex = Regex::new(&written_out(pattern)?)
            .map_err(|e| format!("the split pattern {pattern:?} does not compile: {e}"))?;
        let thirds: Option<fn(Category) -> bool> = if pattern.contains(r"(?=(?:\p{Nd}{3})") {
            Some(|class| class == Category::Digit)
        } else if pattern.contains(r"(?=(?:\p{N}{3})") {
            Some(|class| matches!(class, Category::Digit | Category::Number))
        } else {
            None
        };
        Ok(Self { regex, thirds })
    }

    /// Cuts `piece` into the pattern's matches and the gaps between them: consecutive words, none empty, that together
    /// are all of it.
    ///
    /// # Errors
    ///
    /// When the engine gives up on the text (it bounds its backtracking).
    ///
    /// A pattern that groups digits from the right looks at the rest of the run for every group, which takes minutes for a run
    /// of 100,000. Such a run is cut with most of its middle left out, a whole number of groups, which are then put back.
    pub(super) fn cut<'a>(&self, piece: &'a str) -> Result<Vec<&'a str>, String> {
        /// The groups of a long run that the engine sees on each side of what is left out.
        const SEEN: usize = 10;
        let Some(digit) = self.thirds else { return self.cut_whole(piece) };
        // The byte ranges left out, each at a group's start.
        let mut out: Vec<(usize, usize)> = Vec::new();
        let mut run: Vec<usize> = Vec::new();
        for (at, c) in piece.char_indices().map(|(at, c)| (at, Some(c))).chain([(piece.len(), None)]) {
            if c.is_some_and(|c| digit(category(c))) {
                run.push(at);
                continue;
            }
            if run.len() > 6 * SEEN + 5 {
                out.push((run[run.len() % 3 + 3 * SEEN], run[run.len() - 3 * SEEN]));
            }
            run.clear();
        }
        if out.is_empty() {
            return self.cut_whole(piece);
        }
        let (mut short, mut from) = (String::new(), 0);
        for &(start, end) in &out {
            short.push_str(&piece[from..start]);
            from = end;
        }
        short.push_str(&piece[from..]);

        let mut words = Vec::new();
        // Where the next word starts in `piece`.
        let mut at = 0;
        let mut left_out = out.into_iter().peekable();
        for word in self.cut_whole(&short)? {
            if let Some((start, end)) = left_out.next_if(|&(start, _)| start == at) {
                let mut groups = piece[start..end].char_indices().step_by(3).map(|(i, _)| start + i).peekable();
                while let Some(group) = groups.next() {
                    words.push(&piece[group..groups.peek().copied().unwrap_or(end)]);
                }
                at = end;
            }
            // A run that the pattern does not group (TINY_AYA's, before a letter) stays whole, with what was left out of it.
            let mut end = at + word.len();
            while let Some((from, to)) = left_out.next_if(|&(start, _)| start < end) {
                end += to - from;
            }
            words.push(&piece[at..end]);
            at = end;
        }
        Ok(words)
    }

    /// [`Pattern::cut`] with every character seen by the engine.
    fn cut_whole<'a>(&self, piece: &'a str) -> Result<Vec<&'a str>, String> {
        let mut words = Vec::new();
        let (mut done, mut from) = (0, 0);
        while from <= piece.len() {
            let found = self.regex.find_from_pos(piece, from).map_err(|e| format!("a split pattern failed: {e}"))?;
            let Some(found) = found else { break };
            if found.start() > done {
                words.push(&piece[done..found.start()]);
            }
            if found.end() > found.start() {
                words.push(&piece[found.start()..found.end()]);
                from = found.end();
            } else {
                from = found.end() + piece[found.end()..].chars().next().map_or(1, char::len_utf8);
            }
            done = found.end();
        }
        if done < piece.len() {
            words.push(&piece[done..]);
        }
        Ok(words)
    }
}

/// `pattern` with its classes spelled out (the table in the module header).
fn written_out(pattern: &str) -> Result<String, String> {
    let mut read = Reader { pattern, chars: pattern.chars().collect(), at: 0 };
    let mut out = String::new();
    // Whether what was written last can be repeated.
    let mut item = false;
    while let Some(c) = read.next() {
        match c {
            '(' => {
                let kind: String = read.chars[read.at..].iter().take(2).collect();
                if !matches!(kind.as_str(), "?:" | "?=" | "?!") {
                    return Err(read.unknown("a group that is not (?:...), (?=...) or (?!...)"));
                }
                read.at += 2;
                out.push('(');
                out.push_str(&kind);
                item = false;
            }
            ')' => {
                out.push(')');
                item = true;
            }
            '|' => {
                out.push('|');
                item = false;
            }
            '?' | '*' | '+' if item => {
                out.push(c);
                item = false;
            }
            '{' if item => {
                let end = read.chars[read.at..].iter().position(|&c| c == '}').ok_or_else(|| read.unknown("a '{'"))?;
                let count: String = read.chars[read.at..read.at + end].iter().collect();
                let whole = |n: &str| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
                let (low, high) = count.split_once(',').unwrap_or((&count, &count));
                if !whole(low) || !(high.is_empty() || whole(high)) {
                    return Err(read.unknown("a repeat count"));
                }
                read.at += end + 1;
                out.push_str(&format!("{{{count}}}"));
                item = false;
            }
            '[' => {
                out.push_str(&set(&read.bracket()?));
                item = true;
            }
            '$' => {
                out.push_str("\\z");
                item = false;
            }
            '\\' if read.peek() == Some('b') => {
                read.at += 1;
                let mut word = Ranges::new();
                for class in ["L", "M", "N"] {
                    word.extend(class_ranges(class).expect("a class of the tables"));
                }
                word.push((u32::from('_'), u32::from('_')));
                let word = set(&word);
                out.push_str(&format!("(?:(?<={word})(?!{word})|(?<!{word})(?={word}))"));
                item = false;
            }
            '\\' => {
                out.push_str(&set(&read.escape()?));
                item = true;
            }
            // `]` and `}` alone would be literals to some engines; no pattern has them bare.
            '^' | '.' | '?' | '*' | '+' | '{' | '}' | ']' => return Err(read.unknown(&format!("{c:?} here"))),
            c => {
                out.push_str(&format!("\\x{{{:X}}}", u32::from(c)));
                item = true;
            }
        }
    }
    // The empty string matches a pattern that can match nothing: allowed only for one made of a lookahead alone.
    let alone = pattern.starts_with("(?=") && pattern.ends_with(')');
    if !alone && Regex::new(&format!("\\A(?:{out})\\z")).is_ok_and(|regex| regex.is_match("").unwrap_or(true)) {
        return Err(format!("the split pattern {pattern:?} can match the empty string"));
    }
    Ok(out)
}

/// A pattern being read.
struct Reader<'a> {
    pattern: &'a str,
    chars: Vec<char>,
    at: usize,
}

impl Reader<'_> {
    fn next(&mut self) -> Option<char> {
        let c = self.peek();
        self.at += 1;
        c
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.at).copied()
    }

    fn unknown(&self, what: &str) -> String {
        format!("the split pattern {:?} has {what}, which is not known here", self.pattern)
    }

    /// The set an escape stands for, the backslash being read already.
    fn escape(&mut self) -> Result<Ranges, String> {
        let one = |c: char| Ok(vec![(u32::from(c), u32::from(c))]);
        match self.next() {
            Some('n') => one('\n'),
            Some('r') => one('\r'),
            Some('t') => one('\t'),
            Some('s') => Ok(whitespace()),
            Some('S') => Ok(complement(whitespace())),
            Some('u') => {
                let digits: String = self.chars[self.at.min(self.chars.len())..].iter().take(4).collect();
                let code = u32::from_str_radix(&digits, 16).ok().filter(|_| digits.len() == 4);
                self.at += 4;
                code.map(|code| vec![(code, code)]).ok_or_else(|| self.unknown("a \\u without four digits"))
            }
            Some('p') => {
                let rest: String = self.chars[self.at.min(self.chars.len())..].iter().take(6).collect();
                let name = rest.strip_prefix('{').and_then(|rest| rest.split_once('}')).map(|(name, _)| name);
                let ranges = name.and_then(class_ranges).ok_or_else(|| self.unknown("a class \\p"))?;
                self.at += name.map_or(0, str::len) + 2;
                Ok(ranges)
            }
            Some(c) if c.is_ascii_punctuation() => one(c),
            other => Err(self.unknown(&format!("the escape \\{}", other.map_or(String::new(), String::from)))),
        }
    }

    /// The set of a bracket expression, its `[` being read already.
    fn bracket(&mut self) -> Result<Ranges, String> {
        let negated = self.peek() == Some('^');
        self.at += usize::from(negated);
        let mut ranges = Ranges::new();
        loop {
            let low = match self.next() {
                None => return Err(self.unknown("a '[' without its ']'")),
                Some(']') => break,
                Some('[') => return Err(self.unknown("a '[' inside brackets")),
                Some('\\') => self.escape()?,
                Some(c) => vec![(u32::from(c), u32::from(c))],
            };
            // `a-b` between two single characters is a range; a `-` that ends the brackets is itself.
            let range = self.peek() == Some('-') && self.chars.get(self.at + 1).is_some_and(|&c| c != ']');
            if !range {
                ranges.extend(low);
                continue;
            }
            self.at += 1;
            let high = match self.next() {
                Some('\\') => self.escape()?,
                Some(c) => vec![(u32::from(c), u32::from(c))],
                None => return Err(self.unknown("a '[' without its ']'")),
            };
            match (low.as_slice(), high.as_slice()) {
                (&[(a, b)], &[(c, d)]) if a == b && c == d && a <= c => ranges.push((a, c)),
                _ => return Err(self.unknown("a range that is not between two characters in rising order")),
            }
        }
        if ranges.is_empty() {
            return Err(self.unknown("empty brackets"));
        }
        Ok(if negated { complement(ranges) } else { ranges })
    }
}

fn whitespace() -> Ranges {
    WHITESPACE.iter().map(|&c| (c, c)).collect()
}

/// The ranges of the class `\p{name}`, or `None` for a name the patterns do not use.
fn class_ranges(name: &str) -> Option<Ranges> {
    use Category::*;
    let classes: &[Category] = match name {
        "L" => &[Upper, Lower, Title, Letter],
        "Lu" => &[Upper],
        "Ll" => &[Lower],
        "Lt" => &[Title],
        "Lm" | "Lo" => &[Letter],
        "M" => &[Mark],
        "N" => &[Digit, Number],
        "Nd" => &[Digit],
        "P" => &[Punctuation],
        "S" => &[Symbol],
        "Han" => return Some(HAN.to_vec()),
        _ => return None,
    };
    let ends = CATEGORIES[1..].iter().map(|&(start, _)| start - 1).chain([u32::from(char::MAX)]);
    let runs = CATEGORIES.iter().zip(ends).filter(|((_, class), _)| classes.contains(&Category::of(*class)));
    Some(runs.map(|(&(start, _), end)| (start, end)).collect())
}

/// Every code point that is in none of `ranges`.
fn complement(mut ranges: Ranges) -> Ranges {
    ranges.sort_unstable();
    let (mut out, mut next) = (Ranges::new(), 0);
    for (low, high) in ranges {
        if low > next {
            out.push((next, low - 1));
        }
        next = next.max(high + 1);
    }
    if next <= u32::from(char::MAX) {
        out.push((next, u32::from(char::MAX)));
    }
    out
}

/// `ranges` as the engine reads a set. The surrogates, which no text has, are left out.
fn set(ranges: &[(u32, u32)]) -> String {
    let mut ranges = ranges.to_vec();
    ranges.sort_unstable();
    let mut out = String::from("[");
    for (low, high) in ranges {
        for (low, high) in [(low, high.min(0xD7FF)), (low.max(0xE000), high)] {
            if low <= high {
                out.push_str(&format!("\\x{{{low:X}}}-\\x{{{high:X}}}"));
            }
        }
    }
    out.push(']');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cut<'a>(pattern: &str, text: &'a str) -> Vec<&'a str> {
        Pattern::compile(pattern).unwrap().cut(text).unwrap()
    }

    /// Matches and the gaps between them, in order; the classes are those of the tables.
    #[test]
    fn a_pattern_cuts_its_matches_and_the_gaps() {
        assert_eq!(cut(r"\p{N}+", "ab12\u{663}c"), ["ab", "12\u{663}", "c"]);
        assert_eq!(cut(r"\p{Lu}\p{Ll}+", "\u{c9}cole xY"), ["\u{c9}cole", " xY"]);
        assert_eq!(cut(r"[^\s\p{L}]+", "a -1 b"), ["a ", "-1", " b"]);
        assert_eq!(cut(r"\S+", "a\u{3000}b"), ["a", "\u{3000}", "b"]);
        assert_eq!(cut(r"\p{Han}+", "ab\u{4e2d}\u{6587}c"), ["ab", "\u{4e2d}\u{6587}", "c"]);
        assert_eq!(cut(r"[\u0E00-\u0E7F]+", "x\u{e01}\u{e02}y"), ["x", "\u{e01}\u{e02}", "y"]);
        assert_eq!(cut(r"\s+$", " a  "), [" a", "  "]);
        assert!(cut(r"\p{N}", "").is_empty());
    }

    /// A pattern that only looks ahead cuts without taking anything, and `\b` sees letters outside ASCII.
    #[test]
    fn empty_matches_cut_between_characters() {
        assert_eq!(cut(r"(?=(?:\p{Nd}{3})+(?!\p{Nd}))", "1234567"), ["1", "234", "567"]);
        assert_eq!(cut(r"(?=(?:\p{Nd}{3})+(?!\p{Nd}))", "\u{e9}123"), ["\u{e9}", "123"]);
        assert_eq!(cut(r"\p{Nd}{1,3}(?=(?:\p{Nd}{3})*\b)", "12345 678\u{e9}"), ["12", "345", " 678\u{e9}"]);
    }

    /// A long run of digits gives the groups the engine alone would, whatever is around it, and quickly.
    #[test]
    fn long_runs_of_digits_are_grouped_from_the_right() {
        let patterns = [
            r"\p{Nd}{1,3}(?=(?:\p{Nd}{3})*\b)",
            r"\p{Nd}{1,3}(?=(?:\p{Nd}{3})*(?!\p{Nd}))",
            r"(?=(?:\p{Nd}{3})+(?!\p{Nd}))",
            r"\p{L}+|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|\s+",
        ];
        for pattern in patterns {
            let pattern = Pattern::compile(pattern).unwrap();
            for length in 60..75 {
                let text =
                    format!("{}ab{} \u{e9}{}x", "7".repeat(length), "\u{663}".repeat(length + 40), "12".repeat(length));
                assert_eq!(pattern.cut(&text).unwrap(), pattern.cut_whole(&text).unwrap(), "{length}");
            }
            assert!(pattern.cut(&"1".repeat(1_000_000)).unwrap().len() > 333_000);
        }
    }

    /// What the patterns do not use is refused, and so is a pattern that could match nothing.
    #[test]
    fn unknown_constructs_are_refused() {
        for pattern in
            ["a.", "^a", "(a)", "a+?", r"\d", r"\w", r"\p{Lx}", "[a", "a{x}", "(?i:a)", "[b-a]", "a*", "(?<=a)b"]
        {
            assert!(Pattern::compile(pattern).is_err(), "{pattern}");
        }
    }
}
