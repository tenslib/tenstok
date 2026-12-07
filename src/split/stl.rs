//! # The split patterns run with the meaning of C++ `std::regex`
//!
//! A split pattern with no hand-written function (`custom.rs`) is written for the C++ standard library's
//! regex engine. That engine has no Unicode classes, so both the pattern and the text are prepared
//! first, in one of two ways:
//!
//! ```text
//!   pattern has \p{L}, \p{N}, \p{P}, \p{M}, \p{S}        pattern has none of them
//!   (or a letter sub-class)                              |
//!        |                                               |
//!   "collapsed" path                                     "codepoint" path
//!   text:    one byte per codepoint: ASCII kept,         text:    codepoints, with non-ASCII
//!            whitespace 0x0B, else a byte for the                 whitespace replaced by U+000B
//!            category (0xD0..0xD7)                       pattern: as written
//!   pattern: \p{L} becomes [\xD6A-Z\xD7a-z\xD2] (upper- and lowercase letters, then the others), and so on
//!        |                                               |
//!        +--------------> std::regex, ECMAScript grammar <+
//!                         the lengths of the matches and of the gaps between them
//! ```
//!
//! On either path the text has one unit per codepoint, so the lengths the regex gives are the codepoint lengths
//! of the words in the original text.
//!
//! ## The regex engine
//!
//! The patterns are run with the `fancy-regex` crate, whose syntax is not ECMAScript. So the
//! prepared pattern is parsed here, as far as the ECMAScript grammar of libstdc++ (GCC's C++ standard
//! library) is needed, and written out again in a form whose meaning
//! does not depend on the Rust engine's own reading of classes and escapes:
//!
//! | in the pattern | written out as |
//! |---|---|
//! | a literal character, `\r \n \t \f \v`, `\xHH`, `\uHHHH`, an escaped punctuation character | `\x{...}` |
//! | `\s` `\d` `\w` and `\S` `\D` `\W` | explicit ASCII classes: `std::regex` in the C locale is ASCII-only |
//! | `[...]`, `[^...]` | the same set as numeric ranges, read with libstdc++'s rules for `-` |
//! | `(...)`, `(?:...)` | `(?:...)`: the patterns are compiled with `nosubs`, so no group captures |
//! | `(?=...)`, `(?!...)` | the same |
//! | `$` | `\z`: the end of the piece, never a line end |
//! | `?` `*` `+` `{n}` `{n,}` `{n,m}` | the same |
//!
//! Both engines try alternatives left to right and repeat greedily with backtracking, so the first
//! match found is the same.
//!
//! DECISION: a construct that is not in the table above is refused when the pattern is compiled
//! (`^`, `.`, `\b`, back-references, lazy quantifiers, POSIX classes such as `[[:alpha:]]`, and
//! others). No pattern of the pre-type table uses one; a test compiles them all. Refusing means a new
//! pattern with such a construct fails loudly at load, where guessing its meaning could split text wrongly
//! without anyone noticing.
//!
//! The text is given to the engine as a string of one character per codepoint: on the collapsed path
//! the "bytes" are the characters U+0000 to U+00FF.
//!
//! ## Empty matches
//!
//! One pattern of the pre-type table (SUPERBPE's `(?=(\d{3})+(?!\d))`) matches only the empty string. Matches
//! are walked as `std::regex_iterator` walks them: after an empty match at `p` it first tries for a
//! non-empty match starting exactly at `p`, and then searches from `p + 1`. For a pattern that can
//! match *only* the empty string the first try cannot succeed, so searching from `p + 1` is the whole
//! rule, and that is what [`Pattern::cut`] does. A pattern that could match both the empty string and
//! some text would need the first try as well; such a pattern is refused.
//!
//! The rule above was read from libstdc++'s `regex_iterator::operator++` (GCC 14, `bits/regex.tcc`); the
//! empty-match case was read there and not run.
//!
//! ## Not covered
//!
//! - MSVC's `std::regex`, which may behave differently. This follows libstdc++.
//! - A `std::regex` locale other than "C", where `\s`, `\d` and `\w` could match more.

use fancy_regex::Regex;

use super::{Category, category, is_llama_whitespace};

/// The Unicode class names a pattern may use, and the categories each stands for.
///
/// `\p{Lu}` and `\p{Ll}` are the upper- and lowercase letters; `\p{Lt}`, `\p{Lm}` and `\p{Lo}` are one class, the
/// letters that are neither, so each of them matches all three kinds; `\p{L}` is every letter.
const UCAT: [(&str, &[Category]); 10] = [
    ("\\p{N}", &[Category::Number]),
    ("\\p{L}", &[Category::Upper, Category::Lower, Category::Letter]),
    ("\\p{P}", &[Category::Punctuation]),
    ("\\p{M}", &[Category::Mark]),
    ("\\p{S}", &[Category::Symbol]),
    ("\\p{Lu}", &[Category::Upper]),
    ("\\p{Ll}", &[Category::Lower]),
    ("\\p{Lt}", &[Category::Letter]),
    ("\\p{Lm}", &[Category::Letter]),
    ("\\p{Lo}", &[Category::Letter]),
];

/// The byte that stands for every non-ASCII codepoint of a category in the collapsed text (0xD0 for a category
/// with no class name).
fn category_byte(category: Category) -> u8 {
    match category {
        Category::Other => 0xD0,
        Category::Number => 0xD1,
        Category::Letter => 0xD2,
        Category::Punctuation => 0xD3,
        Category::Mark => 0xD4,
        Category::Symbol => 0xD5,
        Category::Upper => 0xD6,
        Category::Lower => 0xD7,
    }
}

/// The ASCII members of a category, in ECMAScript class syntax. ASCII
/// characters are kept in the collapsed text, so the class has to name them beside the category byte.
fn category_ascii(category: Category) -> &'static str {
    match category {
        Category::Number => "0-9",
        Category::Upper => "A-Z",
        Category::Lower => "a-z",
        Category::Letter => "",
        Category::Punctuation => "!-#%-*,-/:-;?-@\\[-\\]_\\{\\}",
        Category::Mark | Category::Other => "",
        Category::Symbol => "\\$\\+<->\\^`\\|\\~",
    }
}

/// Rewrites the Unicode classes of an all-ASCII pattern for the collapsed text: `\p{Lu}` becomes `[\xD6A-Z]`, or just
/// `\xD6A-Z` when it is already inside brackets, and `\p{L}` `[\xD6A-Z\xD7a-z\xD2]`.
fn collapse_regex(expr: &str) -> String {
    // UPSTREAM llama.cpp a9d9b7e28652 src/unicode.cpp unicode_regex_split (where it rewrites the pattern): 'inside' is
    // tracked as llama.cpp does, by the character before the bracket. That is not a full parse (an
    // escaped backslash before a bracket would mislead it), and it is transcribed as it is.
    let e = expr.as_bytes();
    let mut out = String::with_capacity(expr.len() * 2);
    let mut inside = false;
    let mut i = 0;
    while i < e.len() {
        if e[i] == b'[' && (i == 0 || e[i - 1] != b'\\') {
            out.push('[');
            inside = true;
            i += 1;
            continue;
        }
        if inside && e[i] == b']' && e[i - 1] != b'\\' {
            out.push(']');
            inside = false;
            i += 1;
            continue;
        }
        if expr[i..].starts_with("\\p{")
            && i + 3 < e.len()
            && let Some(j) = expr[i + 3..].find('}').map(|k| i + 3 + k)
            && j <= i + 10
            && let Some((_, categories)) = UCAT.iter().find(|(name, _)| *name == &expr[i..=j])
        {
            let body: String =
                categories.iter().map(|&c| format!("\\x{:02X}{}", category_byte(c), category_ascii(c))).collect();
            if inside {
                out.push_str(&body);
            } else {
                out.push('[');
                out.push_str(&body);
                out.push(']');
            }
            i = j + 1;
            continue;
        }
        out.push(char::from(e[i]));
        i += 1;
    }
    out
}

/// What a part of a pattern can match, as far as the empty-match rule needs to know.
#[derive(Debug, Clone, Copy)]
struct Shape {
    /// The fewest characters a match of it takes.
    min: usize,
    /// Whether some match of it could take a character at all. False for assertions.
    consumes: bool,
}

impl Shape {
    /// An assertion, or nothing at all.
    const EMPTY: Shape = Shape { min: 0, consumes: false };
    /// Exactly one character.
    const ONE: Shape = Shape { min: 1, consumes: true };
}

/// `\s` in libstdc++'s C locale, as inclusive codepoint ranges: `isspace`.
const SPACE: &[(u32, u32)] = &[(0x09, 0x0D), (0x20, 0x20)];
/// `\d`: `isdigit`.
const DIGIT: &[(u32, u32)] = &[(0x30, 0x39)];
/// `\w`: `isalnum` or an underscore.
const WORD: &[(u32, u32)] = &[(0x30, 0x39), (0x41, 0x5A), (0x5F, 0x5F), (0x61, 0x7A)];

/// One token inside `[...]`, as libstdc++'s scanner hands them to its bracket parser.
enum ClassToken {
    /// One character: written as it is, or as an escape.
    Char(char),
    /// An unescaped `-`.
    Dash,
    /// `\s`, `\d` or `\w`.
    Set(&'static [(u32, u32)]),
    /// The closing `]`.
    End,
}

/// What the bracket parser remembers of the item before the current one (libstdc++'s `_BracketState`).
#[derive(Clone, Copy)]
enum Pending {
    /// Nothing that could start a range.
    None,
    /// A character not yet added to the set: a `-` after it makes it the start of a range.
    Char(char),
    /// `\s`, `\d` or `\w`: a `-` after it is an error.
    Set,
}

/// Parses a prepared ECMAScript pattern and writes it out for `fancy-regex` (see the module header).
struct Translator {
    source: Vec<char>,
    pos: usize,
    /// True on the collapsed path, where libstdc++'s engine compares signed bytes.
    collapsed: bool,
    out: String,
}

impl Translator {
    fn peek(&self) -> Option<char> {
        self.source.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    /// Takes `c` if it is next.
    fn eat(&mut self, c: char) -> bool {
        let found = self.peek() == Some(c);
        self.pos += usize::from(found);
        found
    }

    /// Writes one literal character. Always numeric, so no character means anything to the Rust engine.
    fn literal(&mut self, c: char) {
        self.out.push_str(&format!("\\x{{{:X}}}", u32::from(c)));
    }

    /// Writes a set of inclusive codepoint ranges as a class.
    fn class(&mut self, negated: bool, ranges: &[(u32, u32)]) {
        self.out.push('[');
        if negated {
            self.out.push('^');
        }
        for &(first, last) in ranges {
            if first == last {
                self.out.push_str(&format!("\\x{{{first:X}}}"));
            } else {
                self.out.push_str(&format!("\\x{{{first:X}}}-\\x{{{last:X}}}"));
            }
        }
        self.out.push(']');
    }

    /// `Disjunction :: Alternative ( '|' Alternative )*`
    fn disjunction(&mut self) -> Result<Shape, String> {
        let mut shape = self.alternative()?;
        while self.eat('|') {
            self.out.push('|');
            let other = self.alternative()?;
            shape = Shape { min: shape.min.min(other.min), consumes: shape.consumes || other.consumes };
        }
        Ok(shape)
    }

    /// `Alternative :: Term*`, ending at `|`, `)` or the end of the pattern.
    fn alternative(&mut self) -> Result<Shape, String> {
        let mut shape = Shape::EMPTY;
        while !matches!(self.peek(), None | Some('|' | ')')) {
            let term = self.term()?;
            shape = Shape { min: shape.min.saturating_add(term.min), consumes: shape.consumes || term.consumes };
        }
        Ok(shape)
    }

    /// `Term :: Assertion | Atom Quantifier?`
    fn term(&mut self) -> Result<Shape, String> {
        let Some(c) = self.next() else { return Err("the pattern ends unexpectedly".to_owned()) };
        let shape = match c {
            '$' => {
                // libstdc++ without the multiline flag: only the end of the searched range. That range
                // is one piece, and the Rust engine is given one piece too.
                self.out.push_str("\\z");
                return self.assertion_end();
            }
            '^' | '.' => return Err(format!("'{c}' outside a class is not handled")),
            '*' | '+' | '?' => return Err(format!("'{c}' has nothing to repeat")),
            '{' => return Err("'{' outside a class does not follow something to repeat".to_owned()),
            '(' => {
                let lookahead = if self.eat('?') {
                    match self.next() {
                        Some(':') => None,
                        Some(kind @ ('=' | '!')) => Some(kind),
                        _ => return Err("a '(?' group other than (?: (?= (?! is not handled".to_owned()),
                    }
                } else {
                    None
                };
                // UPSTREAM llama.cpp 6050b467c07a src/unicode.cpp unicode_regex_split_stl: the regex is
                // compiled with std::regex_constants::nosubs, so a plain group captures nothing.
                self.out.push_str(match lookahead {
                    None => "(?:",
                    Some('=') => "(?=",
                    Some(_) => "(?!",
                });
                let inner = self.disjunction()?;
                if !self.eat(')') {
                    return Err("a group is not closed".to_owned());
                }
                self.out.push(')');
                if lookahead.is_some() {
                    return self.assertion_end();
                }
                inner
            }
            '[' => {
                self.bracket()?;
                Shape::ONE
            }
            '\\' => {
                self.escape()?;
                Shape::ONE
            }
            // libstdc++'s scanner hands an unescaped ']' or '}' outside a class on as an ordinary
            // character, like every character that is not special.
            other => {
                self.literal(other);
                Shape::ONE
            }
        };
        self.quantifier(shape)
    }

    /// After an assertion: libstdc++ does not let a quantifier follow one.
    fn assertion_end(&self) -> Result<Shape, String> {
        match self.peek() {
            Some('*' | '+' | '?' | '{') => Err("a quantifier follows an assertion".to_owned()),
            _ => Ok(Shape::EMPTY),
        }
    }

    /// An optional quantifier after an atom whose shape is `inner`.
    fn quantifier(&mut self, inner: Shape) -> Result<Shape, String> {
        let (low, high): (usize, Option<usize>) = match self.peek() {
            Some('*') => (0, None),
            Some('+') => (1, None),
            Some('?') => (0, Some(1)),
            Some('{') => {
                self.pos += 1;
                let low = self.count()?;
                let high = if self.eat(',') {
                    if self.peek() == Some('}') { None } else { Some(self.count()?) }
                } else {
                    Some(low)
                };
                if !self.eat('}') {
                    return Err("a '{' quantifier is not closed".to_owned());
                }
                if high.is_some_and(|high| high < low) {
                    return Err("a '{n,m}' quantifier has m below n".to_owned());
                }
                // Step back one, so that the shared code below skips the last character as it does
                // for the one-character quantifiers.
                self.pos -= 1;
                (low, high)
            }
            _ => return Ok(inner),
        };
        self.pos += 1;
        match (low, high) {
            (0, None) => self.out.push('*'),
            (1, None) => self.out.push('+'),
            (0, Some(1)) => self.out.push('?'),
            (low, None) => self.out.push_str(&format!("{{{low},}}")),
            (low, Some(high)) if low == high => self.out.push_str(&format!("{{{low}}}")),
            (low, Some(high)) => self.out.push_str(&format!("{{{low},{high}}}")),
        }
        if matches!(self.peek(), Some('*' | '+' | '?' | '{')) {
            return Err("a lazy quantifier, or a quantifier on a quantifier, is not handled".to_owned());
        }
        // ECMAScript drops a repetition that matched the empty string; other engines differ in what
        // happens next. No pattern of the pin repeats something that can be empty.
        if inner.min == 0 && high.is_none_or(|high| high > 1) {
            return Err("a repeated part can match the empty string".to_owned());
        }
        Ok(Shape { min: inner.min.saturating_mul(low), consumes: inner.consumes && high != Some(0) })
    }

    /// The decimal number of a `{n,m}` quantifier.
    fn count(&mut self) -> Result<usize, String> {
        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1;
        }
        let digits: String = self.source[start..self.pos].iter().collect();
        digits.parse().map_err(|_| "a '{' quantifier has no valid count".to_owned())
    }

    /// An escape outside a class; the backslash has been taken.
    fn escape(&mut self) -> Result<(), String> {
        let Some(c) = self.next() else { return Err("the pattern ends with a backslash".to_owned()) };
        // \s, \d and \w are ASCII-only in std::regex.
        match c {
            'd' => self.class(false, DIGIT),
            'D' => self.class(true, DIGIT),
            's' => self.class(false, SPACE),
            'S' => self.class(true, SPACE),
            'w' => self.class(false, WORD),
            'W' => self.class(true, WORD),
            _ => {
                let literal = self.escaped_char(c)?;
                self.literal(literal);
            }
        }
        Ok(())
    }

    /// The character an escape stands for, where it stands for one; `c` is what followed the backslash.
    fn escaped_char(&mut self, c: char) -> Result<char, String> {
        match c {
            'f' => Ok('\x0C'),
            'n' => Ok('\n'),
            'r' => Ok('\r'),
            't' => Ok('\t'),
            'v' => Ok('\x0B'),
            'x' | 'u' => {
                let digits = if c == 'x' { 2 } else { 4 };
                let mut value = 0;
                for _ in 0..digits {
                    let digit = self.next().and_then(|d| d.to_digit(16));
                    value =
                        value * 16 + digit.ok_or_else(|| format!("'\\{c}' is not followed by {digits} hex digits"))?;
                }
                if self.collapsed && value > 0xFF {
                    return Err("a '\\u' escape above 0xFF cannot be a byte of the collapsed text".to_owned());
                }
                char::from_u32(value).ok_or_else(|| "a '\\u' escape names a surrogate".to_owned())
            }
            // An escaped punctuation character is itself.
            c if c.is_ascii_punctuation() => Ok(c),
            // \b \B \c, back-references, \0, \p (which std::regex would not take as a class either),
            // and letters libstdc++ would quietly take as themselves.
            other => Err(format!("the escape '\\{other}' is not handled")),
        }
    }

    /// The next token inside a class.
    fn class_token(&mut self) -> Result<ClassToken, String> {
        let Some(c) = self.next() else { return Err("a class is not closed".to_owned()) };
        Ok(match c {
            '-' => ClassToken::Dash,
            ']' => ClassToken::End,
            '[' if matches!(self.peek(), Some('.' | ':' | '=')) => {
                return Err("a POSIX class such as [[:alpha:]] is not handled".to_owned());
            }
            '\\' => {
                let Some(e) = self.next() else { return Err("the pattern ends with a backslash".to_owned()) };
                match e {
                    'd' => ClassToken::Set(DIGIT),
                    's' => ClassToken::Set(SPACE),
                    'w' => ClassToken::Set(WORD),
                    'D' | 'S' | 'W' => return Err(format!("'\\{e}' inside a class is not handled")),
                    _ => ClassToken::Char(self.escaped_char(e)?),
                }
            }
            other => ClassToken::Char(other),
        })
    }

    /// A class; the opening `[` has been taken.
    ///
    /// UPSTREAM libstdc++ (GCC 14) bits/regex_compiler.tcc `_M_bracket_expression` and
    /// `_M_expression_term`: the handling of `-` below follows those two functions case by case,
    /// because where a `-` is a range and where it is a character is not the same in every engine.
    fn bracket(&mut self) -> Result<(), String> {
        let negated = self.eat('^');
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        let collapsed = self.collapsed;
        let range = |ranges: &mut Vec<(u32, u32)>, first: char, last: char| {
            if first > last {
                return Err(format!("the range {first:?}-{last:?} is reversed"));
            }
            // On the collapsed path llama.cpp's engine compares `char`, which is signed on the usual
            // targets, so a range with an end at 0x80 or above would not mean what it says here.
            if collapsed && !last.is_ascii() {
                return Err("a range of the collapsed pattern ends above 0x7F".to_owned());
            }
            ranges.push((u32::from(first), u32::from(last)));
            Ok(())
        };
        let flush = |ranges: &mut Vec<(u32, u32)>, pending: Pending| {
            if let Pending::Char(c) = pending {
                ranges.push((u32::from(c), u32::from(c)));
            }
        };

        // The first item is special only in that a leading '-' is a character.
        let start = self.pos;
        let mut pending = match self.class_token()? {
            ClassToken::Char(c) => Pending::Char(c),
            ClassToken::Dash => Pending::Char('-'),
            ClassToken::Set(_) | ClassToken::End => {
                self.pos = start;
                Pending::None
            }
        };
        loop {
            match self.class_token()? {
                ClassToken::End => break,
                ClassToken::Char(c) => {
                    flush(&mut ranges, pending);
                    pending = Pending::Char(c);
                }
                ClassToken::Set(set) => {
                    flush(&mut ranges, pending);
                    ranges.extend_from_slice(set);
                    pending = Pending::Set;
                }
                ClassToken::Dash => {
                    let after_dash = self.pos;
                    match (self.class_token()?, pending) {
                        // "-]": the dash is a character, and the class ends.
                        (ClassToken::End, _) => {
                            flush(&mut ranges, pending);
                            pending = Pending::Char('-');
                            break;
                        }
                        (_, Pending::Set) => return Err("a range starts at \\s, \\d or \\w".to_owned()),
                        (ClassToken::Char(last), Pending::Char(first)) => {
                            range(&mut ranges, first, last)?;
                            pending = Pending::None;
                        }
                        // "a--": a range that ends at the dash.
                        (ClassToken::Dash, Pending::Char(first)) => {
                            range(&mut ranges, first, '-')?;
                            pending = Pending::None;
                        }
                        (ClassToken::Set(_), Pending::Char(_)) => {
                            return Err("a range ends at \\s, \\d or \\w".to_owned());
                        }
                        // Nothing before the dash (the item before was a whole range): the dash is a
                        // character, and what follows it is read again as the next item.
                        (_, Pending::None) => {
                            self.pos = after_dash;
                            pending = Pending::Char('-');
                        }
                    }
                }
            }
        }
        flush(&mut ranges, pending);
        if ranges.is_empty() {
            // ECMAScript reads "[]" as a class that matches nothing and "[^]" as one that matches
            // anything; other grammars read the ']' as a member.
            return Err("an empty class is not handled".to_owned());
        }
        self.class(negated, &ranges);
        Ok(())
    }
}

/// Translates a prepared pattern. Returns the `fancy-regex` text and what the whole pattern can match.
fn translate(source: &str, collapsed: bool) -> Result<(String, Shape), String> {
    let mut translator = Translator { source: source.chars().collect(), pos: 0, collapsed, out: String::new() };
    let shape = translator.disjunction()?;
    if translator.pos < translator.source.len() {
        // `disjunction` only stops early at a ')' that closes nothing.
        return Err("a ')' has no matching '('".to_owned());
    }
    Ok((translator.out, shape))
}

/// One split pattern, compiled.
#[derive(Debug, Clone)]
pub(super) struct Pattern {
    regex: Regex,
    /// Which of the two paths of the module header the pattern takes.
    collapsed: bool,
}

impl Pattern {
    /// Prepares `expr`, a pattern as the pre-type table writes it.
    ///
    /// # Errors
    ///
    /// A sentence fragment that says why the pattern cannot be run: it mixes Unicode classes with
    /// non-ASCII characters (which the collapsed text cannot match), it uses a construct outside the
    /// table of the module header, or it can match both the empty string and some text.
    pub(super) fn compile(expr: &str) -> Result<Self, String> {
        let quoted = |reason: String| format!("its split pattern {expr:?} cannot be run: {reason}");
        // A pattern that contains one of the ten class names
        // is matched on the collapsed text. A pattern with both such a class and a non-ASCII character
        // throws in llama.cpp.
        let collapsed = UCAT.iter().any(|(name, _)| expr.contains(name));
        let (translated, shape) = if collapsed {
            if !expr.is_ascii() {
                return Err(quoted(
                    "it has Unicode classes and non-ASCII characters, which llama.cpp refuses".to_owned(),
                ));
            }
            translate(&collapse_regex(expr), true)
        } else {
            translate(expr, false)
        }
        .map_err(quoted)?;
        if shape.min == 0 && shape.consumes {
            // See "Empty matches" in the module header.
            return Err(quoted("it can match the empty string as well as text".to_owned()));
        }
        let regex = Regex::new(&translated).map_err(|error| quoted(error.to_string()))?;
        Ok(Self { regex, collapsed })
    }

    /// The character the regex engine is given in place of `c`.
    fn subject_char(&self, c: char) -> char {
        if c.is_ascii() {
            c
        } else if is_llama_whitespace(c) {
            // On both paths a non-ASCII codepoint of the fixed
            // whitespace set becomes 0x0B (vertical tab), which the ASCII-only \s matches.
            '\x0B'
        } else if self.collapsed {
            // Any other non-ASCII codepoint becomes the byte of its category.
            char::from(category_byte(category(c)))
        } else {
            c
        }
    }

    /// Cuts `piece` into its matches and the gaps between them.
    ///
    /// Returns their lengths in codepoints, in order; they add up to the length of `piece`. A length
    /// can be zero: that is an empty match.
    ///
    /// # Errors
    ///
    /// A description of the failure when the regex engine gives up. It bounds its backtracking, so
    /// that a hostile text cannot keep it busy for ever.
    pub(super) fn cut(&self, piece: &str) -> Result<Vec<usize>, String> {
        let subject: String = piece.chars().map(|c| self.subject_char(c)).collect();
        // `subject` has one character per codepoint of `piece`, but the engine reports byte offsets
        // into it. Matches come in order, so one forward walk turns offsets into character counts.
        let (mut walked_bytes, mut walked_chars) = (0, 0);
        let mut char_index = |offset: usize| {
            walked_chars += subject[walked_bytes..offset].chars().count();
            walked_bytes = offset;
            walked_chars
        };

        let mut lengths = Vec::new();
        // In characters: where the text not yet given out starts.
        let mut done = 0;
        // In bytes of `subject`: where the next search starts.
        let mut from = 0;
        while let Some(found) = self
            .regex
            .find_from_pos(&subject, from)
            .map_err(|error| format!("a split pattern could not be run: {error}"))?
        {
            let (start, end) = (char_index(found.start()), char_index(found.end()));
            if start > done {
                lengths.push(start - done);
            }
            lengths.push(end - start);
            done = end;
            if found.end() > found.start() {
                from = found.end();
                continue;
            }
            // An empty match (see "Empty matches" in the module header): stop at the end of the piece,
            // otherwise search again from the next character.
            let Some(skipped) = subject[found.end()..].chars().next() else { break };
            from = found.end() + skipped.len_utf8();
        }
        let total = walked_chars + subject[walked_bytes..].chars().count();
        if done < total {
            lengths.push(total - done);
        }
        Ok(lengths)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated::pre::{CUSTOM_SPLITTERS, PRE_TYPES};

    /// Cuts `text` with one pattern and returns the words.
    fn cut(expr: &str, text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let mut words = Vec::new();
        let mut pos = 0;
        for length in Pattern::compile(expr).unwrap().cut(text).unwrap() {
            words.push(chars[pos..pos + length].iter().collect());
            pos += length;
        }
        assert_eq!(pos, chars.len(), "the lengths must cover the text");
        words
    }

    #[test]
    fn classes_are_collapsed_as_llama_cpp_collapses_them() {
        assert_eq!(collapse_regex("\\p{L}+"), "[\\xD6A-Z\\xD7a-z\\xD2]+");
        assert_eq!(collapse_regex("[^\\s\\p{L}\\p{N}]+"), "[^\\s\\xD6A-Z\\xD7a-z\\xD2\\xD10-9]+");
        assert_eq!(collapse_regex("\\p{Lu}\\p{M}"), "[\\xD6A-Z][\\xD4]");
        assert_eq!(collapse_regex("\\p{Lo}"), "[\\xD2]");
        assert_eq!(collapse_regex("[\\p{P}\\$]"), "[\\xD3!-#%-*,-/:-;?-@\\[-\\]_\\{\\}\\$]");
        // An unknown class name is left alone (and then refused by the translator, as std::regex
        // would refuse it).
        assert_eq!(collapse_regex("\\p{Han}+"), "\\p{Han}+");
        assert!(Pattern::compile("\\p{L}\\p{Han}+").is_err());
    }

    #[test]
    fn patterns_are_written_out_numerically() {
        assert_eq!(translate("a|\\$", false).unwrap().0, "\\x{61}|\\x{24}");
        assert_eq!(translate("\\s+$", false).unwrap().0, "[\\x{9}-\\x{D}\\x{20}]+\\z");
        assert_eq!(translate("(a)(?:b)(?=c)(?!d)", false).unwrap().0, "(?:\\x{61})(?:\\x{62})(?=\\x{63})(?!\\x{64})");
        assert_eq!(
            translate("[^a-c\\d_-]{2,3}", false).unwrap().0,
            "[^\\x{61}-\\x{63}\\x{30}-\\x{39}\\x{5F}\\x{2D}]{2,3}"
        );
        // Dashes: leading, between ranges, and trailing ones are characters.
        assert_eq!(translate("[-a]", false).unwrap().0, "[\\x{2D}\\x{61}]");
        assert_eq!(translate("[a-c-e]", false).unwrap().0, "[\\x{61}-\\x{63}\\x{2D}\\x{65}]");
        assert_eq!(translate("[+--]", false).unwrap().0, "[\\x{2B}-\\x{2D}]");
        // An unescaped ']' or '}' outside a class is a character.
        assert_eq!(translate("]}", false).unwrap().0, "\\x{5D}\\x{7D}");
    }

    #[test]
    fn unknown_constructs_are_refused() {
        for expr in [
            "^a",
            "a.b",
            "a\\b",
            "(a)\\1",
            "a+?",
            "a**",
            "(?<=a)b",
            "[[:alpha:]]",
            "[]",
            "[z-a]",
            "[\\d-a]",
            "a{",
            "a)",
            "(a",
            "(?=a)*",
            "(a*)+",
            "\\p{Han}",
            "[\\S]",
            "a{3,2}",
            "\\cA",
            "[a",
        ] {
            assert!(translate(expr, false).is_err(), "{expr}");
        }
        // Can match the empty string and text: regex_iterator's second try would be needed.
        assert!(Pattern::compile("a*").is_err());
        assert!(Pattern::compile("a|").is_err());
        // Unicode classes beside a non-ASCII character.
        assert!(Pattern::compile("\\p{L}é").is_err());
        // A range that reaches the category bytes of the collapsed text.
        assert!(translate("[a-\\xD2]", true).is_err());
        assert!(translate("[a-\\xD2]", false).is_ok());
    }

    #[test]
    fn every_regex_pattern_of_the_table_compiles() {
        let mut count = 0;
        for pre_type in &PRE_TYPES {
            for expr in pre_type.regex_exprs {
                if CUSTOM_SPLITTERS.iter().any(|(text, _)| text == expr) {
                    continue;
                }
                if let Err(error) = Pattern::compile(expr) {
                    panic!("{}: {error}", pre_type.name);
                }
                count += 1;
            }
        }
        assert!(count > 0);
    }

    #[test]
    fn collapsed_path() {
        // Non-ASCII digits and letters are found through their category byte.
        assert_eq!(cut("\\p{N}", "ab12٣x"), ["ab", "1", "2", "٣", "x"]);
        assert_eq!(cut("\\p{N}+", "ab12٣x"), ["ab", "12٣", "x"]);
        assert_eq!(cut("\\s?\\p{L}+", "héllo wörld, 東京"), ["héllo", " wörld", ",", " 東京"]);
        // U+3000 IDEOGRAPHIC SPACE is whitespace for the ASCII-only \s, through 0x0B.
        assert_eq!(cut("\\s+", "a\u{3000} b"), ["a", "\u{3000} ", "b"]);
        // The punctuation class has the ASCII members and, through 0xD3, the others (\u{ab}\u{bb} are Pi, Pf).
        assert_eq!(cut("[\\p{P}\\$\\+<=>\\^~\\|]+", "a«b»!?c$"), ["a", "«", "b", "»!?", "c", "$"]);
        // A lookahead at the end of a piece sees the end of the text.
        assert_eq!(cut("\\s+(?!\\S)|\\p{L}+", "a  b "), ["a", " ", " ", "b", " "]);
    }

    #[test]
    fn codepoint_path() {
        assert_eq!(cut("[0-9][0-9][0-9]", "1234567"), ["123", "456", "7"]);
        // A literal non-ASCII range is compared by codepoint.
        assert_eq!(cut("[一-龥]+", "ab東京cd"), ["ab", "東京", "cd"]);
        assert_eq!(cut("\\s+$", "a  b  "), ["a  b", "  "]);
        assert_eq!(cut("[\r\n]", "a\r\nb"), ["a", "\r", "\n", "b"]);
        // \S is "not ASCII whitespace", and non-ASCII whitespace has become U+000B.
        assert_eq!(cut("\\S+", "a\u{a0}é b"), ["a", "\u{a0}", "é", " ", "b"]);
        // No match at all: the piece is one gap.
        assert_eq!(cut("[0-9]", "abc"), ["abc"]);
        assert!(cut("[0-9]", "").is_empty());
    }

    #[test]
    fn a_pattern_that_only_matches_the_empty_string() {
        // SUPERBPE's second pattern: a cut before every group of three digits counted from the end
        // of the digits. Each cut is an empty match, reported as a zero length.
        let lookahead = "(?=(\\d{3})+(?!\\d))";
        assert_eq!(Pattern::compile(lookahead).unwrap().cut("1234567").unwrap(), [1, 0, 3, 0, 3]);
        assert_eq!(cut(lookahead, "1234567"), ["1", "", "234", "", "567"]);
        // A match at the very start, and one piece that is exactly three digits.
        assert_eq!(Pattern::compile(lookahead).unwrap().cut("123").unwrap(), [0, 3]);
        assert_eq!(Pattern::compile(lookahead).unwrap().cut("12").unwrap(), [2]);
    }
}
