//! # Merging the symbols of a word, best pair first
//!
//! BPE and SentencePiece-style tokenizers start from one symbol per character (or byte) of a word and merge two
//! neighbours into one, again and again: always the best pair there is (the lowest merge rank, or the highest
//! score), the leftmost of equally good pairs, until no pair merges.
//!
//! Looking at every pair again after each merge takes time quadratic in the word's length, and a word can be a
//! whole prompt (a SentencePiece vocabulary does not cut text into words). So the pairs wait in a priority queue
//! over a linked list of symbols, as llama.cpp and the tokenizers library do it: a merge puts the two new pairs it
//! makes into the queue, and a pair whose symbols have changed since it was queued is passed over when it comes
//! out. The result is the same as the plain method's, in time `n log n`.

// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-vocab.cpp `llm_tokenizer_spm_session::tokenize` and
// `llm_tokenizer_bpe_session::tokenize` (their `work_queue`); tokenizers a73dbb3f65b2
// tokenizers/tk-encode/src/models/bpe/ (the `merge_word` queue).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

const NONE: usize = usize::MAX;

/// A pair waiting in the queue: its key, its left and right symbols, their versions when it was queued, and where
/// its merged symbol waits.
type Queued<K> = (K, usize, usize, u32, u32, usize);

/// Merges `symbols` in place. `pair` says whether two neighbours merge, and if so how good the pair is (`key`: the
/// smallest comes first, the leftmost pair on a tie) and what they become.
pub(crate) fn merge<S, K: Ord>(symbols: &mut Vec<S>, mut pair: impl FnMut(&S, &S) -> Option<(K, S)>) {
    let n = symbols.len();
    if n < 2 {
        return;
    }
    let mut next: Vec<usize> = (1..=n).map(|i| if i == n { NONE } else { i }).collect();
    let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { NONE } else { i - 1 }).collect();
    // How many times each symbol has changed: a queued pair remembers its symbols' versions.
    let mut version = vec![0u32; n];
    let mut alive = vec![true; n];
    // The merged symbol of each queued pair, until the pair comes out of the queue.
    let mut merged: Vec<Option<S>> = Vec::new();
    let mut queue: BinaryHeap<Reverse<Queued<K>>> = BinaryHeap::new();
    let mut offer = |queue: &mut BinaryHeap<_>, merged: &mut Vec<Option<S>>, symbols: &[S], version: &[u32], l, r| {
        if let Some((key, into)) = pair(&symbols[l], &symbols[r]) {
            merged.push(Some(into));
            queue.push(Reverse((key, l, r, version[l], version[r], merged.len() - 1)));
        }
    };
    for i in 0..n - 1 {
        offer(&mut queue, &mut merged, symbols, &version, i, i + 1);
    }
    while let Some(Reverse((_, l, r, vl, vr, slot))) = queue.pop() {
        if !alive[l] || !alive[r] || next[l] != r || version[l] != vl || version[r] != vr {
            continue;
        }
        let Some(into) = merged[slot].take() else { continue };
        symbols[l] = into;
        version[l] += 1;
        alive[r] = false;
        next[l] = next[r];
        if next[r] != NONE {
            prev[next[r]] = l;
        }
        if prev[l] != NONE {
            offer(&mut queue, &mut merged, symbols, &version, prev[l], l);
        }
        if next[l] != NONE {
            offer(&mut queue, &mut merged, symbols, &version, l, next[l]);
        }
    }
    let mut i = 0;
    symbols.retain(|_| {
        i += 1;
        alive[i - 1]
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plain method: every pair looked at again after each merge.
    fn plain<S: Clone, K: Ord>(symbols: &mut Vec<S>, pair: impl Fn(&S, &S) -> Option<(K, S)>) {
        loop {
            let mut best: Option<(K, usize, S)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some((key, into)) = pair(&symbols[i], &symbols[i + 1])
                    && best.as_ref().is_none_or(|(b, _, _)| key < *b)
                {
                    best = Some((key, i, into));
                }
            }
            let Some((_, i, into)) = best else { break };
            symbols[i] = into;
            symbols.remove(i + 1);
        }
    }

    /// Random words over a small alphabet, with merges of random ranks (some equal), give what the plain method
    /// gives.
    #[test]
    fn the_queue_merges_as_the_plain_method_does() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for _ in 0..2000 {
            // Ranks for pairs of short strings: a pair merges when its rank table has it.
            let mut ranks = std::collections::HashMap::new();
            for _ in 0..next(40) {
                let len = |next: &mut dyn FnMut(u64) -> u64| 1 + next(3) as usize;
                let word = |next: &mut dyn FnMut(u64) -> u64| -> String {
                    let l = len(next);
                    (0..l).map(|_| (b'a' + next(3) as u8) as char).collect()
                };
                let (a, b) = (word(&mut next), word(&mut next));
                ranks.insert((a, b), next(10));
            }
            let pair = |a: &String, b: &String| ranks.get(&(a.clone(), b.clone())).map(|&r| (r, format!("{a}{b}")));
            let word: Vec<String> = (0..1 + next(30)).map(|_| ((b'a' + next(3) as u8) as char).to_string()).collect();
            let (mut fast, mut slow) = (word.clone(), word);
            merge(&mut fast, pair);
            plain(&mut slow, pair);
            assert_eq!(fast, slow);
        }
    }

    /// A long word costs time in proportion to its length.
    #[test]
    fn a_long_word_is_quick() {
        let mut word: Vec<String> = (0..200_000).map(|i| ["a", "b"][i % 2].to_string()).collect();
        let started = std::time::Instant::now();
        merge(&mut word, |a: &String, b: &String| {
            (a.len() + b.len() <= 8).then(|| (a.len() + b.len(), format!("{a}{b}")))
        });
        assert!(started.elapsed() < std::time::Duration::from_secs(5), "{:?}", started.elapsed());
        assert!(word.iter().all(|s| s.len() <= 8));
    }
}
