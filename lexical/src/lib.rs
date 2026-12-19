//! A BM25 inverted index.
//!
//! The index maps each term to a postings list of (document, term frequency). A query scores only the
//! documents that contain at least one query term, which is what makes lexical search fast: a rare term
//! such as a part number touches a handful of documents out of millions.

use std::collections::HashMap;
use std::os::raw::{c_char, c_double, c_int};

/// Maximal runs of ASCII letters and digits, lower-cased. Every other byte separates tokens, so text in
/// any script is accepted and non-ASCII characters simply do not form tokens. The Go and Python sides
/// implement the same rule and are tested against this one.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() {
            current.push(byte.to_ascii_lowercase() as char);
        } else if !current.is_empty() {
            out.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

pub struct Index {
    k1: f64,
    b: f64,
    postings: HashMap<String, Vec<(u32, u32)>>,
    lengths: Vec<u32>,
    total_length: u64,
}

impl Index {
    pub fn new(k1: f64, b: f64) -> Index {
        Index { k1, b, postings: HashMap::new(), lengths: Vec::new(), total_length: 0 }
    }

    pub fn len(&self) -> usize {
        self.lengths.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lengths.is_empty()
    }

    pub fn add(&mut self, text: &str) -> u32 {
        let id = self.lengths.len() as u32;
        let tokens = tokenize(text);
        let mut counts: HashMap<&str, u32> = HashMap::new();
        for token in &tokens {
            *counts.entry(token.as_str()).or_insert(0) += 1;
        }
        for (term, tf) in counts {
            self.postings.entry(term.to_string()).or_default().push((id, tf));
        }
        self.lengths.push(tokens.len() as u32);
        self.total_length += tokens.len() as u64;
        id
    }

    /// Inverse document frequency, in the form that never goes negative for very common terms.
    pub fn idf(&self, term: &str) -> f64 {
        let n = self.lengths.len() as f64;
        let df = self.postings.get(term).map_or(0, |p| p.len()) as f64;
        (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
    }

    /// The k best documents as (id, score), best first, ties broken by smaller id.
    pub fn search(&self, query: &str, k: usize) -> Vec<(u32, f64)> {
        if self.lengths.is_empty() || k == 0 {
            return Vec::new();
        }
        let average = self.total_length as f64 / self.lengths.len() as f64;
        let mut terms = tokenize(query);
        terms.sort();
        terms.dedup();
        let mut scores: HashMap<u32, f64> = HashMap::new();
        for term in &terms {
            let Some(list) = self.postings.get(term) else { continue };
            let idf = self.idf(term);
            for &(doc, tf) in list {
                let tf = tf as f64;
                let norm = 1.0 - self.b + self.b * self.lengths[doc as usize] as f64 / average.max(1e-9);
                *scores.entry(doc).or_insert(0.0) += idf * tf * (self.k1 + 1.0) / (tf + self.k1 * norm);
            }
        }
        let mut ranked: Vec<(u32, f64)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        ranked.truncate(k);
        ranked
    }
}

// ---- C interface --------------------------------------------------------------------------------------

#[allow(non_camel_case_types)]
pub struct lex_index(Index);

unsafe fn text<'a>(ptr: *const c_char, len: usize) -> Option<&'a str> {
    if ptr.is_null() {
        return if len == 0 { Some("") } else { None };
    }
    std::str::from_utf8(std::slice::from_raw_parts(ptr as *const u8, len)).ok()
}

#[no_mangle]
pub extern "C" fn lex_create(k1: c_double, b: c_double) -> *mut lex_index {
    Box::into_raw(Box::new(lex_index(Index::new(k1, b))))
}

/// # Safety
/// `index` must come from `lex_create` and must not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn lex_free(index: *mut lex_index) {
    if !index.is_null() {
        drop(Box::from_raw(index));
    }
}

/// # Safety
/// `index` must be valid; `ptr` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn lex_add(index: *mut lex_index, ptr: *const c_char, len: usize) -> c_int {
    match text(ptr, len) {
        Some(t) => (*index).0.add(t) as c_int,
        None => -1,
    }
}

/// # Safety
/// `index` must be valid.
#[no_mangle]
pub unsafe extern "C" fn lex_size(index: *const lex_index) -> c_int {
    (*index).0.len() as c_int
}

/// # Safety
/// `index` must be valid; `ptr` must point to `len` readable bytes; `ids` and `scores` must have room for `k` entries.
#[no_mangle]
pub unsafe extern "C" fn lex_search(index: *const lex_index, ptr: *const c_char, len: usize, k: c_int, ids: *mut c_int, scores: *mut c_double) -> c_int {
    let Some(query) = text(ptr, len) else { return 0 };
    let found = (*index).0.search(query, k.max(0) as usize);
    for (i, (id, score)) in found.iter().enumerate() {
        *ids.add(i) = *id as c_int;
        if !scores.is_null() {
            *scores.add(i) = *score;
        }
    }
    found.len() as c_int
}

/// # Safety
/// `ptr` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn lex_count_tokens(ptr: *const c_char, len: usize) -> c_int {
    text(ptr, len).map_or(-1, |t| tokenize(t).len() as c_int)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corpus() -> Index {
        let mut ix = Index::new(1.2, 0.75);
        for doc in ["the quick brown fox", "the lazy dog sleeps", "quick quick quick fox jumps over the lazy dog", "part number ZX-4821 in stock", "nothing relevant here at all"] {
            ix.add(doc);
        }
        ix
    }

    #[test]
    fn tokenizer_rules() {
        assert_eq!(tokenize("Hello, World! ZX-4821 a_b"), ["hello", "world", "zx", "4821", "a", "b"]);
        assert_eq!(tokenize("naïve café 日本語 x"), ["na", "ve", "caf", "x"]);
        assert!(tokenize("  ...  ").is_empty() && tokenize("").is_empty());
    }

    #[test]
    fn rare_terms_weigh_more_than_common_ones() {
        let ix = corpus();
        assert!(ix.idf("zx") > ix.idf("quick") && ix.idf("quick") > ix.idf("the"));
        assert!(ix.idf("the") > 0.0);
        assert!(ix.idf("absent") > ix.idf("zx"));
    }

    #[test]
    fn an_identifier_finds_its_document() {
        let found = corpus().search("zx-4821", 3);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, 3);
    }

    #[test]
    fn scores_are_sorted_and_only_matching_documents_return() {
        let found = corpus().search("quick fox", 10);
        assert_eq!(found.iter().map(|f| f.0).collect::<Vec<_>>(), [0, 2]);
        assert!(found[0].1 > found[1].1);            // the short document wins: length normalisation
        assert!(corpus().search("zebra", 5).is_empty() && corpus().search("", 5).is_empty());
    }

    #[test]
    fn score_matches_the_formula_by_hand() {
        let ix = corpus();
        let (id, score) = ix.search("sleeps", 1)[0];
        let average = (4 + 4 + 9 + 6 + 5) as f64 / 5.0;
        let idf = (1.0f64 + (5.0 - 1.0 + 0.5) / (1.0 + 0.5)).ln();
        let expected = idf * 1.0 * 2.2 / (1.0 + 1.2 * (1.0 - 0.75 + 0.75 * 4.0 / average));
        assert_eq!(id, 1);
        assert!((score - expected).abs() < 1e-12);
    }

    #[test]
    fn repeated_query_terms_count_once_and_ties_break_by_id() {
        let ix = corpus();
        assert_eq!(ix.search("fox fox fox", 5), ix.search("fox", 5));
        let mut same = Index::new(1.2, 0.75);
        same.add("alpha beta");
        same.add("alpha beta");
        same.add("alpha beta");
        assert_eq!(same.search("alpha", 2).iter().map(|f| f.0).collect::<Vec<_>>(), [0, 1]);
    }

    #[test]
    fn term_frequency_saturates() {
        let mut ix = Index::new(1.2, 0.0);           // b = 0: no length normalisation, isolate the tf curve
        ix.add("cat");
        ix.add("cat cat");
        ix.add("cat cat cat cat cat cat cat cat");
        ix.add("dog");
        let s: Vec<f64> = { let mut f = ix.search("cat", 3); f.sort_by_key(|x| x.0); f.iter().map(|x| x.1).collect() };
        assert!(s[1] > s[0] && s[2] > s[1]);
        assert!(s[1] - s[0] > (s[2] - s[1]) / 6.0);  // the second occurrence adds more than each of the next six
        assert!(s[2] < ix.idf("cat") * 2.2);         // bounded by idf * (k1 + 1)
    }

    #[test]
    fn c_interface_round_trip() {
        unsafe {
            let ix = lex_create(1.2, 0.75);
            for doc in ["red apple", "green apple pie", "blue sky"] {
                assert!(lex_add(ix, doc.as_ptr() as *const c_char, doc.len()) >= 0);
            }
            assert_eq!(lex_size(ix), 3);
            let (mut ids, mut scores) = ([0 as c_int; 4], [0.0f64; 4]);
            let q = "apple";
            assert_eq!(lex_search(ix, q.as_ptr() as *const c_char, q.len(), 4, ids.as_mut_ptr(), scores.as_mut_ptr()), 2);
            assert_eq!(&ids[..2], &[0, 1]);
            assert!(scores[0] > scores[1] && scores[1] > 0.0);
            let bad = [0xffu8, 0xfe];
            assert_eq!(lex_add(ix, bad.as_ptr() as *const c_char, 2), -1);
            assert_eq!(lex_count_tokens(bad.as_ptr() as *const c_char, 2), -1);
            assert_eq!(lex_count_tokens("a b-c".as_ptr() as *const c_char, 5), 3);
            lex_free(ix);
        }
    }
}
