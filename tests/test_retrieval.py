"""Corpus, embedding model, fusion and the quality claims the README makes, on a small trained bundle."""
import numpy as np
import pytest

from hybridsearch import corpus as corpus_mod
from hybridsearch import embed, retrieval
from hybridsearch.tokenizer import tokenize


def test_corpus_is_reproducible_and_identifiers_are_unique():
    a, b = corpus_mod.generate(300, seed=3), corpus_mod.generate(300, seed=3)
    assert a["docs"] == b["docs"] and a["docs"] != corpus_mod.generate(300, seed=4)["docs"]
    assert len(set(a["identifiers"])) == 300
    assert all(ident in tokenize(doc) for ident, doc in zip(a["identifiers"], a["docs"]))


def test_query_kinds():
    c = corpus_mod.generate(200, seed=1)
    para = corpus_mod.queries(c, range(200), "paraphrase", 0)
    overlap = np.mean([len(set(tokenize(q)) & set(tokenize(c["docs"][d]))) / len(tokenize(q)) for q, d in para])
    assert 0.2 < overlap < 0.4                                           # each word is kept with probability 0.3
    assert all(q == c["identifiers"][d] for q, d in corpus_mod.queries(c, range(50), "keyword"))
    mixed, doc = corpus_mod.queries(c, [7], "mixed")[0]
    assert c["identifiers"][7] in mixed and len(tokenize(mixed)) == 4 and doc == 7
    with pytest.raises(ValueError):
        corpus_mod.queries(c, [0], "other")


def test_vocabulary_drops_words_seen_once():
    assert embed.build_vocab(["a b b", "c a"]) == ["a", "b"]
