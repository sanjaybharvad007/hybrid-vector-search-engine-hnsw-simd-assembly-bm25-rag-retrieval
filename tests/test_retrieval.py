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


def test_identifiers_are_out_of_vocabulary(bundle):
    model, corpus = bundle["model"], bundle["corpus"]
    assert all(ident not in model.index for ident in corpus["identifiers"][:200])
    assert not model.embed(corpus["identifiers"][0]).any() and model.known(corpus["docs"][0]) == 12


def test_embeddings_are_unit_length_and_synonyms_are_close(bundle):
    model, surface = bundle["model"], bundle["corpus"]["surface"]
    v = model.embed_many(bundle["corpus"]["docs"][:100])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    known = [s for s in surface if all(w in model.index for w in s)][:300]
    same = np.mean([float(model.embed(s[0]) @ model.embed(s[1])) for s in known])
    different = np.mean([float(model.embed(known[i][0]) @ model.embed(known[i + 1][0])) for i in range(len(known) - 1)])
    assert same > different + 0.2                                        # the model learned which words mean the same


def test_embedder_save_load(bundle, tmp_path):
    bundle["model"].save(tmp_path)
    again = embed.Embedder.load(tmp_path)
    text = bundle["corpus"]["docs"][5]
    assert again.vocab == bundle["model"].vocab and np.array_equal(again.embed(text), bundle["model"].embed(text))


def test_rrf_by_hand():
    fused = retrieval.rrf([[7, 8, 9], [9, 7]], k=3)
    assert [d for d, _ in fused] == [7, 9, 8]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62) and fused[2][1] == pytest.approx(1 / 62)
    assert [d for d, _ in retrieval.rrf([[5], [3]], k=2)] == [3, 5] and retrieval.rrf([], 5) == []


def test_evaluate_by_hand():
    ranked = {"a": [5, 1, 2], "b": [9, 9, 9], "c": [3]}
    out = retrieval.evaluate(lambda q: ranked[q], [("a", 1), ("b", 4), ("c", 3)], k=3)
    assert out == {"queries": 3, "recall@3": pytest.approx(2 / 3), "mrr": pytest.approx((1 / 2 + 0 + 1) / 3)}


def quality(retriever, bundle, kind, mode):
    held = bundle["meta"]["held_out"][:300]
    return retrieval.evaluate(lambda q: retriever.search(q, mode), corpus_mod.queries(bundle["corpus"], held, kind, 5))


def test_each_method_fails_where_expected(retriever, bundle):
    """The reason hybrid search exists, as assertions."""
    assert quality(retriever, bundle, "keyword", "dense")["recall@10"] == 0.0       # the identifier is not in the vocabulary
    assert quality(retriever, bundle, "keyword", "lexical")["recall@10"] == 1.0
    assert quality(retriever, bundle, "keyword", "hybrid")["recall@10"] == 1.0
    dense, lexical = quality(retriever, bundle, "paraphrase", "dense"), quality(retriever, bundle, "paraphrase", "lexical")
    assert dense["recall@10"] > lexical["recall@10"] + 0.1                          # held-out documents, unseen queries
    assert quality(retriever, bundle, "paraphrase", "hybrid")["recall@10"] > lexical["recall@10"]


def test_dense_search_through_the_graph_matches_exact_search(retriever, bundle):
    queries = [q for q, _ in corpus_mod.queries(bundle["corpus"], bundle["meta"]["held_out"][:100], "paraphrase", 6)]
    same = sum(retriever.dense(q, 10, ef=200) == retriever.dense(q, 10, exact=True) for q in queries)
    assert same >= 97


def test_unknown_mode_and_empty_results(retriever):
    with pytest.raises(ValueError):
        retriever.search("x", "magic")
    assert retriever.search("zzzzzzzz qqqqqqq", "hybrid") == []
