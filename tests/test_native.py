"""The C++ and Rust libraries through their Python bindings."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from hybridsearch import native, retrieval
from hybridsearch.tokenizer import tokenize


def unit(n, dim, seed):
    v = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@settings(max_examples=150, deadline=None)
@given(st.integers(0, 300), st.integers(0, 2 ** 31))
def test_every_kernel_matches_numpy(n, seed):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n).astype(np.float32), rng.normal(size=n).astype(np.float32)
    exact = float(np.sum((a.astype(np.float64) - b) ** 2))
    for kernel in native.kernels_available():
        assert native.l2sq(kernel, a, b) == pytest.approx(exact, rel=1e-4, abs=1e-5)


def test_kernel_switch():
    assert "scalar" in native.kernels_available()
    before = native.get_kernel()
    native.set_kernel("scalar")
    assert native.get_kernel() == "scalar"
    native.set_kernel(before)


def test_exact_search_equals_brute_force_in_numpy():
    v, q = unit(3000, 48, 0), unit(20, 48, 1)
    index = native.VectorIndex(48, 8, 40)
    assert index.add(v) == 0 and len(index) == 3000
    for query in q:
        ids, dist = index.search_exact(query, 10)
        truth = np.argsort(((v - query) ** 2).sum(axis=1), kind="stable")[:10]
        assert ids.tolist() == truth.tolist()
        assert np.allclose(dist, ((v[truth] - query) ** 2).sum(axis=1), atol=1e-5) and np.all(np.diff(dist) >= 0)


def test_graph_search_reaches_high_recall_with_few_comparisons():
    v, q = unit(8000, 32, 2), unit(100, 32, 3)
    index = native.VectorIndex(32, 16, 100)
    index.add(v)
    assert retrieval.ann_recall(index, q, 10, 200) >= 0.98
    low, high = retrieval.ann_recall(index, q, 10, 10), retrieval.ann_recall(index, q, 10, 80)
    assert low < high
    before = index.distance_count
    for query in q:
        index.search(query, 10, 80)
    assert (index.distance_count - before) / len(q) < 8000 / 4            # the exact scan would need 8,000 each


def test_save_load_round_trip(tmp_path):
    v, q = unit(1000, 16, 4), unit(10, 16, 5)
    index = native.VectorIndex(16, 8, 50)
    index.add(v)
    index.save(tmp_path / "x.idx")
    again = native.VectorIndex.load(tmp_path / "x.idx")
    assert len(again) == 1000 and again.dim == 16 and again.memory_bytes == index.memory_bytes
    for query in q:
        a, b = index.search(query, 10, 50), again.search(query, 10, 50)
        assert a[0].tolist() == b[0].tolist() and a[1].tolist() == b[1].tolist()
    (tmp_path / "bad.idx").write_bytes(b"not an index")
    with pytest.raises(OSError):
        native.VectorIndex.load(tmp_path / "bad.idx")


def test_wrong_dimension_is_an_error_not_a_crash():
    index = native.VectorIndex(8)
    index.add(unit(5, 8, 6))
    with pytest.raises(ValueError):
        index.search(np.zeros(9, np.float32))
    with pytest.raises(ValueError):
        native.VectorIndex(0)


def test_bm25_ranks_and_scores():
    index = native.LexicalIndex()
    for doc in ["the quick brown fox", "the lazy dog sleeps", "quick quick quick fox jumps over the lazy dog", "part number ZX-4821 in stock"]:
        index.add(doc)
    ids, scores = index.search("quick fox", 10)
    assert ids.tolist() == [0, 2] and scores[0] > scores[1] > 0
    assert index.search("zx-4821", 5)[0].tolist() == [3]
    assert len(index.search("zebra", 5)[0]) == 0 and len(index) == 4


@settings(max_examples=300, deadline=None)
@given(st.text(max_size=60))
def test_python_and_rust_tokenizers_count_the_same(text):
    """Arbitrary Unicode, including characters whose lower-case form is ASCII-looking in other languages."""
    assert native.count_tokens(text) == len(tokenize(text))


def test_tokenizer_examples():
    assert tokenize("Hello, World! ZX-4821 a_b") == ["hello", "world", "zx", "4821", "a", "b"]
    assert tokenize("naïve café 日本語 x") == ["na", "ve", "caf", "x"]
    assert tokenize("İstanbul K") == ["stanbul", "k"]                    # only ASCII letters are folded; U+0130 is a separator
