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
