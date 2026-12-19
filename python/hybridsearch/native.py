"""ctypes bindings for the two native libraries (build/libvsearch and build/liblexical)."""
import ctypes
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXT = "dylib" if sys.platform == "darwin" else "so"
KERNELS = {"scalar": 0, "avx2": 1, "asm": 2}


def _load(name: str):
    directory = pathlib.Path(os.environ.get("HYBRIDSEARCH_LIB_DIR", ROOT / "build"))
    path = directory / f"lib{name}.{EXT}"
    if not path.exists():
        raise OSError(f"{path} not found: run `make build` first")
    return ctypes.CDLL(str(path))


_vs = _load("vsearch")
_f32p, _i32p = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
_vs.vs_create.restype = ctypes.c_void_p
_vs.vs_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
_vs.vs_load.restype = ctypes.c_void_p
_vs.vs_load.argtypes = [ctypes.c_char_p]
_vs.vs_free.argtypes = [ctypes.c_void_p]
_vs.vs_add.argtypes = [ctypes.c_void_p, _f32p, ctypes.c_int]
_vs.vs_search.argtypes = [ctypes.c_void_p, _f32p, ctypes.c_int, ctypes.c_int, _i32p, _f32p]
_vs.vs_search_exact.argtypes = [ctypes.c_void_p, _f32p, ctypes.c_int, _i32p, _f32p]
_vs.vs_size.argtypes = _vs.vs_dim.argtypes = [ctypes.c_void_p]
_vs.vs_distance_count.argtypes = [ctypes.c_void_p]
_vs.vs_distance_count.restype = ctypes.c_uint64
_vs.vs_memory_bytes.argtypes = [ctypes.c_void_p]
_vs.vs_memory_bytes.restype = ctypes.c_size_t
_vs.vs_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
_vs.vs_l2sq.argtypes = [ctypes.c_int, _f32p, _f32p, ctypes.c_size_t]
_vs.vs_l2sq.restype = ctypes.c_float
_vs.vs_benchmark.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
_vs.vs_benchmark.restype = ctypes.c_double


def kernels_available() -> list:
    mask = _vs.vs_kernels_available()
    return [name for name, bit in KERNELS.items() if mask & (1 << bit)]


def set_kernel(name: str):
    if _vs.vs_set_kernel(KERNELS[name]) != 0:
        raise ValueError(f"kernel {name!r} is not available on this machine")


def get_kernel() -> str:
    return {v: k for k, v in KERNELS.items()}[_vs.vs_get_kernel()]


def l2sq(kernel: str, a, b) -> float:
    a, b = np.ascontiguousarray(a, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32)
    return float(_vs.vs_l2sq(KERNELS[kernel], a.ctypes.data_as(_f32p), b.ctypes.data_as(_f32p), len(a)))


def benchmark_kernel(kernel: str, dim: int, iterations: int = 200_000) -> float:
    """Nanoseconds per distance, timed inside the library."""
    return float(_vs.vs_benchmark(KERNELS[kernel], dim, iterations))


class VectorIndex:
    """An HNSW graph over float32 vectors, with exact search for ground truth."""

    def __init__(self, dim: int, m: int = 16, ef_construction: int = 200, seed: int = 1, _handle=None):
        self._h = _handle or _vs.vs_create(dim, m, ef_construction, seed)
        if not self._h:
            raise ValueError("invalid index parameters")
        self.dim = _vs.vs_dim(self._h)

    @classmethod
    def load(cls, path) -> "VectorIndex":
        handle = _vs.vs_load(str(path).encode())
        if not handle:
            raise OSError(f"{path} is missing or not a valid index file")
        return cls(0, _handle=handle)

    def save(self, path):
        if _vs.vs_save(self._h, str(path).encode()) != 0:
            raise OSError(f"could not write {path}")

    def add(self, vectors) -> int:
        v = np.ascontiguousarray(vectors, dtype=np.float32).reshape(-1, self.dim)
        return _vs.vs_add(self._h, v.ctypes.data_as(_f32p), len(v))

    def _query(self, q):
        q = np.ascontiguousarray(q, dtype=np.float32)
        if q.shape != (self.dim,):
            raise ValueError(f"query must have {self.dim} dimensions")
        return q

    def search(self, query, k: int = 10, ef: int = 64):
        """(ids, squared distances), closest first."""
        q, ids, dist = self._query(query), np.empty(k, np.int32), np.empty(k, np.float32)
        n = _vs.vs_search(self._h, q.ctypes.data_as(_f32p), k, ef, ids.ctypes.data_as(_i32p), dist.ctypes.data_as(_f32p))
        return ids[:n], dist[:n]

    def search_exact(self, query, k: int = 10):
        q, ids, dist = self._query(query), np.empty(k, np.int32), np.empty(k, np.float32)
        n = _vs.vs_search_exact(self._h, q.ctypes.data_as(_f32p), k, ids.ctypes.data_as(_i32p), dist.ctypes.data_as(_f32p))
        return ids[:n], dist[:n]

    def __len__(self):
        return _vs.vs_size(self._h)

    @property
    def distance_count(self) -> int:
        return _vs.vs_distance_count(self._h)

    @property
    def memory_bytes(self) -> int:
        return _vs.vs_memory_bytes(self._h)

    def __del__(self):
        if getattr(self, "_h", None):
            _vs.vs_free(self._h)
            self._h = None


_lex = _load("lexical")
_lex.lex_create.restype = ctypes.c_void_p
_lex.lex_create.argtypes = [ctypes.c_double, ctypes.c_double]
_lex.lex_free.argtypes = [ctypes.c_void_p]
_lex.lex_add.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
_lex.lex_size.argtypes = [ctypes.c_void_p]
_lex.lex_search.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, _i32p, ctypes.POINTER(ctypes.c_double)]
_lex.lex_count_tokens.argtypes = [ctypes.c_char_p, ctypes.c_size_t]


def count_tokens(text: str) -> int:
    data = text.encode("utf-8")
    return _lex.lex_count_tokens(data, len(data))


class LexicalIndex:
    """The Rust BM25 inverted index."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self._h = _lex.lex_create(k1, b)

    def add(self, text: str) -> int:
        data = text.encode("utf-8")
        return _lex.lex_add(self._h, data, len(data))

    def search(self, query: str, k: int = 10):
        """(ids, BM25 scores), best first."""
        data, ids, scores = query.encode("utf-8"), np.empty(k, np.int32), np.empty(k, np.float64)
        n = _lex.lex_search(self._h, data, len(data), k, ids.ctypes.data_as(_i32p), scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return ids[:n], scores[:n]

    def __len__(self):
        return _lex.lex_size(self._h)

    def __del__(self):
        if getattr(self, "_h", None):
            _lex.lex_free(self._h)
            self._h = None
