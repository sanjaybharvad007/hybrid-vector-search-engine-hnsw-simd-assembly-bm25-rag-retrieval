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
