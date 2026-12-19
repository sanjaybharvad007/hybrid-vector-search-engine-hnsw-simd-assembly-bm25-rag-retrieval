import pathlib
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
EXT = "dylib" if sys.platform == "darwin" else "so"

if not (ROOT / "build" / f"libvsearch.{EXT}").exists() or not (ROOT / "build" / f"liblexical.{EXT}").exists():
    raise pytest.UsageError("the native libraries are not built: run `make build` first")


@pytest.fixture(scope="session")
def bundle(tmp_path_factory):
    """A small trained bundle (4,000 documents) shared by the tests that need a real model and index."""
    from hybridsearch import bundle as bundle_mod
    directory = tmp_path_factory.mktemp("bundle")
    out = bundle_mod.build(directory, n_docs=4000, train_pairs=20000, epochs=5, ef_construction=100, log=lambda s: None)
    out["directory"] = directory
    return out


@pytest.fixture(scope="session")
def retriever(bundle):
    from hybridsearch import native, retrieval
    lexical = native.LexicalIndex()
    for doc in bundle["corpus"]["docs"]:
        lexical.add(doc)
    return retrieval.Retriever(bundle["model"], bundle["index"], lexical)
