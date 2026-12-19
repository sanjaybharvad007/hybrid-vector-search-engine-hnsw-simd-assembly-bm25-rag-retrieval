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


@pytest.fixture(scope="session")
def server(bundle, tmp_path_factory):
    """The Go server, running on the bundle. Skipped if the binary was not built (no Go toolchain)."""
    binary = ROOT / "build" / "searchd"
    if not binary.exists():
        pytest.skip("build/searchd not found: `make server` needs Go")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = tmp_path_factory.mktemp("log") / "queries.ndjson"
    proc = subprocess.Popen([str(binary), "-bundle", str(bundle["directory"]), "-addr", f"127.0.0.1:{port}", "-log", str(log)], stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(200):
        try:
            urllib.request.urlopen(url + "/health", timeout=1)
            break
        except OSError:
            time.sleep(0.05)
    else:
        proc.kill()
        raise RuntimeError("searchd did not start")
    yield {"url": url, "log": log}
    proc.send_signal(signal.SIGTERM)
    proc.wait(10)


@pytest.fixture()
def node():
    binary = shutil.which("node")
    if binary is None:
        pytest.skip("node is not installed")
    version = subprocess.run([binary, "--version"], capture_output=True, text=True).stdout.strip().lstrip("v").split(".")
    if (int(version[0]), int(version[1])) < (22, 18):
        pytest.skip("node 22.18+ is needed to run .ts files directly")
    return binary
