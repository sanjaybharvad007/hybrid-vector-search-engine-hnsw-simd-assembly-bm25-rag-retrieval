"""Run every measurement reported in the README and write results/*.json.

    python experiments/run_all.py            # everything (about 5 minutes on two cores)
    python experiments/run_all.py kernels    # one experiment

Needs `make build` first. The server experiment also needs Go and, for its last part, Node 22.18+.
"""
import json
import pathlib
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

import duckdb
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from hybridsearch import bundle as bundle_mod                # noqa: E402
from hybridsearch import corpus as corpus_mod                # noqa: E402
from hybridsearch import embed, native, retrieval            # noqa: E402

RESULTS = ROOT / "results"


def save(name, obj):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=1))
    print(f"wrote results/{name}.json", flush=True)


def kernels():
    """One squared distance: scalar C++, AVX2 intrinsics, hand-written assembly."""
    out = {"available": native.kernels_available(), "rows": []}
    for dim in (16, 64, 128, 384, 768, 1536):
        row = {"dim": dim}
        for kernel in out["available"]:
            row[kernel] = native.benchmark_kernel(kernel, dim, max(20_000, 6_000_000 // dim))
        out["rows"].append(row)
        print(row, flush=True)
    save("kernels", out)


def _lexical(docs):
    index = native.LexicalIndex()
    for doc in docs:
        index.add(doc)
    return index


def ann():
    """The graph index against the exact scan, on the embeddings of 50,000 documents."""
    corpus = corpus_mod.generate(50_000, seed=0)
    rng = np.random.default_rng(1)
    pairs = [(q, corpus["docs"][d]) for q, d in corpus_mod.queries(corpus, rng.choice(50_000, 30_000), "paraphrase", 2)]
    model = embed.train(pairs, embed.build_vocab(corpus["docs"] + [q for q, _ in pairs]), epochs=5)
    vectors = model.embed_many(corpus["docs"])
    queries = model.embed_many([q for q, _ in corpus_mod.queries(corpus, rng.choice(50_000, 1000, replace=False), "paraphrase", 3)])
    out = {"vectors": len(vectors), "dim": int(vectors.shape[1]), "queries": len(queries), "ef_sweep": [], "m_sweep": [], "exact": {}}

    def qps(fn):
        t0 = time.perf_counter()
        for q in queries:
            fn(q)
        return len(queries) / (time.perf_counter() - t0)

    for m in (8, 16, 32):
        t0 = time.perf_counter()
        index = native.VectorIndex(vectors.shape[1], m, 200)
        index.add(vectors)
        row = {"m": m, "build_seconds": time.perf_counter() - t0, "bytes_per_vector": index.memory_bytes / len(vectors),
               "link_bytes_per_vector": index.memory_bytes / len(vectors) - 4 * vectors.shape[1], "recall_at_ef_40": retrieval.ann_recall(index, queries, 10, 40)}
        out["m_sweep"].append(row)
        print(row, flush=True)
        if m == 16:
            for ef in (10, 20, 40, 80, 160, 320):
                before = index.distance_count
                speed = qps(lambda q: index.search(q, 10, ef))
                comparisons = (index.distance_count - before) / len(queries)
                out["ef_sweep"].append({"ef": ef, "recall@10": retrieval.ann_recall(index, queries, 10, ef), "queries_per_second": speed, "distances_per_query": comparisons})
                print(out["ef_sweep"][-1], flush=True)
            default = native.get_kernel()
            for kernel in native.kernels_available():
                out["exact"][kernel] = {"queries_per_second": 0.0, "graph_queries_per_second_ef_40": 0.0}
            for _ in range(3):                                  # alternate the kernels and keep each one's best round
                for kernel in native.kernels_available():
                    native.set_kernel(kernel)
                    e = out["exact"][kernel]
                    e["queries_per_second"] = max(e["queries_per_second"], qps(lambda q: index.search_exact(q, 10)))
                    e["graph_queries_per_second_ef_40"] = max(e["graph_queries_per_second_ef_40"], qps(lambda q: index.search(q, 10, 40)))
            native.set_kernel(default)
            print(out["exact"], flush=True)
    save("ann", out)
