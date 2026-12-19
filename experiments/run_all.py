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


def quality():
    """Which retrieval method finds the document, by kind of query. Queries are for documents held out of training."""
    out = {"seeds": [], "overlap_sweep": [], "training_sweep": []}
    for seed in (0, 1, 2):
        built = bundle_mod.build(tempfile.mkdtemp(), 20_000, seed=seed, log=lambda s: None)
        corpus, held = built["corpus"], built["meta"]["held_out"]
        r = retrieval.Retriever(built["model"], built["index"], _lexical(corpus["docs"]))
        row = {"seed": seed, "docs": 20_000, "queries_per_kind": len(held), "vocabulary": len(built["model"].vocab)}
        for kind in ("paraphrase", "keyword", "mixed"):
            labelled = corpus_mod.queries(corpus, held, kind, seed + 10)
            row[kind] = {mode: retrieval.evaluate(lambda q: r.search(q, mode), labelled) for mode in ("dense", "lexical", "hybrid")}
        out["seeds"].append(row)
        print(seed, {k: {m: round(v["recall@10"], 3) for m, v in row[k].items()} for k in ("paraphrase", "keyword", "mixed")}, flush=True)
        if seed == 0:
            rng = np.random.default_rng(5)
            for keep in (0.0, 0.15, 0.3, 0.5, 0.8):            # how much of the document's own wording the query keeps
                labelled = [(corpus_mod.paraphrase(corpus, d, rng, keep=keep), d) for d in held[:1000]]
                out["overlap_sweep"].append({"words_kept": keep, **{mode: retrieval.evaluate(lambda q: r.search(q, mode), labelled)["recall@10"] for mode in ("dense", "lexical", "hybrid")}})
                print(out["overlap_sweep"][-1], flush=True)
            train_docs = [i for i in range(20_000) if i not in set(held)]
            labelled = corpus_mod.queries(corpus, held[:1000], "paraphrase", 10)
            for n_pairs in (1000, 3000, 10_000, 20_000, 50_000):  # how much training the embedding model needs
                picks = np.random.default_rng(1).choice(train_docs, size=n_pairs)
                pairs = [(q, corpus["docs"][d]) for q, d in corpus_mod.queries(corpus, picks, "paraphrase", 2)]
                model = embed.train(pairs, embed.build_vocab(corpus["docs"] + [q for q, _ in pairs]), epochs=6)
                index = native.VectorIndex(model.dim)
                index.add(model.embed_many(corpus["docs"]))
                rr = retrieval.Retriever(model, index, r.lexical)
                out["training_sweep"].append({"pairs": n_pairs, "dense": retrieval.evaluate(lambda q: rr.search(q, "dense"), labelled)["recall@10"],
                                              "hybrid": retrieval.evaluate(lambda q: rr.search(q, "hybrid"), labelled)["recall@10"],
                                              "lexical": retrieval.evaluate(lambda q: rr.search(q, "lexical"), labelled)["recall@10"]})
                print(out["training_sweep"][-1], flush=True)
    save("quality", out)


def server():
    """The Go server end to end: agreement with Python, latency by mode from the query log (SQL), throughput."""
    binary = ROOT / "build" / "searchd"
    if not binary.exists():
        print("build/searchd not found; skipped")
        return
    tmp = pathlib.Path(tempfile.mkdtemp())
    built = bundle_mod.build(tmp / "bundle", 20_000, log=lambda s: None)
    corpus, held = built["corpus"], built["meta"]["held_out"]
    r = retrieval.Retriever(built["model"], built["index"], _lexical(corpus["docs"]))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    t0 = time.perf_counter()
    proc = subprocess.Popen([str(binary), "-bundle", str(tmp / "bundle"), "-addr", f"127.0.0.1:{port}", "-log", str(tmp / "queries.ndjson")], stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    while True:
        try:
            health = json.loads(urllib.request.urlopen(url + "/health", timeout=1).read())
            break
        except OSError:
            time.sleep(0.02)
    out = {"documents": health["documents"], "kernel": health["kernel"], "startup_seconds": time.perf_counter() - t0}

    def post(path, body):
        request = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
        return json.loads(urllib.request.urlopen(request, timeout=10).read())

    queries = [(q, mode) for kind in ("paraphrase", "keyword", "mixed") for q, _ in corpus_mod.queries(corpus, held[:500], kind, 4) for mode in ("dense", "lexical", "hybrid")]
    same = sum([x["id"] for x in post("/v1/search", {"query": q, "mode": mode, "include_text": False})["results"]] == r.search(q, mode) for q, mode in queries)
    out["agreement_go_vs_python"] = {"queries": len(queries), "identical_result_lists": int(same)}
    texts = corpus["docs"][:2000]
    out["embedding_agreement"] = {"texts": len(texts), "bit_identical": int(sum(np.array_equal(np.array(post("/v1/embed", {"text": t})["vector"], dtype=np.float32), built["model"].embed(t)) for t in texts))}
    print(out, flush=True)

    sql = (ROOT / "sql" / "query_log.sql").read_text().replace("{log}", str(tmp / "queries.ndjson"))
    out["latency_from_query_log"] = [dict(zip(("mode", "queries", "p50_ms", "p95_ms", "p99_ms", "mean_results", "empty_share"), row)) for row in duckdb.connect().execute(sql).fetchall()]
    print(out["latency_from_query_log"], flush=True)

    out["throughput"] = []
    hybrid = [q for q, mode in queries if mode == "hybrid"]
    for clients in (1, 4, 16):
        latencies, lock = [], threading.Lock()

        def worker(part):
            mine = []
            for q in part:
                t = time.perf_counter()
                post("/v1/search", {"query": q, "mode": "hybrid", "include_text": False})
                mine.append(time.perf_counter() - t)
            with lock:
                latencies.extend(mine)
        threads = [threading.Thread(target=worker, args=(hybrid[i::clients],)) for i in range(clients)]
        t0 = time.perf_counter()
        [t.start() for t in threads], [t.join() for t in threads]
        elapsed = time.perf_counter() - t0
        ms = 1000 * np.array(latencies)
        out["throughput"].append({"clients": clients, "requests": len(ms), "requests_per_second": len(ms) / elapsed, "p50_ms": float(np.percentile(ms, 50)), "p99_ms": float(np.percentile(ms, 99))})
        print(out["throughput"][-1], flush=True)

    node = shutil.which("node")
    if node:
        sample = [{"query": q, "mode": mode} for q, mode in queries[:900]]
        (tmp / "queries.json").write_text(json.dumps(sample))
        got = json.loads(subprocess.run([node, "test/e2e.ts", url, str(tmp / "queries.json")], cwd=ROOT / "sdk" / "typescript", capture_output=True, text=True, check=True).stdout)
        out["agreement_typescript_vs_python"] = {"queries": len(sample), "identical_result_lists": int(sum(g == r.search(s["query"], s["mode"]) for g, s in zip(got["results"], sample)))}
        print(out["agreement_typescript_vs_python"], flush=True)
    proc.send_signal(signal.SIGTERM)
    proc.wait(10)
    shutil.rmtree(tmp)
    save("server", out)


EXPERIMENTS = {"kernels": kernels, "ann": ann, "quality": quality, "server": server}

if __name__ == "__main__":
    for name in sys.argv[1:] or list(EXPERIMENTS):
        t0 = time.time()
        print(f"== {name}", flush=True)
        EXPERIMENTS[name]()
        print(f"   {time.time() - t0:.0f} s", flush=True)
