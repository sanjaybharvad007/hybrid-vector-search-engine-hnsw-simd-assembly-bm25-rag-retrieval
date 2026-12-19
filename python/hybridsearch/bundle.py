"""Build everything the Go server loads from one directory:

    docs.ndjson       {"id": 0, "text": "..."} per line
    vocab.txt, embeddings.f32, embedder.json     the embedding model
    hnsw.idx          the vector index, in the C++ library's file format
    bundle.json       sizes and parameters

    python -m hybridsearch.bundle artifacts/bundle --docs 20000
"""
import argparse
import json
import pathlib
import time

import numpy as np

from . import corpus as corpus_mod
from . import embed
from .native import VectorIndex


def build(directory, n_docs: int = 20000, seed: int = 0, dim: int = 64, train_pairs: int = 20000, epochs: int = 6, m: int = 16, ef_construction: int = 200, log=print) -> dict:
    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    corpus = corpus_mod.generate(n_docs, seed=seed)
    rng = np.random.default_rng(seed + 1)
    held_out = set(rng.choice(n_docs, size=min(2000, n_docs // 5), replace=False).tolist())      # their queries are for testing only
    train_docs = [i for i in range(n_docs) if i not in held_out]
    picks = rng.choice(train_docs, size=train_pairs)
    pairs = [(q, corpus["docs"][doc]) for q, doc in corpus_mod.queries(corpus, picks, "paraphrase", seed + 2)]
    vocab = embed.build_vocab(corpus["docs"] + [q for q, _ in pairs])
    t0 = time.perf_counter()
    model = embed.train(pairs, vocab, dim=dim, epochs=epochs, seed=seed, log=log)
    train_seconds = time.perf_counter() - t0
    model.save(d)
    with open(d / "docs.ndjson", "w") as f:
        for i, text in enumerate(corpus["docs"]):
            f.write(json.dumps({"id": i, "text": text}) + "\n")
    t0 = time.perf_counter()
    index = VectorIndex(dim, m, ef_construction)
    index.add(model.embed_many(corpus["docs"]))
    build_seconds = time.perf_counter() - t0
    index.save(d / "hnsw.idx")
    meta = {"docs": n_docs, "dim": dim, "words": len(vocab), "m": m, "ef_construction": ef_construction, "seed": seed, "held_out": sorted(held_out),
            "train_seconds": train_seconds, "index_build_seconds": build_seconds, "index_bytes": index.memory_bytes}
    (d / "bundle.json").write_text(json.dumps(meta))
    return {"corpus": corpus, "model": model, "index": index, "meta": meta}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build a search bundle from the synthetic corpus")
    ap.add_argument("directory")
    ap.add_argument("--docs", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = build(args.directory, args.docs, args.seed)
    print(json.dumps({k: v for k, v in out["meta"].items() if k != "held_out"}, indent=1))
