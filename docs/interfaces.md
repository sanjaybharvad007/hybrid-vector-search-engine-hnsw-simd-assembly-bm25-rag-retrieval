# Interfaces and file formats

## libvsearch (C++, `native/vsearch.h`)

| Function | Meaning |
|---|---|
| `vs_create(dim, m, ef_construction, seed)` | new empty index; null if a parameter is invalid |
| `vs_add(index, vectors, n)` | append n vectors (row by row); returns the first new id |
| `vs_search(index, query, k, ef, ids, distances)` | approximate; returns the number of results written |
| `vs_search_exact(index, query, k, ids, distances)` | exact scan |
| `vs_save(index, path)` / `vs_load(path)` | 0 on success / null on any invalid file |
| `vs_size`, `vs_dim`, `vs_memory_bytes`, `vs_distance_count` | counters |
| `vs_kernels_available()`, `vs_set_kernel(k)`, `vs_get_kernel()` | 0 scalar, 1 AVX2 intrinsics, 2 assembly |
| `vs_l2sq(kernel, a, b, n)`, `vs_benchmark(kernel, dim, iterations)` | one distance; nanoseconds per distance |

Distances are squared Euclidean. `distances` may be null.

## liblexical (Rust, `lexical/lexical.h`)

| Function | Meaning |
|---|---|
| `lex_create(k1, b)` / `lex_free(index)` | |
| `lex_add(index, text, len)` | returns the document id, or -1 if the bytes are not UTF-8 |
| `lex_search(index, query, len, k, ids, scores)` | best first; documents scoring 0 are not returned |
| `lex_size(index)`, `lex_count_tokens(text, len)` | |

## HTTP (Go server)

`POST /v1/search`

```json
{"query": "words", "mode": "hybrid", "k": 10, "ef": 64, "include_text": true}
```

`mode` is `dense`, `lexical` or `hybrid` (default). `k` 1 to 100 (default 10), `ef` 1 to 4096 (default 64).

```json
{"mode": "hybrid", "took_ms": 0.126, "results": [{"id": 17, "score": 0.0325, "text": "..."}]}
```

`score` is a squared distance for dense (smaller is better), a BM25 score for lexical and a fused score for
hybrid. 400 for an empty query, an unknown mode or a value out of range.

`POST /v1/embed` `{"text": "..."}` returns `{"vector": [...], "known_tokens": n, "tokens": [...]}`.
`GET /health`, `GET /metrics`.

## Bundle directory

| File | Content |
|---|---|
| `docs.ndjson` | one `{"id": n, "text": "..."}` per line, ids 0, 1, 2, ... in order |
| `vocab.txt` | one word per line; line i is row i of the matrix |
| `embeddings.f32` | words x dim little-endian float32, row by row |
| `embedder.json` | `{"dim": 64, "words": 11839}` |
| `hnsw.idx` | see below |
| `bundle.json` | sizes, parameters, timings, ids of held-out documents |

## Index file (`hnsw.idx`)

Little-endian. 8 bytes `VSHNSW01`; six int32: dim, m, ef_construction, n, entry point, top level; n x dim
float32; then for each node: int32 level, and for each layer 0..level an int32 count followed by that many
int32 neighbour ids.

## Query log

One JSON object per line: `ts` (milliseconds), `mode`, `k`, `ef`, `took_us`, `results` (ids), `query_tokens`.
The query text is not logged.
