# Hybrid Vector Search Engine for RAG Retrieval: HNSW in C++ with AVX2 and Hand-Written Assembly Kernels, BM25 in Rust, Go Server, Trained Embeddings

The retrieval half of a retrieval-augmented generation (RAG) system, built from the metal up in eight
languages, each doing the job it is suited to:

| Layer | Language | What it is |
|---|---|---|
| Distance kernel | x86-64 assembly (NASM) | squared distance with AVX2 and FMA, written by hand |
| Vector index | C++17 | HNSW graph, exact scan, save and load, behind a C interface |
| Lexical index | Rust | BM25 inverted index, behind a C interface |
| Server | Go | links both native libraries through cgo; dense, lexical and hybrid search over HTTP |
| Model and evaluation | Python (PyTorch, NumPy) | trains the embedding model, binds both libraries with ctypes, measures everything |
| Client | TypeScript | typed client with timeout and retries |
| Analysis | SQL (DuckDB) | latency percentiles from the server's query log |
| Build | Make and Bash | one entry point for six toolchains |

The question it answers with measurements: **when does vector search beat keyword search, when does it lose,
and does combining them help?** The corpus is synthetic and built so that the answer is checkable: every
query was made from one known document, so relevance is exact.

Every number below was measured by running the code in this repository. What could **not** be run where
this was built is listed under [What was not run](#what-was-not-run); the short version is Docker, GitHub
Actions, and anything on a Mac or an ARM processor.

## Results in one table

| Question | Measured answer |
|---|---|
| Does vector search find a paraphrased query? | Recall@10 of 0.82, against 0.62 for BM25, on 2,000 queries for documents held out of training (three corpora of 20,000 documents). |
| Does it find an exact identifier, like a part number? | Never: recall 0.00. The identifier is not in the model's vocabulary. BM25: 1.00. |
| Does hybrid search fix that? | Yes for identifiers (1.00). On paraphrases it matches dense (0.83). On mixed queries it reaches 0.93, where BM25 alone gets 1.00. |
| Is hybrid always at least as good as its best half? | No. With zero word overlap dense gets 0.57 and hybrid 0.34; with a well-trained model dense gets 0.97 and hybrid 0.93. Fusion averages a good ranking with a bad one. |
| How much does the graph index save? | At recall 0.92 it compares the query with 868 of 50,000 vectors and answers 16,400 queries per second on one thread, 9 times the exact scan. |
| How much does SIMD save? | 6.0 times at 64 dimensions (5.2 ns against 31.3 ns per distance). Only 1.7 times at 1,536 dimensions, where memory is the limit. |
| Is hand-written assembly faster than compiler intrinsics? | No. 5.4 ns against 5.2 ns at 64 dimensions, and within run-to-run noise at every size. |
| Do the Go server and the Python library agree? | On all 4,500 queries tried, document for document. Embeddings computed in Go and Python are bit-identical on 2,000 texts. The TypeScript client agreed on 900 of 900. |
| How fast is a query on the server? | Median 0.13 ms and 99th percentile 0.30 ms for hybrid search inside the server; 0.36 ms seen by a client over HTTP. |

## Contents

1. [Architecture](#architecture)
2. [Technologies](#technologies)
3. [Quick start](#quick-start)
4. [How each part works](#how-each-part-works)
5. [Findings](#findings)
6. [Results](#results)
7. [What did not work](#what-did-not-work)
8. [Limitations](#limitations)
9. [What was not run](#what-was-not-run)
10. [Reproducing](#reproducing)
11. [Repository layout](#repository-layout)
12. [Testing](#testing)
13. [References](#references)

## Architecture

```
                        build time (Python)                                  query time (Go)

  documents ──► train embedding model (PyTorch) ──► vocab.txt + embeddings.f32 ──┐
       │                                                                         ▼
       ├──► embed documents ──► C++ HNSW index ──► hnsw.idx ──────────►  searchd  ◄── HTTP ── TypeScript client
       │                        (assembly / AVX2 kernel)                 │  │  │
       └──► docs.ndjson ─────────────────────────────────────────────────┘  │  └─► query log (NDJSON) ──► SQL
                                                                            │
                                    Go embeds the query itself, then calls:  ├─► libvsearch (C++)   dense
                                                                            ├─► liblexical (Rust)  BM25
                                                                            └─► reciprocal rank fusion
```

The server never runs an ML framework. The embedding model is the mean of learned word vectors, so it
exports as a word list and a matrix, and Go computes query embeddings from those two files.

## Technologies

Run and tested here:

| Technology | Role |
|---|---|
| C++17 (g++) | HNSW index and exact search |
| x86-64 assembly (NASM) | the AVX2 + FMA distance kernel |
| AVX2 / FMA intrinsics | the same kernel through the compiler, for comparison |
| Rust (cargo, standard library only) | BM25 index as a `cdylib` |
| C ABI / FFI | one interface used from Python (ctypes) and Go (cgo) |
| Go (`net/http`, cgo) | the search server |
| Python 3 | training, bindings, evaluation, experiments |
| PyTorch | contrastive training of the embedding model |
| NumPy | vectors and ground truth |
| TypeScript on Node.js 22 | client, run directly by Node; type-checked with `tsc` |
| SQL on DuckDB | query-log analysis |
| NDJSON | documents and the query log |
| Prometheus text format | the server's `/metrics` |
| pytest + Hypothesis | 29 Python tests, including property tests across languages |
| Go `testing` with the race detector, `cargo test`, `node:test`, a C++ test program | 10 + 8 + 6 + 8 tests |
| Make, Bash | build and demo |
| Matplotlib | figures |

Written but not run: Docker, GitHub Actions.

## Quick start

Needs g++, nasm, Rust, Go, Python 3.10+ and (for the client) Node 22.18+.

```bash
pip install -r requirements.txt
make build            # C++ and assembly, Rust, Go
make test             # every test suite in every language
bash scripts/demo.sh  # train a model on 20,000 documents, start the server, run three searches
```

```bash
curl -s localhost:8080/v1/search -d '{"query": "pke336910x0", "mode": "hybrid", "k": 3}'
```

```python
from hybridsearch import bundle, native, retrieval
built = bundle.build("artifacts/bundle", n_docs=20000)
lexical = native.LexicalIndex()
for doc in built["corpus"]["docs"]:
    lexical.add(doc)
search = retrieval.Retriever(built["model"], built["index"], lexical)
search.search("some query words", mode="hybrid", k=10)
```

```ts
import { SearchClient } from "./sdk/typescript/src/index.ts";
const client = new SearchClient({ baseUrl: "http://localhost:8080" });
const { results } = await client.search("some query words", { mode: "hybrid", k: 10 });
```

**On a Mac with Apple Silicon** the assembly and AVX2 kernels cannot run; the Makefile detects the
processor and builds the library with the scalar kernel only. That path was written but not tested.

## How each part works

### Distance kernels (`native/kernels.asm`, `native/kernels.cpp`)

Search time is dominated by one operation, the squared distance between two float arrays. There are three
versions: a plain loop (compiled with auto-vectorisation switched off, so that it is an honest baseline),
AVX2 intrinsics, and the same algorithm written directly in assembly. Both SIMD versions process 16 floats
per iteration into two accumulators, because a fused multiply-add takes about four cycles and a single
accumulator would make each one wait for the last. The kernel is chosen at run time from what the CPU
supports, and a test checks that all three agree at 17 lengths that exercise the 16-wide loop, the 8-wide
step and the one-at-a-time tail.

### Vector index (`native/hnsw.cpp`)

HNSW (Malkov and Yashunin): a layered graph where each vector links to nearby vectors. A search walks
downhill from an entry point on the sparse top layers, then runs a best-first search on the bottom layer
keeping the `ef` closest nodes seen. Neighbours are chosen with the paper's heuristic (skip a candidate
that is closer to an already chosen neighbour than to the new point), which keeps links pointing in
different directions. Searches are safe from many threads at once; "visited" marks are per thread.

The saved file is validated on load: a wrong header, a truncated file or a neighbour id outside the index
makes `vs_load` return null instead of producing a wild pointer later.

### Lexical index (`lexical/src/lib.rs`)

BM25 over an inverted index: term to list of (document, count). A query touches only the documents
containing its terms. Scores follow the standard formula with `k1 = 1.2`, `b = 0.75`; a test checks one
score against the formula worked by hand.

### One tokenizer, three implementations

Rust indexes text, Go embeds queries, Python trains the model. All three must split text identically or
the same query means different things in different places. The rule is deliberately small: maximal runs of
ASCII letters and digits, lower-cased; every other byte separates. Property tests feed arbitrary Unicode to
all three and compare.
