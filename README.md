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

### Embedding model (`python/hybridsearch/embed.py`)

The mean of learned word vectors, normalised to unit length, trained with an in-batch contrastive loss on
(query, document) pairs. It is the simplest model that can learn that different words mean the same thing.
Words seen fewer than twice get no vector. To make Go and Python agree to the last bit, both sum in double
precision in plain left-to-right order and round to float32 once; NumPy's own `sum` adds pairwise and
differs in the last bit.

### Hybrid search

Each retriever returns its top 50; reciprocal rank fusion gives a document `1 / (60 + rank)` from each list
it appears in. It needs no calibration between BM25 scores and distances, which are on unrelated scales.

### The corpus (`python/hybridsearch/corpus.py`)

3,000 concepts, each with four interchangeable words. A document mentions 12 concepts of one topic, one
word each, plus a unique identifier token. A *paraphrase* query takes six of the document's concepts and,
for each, keeps the document's word with probability 0.3 or else substitutes a synonym. A *keyword* query
is the identifier. A *mixed* query is three paraphrased concepts and the identifier. Test queries are for
2,000 documents whose queries were never used in training.

## Findings

1. **Each method has a blind spot the other does not.** Dense search finds 82% of paraphrased queries and
   0% of identifiers. BM25 finds 100% of identifiers and 62% of paraphrases. Neither number is a tuning
   problem: the identifier has no vector, and the paraphrase shares few words.
2. **Hybrid search removes the blind spots but is not free.** It finds 100% of identifiers and 83% of
   paraphrases. On mixed queries it finds 93% where BM25 alone finds 100%, and its mean reciprocal rank is
   0.56 against 0.96: the right document is in the top ten but lower down, pushed there by dense results
   that match the paraphrased half only.
3. **Fusion can be worse than its better half.** When queries share no words with the document, BM25
   returns fifty confident wrong answers and hybrid recall falls to 0.34 against 0.57 for dense alone. When
   the embedding model is trained on 50,000 pairs, dense reaches 0.97 and hybrid 0.93. Rank fusion treats
   both lists as equally trustworthy, and they are not.
4. **The embedding model is worse than BM25 until it has enough data.** With 1,000 training pairs dense
   recall is 0.19 and with 10,000 it is 0.61, level with BM25's 0.62. In that range hybrid is the better
   choice (0.74 at 10,000 pairs). BM25 needs no training at all.
5. **The graph index trades a little recall for a lot of speed, and the trade is adjustable per query.**
   `ef = 40` gives recall 0.92 at 16,400 queries per second; `ef = 160` gives 0.986 at 5,900. The exact scan
   manages 1,800.
6. **SIMD gives 6 times at small dimensions and under 2 times at large ones.** At 64 and 128 dimensions the
   kernel is compute-bound and AVX2 wins by 6.0 and 6.1 times. From 384 dimensions up the benchmark's
   vectors no longer fit in cache and the gain falls to 2.3, 1.9 and 1.7 times.
7. **Hand-written assembly bought nothing over intrinsics.** The two differ by about 5% or less at every
   dimension in the kernel benchmark. In whole-index measurements they swapped places between two runs
   (assembly about 19% slower in one, 17% to 20% faster in the next), which is the noise of this machine,
   not a difference.
8. **Inside a search the kernel matters about half as much as in isolation.** Switching from scalar to AVX2
   speeds graph search 1.8 to 2.1 times, not 6: the rest of the time goes to following links, the priority
   queues and cache misses on the vectors.
9. **Six languages returned the same answer.** The same 4,500 queries through Python-to-C++/Rust and through
   Go-to-C++/Rust gave identical ranked lists, and the TypeScript client received the same lists over HTTP.

## Results

### Retrieval quality

Mean over three corpora (20,000 documents, 2,000 held-out queries of each kind). Recall@10, with mean
reciprocal rank in brackets.

| Query kind | Dense | Lexical (BM25) | Hybrid |
|---|---|---|---|
| Paraphrase | 0.823 (0.627) | 0.618 (0.510) | 0.829 (0.627) |
| Identifier | 0.000 (0.000) | 1.000 (1.000) | 1.000 (1.000) |
| Mixed | 0.397 (0.212) | 1.000 (0.957) | 0.933 (0.557) |

![Retrieval quality](results/figures/retrieval_quality.png)

Paraphrase queries by how many of the document's own words the query keeps (1,000 queries):

| Words kept | Dense | Lexical | Hybrid |
|---|---|---|---|
| 0% | 0.565 | 0.000 | 0.335 |
| 15% | 0.739 | 0.293 | 0.667 |
| 30% | 0.807 | 0.640 | 0.843 |
| 50% | 0.929 | 0.903 | 0.962 |
| 80% | 0.994 | 0.995 | 0.997 |

Paraphrase queries by how much the embedding model was trained (BM25 is 0.615 throughout):

| Training pairs | Dense | Hybrid |
|---|---|---|
| 1,000 | 0.187 | 0.598 |
| 3,000 | 0.258 | 0.619 |
| 10,000 | 0.608 | 0.736 |
| 20,000 | 0.838 | 0.838 |
| 50,000 | 0.972 | 0.928 |

### Vector index

50,000 document embeddings, 64 dimensions, 1,000 queries, one thread, `M = 16`.

| ef | Recall@10 | Queries per second | Distances per query |
|---|---|---|---|
| 10 | 0.718 | 38,650 | 407 |
| 20 | 0.843 | 25,860 | 578 |
| 40 | 0.921 | 16,431 | 868 |
| 80 | 0.965 | 10,136 | 1,356 |
| 160 | 0.986 | 5,912 | 2,228 |
| 320 | 0.996 | 3,207 | 3,917 |
| exact scan | 1.000 | 1,797 | 50,000 |

![Recall against speed](results/figures/recall_vs_speed.png)

| M | Build time | Link memory per vector | Recall@10 at ef 40 |
|---|---|---|---|
| 8 | 6.4 s | 86 bytes | 0.794 |
| 16 | 10.1 s | 137 bytes | 0.921 |
| 32 | 17.1 s | 239 bytes | 0.964 |

The vectors themselves take 256 bytes each.

### Distance kernels

Nanoseconds per distance, best of five runs, timed inside the library.

| Dimensions | Scalar | AVX2 intrinsics | Assembly | Speed-up |
|---|---|---|---|---|
| 16 | 7.6 | 2.3 | 2.4 | 3.3x |
| 64 | 31.3 | 5.2 | 5.4 | 6.0x |
| 128 | 56.5 | 9.3 | 8.8 | 6.1x |
| 384 | 359.6 | 153.3 | 151.9 | 2.3x |
| 768 | 619.2 | 318.2 | 320.0 | 1.9x |
| 1,536 | 1,075.2 | 630.8 | 630.3 | 1.7x |

![Kernels](results/figures/kernels.png)

Whole searches with each kernel (best of three alternating rounds): exact scan 537, 1,498 and 1,797
queries per second for scalar, AVX2 and assembly; graph search at `ef = 40` 7,939, 14,368 and 16,771.

### The server

20,000 documents, loaded and lexically indexed in 0.15 seconds.

| Check | Result |
|---|---|
| Ranked lists identical, Go server against Python library | 4,500 of 4,500 |
| Embeddings bit-identical, Go against Python | 2,000 of 2,000 |
| Ranked lists identical, through the TypeScript client | 900 of 900 |

Latency inside the server, computed by `sql/query_log.sql` from the query log (1,500 queries per mode):

| Mode | Median | 95th | 99th | Queries with no result |
|---|---|---|---|---|
| Dense | 0.107 ms | 0.197 ms | 0.237 ms | 33% (the identifier queries) |
| Lexical | 0.016 ms | 0.065 ms | 0.082 ms | 0% |
| Hybrid | 0.126 ms | 0.246 ms | 0.295 ms | 0% |

Over HTTP from a Python client on the same two cores: 2,841 hybrid requests per second with one connection
(median 0.36 ms), 3,890 with four, 3,450 with sixteen (99th percentile 15.9 ms).

## What did not work

* **The first corpus made hybrid search look useless.** Paraphrase queries shared no words at all with
  their document. Dense recall was 0.46 and hybrid 0.09, because every BM25 result was wrong by
  construction. Real paraphrases keep some words, so queries now keep each word with probability 0.3; the
  zero-overlap case is still measured and reported (finding 3) rather than dropped.
* **The first corpus was also ambiguous.** With 80 concepts per topic and four-concept queries, many
  documents matched a query equally well and no method could score high. Topics now have 200 concepts and
  queries use six.
* **A test asserted that dense beats BM25 on a model trained on 8,000 pairs, and failed** (0.58 against
  0.72). That was the model, not the test data: finding 4. The test fixture now trains on 20,000 pairs.
* **NumPy and Go disagreed in the last bit of an embedding** until both were made to sum in the same order.
* **The Go server returned `null` for the tokens of an empty string** where Python returned an empty list.
  A property test over arbitrary strings found it on the empty string.
* **A Rust test claimed the second occurrence of a term adds more score than the next six together.** It
  does not (0.375 against 0.538); the test now compares per occurrence.
* **Assembly did not beat the compiler** (finding 7). It stays in the repository because the comparison is
  the result, and because reading it shows what the intrinsics compile to.
* **Throughput does not scale with connections.** Four connections give 1.4 times one, and sixteen give
  less than four. The load generator is Python threads on the same two cores as the server, so this says
  more about the test setup than the server.

## Limitations

* The corpus is synthetic. It isolates one mechanism (synonyms against identifiers) cleanly, which real text
  never does; the absolute recall numbers mean nothing outside it. The direction of each finding is what
  carries over, and each is consistent with published results on real benchmarks (see references).
* The embedding model is a bag of words. It has no word order, no subwords and a fixed vocabulary. A
  transformer encoder with subword tokens would represent an unseen identifier somehow, though usually poorly.
* The index is built once and never deleted from. There is no incremental persistence, no filtering by
  metadata, no quantisation; vectors are full float32.
* Index building is single-threaded.
* One process, one machine. No sharding, no replication.
* Fusion uses fixed, equal weights. Finding 3 is an argument for weighting the lists or learning to route
  queries; neither is implemented.
* Benchmarks ran on two shared cores with noise of about 15% between runs. Differences smaller than that
  (assembly against intrinsics) are not resolved.
* The 384-dimension-and-up kernel numbers measure a benchmark whose data exceeds the cache; a search over a
  small index at those dimensions would see a larger SIMD gain.
* The server has no authentication, no TLS and no rate limiting.

## What was not run

* `Dockerfile` and `.github/workflows/ci.yml`: written, never executed (no Docker daemon, no GitHub).
* **macOS and ARM.** The Makefile has branches for `.dylib`, Mach-O assembly and a scalar-only build on
  non-x86 processors. None of them was exercised. If the build fails on a Mac, that is where to look.
* `npm install` in `sdk/typescript`. The type check used a TypeScript 7.0 compiler installed elsewhere on
  the machine; the tests need no packages.
* A real text corpus and a real embedding model.

Everything else was run, including `scripts/demo.sh`.

## Reproducing

```bash
make build
python experiments/run_all.py     # about 3 minutes on two cores; writes results/*.json
python scripts/report.py          # figures and results/summary.md
```

Single experiments: `python experiments/run_all.py kernels|ann|quality|server`. Quality and agreement
results are deterministic given the seeds; all timings depend on the machine.

## Repository layout

```
native/              C++ and assembly: vsearch.h (C interface), kernels.asm, kernels.cpp, hnsw.cpp, capi.cpp, tests
lexical/             Rust: BM25 index with a C interface (lexical.h), tests
server/              Go: cgo bindings, tokenizer and embedder, fusion, HTTP server, tests
python/hybridsearch/ native.py (ctypes), corpus.py, embed.py, retrieval.py, bundle.py, tokenizer.py
sdk/typescript/      client, unit tests, live end-to-end script
sql/query_log.sql    latency percentiles from the query log
tests/               Python tests, including the cross-language system tests
experiments/run_all.py, scripts/report.py, scripts/demo.sh
docs/                design notes, the C interfaces, the file formats
results/             JSON results, figures, summary
```

## Testing

`make test` runs five test suites, 61 tests in all.

| Suite | Tests | What it covers |
|---|---|---|
| `native/test_vsearch.cpp` | 8 | kernels agree at 17 lengths; exact search; recall rises with ef; all kernels give the same neighbours; save and load; corrupt and truncated files refused; empty index and duplicates; four threads searching at once |
| `lexical` (cargo) | 8 | tokenizer, idf ordering, identifier lookup, one score by hand, tie-breaking, term-frequency saturation, the C interface including invalid UTF-8 |
| `server` (go test, also with `-race`) | 10 | tokenizer against Rust, embedding, fusion by hand, the three modes, bad requests, query log and metrics, concurrent searches, broken bundles |
| `sdk/typescript` (node:test) | 6 | request shape, no request for an empty query, 4xx not retried, 5xx and network errors retried with backoff, attempts reported |
| `tests/` (pytest) | 29 | kernels against NumPy (Hypothesis), exact search against brute force, graph recall, tokenizers on arbitrary Unicode (Hypothesis), corpus, model, fusion, the quality claims as assertions, Go against Python on every mode, bit-identical embeddings, the TypeScript client against the live server, the SQL |

## References

* Y. Malkov, D. Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical
  Navigable Small World graphs", IEEE TPAMI 2018.
* S. Robertson, H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", 2009.
* G. Cormack, C. Clarke, S. Büttcher, "Reciprocal Rank Fusion outperforms Condorcet and individual rank
  learning methods", SIGIR 2009.
* N. Thakur et al., "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval
  Models", NeurIPS 2021. Dense retrievers losing to BM25 outside their training distribution.
* P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", NeurIPS 2020.
* L. Wu et al., "StarSpace: Embed All The Things!", AAAI 2018. Bag-of-words embeddings with a contrastive loss.

## License

MIT
