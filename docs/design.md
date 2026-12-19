# Design notes

## Why these languages in these places

The split follows where each cost is paid.

* The **distance kernel** runs hundreds of times per query and is all arithmetic. It is the one place where
  instruction selection matters, so it exists in assembly and in intrinsics, and the two are compared.
* The **graph index** is pointer-chasing over arrays with a strict memory layout: C++.
* The **inverted index** is hash maps, strings and sorting with no room for memory errors on untrusted
  text: Rust, and its tests include invalid UTF-8 arriving through the C interface.
* The **server** is concurrency and I/O: Go, which calls both libraries through cgo.
* **Training and evaluation** need tensors and fast iteration: Python.
* The **client** runs where callers are: TypeScript.

Nothing crosses a language boundary except through a C function or an HTTP request, and every boundary has
a test that compares the two sides on the same inputs.

## Why a C interface and not bindings per language

One header per library (`vsearch.h`, `lexical.h`) is the contract. Python loads it with ctypes and Go with
cgo; neither needs generated code, and a third caller would need only the header. The cost is that
ownership is manual: every `*_create` has a `*_free`, callers pass buffers with room for `k` results, and
the libraries never keep a pointer the caller passed.

## Thread safety

Adding to an index is single-threaded. Searching is read-only on shared state and safe from any number of
threads: the vector index keeps its "visited" marks in thread-local storage and its statistics in an atomic
counter, and the BM25 search borrows the index immutably. Go's race detector and a four-thread C++ test
both exercise this.

## Why the query is embedded in Go

Calling a Python model server for every query would add a network hop and a second process to keep alive.
Because the model is a lookup and a mean, exporting it is two files. The price is a second implementation
that must match the first exactly; the test compares 2,000 embeddings bit for bit, and the tokenizer on
arbitrary strings.

## What fusion assumes

Reciprocal rank fusion assumes each list is roughly equally likely to have the right answer near the top.
The experiments show both sides of that: it rescues identifier queries completely, and it drags down a
strong dense ranking when BM25 has nothing but confident mistakes. A production system would weight the
lists by query type or by each retriever's score margin.

## Reproducibility

Index construction is deterministic given the seed and the insertion order, so the Go server (which loads
the index file Python wrote) and Python (which holds the index in memory) search the same graph. That is
what makes "identical ranked lists" a meaningful test rather than a lucky one.
