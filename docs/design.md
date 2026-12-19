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
