package main

// The two native libraries, through cgo. Build them first (`make build` at the repository root).

/*
#cgo CFLAGS: -I${SRCDIR}/../native -I${SRCDIR}/../lexical
#cgo LDFLAGS: -L${SRCDIR}/../build -lvsearch -llexical -Wl,-rpath,${SRCDIR}/../build
#include <stdlib.h>
#include "vsearch.h"
#include "lexical.h"
*/
import "C"

import (
	"errors"
	"unsafe"
)

// VectorIndex is the C++ HNSW index.
type VectorIndex struct{ h *C.vs_index }

func LoadVectorIndex(path string) (*VectorIndex, error) {
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	h := C.vs_load(cpath)
	if h == nil {
		return nil, errors.New("missing or invalid index file: " + path)
	}
	return &VectorIndex{h}, nil
}

func NewVectorIndex(dim, m, efConstruction int) *VectorIndex {
	return &VectorIndex{C.vs_create(C.int(dim), C.int(m), C.int(efConstruction), 1)}
}

func (v *VectorIndex) Add(vectors []float32, n int) {
	C.vs_add(v.h, (*C.float)(unsafe.Pointer(&vectors[0])), C.int(n))
}

func (v *VectorIndex) Save(path string) error {
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	if C.vs_save(v.h, cpath) != 0 {
		return errors.New("could not write " + path)
	}
	return nil
}

func (v *VectorIndex) Dim() int  { return int(C.vs_dim(v.h)) }
func (v *VectorIndex) Size() int { return int(C.vs_size(v.h)) }
func (v *VectorIndex) Close()    { C.vs_free(v.h) }

// Search returns ids and squared distances, closest first. Safe for concurrent use.
func (v *VectorIndex) Search(query []float32, k, ef int) ([]int, []float32) {
	if k <= 0 || len(query) != v.Dim() {
		return nil, nil
	}
	ids, dist := make([]C.int, k), make([]C.float, k)
	n := int(C.vs_search(v.h, (*C.float)(unsafe.Pointer(&query[0])), C.int(k), C.int(ef), &ids[0], &dist[0]))
	outIDs, outDist := make([]int, n), make([]float32, n)
	for i := 0; i < n; i++ {
		outIDs[i], outDist[i] = int(ids[i]), float32(dist[i])
	}
	return outIDs, outDist
}

func KernelName() string {
	return [...]string{"scalar", "avx2", "asm"}[int(C.vs_get_kernel())]
}

// LexicalIndex is the Rust BM25 index.
type LexicalIndex struct{ h *C.lex_index }

func NewLexicalIndex() *LexicalIndex { return &LexicalIndex{C.lex_create(1.2, 0.75)} }

func (l *LexicalIndex) Add(text string) int {
	ctext := C.CString(text)
	defer C.free(unsafe.Pointer(ctext))
	return int(C.lex_add(l.h, ctext, C.size_t(len(text))))
}

func (l *LexicalIndex) Size() int { return int(C.lex_size(l.h)) }
func (l *LexicalIndex) Close()    { C.lex_free(l.h) }

// Search returns ids and BM25 scores, best first. Safe for concurrent use: searching only reads.
func (l *LexicalIndex) Search(query string, k int) ([]int, []float64) {
	if k <= 0 {
		return nil, nil
	}
	cq := C.CString(query)
	defer C.free(unsafe.Pointer(cq))
	ids, scores := make([]C.int, k), make([]C.double, k)
	n := int(C.lex_search(l.h, cq, C.size_t(len(query)), C.int(k), &ids[0], &scores[0]))
	outIDs, outScores := make([]int, n), make([]float64, n)
	for i := 0; i < n; i++ {
		outIDs[i], outScores[i] = int(ids[i]), float64(scores[i])
	}
	return outIDs, outScores
}

func CountTokens(text string) int {
	ctext := C.CString(text)
	defer C.free(unsafe.Pointer(ctext))
	return int(C.lex_count_tokens(ctext, C.size_t(len(text))))
}
