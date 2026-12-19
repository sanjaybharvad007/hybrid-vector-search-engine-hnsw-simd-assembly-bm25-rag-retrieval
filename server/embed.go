package main

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Tokenize splits text into maximal runs of ASCII letters and digits, lower-cased. The Rust index and the
// Python package use the same rule; tests compare all three.
func Tokenize(text string) []string {
	var out []string
	start := -1
	lower := []byte(text)
	for i := 0; i < len(lower); i++ {
		c := lower[i]
		if c >= 'A' && c <= 'Z' {
			c += 32
			lower[i] = c
		}
		if (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') {
			if start < 0 {
				start = i
			}
		} else if start >= 0 {
			out = append(out, string(lower[start:i]))
			start = -1
		}
	}
	if start >= 0 {
		out = append(out, string(lower[start:]))
	}
	return out
}

// Embedder turns text into a unit vector: the mean of its known words' vectors. The model is trained in
// Python and exported as a word list and a matrix; nothing else is needed to use it.
type Embedder struct {
	Dim    int
	index  map[string]int
	matrix []float32
}

func LoadEmbedder(dir string) (*Embedder, error) {
	var meta struct{ Dim, Words int }
	raw, err := os.ReadFile(filepath.Join(dir, "embedder.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		return nil, err
	}
	vocab, err := os.ReadFile(filepath.Join(dir, "vocab.txt"))
	if err != nil {
		return nil, err
	}
	words := strings.Split(strings.TrimSuffix(string(vocab), "\n"), "\n")
	data, err := os.ReadFile(filepath.Join(dir, "embeddings.f32"))
	if err != nil {
		return nil, err
	}
	if len(words) != meta.Words || len(data) != 4*meta.Words*meta.Dim || meta.Dim <= 0 {
		return nil, errors.New("embedding files do not match embedder.json")
	}
	e := &Embedder{Dim: meta.Dim, index: make(map[string]int, len(words)), matrix: make([]float32, meta.Words*meta.Dim)}
	for i, w := range words {
		e.index[w] = i
	}
	for i := range e.matrix {
		e.matrix[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
	}
	return e, nil
}

// Embed returns the vector and how many of the text's words were known. With none known the vector is all
// zeros and must not be searched with: it is equally far from everything.
func (e *Embedder) Embed(text string) ([]float32, int) {
	total := make([]float64, e.Dim)
	known := 0
	for _, token := range Tokenize(text) {
		row, ok := e.index[token]
		if !ok {
			continue
		}
		known++
		for j := 0; j < e.Dim; j++ {
			total[j] += float64(e.matrix[row*e.Dim+j])
		}
	}
	out := make([]float32, e.Dim)
	if known == 0 {
		return out, 0
	}
	squares := 0.0
	for j := range total {
		total[j] /= float64(known)
		squares += total[j] * total[j]
	}
	if squares == 0 {
		return out, known
	}
	norm := math.Sqrt(squares)
	for j := range total {
		out[j] = float32(total[j] / norm)
	}
	return out, known
}

// Fused is one document after reciprocal rank fusion.
type Fused struct {
	ID    int
	Score float64
}

// RRF merges ranked lists: a document scores the sum of 1/(60+rank) over the lists it appears in.
// Best first; ties by smaller id.
func RRF(k int, rankings ...[]int) []Fused {
	scores := map[int]float64{}
	for _, ranking := range rankings {
		for rank, id := range ranking {
			scores[id] += 1.0 / float64(60+rank+1)
		}
	}
	out := make([]Fused, 0, len(scores))
	for id, s := range scores {
		out = append(out, Fused{id, s})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Score != out[j].Score {
			return out[i].Score > out[j].Score
		}
		return out[i].ID < out[j].ID
	})
	if len(out) > k {
		out = out[:k]
	}
	return out
}
