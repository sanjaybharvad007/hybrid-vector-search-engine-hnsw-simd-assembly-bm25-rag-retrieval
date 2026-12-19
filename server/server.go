package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Engine holds everything loaded from a bundle directory.
type Engine struct {
	Docs     []string
	Embedder *Embedder
	Vectors  *VectorIndex
	Lexical  *LexicalIndex
}

// LoadEngine reads a bundle written by `python -m hybridsearch.bundle`.
func LoadEngine(dir string) (*Engine, error) {
	embedder, err := LoadEmbedder(dir)
	if err != nil {
		return nil, fmt.Errorf("embedder: %w", err)
	}
	vectors, err := LoadVectorIndex(filepath.Join(dir, "hnsw.idx"))
	if err != nil {
		return nil, err
	}
	f, err := os.Open(filepath.Join(dir, "docs.ndjson"))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	e := &Engine{Embedder: embedder, Vectors: vectors, Lexical: NewLexicalIndex()}
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 1<<20), 1<<24)
	for scanner.Scan() {
		var doc struct {
			ID   int
			Text string
		}
		if err := json.Unmarshal(scanner.Bytes(), &doc); err != nil {
			return nil, fmt.Errorf("docs.ndjson line %d: %w", len(e.Docs)+1, err)
		}
		if doc.ID != len(e.Docs) {
			return nil, fmt.Errorf("docs.ndjson: expected id %d, found %d", len(e.Docs), doc.ID)
		}
		e.Docs = append(e.Docs, doc.Text)
		e.Lexical.Add(doc.Text)
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if vectors.Size() != len(e.Docs) || vectors.Dim() != embedder.Dim {
		return nil, errors.New("the vector index does not match the documents or the embedding model")
	}
	return e, nil
}

// Result is one hit. Score is a squared distance (dense: smaller is better), a BM25 score (lexical) or a
// fused score (hybrid); they are not comparable across modes.
type Result struct {
	ID    int     `json:"id"`
	Score float64 `json:"score"`
	Text  string  `json:"text,omitempty"`
}

const candidates = 50 // how many each retriever contributes to the fusion

func (e *Engine) dense(query string, k, ef int) ([]int, []float32) {
	vector, known := e.Embedder.Embed(query)
	if known == 0 {
		return nil, nil
	}
	return e.Vectors.Search(vector, k, ef)
}

// Search runs one query in one mode.
func (e *Engine) Search(query, mode string, k, ef int) ([]Result, error) {
	var out []Result
	switch mode {
	case "dense":
		ids, dist := e.dense(query, k, ef)
		for i, id := range ids {
			out = append(out, Result{ID: id, Score: float64(dist[i])})
		}
	case "lexical":
		ids, scores := e.Lexical.Search(query, k)
		for i, id := range ids {
			out = append(out, Result{ID: id, Score: scores[i]})
		}
	case "hybrid":
		n := max(candidates, k)
		d, _ := e.dense(query, n, max(ef, n))
		l, _ := e.Lexical.Search(query, n)
		for _, f := range RRF(k, d, l) {
			out = append(out, Result{ID: f.ID, Score: f.Score})
		}
	default:
		return nil, fmt.Errorf("unknown mode %q: use dense, lexical or hybrid", mode)
	}
	return out, nil
}

// Server is the HTTP layer.
type Server struct {
	engine    *Engine
	log       io.Writer
	logMu     sync.Mutex
	mu        sync.Mutex
	requests  map[string]int64 // by mode
	latencyUS map[string]int64
	errors    atomic.Int64
}

func NewServer(engine *Engine, queryLog io.Writer) *Server {
	return &Server{engine: engine, log: queryLog, requests: map[string]int64{}, latencyUS: map[string]int64{}}
}

type searchRequest struct {
	Query string `json:"query"`
	K     int    `json:"k"`
	Mode  string `json:"mode"`
	EF    int    `json:"ef"`
	Text  *bool  `json:"include_text"`
}

func (s *Server) fail(w http.ResponseWriter, code int, message string) {
	s.errors.Add(1)
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": message})
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/search", s.handleSearch)
	mux.HandleFunc("/v1/embed", s.handleEmbed)
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"status": "ok", "documents": len(s.engine.Docs), "dim": s.engine.Embedder.Dim, "kernel": KernelName()})
	})
	mux.HandleFunc("/metrics", s.handleMetrics)
	return mux
}

func (s *Server) handleSearch(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		s.fail(w, http.StatusMethodNotAllowed, "POST only")
		return
	}
	var req searchRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req); err != nil {
		s.fail(w, http.StatusBadRequest, "body must be JSON: "+err.Error())
		return
	}
	if strings.TrimSpace(req.Query) == "" {
		s.fail(w, http.StatusBadRequest, "query must not be empty")
		return
	}
	if req.K == 0 {
		req.K = 10
	}
	if req.EF == 0 {
		req.EF = 64
	}
	if req.Mode == "" {
		req.Mode = "hybrid"
	}
	if req.K < 1 || req.K > 100 || req.EF < 1 || req.EF > 4096 {
		s.fail(w, http.StatusBadRequest, "k must be 1..100 and ef 1..4096")
		return
	}
	began := time.Now()
	results, err := s.engine.Search(req.Query, req.Mode, req.K, req.EF)
	if err != nil {
		s.fail(w, http.StatusBadRequest, err.Error())
		return
	}
	took := time.Since(began)
	if req.Text == nil || *req.Text {
		for i := range results {
			results[i].Text = s.engine.Docs[results[i].ID]
		}
	}
	if results == nil {
		results = []Result{}
	}
	s.mu.Lock()
	s.requests[req.Mode]++
	s.latencyUS[req.Mode] += took.Microseconds()
	s.mu.Unlock()
	if s.log != nil {
		ids := make([]int, len(results))
		for i, r := range results {
			ids[i] = r.ID
		}
		line, _ := json.Marshal(map[string]any{"ts": began.UnixMilli(), "mode": req.Mode, "k": req.K, "ef": req.EF, "took_us": took.Microseconds(), "results": ids, "query_tokens": len(Tokenize(req.Query))})
		s.logMu.Lock()
		_, _ = s.log.Write(append(line, '\n'))
		s.logMu.Unlock()
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{"mode": req.Mode, "took_ms": float64(took.Microseconds()) / 1000, "results": results})
}

func (s *Server) handleEmbed(w http.ResponseWriter, r *http.Request) {
	var req struct{ Text string }
	if r.Method != http.MethodPost || json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req) != nil {
		s.fail(w, http.StatusBadRequest, "POST a JSON body with a text field")
		return
	}
	vector, known := s.engine.Embedder.Embed(req.Text)
	w.Header().Set("Content-Type", "application/json")
	tokens := Tokenize(req.Text)
	if tokens == nil {
		tokens = []string{} // JSON [] rather than null
	}
	_ = json.NewEncoder(w).Encode(map[string]any{"vector": vector, "known_tokens": known, "tokens": tokens})
}

func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	var b strings.Builder
	s.mu.Lock()
	modes := make([]string, 0, len(s.requests))
	for m := range s.requests {
		modes = append(modes, m)
	}
	sort.Strings(modes)
	b.WriteString("# TYPE search_requests_total counter\n")
	for _, m := range modes {
		fmt.Fprintf(&b, "search_requests_total{mode=%q} %d\n", m, s.requests[m])
	}
	b.WriteString("# TYPE search_latency_microseconds_total counter\n")
	for _, m := range modes {
		fmt.Fprintf(&b, "search_latency_microseconds_total{mode=%q} %d\n", m, s.latencyUS[m])
	}
	s.mu.Unlock()
	fmt.Fprintf(&b, "# TYPE search_errors_total counter\nsearch_errors_total %d\n# TYPE search_documents gauge\nsearch_documents %d\n", s.errors.Load(), len(s.engine.Docs))
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	_, _ = io.WriteString(w, b.String())
}
