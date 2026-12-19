package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
)

// A tiny bundle written by hand: four words on two axes, five documents.
var testWords = []string{"cat", "dog", "kitten", "puppy"}
var testMatrix = []float32{1, 0, 0, 1, 0.9, 0.1, 0.1, 0.9}
var testDocs = []string{"cat cat", "dog", "kitten plays", "puppy and dog", "part ZX-4821 only"}

func writeBundle(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	must := func(err error) {
		if err != nil {
			t.Fatal(err)
		}
	}
	must(os.WriteFile(filepath.Join(dir, "vocab.txt"), []byte(strings.Join(testWords, "\n")+"\n"), 0o644))
	raw := make([]byte, 4*len(testMatrix))
	for i, v := range testMatrix {
		binary.LittleEndian.PutUint32(raw[4*i:], math.Float32bits(v))
	}
	must(os.WriteFile(filepath.Join(dir, "embeddings.f32"), raw, 0o644))
	must(os.WriteFile(filepath.Join(dir, "embedder.json"), []byte(`{"dim": 2, "words": 4}`), 0o644))
	var docs bytes.Buffer
	for i, d := range testDocs {
		line, _ := json.Marshal(map[string]any{"id": i, "text": d})
		docs.Write(append(line, '\n'))
	}
	must(os.WriteFile(filepath.Join(dir, "docs.ndjson"), docs.Bytes(), 0o644))
	embedder, err := LoadEmbedder(dir)
	must(err)
	index := NewVectorIndex(2, 4, 20)
	for _, d := range testDocs {
		v, _ := embedder.Embed(d)
		index.Add(v, 1)
	}
	must(index.Save(filepath.Join(dir, "hnsw.idx")))
	index.Close()
	return dir
}

func testServer(t *testing.T) (*Server, *httptest.Server, *bytes.Buffer) {
	t.Helper()
	engine, err := LoadEngine(writeBundle(t))
	if err != nil {
		t.Fatal(err)
	}
	log := &bytes.Buffer{}
	s := NewServer(engine, log)
	ts := httptest.NewServer(s.Handler())
	t.Cleanup(ts.Close)
	return s, ts, log
}

type reply struct {
	Mode    string
	TookMS  float64 `json:"took_ms"`
	Results []Result
	Error   string
}

func search(t *testing.T, url, body string) (int, reply) {
	t.Helper()
	resp, err := http.Post(url+"/v1/search", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var r reply
	_ = json.NewDecoder(resp.Body).Decode(&r)
	return resp.StatusCode, r
}

func ids(r reply) []int {
	out := []int{}
	for _, x := range r.Results {
		out = append(out, x.ID)
	}
	return out
}

func TestTokenize(t *testing.T) {
	cases := map[string][]string{
		"Hello, World! ZX-4821 a_b": {"hello", "world", "zx", "4821", "a", "b"},
		"naïve café 日本語 x":          {"na", "ve", "caf", "x"},
		"  ...  ":                   nil,
		"":                          nil,
	}
	for text, want := range cases {
		if got := Tokenize(text); !reflect.DeepEqual(got, want) {
			t.Errorf("Tokenize(%q) = %v, want %v", text, got, want)
		}
		if n := CountTokens(text); n != len(want) { // the Rust tokenizer must agree
			t.Errorf("Rust counts %d tokens in %q, Go %d", n, text, len(want))
		}
	}
}

func TestEmbedIsTheNormalisedMean(t *testing.T) {
	e, err := LoadEmbedder(writeBundle(t))
	if err != nil {
		t.Fatal(err)
	}
	v, known := e.Embed("cat dog unknownword")
	want := float32(1 / math.Sqrt(2))
	if known != 2 || math.Abs(float64(v[0]-want)) > 1e-7 || math.Abs(float64(v[1]-want)) > 1e-7 {
		t.Fatalf("got %v (%d known)", v, known)
	}
	if v, known := e.Embed("zzz qqq"); known != 0 || v[0] != 0 || v[1] != 0 {
		t.Fatalf("unknown words must give a zero vector, got %v", v)
	}
}

func TestRRF(t *testing.T) {
	got := RRF(3, []int{7, 8, 9}, []int{9, 7})
	// 7: 1/61 + 1/62; 9: 1/63 + 1/61; 8: 1/62
	if got[0].ID != 7 || got[1].ID != 9 || got[2].ID != 8 {
		t.Fatalf("order %v", got)
	}
	if math.Abs(got[0].Score-(1.0/61+1.0/62)) > 1e-15 {
		t.Fatalf("score %v", got[0].Score)
	}
	if tie := RRF(2, []int{5}, []int{3}); tie[0].ID != 3 || tie[1].ID != 5 {
		t.Fatalf("ties must go to the smaller id: %v", tie)
	}
	if len(RRF(5)) != 0 {
		t.Fatal("no lists, no results")
	}
}

func TestThreeModes(t *testing.T) {
	_, ts, _ := testServer(t)
	// "kitten" is closest in meaning to "cat": dense finds both, lexical only the literal word.
	if code, r := search(t, ts.URL, `{"query": "kitten", "mode": "dense", "k": 2}`); code != 200 || !reflect.DeepEqual(ids(r), []int{2, 0}) {
		t.Fatalf("dense: %d %v", code, ids(r))
	}
	if _, r := search(t, ts.URL, `{"query": "kitten", "mode": "lexical", "k": 5}`); !reflect.DeepEqual(ids(r), []int{2}) {
		t.Fatalf("lexical: %v", ids(r))
	}
	// an identifier the embedding model has never seen: dense returns nothing, lexical and hybrid find it
	if _, r := search(t, ts.URL, `{"query": "zx-4821", "mode": "dense"}`); len(r.Results) != 0 {
		t.Fatalf("dense on an unknown word: %v", ids(r))
	}
	for _, mode := range []string{"lexical", "hybrid"} {
		if _, r := search(t, ts.URL, fmt.Sprintf(`{"query": "zx-4821", "mode": %q}`, mode)); len(r.Results) == 0 || r.Results[0].ID != 4 {
			t.Fatalf("%s: %v", mode, ids(r))
		}
	}
	_, r := search(t, ts.URL, `{"query": "dog"}`) // default mode is hybrid
	if r.Mode != "hybrid" || r.Results[0].ID != 1 || r.Results[0].Text != "dog" || r.TookMS < 0 {
		t.Fatalf("hybrid: %+v", r)
	}
}

func TestIncludeTextCanBeTurnedOff(t *testing.T) {
	_, ts, _ := testServer(t)
	_, r := search(t, ts.URL, `{"query": "dog", "include_text": false}`)
	if len(r.Results) == 0 || r.Results[0].Text != "" {
		t.Fatalf("%+v", r.Results)
	}
}

func TestBadRequests(t *testing.T) {
	_, ts, _ := testServer(t)
	for _, body := range []string{``, `not json`, `{"query": ""}`, `{"query": "   "}`, `{"query": "x", "mode": "magic"}`, `{"query": "x", "k": 101}`, `{"query": "x", "k": -1}`, `{"query": "x", "ef": 100000}`} {
		if code, r := search(t, ts.URL, body); code != 400 || r.Error == "" {
			t.Errorf("body %q: status %d, error %q", body, code, r.Error)
		}
	}
	resp, _ := http.Get(ts.URL + "/v1/search")
	if resp.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("GET: %d", resp.StatusCode)
	}
}

func TestQueryLogAndMetrics(t *testing.T) {
	_, ts, log := testServer(t)
	search(t, ts.URL, `{"query": "dog", "mode": "lexical", "k": 3}`)
	search(t, ts.URL, `{"query": "cat kitten", "mode": "dense"}`)
	search(t, ts.URL, `{"query": "x", "mode": "nope"}`)
	lines := strings.Split(strings.TrimSpace(log.String()), "\n")
	if len(lines) != 2 {
		t.Fatalf("query log has %d lines", len(lines))
	}
	var entry struct {
		Mode        string
		K           int
		TookUS      int64 `json:"took_us"`
		Results     []int
		QueryTokens int `json:"query_tokens"`
	}
	if err := json.Unmarshal([]byte(lines[1]), &entry); err != nil || entry.Mode != "dense" || entry.K != 10 || entry.QueryTokens != 2 || len(entry.Results) == 0 {
		t.Fatalf("%v %+v", err, entry)
	}
	resp, _ := http.Get(ts.URL + "/metrics")
	var buf bytes.Buffer
	_, _ = buf.ReadFrom(resp.Body)
	for _, want := range []string{`search_requests_total{mode="dense"} 1`, `search_requests_total{mode="lexical"} 1`, "search_errors_total 1", "search_documents 5"} {
		if !strings.Contains(buf.String(), want) {
			t.Errorf("metrics lack %q:\n%s", want, buf.String())
		}
	}
}

func TestHealthAndEmbedEndpoints(t *testing.T) {
	_, ts, _ := testServer(t)
	resp, _ := http.Get(ts.URL + "/health")
	var h struct {
		Status    string
		Documents int
		Dim       int
		Kernel    string
	}
	_ = json.NewDecoder(resp.Body).Decode(&h)
	if h.Status != "ok" || h.Documents != 5 || h.Dim != 2 || h.Kernel == "" {
		t.Fatalf("%+v", h)
	}
	resp, _ = http.Post(ts.URL+"/v1/embed", "application/json", strings.NewReader(`{"text": "Cat, DOG"}`))
	var e struct {
		Vector      []float32
		KnownTokens int `json:"known_tokens"`
		Tokens      []string
	}
	_ = json.NewDecoder(resp.Body).Decode(&e)
	if e.KnownTokens != 2 || len(e.Vector) != 2 || !reflect.DeepEqual(e.Tokens, []string{"cat", "dog"}) {
		t.Fatalf("%+v", e)
	}
}

func TestConcurrentSearchesAgree(t *testing.T) {
	s, _, _ := testServer(t)
	want, _ := s.engine.Search("dog puppy", "hybrid", 5, 64)
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 200; i++ {
				got, _ := s.engine.Search("dog puppy", "hybrid", 5, 64)
				if !reflect.DeepEqual(got, want) {
					t.Errorf("got %v, want %v", got, want)
					return
				}
			}
		}()
	}
	wg.Wait()
}

func TestLoadEngineRejectsBrokenBundles(t *testing.T) {
	if _, err := LoadEngine(t.TempDir()); err == nil {
		t.Fatal("an empty directory is not a bundle")
	}
	dir := writeBundle(t)
	_ = os.WriteFile(filepath.Join(dir, "docs.ndjson"), []byte(`{"id": 0, "text": "only one"}`+"\n"), 0o644)
	if _, err := LoadEngine(dir); err == nil || !strings.Contains(err.Error(), "does not match") {
		t.Fatalf("mismatched documents and vectors: %v", err)
	}
	dir = writeBundle(t)
	_ = os.WriteFile(filepath.Join(dir, "embeddings.f32"), []byte{1, 2, 3}, 0o644)
	if _, err := LoadEngine(dir); err == nil {
		t.Fatal("a truncated matrix must be refused")
	}
}
