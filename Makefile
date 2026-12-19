# One entry point for six toolchains. `make build` then `make test`.
OS := $(shell uname -s)
EXT := $(if $(filter Darwin,$(OS)),dylib,so)

.PHONY: build native lexical server test bundle serve experiments report clean

build: native lexical server

native:                      ## C++ and assembly -> build/libvsearch
	$(MAKE) -C native all

lexical:                     ## Rust -> build/liblexical
	cd lexical && cargo build --release
	mkdir -p build && cp lexical/target/release/liblexical.$(EXT) build/

server: native lexical       ## Go (cgo) -> build/searchd
	cd server && go build -o ../build/searchd .

test: build
	$(MAKE) -C native test
	cd lexical && cargo test --release
	cd server && go vet ./... && go test ./...
	cd sdk/typescript && node --test test/*.test.ts
	python -m pytest -q

bundle: build                ## train the embedding model and build the indexes for 20,000 documents
	PYTHONPATH=python python -m hybridsearch.bundle artifacts/bundle --docs 20000

serve: bundle
	./build/searchd -bundle artifacts/bundle -addr 127.0.0.1:8080 -log artifacts/queries.ndjson

experiments: build
	python experiments/run_all.py

report:
	python scripts/report.py

clean:
	rm -rf build artifacts lexical/target
