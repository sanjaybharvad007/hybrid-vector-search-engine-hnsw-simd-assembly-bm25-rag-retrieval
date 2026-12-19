#!/usr/bin/env bash
# Build everything, train a model, start the server, ask it three questions, stop it.
set -euo pipefail
cd "$(dirname "$0")/.."
make build >/dev/null
PYTHONPATH=python python -m hybridsearch.bundle artifacts/bundle --docs 20000 | tail -12
./build/searchd -bundle artifacts/bundle -addr 127.0.0.1:8080 -log artifacts/queries.ndjson &
server=$!
trap 'kill $server 2>/dev/null || true' EXIT
for _ in $(seq 50); do curl -sf 127.0.0.1:8080/health >/dev/null && break; sleep 0.1; done
curl -s 127.0.0.1:8080/health; echo
identifier=$(head -1 artifacts/bundle/docs.ndjson | python -c "import json,sys; print([t for t in json.load(sys.stdin)['text'].split() if any(c.isdigit() for c in t)][0])")
for mode in dense lexical hybrid; do
  echo "--- $mode search for the identifier $identifier"
  curl -s 127.0.0.1:8080/v1/search -d "{\"query\": \"$identifier\", \"mode\": \"$mode\", \"k\": 2}"
done
