"""All six languages at once: the Go server (linking the C++/assembly and Rust libraries) against the
Python implementation, driven from Python and from the TypeScript client."""
import json
import subprocess
import urllib.error
import urllib.request

import duckdb
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from hybridsearch import corpus as corpus_mod
from hybridsearch.tokenizer import tokenize
from tests.conftest import ROOT


def post(url, path, body):
    request = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    return json.loads(urllib.request.urlopen(request, timeout=10).read())


def sample_queries(bundle, n=40):
    held = bundle["meta"]["held_out"][:n]
    return [(q, kind) for kind in ("paraphrase", "keyword", "mixed") for q, _ in corpus_mod.queries(bundle["corpus"], held, kind, 8)]


def test_server_reports_what_it_loaded(server, bundle):
    health = json.loads(urllib.request.urlopen(server["url"] + "/health").read())
    assert health["documents"] == 4000 and health["dim"] == bundle["model"].dim and health["kernel"] in ("scalar", "avx2", "asm")


def test_go_and_python_compute_the_same_embedding_bit_for_bit(server, bundle):
    """The server never runs PyTorch: it reads two exported files. The vectors must still be identical."""
    for text in bundle["corpus"]["docs"][:60] + ["", "unknownword", "Mixed CASE " + bundle["corpus"]["docs"][0].upper()]:
        got = post(server["url"], "/v1/embed", {"text": text})
        assert got["tokens"] == tokenize(text) and got["known_tokens"] == bundle["model"].known(text)
        assert np.array_equal(np.array(got["vector"], dtype=np.float32), bundle["model"].embed(text)), text


@settings(max_examples=100, deadline=None)
@given(st.text(max_size=40))
def test_go_tokenizer_agrees_on_arbitrary_text(server, text):
    assert post(server["url"], "/v1/embed", {"text": text})["tokens"] == tokenize(text)


def test_server_results_equal_the_python_retriever(server, bundle, retriever):
    """Same libraries, same data, two host languages: every mode must return the same documents in the same order."""
    for query, _ in sample_queries(bundle):
        for mode in ("dense", "lexical", "hybrid"):
            got = [r["id"] for r in post(server["url"], "/v1/search", {"query": query, "mode": mode, "k": 10, "ef": 64})["results"]]
            assert got == retriever.search(query, mode, 10, 64), (mode, query)


def test_results_carry_the_document_text(server, bundle):
    ident = bundle["corpus"]["identifiers"][123]
    top = post(server["url"], "/v1/search", {"query": ident, "mode": "lexical", "k": 1})["results"][0]
    assert top["id"] == 123 and top["text"] == bundle["corpus"]["docs"][123] and top["score"] > 0


def test_bad_requests_are_400(server):
    for body in ({"query": ""}, {"query": "x", "mode": "magic"}, {"query": "x", "k": 1000}):
        with pytest.raises(urllib.error.HTTPError) as error:
            post(server["url"], "/v1/search", body)
        assert error.value.code == 400
