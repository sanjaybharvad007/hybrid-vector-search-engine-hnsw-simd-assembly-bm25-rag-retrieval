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
