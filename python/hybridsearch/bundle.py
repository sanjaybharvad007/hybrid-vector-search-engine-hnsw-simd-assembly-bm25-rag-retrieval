"""Build everything the Go server loads from one directory:

    docs.ndjson       {"id": 0, "text": "..."} per line
    vocab.txt, embeddings.f32, embedder.json     the embedding model
    hnsw.idx          the vector index, in the C++ library's file format
    bundle.json       sizes and parameters

    python -m hybridsearch.bundle artifacts/bundle --docs 20000
"""
import argparse
import json
import pathlib
import time

import numpy as np

from . import corpus as corpus_mod
from . import embed
from .native import VectorIndex
