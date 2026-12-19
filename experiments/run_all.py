"""Run every measurement reported in the README and write results/*.json.

    python experiments/run_all.py            # everything (about 5 minutes on two cores)
    python experiments/run_all.py kernels    # one experiment

Needs `make build` first. The server experiment also needs Go and, for its last part, Node 22.18+.
"""
import json
import pathlib
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

import duckdb
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from hybridsearch import bundle as bundle_mod                # noqa: E402
from hybridsearch import corpus as corpus_mod                # noqa: E402
from hybridsearch import embed, native, retrieval            # noqa: E402

RESULTS = ROOT / "results"


def save(name, obj):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=1))
    print(f"wrote results/{name}.json", flush=True)
