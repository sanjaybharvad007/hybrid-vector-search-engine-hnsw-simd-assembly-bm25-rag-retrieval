"""Turn results/*.json into the figures and the summary table used in the README."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "results" / "figures"
BLUE, ORANGE, AQUA, INK, MUTED, GRID, REF = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6", "#9a9a9a"
MODES = (("dense", "Dense (vectors)", BLUE), ("lexical", "Lexical (BM25)", ORANGE), ("hybrid", "Hybrid (fused)", AQUA))

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "figure.dpi": 130, "savefig.bbox": "tight"})


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def finish(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
    print("wrote", f"results/figures/{name}.png")


def kernels():
    k = load("kernels")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    dims = [r["dim"] for r in k["rows"]]
    for name, label, color in (("scalar", "Scalar C++", REF), ("avx2", "AVX2 intrinsics", BLUE), ("asm", "Hand-written assembly", ORANGE)):
        if name in k["available"]:
            ax.plot(dims, [r[name] / r["dim"] for r in k["rows"]], "o-", color=color, lw=2, label=label, ms=5 if name != "asm" else 3)
    ax.set_xscale("log", base=2); ax.set_xticks(dims, [str(d) for d in dims]); ax.minorticks_off(); ax.set_ylim(0, None)
    ax.set_xlabel("Vector dimensions"); ax.set_ylabel("Nanoseconds per dimension")
    ax.set_title("Cost of one distance", loc="left"); ax.legend(frameon=False)
    finish(fig, "kernels")
