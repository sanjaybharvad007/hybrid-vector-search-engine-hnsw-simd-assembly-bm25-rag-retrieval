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


def ann():
    a = load("ann")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot([r["recall@10"] for r in a["ef_sweep"]], [r["queries_per_second"] for r in a["ef_sweep"]], "o-", color=BLUE, lw=2, label="Graph search (ef 10 to 320)")
    for r in a["ef_sweep"]:
        ax.annotate(f"ef {r['ef']}", (r["recall@10"], r["queries_per_second"]), textcoords="offset points", xytext=(6, 4), fontsize=8, color=MUTED)
    best = max(v["queries_per_second"] for v in a["exact"].values())
    ax.axhline(best, color=ORANGE, lw=1.5, ls="--", label="Exact scan (recall 1.0)")
    ax.set_yscale("log"); ax.set_xlabel("Recall@10 against the exact scan"); ax.set_ylabel("Queries per second, one thread")
    ax.set_title(f"{a['vectors']:,} vectors, {a['dim']} dimensions", loc="left"); ax.legend(frameon=False, loc="lower left")
    finish(fig, "recall_vs_speed")


def quality():
    q = load("quality")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    kinds = [("paraphrase", "Paraphrase"), ("keyword", "Identifier"), ("mixed", "Mixed")]
    x = np.arange(len(kinds))
    for i, (mode, label, color) in enumerate(MODES):
        values = [np.mean([s[kind][mode]["recall@10"] for s in q["seeds"]]) for kind, _ in kinds]
        axes[0].bar(x + (i - 1) * 0.27, values, width=0.25, color=color, label=label)
        for xi, v in zip(x, values):
            axes[0].text(xi + (i - 1) * 0.27, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
        axes[1].plot([r["words_kept"] for r in q["overlap_sweep"]], [r[mode] for r in q["overlap_sweep"]], "o-", color=color, lw=2)
        axes[2].plot([r["pairs"] for r in q["training_sweep"]], [r[mode] for r in q["training_sweep"]], "o-", color=color, lw=2)
    axes[0].set_xticks(x, [n for _, n in kinds]); axes[0].grid(axis="x", visible=False); axes[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_ylabel("Recall@10"); axes[0].set_title("By kind of query", loc="left"); axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=8); axes[0].set_ylim(0, 1.45)
    axes[1].set_xlabel("Share of the document's own words kept in the query"); axes[1].set_ylim(0, 1.05); axes[1].set_title("Paraphrase queries, by word overlap", loc="left")
    axes[2].set_xscale("log"); axes[2].set_xlabel("Training pairs for the embedding model"); axes[2].set_ylim(0, 1.05); axes[2].set_title("Paraphrase queries, by training data", loc="left")
    finish(fig, "retrieval_quality")


def summary():
    k, a, q, s = load("kernels"), load("ann"), load("quality"), load("server")
    lines = ["| Measurement | Value |", "|---|---|"]
    for r in k["rows"]:
        lines.append(f"| One distance, {r['dim']} dimensions: " + " / ".join(n for n in ("scalar", "avx2", "asm") if n in r) + " | " + " / ".join(f"{r[n]:.1f}" for n in ("scalar", "avx2", "asm") if n in r) + " ns |")
    for r in a["ef_sweep"]:
        lines.append(f"| Graph search ef={r['ef']} | recall {r['recall@10']:.3f}, {r['queries_per_second']:,.0f} queries/s, {r['distances_per_query']:.0f} distances |")
    for kind in ("paraphrase", "keyword", "mixed"):
        lines.append(f"| Recall@10, {kind}: dense / lexical / hybrid | " + " / ".join(f"{np.mean([x[kind][m]['recall@10'] for x in q['seeds']]):.3f}" for m in ("dense", "lexical", "hybrid")) + " |")
    lines.append(f"| Go server and Python return identical lists | {s['agreement_go_vs_python']['identical_result_lists']} of {s['agreement_go_vs_python']['queries']} |")
    for r in s["latency_from_query_log"]:
        lines.append(f"| Server-side latency, {r['mode']} | p50 {r['p50_ms']} ms, p99 {r['p99_ms']} ms |")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    for step in (kernels, ann, quality, summary):
        step()
