"""Provenance: original.

Regenerates every figure and Table 1 from results/:

    python scripts/make_figures.py [out_dir]        (default: figures/)
"""
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"

INK, INK2, GRID, AXIS, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
UP = "#006c10"
SCORERS = [("channel", "Retrieval channel (ours)", BLUE), ("fpnet", "FPNet (ours)", BLUE), ("cssm", "CSSM (ours)", BLUE),
           ("gl", "GLACIER", AQUA), ("ice", "ICEBERG", AQUA), ("v10", "Neural V10", ORANGE), ("v9", "Neural V9", ORANGE),
           ("cp", "Neural CrossPhys", ORANGE), ("v11", "Neural V11", ORANGE)]
SUBSETS = [("enveda-180", "Enveda timsTOF set"), ("enveda-np-examples", "Enveda natural-product examples"), ("all", "All eight sources")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "svg.fonttype": "none", "svg.hashsalt": "casmi-research", "figure.dpi": 100,
})


def load(name):
    return pd.read_csv(RESULTS / name, keep_default_na=False)


def save(fig, out, name):
    paths = [out / f"{name}.png", out / f"{name}.svg"]
    fig.savefig(paths[0], dpi=200, bbox_inches="tight", metadata={"Software": None})
    buffer = io.BytesIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight", metadata={"Date": None, "Creator": None})
    paths[1].write_bytes(buffer.getvalue().replace(b"\r\n", b"\n"))
    plt.close(fig)
    return paths


def ours(p):
    return p[p.component.ne("none")]


def fig2_progression(p, out):
    p = p.assign(date=pd.to_datetime(p.date))
    o = ours(p)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    own_end = p[p.phase == "own_pipeline"].date.max()
    ax.axvspan(p.date.min() - pd.Timedelta(days=2), own_end + pd.Timedelta(days=0.5), color=BAND, lw=0, zorder=0)
    ax.text(p.date.min(), 0.545, "Own pipeline", color=INK2, fontsize=8.5)
    ax.text(own_end + pd.Timedelta(days=2), 0.545, "Our components on community pipelines", color=INK2, fontsize=8.5)
    ax.scatter(o.date, o.score, s=16, color=BLUE, alpha=0.45, lw=0, label="Each configuration we evaluated", zorder=2)
    best = o.score.cummax()
    ax.step(o.date, best, where="post", color=BLUE, lw=2, label="Our best so far", zorder=3)
    integ = p[p.phase == "integration"]
    base = integ.base_score.astype(float).cummax()
    ax.step(integ.date, base, where="post", color=ORANGE, lw=2, label="Strongest community pipeline we built on", zorder=3)
    priv = pd.to_numeric(o.private).cummax()
    ax.step(o.date, priv, where="post", color=AQUA, lw=2, label="Our best so far, private split (unseen at the time)", zorder=3)
    ax.annotate("0.373", (own_end, 0.373), xytext=(-30, 8), textcoords="offset points", color=INK, fontsize=8.5)
    ax.annotate(f"{best.iloc[-1]:.3f}", (o.date.iloc[-1], best.iloc[-1]), xytext=(6, -3), textcoords="offset points", color=INK, fontsize=8.5)
    ax.annotate(f"{priv.iloc[-1]:.3f}", (o.date.iloc[-1], priv.iloc[-1]), xytext=(6, -3), textcoords="offset points", color=INK, fontsize=8.5)
    ax.set_ylim(0.1, 0.56)
    ax.set_ylabel("MRR@25, hidden test set")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", fontsize=8.5)
    return save(fig, out, "fig2_progression")


def fig3_contribution(p, bases, out):
    integ = p[p.phase == "integration"].copy()
    integ["score"] = integ.score.astype(float)
    order = list(dict.fromkeys(integ.base_key))
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(order) + 1.3))
    for y, key in enumerate(order):
        rows = integ[integ.base_key == key]
        base, source = float(rows.base_score.iloc[0]), rows.base_score_source.iloc[0]
        mine = rows[rows.component != "none"].score
        top = mine.max()
        ax.plot([base, top], [y, y], color=AXIS, lw=2, zorder=1, solid_capstyle="round")
        ax.scatter(mine, [y] * len(mine), s=14, color=BLUE, alpha=0.4, lw=0, zorder=2)
        ax.scatter([base], [y], s=80, zorder=3, lw=1.6, edgecolor=ORANGE, color=ORANGE if source == "own_verbatim" else "white")
        ax.scatter([top], [y], s=26, color=BLUE, zorder=4, lw=0)
        gain = top - base
        ax.text(0.548, y, f"{gain:+.3f}", va="center", ha="right", fontsize=8.5, color=UP if gain > 0.0005 else INK2)
    labels = [f"{k}  {bases.set_index('key').author[k].split(' (')[0]}" for k in order]
    ax.set_yticks(range(len(order)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0.39, 0.55)
    ax.set_xlabel("MRR@25, hidden test set")
    ax.grid(axis="y", visible=False)
    ax.text(0.548, -1.1, "best gain", ha="right", fontsize=8, color=INK2)
    handles = [plt.Line2D([], [], ls="", marker="o", ms=7, color=ORANGE, label="Base pipeline, our unchanged run"),
               plt.Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=ORANGE, mew=1.6, label="Base pipeline, published score"),
               plt.Line2D([], [], ls="", marker="o", ms=4, color=BLUE, alpha=0.5, label="Each configuration of ours"),
               plt.Line2D([], [], ls="", marker="o", ms=7, color=BLUE, label="Our best on that base")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.07), ncol=2, fontsize=8.5)
    return save(fig, out, "fig3_contribution")


def fig4_benchmark(s, out):
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.6), sharey=True)
    for ax, (subset, title) in zip(axes, SUBSETS):
        rows = s[s.subset == subset].set_index("scorer")
        vals = [float(rows.top1[k]) for k, _, _ in SCORERS]
        ax.barh(range(len(SCORERS)), vals, color=[c for _, _, c in SCORERS], height=0.62)
        for y, v in enumerate(vals):
            ax.text(v + 0.012, y, f"{v:.2f}", va="center", fontsize=8, color=INK)
        n = rows.n.astype(int)
        ax.set_title(f"{title}\n(n = {n.min():,}" + ("" if n.min() == n.max() else f" to {n.max():,}") + ")", fontsize=9, color=INK)
        ax.set_xlim(0, 0.95)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(SCORERS)), [label for _, label, _ in SCORERS])
    axes[0].invert_yaxis()
    axes[1].set_xlabel("Share of molecules with the correct structure ranked first among about 25 candidates")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, AQUA, ORANGE)]
    fig.legend(handles, ["Our models", "Spectrum simulators", "Community neural scorers"], loc="lower center",
               bbox_to_anchor=(0.55, -0.1), ncol=3, fontsize=8.5)
    return save(fig, out, "fig4_benchmark")


def fig5_threshold(t, out):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for subset, label, color in (("enveda-180", "Enveda timsTOF set", BLUE), ("enveda-np-examples", "Natural-product examples", ORANGE)):
        r = t[t.subset == subset]
        ax.fill_between(r.threshold, r.net_lo, r.net_hi, color=color, alpha=0.14, lw=0)
        ax.plot(r.threshold, r.net, color=color, lw=2)
        ax.text(r.threshold.iloc[-1] + 0.04, r.net.iloc[-1], label, va="center", fontsize=8.5, color=INK)
    ax.axhline(0, color=AXIS, lw=1)
    ax.axvline(1.25, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(1.29, -5.2, "Margin used on the hidden test set.\nMRR@25 there: 0.531 without the cap,\n0.532 with the 15-list cap.",
            va="top", fontsize=8.5, color=INK)
    ax.set_xlim(0, 2.65)
    ax.set_xlabel("Minimum fused margin of the challenger over the leader")
    ax.set_ylabel("Net molecules ranked first, per 127")
    ax.grid(axis="x", visible=False)
    return save(fig, out, "fig5_threshold")


def fig6_timeline(w, out):
    w = w.assign(start=pd.to_datetime(w.start), end=pd.to_datetime(w.end))
    fig, ax = plt.subplots(figsize=(8, 2.8))
    for y, r in enumerate(w.itertuples()):
        ax.barh(y, (r.end - r.start).days + 1, left=r.start, height=0.5, color=BLUE)
    ax.set_yticks(range(len(w)), w.workstream)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.grid(axis="y", visible=False)
    return save(fig, out, "fig6_timeline")


def fig7_public_private(p, out):
    p = p.assign(score=pd.to_numeric(p.score), private=pd.to_numeric(p.private))
    own, integ = p[p.phase == "own_pipeline"], p[p.phase == "integration"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(integ.score, integ.private, s=22, color=BLUE, alpha=0.45, lw=0, label="On a community pipeline")
    ax.scatter(own.score, own.private, s=34, color=ORANGE, lw=0, label="Our own pipeline")
    sel = p[p.configuration == "Arm b, GLACIER swaps and unanimity swap"]
    best = p.loc[p.private.idxmax()]
    ax.scatter(sel.score, sel.private, s=70, facecolor="none", edgecolor=INK, lw=1.6, zorder=4)
    ax.annotate("selected\n0.532 / 0.384", (float(sel.score.iloc[0]), float(sel.private.iloc[0])), xytext=(-74, -22),
                textcoords="offset points", fontsize=8.5, color=INK)
    ax.scatter([best.score], [best.private], s=70, facecolor="none", edgecolor=UP, lw=1.6, zorder=4)
    ax.annotate("best private, not selected\n0.531 / 0.386", (float(best.score), float(best.private)), xytext=(-150, 6),
                textcoords="offset points", fontsize=8.5, color=UP)
    ax.annotate("our own pipeline\n0.373 / 0.364", (0.373, 0.364), xytext=(-18, -36), textcoords="offset points",
                fontsize=8.5, color=ORANGE)
    ax.set_xlabel("MRR@25, public split (about 31% of the hidden set)")
    ax.set_ylabel("MRR@25, private split (about 69%)")
    ax.legend(loc="upper left", fontsize=8.5)
    return save(fig, out, "fig7_public_private")


def table1(p, out):
    lines = ["| Stage | Configuration | Base | Public | Private | Base public | Base private |",
             "|---|---|---|---|---|---|---|"]
    own = p[p.phase == "own_pipeline"].copy()
    own = own[own.score.astype(float) >= own.score.astype(float).cummax()]
    lines += [f"| Own pipeline | {r.configuration} | | {float(r.score):.3f} | {r.private} | | |" for r in own.itertuples()]
    integ = p[(p.phase == "integration") & (p.component != "none")].copy()
    integ["score"] = integ.score.astype(float)
    for key in dict.fromkeys(integ.base_key):
        rows = integ[integ.base_key == key]
        r = rows.loc[rows.score.idxmax()]
        base = float(r.base_score)
        mark = "" if r.base_score_source == "own_verbatim" else "*"
        bp = f"{float(r.base_private):.3f}" if r.base_private else "" 
        lines.append(f"| Integration | {r.configuration} | {key} | {r.score:.3f} | {r.private} | {base:.3f}{mark} | {bp} |")
    path = out / "table1_results.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return [path]


def main(out=REPO / "figures"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p, bases = load("progression.csv"), load("bases.csv")
    written = fig2_progression(p, out) + fig3_contribution(p, bases, out)
    written += fig4_benchmark(load("benchmark_scorers.csv"), out) + fig5_threshold(load("benchmark_threshold.csv"), out)
    written += fig6_timeline(load("workstreams.csv"), out) + fig7_public_private(p, out) + table1(p, out)
    return written


if __name__ == "__main__":
    for path in main(*sys.argv[1:2]):
        print(path)
