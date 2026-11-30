"""
Presentation figures for Model C (core-type preference), from the analysis/model_c.py results.
No training: run analysis/model_c.py first.

  speedup_by_cell.png        what Model C learns: measured P/E speedup of every
                             (workload, threads, phase) cell, with its 90% run-bootstrap interval,
                             against the energy break-even line
  model_comparison.png       preference accuracy (decisive windows) on held-out runs and on a
                             held-out workload, plus all-window accuracy; mean +- std over seeds
  confidence_coverage.png    accuracy vs share of windows acted on, as the confidence margin grows
  feature_importance.png     permutation importance (8 Model A features + concurrency), chosen model
  predicted_vs_measured.png  per-cell median predicted speedup vs measured speedup (held-out runs)

Writes to results/model_c/.
Run:  python analysis/model_c_figures.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from analysis.model_c import OUT_DIR, CELL, CHOSEN
from analysis.phase_catalogue import PHASE_NAMES, CATEGORICAL, FEATURE_LABELS

TARGET = 0.80
# Phase colours as in the Model A figures: categorical slots in phase-size order.
PHASE_COLOR = {p: CATEGORICAL[i] for i, p in enumerate(PHASE_NAMES)}
# Display name, model_c experiment name, colour (fixed per model across figures).
MODELS = [
    ("Phase id\nonly", "phase_lookup", "#8a8985"),
    ("Hand-scored\n(DSTS-style)", "dsts_score", "#b5b4af"),
    ("GBDT raw\n+ concurrency", "gbdt_raw_conc", "#e87ba4"),
    ("MLP\nembedding", "mlp_emb", "#1baf7a"),
    ("MLP emb +\nconcurrency", "mlp_emb_conc", "#2a78d6"),
    ("MLP full\ncontext\n(chosen)", "mlp_ctx_conc", "#4a3aa7"),
]
COLOR = {m: c for _, m, c in MODELS}
INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
LABELS = {**FEATURE_LABELS, "concurrency": "busy threads in process"}


def _style(ax, title, grid_axis="y"):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11)
    ax.tick_params(colors=INK_MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#d0cfcb")
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT_DIR / name, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print(f"  {name}")


def display(name):
    return {m: d.replace("\n", " ") for d, m, _ in MODELS}.get(name, name).replace(" (chosen)", "")


def plot_cells(cells: pd.DataFrame, tau: float):
    c = cells.sort_values("speedup").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 0.36 * len(c) + 1.8), facecolor=SURFACE)
    y = np.arange(len(c))
    for yi, r in zip(y, c.itertuples()):
        col = PHASE_COLOR[r.phase]
        ax.plot([r.lo, r.hi], [yi, yi], color=col, lw=2, alpha=0.45, solid_capstyle="round")
        ax.scatter(r.speedup, yi, s=70, color=col if not r.neutral else SURFACE, edgecolor=col,
                   linewidth=2, zorder=3)
        ax.text(c["hi"].max() + 0.03, yi, f"{r.speedup:.2f}x  {r.prefers}", va="center", fontsize=8,
                color=INK if not r.neutral else INK_MUTED)
    ax.axvline(tau, color=INK, linestyle="--", linewidth=1.2)
    ax.text(tau + 0.01, -0.9, f"energy break-even {tau:.2f}x = P-core power / E-core power",
            color=INK, fontsize=8.5, va="center")
    ax.set_yticks(y, [f"{r.workload}, {r.thread_count} thr, {PHASE_NAMES[r.phase]}" for r in c.itertuples()],
                  fontsize=8.5)
    ax.set_ylim(-1.5, len(c) - 0.4)
    ax.set_xlim(min(0.95, c["lo"].min() - 0.03), c["hi"].max() + 0.3)
    ax.set_xlabel("speedup on a P-core vs an E-core (instructions per running second); "
                  "line = 90% interval over runs", color=INK_MUTED)
    _style(ax, "What Model C learns: how much each workload phase speeds up on a P-core\n"
               "filled = clear preference; hollow = interval crosses break-even (neutral)", grid_axis="x")
    handles = [Patch(color=PHASE_COLOR[p], label=n) for p, n in PHASE_NAMES.items() if p in set(c["phase"])]
    handles += [Line2D([], [], marker="o", ls="", color=INK_MUTED, markerfacecolor=SURFACE, label="neutral")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=len(handles),
              frameon=False, fontsize=8.5)
    _save(fig, "speedup_by_cell.png")


def plot_comparison(per_seed: pd.DataFrame):
    panels = [("run_split", "accuracy", "Held-out RUNS\npreference accuracy (decisive windows)"),
              ("run_split", "accuracy_all", "Held-out RUNS\naccuracy on all windows (incl. neutral)"),
              ("lowo", "accuracy", "Held-out WORKLOAD (never seen)\npreference accuracy (decisive windows)")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), facecolor=SURFACE)
    x = np.arange(len(MODELS))
    for ax, (ev, metric, title) in zip(axes, panels):
        d = per_seed[per_seed["eval"] == ev]
        st = [d[d["model"] == m][metric].agg(["mean", "std"]) for _, m, _ in MODELS]
        means = np.array([s["mean"] for s in st])
        stds = np.nan_to_num(np.array([s["std"] for s in st]))
        ax.bar(x, means, 0.62, yerr=stds, capsize=4, color=[c for _, _, c in MODELS],
               edgecolor=SURFACE, linewidth=2, error_kw={"ecolor": INK_MUTED, "lw": 1})
        for xi, m, sd in zip(x, means, stds):
            ax.text(xi, min(m + sd, 1.0) + 0.02, f"{100 * m:.0f}%", ha="center", fontsize=9, color=INK)
        if metric == "accuracy":
            ax.axhline(TARGET, color=INK, linestyle="--", linewidth=1)
            ax.text(-0.4, TARGET + 0.012, "target 80%", fontsize=8.5, color=INK)
        ax.set_xticks(x, [n for n, _, _ in MODELS], fontsize=8)
        ax.set_ylim(0, 1.15)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
        n = d["seed"].nunique()
        _style(ax, f"{title}\nmean +- std over {n} seeds")
    _save(fig, "model_comparison.png")


def plot_coverage(cover: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.8, 5.2), facecolor=SURFACE)
    for disp, m, col in MODELS:
        if m in ("phase_lookup", "dsts_score"):
            continue
        d = cover[cover["model"] == m].groupby("margin")[["coverage", "accuracy"]].mean()
        d = d[d["coverage"] >= 0.03]          # drop points backed by almost no windows
        ax.plot(100 * d["coverage"], 100 * d["accuracy"], "-o", color=col, lw=2.5 if m == CHOSEN else 1.5,
                ms=7, label=disp.replace("\n", " "), markeredgecolor=SURFACE, markeredgewidth=1.5,
                zorder=3 if m == CHOSEN else 2)
        if m == CHOSEN:
            for mgn, r in d[d.index <= 0.10].iterrows():   # later points crowd the right edge
                ax.annotate(f"margin {mgn:g}", (100 * r["coverage"], 100 * r["accuracy"]), fontsize=7.5,
                            color=INK_MUTED, xytext=(5, -11), textcoords="offset points")
    ax.axhline(100 * TARGET, color=INK, linestyle="--", linewidth=1)
    ax.invert_xaxis()
    ax.set_xlabel("decisive windows the service acts on (%)  <- more cautious", color=INK_MUTED)
    ax.set_ylabel("preference accuracy on those windows (%)", color=INK_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 0.14))
    _style(ax, "Confidence: act only when the predicted speedup is far from break-even\n"
               "held-out runs, mean over seeds; margin in log-speedup units", grid_axis="both")
    _save(fig, "confidence_coverage.png")


def plot_importance(imp: pd.DataFrame):
    d = imp[imp["model"] == CHOSEN].groupby("feature")[["accuracy_drop"]].mean().sort_values("accuracy_drop")
    fig, ax = plt.subplots(figsize=(7.8, 4.8), facecolor=SURFACE)
    ax.barh([LABELS[f] for f in d.index], 100 * d["accuracy_drop"], height=0.62, color=COLOR[CHOSEN],
            edgecolor=SURFACE, linewidth=2)
    for i, v in enumerate(100 * d["accuracy_drop"]):
        ax.text(max(v, 0) + 0.3, i, f"{v:.1f}", va="center", fontsize=8.5, color=INK_MUTED)
    ax.axvline(0, color="#d0cfcb", lw=1)
    ax.set_xlabel("accuracy lost when this input is shuffled (points)", color=INK_MUTED)
    _style(ax, f"Which inputs Model C relies on ({display(CHOSEN)}, chosen)\n"
               "permutation importance, held-out runs, decisive windows, mean over seeds", grid_axis="x")
    _save(fig, "feature_importance.png")


def plot_pred_vs_measured(preds: pd.DataFrame, window_cells: pd.DataFrame, cells: pd.DataFrame, tau: float):
    d = preds[preds["model"] == CHOSEN].merge(window_cells[["wid", *CELL]], on="wid")
    c = d.groupby(CELL).agg(pred=("pred", "median"), n=("pred", "size")).reset_index().merge(
        cells[[*CELL, "speedup", "neutral"]], on=CELL)
    c["pred_x"] = np.exp(c["pred"])
    fig, ax = plt.subplots(figsize=(7, 6.2), facecolor=SURFACE)
    lo = min(c["pred_x"].min(), c["speedup"].min()) - 0.05
    hi = max(c["pred_x"].max(), c["speedup"].max()) + 0.08
    ax.fill_between([lo, tau], lo, tau, color="#fdf1ea", zorder=0)
    ax.fill_between([tau, hi], tau, hi, color="#eef3fb", zorder=0)
    ax.plot([lo, hi], [lo, hi], color="#d0cfcb", lw=1)
    ax.axvline(tau, color=INK, ls="--", lw=1)
    ax.axhline(tau, color=INK, ls="--", lw=1)
    for r in c.itertuples():
        col = PHASE_COLOR[r.phase]
        ax.scatter(r.speedup, r.pred_x, s=30 + r.n / 6, color=SURFACE if r.neutral else col, edgecolor=col,
                   linewidth=2, zorder=3)
        ax.annotate(f"{r.workload} t{r.thread_count}", (r.speedup, r.pred_x), fontsize=7, color=INK_MUTED,
                    xytext=(5, 3), textcoords="offset points")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("measured P/E speedup", color=INK_MUTED)
    ax.set_ylabel("predicted P/E speedup (median of the cell's test windows)", color=INK_MUTED)
    ax.text(lo + 0.01, lo + 0.01, "both say E", fontsize=8, color=INK_MUTED)
    ax.text(hi - 0.01, hi - 0.02, "both say P", fontsize=8, color=INK_MUTED, ha="right", va="top")
    handles = [Patch(color=PHASE_COLOR[p], label=n) for p, n in PHASE_NAMES.items() if p in set(c["phase"])]
    handles += [Line2D([], [], marker="o", ls="", color=INK_MUTED, markerfacecolor=SURFACE, label="neutral cell")]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left")
    _style(ax, f"Predicted vs measured speedup per cell ({display(CHOSEN)}, chosen)\n"
               "held-out runs, all seeds pooled; dot size = test windows", grid_axis="both")
    _save(fig, "predicted_vs_measured.png")


def main():
    tau = json.loads((OUT_DIR / "config.json").read_text())["tau"]
    print(f"Writing figures to {OUT_DIR}")
    cells = pd.read_csv(OUT_DIR / "cells.csv")
    plot_cells(cells, tau)
    plot_comparison(pd.read_csv(OUT_DIR / "per_seed.csv"))
    plot_coverage(pd.read_csv(OUT_DIR / "coverage.csv"))
    plot_importance(pd.read_csv(OUT_DIR / "importance.csv"))
    plot_pred_vs_measured(pd.read_csv(OUT_DIR / "test_predictions.csv"), pd.read_csv(OUT_DIR / "window_cells.csv"),
                          cells, tau)


if __name__ == "__main__":
    main()
