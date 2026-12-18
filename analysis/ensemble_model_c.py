"""
Model C ensemble (added 2026-11-30, student's decision).

Why: the frozen single Model C (mlp_ctx_conc, seed 42) under-predicts the P/E speedup of
multi-threaded x264/zstd (x264 8t: 1.29 vs 1.56 measured; neutral-window accuracy 32.7% vs a
multi-seed mean of 73%). Models trained on other splits do not (analysis/calibrate_model_c.py,
results/model_c_calibration/): it was one unlucky training run. Averaging several identically
trained networks removes that run-to-run variance.

Ensemble: K copies of mlp_ctx_conc, same inputs, same training data and protocol as
analysis/model_c.py, differing only in the training seed (weight initialisation and batch
order). Member k of a split with seed s trains with seed s + 1000 * k, so member 0 is exactly the
single model of analysis/model_c.py. Prediction = mean of the members' outputs (log speedup);
the decision rule (prefer P if > log tau, confidence = |pred - log tau|) is unchanged.
K = 10 is fixed in advance for the deployed artifact; K = 1 / 5 / 10 are all reported.

Protocol (seed bookkeeping, see PROJECT_CONTEXT.md):
  run split  fresh seeds 35-44 (0-14 chose the design, 15-24 are the reported single-model
             numbers, 25-34 were used by the calibration test).
  LOWO       seeds 35-37.

RESULT (2026-11-30): ensembling over initialisations does NOT help. Run split K=1 90.5 ± 9.0%,
K=10 90.5 ± 10.2%, and on the seed-42 split neutral accuracy is 0.327 single vs 0.311 ensemble.
The seed-42 bias comes from that split's training-run cell targets (5 reps per configuration, so a
70% subset can skew a cell's median P/E speedup), not from the random start.

--freeze therefore writes a deployed model REFIT ON ALL RUNS: K_DEPLOY members, cell targets from
all runs, member k holding out a different 15% of runs only for early stopping. It goes to
models/core_preference/, and the seed-42 single artifact moves to
models/archive_single_seed42_2026-11-30/core_preference/. Verifies the pure-Python forward pass.
Its accuracy is estimated by the repeated run-split protocol (the K=1 rows), as usual for a refit.

Run:  python analysis/ensemble_model_c.py --freeze        (~20 min: evaluation + refit)
      python analysis/ensemble_model_c.py --freeze-only   (refit only, reuses per_seed.csv)
      python analysis/ensemble_model_c.py --quick       (1 seed, K=3, 30 epochs; smoke test)
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).parent.parent))
from analysis import model_c as mc
from analysis import freeze_model_c as fz
from analysis.calibrate_model_c import split_targets
from analysis.seeding import DEFAULT_SEED

OUT_DIR = mc.ROOT / "results" / "model_c_ensemble"
ARTIFACT = mc.ROOT / "models" / "core_preference"
ARCHIVE = mc.ROOT / "models" / "archive_single_seed42_2026-11-30" / "core_preference"
SEEDS = list(range(35, 45))
LOWO_SEEDS = [35, 36, 37]
K_DEPLOY = 10
K_REPORT = [1, 5, 10]
MODEL = mc.CHOSEN


def member_seed(split_seed: int, k: int) -> int:
    return split_seed + 1000 * k


def train_members(X, tr, va, y_tr, y_va, split_seed, K, epochs):
    out = []
    for k in range(K):
        model, sc = mc.train_mlp(X[tr], y_tr[tr], X[va], y_va[va], member_seed(split_seed, k), epochs)
        out.append((model, sc))
    return out


def predict_members(members, X):
    return np.stack([mc.mlp_predict(m, sc, X) for m, sc in members])      # (K, n)


def run_split(D, X, cells, log_tau, seeds, ks, epochs):
    meta, keys = D["meta"], D["keys"]
    y_all = mc.attach(meta, cells)
    neutral_all = mc.attach(meta, cells, "neutral") == 1
    usable = np.flatnonzero(meta["active"].to_numpy() & ~np.isnan(y_all))
    rows, cell_tab, cover = [], [], []
    for seed in seeds:
        t0 = time.time()
        tr, va, te, y_tr, y_va = split_targets(meta, usable, seed)
        P = predict_members(train_members(X, tr, va, y_tr, y_va, seed, max(ks), epochs), X[te])
        y, n = y_all[te], neutral_all[te]
        for K in ks:
            p = P[:K].mean(axis=0)
            s = mc.score(p, y, n, keys[te], log_tau)
            rows.append({"eval": "run_split", "seed": seed, "K": K, **s})
            for r in mc.coverage_rows(p[~n], y[~n], log_tau):
                cover.append({"seed": seed, "K": K, **r})
            df = meta.iloc[te][mc.CELL].copy()
            df["pred"], df["y"], df["neutral"] = p, y, n
            g = df.groupby(mc.CELL).agg(n=("y", "size"), pred=("pred", "mean"), y=("y", "first"),
                                        neutral=("neutral", "first")).reset_index()
            g["seed"], g["K"] = seed, K
            cell_tab.append(g)
        msg = "  ".join(f"K={r['K']} acc {r['accuracy']:.3f} neutral {r['accuracy_neutral']:.3f}"
                        for r in rows[-len(ks):])
        print(f"  seed {seed} ({time.time() - t0:.0f} s): {msg}")
    return rows, cell_tab, cover


def lowo(D, X, cells, log_tau, seeds, ks, epochs):
    meta, keys = D["meta"], D["keys"]
    y_all = mc.attach(meta, cells)
    neutral_all = mc.attach(meta, cells, "neutral") == 1
    usable = meta["active"].to_numpy() & ~np.isnan(y_all)
    run_id, wl = meta["run_id"].to_numpy(), meta["workload"].to_numpy()
    rows = []
    for seed in seeds:
        pooled = {K: [] for K in ks}
        for w in sorted(set(wl[usable])):
            te = np.flatnonzero(usable & (wl == w))
            rest = np.flatnonzero(usable & (wl != w))
            a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
                        .split(rest, groups=run_id[rest]))
            tr, va = rest[a], rest[b]
            P = predict_members(train_members(X, tr, va, y_all, y_all, seed, max(ks), epochs), X[te])
            for K in ks:
                pooled[K].append((P[:K].mean(axis=0), te))
        for K, parts in pooled.items():
            p = np.concatenate([x for x, _ in parts])
            te = np.concatenate([i for _, i in parts])
            rows.append({"eval": "lowo", "seed": seed, "K": K,
                         **mc.score(p, y_all[te], neutral_all[te], keys[te], log_tau)})
        print(f"  LOWO seed {seed}: " + "  ".join(f"K={r['K']} acc {r['accuracy']:.3f}" for r in rows[-len(ks):]))
    return rows


def freeze(D, X, cells, tau, log_tau, ks_rows, epochs):
    """Deployed model: K_DEPLOY members refit on ALL runs (2026-11-30, second attempt).

    The first attempt (K members on the seed-42 split, differing only in init) kept the seed-42
    bias: neutral accuracy 0.327 single vs 0.311 ensemble. The bias comes from that split's
    training-run cell targets, not from initialisation. So every member now trains on the cell
    targets of all runs (results/model_c/cells.csv), holding out a different 15% of runs
    (GroupShuffleSplit, random_state = DEFAULT_SEED + k) only for early stopping. There is no
    test split: the deployed model's accuracy is estimated by the repeated run-split protocol
    (single model; this script's K=1 rows and analysis/model_c.py), as usual for a refit."""
    meta = D["meta"]
    y_all = mc.attach(meta, cells)
    usable = np.flatnonzero(meta["active"].to_numpy() & ~np.isnan(y_all))
    run_id = meta["run_id"].to_numpy()
    members, val_runs = [], []
    for k in range(K_DEPLOY):
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=DEFAULT_SEED + k)
                    .split(usable, groups=run_id[usable]))
        tr, va = usable[a], usable[b]
        members.append(mc.train_mlp(X[tr], y_all[tr], X[va], y_all[va], member_seed(DEFAULT_SEED, k), epochs))
        val_runs.append(len(set(run_id[va])))
    print(f"Trained {K_DEPLOY} members on all runs (early-stopping hold-out: {val_runs} runs)")

    # In-sample per-cell check (not an accuracy claim): does the refit follow the measured cells?
    P = predict_members(members, X[usable])
    df = meta.iloc[usable][mc.CELL].copy()
    df["pred"], df["y"] = P.mean(axis=0), y_all[usable]
    cell_fit = df.groupby(mc.CELL).agg(pred=("pred", "mean"), y=("y", "first")).reset_index()
    for _, r in cell_fit.iterrows():
        print(f"  {r['workload']:8s} {r['thread_count']:>2}t ph{r['phase']}: predicted {np.exp(r['pred']):.3f}  "
              f"measured {np.exp(r['y']):.3f}")
    te = usable          # for the pure-Python check below
    pred = P.mean(axis=0)
    test_ens = {"note": "refit on all runs: no held-out test; see multi_seed_mean_std"}
    test_m0 = None

    old = json.loads(((ARCHIVE if ARCHIVE.exists() else ARTIFACT) / "model.json").read_text(encoding="utf-8"))
    same_as_old = None
    if not ARCHIVE.exists():
        ARCHIVE.mkdir(parents=True)
        for f in ["model.json", "model.pt", "metrics.json"]:
            if (ARTIFACT / f).exists():
                shutil.copy2(ARTIFACT / f, ARCHIVE / f)
        print(f"Previous single artifact archived to {ARCHIVE}")

    def member_params(model, sc):
        sd = {k: v.numpy().tolist() for k, v in model.state_dict().items()}
        linear = sorted({k.rsplit(".", 1)[0] for k in sd}, key=lambda k: int(k.split(".")[1]))
        return {"input_mean": sc.mean_.tolist(), "input_scale": sc.scale_.tolist(),
                "layers": [{"weight": sd[f"{k}.weight"], "bias": sd[f"{k}.bias"], "relu": i < len(linear) - 1}
                           for i, k in enumerate(linear)]}

    spec = dict(mc.EXPERIMENTS)[MODEL]
    layout = fz.LAYOUTS[(spec["feats"], bool(spec.get("conc")))]
    params = {
        "model": f"{MODEL}_ensemble{K_DEPLOY}",
        "tau": tau, "log_tau": log_tau,
        "input_layout": [{"name": n, "size": s} for n, s in layout],
        "input_source": old.get("input_source"),
        "ensemble": {"k": K_DEPLOY, "combine": "mean of member outputs (log speedup)",
                     "member_seeds": [member_seed(DEFAULT_SEED, k) for k in range(K_DEPLOY)],
                     "training": "refit on all runs; cell targets from all runs; member k holds out 15% "
                                 f"of runs (GroupShuffleSplit random_state {DEFAULT_SEED}+k) for early stopping",
                     "script": "analysis/ensemble_model_c.py"},
        "members": [member_params(m, sc) for m, sc in members],
        "output": "predicted log(P/E speedup) = mean over members; prefer P-core if > log_tau; "
                  "confidence = |output - log_tau| (act only above a margin)",
        "label": old["label"],
    }
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    (ARTIFACT / "model.json").write_text(json.dumps(params), encoding="utf-8")
    torch.save([m.state_dict() for m, _ in members], ARTIFACT / "ensemble.pt")
    if (ARTIFACT / "model.pt").exists():
        (ARTIFACT / "model.pt").unlink()        # kept in the archive; avoids loading a stale single model

    loaded = json.loads((ARTIFACT / "model.json").read_text(encoding="utf-8"))
    check = np.arange(min(300, len(te)))
    py = np.array([np.mean([fz.pure_python_forward(mp, X[te[i]].astype(float).tolist())
                            for mp in loaded["members"]]) for i in check])
    max_err = float(np.abs(py - pred[check]).max())
    agree = float(((py > log_tau) == (pred[check] > log_tau)).mean())
    print(f"Pure-Python ensemble forward pass: max |diff| {max_err:.2e}, same preference on {agree:.1%}")
    assert max_err < 1e-4 and agree == 1.0

    multi = {}
    df = pd.DataFrame(ks_rows)
    for (ev, K), d in df.groupby(["eval", "K"]):
        multi.setdefault(ev, {})[f"K{K}"] = {f"{m}_{s}": float(d[m].mean() if s == "mean" else d[m].std(ddof=0))
                                             for m in mc.METRICS for s in ["mean", "std"]}
    old_metrics = json.loads((ARCHIVE / "metrics.json").read_text(encoding="utf-8")) if (ARCHIVE / "metrics.json").exists() else {}
    (ARTIFACT / "metrics.json").write_text(json.dumps({
        "model": params["model"], "tau": tau, "training": params["ensemble"]["training"],
        "this_artifact_test_metrics": test_ens,
        "multi_seed_mean_std": multi,
        "fresh_seeds": {"run_split": sorted(df[df["eval"] == "run_split"]["seed"].unique().tolist()),
                        "lowo": sorted(df[df["eval"] == "lowo"]["seed"].unique().tolist())},
        "single_model_reported_seeds_15_24": old_metrics.get("multi_seed_mean_std"),
        "note": "Deployed model = 10-member refit on all runs. Its accuracy is estimated by the repeated "
                "run-split protocol (K1 = the single-model method; K10 = an ensemble of inits on one split, "
                "shown to be no better). The previous seed-42 single artifact is in the archive.",
    }, indent=2), encoding="utf-8")
    print(f"Ensemble artifact written to {ARTIFACT}")


def write_summary(per_seed, cells_tab, cover, log_tau, path, args):
    lines = ["# Model C ensemble", "",
             f"Generated by `analysis/ensemble_model_c.py` on {time.strftime('%Y-%m-%d')}. `{MODEL}` × K, "
             f"run-split seeds {args.seeds}, LOWO seeds {args.lowo_seeds}. K = 1 is the single model.", "",
             "| Eval | K | Accuracy (decisive) | Neutral acc. | All-window acc. | Cell acc. | MAE (speedup) |",
             "|---|---|---|---|---|---|---|"]
    for (ev, K), d in per_seed.groupby(["eval", "K"]):
        lines.append(f"| {ev} | {K} | {100 * d.accuracy.mean():.1f} ± {100 * d.accuracy.std(ddof=0):.1f} | "
                     f"{100 * d.accuracy_neutral.mean():.1f} | {100 * d.accuracy_all.mean():.1f} ± "
                     f"{100 * d.accuracy_all.std(ddof=0):.1f} | {100 * d.cell_accuracy.mean():.1f} | {d.mae_speedup.mean():.3f} |")
    c = cells_tab.groupby(mc.CELL + ["K"]).agg(pred=("pred", "mean"), y=("y", "first"),
                                               neutral=("neutral", "first")).reset_index()
    piv = c.pivot_table(index=mc.CELL, columns="K", values="pred").reset_index()
    meas = c.drop_duplicates(mc.CELL).set_index(mc.CELL)
    ks = sorted(cells_tab["K"].unique())
    lines += ["", "## Per cell (run-split test windows, mean over seeds; speedup = exp(mean log))", "",
              "| Cell | " + " | ".join(f"K={k}" for k in ks) + " | Measured | Label |",
              "|---" * (len(ks) + 3) + "|"]
    for _, r in piv.iterrows():
        m = meas.loc[tuple(r[c] for c in mc.CELL)]
        lab = "neutral" if m["neutral"] else ("P" if m["y"] > log_tau else "E")
        lines.append(f"| {r['workload']} {r['thread_count']}t phase {r['phase']} | "
                     + " | ".join(f"{np.exp(r[k]):.3f}" for k in ks) + f" | {np.exp(m['y']):.3f} | {lab} |")
    cv = cover.groupby(["K", "margin"])[["coverage", "accuracy"]].mean().reset_index()
    lines += ["", "## Acting only when confident (decisive test windows)", "",
              "| K | margin | share acted on | accuracy |", "|---|---|---|---|"]
    for _, r in cv.iterrows():
        lines.append(f"| {int(r['K'])} | {r['margin']:.2f} | {100 * r['coverage']:.0f}% | {100 * r['accuracy']:.1f}% |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--lowo-seeds", type=int, nargs="+", default=LOWO_SEEDS)
    ap.add_argument("--no-lowo", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--freeze-only", action="store_true",
                    help="skip the evaluation; freeze using the existing results/model_c_ensemble/per_seed.csv")
    args = ap.parse_args()
    epochs, ks = mc.EPOCHS, K_REPORT
    if args.quick:
        args.seeds, args.lowo_seeds, epochs, ks = args.seeds[:1], args.lowo_seeds[:1], 30, [1, 3]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    mA = mc.ModelA()
    D = mc.load_data(mA)
    meta = D["meta"]
    D["keys"] = meta[mc.CELL].astype(str).agg("|".join, axis=1).to_numpy()
    tau, _ = mc.energy_threshold(mc.run_level_energy())
    log_tau = float(np.log(tau))
    cells = mc.cell_targets(meta, np.ones(len(meta), bool), log_tau, seed=0)
    spec = dict(mc.EXPERIMENTS)[MODEL]
    X = mc.make_inputs(spec, D["Xs"], meta["core"].to_numpy(), D["lconc"], mA)

    if args.freeze_only:
        rows = pd.read_csv(OUT_DIR / "per_seed.csv").to_dict("records")
        freeze(D, X, cells, tau, log_tau, rows, epochs)
        print(f"Done in {(time.time() - t0) / 60:.1f} min.")
        return

    print("Run split (fresh seeds)...")
    rows, cell_tab, cover = run_split(D, X, cells, log_tau, args.seeds, ks, epochs)
    if not args.no_lowo:
        print("Leave one workload out...")
        rows += lowo(D, X, cells, log_tau, args.lowo_seeds, ks, epochs)
    per_seed = pd.DataFrame(rows)
    cells_tab = pd.concat(cell_tab, ignore_index=True)
    cover = pd.DataFrame(cover)
    per_seed.to_csv(OUT_DIR / "per_seed.csv", index=False)
    cells_tab.to_csv(OUT_DIR / "cells.csv", index=False)
    cover.to_csv(OUT_DIR / "coverage.csv", index=False)
    write_summary(per_seed, cells_tab, cover, log_tau, OUT_DIR / "summary.md", args)
    if args.freeze:
        if args.quick:
            raise SystemExit("--freeze is not allowed with --quick")
        freeze(D, X, cells, tau, log_tau, rows, epochs)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Results in {OUT_DIR}")


if __name__ == "__main__":
    main()
