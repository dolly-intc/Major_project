"""
Model C concurrency calibration (added 2026-11-30, student's decision).

Problem (PROJECT_CONTEXT.md, 2026-11-30 changelog): the frozen Model C (mlp_ctx_conc) is accurate
on single-thread cells but under-predicts the P/E speedup of multi-threaded cells, and the gap
grows with the number of busy threads (x264 8t: 1.29 predicted vs 1.56 measured; zstd 4t Bad
Speculation: 1.48 vs 1.85). The network barely uses its concurrency input.

Fix (one parameter, no retraining of the network):
    calibrated = output + beta * log2_busy
where log2_busy is the model's own concurrency input (0 for one busy thread, so single-thread
predictions are unchanged). beta is a least-squares fit, without intercept, of the residual
(cell target - output) on log2_busy over the VALIDATION runs, which the network's weights never
trained on (they were only used for early stopping). Test runs never touch beta.

Protocol:
  - Run split on FRESH seeds 25-34. Seeds 0-14 chose the design and 15-24 are the reported
    numbers of the uncalibrated model. The form of the fix was chosen from an in-sample look at
    the frozen model on all runs (a mild selection effect; state it in the report).
  - Every seed trains mlp_ctx_conc exactly as analysis/model_c.py does, fits beta on its
    validation runs, and scores raw and calibrated predictions on the same test windows.
  - Leave-one-workload-out (LOWO) on seeds 25-27, beta from the training workloads' validation runs.
  - For the deployed artifact, beta is fitted the same way for the frozen weights
    (models/core_preference/model.pt, seed-42 split) and written into model.json "calibration".
    The weights are not changed.

Writes results/model_c_calibration/ (summary.md, per_seed.csv, cells.csv, coverage.csv) and, with
--write-artifact, adds "calibration" to models/core_preference/model.json and metrics.json.

Run:  python analysis/calibrate_model_c.py --write-artifact      (~20-30 min)
      python analysis/calibrate_model_c.py --quick               (1 seed, 30 epochs; smoke test)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent))
from analysis import model_c as mc
from analysis import model_b_v2 as v2
from analysis.seeding import DEFAULT_SEED

OUT_DIR = mc.ROOT / "results" / "model_c_calibration"
ARTIFACT = mc.ROOT / "models" / "core_preference"
SEEDS = list(range(25, 35))
LOWO_SEEDS = [25, 26, 27]
MODEL = mc.CHOSEN


def fit_beta(resid: np.ndarray, lconc: np.ndarray) -> float:
    """Least squares through the origin: resid ~ beta * lconc."""
    denom = float((lconc ** 2).sum())
    return float((resid * lconc).sum() / denom) if denom > 0 else 0.0


def split_targets(meta, usable, seed):
    """model_c.run_split_eval's split and target construction for one seed."""
    run_id = meta["run_id"].to_numpy()
    tr_u, va_u, te_u = v2.split_runs(run_id[usable], seed)
    tr, va, te = usable[tr_u], usable[va_u], usable[te_u]
    m_tr = np.zeros(len(meta), bool)
    m_tr[tr] = True
    y_tr = mc.attach(meta, mc.cell_targets(meta, m_tr))
    tr = tr[~np.isnan(y_tr[tr])]
    m_va = m_tr.copy()
    m_va[va] = True
    y_va = mc.attach(meta, mc.cell_targets(meta, m_va))
    va = va[~np.isnan(y_va[va])]
    return tr, va, te, y_tr, y_va


def cell_rows(tag, seed, pred_raw, pred_cal, y, neutral, meta, idx):
    df = meta.iloc[idx][mc.CELL].copy()
    df["raw"], df["cal"], df["y"], df["neutral"] = pred_raw, pred_cal, y, neutral
    g = df.groupby(mc.CELL).agg(n=("y", "size"), raw=("raw", "mean"), cal=("cal", "mean"),
                                y=("y", "first"), neutral=("neutral", "first")).reset_index()
    g["eval"], g["seed"] = tag, seed
    return g


def run_split(D, mA, cells, log_tau, seeds, epochs):
    meta, keys = D["meta"], D["keys"]
    spec = dict(mc.EXPERIMENTS)[MODEL]
    y_all = mc.attach(meta, cells)
    neutral_all = mc.attach(meta, cells, "neutral") == 1
    usable = np.flatnonzero(meta["active"].to_numpy() & ~np.isnan(y_all))
    lconc = D["lconc"].astype(float)
    rows, cell_tab, cover = [], [], []
    for seed in seeds:
        tr, va, te, y_tr, y_va = split_targets(meta, usable, seed)
        f = mc.fit(spec, D, mA, y_tr[tr], tr, va, y_va[va], seed, epochs)
        beta = fit_beta(y_va[va] - f.predict(D, va), lconc[va])
        p_raw = f.predict(D, te)
        p_cal = p_raw + beta * lconc[te]
        for name, p in [("raw", p_raw), ("calibrated", p_cal)]:
            s = mc.score(p, y_all[te], neutral_all[te], keys[te], log_tau)
            rows.append({"eval": "run_split", "seed": seed, "variant": name, "beta": beta, **s})
            for r in mc.coverage_rows(p[~neutral_all[te]], y_all[te][~neutral_all[te]], log_tau):
                cover.append({"seed": seed, "variant": name, **r})
        cell_tab.append(cell_rows("run_split", seed, p_raw, p_cal, y_all[te], neutral_all[te], meta, te))
        r_raw, r_cal = rows[-2], rows[-1]
        print(f"  seed {seed}: beta {beta:+.4f}  decisive acc raw {r_raw['accuracy']:.3f} -> cal "
              f"{r_cal['accuracy']:.3f}  all {r_raw['accuracy_all']:.3f} -> {r_cal['accuracy_all']:.3f}  "
              f"neutral {r_raw['accuracy_neutral']:.3f} -> {r_cal['accuracy_neutral']:.3f}")
    return rows, cell_tab, cover


def lowo(D, mA, cells, log_tau, seeds, epochs):
    meta, keys = D["meta"], D["keys"]
    spec = dict(mc.EXPERIMENTS)[MODEL]
    y_all = mc.attach(meta, cells)
    neutral_all = mc.attach(meta, cells, "neutral") == 1
    usable = meta["active"].to_numpy() & ~np.isnan(y_all)
    run_id, wl = meta["run_id"].to_numpy(), meta["workload"].to_numpy()
    lconc = D["lconc"].astype(float)
    rows = []
    for seed in seeds:
        pooled = {"raw": [], "calibrated": []}
        for w in sorted(set(wl[usable])):
            te = np.flatnonzero(usable & (wl == w))
            rest = np.flatnonzero(usable & (wl != w))
            a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
                        .split(rest, groups=run_id[rest]))
            tr, va = rest[a], rest[b]
            f = mc.fit(spec, D, mA, y_all[tr], tr, va, y_all[va], seed, epochs)
            beta = fit_beta(y_all[va] - f.predict(D, va), lconc[va])
            p = f.predict(D, te)
            pooled["raw"].append((p, te))
            pooled["calibrated"].append((p + beta * lconc[te], te))
        for name, parts in pooled.items():
            p = np.concatenate([x for x, _ in parts])
            te = np.concatenate([i for _, i in parts])
            s = mc.score(p, y_all[te], neutral_all[te], keys[te], log_tau)
            rows.append({"eval": "lowo", "seed": seed, "variant": name, "beta": np.nan, **s})
        print(f"  LOWO seed {seed}: decisive acc raw {rows[-2]['accuracy']:.3f} -> cal {rows[-1]['accuracy']:.3f}")
    return rows


def artifact_beta(D, mA, cells, log_tau):
    """beta for the frozen weights, from the validation runs of their own seed-42 split."""
    meta = D["meta"]
    spec = dict(mc.EXPERIMENTS)[MODEL]
    params = json.loads((ARTIFACT / "model.json").read_text(encoding="utf-8"))
    y_all = mc.attach(meta, cells)
    usable = np.flatnonzero(meta["active"].to_numpy() & ~np.isnan(y_all))
    tr, va, te, y_tr, y_va = split_targets(meta, usable, DEFAULT_SEED)
    X = mc.make_inputs(spec, D["Xs"], meta["core"].to_numpy(), D["lconc"], mA)
    model = mc.MLP(X.shape[1])
    model.load_state_dict(torch.load(ARTIFACT / "model.pt", weights_only=True))
    model.eval()
    sc = StandardScaler()
    sc.mean_, sc.scale_ = np.array(params["input_mean"]), np.array(params["input_scale"])
    sc.var_, sc.n_features_in_ = sc.scale_ ** 2, len(sc.mean_)
    lconc = D["lconc"].astype(float)
    beta = fit_beta(y_va[va] - mc.mlp_predict(model, sc, X[va]), lconc[va])
    return beta, params


def fmt(m, s):
    return f"{100 * m:.1f} ± {100 * s:.1f}"


def write_summary(per_seed, cells_tab, cover, log_tau, art_beta, path, args):
    g = per_seed.groupby(["eval", "variant"])
    lines = [
        "# Model C concurrency calibration",
        "",
        f"Generated by `analysis/calibrate_model_c.py` on {time.strftime('%Y-%m-%d')}. Model `{MODEL}`, "
        f"run-split seeds {args.seeds} (fresh), LOWO seeds {args.lowo_seeds}.",
        "",
        "calibrated = output + beta × log2(busy threads); beta fitted on each seed's validation runs.",
        "",
        "| Eval | Variant | Accuracy (decisive) | Neutral acc. | All-window acc. | Cell acc. | MAE (speedup) | beta |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (ev, var), d in g:
        lines.append(f"| {ev} | {var} | {fmt(d['accuracy'].mean(), d['accuracy'].std(ddof=0))} | "
                     f"{100 * d['accuracy_neutral'].mean():.1f} | {fmt(d['accuracy_all'].mean(), d['accuracy_all'].std(ddof=0))} | "
                     f"{100 * d['cell_accuracy'].mean():.1f} | {d['mae_speedup'].mean():.3f} | "
                     f"{'' if d['beta'].isna().all() else f'{d.beta.mean():+.4f} ± {d.beta.std(ddof=0):.4f}'} |")
    c = cells_tab.groupby(mc.CELL).agg(n=("n", "sum"), raw=("raw", "mean"), cal=("cal", "mean"),
                                       y=("y", "first"), neutral=("neutral", "first")).reset_index()
    lines += ["", "## Per cell (test windows, mean over seeds; speedup = exp(mean log))", "",
              "| Cell | Windows | Raw | Calibrated | Measured | Label |", "|---|---|---|---|---|---|"]
    for _, r in c.iterrows():
        lab = "neutral" if r["neutral"] else ("P" if r["y"] > log_tau else "E")
        lines.append(f"| {r['workload']} {r['thread_count']}t phase {r['phase']} | {int(r['n'])} | "
                     f"{np.exp(r['raw']):.3f} | {np.exp(r['cal']):.3f} | {np.exp(r['y']):.3f} | {lab} |")
    cv = cover.groupby(["variant", "margin"])[["coverage", "accuracy"]].mean().reset_index()
    lines += ["", "## Acting only when confident (decisive test windows)", "",
              "| Variant | margin | share acted on | accuracy |", "|---|---|---|---|"]
    for _, r in cv.iterrows():
        lines.append(f"| {r['variant']} | {r['margin']:.2f} | {100 * r['coverage']:.0f}% | {100 * r['accuracy']:.1f}% |")
    if art_beta is not None:
        lines += ["", f"Frozen artifact (seed {DEFAULT_SEED} weights, unchanged): beta = {art_beta:+.4f}, "
                      "written to models/core_preference/model.json \"calibration\"."]
    lines += ["", "Note: the form of the fix was chosen after an in-sample look at the frozen model on all "
                  "runs; beta itself never sees test runs."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--lowo-seeds", type=int, nargs="+", default=LOWO_SEEDS)
    ap.add_argument("--no-lowo", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--write-artifact", action="store_true")
    args = ap.parse_args()
    epochs = mc.EPOCHS
    if args.quick:
        args.seeds, args.lowo_seeds, epochs = args.seeds[:1], args.lowo_seeds[:1], 30
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    mA = mc.ModelA()
    D = mc.load_data(mA)
    meta = D["meta"]
    D["keys"] = meta[mc.CELL].astype(str).agg("|".join, axis=1).to_numpy()
    tau, _ = mc.energy_threshold(mc.run_level_energy())
    log_tau = float(np.log(tau))
    cells = mc.cell_targets(meta, np.ones(len(meta), bool), log_tau, seed=0)

    print("Run split (fresh seeds)...")
    rows, cell_tab, cover = run_split(D, mA, cells, log_tau, args.seeds, epochs)
    if not args.no_lowo:
        print("Leave one workload out...")
        rows += lowo(D, mA, cells, log_tau, args.lowo_seeds, epochs)
    per_seed = pd.DataFrame(rows)
    cells_tab = pd.concat(cell_tab, ignore_index=True)
    cover = pd.DataFrame(cover)

    art_beta = None
    if args.write_artifact and "members" in json.loads((ARTIFACT / "model.json").read_text(encoding="utf-8")):
        raise SystemExit("models/core_preference/ now holds the 10-network refit (analysis/ensemble_model_c.py); "
                         "the calibration was rejected and is not written to it.")
    if args.write_artifact:
        art_beta, params = artifact_beta(D, mA, cells, log_tau)
        params["calibration"] = {
            "type": "concurrency_offset",
            "beta": art_beta,
            "applies_to": "log2_busy_threads_in_process",
            "rule": "calibrated = output + beta * log2_busy_threads_in_process; use calibrated in the "
                    "decision rule (prefer P if calibrated > log_tau)",
            "fitted_on": f"validation runs of the seed-{DEFAULT_SEED} split (not the training or test runs)",
            "added": time.strftime("%Y-%m-%d"),
            "script": "analysis/calibrate_model_c.py",
        }
        (ARTIFACT / "model.json").write_text(json.dumps(params), encoding="utf-8")
        mpath = ARTIFACT / "metrics.json"
        metrics = json.loads(mpath.read_text(encoding="utf-8"))
        cal = per_seed[per_seed["variant"] == "calibrated"]
        metrics["calibration"] = {
            "beta": art_beta,
            "fresh_seeds": args.seeds,
            "multi_seed_mean_std": {
                ev: {f"{k}_{s}": float(getattr(d[k], s)()) if s == "mean" else float(d[k].std(ddof=0))
                     for k in ["accuracy", "accuracy_neutral", "accuracy_all", "cell_accuracy", "mae_speedup"]
                     for s in ["mean", "std"]}
                for ev, d in cal.groupby("eval")},
            "raw_same_seeds": {
                ev: {"accuracy_mean": float(d["accuracy"].mean()), "accuracy_std": float(d["accuracy"].std(ddof=0)),
                     "accuracy_all_mean": float(d["accuracy_all"].mean())}
                for ev, d in per_seed[per_seed["variant"] == "raw"].groupby("eval")},
            "note": "Weights unchanged. The uncalibrated multi-seed numbers above (seeds 15-24) stay valid "
                    "for the raw output; report calibrated numbers from these fresh seeds.",
        }
        mpath.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"Artifact beta = {art_beta:+.4f} written to {ARTIFACT / 'model.json'}")

    per_seed.to_csv(OUT_DIR / "per_seed.csv", index=False)
    cells_tab.to_csv(OUT_DIR / "cells.csv", index=False)
    cover.to_csv(OUT_DIR / "coverage.csv", index=False)
    write_summary(per_seed, cells_tab, cover, log_tau, art_beta, OUT_DIR / "summary.md", args)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Results in {OUT_DIR}")


if __name__ == "__main__":
    main()
