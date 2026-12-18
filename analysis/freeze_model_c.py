"""
Freeze the chosen Model C variant (core-type preference) as a deployable artifact.

Chosen: see MODEL_NAME below and the reasoning in PROJECT_CONTEXT.md (Model C, 2026-11-28).

Trains once with DEFAULT_SEED on the same run-level split as analysis/model_c.py (training
targets from training runs only, val for early stopping, test held out), then writes to
models/core_preference/:
  model.pt      - PyTorch state dict
  model.json    - MLP weights, input scaler, input layout, tau and decision rule as plain
                  lists, loadable with the json module alone (for service/)
  metrics.json  - this seed's test metrics + the multi-seed numbers from results/model_c/

Inputs at run time (see input_layout in model.json), all from the thread's latest 4-bin window:
the Model A embedding (models/phase_discovery/: scaler.npz -> autoencoder encoder), its distances
to the 4 Model A centroids, the scaler.npz-scaled window itself (4 bins x 8 features, bin-major),
1.0 if the thread is on a P-core now, and log2(max(1, number of busy threads in the same process
over that window)); a thread is busy in a 0.5 s bin when it has >= 0.5 G reference cycles per
second (CPU_CLK_UNHALTED.REF_TSC).
Output: predicted log(P/E speedup). Prefer P if output > log_tau; confidence = |output - log_tau|.

Verifies that a pure-Python forward pass over model.json reproduces the PyTorch predictions.

Run:  python analysis/freeze_model_c.py      (requires results/model_c/summary.csv)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from analysis.seeding import DEFAULT_SEED
from analysis import model_c as mc
from analysis import model_b_v2 as v2

MODEL_NAME = mc.CHOSEN
OUT = mc.ROOT / "models" / "core_preference"
LAYOUTS = {
    ("emb", False): [("model_a_embedding", 8)],
    ("emb", True): [("model_a_embedding", 8), ("log2_busy_threads_in_process", 1)],
    ("emb_core", True): [("model_a_embedding", 8), ("on_p_core", 1), ("log2_busy_threads_in_process", 1)],
    ("ctx", True): [("model_a_embedding", 8), ("model_a_centroid_distances", 4),
                    ("model_a_scaled_window_bin_major", 32), ("on_p_core", 1),
                    ("log2_busy_threads_in_process", 1)],
}


def pure_python_forward(params: dict, x: list) -> float:
    """MLP forward pass with lists only: what service/ will do. Returns predicted log speedup."""
    x = [(xi - m) / s for xi, m, s in zip(x, params["input_mean"], params["input_scale"])]
    for layer in params["layers"]:
        x = [sum(w * xi for w, xi in zip(row, x)) + b for row, b in zip(layer["weight"], layer["bias"])]
        if layer["relu"]:
            x = [max(0.0, v) for v in x]
    return x[0]


def main():
    current = OUT / "model.json"
    if current.exists() and "members" in json.loads(current.read_text(encoding="utf-8")) and "--force" not in sys.argv:
        raise SystemExit("models/core_preference/ holds the deployed 10-network refit (analysis/ensemble_model_c.py, "
                         "2026-11-30). This script would replace it with the old single seed-42 model; pass --force "
                         "if that is really wanted. The single model is archived in "
                         "models/archive_single_seed42_2026-11-30/.")
    if not (mc.OUT_DIR / "summary.csv").exists():
        raise SystemExit("Run analysis/model_c.py first (needs results/model_c/summary.csv).")
    spec = dict(mc.EXPERIMENTS)[MODEL_NAME]
    layout_key = (spec["feats"], bool(spec.get("conc")))
    assert spec["kind"] == "mlp" and layout_key in LAYOUTS, f"no input layout for {layout_key}"

    mA = mc.ModelA()
    D = mc.load_data(mA)
    meta = D["meta"]
    tau, _ = mc.energy_threshold(mc.run_level_energy())
    log_tau = float(np.log(tau))

    # Same split and target construction as model_c.run_split_eval for one seed.
    cells = mc.cell_targets(meta, np.ones(len(meta), bool), log_tau, seed=0)
    y_all = mc.attach(meta, cells)
    neutral = mc.attach(meta, cells, "neutral") == 1
    usable = np.flatnonzero(meta["active"].to_numpy() & ~np.isnan(y_all))
    run_id = meta["run_id"].to_numpy()
    tr_u, va_u, te_u = v2.split_runs(run_id[usable], DEFAULT_SEED)
    tr, va, te = usable[tr_u], usable[va_u], usable[te_u]
    m_tr = np.zeros(len(meta), bool)
    m_tr[tr] = True
    y_tr = mc.attach(meta, mc.cell_targets(meta, m_tr))
    tr = tr[~np.isnan(y_tr[tr])]
    m_va = m_tr.copy()
    m_va[va] = True
    y_va = mc.attach(meta, mc.cell_targets(meta, m_va))
    va = va[~np.isnan(y_va[va])]

    core = meta["core"].to_numpy()
    X = mc.make_inputs(spec, D["Xs"], core, D["lconc"], mA)
    model, sc = mc.train_mlp(X[tr], y_tr[tr], X[va], y_va[va], DEFAULT_SEED, mc.EPOCHS)
    pred = mc.mlp_predict(model, sc, X[te])
    keys = meta[mc.CELL].astype(str).agg("|".join, axis=1).to_numpy()
    test_metrics = mc.score(pred, y_all[te], neutral[te], keys[te], log_tau)
    print(f"Seed {DEFAULT_SEED} test: " + ", ".join(f"{k} {v:.3f}" for k, v in test_metrics.items()))
    if DEFAULT_SEED in mc.SELECTION_SEEDS:
        print("  (this split is one of the design-selection seeds; report the multi-seed numbers)")

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), OUT / "model.pt")
    sd = {k: v.numpy().tolist() for k, v in model.state_dict().items()}
    linear = sorted({k.rsplit(".", 1)[0] for k in sd}, key=lambda k: int(k.split(".")[1]))
    layout = LAYOUTS[layout_key]
    assert sum(n for _, n in layout) == X.shape[1]
    params = {
        "model": MODEL_NAME,
        "tau": tau,
        "log_tau": log_tau,
        "input_layout": [{"name": n, "size": s} for n, s in layout],
        "input_source": "model_a_embedding = Model A encoder(scaler.npz-scaled 4-bin window), "
                        "models/phase_discovery/; model_a_centroid_distances = Euclidean distance of "
                        "the embedding to each row of kmeans_centroids.npy; model_a_scaled_window_bin_major "
                        "= the scaler.npz-scaled window, bin 0 features 0-7 then bin 1, ...; "
                        "log2_busy_threads_in_process = log2(max(1, mean over "
                        "the window's 4 bins of the number of the process's threads with REF_TSC/0.5 s "
                        ">= min_ref_rate)); on_p_core = 1.0 if the thread is on a P-core now",
        "input_mean": sc.mean_.tolist(),
        "input_scale": sc.scale_.tolist(),
        "layers": [{"weight": sd[f"{k}.weight"], "bias": sd[f"{k}.bias"], "relu": i < len(linear) - 1}
                   for i, k in enumerate(linear)],
        "output": "predicted log(P/E speedup); prefer P-core if output > log_tau; "
                  "confidence = |output - log_tau| (act only above a margin)",
        "label": {"speed": "INST_RETIRED.ANY / CPU_CLK_UNHALTED.REF_TSC over the window",
                  "cell": mc.CELL, "min_ref_rate": mc.MIN_REF_RATE,
                  "neutral": f"{mc.CI_LEVEL}% run-bootstrap interval of the cell speedup contains tau"},
    }
    (OUT / "model.json").write_text(json.dumps(params), encoding="utf-8")

    loaded = json.loads((OUT / "model.json").read_text(encoding="utf-8"))
    check = np.arange(min(500, len(te)))
    py = np.array([pure_python_forward(loaded, X[te[i]].astype(float).tolist()) for i in check])
    max_err = float(np.abs(py - pred[check]).max())
    agree = float(((py > log_tau) == (pred[check] > log_tau)).mean())
    print(f"Pure-Python forward pass: max |diff| {max_err:.2e}, same preference on {agree:.1%} "
          f"of {len(check)} test windows")
    assert max_err < 1e-4 and agree == 1.0

    summary = pd.read_csv(mc.OUT_DIR / "summary.csv")
    multi = {}
    for ev in ["run_split", "lowo"]:
        row = summary[(summary["eval"] == ev) & (summary["model"] == MODEL_NAME)]
        if len(row):
            multi[ev] = {c: float(row.iloc[0][c]) for c in summary.columns if c.endswith(("_mean", "_std"))}
    (OUT / "metrics.json").write_text(json.dumps({
        "model": MODEL_NAME, "tau": tau, "split": "GroupShuffleSplit by run_id", "train_seed": DEFAULT_SEED,
        "this_artifact_test_metrics": test_metrics,
        "multi_seed_mean_std": multi,
        "note": "Report the multi-seed numbers; the single-seed numbers describe this artifact only.",
    }, indent=2), encoding="utf-8")
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
