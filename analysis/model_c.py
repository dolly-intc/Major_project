"""
Model C: core-type preference (Stage 3b).

Question: for a 2 s window of a thread's behaviour, is a P-core worth it?

Why not "which core is faster": P-cores are faster than E-cores for every workload in the
dataset (1.2-1.9x instructions per running second), so that label would always say P.
The useful question is whether the phase speeds up *enough* on a P-core to pay back the
extra power a P-core draws (student's decision 2026-11-28: energy break-even threshold).

Label (per window, measured, never hand-assigned):
  speed    = INST_RETIRED.ANY / CPU_CLK_UNHALTED.REF_TSC over the window's 4 bins.
             REF_TSC ticks at a fixed rate while the core is running, so this is
             instructions per running second (IPC x clock speed); idle time is excluded.
             These are fixed-function counters, measured on both core types in every bin
             (no multiplexing, no carry-forward needed).
  cell     = (workload, thread_count, Model A phase). Every cell was run on P-cores and on
             E-cores (5 reps each), so it has a matched P/E pair.
  speedup  = median speed of the cell's P-core windows / median speed of its E-core windows.
  target y = log(speedup) of the window's cell (regression target, both core types).
  tau      = energy break-even: median over fixed-length configurations of
             (average package power on P runs / on E runs). A phase prefers P when
             speedup > tau, i.e. when P finishes the same work for less energy.
  neutral  = the cell's 90% bootstrap interval for the speedup (resampling runs on each side)
             contains tau: the data cannot tell which core costs less energy, so either
             choice is acceptable. These windows are excluded from the headline accuracy and
             reported separately. 8 of 19 cells (mostly multi-threaded x264/zstd) are neutral.
  Only "active" windows count (>= MIN_REF_RATE reference cycles per second), and a cell needs
  >= MIN_WINDOWS active windows from >= MIN_RUNS runs on each core type. Windows that mix two
  threads (thread-id reuse, see window_counters) are excluded.

Inputs available to the live service:
  Xs           Model A's scaled 4-bin x 8-feature window
  embedding    Model A encoder(Xs), 8-d
  core         1 if the thread is on a P-core now
  concurrency  log2 of the number of busy threads in the same run (process) over the window,
               counted from the same fixed counters. Added because the per-thread speedup
               depends on how many sibling threads compete (e.g. zstd 1 thread: 1.38x,
               8 threads: 1.52-1.66x) while the thread's own counters look the same.

Models (regression on y; preference = prediction > log(tau)):
  constant        train mean (always one class)
  phase_lookup    mean y per Model A phase - what the phase id alone tells you
  dsts_score      hand-crafted DSTS-style score (Mishra & Kar [15]):
                  (ipc/8 + retiring) - (mem_stall_frac + be_bound), fixed formula, with a
                  1-D linear fit to y on train (only scale/offset is learned)
  gbdt_raw_conc   gradient-boosted trees on raw window + core + concurrency
  ridge_emb_conc  linear on embedding + concurrency
  mlp_emb         MLP regression head on the embedding only (the methodology's original head)
  mlp_emb_conc    + concurrency (first choice, seeds 0-4)
  mlp_emb_core_conc / mlp_raw_conc   input ablations
  mlp_ctx_conc    embedding + centroid distances + raw window + core + concurrency  <- chosen, frozen
  cell_oracle     mean y per (workload, threads, phase) from train - uses metadata the
                  live service does not have; a ceiling, not a competitor (run split only)

Model selection vs reporting: the concurrency input and a first choice (mlp_emb_conc) were made
on run-split seeds 0-4 (exploration 2026-11-28, including training-weight variants that did not
help). Seeds 5-14 then showed the richer-input models ahead, and the student switched the frozen
model to mlp_ctx_conc. Seeds 0-14 have therefore all informed the choice; the reported numbers
use fresh seeds 15-24.

Evaluations:
  run split  - Model B v2 protocol: GroupShuffleSplit by run_id (70/15/15). Training targets
               come from training runs only; test targets and neutral flags from all runs.
  LOWO       - leave one workload out: train on the other workloads, test on the unseen one.
               The honest "new application" test.

Writes only to results/model_c/. Never touches models/ (see freeze_model_c.py).

Run:  python analysis/model_c.py                 (10 seeds run split, 3 seeds LOWO, ~15 min)
      python analysis/model_c.py --quick         (1 seed each, short training; smoke test)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent))
from analysis.load_dataset import load_timelines, DATA_ROOT
from analysis.features import extract_features, get_phase_features, PHASE_FEATURES, IPC_MAX
from analysis.windows import create_windows
from analysis.model_a import Autoencoder
from analysis.seeding import set_seed
from analysis import model_b_v2 as v2

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "results" / "model_c"
MODEL_A_DIR = ROOT / "models" / "phase_discovery"

# Labels
WINDOW_BINS = 4
BIN_SEC = 0.5
MIN_REF_RATE = 0.5e9      # active: >= 0.5 G reference cycles/s (max observed ~2.9 G)
MIN_WINDOWS = 10          # per core type, per cell
MIN_RUNS = 2              # per core type, per cell
SPAN_TOL = 0.05           # fixed-length config: P and E median spans within 5%
CI_LEVEL = 90             # neutral if the bootstrap interval contains tau
N_BOOT = 1000
CELL = ["workload", "thread_count", "phase"]

# Training
HIDDEN = (32, 16)
DROPOUT = 0.1
BATCH = 256
EPOCHS = 200
PATIENCE = 15
LR = 1e-3
WEIGHT_DECAY = 1e-4
SELECTION_SEEDS = list(range(15))          # used while choosing the design; not reported
DEFAULT_SEEDS = list(range(15, 25))
DEFAULT_LOWO_SEEDS = [15, 16, 17]
MARGINS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]   # |pred - log tau| confidence cut-offs
TAU_SENSITIVITY = [1.30, 1.35, 1.40, 1.45, 1.50, 1.55, 1.60, 1.65]
PERM_REPEATS = 3

EXPERIMENTS = [
    ("constant",          {"kind": "constant"}),
    ("phase_lookup",      {"kind": "phase_lookup"}),
    ("dsts_score",        {"kind": "dsts"}),
    ("gbdt_raw_conc",     {"kind": "gbdt",  "feats": "raw_core", "conc": True}),
    ("ridge_emb_conc",    {"kind": "ridge", "feats": "emb", "conc": True}),
    ("mlp_emb",           {"kind": "mlp",   "feats": "emb", "conc": False}),
    ("mlp_emb_conc",      {"kind": "mlp",   "feats": "emb", "conc": True}),
    ("mlp_emb_core_conc", {"kind": "mlp",   "feats": "emb_core", "conc": True}),
    ("mlp_raw_conc",      {"kind": "mlp",   "feats": "raw_core", "conc": True}),
    ("mlp_ctx_conc",      {"kind": "mlp",   "feats": "ctx", "conc": True}),
    ("cell_oracle",       {"kind": "cell_oracle"}),
]
CHOSEN = "mlp_ctx_conc"
IMPORTANCE_MODELS = ["gbdt_raw_conc", "mlp_emb_conc", "mlp_ctx_conc"]

EXPERIMENT_NOTES = {
    "constant": "train-mean speedup (always one class)",
    "phase_lookup": "mean speedup of the window's Model A phase",
    "dsts_score": "fixed hand-crafted compute-minus-memory score, linear fit to speedup",
    "gbdt_raw_conc": "gradient-boosted trees, raw window + core + concurrency",
    "ridge_emb_conc": "linear, embedding + concurrency",
    "mlp_emb": "MLP head on the 8-d Model A embedding only",
    "mlp_emb_conc": "MLP head, embedding + concurrency (first choice)",
    "mlp_emb_core_conc": "MLP, embedding + current core type + concurrency",
    "mlp_raw_conc": "MLP, raw window + core + concurrency (no embedding)",
    "mlp_ctx_conc": "MLP, embedding + centroid distances + raw window + core + concurrency (chosen)",
    "cell_oracle": "ceiling: mean speedup of (workload, threads, phase); not available live",
}
PORTABILITY = {"constant": "trivial", "phase_lookup": "trivial (lookup)", "dsts": "trivial (formula)",
               "gbdt": "hard (export + walk trees)", "ridge": "trivial (dot product)",
               "mlp": "easy (3 matrix multiplies)", "cell_oracle": "not deployable"}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

class ModelA:
    """Frozen Model A (scaler, encoder, centroids), as in model_b_v2.load_windows()."""

    def __init__(self):
        s = np.load(MODEL_A_DIR / "scaler.npz")
        self.scaler = StandardScaler()
        self.scaler.mean_, self.scaler.scale_ = s["mean"], s["scale"]
        self.scaler.var_ = self.scaler.scale_ ** 2
        self.scaler.n_features_in_ = len(self.scaler.mean_)
        self.centroids = np.load(MODEL_A_DIR / "kmeans_centroids.npy")
        self.encoder = Autoencoder(len(self.scaler.mean_), hidden_dim=16, latent_dim=8)
        self.encoder.load_state_dict(torch.load(MODEL_A_DIR / "autoencoder.pt", weights_only=True))
        self.encoder.eval()

    def embed_scaled(self, Xs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.encoder.encode(torch.tensor(Xs, dtype=torch.float32)).numpy()

    def dists(self, emb: np.ndarray) -> np.ndarray:
        return cdist(emb, self.centroids, metric="euclidean")


def _expand(meta: pd.DataFrame, cols) -> pd.DataFrame:
    """One row per (window, bin) for the window's 4 consecutive bins."""
    w = meta[cols + ["window_start_sec"]].reset_index(names="wid")
    return pd.concat([w.assign(bin_start_sec=(w["window_start_sec"] + BIN_SEC * j).round(3))
                      for j in range(WINDOW_BINS)])


def window_counters(df: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Sum the fixed counters over each window's 4 bins, plus the window's mean concurrency.

    nbins != 4 flags a window whose (run_id, tid) has two rows for one bin: Windows reused the
    thread id for a second thread in 9 runs, so windows.py (which groups by tid) mixed two
    threads in ~2% of windows. Those windows are excluded from Model C (see load_data).
    """
    bins = df[["run_id", "tid", "bin_start_sec", "INST_RETIRED.ANY", "CPU_CLK_UNHALTED.REF_TSC"]].copy()
    bins["bin_start_sec"] = bins["bin_start_sec"].round(3)
    long = _expand(meta, ["run_id", "tid"]).merge(bins, on=["run_id", "tid", "bin_start_sec"], how="left")
    agg = long.groupby("wid").agg(inst=("INST_RETIRED.ANY", "sum"), ref=("CPU_CLK_UNHALTED.REF_TSC", "sum"),
                                  nbins=("INST_RETIRED.ANY", "count"))
    # Concurrency: busy threads of the same run in each bin (what the service sees per process).
    bins["busy"] = bins["CPU_CLK_UNHALTED.REF_TSC"] / BIN_SEC >= MIN_REF_RATE
    conc = bins.groupby(["run_id", "bin_start_sec"])["busy"].sum().rename("busy_threads").reset_index()
    lc = _expand(meta, ["run_id"]).merge(conc, on=["run_id", "bin_start_sec"], how="left")
    agg["concurrency"] = lc.groupby("wid")["busy_threads"].mean()
    return agg.sort_index()


def load_data(mA: ModelA) -> dict:
    print("Loading timeline data...")
    df = load_timelines()
    df_phase = get_phase_features(extract_features(df))
    feature_cols = [c for c in PHASE_FEATURES if c in df_phase.columns]
    assert feature_cols == PHASE_FEATURES
    X, meta = create_windows(df_phase, feature_cols=feature_cols)
    meta = meta.reset_index(drop=True)
    Xs = mA.scaler.transform(X).astype(np.float32)
    emb = mA.embed_scaled(Xs)
    # Same phase ids as model_b_v2.load_windows() (nearest centroid in the latent space).
    meta["phase"] = mA.dists(emb).argmin(axis=1)

    c = window_counters(df, meta)
    dur = WINDOW_BINS * BIN_SEC
    meta["inst"], meta["ref"] = c["inst"].values, c["ref"].values
    meta["ref_rate"] = meta["ref"] / dur
    meta["speed"] = meta["inst"] / meta["ref"].where(meta["ref"] > 0)
    meta["concurrency"] = c["concurrency"].fillna(0).values
    span = (meta["window_end_sec"] - meta["window_start_sec"]).round(3)
    meta["clean"] = (c["nbins"].values == WINDOW_BINS) & (span == dur)
    meta["active"] = meta["clean"] & (meta["ref_rate"] >= MIN_REF_RATE) & meta["speed"].notna()
    meta["core"] = (meta["core_type"] == "p").astype(np.float32)
    lconc = np.log2(np.maximum(meta["concurrency"].to_numpy(), 1.0)).astype(np.float32)
    return {"X": X.astype(np.float32), "Xs": Xs, "lconc": lconc, "meta": meta}


def run_level_energy() -> pd.DataFrame:
    """One row per usable run: power, energy, span. Same run selection as load_dataset."""
    rows = []
    for folder in ["stage1_v4", "stage1_v4_7zip"]:
        for d in sorted((DATA_ROOT / folder).iterdir()):
            f = d / "results.json"
            if not f.is_file():
                continue
            r = json.loads(f.read_text())
            if r.get("status") != "ok":
                continue
            if (r["workload"] == "7zip") != (folder == "stage1_v4_7zip"):
                continue
            e = r.get("energy") or {}
            if not e.get("avg_power_mw"):
                continue
            rows.append({"run_id": r["run_id"], "workload": r["workload"], "thread_count": r["thread_count"],
                         "core_type": r["core_type"], "span_sec": r.get("workload_span_sec"),
                         "avg_power_w": e["avg_power_mw"] / 1000, "energy_j": e["total_energy_mj"] / 1000,
                         "instructions": (r.get("aggregate") or {}).get("total_instructions")})
    return pd.DataFrame(rows)


def energy_threshold(runs: pd.DataFrame):
    """tau = median over fixed-length configs of P/E average package power."""
    g = runs.groupby(["workload", "thread_count", "core_type"]).agg(
        power=("avg_power_w", "median"), span=("span_sec", "median"), n=("run_id", "size")).unstack("core_type")
    g = g.dropna()
    cfg = pd.DataFrame({
        "runs_p": g["n"]["p"], "runs_e": g["n"]["e"],
        "span_p": g["span"]["p"], "span_e": g["span"]["e"],
        "power_p_w": g["power"]["p"], "power_e_w": g["power"]["e"],
    })
    cfg["power_ratio"] = cfg["power_p_w"] / cfg["power_e_w"]
    cfg["fixed_length"] = (cfg["span_p"] / cfg["span_e"] - 1).abs() <= SPAN_TOL
    tau = float(cfg.loc[cfg["fixed_length"], "power_ratio"].median())
    return tau, cfg.reset_index()


def cell_targets(meta: pd.DataFrame, mask: np.ndarray, log_tau: float = None, seed: int = 0) -> pd.DataFrame:
    """Per-cell matched P/E speeds from the active windows in `mask`.

    With log_tau, also a run-level bootstrap interval of the log speedup and the neutral flag.
    """
    m = meta[mask & meta["active"].values]
    g = m.groupby(CELL + ["core_type"]).agg(speed=("speed", "median"), n=("speed", "size"),
                                            runs=("run_id", "nunique")).unstack("core_type")
    g = g.dropna()
    ok = ((g["n"]["p"] >= MIN_WINDOWS) & (g["n"]["e"] >= MIN_WINDOWS)
          & (g["runs"]["p"] >= MIN_RUNS) & (g["runs"]["e"] >= MIN_RUNS))
    g = g[ok]
    out = pd.DataFrame({"windows_p": g["n"]["p"].astype(int), "windows_e": g["n"]["e"].astype(int),
                        "runs_p": g["runs"]["p"].astype(int), "runs_e": g["runs"]["e"].astype(int),
                        "speed_p": g["speed"]["p"], "speed_e": g["speed"]["e"]})
    out["log_speedup"] = np.log(out["speed_p"] / out["speed_e"])
    if log_tau is None:
        return out
    rng = np.random.default_rng(seed)
    lo, hi = [], []
    groups = dict(list(m.groupby(CELL)))
    for key in out.index:
        cg = groups[key]
        side = {c: [s["speed"].to_numpy() for _, s in cg[cg["core_type"] == c].groupby("run_id")] for c in "pe"}
        bs = np.empty(N_BOOT)
        for b in range(N_BOOT):
            med = {c: np.median(np.concatenate([side[c][i] for i in rng.integers(0, len(side[c]), len(side[c]))]))
                   for c in "pe"}
            bs[b] = np.log(med["p"] / med["e"])
        a = (100 - CI_LEVEL) / 2
        lo.append(np.percentile(bs, a))
        hi.append(np.percentile(bs, 100 - a))
    out["log_lo"], out["log_hi"] = lo, hi
    out["neutral"] = (out["log_lo"] <= log_tau) & (log_tau <= out["log_hi"])
    return out


def attach(meta: pd.DataFrame, cells: pd.DataFrame, col: str = "log_speedup") -> np.ndarray:
    """A cell column for each window (NaN if the window's cell is not valid)."""
    key = pd.MultiIndex.from_frame(meta[CELL])
    return cells[col].reindex(key).to_numpy(dtype=float)


# ----------------------------------------------------------------------------
# Inputs and models
# ----------------------------------------------------------------------------

def dsts_score(X: np.ndarray) -> np.ndarray:
    """Hand-crafted compute-minus-memory score from the unscaled window (mean over 4 bins)."""
    f = X.reshape(len(X), WINDOW_BINS, len(PHASE_FEATURES)).mean(axis=1)
    i = {n: k for k, n in enumerate(PHASE_FEATURES)}
    compute = f[:, i["ipc"]] / IPC_MAX + f[:, i["retiring"]]
    memory = f[:, i["mem_stall_frac"]] + f[:, i["be_bound"]]
    return (compute - memory)[:, None]


def make_inputs(spec: dict, Xs: np.ndarray, core: np.ndarray, lconc: np.ndarray, mA: ModelA) -> np.ndarray:
    """Model input matrix; embeddings are recomputed from Xs so permutation importance flows through."""
    feats = spec["feats"]
    if feats == "raw_core":
        parts = [Xs, core[:, None]]
    else:
        emb = mA.embed_scaled(Xs)
        parts = {"emb": [emb], "emb_core": [emb, core[:, None]],
                 "ctx": [emb, mA.dists(emb), Xs, core[:, None]]}[feats]
    if spec.get("conc"):
        parts = parts + [lconc[:, None]]
    return np.hstack(parts)


class MLP(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        layers, d = [], d_in
        for h in HIDDEN:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(DROPOUT)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(Xtr, ytr, Xva, yva, seed: int, epochs: int, history: list = None):
    """MSE regression with early stopping on validation MSE. Returns (model, input scaler)."""
    set_seed(seed)
    sc = StandardScaler().fit(Xtr)
    xt = torch.tensor(sc.transform(Xtr), dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    xv = torch.tensor(sc.transform(Xva), dtype=torch.float32)
    yv = torch.tensor(yva, dtype=torch.float32)
    model = MLP(xt.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        tr_loss = 0.0
        for b in range(0, len(xt), BATCH):
            idx = perm[b:b + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            va = loss_fn(model(xv), yv).item()
        if history is not None:
            history.append({"epoch": ep + 1, "train_mse": tr_loss / len(xt), "val_mse": va})
        if va < best - 1e-6:
            best, bad = va, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, sc


def mlp_predict(model, sc, X):
    with torch.no_grad():
        return model(torch.tensor(sc.transform(X), dtype=torch.float32)).numpy()


class Fitted:
    """A trained model plus how to build its inputs, so it can be re-scored (permutation)."""

    def __init__(self, predict_fn):
        self.predict_fn = predict_fn

    def predict(self, D, idx, Xs=None, lconc=None):
        return self.predict_fn(idx, D["Xs"][idx] if Xs is None else Xs,
                               D["lconc"][idx] if lconc is None else lconc)


def fit(spec, D, mA, y_tr, tr, va, y_va, seed, epochs) -> Fitted:
    meta, kind = D["meta"], spec["kind"]
    core = meta["core"].to_numpy()
    mu = float(y_tr.mean())
    if kind == "constant":
        return Fitted(lambda idx, Xs, lc: np.full(len(idx), mu))
    if kind == "phase_lookup":
        ph = meta["phase"].to_numpy()
        table = pd.Series(y_tr).groupby(ph[tr]).mean().to_dict()
        return Fitted(lambda idx, Xs, lc: np.array([table.get(p, mu) for p in ph[idx]]))
    if kind == "cell_oracle":
        keys = D["keys"]
        table = pd.Series(y_tr).groupby(keys[tr]).mean().to_dict()
        return Fitted(lambda idx, Xs, lc: np.array([table.get(k, mu) for k in keys[idx]]))
    if kind == "dsts":
        lr = LinearRegression().fit(dsts_score(D["X"][tr]), y_tr)
        return Fitted(lambda idx, Xs, lc: lr.predict(dsts_score(D["X"][idx])))

    def inputs(idx, Xs, lc):
        return make_inputs(spec, Xs, core[idx], lc, mA)

    Xtr = inputs(tr, D["Xs"][tr], D["lconc"][tr])
    if kind == "ridge":
        sc = StandardScaler().fit(Xtr)
        r = Ridge(alpha=1.0).fit(sc.transform(Xtr), y_tr)
        return Fitted(lambda idx, Xs, lc: r.predict(sc.transform(inputs(idx, Xs, lc))))
    if kind == "gbdt":
        g = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=seed).fit(Xtr, y_tr)
        return Fitted(lambda idx, Xs, lc: g.predict(inputs(idx, Xs, lc)))
    if kind == "mlp":
        model, sc = train_mlp(Xtr, y_tr, inputs(va, D["Xs"][va], D["lconc"][va]), y_va, seed, epochs)
        f = Fitted(lambda idx, Xs, lc: mlp_predict(model, sc, inputs(idx, Xs, lc)))
        f.model, f.scaler = model, sc
        return f
    raise ValueError(kind)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def _acc(pred, y, log_tau):
    return float(((pred > log_tau) == (y > log_tau)).mean()) if len(y) else np.nan


def score(pred, y, neutral, keys, log_tau) -> dict:
    """Headline metrics on decisive (non-neutral) windows; neutral and all-window metrics alongside."""
    d = ~neutral
    yb, pb = y[d] > log_tau, pred[d] > log_tau
    out = {
        "n": int(len(y)), "n_decisive": int(d.sum()),
        "p_share_decisive": float(yb.mean()) if d.any() else np.nan,
        "accuracy": _acc(pred[d], y[d], log_tau),
        "balanced_acc": float(balanced_accuracy_score(yb, pb)) if 0 < yb.mean() < 1 else np.nan,
        "accuracy_neutral": _acc(pred[~d], y[~d], log_tau),
        "accuracy_all": _acc(pred, y, log_tau),
        "mae_speedup": float(np.abs(np.exp(pred) - np.exp(y)).mean()),
        "rmse_log": float(np.sqrt(((pred - y) ** 2).mean())),
    }
    c = pd.DataFrame({"k": keys, "p": pred, "y": y, "d": d}).groupby("k").agg(
        p=("p", "median"), y=("y", "first"), d=("d", "first"))
    cd = c[c["d"]]
    out["n_cells_decisive"] = len(cd)
    out["cell_accuracy"] = float(((cd["y"] > log_tau) == (cd["p"] > log_tau)).mean()) if len(cd) else np.nan
    out["cell_spearman"] = (float(spearmanr(c["p"], c["y"]).statistic)
                            if len(c) > 2 and c["p"].nunique() > 1 else np.nan)
    return out


def coverage_rows(pred, y, log_tau):
    """Decisive windows only: accuracy among the windows where |pred - log tau| >= margin."""
    rows = []
    for m in MARGINS:
        conf = np.abs(pred - log_tau) >= m
        rows.append({"margin": m, "coverage": float(conf.mean()), "accuracy": _acc(pred[conf], y[conf], log_tau)})
    return rows


def permutation_importance(fitted: Fitted, D, idx, y, log_tau, rng) -> list:
    base = fitted.predict(D, idx)
    base_mse, base_acc = float(((base - y) ** 2).mean()), _acc(base, y, log_tau)
    nf = len(PHASE_FEATURES)
    groups = {f: [b * nf + k for b in range(WINDOW_BINS)] for k, f in enumerate(PHASE_FEATURES)}
    groups["concurrency"] = None
    rows = []
    for f, cols in groups.items():
        d_mse, d_acc = [], []
        for _ in range(PERM_REPEATS):
            perm = rng.permutation(len(idx))
            if cols is None:
                p = fitted.predict(D, idx, lconc=D["lconc"][idx][perm])
            else:
                Xs = D["Xs"][idx].copy()
                Xs[:, cols] = Xs[perm][:, cols]
                p = fitted.predict(D, idx, Xs=Xs)
            d_mse.append(((p - y) ** 2).mean() - base_mse)
            d_acc.append(base_acc - _acc(p, y, log_tau))
        rows.append({"feature": f, "mse_increase": float(np.mean(d_mse)), "accuracy_drop": float(np.mean(d_acc))})
    return rows


# ----------------------------------------------------------------------------
# Evaluations
# ----------------------------------------------------------------------------

def run_split_eval(D, mA, cells_all, log_tau, seeds, epochs):
    meta, keys = D["meta"], D["keys"]
    y_all, neutral_all = attach(meta, cells_all), attach(meta, cells_all, "neutral") == 1
    usable = np.flatnonzero(meta["active"].to_numpy() & ~np.isnan(y_all))
    run_id = meta["run_id"].to_numpy()

    per_seed, cover, imp, sens, preds = [], [], [], [], []
    for seed in seeds:
        tr_u, va_u, te_u = v2.split_runs(run_id[usable], seed)
        tr, va, te = usable[tr_u], usable[va_u], usable[te_u]
        m_tr = np.zeros(len(meta), bool)
        m_tr[tr] = True
        y_tr = attach(meta, cell_targets(meta, m_tr))
        tr = tr[~np.isnan(y_tr[tr])]                    # cells measurable from training runs alone
        m_va = m_tr.copy()
        m_va[va] = True
        y_va = attach(meta, cell_targets(meta, m_va))
        va = va[~np.isnan(y_va[va])]
        y_te, n_te = y_all[te], neutral_all[te]
        print(f"  seed {seed}: train {len(tr)}  val {len(va)}  test {len(te)} windows "
              f"({int((~n_te).sum())} decisive, {len(set(run_id[te]))} test runs)")
        for name, spec in EXPERIMENTS:
            t0 = time.time()
            f = fit(spec, D, mA, y_tr[tr], tr, va, y_va[va], seed, epochs)
            p = f.predict(D, te)
            s = score(p, y_te, n_te, keys[te], log_tau)
            per_seed.append({"eval": "run_split", "seed": seed, "model": name, **s, "fit_sec": time.time() - t0})
            for r in coverage_rows(p[~n_te], y_te[~n_te], log_tau):
                cover.append({"seed": seed, "model": name, **r})
            for t in TAU_SENSITIVITY:
                lt = np.log(t)
                dec = ~((attach(meta, cells_all, "log_lo")[te] <= lt) & (lt <= attach(meta, cells_all, "log_hi")[te]))
                sens.append({"seed": seed, "model": name, "tau": t, "decisive_share": float(dec.mean()),
                             "p_share_decisive": float((y_te[dec] > lt).mean()) if dec.any() else np.nan,
                             "accuracy": _acc(p[dec], y_te[dec], lt), "accuracy_all": _acc(p, y_te, lt)})
            if name in IMPORTANCE_MODELS:
                d = te[~n_te]
                for r in permutation_importance(f, D, d, y_all[d], log_tau, np.random.default_rng(seed)):
                    imp.append({"seed": seed, "model": name, **r})
            preds.append(pd.DataFrame({"model": name, "seed": seed, "wid": te, "pred": p, "y": y_te,
                                       "neutral": n_te}))
            print(f"    {name:18s} acc {s['accuracy']:.3f}  bal {s['balanced_acc']:.3f}  "
                  f"all {s['accuracy_all']:.3f}  cell {s['cell_accuracy']:.3f}")
    return (pd.DataFrame(per_seed), pd.DataFrame(cover), pd.DataFrame(imp), pd.DataFrame(sens),
            pd.concat(preds, ignore_index=True))


def lowo_eval(D, mA, cells_all, log_tau, seeds, epochs):
    meta, keys = D["meta"], D["keys"]
    y_all, neutral_all = attach(meta, cells_all), attach(meta, cells_all, "neutral") == 1
    usable = meta["active"].to_numpy() & ~np.isnan(y_all)
    run_id, wl = meta["run_id"].to_numpy(), meta["workload"].to_numpy()
    workloads = sorted(set(wl[usable]))
    names = [n for n, s in EXPERIMENTS if s["kind"] != "cell_oracle"]
    per_seed, by_wl = [], []
    for seed in seeds:
        pooled = {n: [] for n in names}
        for w in workloads:
            te = np.flatnonzero(usable & (wl == w))
            rest = np.flatnonzero(usable & (wl != w))
            a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
                        .split(rest, groups=run_id[rest]))
            tr, va = rest[a], rest[b]
            for name, spec in EXPERIMENTS:
                if name not in pooled:
                    continue
                f = fit(spec, D, mA, y_all[tr], tr, va, y_all[va], seed, epochs)
                p = f.predict(D, te)
                pooled[name].append((p, te))
                d = ~neutral_all[te]
                by_wl.append({"seed": seed, "model": name, "held_out": w, "n": len(te), "n_decisive": int(d.sum()),
                              "p_share_decisive": float((y_all[te][d] > log_tau).mean()) if d.any() else np.nan,
                              "accuracy": _acc(p[d], y_all[te][d], log_tau),
                              "accuracy_all": _acc(p, y_all[te], log_tau),
                              "mean_true_speedup": float(np.exp(y_all[te]).mean()),
                              "mean_pred_speedup": float(np.exp(p).mean())})
        for name, parts in pooled.items():
            p = np.concatenate([x for x, _ in parts])
            te = np.concatenate([i for _, i in parts])
            s = score(p, y_all[te], neutral_all[te], keys[te], log_tau)
            per_seed.append({"eval": "lowo", "seed": seed, "model": name, **s})
            print(f"  LOWO seed {seed} {name:18s} acc {s['accuracy']:.3f}  all {s['accuracy_all']:.3f}")
    return pd.DataFrame(per_seed), pd.DataFrame(by_wl)


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------

METRICS = ["accuracy", "balanced_acc", "accuracy_neutral", "accuracy_all", "cell_accuracy",
           "cell_spearman", "mae_speedup", "rmse_log"]


def summarise(per_seed: pd.DataFrame) -> pd.DataFrame:
    g = per_seed.groupby(["eval", "model"], sort=False)
    out = g[METRICS].mean().add_suffix("_mean").join(g[METRICS].std(ddof=0).add_suffix("_std"))
    out["n_seeds"] = g.size()
    order = {n: i for i, (n, _) in enumerate(EXPERIMENTS)}
    out = out.reset_index()
    out["_o"] = out["model"].map(order)
    return out.sort_values(["eval", "_o"]).drop(columns="_o")


def pct(m, s=None):
    if pd.isna(m):
        return "-"
    return f"{100 * m:.1f}" if s is None else f"{100 * m:.1f} +- {100 * s:.1f}"


def write_markdown(summary, cells, tau, energy_cfg, lowo_wl, imp, cover, sens, D, args, out: Path):
    spec = dict(EXPERIMENTS)
    meta = D["meta"]
    y_all = attach(meta, cells)
    usable = meta["active"].to_numpy() & ~np.isnan(y_all)
    neutral = attach(meta, cells, "neutral") == 1
    lines = ["# Model C: core-type preference", "",
             f"Generated by `analysis/model_c.py` on {time.strftime('%Y-%m-%d')}. Run split seeds {args.seeds} "
             f"(design chosen on seeds {SELECTION_SEEDS}, not reported); LOWO seeds {args.lowo_seeds}.", "",
             "## Label", "",
             f"- Energy break-even **tau = {tau:.3f}**: median P/E average package power over "
             f"{int(energy_cfg['fixed_length'].sum())} fixed-length configurations. A cell prefers P when its "
             f"measured P/E speedup is above tau.",
             f"- {len(cells)} valid (workload, threads, phase) cells: {int((~cells['neutral'] & (cells['log_speedup'] > np.log(tau))).sum())} "
             f"prefer P, {int((~cells['neutral'] & (cells['log_speedup'] <= np.log(tau))).sum())} prefer E, "
             f"{int(cells['neutral'].sum())} neutral ({CI_LEVEL}% run-bootstrap interval contains tau).",
             f"- {int(usable.sum())} usable windows (active, valid cell; of {len(meta)}), of which "
             f"{int((usable & ~neutral).sum())} decisive and {int((usable & neutral).sum())} neutral. "
             f"{int((~meta['clean']).sum())} windows excluded for thread-id reuse.",
             "- **Accuracy** = preference accuracy on decisive windows (headline, the >= 80% target). "
             "Neutral-window and all-window accuracy are shown for transparency.", ""]
    for ev, title in [("run_split", f"Held-out runs (GroupShuffleSplit by run, {len(args.seeds)} seeds)"),
                      ("lowo", "Held-out workload (leave one workload out)")]:
        s = summary[summary["eval"] == ev]
        if s.empty:
            continue
        lines += [f"## {title}", "",
                  "| Model | Accuracy (decisive) | Balanced acc. | Cell acc. | Neutral acc. | All-window acc. | "
                  "Cell Spearman | MAE (speedup) | Portability | Notes |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in s.itertuples():
            sp = "-" if pd.isna(r.cell_spearman_mean) else f"{r.cell_spearman_mean:.2f}"
            name = f"**{r.model}**" if r.model == CHOSEN else r.model
            lines.append(f"| {name} | {pct(r.accuracy_mean, r.accuracy_std)} | "
                         f"{pct(r.balanced_acc_mean, r.balanced_acc_std)} | {pct(r.cell_accuracy_mean, r.cell_accuracy_std)} | "
                         f"{pct(r.accuracy_neutral_mean)} | {pct(r.accuracy_all_mean, r.accuracy_all_std)} | {sp} | "
                         f"{r.mae_speedup_mean:.3f} | {PORTABILITY[spec[r.model]['kind']]} | {EXPERIMENT_NOTES[r.model]} |")
        lines.append("")
    if not lowo_wl.empty:
        t = lowo_wl.groupby(["held_out", "model"])["accuracy"].mean().unstack("model")
        cols = [n for n, _ in EXPERIMENTS if n in t.columns]
        info = lowo_wl.groupby("held_out")[["n_decisive", "p_share_decisive"]].first()
        lines += ["## LOWO accuracy per held-out workload (decisive windows, mean over seeds)", "",
                  "| Held out | Decisive windows | True P share | " + " | ".join(cols) + " |",
                  "|---|---|---|" + "---|" * len(cols)]
        for w, r in t.iterrows():
            lines.append(f"| {w} | {int(info.loc[w, 'n_decisive'])} | {pct(info.loc[w, 'p_share_decisive'])}% | "
                         + " | ".join(pct(r[c]) for c in cols) + " |")
        lines.append("")
    if not imp.empty:
        t = imp.groupby(["feature", "model"])["accuracy_drop"].mean().unstack("model")
        lines += ["## Permutation importance (run split, decisive windows, accuracy drop in points)", "",
                  "| Feature | " + " | ".join(t.columns) + " |", "|---|" + "---|" * len(t.columns)]
        for f, r in t.sort_values(CHOSEN if CHOSEN in t.columns else t.columns[0], ascending=False).iterrows():
            lines.append(f"| {f} | " + " | ".join(f"{100 * v:.1f}" for v in r) + " |")
        lines.append("")
    if not cover.empty:
        t = cover.groupby(["model", "margin"])[["coverage", "accuracy"]].mean()
        lines += ["## Confidence: accuracy when acting only if |log pred - log tau| >= margin "
                  "(run split, decisive windows; accuracy @ share acted on)", "",
                  "| Model | " + " | ".join(f"m={m}" for m in MARGINS) + " |", "|---|" + "---|" * len(MARGINS)]
        for name in ["gbdt_raw_conc", "mlp_emb", "mlp_emb_conc", "mlp_ctx_conc"]:
            if name in t.index.get_level_values(0):
                lines.append(f"| {name} | " + " | ".join(
                    f"{pct(t.loc[(name, m), 'accuracy'])}% @ {100 * t.loc[(name, m), 'coverage']:.0f}%"
                    for m in MARGINS) + " |")
        lines.append("")
    if not sens.empty:
        t = sens[sens["model"] == CHOSEN].groupby("tau")[["decisive_share", "p_share_decisive", "accuracy",
                                                          "accuracy_all"]].mean()
        lines += [f"## Threshold sensitivity ({CHOSEN}, run split; the model is unchanged, only tau moves)", "",
                  "| tau | Decisive share | True P share (decisive) | Accuracy (decisive) | All-window acc. |",
                  "|---|---|---|---|---|"]
        for tv, r in t.iterrows():
            lines.append(f"| {tv:.2f} | {pct(r['decisive_share'])}% | {pct(r['p_share_decisive'])}% | "
                         f"{pct(r['accuracy'])} | {pct(r['accuracy_all'])} |")
        lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--lowo-seeds", type=int, nargs="+", default=DEFAULT_LOWO_SEEDS)
    ap.add_argument("--quick", action="store_true", help="1 seed each, 30 epochs")
    ap.add_argument("--no-lowo", action="store_true")
    args = ap.parse_args()
    epochs = EPOCHS
    if args.quick:
        args.seeds, args.lowo_seeds, epochs = args.seeds[:1], args.lowo_seeds[:1], 30
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    mA = ModelA()
    D = load_data(mA)
    meta = D["meta"]
    D["keys"] = meta[CELL].astype(str).agg("|".join, axis=1).to_numpy()
    runs = run_level_energy()
    tau, energy_cfg = energy_threshold(runs)
    log_tau = float(np.log(tau))
    cells = cell_targets(meta, np.ones(len(meta), bool), log_tau, seed=0)
    print(f"Energy break-even tau = {tau:.3f} (from {int(energy_cfg['fixed_length'].sum())} fixed-length configs)")
    print(f"Excluded (thread-id reuse): {int((~meta['clean']).sum())} windows; active: {int(meta['active'].sum())}")
    print(f"Cells: {len(cells)} valid, {int(cells['neutral'].sum())} neutral")

    print("Run-split evaluation...")
    per_seed, cover, imp, sens, preds = run_split_eval(D, mA, cells, log_tau, args.seeds, epochs)
    if args.no_lowo:
        lowo_seed, lowo_wl = pd.DataFrame(), pd.DataFrame()
    else:
        print("Leave-one-workload-out evaluation...")
        lowo_seed, lowo_wl = lowo_eval(D, mA, cells, log_tau, args.lowo_seeds, epochs)

    all_seed = pd.concat([per_seed, lowo_seed], ignore_index=True)
    summary = summarise(all_seed)
    cells_out = cells.reset_index()
    for c in ["log_speedup", "log_lo", "log_hi"]:
        cells_out[c.replace("log_", "") if c != "log_speedup" else "speedup"] = np.exp(cells_out[c])
    cells_out["prefers"] = np.where(cells_out["neutral"], "neutral",
                                    np.where(cells_out["log_speedup"] > log_tau, "P", "E"))
    all_seed.to_csv(OUT_DIR / "per_seed.csv", index=False)
    summary.to_csv(OUT_DIR / "summary.csv", index=False)
    cover.to_csv(OUT_DIR / "coverage.csv", index=False)
    imp.to_csv(OUT_DIR / "importance.csv", index=False)
    sens.to_csv(OUT_DIR / "tau_sensitivity.csv", index=False)
    lowo_wl.to_csv(OUT_DIR / "lowo_by_workload.csv", index=False)
    cells_out.to_csv(OUT_DIR / "cells.csv", index=False)
    energy_cfg.to_csv(OUT_DIR / "energy_configs.csv", index=False)
    runs.to_csv(OUT_DIR / "energy_runs.csv", index=False)
    preds.to_csv(OUT_DIR / "test_predictions.csv", index=False)
    meta[["run_id", "tid", "core_type", *CELL, "speed", "concurrency", "active", "clean"]].reset_index(
        names="wid").to_csv(OUT_DIR / "window_cells.csv", index=False)
    write_markdown(summary, cells, tau, energy_cfg, lowo_wl, imp, cover, sens, D, args, OUT_DIR / "summary.md")
    (OUT_DIR / "config.json").write_text(json.dumps({
        "tau": tau, "log_tau": log_tau, "min_ref_rate": MIN_REF_RATE, "min_windows": MIN_WINDOWS,
        "min_runs": MIN_RUNS, "span_tol": SPAN_TOL, "ci_level": CI_LEVEL, "n_boot": N_BOOT, "cell": CELL,
        "hidden": HIDDEN, "dropout": DROPOUT, "epochs": epochs, "patience": PATIENCE, "lr": LR,
        "weight_decay": WEIGHT_DECAY, "chosen": CHOSEN, "selection_seeds": SELECTION_SEEDS,
        "seeds": args.seeds, "lowo_seeds": args.lowo_seeds,
        "split": "GroupShuffleSplit by run_id (model_b_v2.split_runs)",
        "test_frac": v2.TEST_FRAC, "val_frac": v2.VAL_FRAC, "quick": args.quick,
        "active_windows": int(meta["active"].sum()), "total_windows": len(meta),
        "excluded_tid_reuse_windows": int((~meta["clean"]).sum()),
    }, indent=2))
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Results in {OUT_DIR}")


if __name__ == "__main__":
    main()
