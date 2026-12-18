"""
Inference for the three frozen models, standard library only (lists and the json module).

All three are small fully connected networks, so one forward-pass function serves them all:
  Model A  models/phase_discovery/model.json   (analysis/export_model_a.py)
           scale the 4-bin x 8-feature window -> encoder 32->16 (ReLU) ->8 -> nearest of 4
           centroids = the phase. Also the out-of-distribution (OOD) threshold.
  Model B  models/phase_lookahead_v2/model.json (analysis/freeze_model_b.py)
           78 context inputs -> 32 -> 32 -> 4 logits; argmax = predicted phase 1 s ahead.
           DISPLAY ONLY: the placement policy never reads it (student's decision 2026-11-30).
  Model C  models/core_preference/model.json   (analysis/freeze_model_c.py)
           46 inputs -> 32 -> 16 -> 1 = predicted log(P/E speedup). Prefer P if > log_tau.

Where the model files live: on the dev machine they are under the repository's models/ folder.
On the test machine, copy the three model.json files into service/models/ with the same
sub-folder names (find_models_dir() looks there first, then in ../models).
"""

import json
import math
from pathlib import Path

MODEL_FILES = {
    "a": ("phase_discovery", "model.json"),
    "b": ("phase_lookahead_v2", "model.json"),
    "c": ("core_preference", "model.json"),
}


def find_models_dir(explicit=None) -> Path:
    """service/models/ (copied next to the service) if present, else the repository's models/."""
    if explicit:
        return Path(explicit)
    here = Path(__file__).resolve().parent
    for cand in (here / "models", here.parent / "models"):
        if (cand / "core_preference" / "model.json").is_file():
            return cand
    raise FileNotFoundError("model.json files not found in service/models/ or ../models/; "
                            "pass --models-dir")


def _load(models_dir: Path, which: str) -> dict:
    sub, name = MODEL_FILES[which]
    return json.loads((Path(models_dir) / sub / name).read_text(encoding="utf-8"))


def mlp_forward(layers: list, x: list) -> list:
    """Fully connected layers with optional ReLU, lists only.
    Copied from analysis/freeze_model_c.py:pure_python_forward (input scaling done by the caller)."""
    for layer in layers:
        x = [sum(w * xi for w, xi in zip(row, x)) + b for row, b in zip(layer["weight"], layer["bias"])]
        if layer["relu"]:
            x = [max(0.0, v) for v in x]
    return x


def standardise(x: list, mean: list, scale: list) -> list:
    return [(xi - m) / s for xi, m, s in zip(x, mean, scale)]


def onehot(i: int, k: int) -> list:
    return [1.0 if j == i else 0.0 for j in range(k)]


def argmin(v: list) -> int:
    return min(range(len(v)), key=v.__getitem__)       # first minimum, like numpy


def argmax(v: list) -> int:
    return max(range(len(v)), key=v.__getitem__)       # first maximum, like numpy/torch


class ModelA:
    """Phase discovery: window -> scaled window, embedding, centroid distances, phase."""

    def __init__(self, params: dict):
        self.p = params
        self.mean, self.scale = params["scaler_mean"], params["scaler_scale"]
        self.layers = params["encoder_layers"]
        self.centroids = params["centroids"]
        self.k = len(self.centroids)
        self.phase_names = {int(k): v for k, v in params["phase_names"].items()}
        self.ood_threshold = params["ood_gate"]["threshold"]

    def run(self, window: list) -> dict:
        xs = standardise(window, self.mean, self.scale)
        emb = mlp_forward(self.layers, xs)
        dists = [math.sqrt(sum((e - c) ** 2 for e, c in zip(emb, cen))) for cen in self.centroids]
        phase = argmin(dists)
        return {"xs": xs, "emb": emb, "dists": dists, "phase": phase,
                "nearest_dist": dists[phase], "ood": dists[phase] > self.ood_threshold}


class Hysteresis:
    """Committed phase: the last phase the thread has held for >= min_dur consecutive windows.
    Causal step-by-step version of analysis/model_b_v2.py:committed_labels / run_lengths."""

    def __init__(self, min_dur: int):
        self.min_dur = min_dur
        self.reset()

    def reset(self):
        self.prev_raw = None
        self.run = 0
        self.committed = None

    def step(self, raw: int):
        if self.prev_raw is None:                 # first window of a consecutive segment
            self.run, self.committed = 1, raw
        else:
            self.run = self.run + 1 if raw == self.prev_raw else 1
            if self.run >= self.min_dur:
                self.committed = raw
        self.prev_raw = raw
        return self.committed, self.run


class ModelB:
    """Phase lookahead (display only). Inputs per analysis/model_b_v2.py:build_features 'ctx'."""

    def __init__(self, params: dict):
        self.p = params
        c = params["constants"]
        self.k = c["n_classes"]
        self.history = c["history_windows"]
        self.min_dur = c["min_duration_windows"]
        self.horizon = c["horizon_windows"]
        self.n_inputs = sum(f["size"] for f in params["feature_layout"])

    def inputs(self, a: dict, committed: int, run: int, prev1: dict, prev2: dict) -> list:
        """a, prev1, prev2: Model A outputs for windows t, t-1, t-2 of the same segment."""
        d = sorted(a["dists"])
        x = (a["emb"] + a["dists"] + [d[1] - d[0]]
             + onehot(a["phase"], self.k) + onehot(committed, self.k)
             + [min(run, self.history) / self.history]
             + [e - p for e, p in zip(a["emb"], prev1["emb"])]
             + [e - p for e, p in zip(a["emb"], prev2["emb"])]
             + onehot(prev1["phase"], self.k) + onehot(prev2["phase"], self.k)
             + a["xs"])
        assert len(x) == self.n_inputs
        return x

    def predict(self, x: list) -> int:
        logits = mlp_forward(self.p["layers"], standardise(x, self.p["input_mean"], self.p["input_scale"]))
        return argmax(logits)


class ModelC:
    """Core-type preference: predicted log(P/E speedup) against the energy break-even log(tau)."""

    def __init__(self, params: dict):
        self.p = params
        self.log_tau = params["log_tau"]
        self.tau = params["tau"]
        self.min_ref_rate = params["label"]["min_ref_rate"]
        self.n_inputs = sum(f["size"] for f in params["input_layout"])
        names = [f["name"] for f in params["input_layout"]]
        assert names == ["model_a_embedding", "model_a_centroid_distances", "model_a_scaled_window_bin_major",
                         "on_p_core", "log2_busy_threads_in_process"], names

    def inputs(self, a: dict, on_p_core: bool, log2_busy: float) -> list:
        x = a["emb"] + a["dists"] + a["xs"] + [1.0 if on_p_core else 0.0, log2_busy]
        assert len(x) == self.n_inputs
        return x

    def predict(self, x: list) -> float:
        """Single model, or the mean over ensemble members (analysis/ensemble_model_c.py)."""
        members = self.p.get("members")
        if members is None:
            return mlp_forward(self.p["layers"], standardise(x, self.p["input_mean"], self.p["input_scale"]))[0]
        return sum(mlp_forward(m["layers"], standardise(x, m["input_mean"], m["input_scale"]))[0]
                   for m in members) / len(members)


class Models:
    def __init__(self, models_dir=None):
        self.dir = find_models_dir(models_dir)
        self.a = ModelA(_load(self.dir, "a"))
        self.b = ModelB(_load(self.dir, "b"))
        self.c = ModelC(_load(self.dir, "c"))
