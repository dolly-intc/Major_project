"""
Export frozen Model A (phase discovery) to plain JSON for the stdlib-only service (Stage 4).

Model A = StandardScaler (scaler.npz) -> autoencoder encoder (autoencoder.pt: encoder.0 32->16,
ReLU, encoder.2 16->8, no output activation) -> nearest of the 4 KMeans centroids
(kmeans_centroids.npy). service/ cannot load .pt or .npy files (no torch, no numpy on the test
machine), so this writes the same numbers as lists to models/phase_discovery/model.json, in the
{"weight", "bias", "relu"} layer format already used by the Model B and Model C model.json files.

It also writes the out-of-distribution (OOD) gate: the 99th percentile, over all windows Model A
was trained on, of the Euclidean distance from a window's embedding to its nearest centroid. The
service abstains on a window whose distance is above it (the window looks unlike anything Model A
was trained on, so Model C's answer for it is not trustworthy; LOWO accuracy is 57.6%).
"Training windows" = all 23,897 windows of the final dataset: the autoencoder was trained on them
(with a 10% validation split) and KMeans was fitted on all of their embeddings.

Checks (asserts) that a pure-Python forward pass over model.json, given the float64 window as the
service sees it, matches the PyTorch encoder as analysis/ runs it (float32), on every window:
max |embedding difference| < 1e-4, and the same nearest centroid except where the two nearest
centroids are closer than 1e-4 (a float32 rounding tie; counted and printed).

Writes only models/phase_discovery/model.json; the .pt/.npz/.npy files are not changed.

Run:  python analysis/export_model_a.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from analysis.load_dataset import load_timelines
from analysis.features import (extract_features, get_phase_features, PHASE_FEATURES, CORE_COUNTERS,
                               SAMPLE_UNIT, MIN_UNITS, IPC_MAX)
from analysis.windows import create_windows, WINDOW_SIZE
from analysis.model_c import ModelA
from analysis.phase_catalogue import PHASE_NAMES

ROOT = Path(__file__).parent.parent
MODEL_DIR = ROOT / "models" / "phase_discovery"
OUT = MODEL_DIR / "model.json"
OOD_PERCENTILE = 99
TIE_TOL = 1e-4


def pure_python_encode(params: dict, window: list) -> list:
    """What service/models.py does: scale, then the encoder layers, with lists only."""
    x = [(xi - m) / s for xi, m, s in zip(window, params["scaler_mean"], params["scaler_scale"])]
    for layer in params["encoder_layers"]:
        x = [sum(w * xi for w, xi in zip(row, x)) + b for row, b in zip(layer["weight"], layer["bias"])]
        if layer["relu"]:
            x = [max(0.0, v) for v in x]
    return x


def main():
    mA = ModelA()          # the frozen Model A exactly as analysis/model_b_v2.py and model_c.py load it
    mean, scale = mA.scaler.mean_.astype(float), mA.scaler.scale_.astype(float)
    centroids = mA.centroids.astype(float)
    sd = {k: v.double() for k, v in mA.encoder.state_dict().items()}

    # The windows Model A was trained on, built exactly as analysis/model_a.py builds them.
    df_phase = get_phase_features(extract_features(load_timelines()))
    X, _meta = create_windows(df_phase, feature_cols=PHASE_FEATURES)        # float32, as in training
    Xs = mA.scaler.transform(X).astype(np.float32)
    emb = mA.embed_scaled(Xs).astype(float)
    d = mA.dists(emb)
    d_sorted = np.sort(d, axis=1)
    nearest = d_sorted[:, 0]
    q = {p: float(np.percentile(nearest, p)) for p in (50, 90, 95, 99, 99.9)}

    params = {
        "model": "model_a_autoencoder_kmeans",
        "source": "models/phase_discovery/{autoencoder.pt (encoder only), scaler.npz, kmeans_centroids.npy}",
        "feature_order": PHASE_FEATURES,
        "window_bins": WINDOW_SIZE,
        "bin_sec": 0.5,
        "window_layout": "bin-major: bin 0 features 0-7, then bin 1, ... (32 values)",
        "scaler_mean": mean.tolist(),
        "scaler_scale": scale.tolist(),
        "encoder_layers": [
            {"weight": sd["encoder.0.weight"].tolist(), "bias": sd["encoder.0.bias"].tolist(),
             "relu": True},
            {"weight": sd["encoder.2.weight"].tolist(), "bias": sd["encoder.2.bias"].tolist(),
             "relu": False},
        ],
        "centroids": centroids.tolist(),
        "phase_names": {str(k): v for k, v in sorted(PHASE_NAMES.items())},
        "phase_rule": "phase = index of the nearest centroid (Euclidean) to the embedding",
        "ood_gate": {
            "metric": "Euclidean distance from the embedding to its nearest centroid",
            "percentile": OOD_PERCENTILE,
            "threshold": q[OOD_PERCENTILE],
            "rule": "abstain (do not act) when the nearest-centroid distance > threshold",
            "quantiles_over_training_windows": {str(k): v for k, v in q.items()},
            "max_over_training_windows": float(nearest.max()),
            "n_training_windows": int(len(nearest)),
        },
        "feature_rules": {
            "core_counters": CORE_COUNTERS, "sample_unit": SAMPLE_UNIT, "min_units": MIN_UNITS,
            "ipc_max": IPC_MAX,
            "note": "copied from analysis/features.py for reference; service/features.py holds the live copy",
        },
    }
    OUT.write_text(json.dumps(params), encoding="utf-8")

    # Pure-Python forward pass on every training window, from the float64 window as the service has it.
    loaded = json.loads(OUT.read_text(encoding="utf-8"))
    X64 = X.astype(float)
    max_err, phase_diff, ties = 0.0, 0, 0
    for i in range(len(X64)):
        e = pure_python_encode(loaded, X64[i].tolist())
        max_err = max(max_err, max(abs(a - b) for a, b in zip(e, emb[i])))
        dist = [sum((a - c) ** 2 for a, c in zip(e, cen)) ** 0.5 for cen in loaded["centroids"]]
        ph = min(range(len(dist)), key=dist.__getitem__)
        if ph != int(d[i].argmin()):
            phase_diff += 1
            ties += int(d_sorted[i, 1] - d_sorted[i, 0] < TIE_TOL)
    print(f"Exported {OUT.relative_to(ROOT)}: {len(X64)} training windows, OOD p{OOD_PERCENTILE} "
          f"nearest-centroid distance = {q[OOD_PERCENTILE]:.4f} (median {q[50]:.4f}, max {nearest.max():.4f})")
    print(f"Pure-Python vs PyTorch: max |embedding diff| {max_err:.2e}; different phase on {phase_diff} "
          f"windows, of which {ties} are float32 ties (two centroids within {TIE_TOL})")
    assert max_err < 1e-4, max_err
    assert phase_diff == ties, "phase disagreement that is not a rounding tie"


if __name__ == "__main__":
    main()
