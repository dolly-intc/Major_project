"""
Build the dashboard's recorded-data files (dev machine; standard library only).

1. Model replay: a few recorded Stage 1 runs go through the real placement pipeline
   (service/replay.py + service/pipeline.py + the frozen models in models/), exactly as
   `python service/main.py replay` does. One record per thread per 2 s window is kept: the phase
   (Model A), the predicted next phase (Model B, display only), the predicted P-core speedup and
   confidence (Model C), the decision and its reason, and the window's features.
   -> dashboard/replay/<run>.json, dashboard/replay/index.json
   The break-even used for the decisions is the one the live "Service" uses (plan v2, 1.30: the
   package-level break-even measured in Stage 4), so the replay and the live demo agree.
2. Results: the measured Stage 4 numbers (results/stage4/stage4_runs.csv, stage4_tables.md) and
   the figures shown in the Results tab are copied into the dashboard folder, so dashboard/ is
   self-contained on the test machine.
   -> dashboard/results.json, dashboard/static/figures/*.png

Run from the repository root:  python dashboard/build_replay.py
"""

import csv
import json
import math
import re
import shutil
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "service"))

from features import PHASE_FEATURES  # noqa: E402
from models import Models  # noqa: E402
from pipeline import Pipeline  # noqa: E402
from policy import PolicyConfig  # noqa: E402
from replay import replay_run, select_runs  # noqa: E402

DASH = Path(__file__).resolve().parent
TAU = 1.30
MARGIN = 0.05
MIN_DWELL = 4.0
MAX_THREADS = 8            # most active threads kept per run
RUNS = [
    ("x264_t08_e_r00", "x264 video encoder, 8 threads", "Eight worker threads switching between Main Compute and Bad "
                                                       "Speculation phases; every phase gains enough from a P-core."),
    ("zstd_t04_p_r00", "zstd compression, 4 threads", "One long-lived worker alternating Bad Speculation and Main "
                                                      "Compute; the model's speedup estimate moves with the phase."),
    ("7zip_t01_e_r00", "7-Zip, 1 thread", "Alternates Bad Speculation and Memory-Bound; gains only ~1.2x from a "
                                          "P-core, below the break-even, so the model sends it to E-cores."),
    ("memory_t01_e_r00", "Memory benchmark, 1 thread", "Memory-Bound all the way; strongly prefers a P-core (~1.6x)."),
]
FIGURES = [
    ("results/stage4/energy_vs_time.png", "Energy vs time for each placement policy (measured, 5 runs each)"),
    ("results/stage4/p_core_share.png", "Where the work ran: share of busy CPU time on P-cores"),
    ("results/stage4/job_times.png", "Time of each job in the batch under each policy"),
    ("results/model_c/model_comparison.png", "Model C accuracy vs baselines (held-out runs)"),
    ("results/model_c/speedup_by_cell.png", "Measured P-core speedup per workload and phase"),
    ("results/model_a/phase_fingerprints.png", "The four behaviour phases found by Model A"),
]


def build_replay():
    out_dir = DASH / "replay"
    out_dir.mkdir(exist_ok=True)
    models = Models(None)
    models.c.tau, models.c.log_tau = TAU, math.log(TAU)
    runs = {r.name: r for r in select_runs()}
    index = []
    for run_id, title, note in RUNS:
        if run_id not in runs:
            print(f"  skipped {run_id}: not in the dataset")
            continue
        policy = PolicyConfig(MARGIN, MIN_DWELL, ["*"])
        recs = replay_run(runs[run_id], lambda ctx: Pipeline(models, policy, windows_from_sec=0.25, context=ctx))
        threads = {}
        for r in recs:
            threads.setdefault((r["pid"], r["tid"], r["create_time"]), []).append(r)
        # Threads that live only a moment (1-2 windows) would just be clutter in the timeline.
        lasting = [rs for rs in threads.values() if len(rs) >= 5] or list(threads.values())
        keep = sorted(lasting, key=lambda rs: -sum(1 for r in rs if r["active"]))[:MAX_THREADS]
        out_threads = []
        for k, rs in enumerate(sorted(keep, key=lambda rs: rs[0]["window_end"])):
            out_threads.append({
                "name": f"thread {k + 1}",
                "tid": rs[0]["tid"],
                "windows": [{
                    "t": round(r["window_end"], 2),
                    "phase": r["phase_name"],
                    "next_phase": models.a.phase_names.get(r["model_b_next_phase"]) if r["model_b_next_phase"] is not None else None,
                    "speedup": round(math.exp(r["model_c_out"]), 3),
                    "confidence": round(r["confidence"], 3),
                    "preference": r["preference"],
                    "active": r["active"],
                    "ood": r["ood"],
                    "action": r["action"],
                    "applied": r["applied"],
                    "reason": r["reason"],
                    "busy_threads": round(r["busy_threads"], 2),
                    "features": {f: round(v, 3) for f, v in zip(PHASE_FEATURES, r["features"])},
                } for r in rs],
            })
        meta = recs[0] if recs else {}
        doc = {"run": run_id, "title": title, "note": note, "core_type": meta.get("core_type"),
               "tau": TAU, "margin": MARGIN, "min_dwell_sec": MIN_DWELL, "threads": out_threads,
               "source": "recorded Stage 1 run (VTune counters), replayed through the frozen models"}
        (out_dir / f"{run_id}.json").write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
        index.append({"run": run_id, "title": title, "note": note, "threads": len(out_threads),
                      "windows": sum(len(t["windows"]) for t in out_threads)})
        print(f"  {run_id}: {len(out_threads)} threads, {index[-1]['windows']} windows")
    (out_dir / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def build_results():
    rows = list(csv.DictReader(open(ROOT / "results" / "stage4" / "stage4_runs.csv", encoding="utf-8")))
    campaigns = {"stage4_eval_v2": "AC power", "stage4_eval_v3b_battery": "Windows battery policy"}
    out = {"campaigns": []}
    for folder, label in campaigns.items():
        rs = [r for r in rows if r["campaign"] == folder and r["ok"] == "True" and r["arm"] != "idle"]
        arms = {}
        for r in rs:
            arms.setdefault(r["arm"], []).append(r)
        base = arms["default"]
        mean = lambda xs, k: statistics.mean(_f(x[k]) for x in xs if _f(x[k]) is not None)
        e0, t0 = mean(base, "energy_active_j"), mean(base, "batch_s")
        out["campaigns"].append({"label": label, "folder": folder, "arms": [{
            "arm": a, "runs": len(v), "energy_j": round(mean(v, "energy_active_j")),
            "batch_s": round(mean(v, "batch_s"), 1), "p_share": round(mean(v, "p_share"), 2),
            "energy_vs_default": round(mean(v, "energy_active_j") / e0 - 1, 3),
            "time_vs_default": round(mean(v, "batch_s") / t0 - 1, 3)}
            for a, v in arms.items()]})
    md = (ROOT / "results" / "stage4" / "stage4_tables.md").read_text(encoding="utf-8")
    sec = md.split("## Targets", 1)[1]
    targets = []
    for line in sec.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and not set(line) <= set("|-: ") and cells[0] != "Target":
            targets.append({"target": cells[0], "result": cells[1], "met": cells[2]})
    out["targets"] = targets
    mc = json.loads((ROOT / "models" / "core_preference" / "metrics.json").read_text(encoding="utf-8"))
    out["model_c_note"] = "Model C: 10 networks refit on all runs; accuracy from the repeated held-out-run protocol."
    out["model_c_seeds"] = mc.get("fresh_seeds")
    fig_dir = DASH / "static" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out["figures"] = []
    for rel, caption in FIGURES:
        src = ROOT / rel
        if src.exists():
            shutil.copy2(src, fig_dir / src.name)
            out["figures"].append({"file": f"figures/{src.name}", "caption": caption})
    (DASH / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"  results.json: {len(out['campaigns'])} campaigns, {len(targets)} targets, {len(out['figures'])} figures")


if __name__ == "__main__":
    print("Model replay:")
    build_replay()
    print("Results:")
    build_results()
