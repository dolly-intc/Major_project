"""
Replay collector: feeds recorded Stage 1 VTune timelines through the pipeline. Stdlib only.

A Stage 1 run folder holds vtune_hw_events_timeline.csv: one row per (0.5 s bin, thread) with
~217 counter totals, recorded while the job was pinned to one core type (results.json
"core_type"). Replay reads it bin by bin and calls Pipeline.step() exactly as a live collector
will, so the whole pipeline (features, models, policy, decision log) can be tested and
demonstrated without the test machine. tests/test_service_parity.py uses it to check the service
against analysis/.

Run selection is the same as analysis/load_dataset.py: 7-Zip runs come only from
stage1_v4_7zip/, everything else only from stage1_v4/, status "ok", non-empty timeline.

Replay-specific choices (all to match how the models were trained):
  - core type of every bin = the run's pinned core type; core share = 1.0;
  - process name = the workload name (the CSV has no image names), so a replay allowlist is a
    list of workload names;
  - concurrency scope "run" (default): all threads of the recording count as one process, as in
    training (analysis/model_c.py counts busy threads per run, which can span 2-3 pids, e.g. a
    Python driver plus the benchmark .exe). "pid" counts per process id, as the live service will;
  - the first bin of a recording (start 0.0) only feeds carry-forward (analysis/windows.py drops
    it as start-up noise);
  - thread creation time is not in the CSV. When Windows reused a thread id inside a run, the
    CSV has two rows with the same (pid, tid) in one bin; replay tells them apart by their
    order within the bin (create_time = 0 for the first, 1 for the second). analysis/ groups by
    tid alone and mixes the two (PROJECT_CONTEXT.md §7 item 11).
"""

import csv
import json
from pathlib import Path

from features import REQUIRED_COUNTERS
from pipeline import Sample
from state import tkey

DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "raw" / "FZA633700090_Ultra9-290HX"
STAGE1_MAIN = "stage1_v4"
STAGE1_7ZIP = "stage1_v4_7zip"
TIMELINE = "vtune_hw_events_timeline.csv"


def select_runs(data_root=None) -> list:
    """Run folders in the final dataset, in analysis/load_dataset.py order and with its filters."""
    root = Path(data_root) if data_root else DEFAULT_DATA_ROOT
    runs, seen = [], set()
    for folder, only in [(root / STAGE1_7ZIP, {"7zip"}), (root / STAGE1_MAIN, None)]:
        if not folder.is_dir():
            continue
        for d in sorted(folder.iterdir()):
            if not d.is_dir() or d.name.startswith("__"):
                continue
            parts = d.name.split("_")
            if len(parts) < 4 or (only is not None and parts[0] not in only) or d.name in seen:
                continue
            meta = _read_meta(d)
            if meta is None or meta.get("status") != "ok":
                continue
            if not _has_rows(d / TIMELINE):
                continue
            runs.append(d)
            seen.add(d.name)
    return runs


def _has_rows(path: Path) -> bool:
    """A header plus at least one data row (analysis skips missing or empty timelines)."""
    try:
        with open(path, encoding="utf-8") as f:
            return bool(f.readline()) and bool(f.readline().strip())
    except OSError:
        return False


def _read_meta(run_dir: Path):
    try:
        return json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_steps(run_dir: Path, conc_scope: str = "run"):
    """(meta, [(bin_start, bin_end, [Sample, ...]), ...]) for one recorded run, in time order."""
    meta = _read_meta(run_dir)
    run_id = run_dir.name
    core_type = meta.get("core_type")
    workload = meta.get("workload", run_id.split("_")[0])
    bins = {}
    with open(run_dir / TIMELINE, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            start = float(row["bin_start_sec"])
            b = bins.setdefault(tkey(start), {"start": start, "end": float(row["bin_end_sec"]), "rows": []})
            b["rows"].append(row)
    steps = []
    for k in sorted(bins):
        b = bins[k]
        seen, samples = {}, []
        for row in b["rows"]:
            pid, tid = int(row["pid"]), int(row["tid"])
            occ = seen.get((pid, tid), 0)
            seen[(pid, tid)] = occ + 1
            counters = {c: float(row[c]) for c in REQUIRED_COUNTERS}
            samples.append(Sample(pid, tid, occ, run_id if conc_scope == "run" else pid, workload,
                                  core_type, counters))
        steps.append((b["start"], b["end"], samples))
    return meta, steps


def replay_run(run_dir: Path, make_pipeline, conc_scope: str = "run") -> list:
    """Replay one run through a fresh pipeline (times restart at 0 in every recording).
    make_pipeline(context) -> Pipeline. Returns all records."""
    meta, steps = read_steps(run_dir, conc_scope)
    ctx = {"run_id": run_dir.name, "workload": meta.get("workload"), "thread_count": meta.get("thread_count")}
    pipe = make_pipeline(ctx)
    records = []
    for start, end, samples in steps:
        records.extend(pipe.step(start, end, samples))
    return records
