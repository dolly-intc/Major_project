"""
Stage 4 placement service: entry point. Standard library only.

Modes:
  replay   feed recorded Stage 1 VTune timelines through the pipeline (works now; dev or test
           machine). Writes one decision-log line per evaluated window and prints a summary.
  observe  live counters, decide and log, change nothing.            } Phase 2: need the live
  act      live counters, decide, log and apply the placement (QoS).  } collector, chosen by the
                                                                        week-1 probe
                                                                        (collect/probe_live.py)

Examples (from the repository root):
  python service/main.py replay --runs zstd_t01 7zip_t01 --out service_logs/replay.jsonl
  python service/main.py replay --margin 0.10 --min-dwell 6 --allowlist 7zip zstd x264

Model files: service/models/<model folder>/model.json if present (copy them there for the test
machine), else ../models/. Override with --models-dir.
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from decision_log import DecisionLog
from models import Models
from pipeline import Pipeline
from plan import DEFAULT_MIN_DECISIVE_SHARE, DEFAULT_MIN_VOTE, build_plan, save_plan
from policy import DEFAULT_MARGIN, DEFAULT_MIN_DWELL_SEC, PolicyConfig
from replay import DEFAULT_DATA_ROOT, replay_run, select_runs


def cmd_replay(args) -> int:
    models = Models(args.models_dir)
    runs = select_runs(args.data_root)
    if args.runs:
        runs = [r for r in runs if any(r.name.startswith(p) for p in args.runs)]
    if not runs:
        print(f"No runs found under {args.data_root or DEFAULT_DATA_ROOT} matching {args.runs}")
        return 1
    allow = args.allowlist or ["*"]
    policy = PolicyConfig(args.margin, args.min_dwell, allow)
    log = DecisionLog(args.out, log_window=args.log_window)
    print(f"Replaying {len(runs)} runs; margin {args.margin}, min dwell {args.min_dwell} s, "
          f"allowlist {allow}, concurrency per {args.conc_scope}; models from {models.dir}")
    t0 = time.time()
    by_wl = {}
    try:
        for run_dir in runs:
            recs = replay_run(run_dir, lambda ctx: Pipeline(models, policy, log, windows_from_sec=0.25,
                                                            context=ctx), args.conc_scope)
            s = by_wl.setdefault(recs[0]["workload"] if recs else run_dir.name.split("_")[0],
                                 {"windows": 0, "reasons": Counter(), "actions": Counter()})
            s["windows"] += len(recs)
            s["reasons"].update(r["reason"] for r in recs)
            s["actions"].update(r["action"] for r in recs if r["action"] != "none")
            log.flush()
    finally:
        log.close()
    dt = time.time() - t0
    n = sum(s["windows"] for s in by_wl.values())
    print(f"\n{n} windows in {dt:.1f} s ({1000 * dt / max(n, 1):.2f} ms per window)")
    print(f"{'workload':10s} {'windows':>8s} {'eco':>6s} {'high':>6s}  why no action (share of windows)")
    for wl, s in sorted(by_wl.items()):
        w = max(s["windows"], 1)
        why = ", ".join(f"{k} {v / w:.0%}" for k, v in s["reasons"].most_common() if k != "act")
        print(f"{wl:10s} {s['windows']:8d} {s['actions']['eco']:6d} {s['actions']['high']:6d}  {why}")
    if args.out:
        print(f"\nDecision log: {args.out}")
    return 0


def _load_roles(run_dir: Path) -> dict:
    """Optional roles.json written next to a profile by roles.py while profiling:
    {"pids": {"<pid>": "zstd.exe"}, "threads": {"<pid>:<tid>": "zstd.exe+0x1a2b0"}}."""
    p = run_dir / "roles.json"
    if not p.exists():
        return {"pids": {}, "threads": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def cmd_plan(args) -> int:
    """Profile-then-place: replay profiled runs through the pipeline and write a placement plan."""
    models = Models(args.models_dir)
    runs = select_runs(args.data_root)
    if args.runs:
        runs = [r for r in runs if any(r.name.startswith(p) for p in args.runs)]
    if not runs:
        print(f"No runs found under {args.data_root or DEFAULT_DATA_ROOT} matching {args.runs}")
        return 1
    policy = PolicyConfig(args.margin, args.min_dwell, ["*"])
    records, roles = [], {}
    for run_dir in runs:
        roles[run_dir.name] = _load_roles(run_dir)
        records.extend(replay_run(run_dir, lambda ctx: Pipeline(models, policy, windows_from_sec=0.25,
                                                                context=ctx), args.conc_scope))

    def process_of(r):
        return roles[r["run_id"]]["pids"].get(str(r["pid"]), r["process"])

    def role_of(r):
        return roles[r["run_id"]]["threads"].get(f"{r['pid']}:{r['tid']}")

    plan = build_plan(records, profile_of=lambda r: f"{r['workload']}:{r['thread_count']}",
                      process_of=process_of, role_of=role_of, margin=args.margin,
                      log_tau=models.c.log_tau, tau=models.c.tau,
                      min_decisive_share=args.min_decisive_share, min_vote=args.min_vote,
                      sources=[r.name for r in runs])
    save_plan(plan, args.out)
    print(f"Plan from {len(runs)} profiled runs ({len(records)} windows), margin {args.margin} -> {args.out}")
    print(f"{'process':10s} {'profile':10s} {'action':6s} {'why':16s} {'usable':>6s} {'decisive':>8s} "
          f"{'E votes':>7s} {'P votes':>7s} {'log2 busy':>9s}")
    for proc, profs in sorted(plan["processes"].items()):
        for prof, e in sorted(profs.items(), key=lambda kv: (kv[0].split(":")[0], int(kv[0].split(":")[1]))):
            print(f"{proc:10s} {prof:10s} {e['action']:6s} {e['why']:16s} {e['usable']:6d} {e['decisive']:8d} "
                  f"{e['votes_e']:7d} {e['votes_p']:7d} {e['mean_log2_busy'] if e['mean_log2_busy'] is not None else '-':>9}")
    return 0


def cmd_live(args) -> int:
    print(f"'{args.mode}' needs the live counter collector, which is chosen in Phase 2 from the results of "
          "the week-1 test-machine probe (collect/probe_live.py): ETW performance counters, VTune in "
          "rolling chunks, or profile-then-place. The pipeline core (pipeline.Pipeline) is ready; the "
          "collector and the QoS actuator (actuate.QosActuator) are the missing pieces.")
    return 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Stage 4 thread placement service")
    ap.add_argument("mode", choices=["replay", "plan", "observe", "act"])
    ap.add_argument("--models-dir", help="folder holding phase_discovery/, phase_lookahead_v2/, core_preference/")
    ap.add_argument("--margin", type=float, default=DEFAULT_MARGIN,
                    help="act only if |Model C output - log tau| >= this (default %(default)s)")
    ap.add_argument("--min-dwell", type=float, default=DEFAULT_MIN_DWELL_SEC,
                    help="minimum seconds between two moves of one thread (default %(default)s)")
    ap.add_argument("--allowlist", nargs="*",
                    help="process names that may be acted on (replay: workload names; default all in replay)")
    ap.add_argument("--out", help="decision log path (JSON lines)")
    ap.add_argument("--log-window", action="store_true", help="also log the 32-value input window")
    ap.add_argument("--data-root", help=f"replay: dataset root (default {DEFAULT_DATA_ROOT})")
    ap.add_argument("--runs", nargs="*", help="replay: run-id prefixes to include, e.g. zstd_t01 7zip")
    ap.add_argument("--conc-scope", choices=["run", "pid"], default="run",
                    help="replay: count busy threads per recorded run (as in training) or per pid")
    ap.add_argument("--min-decisive-share", type=float, default=DEFAULT_MIN_DECISIVE_SHARE,
                    help="plan: share of usable windows that must be decisive (default %(default)s)")
    ap.add_argument("--min-vote", type=float, default=DEFAULT_MIN_VOTE,
                    help="plan: share of decisive windows that must agree (default %(default)s)")
    args = ap.parse_args(argv)
    if args.mode == "plan":
        if not args.out:
            ap.error("plan needs --out <plan.json>")
        return cmd_plan(args)
    return cmd_replay(args) if args.mode == "replay" else cmd_live(args)


if __name__ == "__main__":
    sys.exit(main())
