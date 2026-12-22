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
    """Optional roles.json next to a profile (pid -> image name, pid:tid -> role from winapi.RoleNamer; a capture
    step is not built yet and is not needed for the evaluation, see applier.py):
    {"pids": {"<pid>": "zstd.exe"}, "threads": {"<pid>:<tid>": "zstd.exe+0x1a2b0"}}."""
    p = run_dir / "roles.json"
    if not p.exists():
        return {"pids": {}, "threads": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def cmd_plan(args) -> int:
    """Profile-then-place: replay profiled runs through the pipeline and write a placement plan."""
    models = Models(args.models_dir)
    if args.tau:
        # Plan v2 (2026-12-21): Model C's predictions are unchanged; only the break-even they are
        # compared with is replaced (the package-level break-even measured in Stage 4, ~1.30,
        # instead of the 1.48 measured on single jobs in Stage 1).
        import math
        print(f"Break-even tau overridden: {models.c.tau:.3f} -> {args.tau:.3f}")
        models.c.tau, models.c.log_tau = args.tau, math.log(args.tau)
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


def cmd_apply(args, cmd) -> int:
    """Profile-then-place at run time: apply a plan to running jobs (no hardware counters)."""
    import subprocess
    from actuate import NullActuator, QosActuator
    from applier import Applier
    from plan import load_plan
    plan = load_plan(args.plan) if args.plan else None
    if plan is None and not args.override:
        print("apply needs --plan <plan.json> or --override eco|high|default")
        return 1
    act = NullActuator() if args.dry_run else QosActuator(args.mechanism)
    ap_ = Applier(plan, act, min_dwell=args.min_dwell, period=args.period, override=args.override,
                  none_state=args.none_as, idle_state=args.idle_as,
                  log_path=args.out)
    for spec in args.job or []:
        pid, _, proc = spec.partition(":")
        ap_.add_job(int(pid), proc)
    for spec in args.watch or []:
        image, _, proc = spec.partition("=")
        ap_.add_watch(image, proc or image.lower().removesuffix(".exe"))
    child = None
    if cmd:
        if not args.run:
            print("a command after -- needs --run <plan process name>")
            return 1
        child = subprocess.Popen(cmd, cwd=args.cwd)
        ap_.add_job(child.pid, args.run, source="launched")
    if not ap_.jobs and not ap_.watches:
        print("nothing to track: give --job PID:PROCESS, --watch IMAGE=PROCESS or --run PROCESS -- command")
        return 1
    mode = "dry run (no changes)" if args.dry_run else f"mechanism {args.mechanism}"
    what = f"override {args.override}" if args.override else f"plan {args.plan}"
    print(f"Applying {what}; {mode}; period {args.period} s, min dwell {args.min_dwell} s")
    summary = ap_.run(duration=args.duration)
    if child is not None:
        summary["child_returncode"] = child.wait()
    print(json.dumps(summary, indent=2))
    if args.summary_out:
        Path(args.summary_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


def cmd_live(args) -> int:
    print(f"'{args.mode}' needs the live counter collector, which is chosen in Phase 2 from the results of "
          "the week-1 test-machine probe (collect/probe_live.py): ETW performance counters, VTune in "
          "rolling chunks, or profile-then-place. The pipeline core (pipeline.Pipeline) is ready; the "
          "collector and the QoS actuator (actuate.QosActuator) are the missing pieces.")
    return 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Stage 4 thread placement service")
    ap.add_argument("mode", choices=["replay", "plan", "apply", "observe", "act"])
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
    ap.add_argument("--tau", type=float,
                    help="plan: replace Model C's energy break-even (default: the value in model.json, 1.483)")
    ap.add_argument("--min-vote", type=float, default=DEFAULT_MIN_VOTE,
                    help="plan: share of decisive windows that must agree (default %(default)s)")
    ap.add_argument("--plan", help="apply: placement plan from 'plan'")
    ap.add_argument("--job", action="append", help="apply: track a running job, PID:PLAN_PROCESS (repeatable)")
    ap.add_argument("--watch", action="append",
                    help="apply: track every process with this image name, IMAGE=PLAN_PROCESS (repeatable)")
    ap.add_argument("--run", help="apply: launch the command after -- and track it as this plan process")
    ap.add_argument("--cwd", help="apply: working directory for the launched command")
    ap.add_argument("--mechanism", choices=["ecoqos", "cpusets", "cpusets_fast"], default="ecoqos",
                    help="apply: EcoQoS (default, settled) or CPU sets (soft core preference)")
    ap.add_argument("--none-as", choices=["default", "high"], default="default",
                    help="apply: what plan action 'none' means: leave to Windows (default) or keep at full speed "
                         "(the foreground-launched context; also the starting state of every thread)")
    ap.add_argument("--idle-as", choices=["default", "eco"], default="default",
                    help="apply: the idle rule: a job with no busy thread for a whole window (too idle to "
                         "profile, e.g. waiting on I/O) goes to E-cores (eco) or is left alone (default)")
    ap.add_argument("--override", choices=["eco", "high", "default"],
                    help="apply: ignore the plan and give every thread this state (naive baseline: eco)")
    ap.add_argument("--dry-run", action="store_true", help="apply: decide and log, change nothing")
    ap.add_argument("--period", type=float, default=0.5, help="apply: seconds between ticks (default 0.5)")
    ap.add_argument("--duration", type=float, help="apply: stop after this many seconds")
    ap.add_argument("--summary-out", help="apply: write the run summary JSON here")
    argv = sys.argv[1:] if argv is None else list(argv)
    cmd = []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    args = ap.parse_args(argv)
    if args.mode == "apply":
        return cmd_apply(args, cmd)
    if args.mode == "plan":
        if not args.out:
            ap.error("plan needs --out <plan.json>")
        return cmd_plan(args)
    return cmd_replay(args) if args.mode == "replay" else cmd_live(args)


if __name__ == "__main__":
    sys.exit(main())
