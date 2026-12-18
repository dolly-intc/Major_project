"""
Profile-then-place: turn profiled runs into a placement plan. Stdlib only.

Why this exists (PROJECT_CONTEXT.md §6, week-1 probe, 2026-11-30): no live per-thread counter source
is cheap enough to drive placement during the energy evaluation. Windows' ETW counters lack the
top-down and memory-stall events, and VTune in rolling chunks costs ~1.2-2 cores. So the
models run once, on a VTune profile of each job, and the result is a plan. At run time a light
applier (no hardware counters, only OS thread CPU times) looks the job up in the plan and sets
EcoQoS / high QoS per thread.

How a plan is built. Every profiled window goes through the normal pipeline (features -> Models
A/B/C -> policy gates) in pipeline.Pipeline. Windows are grouped by

    profile   the job configuration that was profiled, e.g. "zstd:8" (workload:thread_count);
    process   the executable the thread belongs to (Stage 1 recordings have no image names, so
              replayed profiles use the workload name);
    role      a stable name for a kind of thread, e.g. "zstd.exe+0x1a2b0" (module + offset of the
              thread's start address, winapi.RoleNamer; would be recorded while profiling). Thread ids change
              between runs, roles do not. Without role information every thread is role "*".

and each group gets ONE action:
    usable    = windows that are active and in distribution (policy gates 2-3);
    decisive  = usable windows with |Model C output - log tau| >= margin (gate 4);
    "eco"     if >= min_decisive_share of usable windows are decisive and >= min_vote of the
              decisive ones prefer E;   "high" likewise for P;   otherwise "none" (leave it to
              Windows: neutral threads are never touched).
A process-level action (all its threads pooled) is the fallback for threads whose role was not
seen while profiling (e.g. 7-Zip's short-lived workers).

Each profile also stores the process's mean log2 busy-thread count. At run time the applier
picks, per process, the profile whose busy level is nearest to the one it measures, so the same
executable can get different actions at different concurrency (zstd 1 thread -> eco, zstd 4-8
threads -> high), as Model C learned.

What a plan cannot do: follow phase changes within a run. One action per thread role is the
honest summary of a profile (state this in the report). Model B is not used (display only).
"""

import json
from collections import defaultdict

PLAN_VERSION = 1
DEFAULT_MIN_DECISIVE_SHARE = 0.25
DEFAULT_MIN_VOTE = 0.70
DEFAULT_MIN_DECISIVE_WINDOWS = 4


class _Tally:
    __slots__ = ("windows", "usable", "decisive", "votes_e", "votes_p", "out_sum", "busy_sum",
                 "phases", "threads")

    def __init__(self):
        self.windows = self.usable = self.decisive = self.votes_e = self.votes_p = 0
        self.out_sum = self.busy_sum = 0.0
        self.phases = defaultdict(int)
        self.threads = set()

    def add(self, rec, margin):
        self.windows += 1
        self.threads.add((rec.get("run_id"), rec["pid"], rec["tid"], rec.get("create_time")))
        if not rec["active"] or rec["ood"]:
            return
        self.usable += 1
        self.out_sum += rec["model_c_out"]
        self.busy_sum += rec["log2_busy"]
        self.phases[rec["phase_name"] or str(rec["phase"])] += 1
        if rec["confidence"] >= margin:
            self.decisive += 1
            if rec["preference"] == "E":
                self.votes_e += 1
            else:
                self.votes_p += 1

    def summary(self, rule):
        decisive_share = self.decisive / self.usable if self.usable else 0.0
        action, why = "none", "no_usable_windows"
        if self.usable:
            if self.decisive < rule["min_decisive_windows"] or decisive_share < rule["min_decisive_share"]:
                why = "mostly_neutral"
            else:
                share_e = self.votes_e / self.decisive
                if share_e >= rule["min_vote"]:
                    action, why = "eco", "decisive_E"
                elif 1.0 - share_e >= rule["min_vote"]:
                    action, why = "high", "decisive_P"
                else:
                    why = "split_vote"
        return {
            "action": action, "why": why,
            "windows": self.windows, "usable": self.usable, "decisive": self.decisive,
            "decisive_share": round(decisive_share, 3),
            "votes_e": self.votes_e, "votes_p": self.votes_p,
            "mean_model_c_out": round(self.out_sum / self.usable, 4) if self.usable else None,
            "mean_log2_busy": round(self.busy_sum / self.usable, 3) if self.usable else None,
            "phase_share": {k: round(v / self.usable, 3) for k, v in sorted(self.phases.items())}
                           if self.usable else {},
            "threads_seen": len(self.threads),
        }


def build_plan(records, *, profile_of, process_of=None, role_of=None, margin, log_tau, tau,
               min_decisive_share=DEFAULT_MIN_DECISIVE_SHARE, min_vote=DEFAULT_MIN_VOTE,
               min_decisive_windows=DEFAULT_MIN_DECISIVE_WINDOWS, sources=None) -> dict:
    """records: pipeline records (decision-log dicts). profile_of(rec) -> profile id such as
    "zstd:8"; process_of(rec) -> executable name (default rec["process"]); role_of(rec) -> role or
    None (default None = role "*")."""
    process_of = process_of or (lambda r: r["process"])
    role_of = role_of or (lambda r: None)
    rule = {"margin": margin, "min_decisive_share": min_decisive_share, "min_vote": min_vote,
            "min_decisive_windows": min_decisive_windows}
    proc_tally = defaultdict(_Tally)
    role_tally = defaultdict(_Tally)
    for rec in records:
        prof, proc = profile_of(rec), process_of(rec)
        proc_tally[(prof, proc)].add(rec, margin)
        role = role_of(rec)
        if role:
            role_tally[(prof, proc, role)].add(rec, margin)

    processes = {}
    for (prof, proc), tally in sorted(proc_tally.items()):
        entry = tally.summary(rule)
        entry["roles"] = {role: t.summary(rule) for (p2, q2, role), t in sorted(role_tally.items())
                          if p2 == prof and q2 == proc}
        processes.setdefault(proc, {})[prof] = entry
    return {
        "version": PLAN_VERSION, "tau": tau, "log_tau": log_tau, "rule": rule,
        "sources": sources or [], "processes": processes,
    }


def save_plan(plan: dict, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)


def load_plan(path) -> dict:
    with open(path, encoding="utf-8") as f:
        plan = json.load(f)
    if plan.get("version") != PLAN_VERSION:
        raise ValueError(f"{path}: plan version {plan.get('version')}, expected {PLAN_VERSION}")
    return plan


def _norm(name: str) -> str:
    name = (name or "").lower()
    return name[:-4] if name.endswith(".exe") else name


def select_profile(plan: dict, process_name: str, live_log2_busy: float):
    """(profile_id, entry) of the process's profile whose mean busy level is nearest to the live
    one, or (None, None) if the process is not in the plan."""
    profs = None
    for name, p in plan["processes"].items():
        if _norm(name) == _norm(process_name):
            profs = p
            break
    if not profs:
        return None, None
    best = None
    for pid_, entry in profs.items():
        lb = entry.get("mean_log2_busy")
        if lb is None:
            continue
        d = abs(lb - live_log2_busy)
        if best is None or d < best[0]:
            best = (d, pid_, entry)
    return (best[1], best[2]) if best else (None, None)


def action_for(entry: dict, role) -> tuple:
    """(action, source) for one thread: its role's action if the role was profiled, else the
    process-level action."""
    if entry is None:
        return "none", "not_in_plan"
    r = entry.get("roles", {}).get(role) if role else None
    if r is not None:
        return r["action"], "role"
    return entry["action"], "process"
