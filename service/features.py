"""
Per-bin phase features, standard library only. Port of analysis/features.py
(CORE_COUNTERS, SAMPLE_UNIT, MIN_UNITS, extract_core_aware_features, fill_unmeasured).

What this does, in plain words: every 0.5 s "bin" the collector hands us raw hardware counter
totals for one thread (instructions retired, cycles, branches, ...). The models were trained on
8 ratios computed from those totals, so this file turns counters into the same 8 ratios with
exactly the same rules as training. If the rules differ even slightly, the models see inputs
they were never trained on, so tests/test_service_parity.py checks this file against
analysis/features.py bin by bin.

The rules (see PROJECT_CONTEXT.md §3, "Unmeasured vs zero"):
  - P-cores and E-cores have different counter names for the same idea (CORE_COUNTERS).
  - The four top-down counters are divided by their own sum. If retiring, frontend-bound or
    backend-bound reads 0, the counter was not sampled in this bin (VTune rotates through many
    events, so some are never scheduled in a short bin): the bin is "not measured" (None).
  - Rare-event ratios (memory stalls, branch mispredicts) are recorded in steps of one VTune
    sample (SAMPLE_UNIT). Their ratio is only trusted when the denominator is at least MIN_UNITS
    samples' worth; otherwise None.
  - Clipping: fractions to [0, 1], IPC to [0, 8].
  - Carry-forward (CarryForward): a None feature takes the thread's last measured value. Until
    every feature has been measured once, the bin is not usable at all.
  - Live only (no effect in replay): a bin in which the thread ran on both core types for more
    than 10% of the time is "not measured", because the counters would mix P and E events.
"""

# Per-core-type counters. COPY of analysis/features.py CORE_COUNTERS; keep identical.
CORE_COUNTERS = {
    "p": {
        "retiring": "UOPS_RETIRED.SLOTS",
        "fe_bound": "IDQ_BUBBLES.CORE",
        "be_bound": "TOPDOWN.BACKEND_BOUND_SLOTS",
        "bad_spec": "TOPDOWN.BR_MISPREDICT_SLOTS",   # excludes machine clears (rare here)
        "mem_stall": ["MEMORY_STALLS.L2", "MEMORY_STALLS.L3", "MEMORY_STALLS.MEM"],
        "dram_stall": ["MEMORY_STALLS.MEM"],
    },
    "e": {
        "retiring": "TOPDOWN_RETIRING.ALL_P",
        "fe_bound": "TOPDOWN_FE_BOUND.ALL_P",
        "be_bound": "TOPDOWN_BE_BOUND.ALL_P",
        "bad_spec": "TOPDOWN_BAD_SPECULATION.ALL_P",
        "mem_stall": ["MEM_BOUND_STALLS_LOAD.ALL"],   # = L2_HIT + LLC_HIT + LLC_MISS
        "dram_stall": ["MEM_BOUND_STALLS_LOAD.LLC_MISS"],
    },
}
TOPDOWN_FEATURES = ["retiring", "fe_bound", "be_bound", "bad_spec"]

# Size of one VTune sample for the rare-event numerators, per core type (smallest non-zero
# reading in stage1_v4). COPY of analysis/features.py; keep identical so inputs match training.
SAMPLE_UNIT = {
    "p": {"stall": 25_000_075, "mispredict": 10_000_225},
    "e": {"stall": 10_000_030, "mispredict": 2_000_030},
}
MIN_UNITS = {"stall": 20, "mispredict": 10}
IPC_MAX = 8.0

PHASE_FEATURES = ["ipc", "retiring", "fe_bound", "be_bound", "bad_spec",
                  "mem_stall_frac", "dram_stall_frac", "branch_mispredict_rate"]

# Counters common to both core types.
INST = "INST_RETIRED.ANY"
CYCLES = "CPU_CLK_UNHALTED.THREAD"
REF_TSC = "CPU_CLK_UNHALTED.REF_TSC"      # reference cycles: fixed rate while the core runs
BRANCHES = "BR_INST_RETIRED.ALL_BRANCHES"
MISPREDICTS = "BR_MISP_RETIRED.ALL_BRANCHES"

# The 18 counters a live collector must deliver per thread per bin (a P-core bin needs the 4
# common + 7 P-only + REF_TSC; an E-core bin the 4 common + 6 E-only + REF_TSC).
COMMON_COUNTERS = [INST, CYCLES, BRANCHES, MISPREDICTS]


def _core_counter_names(ct: str) -> list:
    c = CORE_COUNTERS[ct]
    names = [c[f] for f in TOPDOWN_FEATURES] + c["mem_stall"] + c["dram_stall"]
    return list(dict.fromkeys(names))     # MEMORY_STALLS.MEM appears in both P stall lists


P_ONLY_COUNTERS = _core_counter_names("p")
E_ONLY_COUNTERS = _core_counter_names("e")
REQUIRED_COUNTERS = COMMON_COUNTERS + P_ONLY_COUNTERS + E_ONLY_COUNTERS + [REF_TSC]
assert len(REQUIRED_COUNTERS) == 18

# A live bin counts only if the thread spent at least this share of its running time on one
# core type (training runs were pinned to one core type, so their counters never mix).
MIN_CORE_SHARE = 0.9


def _ratio(num, den):
    """num / den, None where den is None or <= 0 (= analysis _ratio_or_nan)."""
    if den is None or den <= 0:
        return None
    return num / den


def _clip(v, hi):
    if v is None:
        return None
    return min(max(v, 0.0), hi)


def bin_features(counters: dict, core_type: str, core_share: float = 1.0) -> list:
    """The 8 PHASE_FEATURES for one bin, before carry-forward; None = not measured this bin.

    counters: counter name -> value for this thread and bin. core_type: "p" or "e" (the core
    type the thread ran on). core_share: share of the bin's running time on that core type.
    Mirrors analysis/features.py:extract_core_aware_features operation by operation.
    """
    if core_type not in CORE_COUNTERS or core_share < MIN_CORE_SHARE:
        return [None] * len(PHASE_FEATURES)
    cols = CORE_COUNTERS[core_type]
    unit = SAMPLE_UNIT[core_type]
    out = dict.fromkeys(PHASE_FEATURES)

    td = {f: counters[cols[f]] for f in TOPDOWN_FEATURES}
    # retiring / fe / be are never truly 0 on a busy core; bad_spec can be
    measured = td["retiring"] > 0 and td["fe_bound"] > 0 and td["be_bound"] > 0
    if measured:
        total = td["retiring"] + td["fe_bound"] + td["be_bound"] + td["bad_spec"]
        for f in TOPDOWN_FEATURES:
            out[f] = td[f] / total

    cycles = counters[CYCLES]
    cyc = cycles if cycles >= MIN_UNITS["stall"] * unit["stall"] else None
    out["mem_stall_frac"] = _ratio(sum(counters[c] for c in cols["mem_stall"]), cyc)
    out["dram_stall_frac"] = _ratio(sum(counters[c] for c in cols["dram_stall"]), cyc)
    branches = counters[BRANCHES]
    br = branches if branches >= MIN_UNITS["mispredict"] * unit["mispredict"] else None
    out["branch_mispredict_rate"] = _ratio(counters[MISPREDICTS], br)
    out["ipc"] = _ratio(counters[INST], cycles)

    return [_clip(out[f], IPC_MAX if f == "ipc" else 1.0) for f in PHASE_FEATURES]


class CarryForward:
    """Per-thread causal fill: each None takes the thread's last measured value of that feature.

    fill() returns the filled feature list, or None while some feature has never been measured
    (= analysis fill_unmeasured dropping a thread's leading bins).
    """

    def __init__(self):
        self.last = [None] * len(PHASE_FEATURES)

    def fill(self, raw: list):
        self.last = [r if r is not None else l for r, l in zip(raw, self.last)]
        if any(v is None for v in self.last):
            return None
        return list(self.last)
