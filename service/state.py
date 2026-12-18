"""
Per-thread and per-process state, standard library only.

Why there is state at all: the models do not look at one 0.5 s bin, they look at a 2 s window =
the thread's last 4 consecutive bins. So for every thread the service remembers its recent bins,
its carry-forward values, Model B's short history and the placement it last applied.

Thread identity. Windows reuses a thread id (tid) once the thread has exited, sometimes within
the same run (PROJECT_CONTEXT.md §7 item 11). So a thread is identified by
(process id, thread id, thread creation time); a live collector gets the creation time from the
OS. Recorded VTune traces have no creation time, so replay.py uses the row's occurrence number
within the bin instead (see replay.py).

The rules below copy analysis/windows.py and analysis/model_c.py so the inputs match training:
  - bins of a window must be consecutive: a gap of more than MAX_GAP_SEC (1.5 bins) between two
    bins starts a new segment, which also restarts Model B's history and the committed phase
    (analysis builds windows and Model B sequences from one consecutive run of bins);
  - a window is "active" when its reference cycles (CPU_CLK_UNHALTED.REF_TSC, a counter that
    ticks at a fixed rate while the core is running) average >= 0.5 G per second over the 2 s;
  - concurrency = how many threads of the same process were busy (>= 0.5 G reference cycles per
    second) in each of the window's 4 bins, averaged; Model C gets log2(max(1, that)).
"""

import math
from collections import deque

from features import CarryForward, bin_features, REF_TSC, INST
from models import Hysteresis

BIN_SEC = 0.5
WINDOW_BINS = 4
WINDOW_SEC = WINDOW_BINS * BIN_SEC
MAX_GAP_SEC = BIN_SEC * 1.5          # analysis/windows.py: expected_gap = bin_size * 1.5
MIN_REF_RATE = 0.5e9                 # analysis/model_c.py MIN_REF_RATE (reference cycles per second)


def tkey(t: float) -> float:
    """Bin times as dictionary keys (analysis rounds them to 3 decimals too)."""
    return round(t, 3)


class Window:
    """One 2 s window of one thread, ready for the models."""

    __slots__ = ("start", "end", "starts", "features", "bins_last", "inst", "ref", "core_type", "index")

    def __init__(self, bins: list, index: int):
        self.start = bins[0]["start"]
        self.end = bins[-1]["end"]
        self.starts = [tkey(b["start"]) for b in bins]
        self.features = [v for b in bins for v in b["feats"]]       # bin-major, 32 values
        self.bins_last = bins[-1]["feats"]
        self.inst = sum(b["inst"] for b in bins)
        self.ref = sum(b["ref"] for b in bins)
        self.core_type = bins[-1]["core_type"]                      # "on a P-core now"
        self.index = index                                          # position in its segment

    @property
    def ref_rate(self) -> float:
        return self.ref / WINDOW_SEC

    @property
    def active(self) -> bool:
        return self.ref > 0 and self.ref_rate >= MIN_REF_RATE


class ThreadState:
    def __init__(self, key: tuple, proc_key, process_name: str, min_dur: int):
        self.key = key                   # (pid, tid, create_time)
        self.proc_key = proc_key         # what "same process" means for concurrency
        self.process_name = process_name
        self.carry = CarryForward()
        self.hyst = Hysteresis(min_dur)
        self.bins = deque(maxlen=WINDOW_BINS)
        self.history = deque(maxlen=2)   # Model A outputs of the previous 2 windows (Model B)
        self.last_start = None
        self.window_index = -1
        self.last_seen = None
        self.dropped_bins = 0            # bins before the first full measurement
        # placement state (policy.py)
        self.applied = None              # None (untouched) / "eco" / "high"
        self.last_move = None

    def new_segment(self):
        self.bins.clear()
        self.history.clear()
        self.hyst.reset()
        self.window_index = -1

    def add_bin(self, start: float, end: float, counters: dict, core_type: str,
                core_share: float = 1.0, windowed: bool = True):
        """Feed one bin. Returns a Window when the thread has 4 consecutive usable bins, else None.

        windowed=False: the bin only updates carry-forward (replay uses this for the first bin of
        a recording, which analysis/windows.py drops as start-up noise).
        """
        self.last_seen = end
        filled = self.carry.fill(bin_features(counters, core_type, core_share))
        if filled is None:
            self.dropped_bins += 1
            return None
        if not windowed:
            return None
        if self.last_start is not None:
            if start <= self.last_start:
                return None              # duplicate / out-of-order bin: ignore
            if start - self.last_start > MAX_GAP_SEC:
                self.new_segment()
        self.last_start = start
        self.bins.append({"start": start, "end": end, "feats": filled, "inst": counters[INST],
                          "ref": counters[REF_TSC], "core_type": core_type})
        if len(self.bins) < WINDOW_BINS:
            return None
        self.window_index += 1
        return Window(list(self.bins), self.window_index)


class Concurrency:
    """Busy threads per process per bin (analysis/model_c.py:window_counters, 'concurrency')."""

    def __init__(self):
        self.busy = {}                   # proc_key -> {bin start: number of busy threads}

    def record(self, proc_key, start: float, ref_tsc: float):
        d = self.busy.setdefault(proc_key, {})
        k = tkey(start)
        d[k] = d.get(k, 0) + (1 if ref_tsc / BIN_SEC >= MIN_REF_RATE else 0)

    def window_mean(self, proc_key, starts: list) -> float:
        d = self.busy.get(proc_key, {})
        vals = [d[k] for k in starts if k in d]
        return sum(vals) / len(vals) if vals else 0.0

    def prune(self, before: float):
        for d in self.busy.values():
            for k in [k for k in d if k < before]:
                del d[k]


def log2_busy(mean_busy: float) -> float:
    return math.log2(max(1.0, mean_busy))
