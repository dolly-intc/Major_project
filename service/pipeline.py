"""
The pipeline core: counters in, decisions out. Stdlib only.

This is the part that is the same whichever live counter source wins the week-1 probe. A
collector (replay.py today; a live collector in Phase 2) calls Pipeline.step() once per 0.5 s
bin with one Sample per thread that ran in that bin. step() then, for each thread:
  1. turns its counters into the 8 features (features.py) and carries forward unmeasured ones;
  2. once it has 4 consecutive bins, builds the 2 s window (state.py);
  3. runs Model A (phase, distance to the nearest centroid), Model B (next phase, display only)
     and Model C (P/E preference) (models.py);
  4. asks the policy what to do (policy.py) and hands any action to the actuator (actuate.py);
  5. writes one decision-log line (decision_log.py) and returns the same record.
All samples of a bin must arrive in the same step() call, because the busy-thread count of a
process needs every thread of that bin.
"""

from actuate import NullActuator
from decision_log import DecisionLog
from features import REF_TSC
from policy import PolicyConfig, decide, preference
from state import Concurrency, ThreadState, log2_busy, tkey

class Sample:
    """One thread's counters for one bin, as a collector delivers them."""

    __slots__ = ("pid", "tid", "create_time", "proc_key", "process_name", "core_type", "core_share",
                 "counters")

    def __init__(self, pid, tid, create_time, proc_key, process_name, core_type, counters, core_share=1.0):
        self.pid, self.tid, self.create_time = pid, tid, create_time
        self.proc_key = proc_key              # key for "same process" in the busy-thread count
        self.process_name = process_name
        self.core_type = core_type            # "p" or "e": the core type it ran on in this bin
        self.core_share = core_share          # share of the bin's running time on that core type
        self.counters = counters              # counter name -> value (features.REQUIRED_COUNTERS)

    @property
    def key(self):
        return (self.pid, self.tid, self.create_time)


class Pipeline:
    def __init__(self, models, policy: PolicyConfig = None, log: DecisionLog = None, actuator=None,
                 windows_from_sec: float = None, context: dict = None, keep_window: bool = False,
                 forget_after_sec: float = None):
        """windows_from_sec: bins starting before this time only feed carry-forward (replay: 0.25,
        dropping each recording's first bin as analysis/windows.py does). context: extra fields
        copied into every record (e.g. the replayed run_id). keep_window: add the 32-value window to
        each record (the decision log writes it only if asked). forget_after_sec: drop the state of a
        thread not seen for this long (None = never; analysis carries features forward across any
        gap, so replay keeps every thread; a live collector should set it, e.g. 300 s)."""
        self.m = models
        self.policy = policy or PolicyConfig()
        self.log = log or DecisionLog(None)
        self.actuator = actuator or NullActuator()
        self.windows_from_sec = windows_from_sec
        self.context = context or {}
        self.keep_window = keep_window or self.log.log_window
        self.forget_after_sec = forget_after_sec
        self.threads = {}
        self.conc = Concurrency()

    def step(self, bin_start: float, bin_end: float, samples: list) -> list:
        for s in samples:
            self.conc.record(s.proc_key, bin_start, s.counters[REF_TSC])
        windowed = self.windows_from_sec is None or bin_start >= self.windows_from_sec
        records = []
        for s in samples:
            st = self.threads.get(s.key)
            if st is None:
                st = self.threads[s.key] = ThreadState(s.key, s.proc_key, s.process_name, self.m.b.min_dur)
            w = st.add_bin(bin_start, bin_end, s.counters, s.core_type, s.core_share, windowed)
            if w is not None:
                records.append(self._evaluate(st, w, bin_end))
        self.conc.prune(bin_start - 4 * (bin_end - bin_start) - 1.0)
        if self.forget_after_sec is not None:
            for k in [k for k, st in self.threads.items() if bin_end - st.last_seen > self.forget_after_sec]:
                del self.threads[k]
        return records

    def _evaluate(self, st: ThreadState, w, now: float) -> dict:
        a = self.m.a.run(w.features)
        committed, run = st.hyst.step(a["phase"])
        next_phase = None
        if len(st.history) == 2:          # Model B needs windows t-1 and t-2 of the same segment
            next_phase = self.m.b.predict(self.m.b.inputs(a, committed, run, st.history[-1], st.history[-2]))
        st.history.append(a)

        busy = self.conc.window_mean(st.proc_key, w.starts)
        lbusy = log2_busy(busy)
        out = self.m.c.predict(self.m.c.inputs(a, w.core_type == "p", lbusy))
        pref, conf = preference(out, self.m.c.log_tau)
        active = w.active

        # Model B (next_phase) is deliberately NOT passed to the policy: display only.
        action, reason = decide(self.policy, st, active=active, ood=a["ood"], out=out,
                                log_tau=self.m.c.log_tau, now=now)
        if action != "none" and self.actuator.apply(st.key, action):
            st.applied, st.last_move = action, now

        pid, tid, ctime = st.key
        rec = dict(self.context)
        rec.update({
            "t": now, "pid": pid, "tid": tid, "create_time": ctime, "process": st.process_name,
            "core_type": w.core_type, "window_start": tkey(w.start), "window_end": tkey(w.end),
            "window_index": w.index, "features": w.bins_last,
            "phase": a["phase"], "phase_name": self.m.a.phase_names.get(a["phase"]),
            "nearest_dist": a["nearest_dist"], "ood": a["ood"], "committed_phase": committed,
            "model_b_next_phase": next_phase,
            "model_c_out": out, "preference": pref, "confidence": conf,
            "ref_rate": w.ref_rate, "active": active, "busy_threads": busy, "log2_busy": lbusy,
            "action": action, "reason": reason, "applied": st.applied,
        })
        if self.keep_window:
            rec["window"] = w.features
            rec["embedding"] = a["emb"]
        self.log.write(rec)
        return rec
