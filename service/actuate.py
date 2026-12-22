"""
Actuators: turn a placement state into an operating-system call. Stdlib only.

States (what the policy / plan asks for):
  "eco"      efficiency work: should run on E-cores;
  "high"     worth a P-core: explicitly not throttled;
  "default"  leave the thread to Windows (also what every changed thread is reset to on exit).

Mechanisms (QosActuator(mechanism=...)):
  "ecoqos"   SetThreadInformation + ThreadPowerThrottling (Windows "EcoQoS"), the settled
             mechanism (PROJECT_CONTEXT.md §5). The week-1 probe (collect/probe_live.py, test 0.4)
             confirmed that it moves threads to E-cores and lowers package power by 13-30%.
             Side effect: EcoQoS also lowers the clock speed, so a demoted job slows more than
             the pure P-vs-E difference.
  "cpusets_fast"  (added 2026-12-21, plan v2) eco -> the E-core CPU sets AND explicitly not
             throttled (high QoS): the thread runs on E-cores at full clock speed. Windows otherwise
             throttles threads of background work (stage4_eval_v1), and EcoQoS adds a clock cap,
             which is what made eco jobs so slow. high -> no CPU sets + high QoS; default as below.
  "cpusets"  SetThreadSelectedCpuSets: eco -> the E-core CPU sets, high/default -> no
             selection (high also clears throttling). A soft preference that steers the thread
             without the EcoQoS clock cap; the evaluation compares the two.
NEVER SetThreadAffinityMask: a hard mask overrides Thread Director and disables the kernel's load
balancing for that thread (README.md in this folder).

Every thread an actuator changed is remembered and reset to "default" by reset_all(), so no
thread stays throttled after the service stops.
"""

import winapi


class NullActuator:
    """Applies nothing (replay, observe, dry runs). Reports success so the caller's per-thread
    state evolves as if it had acted."""

    def __init__(self):
        self.calls = []

    def apply(self, thread, action: str) -> bool:
        self.calls.append((getattr(thread, "key", thread), action))
        return True

    def reset_all(self):
        self.calls.clear()


class QosActuator:
    """Windows actuator for the runtime applier. apply() takes a winapi.Thread (open handle)."""

    def __init__(self, mechanism: str = "ecoqos", topology: dict = None):
        if mechanism not in ("ecoqos", "cpusets", "cpusets_fast"):
            raise ValueError(mechanism)
        self.mechanism = mechanism
        self.changed = {}           # tid -> Thread, threads whose state is not "default"
        self.errors = {}            # Windows error code -> count
        self.e_set_ids = []
        if mechanism in ("cpusets", "cpusets_fast"):
            if topology is None:
                from topology import get_topology
                topology = get_topology()
            ids = winapi.cpu_set_ids()
            self.e_set_ids = [ids[c] for c in topology["e_cores"] if c in ids]
            if not self.e_set_ids:
                raise RuntimeError("no CPU set ids found for the E-cores")

    def apply(self, thread, action: str) -> bool:
        h = thread.handle
        if self.mechanism == "ecoqos":
            err = winapi.set_qos(h, action)
        elif action == "eco":
            err = winapi.set_cpu_sets(h, self.e_set_ids)
            if not err and self.mechanism == "cpusets_fast":
                err = winapi.set_qos(h, "high")
        else:
            err = winapi.set_cpu_sets(h, []) or winapi.set_qos(h, "high" if action == "high" else "default")
        if err:
            self.errors[err] = self.errors.get(err, 0) + 1
            return False
        if action == "default":
            self.changed.pop(thread.tid, None)
        else:
            self.changed[thread.tid] = thread
        return True

    def forget(self, tid):
        """The thread ended; nothing to reset."""
        self.changed.pop(tid, None)

    def reset_all(self) -> int:
        n = 0
        for tid, th in list(self.changed.items()):
            if th.handle:
                if self.mechanism in ("cpusets", "cpusets_fast"):
                    winapi.set_cpu_sets(th.handle, [])
                if winapi.set_qos(th.handle, "default") == 0:
                    n += 1
        self.changed.clear()
        return n
