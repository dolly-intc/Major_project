"""
Actuator hook: turns a policy action into an operating-system call. Stdlib only.

PHASE 1 STATUS: only the no-op actuator exists. The real one is written in Phase 2, after the
week-1 test-machine probe (collect/probe_live.py, test 0.4) has shown which mechanism actually
moves threads and lowers energy on the test machine.

What the real actuator will do (plan, PROJECT_CONTEXT.md §5 settled decisions):
  "eco"  -> SetThreadInformation(thread, ThreadPowerThrottling, {ControlMask=EXECUTION_SPEED,
            StateMask=EXECUTION_SPEED}): Windows "EcoQoS", which Thread Director honours by
            preferring E-cores and lower clocks for that thread.
  "high" -> the same call with StateMask=0: explicitly "not throttled" (high QoS).
  optional stronger mode: SetThreadSelectedCpuSets (a soft preference for a set of cores).
  On exit: undo every change it made (reset_all), so no thread is left throttled.
  NEVER SetThreadAffinityMask: a hard mask overrides Thread Director and disables the kernel's
  load balancing for that thread (README.md in this folder).
"""


class NullActuator:
    """Applies nothing; used by `replay` and `observe`. Reports success so the policy's
    per-thread state (applied action, time of last move) evolves as if it had acted."""

    def __init__(self):
        self.calls = []

    def apply(self, thread_key: tuple, action: str) -> bool:
        self.calls.append((thread_key, action))
        return True

    def reset_all(self):
        self.calls.clear()


class QosActuator:
    """Placeholder for the Windows QoS actuator (Phase 2)."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "The QoS actuator is written in Phase 2, after collect/probe_live.py (test 0.4) "
            "confirms on the test machine that EcoQoS moves threads to E-cores and lowers energy.")
