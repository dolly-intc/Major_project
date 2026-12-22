"""
Runtime applier for profile-then-place. Standard library only.

What it does: applies a placement plan (plan.py, built offline from VTune profiles by the three
models) to running jobs. It reads NO hardware performance counters, so the energy measurement is
not disturbed by monitoring. Every `period` seconds (default 0.5 s, the bin length of the training
data) it:
  1. takes one snapshot of all processes and threads;
  2. for each tracked job (a root process plus all its descendants, e.g. the Python driver and
     x264.exe), reads each thread's reference-cycle count (winapi.thread_cycles, the
     operating-system counterpart of VTune's CPU_CLK_UNHALTED.REF_TSC);
  3. counts the job's busy threads: >= 0.5 G reference cycles per second, the same rule as
     training (analysis/model_c.py MIN_REF_RATE). It keeps the last 4 counts (2 s, one training
     window) and computes log2(max(1, mean));
  4. once a full 2 s window exists, picks the plan profile whose busy level is nearest
     (plan.select_profile), so one executable can get different actions at different
     concurrency (zstd 1 thread -> eco, zstd 4-8 threads -> high);
  5. gives each thread its role's action, or the process-level action for roles never
     profiled (plan.action_for). "none" means "leave it to Windows" (state "default");
  6. asks the actuator to change a thread only if the wanted state differs from the one applied
     and at least min_dwell seconds have passed since that thread's last change. New threads are
     set at once.
On exit it resets every thread it changed (actuator.reset_all).

The naive baseline of the evaluation ("mark every background thread efficient") is the same loop
with override="eco": no plan, no models.

Thread roles (tested on the dev machine, 2026-12-18): workers started through the C runtime all share
one start address (zstd 8 threads: 1 x zstd.exe main, 8 x msvcrt.dll+0x3f100, 1 x ntdll pool thread;
7-Zip: main + ntdll pool threads). So a role separates only main thread / workers / OS pool threads.
The evaluation plan, built from the Stage 1 profiles, has no roles: every thread of a job gets the
process-level action, which is the workers' action since the workers do the work.

Limits, to state in the report: one action per job (per thread role) per profile, so no phase
following; threads that live less than one period are never seen (e.g. some of 7-Zip's short
workers); the profile is chosen by the nearest busy level, so during a job's first seconds it can
briefly pick a lower-concurrency profile (zstd 8 threads picked zstd:4 for 1-2 ticks).

Overhead (dev laptop, ~400 processes / ~6,100 threads): one tick = one NtQuerySystemInformation
call (~5 ms, the kernel copying the whole system's thread list) + ~1-2 ms of Python; applier
process CPU 0.1-1.3% of one core on zstd 1 and 8 threads. Measure again on the test machine.
"""

import json
import math
import time
from collections import deque
from pathlib import Path

import winapi
from plan import action_for, select_profile

MIN_REF_RATE = 0.5e9        # busy thread: >= 0.5 G reference cycles per second (as in training)
WINDOW_TICKS = 4            # 4 x 0.5 s = one 2 s training window
STATES = ("eco", "high", "default")


class Job:
    def __init__(self, root_pid: int, process: str, source: str):
        self.root_pid, self.process, self.source = root_pid, process, source
        self.busy = deque(maxlen=WINDOW_TICKS)
        self.pids = set()
        self.profile = None
        self.ended = False
        self.ticks = 0
        self.thread_seconds = {s: 0.0 for s in STATES}
        self.profiles_used = {}
        self.changes = 0


class Applier:
    def __init__(self, plan: dict = None, actuator=None, *, min_dwell: float = 4.0, period: float = 0.5,
                 override: str = None, log_path=None, roles: bool = True, min_ref_rate: float = MIN_REF_RATE,
                 none_state: str = "default", idle_state: str = "default"):
        """none_state: what a plan action of "none" means.
          "default"  leave the thread to Windows (the design). If Windows treats the job as background
                     work (e.g. no foreground window, Remote Desktop disconnected), Windows itself throttles it.
          "high"     keep it at full speed: the foreground-launched context, where Windows does not
                     throttle. Threads then also START at full speed (before the 2 s warm-up window is
                     complete), without counting as a move for the minimum-dwell rule.
        Added 2026-12-20 after stage4_eval_v1 showed that the Windows default depends on that context.

        idle_state: what to do with a job none of whose threads was busy during the whole last window
        (reason "idle": too idle for the models to profile, e.g. a job that mostly waits on I/O).
          "default"  nothing (as before).
          "eco"      the idle rule: move its threads to E-cores (a P-core cannot make waiting faster).
                     When the job becomes busy again, the plan decides as usual (after the minimum dwell).
        Added 2026-12-22 for the Stage 5 dashboard; not used in any Stage 4 campaign."""
        if plan is None and override is None:
            raise ValueError("need a plan or an override action")
        if override not in (None, "eco", "high", "default"):
            raise ValueError(override)
        if none_state not in ("default", "high"):
            raise ValueError(none_state)
        if idle_state not in ("default", "eco"):
            raise ValueError(idle_state)
        self.plan, self.override, self.none_state, self.idle_state = plan, override, none_state, idle_state
        from actuate import NullActuator
        self.act = actuator or NullActuator()
        self.min_dwell, self.period, self.min_ref_rate = min_dwell, period, min_ref_rate
        self.roles = winapi.RoleNamer() if roles else None
        self.handles = winapi.ThreadHandles(self.roles)
        self.jobs = []
        self.watches = []                  # (image name lower, plan process)
        self.state = {}                    # thread key -> [applied state, last move time]
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        self.log = open(log_path, "w", encoding="utf-8") if log_path else None
        self._last_t = None
        self.tick_ms = []
        self.t0 = None

    # -- jobs -----------------------------------------------------------------------------------
    def add_job(self, root_pid: int, process: str, source: str = "pid"):
        self.jobs.append(Job(root_pid, process, source))

    def add_watch(self, image: str, process: str):
        self.watches.append((image.lower(), process))

    def _discover(self, procs):
        tracked = set().union(*(j.pids for j in self.jobs)) if self.jobs else set()
        tracked |= {j.root_pid for j in self.jobs if not j.ended}
        for pid, (_, name) in procs.items():
            for image, process in self.watches:
                if name.lower() == image and pid not in tracked:
                    self.add_job(pid, process, source=f"watch:{image}")
                    tracked.add(pid)

    # -- one tick ---------------------------------------------------------------------------------
    def tick(self, now: float = None) -> list:
        t_start = time.perf_counter()
        now = time.perf_counter() if now is None else now
        if self.t0 is None:
            self.t0 = now
        dt = None if self._last_t is None else now - self._last_t
        self._last_t = now
        snap = winapi.Snapshot()
        procs = snap.procs
        if self.watches:
            self._discover(procs)

        for j in self.jobs:
            if not j.ended:
                j.pids = winapi.descendants(j.root_pid, procs)
                if not j.pids:
                    j.ended = True
                    if self.roles:
                        self.roles.forget(j.root_pid)
        all_pids = set().union(*(j.pids for j in self.jobs if not j.ended)) if self.jobs else set()
        before = set(self.handles.by_tid)
        threads = self.handles.sync(snap.threads_of(all_pids))
        for tid in before - set(self.handles.by_tid):
            if hasattr(self.act, "forget"):
                self.act.forget(tid)
        live_keys = {th.key for th in threads}
        for k in [k for k in self.state if k not in live_keys]:
            del self.state[k]

        by_job = {}
        pid_job = {pid: j for j in self.jobs if not j.ended for pid in j.pids}
        for th in threads:
            c = winapi.thread_cycles(th.handle)
            busy = (dt is not None and th.cycles is not None and c >= 0 and dt > 0
                    and (c - th.cycles) / dt >= self.min_ref_rate)
            th.cycles = c if c >= 0 else th.cycles
            j = pid_job.get(th.pid)
            if j is not None:
                by_job.setdefault(id(j), (j, []))[1].append((th, busy))

        records = []
        for j, items in by_job.values():
            records.append(self._decide(j, items, now, dt))
        self.tick_ms.append(1000 * (time.perf_counter() - t_start))
        if self.log:
            for r in records:
                self.log.write(json.dumps(r, separators=(",", ":")) + "\n")
            self.log.flush()           # the live dashboard reads this file while the service runs
        return records

    def _decide(self, j: Job, items: list, now: float, dt):
        j.ticks += 1
        if dt is not None:
            j.busy.append(sum(1 for _, b in items if b))
        mean_busy = sum(j.busy) / len(j.busy) if j.busy else 0.0
        lb = math.log2(max(1.0, mean_busy))
        entry, reason = None, "act"
        if self.override is None:
            if len(j.busy) < WINDOW_TICKS:
                reason = "warming_up"
            elif mean_busy == 0:
                reason = "idle"
            else:
                prof, entry = select_profile(self.plan, j.process, lb)
                if entry is None:
                    reason = "not_in_plan"
                else:
                    j.profile = prof
                    j.profiles_used[prof] = j.profiles_used.get(prof, 0) + 1

        changes, counts = [], {s: 0 for s in STATES}
        for th, _ in items:
            st = self.state.setdefault(th.key, ["default", None])
            if reason == "idle" and self.idle_state != "default":
                wanted = self.idle_state
                if wanted != st[0] and (st[1] is None or now - st[1] >= self.min_dwell):
                    if self.act.apply(th, wanted):
                        changes.append([th.tid, th.role, st[0], wanted, "idle_rule"])
                        st[0], st[1] = wanted, now
            elif reason != "act" and self.none_state != "default" and st[1] is None and st[0] != self.none_state:
                if self.act.apply(th, self.none_state):          # initial state, not a move (dwell untouched)
                    changes.append([th.tid, th.role, st[0], self.none_state, "initial"])
                    st[0] = self.none_state
            elif reason == "act":
                if self.override is not None:
                    wanted, src = self.override, "override"
                else:
                    a, src = action_for(entry, th.role)
                    wanted = self.none_state if a == "none" else a
                if wanted != st[0] and (st[1] is None or now - st[1] >= self.min_dwell):
                    if self.act.apply(th, wanted):
                        changes.append([th.tid, th.role, st[0], wanted, src])
                        st[0], st[1] = wanted, now
            counts[st[0]] += 1
            if dt is not None:
                j.thread_seconds[st[0]] += dt
        j.changes += len(changes)
        return {"t": round(now - self.t0, 3), "root_pid": j.root_pid, "process": j.process,
                "profile": j.profile if self.override is None else f"override:{self.override}",
                "reason": reason, "threads": len(items), "busy_threads": j.busy[-1] if j.busy else None,
                "mean_busy": round(mean_busy, 3), "log2_busy": round(lb, 3), "states": counts,
                "changes": changes}

    # -- loop -------------------------------------------------------------------------------------
    def run(self, duration: float = None, stop_when_done: bool = True) -> dict:
        start = time.perf_counter()
        cpu0 = time.process_time()
        k = 0
        try:
            while True:
                self.tick()
                k += 1
                now = time.perf_counter()
                if duration is not None and now - start >= duration:
                    break
                if stop_when_done and not self.watches and self.jobs and all(j.ended for j in self.jobs):
                    break
                time.sleep(max(0.0, start + k * self.period - time.perf_counter()))
        except KeyboardInterrupt:
            pass
        finally:
            reset = self.close()
        wall = time.perf_counter() - start
        cpu = time.process_time() - cpu0
        return self.summary(wall, cpu, reset)

    def close(self) -> int:
        n = self.act.reset_all() if hasattr(self.act, "reset_all") else 0
        self.handles.close_all()
        if self.log:
            self.log.close()
            self.log = None
        return n or 0

    def summary(self, wall: float, cpu: float, reset: int) -> dict:
        ms = sorted(self.tick_ms)
        return {
            "wall_sec": round(wall, 2), "ticks": len(ms),
            "applier_cpu_sec": round(cpu, 3),
            "applier_cpu_share_of_one_core": round(cpu / wall, 4) if wall else None,
            "tick_ms_median": round(ms[len(ms) // 2], 2) if ms else None,
            "tick_ms_max": round(ms[-1], 2) if ms else None,
            "threads_reset_on_exit": reset,
            "actuator_errors": getattr(self.act, "errors", {}),
            "jobs": [{"root_pid": j.root_pid, "process": j.process, "source": j.source, "ticks": j.ticks,
                      "profiles_used": j.profiles_used, "changes": j.changes,
                      "thread_seconds": {s: round(v, 1) for s, v in j.thread_seconds.items()}}
                     for j in self.jobs],
        }
