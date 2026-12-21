"""
Latency probe for the Stage 4 evaluation. Standard library only.

What it measures: how responsive the machine stays for a small foreground task while background
jobs run. Every 10 ms the probe wakes up, does a small fixed piece of work and records:
  lateness   how long after its scheduled wake-up time it actually ran (a sign of the scheduler
             being slow to give it a core);
  work time  how long the fixed piece of work took (longer on a slower or busier core).
The probe is a numerical stand-in for "the user's foreground app". It is used instead of frame
times because the test machine is reached over Remote Desktop, where on-screen timing measures the
network (PROJECT_CONTEXT.md §5). The placement service never touches the probe: it is not in the
plan.

Timer: a high-resolution waitable timer (CreateWaitableTimerExW with
CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, Windows 10 1803+). Plain time.sleep on Python 3.10 (the
test machine) wakes only in ~15.6 ms steps. Fallback: timeBeginPeriod(1) + time.sleep.
Deadlines are absolute (start + k x period), so lateness does not accumulate. If the probe falls
more than one period behind, it skips to the next future deadline and counts the missed ones.

Stops after --duration seconds, or as soon as --stop-file exists (the evaluation runner creates
it when the background jobs finish, so the probe covers exactly the jobs' run time).

Usage:
  python collect/probe.py --duration 10                        # quick look
  python collect/probe.py --stop-file stop.flag --out probe.json --duration 600
"""

import argparse
import ctypes
import json
import os
import time
from ctypes import wintypes

PERIOD_SEC = 0.010
WORK_ITERS = 20000          # ~0.5-1 ms of arithmetic on one core; fixed, never calibrated at run time

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.CreateWaitableTimerExW.restype = wintypes.HANDLE
kernel32.CreateWaitableTimerExW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
kernel32.SetWaitableTimer.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_longlong), wintypes.LONG,
                                      ctypes.c_void_p, ctypes.c_void_p, wintypes.BOOL]
kernel32.SetWaitableTimer.restype = wintypes.BOOL
kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
CREATE_WAITABLE_TIMER_HIGH_RESOLUTION = 0x2
TIMER_ALL_ACCESS = 0x1F0003
INFINITE = 0xFFFFFFFF


class Sleeper:
    def __init__(self):
        self.h = kernel32.CreateWaitableTimerExW(None, None, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                                 TIMER_ALL_ACCESS)
        self.kind = "high_resolution_timer"
        if not self.h:
            self.kind = "timeBeginPeriod(1)+sleep"
            ctypes.WinDLL("winmm").timeBeginPeriod(1)

    def sleep(self, sec: float):
        if sec <= 0:
            return
        if self.h:
            due = ctypes.c_longlong(-int(sec * 1e7))        # relative, in 100 ns units
            kernel32.SetWaitableTimer(self.h, ctypes.byref(due), 0, None, None, False)
            kernel32.WaitForSingleObject(self.h, INFINITE)
        else:
            time.sleep(sec)

    def close(self):
        if self.h:
            kernel32.CloseHandle(self.h)
        else:
            ctypes.WinDLL("winmm").timeEndPeriod(1)


def work(n: int) -> int:
    x = 0
    for i in range(n):
        x = (x * 31 + i) & 0xFFFFFFFF
    return x


def pct(sorted_vals, p):
    if not sorted_vals:
        return None
    k = min(len(sorted_vals) - 1, max(0, int(round(p / 100 * (len(sorted_vals) - 1)))))
    return sorted_vals[k]


def stats_ms(vals):
    s = sorted(v * 1000 for v in vals)
    if not s:
        return {}
    return {"mean": round(sum(s) / len(s), 4), "p50": round(pct(s, 50), 4), "p90": round(pct(s, 90), 4),
            "p99": round(pct(s, 99), 4), "p99_9": round(pct(s, 99.9), 4), "max": round(s[-1], 4)}


def run(duration: float, stop_file: str = None, period: float = PERIOD_SEC, work_iters: int = WORK_ITERS,
        raw_path: str = None) -> dict:
    sl = Sleeper()
    late, wt, missed = [], [], 0
    start = time.perf_counter()
    k = 1
    try:
        while True:
            deadline = start + k * period
            now = time.perf_counter()
            if deadline - now > 0:
                sl.sleep(deadline - now)
            woke = time.perf_counter()
            late.append(max(0.0, woke - deadline))
            t0 = time.perf_counter()
            work(work_iters)
            wt.append(time.perf_counter() - t0)
            now = time.perf_counter()
            if now - start >= duration or (stop_file and k % 10 == 0 and os.path.exists(stop_file)):
                break
            nk = int((now - start) / period) + 1
            missed += max(0, nk - (k + 1))
            k = max(k + 1, nk)
    finally:
        sl.close()
    elapsed = time.perf_counter() - start
    if raw_path:
        with open(raw_path, "w", encoding="utf-8") as f:
            f.write("lateness_ms,work_ms\n")
            for a, b in zip(late, wt):
                f.write(f"{a * 1000:.4f},{b * 1000:.4f}\n")
    return {"timer": sl.kind, "period_ms": period * 1000, "work_iters": work_iters,
            "elapsed_sec": round(elapsed, 3), "wakeups": len(late), "missed_deadlines": missed,
            "lateness_ms": stats_ms(late), "work_ms": stats_ms(wt)}


def main():
    ap = argparse.ArgumentParser(description="10 ms foreground latency probe")
    ap.add_argument("--duration", type=float, default=10.0, help="maximum seconds (default 10)")
    ap.add_argument("--stop-file", help="stop as soon as this file exists")
    ap.add_argument("--period-ms", type=float, default=PERIOD_SEC * 1000)
    ap.add_argument("--work-iters", type=int, default=WORK_ITERS)
    ap.add_argument("--out", help="write the summary JSON here")
    ap.add_argument("--raw", help="write every wake-up (lateness, work time) to this CSV")
    args = ap.parse_args()
    res = run(args.duration, args.stop_file, args.period_ms / 1000, args.work_iters, args.raw)
    text = json.dumps(res, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
