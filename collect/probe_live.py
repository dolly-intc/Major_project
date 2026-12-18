"""
Stage 4, Phase 0 probes -- run these on the TEST machine in week 1, before any
placement-service code is built against assumptions.

Plan: C:/Users/dollycha/.claude/plans/now-i-want-to-breezy-honey.md (Phase 0).
Each probe answers one question the Stage 4 design depends on. The verdicts go
into probe_live_report.json so the go/no-go decision (target 2026-12-08) is
made from evidence, not memory.

  0.1  etw       Can Windows' own counter tracing (ETW "PMC sources") give the
                 18 events the models need? `wpr -pmcsources` lists what the
                 kernel exposes. Expected risk: only instructions / cycles /
                 branches are exposed, not the top-down and memory-stall
                 events. PASS = every feature group covered; PARTIAL = only the
                 common counters (path 1 would need retrained models).
  0.2  vtune     Can VTune serve as a near-live source? Attach to a running job
                 for a short chunk with ONLY the 18 events (not the 223-event
                 uarch-exploration preset), then one aggregate report. Timed
                 end to end, on a P-pinned and an E-pinned job, and checks that
                 every needed event is non-zero on its core type.
                 PASS = chunk-to-report <= --vtune-max-latency (default 10 s).
  0.3+ headroom  Where does Windows put each evaluation job by default, and
  0.4            does the efficiency hint (EcoQoS, via SetThreadInformation +
                 ThreadPowerThrottling) actually move its threads to E-cores
                 and lower package power? Each job runs three times: default,
                 every thread EcoQoS, every thread explicitly high-QoS.
                 Placement is read from per-CPU busy time (only the job is
                 running, so busy CPUs ~ the job's CPUs).
  0.5  noise     Noise floor: one fixed-work job (zstd compressing silesia.tar)
                 N times under Windows default with SoC Watch. Run once with
                 Remote Desktop connected (--tag connected) and once
                 disconnected (--tag disconnected --start-delay 60, then
                 disconnect).
  0.6            Recorded unpinned traces for replay testing: no code here, the
                 existing harness already supports it -- see --help epilog.

Standard library only. Needs Administrator (SoC Watch, VTune, wpr).

Usage (from the collect/ folder or the repo root):
    python collect/probe_live.py                         # 0.1, 0.2, headroom
    python collect/probe_live.py --only etw
    python collect/probe_live.py --only headroom --jobs zstd:1 7zip:8
    python collect/probe_live.py --only noise --tag connected
    python collect/probe_live.py --only noise --tag disconnected --start-delay 60
"""

import argparse
import csv
import ctypes
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import core_topology  # noqa: E402
import energy  # noqa: E402
import vtune  # noqa: E402
from runner import _build_workload_command  # noqa: E402

COLLECT_DIR = Path(__file__).parent

# ---------------------------------------------------------------------------
# The 18 hardware events the frozen models need (analysis/features.py
# CORE_COUNTERS + REF_TSC for the busy-thread count in analysis/model_c.py).
# Grouped by the feature they feed, so a partial result says which features
# would be lost.
# ---------------------------------------------------------------------------
COMMON_EVENTS = {
    "ipc": ["INST_RETIRED.ANY", "CPU_CLK_UNHALTED.THREAD"],
    "branch_mispredict_rate": ["BR_INST_RETIRED.ALL_BRANCHES",
                               "BR_MISP_RETIRED.ALL_BRANCHES"],
    "busy_count": ["CPU_CLK_UNHALTED.REF_TSC"],
}
P_EVENTS = {
    "topdown": ["UOPS_RETIRED.SLOTS", "IDQ_BUBBLES.CORE",
                "TOPDOWN.BACKEND_BOUND_SLOTS", "TOPDOWN.BR_MISPREDICT_SLOTS"],
    "mem_stalls": ["MEMORY_STALLS.L2", "MEMORY_STALLS.L3", "MEMORY_STALLS.MEM"],
}
E_EVENTS = {
    "topdown": ["TOPDOWN_RETIRING.ALL_P", "TOPDOWN_FE_BOUND.ALL_P",
                "TOPDOWN_BE_BOUND.ALL_P", "TOPDOWN_BAD_SPECULATION.ALL_P"],
    "mem_stalls": ["MEM_BOUND_STALLS_LOAD.ALL", "MEM_BOUND_STALLS_LOAD.LLC_MISS"],
}


def _flat(groups):
    return [e for evs in groups.values() for e in evs]


ALL_EVENTS = _flat(COMMON_EVENTS) + _flat(P_EVENTS) + _flat(E_EVENTS)

# Windows PMC source names (as printed by `wpr -pmcsources`) that would stand
# in for each common event. Matching is case-insensitive on the source name.
ETW_COMMON_MATCH = {
    "INST_RETIRED.ANY": ["InstructionRetired"],
    "CPU_CLK_UNHALTED.THREAD": ["UnhaltedCoreCycles", "TotalCycles"],
    "CPU_CLK_UNHALTED.REF_TSC": ["UnhaltedReferenceCycles"],
    "BR_INST_RETIRED.ALL_BRANCHES": ["BranchInstructionRetired",
                                     "BranchInstructions"],
    "BR_MISP_RETIRED.ALL_BRANCHES": ["BranchMispredictsRetired",
                                     "BranchMispredictions"],
}
# Anything that looks like a top-down or memory-stall source. If none of these
# substrings appear, ETW cannot feed Model A's features as trained.
ETW_TOPDOWN_HINTS = ["topdown", "slots", "retiring", "frontend", "backend",
                     "badspec", "bubble"]
ETW_STALL_HINTS = ["stall", "membound", "memory"]

DEFAULT_HEADROOM_JOBS = ["7zip:1", "7zip:8", "x264:1", "zstd:1", "zstd:8",
                         "sqlite:4", "compute:1", "memory:1"]

# ---------------------------------------------------------------------------
# Windows API via ctypes
# ---------------------------------------------------------------------------
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
ntdll = ctypes.WinDLL("ntdll")

TH32CS_SNAPPROCESS = 0x2
TH32CS_SNAPTHREAD = 0x4
THREAD_SET_INFORMATION = 0x0020
THREAD_QUERY_LIMITED_INFORMATION = 0x0800
PROCESS_SET_INFORMATION = 0x0200
PROCESS_QUERY_INFORMATION = 0x0400
THREAD_POWER_THROTTLING_CURRENT_VERSION = 1
THREAD_POWER_THROTTLING_EXECUTION_SPEED = 0x1
THREAD_INFO_CLASS_POWER_THROTTLING = 3   # THREAD_INFORMATION_CLASS.ThreadPowerThrottling
SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION = 8
SM_REMOTESESSION = 0x1000
INVALID_HANDLE = ctypes.c_void_p(-1).value


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", wintypes.LONG), ("dwFlags", wintypes.DWORD),
                ("szExeFile", wintypes.WCHAR * 260)]


class THREADENTRY32(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                ("th32ThreadID", wintypes.DWORD),
                ("th32OwnerProcessID", wintypes.DWORD),
                ("tpBasePri", wintypes.LONG), ("tpDeltaPri", wintypes.LONG),
                ("dwFlags", wintypes.DWORD)]


class THREAD_POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                ("StateMask", wintypes.ULONG)]


class SPPI(ctypes.Structure):
    # SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION, times in 100 ns units.
    # KernelTime INCLUDES IdleTime.
    _fields_ = [("IdleTime", ctypes.c_longlong), ("KernelTime", ctypes.c_longlong),
                ("UserTime", ctypes.c_longlong), ("DpcTime", ctypes.c_longlong),
                ("InterruptTime", ctypes.c_longlong),
                ("InterruptCount", wintypes.ULONG)]


kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
kernel32.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]
kernel32.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]
kernel32.OpenThread.restype = wintypes.HANDLE
kernel32.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.SetThreadInformation.restype = wintypes.BOOL
kernel32.SetThreadInformation.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                          ctypes.c_void_p, wintypes.DWORD]
kernel32.SetProcessAffinityMask.restype = wintypes.BOOL
kernel32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]


def is_admin():
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except OSError:
        return False


def is_remote_session():
    """True while this session is a Remote Desktop session."""
    return bool(ctypes.windll.user32.GetSystemMetrics(SM_REMOTESESSION))


def _snapshot(flags):
    h = kernel32.CreateToolhelp32Snapshot(flags, 0)
    if h in (None, INVALID_HANDLE):
        raise ctypes.WinError(ctypes.get_last_error())
    return h


def descendant_pids(root_pid):
    """root_pid plus every process descended from it (feeder -> x264 etc.)."""
    h = _snapshot(TH32CS_SNAPPROCESS)
    parent = {}
    try:
        e = PROCESSENTRY32W()
        e.dwSize = ctypes.sizeof(e)
        ok = kernel32.Process32FirstW(h, ctypes.byref(e))
        while ok:
            parent[e.th32ProcessID] = e.th32ParentProcessID
            ok = kernel32.Process32NextW(h, ctypes.byref(e))
    finally:
        kernel32.CloseHandle(h)
    tree = {root_pid}
    grew = True
    while grew:
        grew = False
        for pid, ppid in parent.items():
            if ppid in tree and pid not in tree and pid != ppid:
                tree.add(pid)
                grew = True
    return tree


def threads_of(pids):
    h = _snapshot(TH32CS_SNAPTHREAD)
    out = []
    try:
        e = THREADENTRY32()
        e.dwSize = ctypes.sizeof(e)
        ok = kernel32.Thread32First(h, ctypes.byref(e))
        while ok:
            if e.th32OwnerProcessID in pids:
                out.append(e.th32ThreadID)
            ok = kernel32.Thread32Next(h, ctypes.byref(e))
    finally:
        kernel32.CloseHandle(h)
    return out


def set_thread_qos(tid, mode):
    """mode: 'eco' (efficiency hint on), 'high' (explicitly off), 'default'.

    Returns (ok, winerror). This is the actuation the service will use; it is
    a hint to the scheduler, not a hard affinity mask.
    """
    state = THREAD_POWER_THROTTLING_STATE()
    state.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION
    if mode == "eco":
        state.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED
        state.StateMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED
    elif mode == "high":
        state.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED
        state.StateMask = 0
    else:
        state.ControlMask = 0
        state.StateMask = 0
    h = kernel32.OpenThread(THREAD_SET_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION,
                            False, tid)
    if not h:
        return False, ctypes.get_last_error()
    try:
        ok = kernel32.SetThreadInformation(h, THREAD_INFO_CLASS_POWER_THROTTLING,
                                           ctypes.byref(state), ctypes.sizeof(state))
        return bool(ok), (0 if ok else ctypes.get_last_error())
    finally:
        kernel32.CloseHandle(h)


def pin_process(pid, cpus):
    """Probe-only: pin a job to a core set (as Stage 1 did). Never used by the
    service itself -- see PROJECT_CONTEXT.md section 5."""
    mask = 0
    for c in cpus:
        mask |= 1 << c
    h = kernel32.OpenProcess(PROCESS_SET_INFORMATION | PROCESS_QUERY_INFORMATION,
                             False, pid)
    if not h:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not kernel32.SetProcessAffinityMask(h, mask):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel32.CloseHandle(h)


def cpu_times():
    """Per-logical-CPU (busy_100ns, total_100ns) for processor group 0."""
    n = os.cpu_count() or 64
    buf = (SPPI * n)()
    ret = wintypes.ULONG(0)
    status = ntdll.NtQuerySystemInformation(SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION,
                                            ctypes.byref(buf), ctypes.sizeof(buf),
                                            ctypes.byref(ret))
    if status != 0:
        raise OSError(f"NtQuerySystemInformation status 0x{status & 0xFFFFFFFF:08X}")
    count = ret.value // ctypes.sizeof(SPPI)
    out = []
    for i in range(count):
        total = buf[i].KernelTime + buf[i].UserTime
        out.append((total - buf[i].IdleTime, total))
    return out


class BusySampler:
    """Accumulates busy CPU-seconds per logical CPU between start() and stop()."""

    def start(self):
        self._t0 = cpu_times()
        self._w0 = time.perf_counter()
        return self

    def stop(self, topology):
        t1 = cpu_times()
        wall = time.perf_counter() - self._w0
        busy = [(b1 - b0) / 1e7 for (b0, _), (b1, _) in zip(self._t0, t1)]
        p = sum(busy[c] for c in topology["p_cores"] if c < len(busy))
        e = sum(busy[c] for c in topology["e_cores"] if c < len(busy))
        return {"wall_sec": round(wall, 2), "p_busy_cpu_sec": round(p, 2),
                "e_busy_cpu_sec": round(e, 2),
                "p_share": round(p / (p + e), 3) if (p + e) > 0 else None}


class QosApplier(threading.Thread):
    """Re-scans the job's process tree and applies one QoS mode to every new
    thread, the way the service would for an allowlisted process."""

    def __init__(self, root_pid, mode, period=0.5):
        super().__init__(daemon=True)
        self.root_pid, self.mode, self.period = root_pid, mode, period
        self.seen, self.failed, self.errors = set(), 0, set()
        # Not "_stop": threading.Thread uses that name internally.
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            try:
                for tid in threads_of(descendant_pids(self.root_pid)):
                    if tid in self.seen:
                        continue
                    self.seen.add(tid)
                    ok, err = set_thread_qos(tid, self.mode)
                    if not ok:
                        self.failed += 1
                        self.errors.add(err)
            except OSError:
                pass
            self._halt.wait(self.period)

    def stop(self):
        self._halt.set()
        self.join(timeout=5)
        return {"threads_set": len(self.seen) - self.failed,
                "threads_failed": self.failed,
                "winerrors": sorted(self.errors)}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _hr(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def _job_cmd(spec, duration):
    """'zstd:8' -> argv, via the Stage 1 command builder."""
    name, _, tc = spec.partition(":")
    tc = int(tc or 1)
    cmd, expected, missing = _build_workload_command(name, tc, duration)
    if missing:
        raise FileNotFoundError(f"{spec}: missing {missing} (run workload_setup.py)")
    return name, tc, cmd, expected


def _tail(text, n=6):
    lines = [l for l in (text or "").splitlines() if l.strip()]
    return lines[-n:]


# ---------------------------------------------------------------------------
# 0.1 ETW PMC sources
# ---------------------------------------------------------------------------
def probe_etw(scratch):
    out = {"verdict": "FAIL", "notes": []}
    wpr = shutil.which("wpr") or r"C:\Windows\System32\wpr.exe"
    if not os.path.exists(wpr):
        out["notes"].append("wpr.exe not found")
        return out
    p = subprocess.run([wpr, "-pmcsources"], capture_output=True, text=True,
                       timeout=60)
    out["returncode"] = p.returncode
    out["raw"] = p.stdout.splitlines()[:200]
    if p.returncode != 0:
        out["notes"].append("wpr -pmcsources failed: " + " | ".join(_tail(p.stderr)))
        return out

    # Lines look like "  26 InstructionRetired  ...". Keep the name token.
    names = []
    for line in p.stdout.splitlines():
        m = re.match(r"\s*(\d+)\s+(\S+)", line)
        if m:
            names.append(m.group(2))
    out["sources"] = names
    low = {n.lower(): n for n in names}

    common = {}
    for ev, candidates in ETW_COMMON_MATCH.items():
        hit = next((low[c.lower()] for c in candidates if c.lower() in low), None)
        common[ev] = hit
    out["common_event_matches"] = common
    topdown = [n for n in names if any(h in n.lower() for h in ETW_TOPDOWN_HINTS)]
    stalls = [n for n in names if any(h in n.lower() for h in ETW_STALL_HINTS)]
    out["topdown_like_sources"] = topdown
    out["stall_like_sources"] = stalls

    have_common = all(common.values())
    if have_common and topdown and stalls:
        out["verdict"] = "PASS?"
        out["notes"].append("Top-down/stall-like sources exist; check by hand that "
                            "they are the same events on BOTH core types.")
    elif have_common:
        out["verdict"] = "PARTIAL"
        out["notes"].append("Only common counters exposed: ETW can feed ipc, branch "
                            "mispredict rate and the busy count, but not the top-down "
                            "or memory-stall features. Path 1 would need models "
                            "retrained on fewer features (a re-scope decision).")
    else:
        missing = [ev for ev, hit in common.items() if not hit]
        out["notes"].append(f"Common events not exposed: {missing}")

    # Smoke test: can a trace with counters on context switches start and stop?
    usable = [h for h in common.values() if h][:4]
    if usable:
        out["trace_test"] = _etw_trace_test(wpr, usable, scratch)
    return out


def _etw_trace_test(wpr, sources, scratch):
    status = subprocess.run([wpr, "-status"], capture_output=True, text=True)
    if "not recording" not in (status.stdout + status.stderr).lower():
        return {"skipped": "another WPR/ETW recording seems active",
                "status": _tail(status.stdout)}
    counters = "\n".join(f'          <Counter Value="{s}"/>' for s in sources)
    profile = f"""<?xml version="1.0" encoding="utf-8"?>
<WindowsPerformanceRecorder Version="1.0">
  <Profiles>
    <SystemCollector Id="SC" Name="NT Kernel Logger">
      <BufferSize Value="1024"/>
      <Buffers Value="128"/>
    </SystemCollector>
    <SystemProvider Id="SP">
      <Keywords>
        <Keyword Value="ProcessThread"/>
        <Keyword Value="CSwitch"/>
      </Keywords>
    </SystemProvider>
    <HardwareCounter Id="HC">
      <Counters>
{counters}
      </Counters>
      <Events>
        <Event Value="CSwitch"/>
      </Events>
    </HardwareCounter>
    <Profile Id="ProbePmc.Verbose.File" Name="ProbePmc" Description="stage4 probe"
             LoggingMode="File" DetailLevel="Verbose">
      <Collectors>
        <SystemCollectorId Value="SC">
          <SystemProviderId Value="SP"/>
          <HardwareCounterId Value="HC"/>
        </SystemCollectorId>
      </Collectors>
    </Profile>
  </Profiles>
</WindowsPerformanceRecorder>
"""
    wprp = Path(scratch) / "probe_pmc.wprp"
    etl = Path(scratch) / "probe_pmc.etl"
    wprp.write_text(profile, encoding="utf-8")
    res = {"sources": sources}
    s = subprocess.run([wpr, "-start", f"{wprp}!ProbePmc", "-filemode"],
                       capture_output=True, text=True, timeout=60)
    res["start_rc"] = s.returncode
    res["start_msg"] = _tail(s.stdout + s.stderr)
    if s.returncode != 0:
        return res
    try:
        name, tc, cmd, _ = _job_cmd("compute:1", 3)
        subprocess.run(cmd, cwd=str(COLLECT_DIR), timeout=60,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        st = subprocess.run([wpr, "-stop", str(etl)], capture_output=True,
                            text=True, timeout=300)
    res["stop_rc"] = st.returncode
    res["stop_msg"] = _tail(st.stdout + st.stderr)
    res["etl_mb"] = round(etl.stat().st_size / 1e6, 1) if etl.exists() else 0
    res["note"] = ("Start/stop only. Decoding per-thread counter values from the "
                   "ETL (ETW consumer API) is Phase 2 work, and is only worth "
                   "doing if the source list above covers the features.")
    return res


# ---------------------------------------------------------------------------
# 0.2 VTune short-chunk attach
# ---------------------------------------------------------------------------
def _read_event_sums(csv_path):
    """Sum each 'Hardware Event Count:<EVENT>' column over all rows."""
    sums = {}
    with open(csv_path, newline="", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for col, val in row.items():
                if not col or vtune.COUNTER_PREFIX not in col:
                    continue
                ev = col.split(vtune.COUNTER_PREFIX, 1)[1].strip()
                try:
                    sums[ev] = sums.get(ev, 0.0) + float(val or 0)
                except ValueError:
                    pass
    return sums


def probe_vtune(scratch, topology, chunks=(2, 4), max_latency=10.0,
                job="mixed:1"):
    out = {"verdict": "FAIL", "runs": [], "notes": []}
    if not os.path.exists(vtune.VTUNE_PATH):
        out["notes"].append(f"VTune not found at {vtune.VTUNE_PATH}")
        return out
    event_config = ",".join(ALL_EVENTS)
    latencies = []
    for core_type in ("p", "e"):
        cpus = topology["p_cores"] if core_type == "p" else topology["e_cores"]
        needed = _flat(COMMON_EVENTS) + _flat(P_EVENTS if core_type == "p" else E_EVENTS)
        for chunk in chunks:
            name, tc, cmd, _ = _job_cmd(job, chunk + 40)
            proc = subprocess.Popen(cmd, cwd=str(COLLECT_DIR),
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL)
            entry = {"core_type": core_type, "chunk_sec": chunk, "job": job}
            try:
                pin_process(proc.pid, cpus[:1])
                time.sleep(2.0)  # let the job warm up
                rdir = Path(scratch) / f"vt_{core_type}_{chunk}"
                shutil.rmtree(rdir, ignore_errors=True)
                ccmd = [vtune.VTUNE_PATH, "-collect-with", "runsa",
                        "-knob", f"event-config={event_config}",
                        "-target-pid", str(proc.pid),
                        "-duration", str(chunk), "-r", str(rdir)]
                others = topology["e_cores"] if core_type == "p" else topology["p_cores"]
                sampler = BusySampler().start()
                t0 = time.perf_counter()
                c = subprocess.run(ccmd, capture_output=True, text=True, timeout=600)
                t1 = time.perf_counter()
                csv_out = Path(scratch) / f"vt_{core_type}_{chunk}.csv"
                r = subprocess.run([vtune.VTUNE_PATH, "-report", "hw-events",
                                    "-r", str(rdir), "-group-by", "thread",
                                    "-format=csv", "-csv-delimiter=comma",
                                    "-report-output", str(csv_out)],
                                   capture_output=True, text=True, timeout=600)
                t2 = time.perf_counter()
                busy = sampler.stop(topology)
                entry.update({
                    "collect_rc": c.returncode, "report_rc": r.returncode,
                    "collect_wall_sec": round(t1 - t0, 2),
                    "report_wall_sec": round(t2 - t1, 2),
                    "chunk_to_report_sec": round(t2 - t0, 2),
                    "decision_latency_sec": round(t2 - t0 - chunk, 2),
                    "busy_during_chunk": busy,
                    "overhead_note": ("busy CPU-sec on the core type the job is NOT "
                                      "pinned to ~ VTune + background cost: "
                                      f"{busy['e_busy_cpu_sec' if core_type == 'p' else 'p_busy_cpu_sec']}"),
                    "collect_msg": _tail(c.stdout + c.stderr, 8),
                })
                if r.returncode == 0 and csv_out.exists():
                    sums = _read_event_sums(csv_out)
                    entry["missing_events"] = [e for e in needed if e not in sums]
                    entry["zero_events"] = [e for e in needed
                                            if e in sums and sums[e] == 0]
                if c.returncode == 0 and r.returncode == 0:
                    latencies.append(entry["decision_latency_sec"])
            except Exception as exc:  # keep going: a probe report beats a crash
                entry["error"] = repr(exc)
            finally:
                proc.kill()
                proc.wait(timeout=30)
            out["runs"].append(entry)
            print(f"  {core_type}-core chunk {chunk}s: "
                  f"latency {entry.get('decision_latency_sec')}s, "
                  f"missing {entry.get('missing_events')}, zero {entry.get('zero_events')}")

    complete = [r for r in out["runs"]
                if r.get("collect_rc") == 0 and not r.get("missing_events")]
    if latencies and len(complete) == len(out["runs"]):
        out["best_latency_sec"] = min(latencies)
        out["verdict"] = "PASS" if min(latencies) <= max_latency else "SLOW"
    elif complete:
        out["verdict"] = "PARTIAL"
    out["notes"].append(f"PASS needs every run to report all needed events and a "
                        f"decision latency <= {max_latency}s. 'zero_events' on a "
                        f"rare-event counter (e.g. DRAM stalls) can be genuine.")
    return out


# ---------------------------------------------------------------------------
# 0.3 + 0.4 headroom and actuation
# ---------------------------------------------------------------------------
def _run_job_measured(spec, duration, topology, mode, scratch, tag):
    name, tc, cmd, expected = _job_cmd(spec, duration)
    window = int(max(duration, expected) * (2.5 if name == "7zip" else 1.2)) + 10
    edir = Path(scratch) / f"energy_{tag}"
    shutil.rmtree(edir, ignore_errors=True)
    entry = {"job": spec, "mode": mode, "socwatch_window_sec": window}
    soc = energy.collect_background(window, str(edir))
    time.sleep(1.0)
    sampler = BusySampler().start()
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=str(COLLECT_DIR), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace")
    applier = None
    if mode != "default":
        applier = QosApplier(proc.pid, mode)
        applier.start()
    try:
        stdout, _ = proc.communicate(timeout=window - 2)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, _ = proc.communicate()
        entry["killed_at_window_end"] = True
    entry["job_wall_sec"] = round(time.perf_counter() - t0, 2)
    entry["placement"] = sampler.stop(topology)
    if applier:
        entry["qos"] = applier.stop()
    entry["job_output_tail"] = _tail(stdout, 4)
    soc.wait(timeout=window + 120)
    try:
        e = energy.parse_output_dir(str(edir))
        entry["avg_power_w"] = round(e.get("avg_power_mw", 0) / 1000, 2)
        entry["window_energy_j"] = round(e.get("total_energy_mj", 0) / 1000, 1)
    except Exception as exc:
        entry["energy_error"] = repr(exc)
    return entry


def probe_headroom(scratch, topology, jobs, duration=20):
    out = {"runs": [], "summary": [], "notes": [
        "placement.p_share = share of busy CPU time on P-cores while the job ran "
        "(includes background noise; the machine should otherwise be idle).",
        "7zip is fixed-work: compare job_wall_sec and window energy. The others "
        "are fixed-duration: compare avg_power_w and the throughput line in "
        "job_output_tail.",
        "Headroom exists if, under 'default', E-preferring jobs (7zip, compute, "
        "x264:1, zstd:1) run mostly on P-cores AND 'eco' lowers power/energy.",
    ]}
    for spec in jobs:
        rows = {}
        for mode in ("default", "eco", "high"):
            tag = f"{spec.replace(':', '_t')}_{mode}"
            print(f"  {spec} [{mode}] ...", flush=True)
            try:
                r = _run_job_measured(spec, duration, topology, mode, scratch, tag)
            except Exception as exc:
                r = {"job": spec, "mode": mode, "error": repr(exc)}
            out["runs"].append(r)
            rows[mode] = r
            print(f"    P-share {r.get('placement', {}).get('p_share')}, "
                  f"power {r.get('avg_power_w')} W, wall {r.get('job_wall_sec')} s")
        d, e = rows.get("default", {}), rows.get("eco", {})
        out["summary"].append({
            "job": spec,
            "p_share_default": d.get("placement", {}).get("p_share"),
            "p_share_eco": e.get("placement", {}).get("p_share"),
            "p_share_high": rows.get("high", {}).get("placement", {}).get("p_share"),
            "power_ratio_eco_vs_default": (round(e["avg_power_w"] / d["avg_power_w"], 3)
                                           if d.get("avg_power_w") and e.get("avg_power_w")
                                           else None),
        })
    return out


# ---------------------------------------------------------------------------
# 0.5 noise floor
# ---------------------------------------------------------------------------
def probe_noise(scratch, topology, reps=15, level=6, passes=3, tag="untagged"):
    exe = COLLECT_DIR / "workloads_bin" / "zstd.exe"
    data = COLLECT_DIR / "workloads_data" / "silesia.tar"
    out = {"tag": tag, "remote_session": is_remote_session(), "reps": [],
           "job": f"zstd -T1 -{level} silesia.tar x{passes} (fixed work)"}
    if not exe.exists() or not data.exists():
        out["error"] = "zstd.exe or silesia.tar missing (run workload_setup.py)"
        return out

    def job():
        for _ in range(passes):
            subprocess.run([str(exe), "-T1", f"-{level}", "-q", "-c", str(data)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           check=True)

    t0 = time.perf_counter()
    job()  # calibration + warm file cache
    calib = time.perf_counter() - t0
    window = int(math.ceil(calib * 1.3)) + 5
    out["calibration_sec"] = round(calib, 2)
    out["socwatch_window_sec"] = window
    for i in range(reps):
        edir = Path(scratch) / f"noise_{tag}_{i:02d}"
        soc = energy.collect_background(window, str(edir))
        time.sleep(1.0)
        t0 = time.perf_counter()
        job()
        wall = time.perf_counter() - t0
        soc.wait(timeout=window + 120)
        row = {"rep": i, "job_wall_sec": round(wall, 3)}
        try:
            e = energy.parse_output_dir(str(edir))
            row["window_energy_j"] = round(e.get("total_energy_mj", 0) / 1000, 2)
        except Exception as exc:
            row["energy_error"] = repr(exc)
        out["reps"].append(row)
        print(f"  rep {i}: {row}")
        time.sleep(3.0)

    for key in ("job_wall_sec", "window_energy_j"):
        vals = [r[key] for r in out["reps"] if r.get(key)]
        if len(vals) >= 3:
            m = statistics.mean(vals)
            out[f"{key}_mean"] = round(m, 3)
            out[f"{key}_cv_pct"] = round(100 * statistics.stdev(vals) / m, 2)
    out["notes"] = ["The smallest credible effect is ~2x the CV. Repeat with "
                    "--tag disconnected and compare."]
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Probe 0.6 (recorded unpinned traces for replay) uses the Stage 1 "
               "harness unchanged, e.g.:\n  python collect/runner.py -w zstd x264 "
               "7zip sqlite -c default --thread-counts 1 8 -r 2 --subdir "
               "stage4_default_traces")
    ap.add_argument("--only", nargs="+",
                    choices=["etw", "vtune", "headroom", "noise"],
                    default=["etw", "vtune", "headroom"])
    ap.add_argument("--jobs", nargs="+", default=DEFAULT_HEADROOM_JOBS,
                    help="headroom jobs as workload:threads")
    ap.add_argument("--duration", type=int, default=20,
                    help="headroom job duration for fixed-duration workloads")
    ap.add_argument("--vtune-max-latency", type=float, default=10.0)
    ap.add_argument("--noise-reps", type=int, default=15)
    ap.add_argument("--tag", default="untagged", help="noise: connected/disconnected")
    ap.add_argument("--start-delay", type=int, default=0,
                    help="seconds to wait first (time to disconnect RDP)")
    ap.add_argument("--report", default=str(COLLECT_DIR / "probe_live_report.json"))
    ap.add_argument("--keep-scratch", action="store_true")
    args = ap.parse_args()

    if not is_admin():
        print("WARNING: not running as Administrator; SoC Watch, VTune and wpr "
              "will likely fail.")
    if args.start_delay:
        print(f"Waiting {args.start_delay}s (disconnect Remote Desktop now if "
              f"this is the disconnected run)...")
        time.sleep(args.start_delay)

    topology = core_topology.get_topology()
    report_path = Path(args.report)
    report = {}
    if report_path.exists():  # accumulate across separate invocations
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except ValueError:
            report = {}
    report.setdefault("meta", {}).update({
        "last_run": datetime.now().isoformat(timespec="seconds"),
        "p_cores": topology["p_cores"], "e_cores": topology["e_cores"],
        "admin": is_admin(), "remote_session": is_remote_session(),
    })

    scratch = tempfile.mkdtemp(prefix="probe_live_")
    try:
        if "etw" in args.only:
            _hr("0.1 ETW performance-counter sources")
            report["etw"] = probe_etw(scratch)
            print(f"  verdict: {report['etw']['verdict']}")
            for n in report["etw"].get("notes", []):
                print("  - " + n)
        if "vtune" in args.only:
            _hr("0.2 VTune short-chunk attach (18 events)")
            report["vtune"] = probe_vtune(scratch, topology,
                                          max_latency=args.vtune_max_latency)
            print(f"  verdict: {report['vtune']['verdict']}")
        if "headroom" in args.only:
            _hr("0.3 + 0.4 Windows default placement and EcoQoS actuation")
            report["headroom"] = probe_headroom(scratch, topology, args.jobs,
                                                args.duration)
            for s in report["headroom"]["summary"]:
                print(f"  {s}")
        if "noise" in args.only:
            _hr(f"0.5 Noise floor ({args.tag})")
            report.setdefault("noise", {})[args.tag] = probe_noise(
                scratch, topology, reps=args.noise_reps, tag=args.tag)
    finally:
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nReport written to {report_path}")
        if args.keep_scratch:
            print(f"Scratch kept at {scratch}")
        else:
            shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
