"""
Stage 4 evaluation runner: energy and time of fixed-work job mixes under different placement setups.
Standard library only. Runs on the TEST machine as Administrator (SoC Watch).

The question it answers: does the placement service save energy on background batch work compared
with the Windows default scheduler, how much slower does the batch get, does the foreground stay
responsive, and does it beat the naive "mark every background thread efficient" rule?
Targets: PROJECT_CONTEXT.md §9 (energy-first: 10-15% less energy; the batch's total completion time
within 5%; per-job slowdown and energy x time reported; p99 probe latency; service overhead < 2%).

Setups ("arms"), one per run:
  default      Windows default scheduler, nothing else running. NOTE (stage4_eval_v1, 2026-12-20): with
               Remote Desktop disconnected nothing is in the foreground and Windows' own power
               throttling treats every job as background work, so this baseline is already throttled.
  unthrottled  every thread of every job explicitly at full speed (override high): a stand-in for jobs
               launched from an active window, which Windows does not throttle (the pilot's connected
               default). Added 2026-12-20.
  observe      the applier runs in dry-run mode (decides, changes nothing): the service's own cost.
  act          the applier applies the plan with EcoQoS (the service as designed).
  act_cpusets  the applier applies the plan with CPU sets (E-core preference without the EcoQoS
               clock cap).
  act_fg       the plan in the foreground-launched context: plan "none" kept at full speed, and every
               thread starts at full speed (applier --none-as high). Compare with unthrottled. Added 2026-12-20.
  naive        the applier marks EVERY thread of every job efficient (override eco), no models.
  pin_p        reference only: every job pinned to the P-cores with a hard affinity mask (used
               deliberately here, as in Stage 1; never by the service).
  idle         no jobs: package power of the idle machine, used to subtract the idle tail.

Mixes (jobs started together; every job does a FIXED amount of work, so "faster" and "less energy"
can be compared): see MIXES. Job sizes are in JOBS; check them with `calibrate` first.

Energy: SoC Watch measures package energy over a fixed window W per mix (one number per run;
SoC Watch -m has no time series). W is the same for every arm of a mix, so
  E_total = energy of the whole window (includes the idle tail after the batch finishes);
  E_active = E_total - P_idle x (W - makespan), with P_idle from the "idle" arm.
A run whose batch did not finish within W - 1 s is flagged energy_truncated and left out.

Rules learned in the week-1 probe (PROJECT_CONTEXT.md §6): run with Remote Desktop DISCONNECTED
(connected adds ~9% energy and 8% variation; use --start-delay to disconnect), interleave the
arms (seeded random order per repetition), >= 5 repetitions, cool down between runs.

Commands (from the collect/ folder or the repo root):
  python collect/eval_runner.py calibrate --mixes mixed_batch_probe
  python collect/eval_runner.py run --mixes mixed_batch_probe --arms idle default act naive observe \\
         --reps 5 --plan ../service/plan_eval.json --subdir stage4_eval_v1 --start-delay 60
  python collect/eval_runner.py summarize --subdir stage4_eval_v1
"""

import argparse
import ctypes
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import energy  # noqa: E402
from fingerprint import fingerprint_id, get_fingerprint, save_fingerprint  # noqa: E402

COLLECT_DIR = Path(__file__).resolve().parent
DEFAULT_SERVICE_DIR = COLLECT_DIR.parent / "service"
DEFAULT_OUT = COLLECT_DIR.parent / "data" / "eval"
CALIBRATION = "calibration.json"
WINDOW_FACTOR = 1.6          # W = 1.6 x the default makespan + 5 s (EcoQoS jobs ran up to 26% slower)
COOLDOWN_SEC = 20

# Fixed-work jobs. "process" is the plan's process name (the workload name used in training).
# Sizes aim at ~20 s per job on the test machine; check with `calibrate` and adjust.
# Sizes fixed 2026-12-18 from the test-machine calibration (BEFORE any measured run): alone, 7-Zip 20.0 s,
# zstd 1t 19.4 s, sqlite 18.3 s, x264 11.6 s (720 frames is the whole sample; cannot be longer),
# zstd 8t 12.8 s at 60 passes -> raised to 94 passes (~20 s) so the jobs have similar lengths.
ZSTD_PASSES = {1: 15, 8: 94}          # passes over silesia.tar at level 6
SQLITE_QUERIES = 2000
SEVENZIP_ROUNDS = 1                   # `7z b <rounds>`: one fixed amount of work per round (= plain `7z b`,
                                      # ~20 s at 1 thread on the test machine, week-1 probe; ~30 s on the dev laptop)
X264_FRAMES = 720                     # sample.y4m has 720 frames
IO_SECONDS = 18                       # io:1 (Stage 5 dashboard only, never in a measured campaign)


def make_jobs(scale: float = 1.0) -> dict:
    """Fixed-work job commands. scale < 1 shrinks every job proportionally (dev-machine smoke tests)."""
    n = lambda x: max(1, int(round(x * scale)))
    zstd = lambda t: ["workloads_bin/zstd.exe", f"-T{t}", "-6", "-q", "-c"] + ["workloads_data/silesia.tar"] * n(ZSTD_PASSES[t])
    x264 = lambda t: ["workloads_bin/x264.exe", "--threads", str(t), "--preset", "veryslow", "--frames",
                      str(n(X264_FRAMES)), "--quiet", "-o", "NUL", "workloads_data/sample.y4m"]
    return {
        # scale < 1: 7-Zip cannot do a fraction of a round, so smoke tests cap the dictionary at 2^20
        # (fewer, smaller test lines). Never used in a measured campaign (scale is recorded).
        "7zip:1": {"process": "7zip", "argv": ["workloads_bin/7z.exe", "b", str(SEVENZIP_ROUNDS), "-mmt1"]
                   + (["-md20"] if scale < 1 else [])},
        "zstd:1": {"process": "zstd", "argv": zstd(1)},
        "zstd:8": {"process": "zstd", "argv": zstd(8)},
        "x264:1": {"process": "x264", "argv": x264(1)},
        "x264:8": {"process": "x264", "argv": x264(8)},
        "sqlite:1": {"process": "sqlite", "argv": [sys.executable, "workloads_sqlite.py", "--threads", "1",
                                                   "--queries", str(n(SQLITE_QUERIES)), "--duration", "3600",
                                                   "--db", "workloads_data/test.sqlite", "--quiet"]},
        # Mostly waiting: the Stage 1 "io" micro-benchmark (a short compute burst, then a 10 ms wait, repeated).
        # FIXED DURATION, not fixed work, as in Stage 1: windowless background processes get coarser,
        # coalesced timers from Windows (dev laptop: 44 ms per wait instead of 11 ms), so a fixed-work
        # version would finish at very different times per policy for reasons that have nothing to do
        # with the core. It ends after IO_SECONDS under every policy and never sets the batch time.
        # Stage 5 dashboard only.
        "io:1": {"process": "io", "argv": [sys.executable, "workloads.py", "io", "--duration", str(n(IO_SECONDS)),
                                           "--quiet"]},
    }


JOBS = make_jobs()
# Plan actions for these (service_logs/plan_eval.json, 2026-12-18): 7zip:1 eco, zstd:1 eco,
# zstd:8 high, x264:1/8 none, sqlite:1 none (Windows keeps it on P; naive eco wastes energy on it).
MIXES = {
    "e_favourable": {"jobs": ["7zip:1", "zstd:1", "x264:1"], "probe": False},
    "mixed_batch": {"jobs": ["7zip:1", "zstd:1", "x264:1", "zstd:8", "sqlite:1"], "probe": False},
    "mixed_batch_probe": {"jobs": ["7zip:1", "zstd:1", "x264:1", "zstd:8", "sqlite:1"], "probe": True},
}
ARMS = ["default", "unthrottled", "observe", "act", "act_fg", "act_cpusets", "naive", "pin_p", "idle"]
APPLIER_ARMS = {"observe", "act", "act_fg", "act_cpusets", "naive", "unthrottled"}

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.OpenProcess.restype = ctypes.c_void_p
kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
kernel32.CloseHandle.argtypes = [ctypes.c_void_p]


def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except OSError:
        return False


def pin_process(pid: int, cpus: list):
    mask = 0
    for c in cpus:
        mask |= 1 << c
    h = kernel32.OpenProcess(0x0200 | 0x0400, False, pid)
    if not h:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not kernel32.SetProcessAffinityMask(h, mask):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel32.CloseHandle(h)


class SPPI(ctypes.Structure):
    # SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION; times in 100 ns, KernelTime includes IdleTime
    _fields_ = [("IdleTime", ctypes.c_longlong), ("KernelTime", ctypes.c_longlong), ("UserTime", ctypes.c_longlong),
                ("DpcTime", ctypes.c_longlong), ("InterruptTime", ctypes.c_longlong), ("InterruptCount", ctypes.c_ulong)]


def cpu_busy():
    """Busy time (100 ns units) per logical CPU of processor group 0."""
    n = os.cpu_count() or 64
    buf = (SPPI * n)()
    ret = ctypes.c_ulong(0)
    if ctypes.WinDLL("ntdll").NtQuerySystemInformation(8, ctypes.byref(buf), ctypes.sizeof(buf), ctypes.byref(ret)):
        return None
    return [buf[i].KernelTime + buf[i].UserTime - buf[i].IdleTime for i in range(ret.value // ctypes.sizeof(SPPI))]


def busy_split(b0, b1, topology) -> dict:
    """Busy CPU-seconds on P- and E-cores between two cpu_busy() readings (whole machine, so it
    includes background activity; the machine is otherwise idle). Shows where the jobs ran."""
    if not b0 or not b1 or not topology:
        return None
    d = [(y - x) / 1e7 for x, y in zip(b0, b1)]
    p = sum(d[c] for c in topology["p_cores"] if c < len(d))
    e = sum(d[c] for c in topology["e_cores"] if c < len(d))
    return {"p_busy_cpu_sec": round(p, 2), "e_busy_cpu_sec": round(e, 2),
            "p_share": round(p / (p + e), 3) if p + e > 0 else None}


class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]


# Windows power-mode "overlays" (Settings > Power > Power mode); all-zero = Balanced.
POWER_MODES = {"00000000-0000-0000-0000-000000000000": "balanced",
               "961cc777-2547-4f9d-8174-7d86181b8a7a": "best_power_efficiency",
               "3af9b8d9-7c97-431d-ad78-34a8bfea439f": "better_performance",
               "ded574b5-45a0-4f42-8737-46345c09c238": "best_performance"}


def power_status() -> dict:
    """Power source, battery level, battery saver and Windows power mode (added 2026-12-20 for the
    battery campaign, so the data itself shows what each run ran on)."""
    out = {}
    s = SYSTEM_POWER_STATUS()
    if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        out["ac_online"] = {0: False, 1: True}.get(s.ACLineStatus)          # None = unknown
        out["has_battery"] = not (s.BatteryFlag & 128) and s.BatteryFlag != 255
        out["battery_percent"] = None if s.BatteryLifePercent == 255 else s.BatteryLifePercent
        out["battery_saver"] = bool(s.SystemStatusFlag & 1)
    try:
        g = (ctypes.c_ubyte * 16)()
        if ctypes.WinDLL("powrprof").PowerGetEffectiveOverlayScheme(ctypes.byref(g)) == 0:
            b = bytes(g)
            guid = (f"{int.from_bytes(b[0:4], 'little'):08x}-{int.from_bytes(b[4:6], 'little'):04x}-"
                    f"{int.from_bytes(b[6:8], 'little'):04x}-{b[8:10].hex()}-{b[10:16].hex()}")
            out["power_mode"] = POWER_MODES.get(guid, guid)
    except (OSError, AttributeError):
        out["power_mode"] = None
    return out


def get_topology_or_none():
    try:
        import core_topology
        return core_topology.get_topology()
    except Exception:            # not a hybrid machine (dev laptop)
        return None


def check_inputs(jobs):
    missing = []
    for j in jobs:
        for a in JOBS[j]["argv"]:
            if a.startswith(("workloads_bin/", "workloads_data/")) and not (COLLECT_DIR / a).exists():
                missing.append(a)
    if missing:
        raise SystemExit(f"Missing inputs (run collect/workload_setup.py): {sorted(set(missing))}")


def launch(job: str, stderr_path: Path = None) -> subprocess.Popen:
    """Start one job. stderr goes to a file (a pipe could fill up and stall the job)."""
    argv = list(JOBS[job]["argv"])
    if argv[0].startswith("workloads_bin/"):
        argv[0] = str(COLLECT_DIR / argv[0])            # CreateProcess resolves the exe from our cwd
    err = open(stderr_path, "wb") if stderr_path else subprocess.DEVNULL
    p = subprocess.Popen(argv, cwd=str(COLLECT_DIR), stdout=subprocess.DEVNULL, stderr=err)
    if stderr_path:
        err.close()
    return p


def wait_all(procs: list) -> list:
    """Wait for every (job, Popen, start time); record each job's own finish time (polling, so a
    job that ends while another is being waited on is not charged extra time)."""
    end = {}
    while len(end) < len(procs):
        for i, (_, p, _) in enumerate(procs):
            if i not in end and p.poll() is not None:
                end[i] = time.perf_counter()
        time.sleep(0.05)
    return [end[i] for i in range(len(procs))]


def run_mix_once(mix: str, arm: str, run_dir: Path, *, window: float = None, plan: str = None,
                 service_dir: Path = DEFAULT_SERVICE_DIR, collect_energy: bool = True, topology=None) -> dict:
    """One measured run of one mix under one arm. Writes run_dir/results.json and returns it."""
    spec = MIXES[mix]
    run_dir = Path(run_dir).resolve()       # child processes run from other folders: absolute paths only
    plan = str(Path(plan).resolve()) if plan else None
    run_dir.mkdir(parents=True, exist_ok=True)
    res = {"mix": mix, "arm": arm, "jobs_spec": spec["jobs"], "started": datetime.now().isoformat(timespec="seconds"),
           "window_sec": window, "admin": is_admin(), "power_start": power_status()}
    soc = None
    if collect_energy:
        if window is None:
            raise ValueError("energy needs a window (calibrate first, or pass --window)")
        soc = energy.collect_background(int(window), str(run_dir / "energy"))
        time.sleep(1.0)
    b0 = cpu_busy()
    t0 = time.perf_counter()
    probe = None
    stop_file = run_dir / "probe.stop"
    if stop_file.exists():
        stop_file.unlink()
    if spec["probe"] and arm != "idle":
        probe = subprocess.Popen([sys.executable, str(COLLECT_DIR / "probe.py"), "--stop-file", str(stop_file),
                                  "--duration", str(int(window or 3600)), "--out", str(run_dir / "probe.json")],
                                 cwd=str(COLLECT_DIR))
    procs = []
    if arm != "idle":
        for k, j in enumerate(spec["jobs"]):
            procs.append((j, launch(j, run_dir / f"stderr_{k}_{j.replace(':', '_t')}.txt"), time.perf_counter()))
        if arm == "pin_p":
            for _, p, _ in procs:
                pin_process(p.pid, topology["p_cores"])
    applier = None
    if arm in APPLIER_ARMS:
        cmd = [sys.executable, str(service_dir / "main.py"), "apply", "--out", str(run_dir / "applier.jsonl"),
               "--summary-out", str(run_dir / "applier_summary.json")]
        for j, p, _ in procs:
            cmd += ["--job", f"{p.pid}:{JOBS[j]['process']}"]
        if arm == "naive":
            cmd += ["--override", "eco"]
        elif arm == "unthrottled":
            cmd += ["--override", "high"]
        else:
            if not plan:
                raise ValueError(f"arm {arm} needs --plan")
            cmd += ["--plan", str(plan)]
        if arm == "observe":
            cmd += ["--dry-run"]
        if arm == "act_cpusets":
            cmd += ["--mechanism", "cpusets"]
        if arm == "act_fg":
            cmd += ["--none-as", "high"]
        with open(run_dir / "applier_stdout.txt", "w") as out:
            applier = subprocess.Popen(cmd, cwd=str(service_dir), stdout=out, stderr=subprocess.STDOUT)
    jobs_out = []
    for k, ((j, p, ts), te) in enumerate(zip(procs, wait_all(procs))):
        errf = run_dir / f"stderr_{k}_{j.replace(':', '_t')}.txt"
        tail = errf.read_text(errors="replace").strip().splitlines()[-3:] if errf.exists() else []
        jobs_out.append({"job": j, "process": JOBS[j]["process"], "pid": p.pid, "returncode": p.returncode,
                         "wall_sec": round(te - ts, 3), "stderr_tail": tail})
    makespan = time.perf_counter() - t0 if procs else 0.0
    res["cpu_busy"] = busy_split(b0, cpu_busy(), topology or get_topology_or_none())
    stop_file.write_text("stop")
    if applier is not None:
        try:
            applier.wait(timeout=60)
        except subprocess.TimeoutExpired:
            applier.terminate()
        res["applier_returncode"] = applier.returncode
        try:
            res["applier"] = json.loads((run_dir / "applier_summary.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            res["applier"] = None
    if probe is not None:
        try:
            probe.wait(timeout=60)
        except subprocess.TimeoutExpired:
            probe.kill()
            res["probe_error"] = "probe did not stop within 60 s of the stop file; killed"
        try:
            res["probe"] = json.loads((run_dir / "probe.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            res["probe"] = None
    res["jobs"] = jobs_out
    res["makespan_sec"] = round(makespan, 3)
    res["all_jobs_ok"] = all(j["returncode"] == 0 for j in jobs_out)
    if soc is not None:
        soc.wait(timeout=window + 180)
        try:
            e = energy.parse_output_dir(str(run_dir / "energy"))
            res["energy"] = {"total_j": e.get("total_energy_mj", 0) / 1000, "avg_power_w": e.get("avg_power_mw", 0) / 1000,
                             "collection_sec": e.get("collection_duration_sec")}
        except Exception as exc:
            res["energy"] = None
            res["energy_error"] = repr(exc)
        res["energy_truncated"] = bool(window and makespan > window - 1.0)
        for f in (run_dir / "energy").glob("*.etl"):
            f.unlink()
    res["ok"] = res["all_jobs_ok"] and (not collect_energy or (res.get("energy") and not res["energy_truncated"]))
    res["power_end"] = power_status()
    res["finished"] = datetime.now().isoformat(timespec="seconds")
    (run_dir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# -- commands --------------------------------------------------------------------------------------

def out_root(args) -> Path:
    fp = get_fingerprint()
    root = (Path(args.output) / fingerprint_id(fp) / args.subdir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    save_fingerprint(fp, str(root / "fingerprint.json"))
    return root


def cmd_calibrate(args) -> int:
    """Each job alone and each mix together, under the Windows default, without energy."""
    root = out_root(args)
    jobs = sorted({j for m in args.mixes for j in MIXES[m]["jobs"]})
    check_inputs(jobs)
    ps = power_status()
    print(f"Power: {ps}")
    if args.require_battery and ps.get("ac_online") is not False:
        raise SystemExit("--require-battery: the machine is not on battery (unplug the charger first)")
    cal = {"jobs": {}, "mixes": {}, "when": datetime.now().isoformat(timespec="seconds"), "power": ps,
           "job_argv": {j: JOBS[j]["argv"] for j in jobs}}
    for j in jobs:
        t0 = time.perf_counter()
        p = launch(j)
        p.wait()
        cal["jobs"][j] = round(time.perf_counter() - t0, 2)
        print(f"  job {j:9s} alone: {cal['jobs'][j]:6.1f} s  (rc {p.returncode})")
        time.sleep(3)
    for m in args.mixes:
        r = run_mix_once(m, "default", root / "_calibration" / m, collect_energy=False)
        cal["mixes"][m] = {"makespan_sec": r["makespan_sec"], "jobs": {x["job"]: x["wall_sec"] for x in r["jobs"]},
                           "window_sec": round(WINDOW_FACTOR * r["makespan_sec"] + 5)}
        print(f"  mix {m}: makespan {r['makespan_sec']:.1f} s -> window {cal['mixes'][m]['window_sec']} s; "
              f"jobs {cal['mixes'][m]['jobs']}")
    (root / CALIBRATION).write_text(json.dumps(cal, indent=2), encoding="utf-8")
    print(f"Calibration written to {root / CALIBRATION}. Aim for jobs of ~15-30 s; adjust JOBS sizes if not.")
    return 0


def cmd_run(args) -> int:
    if not is_admin() and not args.no_energy:
        print("WARNING: not Administrator; SoC Watch will fail. Use --no-energy for a dry run.")
    root = out_root(args)
    cal_path = root / CALIBRATION
    cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else None
    windows = {}
    for m in args.mixes:
        if args.window:
            windows[m] = args.window
        elif cal and m in cal["mixes"]:
            windows[m] = cal["mixes"][m]["window_sec"]
        elif not args.no_energy:
            raise SystemExit(f"No window for mix {m}: run `calibrate` first or pass --window")
        else:
            windows[m] = None
    check_inputs({j for m in args.mixes for j in MIXES[m]["jobs"]})
    plan = None
    if args.plan:
        plan = root / "plan.json"
        shutil.copy2(args.plan, plan)               # the exact plan used is kept with the data
    topology = get_topology_or_none()
    if "pin_p" in args.arms and topology is None:
        raise SystemExit("pin_p needs the hybrid test machine (core_topology failed)")
    (root / f"campaign_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps({
        "mixes": {m: MIXES[m] for m in args.mixes}, "arms": args.arms, "reps": args.reps, "windows": windows,
        "jobs": {j: JOBS[j] for m in args.mixes for j in MIXES[m]["jobs"]}, "seed": args.seed,
        "cooldown_sec": args.cooldown, "plan": str(args.plan), "service_dir": str(args.service_dir),
        "scale": args.scale, "require_battery": args.require_battery, "power_at_start": power_status(),
    }, indent=2), encoding="utf-8")
    if args.start_delay:
        print(f"Waiting {args.start_delay} s: disconnect Remote Desktop now.")
        time.sleep(args.start_delay)
    rng = random.Random(args.seed)
    todo = []
    for rep in range(args.reps):
        block = [(m, a) for m in args.mixes for a in args.arms]
        rng.shuffle(block)                            # interleaved order, different per repetition
        todo += [(m, a, rep) for m, a in block]
    log = open(root / "progress.log", "a", encoding="utf-8")
    for i, (m, a, rep) in enumerate(todo):
        if args.require_battery:
            ps = power_status()
            if ps.get("ac_online") is not False or ps.get("battery_saver") or \
                    (ps.get("battery_percent") or 0) < args.min_battery:
                line = (f"{datetime.now():%H:%M:%S} STOPPED before run {i + 1}/{len(todo)}: {ps} "
                        f"(needs battery power, battery saver off, >= {args.min_battery}%). "
                        "Recharge, then re-run the same command with --resume.")
                print(line, flush=True)
                log.write(line + "\n")
                break
        run_dir = root / f"{m}__{a}__r{rep:02d}"
        done = run_dir / "results.json"
        if args.resume and done.exists() and json.loads(done.read_text(encoding="utf-8")).get("ok"):
            continue
        if run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)
        t = time.perf_counter()
        try:
            r = run_mix_once(m, a, run_dir, window=windows[m], plan=plan, service_dir=Path(args.service_dir),
                             collect_energy=not args.no_energy, topology=topology)
            e = (r.get("energy") or {}).get("total_j")
            msg = (f"[{i + 1}/{len(todo)}] {m} {a} r{rep}: makespan {r['makespan_sec']:.1f} s, "
                   f"energy {e if e is None else round(e, 1)} J, ok {r['ok']}")
        except Exception as exc:
            msg = f"[{i + 1}/{len(todo)}] {m} {a} r{rep}: ERROR {exc!r}"
        line = f"{datetime.now():%H:%M:%S} {msg} ({time.perf_counter() - t:.0f} s)"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
        time.sleep(args.cooldown)
    log.close()
    return cmd_summarize(args)


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def cmd_summarize(args) -> int:
    root = Path(args.output) / fingerprint_id(get_fingerprint()) / args.subdir
    runs = []
    for f in sorted(root.glob("*__*__r*/results.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r.get("ok") or args.include_failed:
            runs.append(r)
    if not runs:
        print(f"No usable runs in {root}")
        return 1
    idle = [r["energy"]["avg_power_w"] for r in runs if r["arm"] == "idle" and r.get("energy")]
    p_idle = _med(idle)
    rows = []
    for m in sorted({r["mix"] for r in runs}):
        base = None
        for a in [x for x in ARMS if any(r["mix"] == m and r["arm"] == x for r in runs)]:
            rs = [r for r in runs if r["mix"] == m and r["arm"] == a]
            e_tot = [r["energy"]["total_j"] for r in rs if r.get("energy")]
            e_act = ([r["energy"]["total_j"] - p_idle * max(0.0, r["window_sec"] - r["makespan_sec"])
                      for r in rs if r.get("energy") and r.get("window_sec")] if p_idle is not None else [])
            span = [r["makespan_sec"] for r in rs]
            row = {"mix": m, "arm": a, "n": len(rs), "makespan_s": _med(span), "energy_total_j": _med(e_tot),
                   "energy_active_j": _med(e_act),
                   "energy_cv_pct": (round(100 * statistics.stdev(e_tot) / statistics.mean(e_tot), 1)
                                     if len(e_tot) >= 3 else None),
                   "probe_p99_late_ms": _med([(r.get("probe") or {}).get("lateness_ms", {}).get("p99") for r in rs]),
                   "probe_p99_work_ms": _med([(r.get("probe") or {}).get("work_ms", {}).get("p99") for r in rs]),
                   "p_share_busy": _med([(r.get("cpu_busy") or {}).get("p_share") for r in rs]),
                   "applier_cpu_share": _med([(r.get("applier") or {}).get("applier_cpu_share_of_one_core") for r in rs]),
                   "job_wall_s": {j: _med([x["wall_sec"] for r in rs for x in r["jobs"] if x["job"] == j])
                                  for j in MIXES[m]["jobs"]}}
            if a == "default":
                base = row
            rows.append(row)
        # Two baselines (2026-12-20): Windows default (throttled when nothing is in the foreground) and
        # unthrottled (stand-in for foreground-launched jobs). Suffix "" = vs default, "_u" = vs unthrottled.
        base_u = next((r for r in rows if r["mix"] == m and r["arm"] == "unthrottled"), None)
        for b, suf in [(base, ""), (base_u, "_u")]:
            if not b:
                continue
            for row in rows:
                if row["mix"] != m or row["arm"] == "idle":
                    continue
                for k, bk in [("energy_total_j", "energy_total_ratio"), ("energy_active_j", "energy_active_ratio"),
                              ("makespan_s", "makespan_ratio")]:
                    row[bk + suf] = round(row[k] / b[k], 3) if row.get(k) and b.get(k) else None
                if row.get("energy_active_j") and b.get("energy_active_j"):
                    row["edp_ratio" + suf] = round(row["energy_active_ratio" + suf] * row["makespan_ratio" + suf], 3)
    (root / "summary.json").write_text(json.dumps({"p_idle_w": p_idle, "rows": rows}, indent=2), encoding="utf-8")
    print(f"Idle package power: {p_idle if p_idle is None else round(p_idle, 2)} W")
    print(f"{'mix':18s} {'arm':12s} {'n':>2s} {'makespan':>8s} {'E ratio':>7s} {'E act r':>7s} "
          f"{'time r':>6s} {'EDP r':>6s} {'E CV%':>5s} {'p99 late':>8s} {'P share':>7s} {'svc cpu':>7s}")
    def f(x, w, d=3):
        return f"{x:{w}.{d}f}" if isinstance(x, (int, float)) else f"{'-':>{w}s}"

    for r in rows:
        print(f"{r['mix']:18s} {r['arm']:12s} {r['n']:2d} {f(r['makespan_s'], 8, 1)} {f(r.get('energy_total_ratio'), 7)} "
              f"{f(r.get('energy_active_ratio'), 7)} {f(r.get('makespan_ratio'), 6)} {f(r.get('edp_ratio'), 6)} "
              f"{f(r['energy_cv_pct'], 5, 1)} {f(r['probe_p99_late_ms'], 8, 2)} {f(r.get('p_share_busy'), 7)} "
              f"{f(r['applier_cpu_share'], 7, 4)}")
    if any(r.get("makespan_ratio_u") is not None for r in rows):
        print("\nVs the unthrottled baseline (foreground-launched context):")
        print(f"{'mix':18s} {'arm':12s} {'E ratio':>7s} {'E act r':>7s} {'time r':>6s} {'EDP r':>6s}")
        for r in rows:
            if r.get("makespan_ratio_u") is None:
                continue
            print(f"{r['mix']:18s} {r['arm']:12s} {f(r.get('energy_total_ratio_u'), 7)} "
                  f"{f(r.get('energy_active_ratio_u'), 7)} {f(r.get('makespan_ratio_u'), 6)} {f(r.get('edp_ratio_u'), 6)}")
    print("Ratios are vs the default arm of the same mix (medians). The week-1 noise floor was ~3% energy CV "
          "(disconnected), so with 5 repetitions differences under ~3-4% are not credible.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 4 energy/time evaluation (test machine)")
    ap.add_argument("command", choices=["calibrate", "run", "summarize"])
    ap.add_argument("--mixes", nargs="+", default=["mixed_batch_probe"], choices=list(MIXES))
    ap.add_argument("--arms", nargs="+", default=["idle", "default", "act", "naive", "observe"], choices=ARMS)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--plan", help="placement plan JSON from `service/main.py plan` (needed by observe/act arms)")
    ap.add_argument("--service-dir", default=str(DEFAULT_SERVICE_DIR))
    ap.add_argument("--output", default=str(DEFAULT_OUT))
    ap.add_argument("--subdir", default="stage4_eval")
    ap.add_argument("--window", type=float, help="energy window in seconds (default: from calibration)")
    ap.add_argument("--cooldown", type=float, default=COOLDOWN_SEC)
    ap.add_argument("--start-delay", type=int, default=0, help="seconds to wait first (disconnect RDP)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-energy", action="store_true", help="skip SoC Watch (dev-machine dry run)")
    ap.add_argument("--include-failed", action="store_true", help="summarize: include runs that were not ok")
    ap.add_argument("--require-battery", action="store_true",
                    help="refuse to run (and stop the campaign) unless on battery with battery saver off")
    ap.add_argument("--min-battery", type=int, default=30,
                    help="with --require-battery: stop when the battery falls below this percent (default 30)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="shrink every job's work by this factor (dev-machine smoke tests only)")
    args = ap.parse_args()
    if args.scale != 1.0:
        JOBS.clear()
        JOBS.update(make_jobs(args.scale))
    return {"calibrate": cmd_calibrate, "run": cmd_run, "summarize": cmd_summarize}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
