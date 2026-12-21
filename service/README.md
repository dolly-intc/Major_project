# service/ — the thread placement service (Stage 4)

> ## ⚠ STANDARD LIBRARY ONLY
>
> This runs on the test machine alongside `collect/`. Same rule, same reason — see
> `collect/README.md`. `tests/test_stdlib_only.py` covers this folder too. Files here import only
> the standard library and each other (never `collect/` or `analysis/`), so the folder can be
> copied on its own.

## What it does

Every 0.5 s a collector hands the service the hardware counter totals of each running thread.
The service turns them into the same 8 features the models were trained on, keeps each thread's
last 2 s (4 bins), runs the three frozen models and decides whether to steer the thread:

- **Model A** (phase discovery) gives the window's phase and how far it is from the nearest phase
  centre. Windows farther than the 99th percentile seen in training are *out of distribution*:
  the service does not act on them.
- **Model B** (next phase, 1 s ahead) is **display only**: logged and shown on the dashboard,
  never used for decisions (student's decision 2026-11-30; a deviation from the §5 "predict, don't
  react" decision that the report must state).
- **Model C** (P/E preference) predicts log(P-core speedup) and compares it with the energy
  break-even log(τ), τ = 1.483. Far enough above → the thread is worth a P-core ("high"); far
  enough below → mark it as efficiency work ("eco", Windows EcoQoS, which steers it to E-cores).
  Close to τ ("neutral") → leave it to Windows.

**Status (Phase 1, 2026-11-30):** the pipeline core works in `replay` mode on the recorded Stage 1
traces and matches `analysis/` window by window (`tests/test_service_parity.py`). The live
collector and the QoS actuator are stubs until the week-1 probe (`collect/probe_live.py`) picks
the live counter source and confirms that EcoQoS moves threads.

## Files

| File | Purpose |
|---|---|
| `main.py` | Entry point. `replay` works; `observe` / `act` print what is missing and exit (Phase 2). Flags: `--margin`, `--min-dwell`, `--allowlist`, `--out`, `--runs`, `--conc-scope`, `--models-dir`. |
| `pipeline.py` | The collector-independent core. `Pipeline.step(bin_start, bin_end, samples)` takes one `Sample` per thread for one bin and returns one record per evaluated window: features → window → Models A/B/C → policy → actuator → decision log. |
| `features.py` | Port of `analysis/features.py`: per-core-type counters (`CORE_COUNTERS`), sample-size thresholds (`SAMPLE_UNIT`, `MIN_UNITS`), top-down = 0 treated as "not measured", clipping (IPC ≤ 8, fractions ≤ 1), causal carry-forward (`CarryForward`), the 18 required counters (`REQUIRED_COUNTERS`), and the live-only rule that a bin counts only if ≥ 90% of it ran on one core type. |
| `models.py` | One MLP forward pass (from `analysis/freeze_model_c.py`) and loaders for Model A (`models/phase_discovery/model.json`), Model B (`phase_lookahead_v2/model.json`, 78 inputs, hysteresis = committed phase) and Model C (`core_preference/model.json`, 46 inputs, `log_tau`). Since 2026-11-30 Model C is an average of 10 networks (`"members"`, from `analysis/ensemble_model_c.py`); a single-network file still loads. |
| `state.py` | Per-thread state keyed by (pid, tid, creation time): last 4 bins, consecutive-bin rule (gap ≤ 0.75 s, else a new segment that also restarts Model B's history), Model B's last 2 windows and committed phase, last action and move time. Per-process busy-thread count (busy = ≥ 0.5 G reference cycles/s in a bin; Model C gets log2(max(1, mean over 4 bins))). Active gate: ≥ 0.5 G reference cycles/s over the 2 s. |
| `policy.py` | Acts only if: process allowlisted → window active → in distribution → \|output − log τ\| ≥ margin (default 0.05) → action differs from the applied one → ≥ min dwell (default 4 s) since the last move. The first failing gate is logged as the reason. |
| `actuate.py` | `NullActuator` (replay, dry runs). `QosActuator(mechanism)`: `ecoqos` (EcoQoS via `SetThreadInformation` + `ThreadPowerThrottling`, the settled mechanism) or `cpusets` (`SetThreadSelectedCpuSets` to the E-core CPU sets, a soft preference without the EcoQoS clock cap; needs the hybrid test machine). States `eco` / `high` / `default`; `reset_all()` returns every changed thread to `default`. |
| `applier.py` | **Runtime applier for profile-then-place (2026-12-18).** Applies a plan to running jobs, with no hardware counters. Every 0.5 s: one process snapshot; for each tracked job (root process + descendants), each thread's reference-cycle count (`QueryThreadCycleTime`, the OS counterpart of `REF_TSC`) → busy threads (≥ 0.5 G/s, as in training) → log2 of the mean over 2 s → nearest plan profile → per-thread action, with a 4 s minimum between changes. Resets everything on exit. `override="eco"` is the naive "mark everything efficient" baseline. |
| `winapi.py` | ctypes layer: `Snapshot` (all processes + tracked threads from one `NtQuerySystemInformation` call, ~6 ms on a 6,000-thread machine; Toolhelp took ~60 ms), `ThreadHandles` (handles keyed by thread id + creation time, so reused ids are noticed), `thread_cycles`, `set_qos`, `set_cpu_sets`, `cpu_set_ids`, `RoleNamer` (module + offset of a thread's start address). |
| `decision_log.py` | One JSON line per evaluated window: inputs (latest bin's features; whole window with `--log-window`), phase, distance, OOD flag, Model B prediction, Model C output / preference / confidence, activity, concurrency, action and reason. `read_log()` reads it back. |
| `replay.py` | Replays `vtune_hw_events_timeline.csv` from `data/raw/FZA633700090_Ultra9-290HX/stage1_v4/` and `stage1_v4_7zip/` (same run selection as `analysis/load_dataset.py`). |
| `plan.py` | **Profile-then-place** (chosen 2026-11-30 after the week-1 probe). `build_plan()` groups profiled windows by profile (`workload:threads`), process and thread role, and gives each group one action: `eco` / `high` if ≥ 25% of its usable windows are decisive and ≥ 70% of those agree, else `none`. Each profile stores the process's mean log2 busy-thread count. At run time `select_profile()` picks the nearest busy level and `action_for()` returns the role's action, or the process-level one for unseen roles. Built with `python service/main.py plan --out plan.json [--runs ...]`; an optional `roles.json` in a run folder supplies real executable names and thread roles. |
| `topology.py` | Copy of `collect/core_topology.py:get_topology` (P/E core indices; never hardcode them). Keep the two copies identical. |

## Running

```
python service/main.py replay                                   # all 175 Stage 1 runs, ~40 s
python service/main.py replay --runs zstd_t01 7zip --out service_logs/replay.jsonl
python tests/test_service_parity.py                             # dev machine, ~80 s
python tests/test_stdlib_only.py                                # before every copy to the test machine

# profile-then-place at run time (Windows; EcoQoS needs no admin for your own processes)
python service/main.py plan --runs 7zip_t01_ compute_ memory_ mixed_ sqlite_t01_ x264_t01_ x264_t04_ x264_t08_ zstd_t01_ zstd_t04_ zstd_t08_ --out service_logs/plan_eval.json
python service/main.py apply --plan service_logs/plan_eval.json --run zstd --cwd collect -- <full path>/zstd.exe -T8 -b3 -i6 workloads_data/silesia.tar
python service/main.py apply --plan service_logs/plan_eval.json --job 1234:x264 --watch 7z.exe=7zip --out apply.jsonl
python service/main.py apply --override eco --watch zstd.exe=zstd      # naive baseline
python service/main.py apply --override high ...                       # unthrottled baseline (foreground-launched jobs)
python service/main.py apply --plan ... --none-as high ...              # plan 'none' = keep at full speed (act_fg)
python service/main.py apply ... --dry-run                             # decide and log, change nothing
python service/main.py apply ... --mechanism cpusets                   # test machine only
```

**Model files on the test machine:** copy `models/phase_discovery/model.json`,
`models/phase_lookahead_v2/model.json` and `models/core_preference/model.json` into
`service/models/` keeping the folder names. `models.find_models_dir()` looks there first, then in
`../models/`.

## Replay choices (so replay matches training)

- Core type of every bin = the run's pinned core type (`results.json`), core share 1.0.
- Process name = workload name (the CSV has no image names), so a replay allowlist is a list of
  workload names; the default in replay is everything.
- Busy threads are counted per **recorded run** (`--conc-scope run`, as in training). The live
  service will count per process id. The two differ only for x264, whose runs are two processes
  (the Python feeder and `x264.exe`): 927 of 25,499 windows get a different count, 59 flip
  preference, none changes an acting decision at margin 0.05. Phase 2 should count the job's
  process tree to match training exactly.
- The first bin of a recording (start 0.0) only feeds carry-forward (`analysis/windows.py` drops
  it as start-up noise). Live mode does not need this.
- Thread creation time is not in the CSV. Where Windows reused a thread id within a run, replay
  tells the two threads apart by their order within the bin.

## Parity with analysis/ (2026-11-30)

`tests/test_service_parity.py` replays all 175 runs (25,499 service windows) and compares them with
the 23,897 training windows that `analysis/` builds:

- **22,139 windows compared: no mismatch.** Features are bit-identical (max difference 0); Model A
  embedding within 3.7e-6, nearest-centroid distance within 4.8e-6, Model C output within 1.2e-7
  (the reference runs in float32, the service in float64). Phase, OOD flag, Model B prediction
  (20,389 windows with 2 earlier windows), concurrency, active flag, Model C preference and the
  stateless "would act" gate agree on every window; no rounding ties occurred.
- **1,758 windows excluded:** 42 threads whose id Windows reused within a run (two rows in one
  bin). `analysis/` groups by thread id alone and mixes the two threads (PROJECT_CONTEXT.md §7
  item 11); the service keeps them apart, so they cannot match by construction.
- **1,731 service-only windows**, as expected: `analysis/windows.py` keeps only each thread's
  longest consecutive run, and only if it has ≥ 6 bins (1,111 windows from threads without one,
  620 outside the longest run). The service evaluates every 4 consecutive bins.
- Not compared: the minimum-dwell / already-applied part of the policy, which is service state
  with no analysis counterpart.

## Placement mechanism (settled, PROJECT_CONTEXT.md §5)

Steer threads with `SetThreadInformation` + `ThreadPowerThrottling` (EcoQoS), or
`SetThreadSelectedCpuSets` as a softer option. These cooperate with Intel Thread Director.

**Never use `SetThreadAffinityMask` as the placement mechanism.** A hard affinity mask overrides
Thread Director and disables kernel load balancing for that thread, which makes results both
worse and unrepresentative. It is fine inside isolated micro-benchmarks, where it is used
deliberately — `collect/compare_workloads.py` does exactly that — but not in the service.
