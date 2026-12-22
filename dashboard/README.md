# dashboard/ — live demonstration (Stage 5)

A local web page served by `server.py` (Python standard library only, so it runs on the test
machine) with three tabs:

| Tab | What it shows | Data |
|---|---|---|
| **Live placement** | Runs the real background batch (7-Zip, zstd 1 and 8 threads, x264, SQLite with fixed work, plus an I/O-bound job that mostly waits) under one policy at a time. Load on each of the 24 cores (P-cores blue, E-cores green, averaged over ~2 s so it is easy to follow), how many cores of each type are busy, the share of the run's work on P-cores, each job's predicted P-core speedup against the break-even, the service's decision and what its threads are doing, a timeline of the run (bars coloured by where the service placed each job, with the last Windows-default run as dashed outlines), and a history of runs with batch time and package energy. | live, on this machine |
| **Model replay** | Recorded Stage 1 runs played through the three trained models: each thread's phase over time (Model A), predicted next phase (Model B, shown only), predicted P-core speedup against the break-even with the "unsure" zone (Model C), the service's call and reason (confidence threshold, minimum dwell), and the hardware counters. | recorded (labelled) |
| **Results** | The measured Stage 4 campaigns (5 runs per policy, AC power and Windows battery policy), the targets table and the main figures. | measured |

Live policies:
- **Windows default:** no service.
- **Placement service:** plan v2 (`service/plan_v2.json`). The trained models' per-job decisions
  are compared with the package-level energy break-even measured in Stage 4 (1.30). Jobs that gain
  too little from a P-core (7-Zip) go to E-cores at full clock (CPU sets); all others run at full
  speed. The **idle rule** sends a job that is almost never busy (the I/O-bound job: too idle for
  the models to profile, "no usable windows" in the plan) to E-cores, since a faster core cannot
  make waiting shorter.
- **Full speed:** every thread explicitly unthrottled. The live button is hidden unless the server
  is started with `--with-full-speed`. The measured full-speed baseline (5 runs) is always shown in
  the Results tab.

The batch: the five fixed-work jobs of the Stage 4 campaigns, plus the Stage 1 `io` micro-benchmark
(a short compute burst, then a 10 ms wait, repeated for 18 s). The I/O job was added for the demo on
2026-12-22 and was never in a measured campaign. It runs for a fixed **time**, not a fixed amount of
work: Windows gives windowless background processes coarser timers (on the dev laptop a 10 ms wait
took 44 ms), so a fixed-work version would finish at very different times under each policy for
reasons unrelated to the core. It ends at ~18 s under every policy and never sets the batch time.

Of the recorded workloads, the models send only 7-Zip (1 thread) to E-cores at the measured
break-even: compute and mixed are within the "unsure" zone, and memory, SQLite, x264 and zstd gain
1.4–1.9× from a P-core. That is the honest answer to "does the service just put everything on
P-cores?": it puts work on P-cores where the P-core pays for its energy, and on E-cores where it
does not (7-Zip by the model, the waiting job by the idle rule).

The batch starts without windows, as real background work. Windows treats work with no foreground
window as background and may throttle it (Stage 4: 33% of busy time on P-cores, against 61%
unthrottled); the core map shows what Windows does.

## Before the demo (dev machine)

```
python dashboard/build_replay.py
```
This rebuilds `dashboard/replay/*.json`, `dashboard/results.json` and `dashboard/static/figures/`
from the dataset and `results/`. They are committed, so this is only needed after a change.

## On the test machine

Copy `dashboard/`, `service/` (including `plan_v2.json`) and `collect/eval_runner.py` next to
`collect/`, as for the evaluation. Then, in PowerShell **as Administrator** (needed for SoC Watch energy):
```
python dashboard/server.py
```
Open `http://localhost:8765` in Edge. Without Administrator the demo still runs, without energy.

## Demo script (~5 minutes)

1. **Model replay** (~1.5 min).
   - Choose "x264 video encoder, 8 threads" and press Play: threads move between phases, and
     Model C's speedup estimate moves with them.
   - Then choose "7-Zip": its line stays below the break-even, so the model sends it to E-cores.
2. **Live placement** (~2.5 min).
   - Press **Windows default**: watch the core map while the batch runs; energy appears about a
     minute after the start.
   - Then press **Placement service**: 7-Zip (model) and the I/O-bound job (idle rule) go to
     E-cores (green bars), everything else runs at full speed on P-cores (blue bars). Compare the
     timeline with the dashed outlines of the default run and the history row.
3. **Results** (~1 min): the measured campaigns. Live runs are single runs; the claims rest on the
   5-run campaigns.

Likely question: "did you compare with simply running everything at full speed?" Yes: Results tab,
"Full speed (all threads)". On this chip, finishing fast costs no extra energy (energy is decided
at the package level). The service differs from full speed only by moving 7-Zip, which gains just
1.2× from a P-core, to E-cores; 7-Zip is the longest job in this batch, so the batch finishes a
little later.

Rehearse once on the test machine and record the screen. If Remote Desktop fails on the day, the
Model replay and Results tabs run on the laptop (backup below), and the recording shows the live
part.

## Rehearsal checklist (test machine)

1. **Copy** (next to the existing `collect\`): the whole `dashboard\` folder, the whole
   `service\` folder (replace the old one: `actuate.py`, `applier.py`, `main.py` and
   `plan_v2.json` changed), and `collect\eval_runner.py` (it now defines the I/O job). Nothing
   else in `collect\` changes.
2. **Clean machine:** close other programs, and do not run any other SoC Watch or VTune
   collection. Wait until the core map is quiet before pressing a button.
3. **Start**, in PowerShell as Administrator, in the folder that holds `collect\`, `service\` and
   `dashboard\`:
   ```
   python dashboard/server.py
   ```
   Check that it prints `energy: on`. Open `http://localhost:8765` in Edge, maximise it, press
   F11 (full screen).
4. **Warm-up:** run **Windows default** once and wait until the buttons come back (energy is in).
   First runs after a while are slower (cold disk cache).
5. **Clean history for the recording:** stop the server (Ctrl+C) and start it again; this clears
   the run history. Reload the page.
6. **Record the live demo:** start the recording, then press **Windows default** and wait for the
   energy. Then press **Placement service** and wait for the energy. Check in the jobs table that
   the I/O-bound job shows "waiting → … on E-cores (idle rule)" and finishes at ~18–19 s.
7. **Bring back** `dashboard\runs\` (one folder per run) together with the recording.

**Record on your own laptop, not on the test machine:** screen-record the Remote Desktop window
there (e.g. Snipping Tool → Record), so the recorder does not use the test machine's CPU during the
runs. The **Model replay** and **Results** tabs can be recorded separately on the laptop (backup
mode below): the content is identical, and there is no Remote Desktop lag.

Troubleshooting:
- `energy: off`: PowerShell is not Administrator, or another SoC Watch is running.
- Port busy: `python dashboard/server.py --port 8766`, then open `http://localhost:8766`.
- "Missing benchmark inputs": `collect\workloads_bin\` or `collect\workloads_data\` is missing.
- Stopping the server mid-run is safe: the service resets every thread it changed, and the jobs
  finish on their own.

## Laptop backup / development

```
python dashboard/server.py --scale 0.15 --fake-topology --no-energy
```
The laptop is not a hybrid CPU. The page then says "Development laptop": the core layout is
simulated and the service only decides, applying nothing. Replay and Results are identical to the
test machine.

Live runs are saved in `dashboard/runs/` (git-ignored): demo logs, not part of the dataset.
