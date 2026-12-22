# How to run this project and reproduce the results

**Project:** Learning-based thread placement on a hybrid (P-core / E-core) Intel CPU
**Author:** Dolly Chauhan · **Repository:** https://github.com/dolly-intc/Major_project
**Guide last updated:** 2026-11-30 (Stage 4 pipeline core, replay mode; deployed Model C = 10-network refit; placement plan; runtime applier; Stage 4 evaluation results) · **Covers:** Stage 1 (data), Stage 2 Model A (phase discovery), Stage 3 Model B (phase lookahead) and Model C (P-core vs E-core preference), Stage 4 placement service in replay mode

This guide explains how to set the project up on your own computer and regenerate every result
and figure reported so far. It will be extended as the placement service (Stage 4) and the
dashboard (Stage 5) are added. See [What is coming next](#7-what-is-coming-next).

---

## 1. What you can and cannot reproduce

| Part | Reproducible on any computer? | Why |
|---|---|---|
| **Stage 1: data collection** (`collect/`) | **No.** The collected data is supplied instead. | Collection needs the specific hybrid test machine (Intel Core Ultra 9 290HX, 8 P-cores + 16 E-cores), Intel VTune and Intel SoC Watch, and administrator rights. The code is in `collect/` for reading. |
| **Stage 2: Model A** (phase discovery) | **Yes** | Works only from the saved data files; any ordinary computer will do. |
| **Stage 3: Model B** (phase lookahead) | **Yes** | Same as above. |
| **Stage 3: Model C** (P-core vs E-core preference) | **Yes** | Same as above. |
| **Stage 4: placement service, replay mode** (`service/`) | **Yes** | Replays the recorded counter timelines through the service; needs only Python (no libraries). |
| **Stage 4: placement service, live** | **No** | Needs the hybrid test machine; not built yet (waits for the week-1 test-machine probe). |

No GPU is needed: all models are small and train on a CPU in minutes.

---

## 2. One-time setup

### 2.1 Requirements

- **Python 3.12 or newer** (developed and tested on Python 3.14.6, Windows 11).
- **Git** and **Git LFS** (Large File Storage). The dataset is stored on GitHub through Git LFS.
  Install Git LFS from https://git-lfs.com, then run once:

  ```bash
  git lfs install
  ```

- About **2 GB of free disk space**: about 1 GB for the unpacked dataset, plus the Python
  libraries.

### 2.2 Get the code and the data

```bash
git clone https://github.com/dolly-intc/Major_project.git
cd Major_project
git lfs pull
```

> **Important:** do not use GitHub's green "Download ZIP" button. It may leave out the dataset
> file. Use `git clone` as above.

Check that `data.zip` is the real file, about **215 MB**. If it is only a few hundred bytes,
Git LFS was not installed: run `git lfs install`, then `git lfs pull`.

### 2.3 Unpack the dataset

Unpack `data.zip` **in the repository folder**. It creates a `data/` folder.

Windows (PowerShell):
```bash
Expand-Archive -Path data.zip -DestinationPath .
```

macOS / Linux:
```bash
unzip data.zip
```

Check the result. This folder must exist:
```
data/raw/FZA633700090_Ultra9-290HX/stage1_v4/        (180 run folders)
data/raw/FZA633700090_Ultra9-290HX/stage1_v4_7zip/   (35 run folders)
```
(Windows' right-click "Extract All" adds an extra folder level, `data/data/raw/...`. If that
happens, move the inner `data` folder up one level.)

### 2.4 Create a Python environment and install the libraries

Windows (PowerShell):
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

On Linux, `pip install torch` downloads the large GPU build by default. The CPU build is enough
and much smaller:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Libraries used: numpy, pandas, scipy, scikit-learn, PyTorch, matplotlib, umap-learn. Versions
used to produce the reported results: numpy 2.5.2, pandas 3.0.5, scipy 1.18.1,
scikit-learn 1.9.1, torch 2.14.1, matplotlib 3.11.2, umap-learn 0.5.12.

**All commands below are run from the repository's top folder, with the environment activated.**

---

## 3. Quick path: view the results using the trained models (about 8 minutes)

The trained models are already in `models/`. These scripts **only load** them and regenerate the
tables and figures; nothing is trained, so the output matches the reported results exactly.

| Step | Command | Time* | What it produces |
|---|---|---|---|
| 1 | `python analysis/dataset_catalogue.py` | < 1 min | Description of the dataset: runs, workloads, durations, threads, energy, P vs E comparison → `results/presentation/datasets/` |
| 2 | `python analysis/phase_catalogue.py` | 1–2 min | The 4 phases found by Model A: profiles, workload mix, core-type mix, dwell times, transitions, example timelines → `results/presentation/phases/` |
| 3 | `python analysis/model_a_figures.py` | ~3 min | Simple Model A figures and report tables: pipeline diagram, choice of k (silhouette + elbow), autoencoder loss curve, phase shares, phase fingerprints, workload × phase mix → `results/model_a/` (tables in `model_a_tables.md`) |
| 4 | `python analysis/visualize_phases.py` | 1–2 min | Stage 2 figures, including a UMAP projection of the phase embedding → `results/stage2_viz/` |
| 5 | `python analysis/model_c_figures.py` | < 1 min | Model C figures from the saved evaluation: measured P/E speedup per phase, model comparison, confidence vs coverage, feature importance, predicted vs measured → `results/model_c/` |
| 6 | `python service/main.py replay --out service_logs/replay.jsonl` | < 1 min | **Stage 4 placement service in replay mode.** Feeds all 175 recorded runs through the service exactly as live counters would arrive (every 0.5 s), runs Models A, B and C, and records what it would do with each thread. Prints a per-workload summary; writes one line per 2 s window to the log. Uses only the Python standard library. |
| 7 | `python analysis/stage4_eval.py` | < 1 min | **Stage 4 energy evaluation results** from the measured test-machine campaigns (`data/raw/.../stage4_eval_v2` on AC power, `stage4_eval_v3b_battery` under Windows' battery policy, `stage4_eval_v1`): energy vs batch time per placement policy, P-core share, per-job times, all comparisons with 95% intervals, and the targets table → `results/stage4/` (tables in `stage4_tables.md`) |

\* On a laptop-class CPU.

The Model B results are already saved: the comparison table and per-seed numbers in
`results/model_b_v2/`, and the comparison figures in `results/lstm_comparison/`. The Model C
tables are in `results/model_c/summary.md`. Re-creating either requires training; see
[section 4](#4-full-path-retrain-everything-about-45-minutes).

---

## 4. Full path: retrain everything (about 45 minutes)

Run these **in this order**. Each step uses the output of the step before it.

| Step | Command | Time* | What it does | Output |
|---|---|---|---|---|
| 1 | `python analysis/model_a.py` | ~3 min | **Model A.** Builds the 8 features, cuts each thread's timeline into 2 s windows, trains the autoencoder, and clusters the embeddings with KMeans (k = 4..12, chosen by silhouette score). | `models/phase_discovery/` (overwritten), log printed |
| 2 | `python analysis/model_b_v2.py` | ~18 min | **Model B comparison.** Trains and scores every Model B variant (baselines, MLPs, LSTM-4/6/8, GBDT) on the same test set, split by run, over 5 random seeds. | `results/model_b_v2/` |
| 3 | `python analysis/freeze_model_b.py` | < 1 min | Trains the chosen Model B (MLP) once and saves it, including a plain-JSON copy for the future placement service. Checks that the JSON copy gives identical predictions. | `models/phase_lookahead_v2/` |
| 4 | `python analysis/model_b_figures.py` | ~1 min | **Model B presentation figures.** Comparison chart (mean ± std over the 5 seeds from step 2), training curves for the MLP and LSTM-4/6/8, and the chosen MLP's confusion matrix. | `results/lstm_comparison/` |
| 5 | `python analysis/model_c.py` | ~10 min | **Model C comparison.** Measures each phase's P-core vs E-core speedup, sets the energy break-even threshold from package power, and trains/scores every Model C variant and baseline: 10 seeds on held-out runs, 3 seeds per held-out workload. | `results/model_c/` |
| 6 | `python analysis/ensemble_model_c.py --freeze` | ~20 min | **Deployed Model C.** First scores the chosen MLP on fresh seeds 35–44 as one model and as averages of 5 or 10 networks trained from different random starts. Then saves the deployed model: 10 copies refit on **all** runs, averaged, with a plain-JSON copy checked against PyTorch. Why: the earlier single model (trained once, on 70% of the runs) under-predicted multi-threaded x264/zstd because of which runs were in its training set. `--freeze-only` skips the scoring. | `results/model_c_ensemble/`, `models/core_preference/` (single seed-42 model kept in `models/archive_single_seed42_2026-11-30/`) |
| 6b | `python analysis/calibrate_model_c.py` | ~3 min | *Optional, record only.* Tests a one-number concurrency correction on fresh seeds 25–34. It was rejected: the fitted correction was about 0. | `results/model_c_calibration/` |
| 7 | `python analysis/export_model_a.py` | < 1 min | Copies Model A (scaler, encoder, phase centres) into plain JSON for the placement service and computes its "too unlike the training data" threshold (99th percentile of the distance to the nearest phase centre). Checks that the JSON copy gives the same results as PyTorch. Re-run after step 1. | `models/phase_discovery/model.json` |
| 8 | Steps 1–6 of [section 3](#3-quick-path-view-the-results-using-the-trained-models-about-8-minutes) | ~9 min | Regenerates the tables and figures from the new models, and replays the service. | `results/presentation/`, `results/model_a/`, `results/stage2_viz/`, `results/model_c/` |

For a quick test that Model B runs, before the full 18-minute run:
```bash
python analysis/model_b_v2.py --quick
```
This runs 1 seed and 20 epochs. Its numbers are not the reported ones, and it **overwrites**
`results/model_b_v2/`. Afterwards, either run the full command or restore the reported files with
`git checkout -- results/model_b_v2`. `python analysis/model_c.py --quick` does the same for
Model C (1 seed, 30 epochs; overwrites `results/model_c/`).

**Notes on retraining:**
- **Retraining overwrites the files in `models/` and `results/`.** To return to the reported
  versions: `git checkout -- models results`.
- All training is seeded (`analysis/seeding.py`), so repeated runs on the same machine give the
  same result. On a different computer or library version, numbers can differ slightly
  (floating-point differences in PyTorch).
- `phase_catalogue.py` names the phases by cluster number (e.g. phase 1 = "Main Compute"). If a
  retrain on another machine numbers the clusters differently, the names in its output will be
  attached to the wrong phases; compare the feature profiles. The committed `models/` are the
  reference.

---

## 5. Expected results (to check against)

### Dataset (Stage 1)
- **175 usable runs**: 141 from `stage1_v4` (its 35 7-Zip runs failed because the 7-Zip build was
  32-bit, which VTune cannot profile) plus 34 from `stage1_v4_7zip` (7-Zip re-collected with the
  64-bit build).
- 8 workloads: 7-Zip, zstd, x264, SQLite (real applications) and compute, memory, mixed, io
  (small calibration programs); run on P-cores and E-cores at 1–16 threads.
- 10,007 timeline bins of 0.5 s.

### Model A: phase discovery
- 23,897 windows from 156 runs / 908 thread timelines.
- KMeans selects **k = 4**, silhouette **0.3185**.

| Phase | Windows | Profile | P-core share |
|---|---|---|---|
| 1 Main Compute | 16,018 | IPC 2.91, 44% of pipeline slots doing useful work | 28% |
| 3 Bad Speculation | 4,903 | 17% of slots wasted on mispredicted branches | 23% |
| 2 Frontend-Bound | 2,091 | 49% of slots waiting for instructions to be fetched/decoded | 56% |
| 0 Memory-Bound | 885 | IPC 1.30, 64% of cycles stalled on memory | 41% |

Every phase contains both P-core and E-core windows. This matters for Model C, which compares
the two core types within the same phase.

### Model B: phase lookahead (predict the phase 1 s ahead)
Same test windows for every model, split by run, mean ± standard deviation over 5 seeds
(full table: `results/model_b_v2/model_comparison.md`):

| Model | Transition recall | Precision | Overall accuracy |
|---|---|---|---|
| Markov-2 baseline | 22.7 ± 8.9% | 60.3% | 94.7% |
| LSTM-4 / 6 / 8 (context features) | 61.5 / 59.3 / 57.8% | 48 / 46 / 42% | ~93.7% |
| GBDT (gradient-boosted trees) | 57.4 ± 5.1% | 61.7% | 95.6% |
| **MLP, context features (chosen)** | **68.5 ± 5.4%** | 51.5% | 94.6% |

"Transition recall" is the share of actual phase changes that the model predicted. It is the
harder and more useful number: about 93% of the time a thread stays in its current phase, which
makes overall accuracy high for any model.

### Model C: P-core vs E-core preference
Model C answers: *is a P-core worth it for this 2 s window of a thread?* P-cores are faster for
every workload (1.2–1.9× more instructions per running second), so the question is whether the
speedup pays back the extra power.
- **Energy break-even = 1.48×**: P-core runs draw 1.48× the package power of E-core runs
  (median over 13 fixed-length configurations). A phase prefers P if its measured P/E speedup is
  above 1.48×.
- 19 (workload, thread count, phase) groups with matched P and E runs: **5 prefer P, 6 prefer E,
  8 neutral.** Neutral means the 90% interval of the speedup across runs includes 1.48×, so the
  data cannot tell which core uses less energy (mostly multi-threaded x264 and zstd).
  Figure: `results/model_c/speedup_by_cell.png`.
- 7,452 usable windows, of which 3,330 have a clear preference.

Preference accuracy on windows with a clear preference, mean ± std
(full table: `results/model_c/summary.md`):

| Model | Held-out runs (10 seeds) | Held-out workload (3 seeds) |
|---|---|---|
| Phase id only (Model A phase lookup) | 47.3 ± 16.7% | 47.4 ± 13.6% |
| Hand-scored rule (DSTS-style) | 55.4 ± 19.1% | 58.1 ± 5.9% |
| GBDT, raw counters + concurrency | 92.0 ± 12.6% | 38.9 ± 5.0% |
| MLP, embedding only | 78.2 ± 19.6% | 55.9 ± 3.5% |
| MLP, embedding + concurrency | 88.6 ± 9.1% | 48.3 ± 6.9% |
| **MLP, full context (chosen)** | **89.5 ± 13.0%** | 57.6 ± 7.9% |

"Held-out runs" = new runs of applications seen in training (target ≥ 80%). "Held-out workload" =
an application never seen in training. No model generalises well to an unseen application with
only 7 workloads to learn from. The reported seeds (15–24) were not used to choose the model.

The same method on more fresh seeds (`results/model_c_ensemble/summary.md`): **90.5 ± 9.0%** on
held-out runs (seeds 35–44) and 55.1% on a held-out workload. Averaging 10 networks trained from
different random starts gives the same: 90.5 ± 10.2%. The **deployed** Model C
(`models/core_preference/`) is 10 such networks **refit on all runs** and averaged. A refit has no
held-out test of its own; its accuracy is estimated by the numbers above.

### Stage 4: energy evaluation on the test machine
Five fixed-work background jobs run together (7-Zip, zstd 1 and 8 threads, x264, SQLite), 5 runs
per placement policy, with package energy measured by Intel SoC Watch
(`results/stage4/stage4_tables.md`, figure `results/stage4/energy_vs_time.png`). Each policy
compared with Windows' own default:

| Policy | AC power: energy / time | Windows battery policy: energy / time |
|---|---|---|
| Unthrottled (every job at full speed) | +1% / **−22.5%** | −3% / −1% |
| Service, foreground context (act_fg) | −4% / **−9%** | −8% / +93% |
| Service (act) | 0% / +4% | −6% / +84% |
| Naive: every job efficient (EcoQoS) | −1% / +1% | **−66% / +193%** |

What this shows:
- **On AC power, every placement uses about the same energy.** Finishing sooner on P-cores costs
  no extra energy, so the policies only change time.
- **Under the battery policy, energy drops only when all work is throttled together**, at about
  3× the time. Throttling some threads gives little energy for a large slowdown.
- On this processor, energy is decided by the whole package, not by each thread's core type.
- Windows by itself already runs background jobs mostly on E-cores when nothing is in the
  foreground: 33% of busy time on P-cores, against 61% when unthrottled.

The service's own cost was 0.6–1.5% of one core, and the foreground latency probe was unaffected
(p99 under 1.7 ms in every run). The battery runs used the test machine's power emulator, so they
show Windows' battery power policy, not battery life.

### Stage 4: placement service (replay mode)
How the service decides, for each thread every 0.5 s (on its latest 2 s window):
1. Model A gives the phase. If the window is farther from every phase centre than 99% of training
   windows (distance > **8.13**), the service does not act: the window is unlike anything it was
   trained on.
2. Model B predicts the next phase. It is **shown only, never used to decide** (the student's
   decision: its precision on phase changes is 51.5%).
3. Model C predicts the P-core speedup. If it is clearly below the 1.48× break-even, the thread is
   marked as efficiency work ("eco": Windows' EcoQoS hint, which steers it to E-cores); clearly
   above, it is asked to stay on fast cores ("high"); close to it, the thread is left to Windows.
   "Clearly" = at least 0.05 away in log-speedup (configurable with `--margin`). A thread is not
   moved again within 4 s of its last move (`--min-dwell`), and only listed applications are touched
   (`--allowlist`).

Expected output of `python service/main.py replay` (all 175 runs, default settings):
- **25,499 windows** evaluated, about 2.7 ms each (Model C is now an average of 10 networks).
- The per-workload table shows actual moves (eco / high) and why other windows were left alone.
  For the placement each job would get, build a plan (next bullet).
- `python service/main.py plan --out service_logs/plan_stage1.json` (~1 min) builds the
  profile-then-place plan from all runs. For configurations with measured P/E groups it gives:
  - **eco**: 7-Zip 1 thread, compute, mixed, zstd 1 thread;
  - **high**: memory, zstd 4 and 8 threads;
  - **none** (left to Windows): SQLite 1 thread, x264 1/4/8 threads, which are close to break-even.

  Configurations never measured on both core types (7-Zip 4–16, x264/zstd/SQLite 16) get a plan
  entry too, but it is an extrapolation.
- The service's results were checked against the analysis code window by window (22,139 windows,
  no differences); the check runs on the development machine only.
- **Applying a plan to running programs** (`python service/main.py apply`, Windows only) uses no
  hardware counters. Every 0.5 s it counts each job's busy threads from Windows' per-thread cycle
  counts, picks the plan entry with the nearest number of busy threads, and sets Windows' efficiency
  hint ("EcoQoS") per thread. On exit it undoes every change. To watch it decide without changing
  anything:
  `python service/main.py plan --runs zstd_t01_ zstd_t08_ --out service_logs/plan_zstd.json`, then
  `python service/main.py apply --plan service_logs/plan_zstd.json --dry-run --run zstd --cwd collect -- <full path to collect>\workloads_bin\zstd.exe -T8 -b3 -i6 workloads_data/silesia.tar`
  (needs the benchmark files from `collect/workload_setup.py`). Expected: profile `zstd:8`,
  every thread "high".
- **Energy evaluation** (`collect/eval_runner.py`, test machine only, as Administrator): runs
  fixed-work job mixes under the Windows default, the service, and the naive "mark everything
  efficient" rule. It measures package energy (SoC Watch), completion time and foreground latency
  (`collect/probe.py`). The usage is in the file's header. `python collect/eval_runner.py summarize
  --subdir <campaign>` prints the comparison table from saved results.

---

### Stage 5: live demo dashboard
`python dashboard/server.py --scale 0.15 --fake-topology --no-energy`, then open
http://localhost:8765. On a non-hybrid laptop the core layout is simulated and the service only
decides (the page says so). There are three tabs:
- **Live placement:** runs the background batch (the five Stage 4 jobs plus an I/O-bound job that
  mostly waits) under Windows default or the placement service (full speed with
  `--with-full-speed`), with live core load, the service's decisions and a run history. The service
  runs plan v2 (`service/plan_v2.json`, break-even 1.30) with `--idle-as eco`: a job too idle to
  profile goes to E-cores.
- **Model replay:** recorded runs played through Models A, B and C.
- **Results:** the measured Stage 4 campaigns.

On the test machine, start it as Administrator without the extra flags to get real placement and
SoC Watch energy. Details and the demo script: `dashboard/README.md`.

---

## 6. Where things are

| Folder / file | Contents |
|---|---|
| `collect/` | Stage 1 data collection harness (needs the test machine; for reading only) |
| `data.zip` → `data/raw/` | The collected dataset: one folder per run, each with `results.json` (counters, energy, metadata) and a per-0.5 s timeline CSV of hardware counters per thread |
| `analysis/load_dataset.py` | Loads the dataset (7-Zip from `stage1_v4_7zip`, everything else from `stage1_v4`) |
| `analysis/features.py` | The 8 features, computed separately for P-cores and E-cores because the two core types expose different hardware counters |
| `analysis/windows.py` | Cuts each thread's timeline into overlapping 2 s windows |
| `analysis/model_a.py` | Model A: autoencoder + KMeans |
| `analysis/model_b_v2.py` | Model B: comparison of all variants |
| `analysis/freeze_model_b.py` | Saves the chosen Model B |
| `analysis/model_a_figures.py` | Model A figures and report tables |
| `analysis/model_b_figures.py` | Model B comparison figures |
| `analysis/model_c.py` | Model C: labels (P/E speedup per phase, energy break-even), all variants and baselines, evaluation |
| `analysis/freeze_model_c.py` | Saved the earlier single Model C (now archived) |
| `analysis/ensemble_model_c.py` | Scores single vs averaged Model C on fresh seeds; saves the deployed 10-network refit |
| `analysis/calibrate_model_c.py` | Concurrency-correction test (rejected; record only) |
| `analysis/model_c_figures.py` | Model C figures |
| `analysis/stage4_eval.py` | Stage 4 evaluation figures and tables from the test-machine campaigns |
| `dashboard/` | Stage 5 live demo: `server.py` (web dashboard), `build_replay.py` (replay and results data) |
| `analysis/dataset_catalogue.py`, `phase_catalogue.py`, `visualize_phases.py` | Tables and figures |
| `analysis/seeding.py` | Fixed random seeds for reproducibility |
| `analysis/export_model_a.py` | Writes Model A as plain JSON (`models/phase_discovery/model.json`) for the placement service |
| `service/` | Stage 4 placement service, Python standard library only (it must run on a test machine without extra libraries). `main.py` = entry point; `pipeline.py` = counters → features → models → decision; `replay.py` = feeds recorded runs; details in `service/README.md` |
| `models/` | Trained models (`phase_discovery/` = Model A, `phase_lookahead_v2/` = Model B, `core_preference/` = Model C) |
| `results/` | All generated tables and figures |
| `models/archive_…/`, `results/archive_…/` | Earlier version of Model A/B, before the features were computed per core type (kept for comparison only) |

---

## 7. What is coming next

| Stage | Status | Will be added to this guide |
|---|---|---|
| Stage 3: Model C (P-core vs E-core preference per phase) | Done (2026-11-28) | in sections 3–5 |
| Stage 4: placement service + evaluation | In progress: service core runs on recorded data (section 3 step 6) | live mode on the test machine, evaluation results (energy and time vs Windows default) |
| Stage 5: dashboard / demo | Not started | how to launch the demo |

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError` mentioning `data/raw/...` | The dataset is not unpacked, or is one folder too deep. See [2.3](#23-unpack-the-dataset). |
| `data.zip` is only a few hundred bytes / "not a zip file" | Git LFS was not active when cloning. Run `git lfs install`, then `git lfs pull`. |
| `ModuleNotFoundError` | The virtual environment is not activated, or `pip install -r requirements-dev.txt` was not run. |
| Many `PerformanceWarning: DataFrame is highly fragmented` lines | Harmless; ignore them. |
| `UnicodeEncodeError` on Windows | Run `set PYTHONUTF8=1` (cmd) or `$env:PYTHONUTF8=1` (PowerShell) first. |
| PowerShell refuses to run `Activate.ps1` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use cmd and `.venv\Scripts\activate.bat`. |
| Numbers differ slightly from section 5 after retraining | Expected across computers and library versions (see section 4 notes). Use the committed `models/` for the reference numbers. |

---

<!--
MAINTAINERS (Dolly + assistant): keep this guide in sync with the code.
- When a stage is added: add its commands to section 4 (in run order) and section 3 if it has
  a no-training viewer, its numbers to section 5, its files to section 6, and update section 7.
- When a retrain changes numbers: update section 5 from results/ and the "Guide last updated" line.
- When a dependency is added: add it to requirements-dev.txt and the version list in 2.4.
- Every file this guide mentions must be committed (check `git ls-files`); docs/ and tests/
  are gitignored, so this guide lives at the repository root.
-->
