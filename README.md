# Learning Workload Behaviour Patterns for Energy-Efficient Thread Placement on Hybrid CPUs

Master's thesis project, September 2026 – February 2027.

Modern Intel laptop chips have two kinds of CPU core: **P-cores** (fast, power-hungry) and
**E-cores** (slower, cheaper to run). This project learns each thread's behaviour from hardware
performance counters (an autoencoder finds behaviour phases, a sequence model predicts the next
phase, and a regression model predicts whether a P-core is worth its extra power) and builds a
user-space Windows service that places background threads accordingly. The service was evaluated
against the Windows scheduler on an Intel Core Ultra 9 290HX Plus (8 P-cores + 16 E-cores).

**To reproduce the results, follow [`HOW_TO_RUN.md`](HOW_TO_RUN.md).** It lists every command,
what it produces, and the numbers to expect.

## Main results

| | Result |
|---|---|
| Core-type preference (Model C), held-out runs | 89.5 ± 13.0% (target ≥ 80%); hand-written rules 47–55% |
| Next-phase prediction (Model B), transition recall | 68.5 ± 5.4% (target ≥ 60%) |
| Placement service overhead | 0.6–1.5% of one core |
| Energy, background batch on AC power | every placement within a few % of Windows; the service makes the batch 9% faster at equal energy |
| Energy under Windows' battery policy | throttling every job saves 66% energy at ~3× the time; throttling only some threads saves 6–8% |

On this processor, energy is decided at the package level rather than per thread; see
`results/stage4/` and `HOW_TO_RUN.md` §5.

## Two machines

| | Test machine (remote, over Remote Desktop) | Dev machine |
|---|---|---|
| Hardware | Core Ultra 9 290HX Plus, 8 P + 16 E cores | ordinary laptop, not hybrid |
| Python | 3.10, **standard library only** (no internet, no pip) | 3.14, full scientific stack |
| Tools | Intel VTune Profiler, Intel SoC Watch | PyTorch, scikit-learn, pandas, matplotlib |
| Used for | data collection (Stage 1), evaluation (Stage 4) | modelling and analysis (Stages 2–3), figures |

Because files are copied to the test machine by hand, `collect/` and `service/` each import only
the Python standard library and nothing from outside their own folder.

## Layout

```
HOW_TO_RUN.md    Reproduction guide: setup, commands, expected results
collect/         Test machine, stdlib only: data collection, benchmarks, evaluation runner
service/         Test machine, stdlib only: placement service (models re-implemented in plain Python)
analysis/        Dev machine: features, Models A/B/C, evaluation, figures
models/          Trained models (PyTorch + plain-JSON copies used by service/)
results/         Figures and tables for the thesis
dashboard/       Live demonstration (Stage 5)
data.zip         The measured dataset (Git LFS); unzip at the repository root to get data/
```
