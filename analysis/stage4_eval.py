"""
Stage 4 evaluation: figures and tables from the test-machine campaigns (no training, no test machine).

Data (data/raw/FZA633700090_Ultra9-290HX/, written by collect/eval_runner.py):
  stage4_eval_v2          AC power, Remote Desktop disconnected, W 52 s      -> the "AC" results
  stage4_eval_v3b_battery DC power via the battery emulator (Windows battery
                          policy), disconnected, W 130 s                     -> the "battery policy" results
  stage4_eval_v1          AC, disconnected; first campaign (no unthrottled arm) -> replication table only
Not used: stage4_pilot (1 rep, connected), stage4_eval_v3_battery (window too short: slow arms truncated).
All campaigns: mix mixed_batch_probe (7-Zip 1t, zstd 1t, x264 1t, zstd 8t, sqlite 1t, fixed work, together),
5 repetitions per arm in a seeded interleaved order. See PROJECT_CONTEXT.md (2026-12-20/21).

Per run:
  energy_active = SoC Watch package energy over the window W - P_idle x (W - batch time), with P_idle
                  the median power of that campaign's idle arm (removes the idle tail after the batch).
  batch time    = time until the last job of the mix finished.
Comparisons: mean of arm / mean of baseline - 1, with a 95% Welch t interval on the difference of
means (expressed relative to the baseline mean). Two baselines: Windows default (what Windows does on
its own) and unthrottled (every job at full speed).

Outputs (results/stage4/):
  energy_vs_time.png    every arm as a point: energy vs batch time relative to Windows default,
                        AC and battery policy side by side, 95% intervals, equal energy x time curve
  p_core_share.png      share of busy CPU time on P-cores per arm (where the work actually ran)
  job_times.png         each job's time per arm (which jobs a policy slows or speeds up)
  stage4_tables.md      all numbers (per arm, comparisons vs both baselines, overhead, probe, targets)
  stage4_runs.csv       one row per run

Run:  python analysis/stage4_eval.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))
from analysis.load_dataset import DATA_ROOT
from analysis.phase_catalogue import CATEGORICAL, INK, INK_MUTED, SURFACE

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "results" / "stage4"
CAMPAIGNS = {"ac": ("stage4_eval_v2", "AC power"),
             "battery": ("stage4_eval_v3b_battery", "Battery policy (DC, emulator)"),
             "ac_v1": ("stage4_eval_v1", "AC power, first campaign")}
GRID = "#e6e5e1"
# Fixed per arm in every figure. Baselines are greys; the three policies take categorical slots 1-3
# (the scatter shows all five, and only three hues are safe there together; names are direct labels).
ARMS = [
    ("default", "Windows default", "#52514e", "o"),
    ("unthrottled", "Unthrottled (all full speed)", "#b5b4af", "s"),
    ("act", "Service (act)", CATEGORICAL[0], "D"),
    ("act_fg", "Service, foreground (act_fg)", CATEGORICAL[1], "^"),
    ("naive", "Naive: all efficient", CATEGORICAL[2], "v"),
]
ARM_LABEL = {a: l for a, l, _, _ in ARMS}
ARM_SHORT = {"default": "Windows default", "unthrottled": "Unthrottled", "act": "act", "act_fg": "act_fg",
             "naive": "Naive (all eco)", "observe": "observe", "act_cpusets": "act (CPU sets)"}
ARM_COLOR = {a: c for a, _, c, _ in ARMS}
ARM_MARK = {a: m for a, _, _, m in ARMS}
JOBS = ["7zip:1", "zstd:1", "x264:1", "zstd:8", "sqlite:1"]
JOB_LABEL = {"7zip:1": "7-Zip\n1 thread", "zstd:1": "zstd\n1 thread", "x264:1": "x264\n1 thread",
             "zstd:8": "zstd\n8 threads", "sqlite:1": "SQLite\n1 thread"}
PLAN_ACTION = {"7zip:1": "eco", "zstd:1": "eco", "x264:1": "none", "zstd:8": "high", "sqlite:1": "none"}


# ---------------------------------------------------------------------------------------- data

def load(folder: str) -> pd.DataFrame:
    rows = []
    for f in sorted((DATA_ROOT / folder).glob("*__*__r*/results.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        row = {"campaign": folder, "arm": r["arm"], "run": f.parent.name, "ok": bool(r.get("ok")),
               "window_s": r.get("window_sec"), "batch_s": r.get("makespan_sec"),
               "energy_j": (r.get("energy") or {}).get("total_j"),
               "avg_power_w": (r.get("energy") or {}).get("avg_power_w"),
               "p_share": (r.get("cpu_busy") or {}).get("p_share"),
               "probe_p99_ms": ((r.get("probe") or {}).get("lateness_ms") or {}).get("p99"),
               "probe_work_p99_ms": ((r.get("probe") or {}).get("work_ms") or {}).get("p99"),
               "service_cpu": (r.get("applier") or {}).get("applier_cpu_share_of_one_core"),
               "ac_online": (r.get("power_start") or {}).get("ac_online"),
               "power_mode": (r.get("power_start") or {}).get("power_mode")}
        for j in r.get("jobs", []):
            row["job_" + j["job"]] = j["wall_sec"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"No runs in {DATA_ROOT / folder}")
    p_idle = df.loc[df["arm"] == "idle", "avg_power_w"].median()
    df["p_idle_w"] = p_idle
    df["energy_active_j"] = df["energy_j"] - p_idle * (df["window_s"] - df["batch_s"])
    return df


def welch(x, y):
    """(change of mean x vs mean y, CI low, CI high), all relative to mean y, 95% Welch t."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    dof = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1)) if se > 0 else 1
    h = stats.t.ppf(0.975, dof) * se
    return (mx - my) / my, (mx - my - h) / my, (mx - my + h) / my


def compare(df, base):
    out = []
    b = df[(df["arm"] == base) & df["ok"]]
    for arm in [a for a in df["arm"].unique() if a not in ("idle", base)]:
        a = df[(df["arm"] == arm) & df["ok"]]
        if len(a) < 2 or len(b) < 2:
            continue
        e, el, eh = welch(a["energy_active_j"], b["energy_active_j"])
        t, tl, th = welch(a["batch_s"], b["batch_s"])
        out.append({"arm": arm, "baseline": base, "energy": e, "energy_lo": el, "energy_hi": eh,
                    "time": t, "time_lo": tl, "time_hi": th, "edp": (1 + e) * (1 + t)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------- figures

def _style(ax, title=None, grid="y"):
    ax.set_facecolor(SURFACE)
    if title:
        ax.set_title(title, color=INK, fontsize=11)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#d0cfcb")
    ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, name):
    fig.savefig(OUT_DIR / name, dpi=180, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}")


# Axis ranges per panel. AC uses a zoomed energy range because all its policies sit within a few
# percent of Windows default; the battery panel needs the full range (naive is at ~0.34).
PANEL_LIMITS = {"ac": {"x": (0.7, 1.15), "y": (0.8, 1.2)},
                "battery": {"x": (0.7, 3.2), "y": (0.0, 1.2)}}


def fig_energy_vs_time(cmp_default):
    """Identity is carried by a shared legend (colour + marker shape), not by in-plot labels: on AC
    three policies sit within ~4% of (1, 1), where any name label collides."""
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    for ax, key in zip(axes, ["ac", "battery"]):
        c = cmp_default[key].set_index("arm")
        pts = {"default": (1.0, 1.0, 0, 0, 0, 0)}
        for arm in c.index:
            r = c.loc[arm]
            pts[arm] = (1 + r["time"], 1 + r["energy"], r["time"] - r["time_lo"], r["time_hi"] - r["time"],
                        r["energy"] - r["energy_lo"], r["energy_hi"] - r["energy"])
        lim = PANEL_LIMITS[key]
        xs = np.linspace(*lim["x"], 300)
        ax.plot(xs, 1 / xs, color="#c9c8c3", lw=1.2, ls="--", zorder=1)
        ax.axhline(1, color="#d0cfcb", lw=1, zorder=0)
        ax.axvline(1, color="#d0cfcb", lw=1, zorder=0)
        for arm in [a for a, *_ in ARMS]:
            if arm not in pts:
                continue
            x, y, xl, xh, yl, yh = pts[arm]
            ax.errorbar(x, y, xerr=[[xl], [xh]], yerr=[[yl], [yh]], fmt="none", ecolor=ARM_COLOR[arm],
                        elinewidth=1.4, capsize=0, zorder=2)
            ax.scatter([x], [y], s=90, marker=ARM_MARK[arm], color=ARM_COLOR[arm], edgecolors=SURFACE,
                       linewidths=2, zorder=3)
        title = CAMPAIGNS[key][1] + ("\n(energy axis zoomed: 0.8–1.2)" if key == "ac" else "\n(full energy axis: 0–1.2)")
        _style(ax, title, grid="both")
        ax.set_xlim(*lim["x"])
        ax.set_ylim(*lim["y"])
        ax.set_xlabel("Batch time relative to Windows default\n(1 = same; > 1 = slower)", color=INK_MUTED, fontsize=9)
        ax.set_ylabel("Package energy relative to Windows default\n(1 = same; < 1 = saves energy)",
                      color=INK_MUTED, fontsize=9)
    handles = [Line2D([], [], marker=ARM_MARK[a], color=ARM_COLOR[a], markeredgecolor=SURFACE, markersize=9,
                      linestyle="none", label=ARM_SHORT[a]) for a, *_ in ARMS]
    handles.append(Line2D([], [], color="#c9c8c3", ls="--", lw=1.2, label="equal energy × time"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=6, frameon=False, fontsize=9)
    fig.suptitle("Energy vs time for each placement policy (5 runs each, 95% intervals)", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    _save(fig, "energy_vs_time.png")


def fig_p_share(runs):
    arms = [a for a, *_ in ARMS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, key in zip(axes, ["ac", "battery"]):
        df = runs[key]
        g = df[df["ok"] & df["arm"].isin(arms)].groupby("arm")["p_share"]
        means, sds = g.mean().reindex(arms), g.std().reindex(arms)
        x = np.arange(len(arms))
        ax.bar(x, means, width=0.62, color=[ARM_COLOR[a] for a in arms], edgecolor=SURFACE, linewidth=2)
        ax.errorbar(x, means, yerr=sds, fmt="none", ecolor=INK_MUTED, elinewidth=1, capsize=0)
        for xi, m, sd in zip(x, means, sds.fillna(0)):
            ax.text(xi, m + sd + 0.02, f"{m:.0%}", ha="center", fontsize=8.5, color=INK)
        ax.set_xticks(x, [ARM_SHORT[a].replace(" (", "\n(") for a in arms], fontsize=8.5)
        _style(ax, CAMPAIGNS[key][1])
    axes[0].set_ylabel("Share of busy CPU time on P-cores", color=INK_MUTED, fontsize=9)
    axes[0].set_ylim(0, 0.8)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.suptitle("Where the work ran (mean ± SD over 5 runs)", color=INK, fontsize=12)
    fig.tight_layout()
    _save(fig, "p_core_share.png")


def fig_job_times(runs):
    arms = [a for a, *_ in ARMS]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    w = 0.16
    for ax, key in zip(axes, ["ac", "battery"]):
        df = runs[key][runs[key]["ok"]]
        x = np.arange(len(JOBS))
        for k, arm in enumerate(arms):
            vals = [df.loc[df["arm"] == arm, "job_" + j].mean() for j in JOBS]
            ax.bar(x + (k - 2) * w, vals, width=w, color=ARM_COLOR[arm], edgecolor=SURFACE, linewidth=1.5,
                   label=ARM_SHORT[arm])
        ax.set_xticks(x, [f"{JOB_LABEL[j]}\nplan: {PLAN_ACTION[j]}" for j in JOBS], fontsize=8.5)
        _style(ax, CAMPAIGNS[key][1])
        ax.set_ylabel("Job time (s)", color=INK_MUTED, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.93))
    fig.suptitle("Time of each job in the mix (mean of 5 runs)", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    _save(fig, "job_times.png")


# ---------------------------------------------------------------------------------------- tables

def pct(x):
    return f"{100 * x:+.1f}%"


def num(x, fmt):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, fmt)


NOTES = {"ac": "One unthrottled run (r02) used 2,985 J for the same work and time as the other four "
               "(~2,410 J): unexplained (no extra CPU work), kept in the means; it causes the wide unthrottled "
               "intervals."}


def write_tables(runs, cmps):
    L = ["# Stage 4 evaluation: results", "",
         "Generated by `analysis/stage4_eval.py`. Mix `mixed_batch_probe` (7-Zip 1t, zstd 1t, x264 1t, zstd 8t, "
         "SQLite 1t; fixed work, run together), 5 runs per arm, Remote Desktop disconnected. Energy = package "
         "energy minus the idle tail. Intervals are 95% Welch t intervals on the difference of means.", ""]
    for key in ["ac", "battery", "ac_v1"]:
        df = runs[key]
        modes = sorted(set(df["power_mode"].dropna())) or ["not recorded"]
        acs = sorted(set(df["ac_online"].dropna())) or ["not recorded (AC power)"]
        L += [f"## {CAMPAIGNS[key][1]} (`{CAMPAIGNS[key][0]}`)", "",
              f"Idle package power {df['p_idle_w'].iloc[0]:.2f} W; window {df['window_s'].iloc[0]:.0f} s; "
              f"power mode {', '.join(map(str, modes))}; AC online {', '.join(map(str, acs))}; "
              f"runs ok {int(df['ok'].sum())}/{len(df)}." + (f" {NOTES[key]}" if key in NOTES else ""), "",
              "| Arm | Energy (J) | Batch time (s) | P-core share | Probe p99 lateness (ms) | Service CPU (% of a core) |",
              "|---|---|---|---|---|---|"]
        order = [a for a in ["default", "unthrottled", "observe", "act", "act_fg", "act_cpusets", "naive"]
                 if a in set(df["arm"])]
        for arm in order:
            d = df[(df["arm"] == arm) & df["ok"]]
            sc = d["service_cpu"].dropna()
            L.append(f"| {ARM_SHORT[arm]} | {d['energy_active_j'].mean():.0f} ± {d['energy_active_j'].std():.0f} | "
                     f"{d['batch_s'].mean():.1f} ± {d['batch_s'].std():.1f} | "
                     f"{num(d['p_share'].mean(), '.2f')} | {num(d['probe_p99_ms'].mean(), '.2f')} | "
                     f"{num(100 * sc.mean() if len(sc) else None, '.2f')} |")
        for base in ["default", "unthrottled"]:
            c = cmps[key].get(base)
            if c is None or c.empty:
                continue
            L += ["", f"Compared with **{ARM_SHORT[base]}**:", "",
                  "| Arm | Energy change [95% CI] | Batch time change [95% CI] | Energy × time |", "|---|---|---|---|"]
            for _, r in c.iterrows():
                L.append(f"| {ARM_SHORT[r['arm']]} | {pct(r['energy'])} [{pct(r['energy_lo'])}, {pct(r['energy_hi'])}] | "
                         f"{pct(r['time'])} [{pct(r['time_lo'])}, {pct(r['time_hi'])}] | {r['edp']:.2f} |")
        L.append("")
    svc = pd.concat([runs[k]["service_cpu"] for k in runs]).dropna()
    p99 = pd.concat([runs[k].loc[runs[k]["ok"], "probe_p99_ms"] for k in runs]).dropna()
    ca, cb = cmps["ac"]["default"].set_index("arm"), cmps["battery"]["default"].set_index("arm")
    L += ["## Targets (PROJECT_CONTEXT.md §9)", "",
          "| Target | Result | Met? |", "|---|---|---|",
          "| Core-type preference accuracy ≥ 80% | 89.5 ± 13.0% (Model C, held-out runs) | yes |",
          "| Phase transition prediction ≥ 60% (revised from 75%) | 68.5 ± 5.4% (Model B) | yes |",
          f"| Service overhead < 2% of one core | {100 * svc.min():.2f}–{100 * svc.max():.2f}% over {len(svc)} runs | yes |",
          f"| Foreground responsiveness (probe p99) | {p99.min():.2f}–{p99.max():.2f} ms in every arm; no regression | no regression (no reduction to show) |",
          f"| Energy −10–15% (background batch) | AC: act_fg {pct(ca.loc['act_fg', 'energy'])}, act {pct(ca.loc['act', 'energy'])}; "
          f"battery policy: act_fg {pct(cb.loc['act_fg', 'energy'])}, naive {pct(cb.loc['naive', 'energy'])} | "
          "no (only by throttling every job under the battery policy, at ~3× the time) |",
          f"| Batch time ≤ 5% slower | AC: act_fg {pct(ca.loc['act_fg', 'time'])}; battery policy: act_fg "
          f"{pct(cb.loc['act_fg', 'time'])} | AC yes, battery policy no |", ""]
    (OUT_DIR / "stage4_tables.md").write_text("\n".join(L), encoding="utf-8")
    print("  stage4_tables.md")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = {k: load(folder) for k, (folder, _) in CAMPAIGNS.items()}
    pd.concat(runs.values(), ignore_index=True).to_csv(OUT_DIR / "stage4_runs.csv", index=False)
    print("  stage4_runs.csv")
    cmps = {k: {b: compare(df, b) for b in ["default", "unthrottled"] if b in set(df["arm"])}
            for k, df in runs.items()}
    fig_energy_vs_time({k: cmps[k]["default"] for k in ["ac", "battery"]})
    fig_p_share(runs)
    fig_job_times(runs)
    write_tables(runs, cmps)
    print(f"Results in {OUT_DIR}")


if __name__ == "__main__":
    main()
