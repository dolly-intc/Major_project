"""
Placement policy: decide, per window, whether to change a thread's placement. Stdlib only.

What the actions mean (the actuator applies them; see actuate.py):
  "eco"   Model C confidently prefers an E-core: mark the thread as efficiency work (Windows
          "EcoQoS" power throttling), which steers it to E-cores together with Thread Director.
  "high"  Model C confidently prefers a P-core: explicitly clear power throttling (high QoS),
          so Windows does not demote it.
  "none"  leave the thread as it is.

A thread is acted on only if ALL of these hold (checked in this order; the first that fails is
logged as the reason):
  1. its process is on the allowlist (background jobs of applications Model C was trained on;
     unseen applications score 57.6%, near chance);
  2. the window is active (>= 0.5 G reference cycles per second; idle windows say nothing);
  3. the window is in distribution: its embedding is no farther from the nearest Model A centroid
     than the 99th percentile seen in training (models/phase_discovery/model.json "ood_gate");
  4. Model C is confident: |output - log(tau)| >= margin. Below it the window is "neutral"
     (either core costs about the same energy) and is left to Windows. At margin 0.05 the
     model acts on 55% of decisive windows at 96.9% accuracy (PROJECT_CONTEXT.md §3);
  5. the wanted action differs from the one already applied;
  6. at least min_dwell_sec has passed since the thread's last move (anti-thrashing).

Model B is DISPLAY ONLY (student's decision 2026-11-30): its prediction is logged and shown on
the dashboard, but nothing here reads it. This deviates from the settled "predict, don't react"
decision (PROJECT_CONTEXT.md §5) and the report must say so.
"""

DEFAULT_MARGIN = 0.05
DEFAULT_MIN_DWELL_SEC = 4.0


class PolicyConfig:
    def __init__(self, margin: float = DEFAULT_MARGIN, min_dwell_sec: float = DEFAULT_MIN_DWELL_SEC,
                 allowlist=()):
        """allowlist: process names (case-insensitive, with or without .exe); "*" allows all."""
        self.margin = margin
        self.min_dwell_sec = min_dwell_sec
        self.allow_all = "*" in allowlist
        self.allowlist = {_norm(n) for n in allowlist if n != "*"}

    def allowed(self, process_name: str) -> bool:
        return self.allow_all or _norm(process_name or "") in self.allowlist


def _norm(name: str) -> str:
    name = name.lower()
    return name[:-4] if name.endswith(".exe") else name


def preference(out: float, log_tau: float):
    """('P' or 'E', confidence). Prefer P if the predicted log speedup is above log(tau)."""
    return ("P" if out > log_tau else "E"), abs(out - log_tau)


def decide(cfg: PolicyConfig, thread, *, active: bool, ood: bool, out: float, log_tau: float, now: float):
    """Return (action, reason). `thread` is a state.ThreadState (reads .applied, .last_move)."""
    pref, conf = preference(out, log_tau)
    if not cfg.allowed(thread.process_name):
        return "none", "not_allowlisted"
    if not active:
        return "none", "inactive"
    if ood:
        return "none", "out_of_distribution"
    if conf < cfg.margin:
        return "none", "low_confidence"
    wanted = "eco" if pref == "E" else "high"
    if thread.applied == wanted:
        return "none", "already_applied"
    if thread.last_move is not None and now - thread.last_move < cfg.min_dwell_sec:
        return "none", "min_dwell"
    return wanted, "act"


def would_act(cfg: PolicyConfig, *, active: bool, ood: bool, out: float, log_tau: float) -> bool:
    """Stateless part of decide() (gates 2-4), for the parity test and dashboards."""
    return active and not ood and preference(out, log_tau)[1] >= cfg.margin
