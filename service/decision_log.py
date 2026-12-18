"""
Decision log: one JSON object per line ("JSON lines"), one line per evaluated window.
Stdlib only.

Each line records what the service saw and did for one thread's 2 s window: the inputs (the
latest bin's 8 features, optionally the whole 32-value window), Model A's phase and its distance
to the nearest centroid, Model B's predicted next phase (display only), Model C's output,
preference and confidence, the activity and concurrency numbers, and the decision with its
reason. The dashboard (Stage 5) and the evaluation scripts read these files; read_log() is the
reader.
"""

import json
from pathlib import Path


class DecisionLog:
    def __init__(self, path=None, log_window: bool = False):
        """path=None: keep nothing (records are still returned by Pipeline.step)."""
        self.log_window = log_window
        self.n = 0
        self._f = None
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self._f = open(path, "w", encoding="utf-8")

    def write(self, record: dict):
        self.n += 1
        if self._f is None:
            return
        rec = record if self.log_window else {k: v for k, v in record.items() if k != "window"}
        self._f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def flush(self):
        if self._f is not None:
            self._f.flush()

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None


def read_log(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
