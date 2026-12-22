"""
Live demo dashboard server (Stage 5). Standard library only: runs on the test machine.

Open http://localhost:8765 after starting it. Three tabs:
  Live placement   runs the real background batch (collect/eval_runner.py jobs, fixed work) under
                   one policy at a time and shows, every 0.5 s, the load on each of the 24 cores,
                   the share of work on P-cores, each job's progress and the placement service's
                   decisions. After each run: batch time and package energy (SoC Watch).
  Model replay     recorded Stage 1 runs replayed through the frozen models (dashboard/replay/,
                   built by dashboard/build_replay.py). Labelled as recorded data.
  Results          the measured Stage 4 campaigns (dashboard/results.json, static/figures/).

Policies (one per live run):
  default   Windows default: no placement service.
  service   the placement service with plan v2 (service/plan_v2.json): the trained models'
            per-job decisions with the package-level break-even 1.30 measured in Stage 4. Jobs
            that gain too little from a P-core go to E-cores at full clock (CPU sets), all others
            stay at full speed (--mechanism cpusets_fast --none-as high). The idle rule
            (--idle-as eco) sends a job that is almost never busy (too idle for the models to
            profile, here the I/O job) to E-cores.

The batch: the five fixed-work jobs of the Stage 4 campaigns (eval_runner MIXES["mixed_batch"]) plus
one job that mostly waits (io:1, the Stage 1 "io" micro-benchmark with fixed work). The sixth job was
added for the dashboard on 2026-12-22 and was never part of a measured campaign.
  full      every thread explicitly at full speed (--override high). Live button hidden unless
            --with-full-speed; the measured 5-run full-speed baseline is always in the Results tab.

The batch is started without windows (CREATE_NO_WINDOW), as real background work. Windows treats
work with no foreground window as background and throttles it (Stage 4: 33% of busy time on
P-cores vs 61% unthrottled); the core map shows whether it does.

Usage (repository root; as Administrator on the test machine, so SoC Watch can measure energy):
  python dashboard/server.py
  python dashboard/server.py --scale 0.15 --fake-topology     # dev laptop: short jobs, no hybrid CPU
"""

import argparse
import ctypes
import json
import math
import mimetypes
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DASH = Path(__file__).resolve().parent
ROOT = DASH.parent
COLLECT = ROOT / "collect"
SERVICE = ROOT / "service"
STATIC = DASH / "static"
sys.path.insert(0, str(COLLECT))

import energy  # noqa: E402  (collect/)
import eval_runner as er  # noqa: E402  (collect/)

CREATE_NO_WINDOW = 0x08000000
BATCH = er.MIXES["mixed_batch"]["jobs"] + ["io:1"]      # Stage 4 batch + one mostly-waiting job
PLAN = SERVICE / "plan_v2.json"
POLICIES = {
    "default": {"label": "Windows default", "applier": None,
                "explain": "No placement service: Windows decides where every thread runs."},
    "service": {"label": "Placement service", "applier": ["--plan", str(PLAN), "--mechanism", "cpusets_fast",
                                                          "--none-as", "high", "--idle-as", "eco"],
                "explain": "The trained models' decisions: jobs that gain too little from a P-core go to "
                           "E-cores at full clock; jobs that mostly wait go to E-cores (idle rule); all "
                           "others run at full speed."},
    "full": {"label": "Full speed", "applier": ["--override", "high"],
             "explain": "Every thread explicitly at full speed (no model)."},
}


class Demo:
    def __init__(self, args):
        self.args = args
        if args.scale != 1.0:
            er.JOBS.clear()
            er.JOBS.update(er.make_jobs(args.scale))
        self.jobs = list(BATCH)
        self.topo, self.fake_topo = er.get_topology_or_none(), False
        n = os.cpu_count() or 8
        if self.topo is None:
            if not args.fake_topology:
                raise SystemExit("Not a hybrid CPU (core_topology failed). On the dev laptop use --fake-topology.")
            self.topo, self.fake_topo = {"p_cores": list(range(n // 3)), "e_cores": list(range(n // 3, n))}, True
        self.admin = er.is_admin()
        self.energy_ok = (not args.no_energy) and self.admin and os.path.exists(energy.SOCWATCH_PATH)
        self.plan = json.loads(PLAN.read_text(encoding="utf-8"))
        self.lock = threading.Lock()
        self.run = None
        self.history = []
        self.cores = {}
        self._last_busy, self._last_t = er.cpu_busy(), time.perf_counter()
        threading.Thread(target=self._sample_cores, daemon=True).start()

    # -- static description ---------------------------------------------------------------------
    def job_info(self, job):
        proc, threads = er.JOBS[job]["process"], job.split(":")[1]
        prof = self.plan["processes"].get(proc, {}).get(f"{proc}:{threads}")
        out = mean_out = None
        if prof:
            mean_out = prof.get("mean_model_c_out")
            out = {"action": prof["action"], "why": prof["why"], "idle_rule": prof["why"] == "no_usable_windows",
                   "speedup": round(math.exp(mean_out), 2) if mean_out is not None else None,
                   "decisive_share": prof.get("decisive_share")}
        return {"job": job, "process": proc, "threads": int(threads), "plan": out}

    def config(self):
        shown = [k for k in POLICIES if k != "full" or self.args.with_full_speed]
        return {"policies": {k: {"label": POLICIES[k]["label"], "explain": POLICIES[k]["explain"]} for k in shown},
                "p_cores": self.topo["p_cores"], "e_cores": self.topo["e_cores"], "fake_topology": self.fake_topo,
                "jobs": [self.job_info(j) for j in self.jobs], "tau": self.plan["tau"],
                "energy": self.energy_ok, "admin": self.admin, "window_sec": self.args.window,
                "scale": self.args.scale, "service_dry_run": self.fake_topo}

    # -- live core load -------------------------------------------------------------------------
    def _sample_cores(self):
        while True:
            time.sleep(0.5)
            b, t = er.cpu_busy(), time.perf_counter()
            if b and self._last_busy:
                dt = (t - self._last_t) * 1e7
                self.cores = {i: max(0.0, min(1.0, (y - x) / dt)) for i, (x, y) in enumerate(zip(self._last_busy, b))}
            self._last_busy, self._last_t = b, t

    def state(self):
        with self.lock:
            run = dict(self.run) if self.run else None
        if run and run["status"] == "running":
            run["elapsed"] = round(time.perf_counter() - run["_t0"], 1)
            run["service"] = self._service_view(run)
        p = sum(self.cores.get(c, 0) for c in self.topo["p_cores"])
        e = sum(self.cores.get(c, 0) for c in self.topo["e_cores"])
        if run and run.get("status") == "running" and run.get("_b0"):
            split = er.busy_split(run["_b0"], er.cpu_busy(), self.topo) or {}
            run["p_share_so_far"] = split.get("p_share")
        if run:
            run = {k: v for k, v in run.items() if not k.startswith("_")}
        return {"cores": {str(k): round(v, 3) for k, v in self.cores.items()},
                "p_busy": round(p, 2), "e_busy": round(e, 2),
                "p_share_now": round(p / (p + e), 3) if p + e > 0.3 else None,
                "run": run, "history": self.history}

    def _service_view(self, run):
        """Latest decision per job from the applier's log (states of its threads)."""
        log = run.get("_applier_log")
        if not log or not os.path.exists(log):
            return None
        latest = {}
        try:
            with open(log, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    latest[r["root_pid"]] = {"states": r["states"], "profile": r["profile"], "reason": r["reason"]}
        except OSError:
            return None
        return {str(pid): v for pid, v in latest.items()}

    # -- one live run ---------------------------------------------------------------------------
    def start(self, policy):
        if policy not in POLICIES:
            return False, f"unknown policy {policy}"
        with self.lock:
            if self.run and self.run["status"] in ("running", "measuring_energy"):
                return False, "a run is still in progress"
            self.run = {"policy": policy, "label": POLICIES[policy]["label"], "status": "starting",
                        "started": datetime.now().strftime("%H:%M:%S"), "jobs": []}
        threading.Thread(target=self._run, args=(policy,), daemon=True).start()
        return True, "started"

    def _launch(self, job, run_dir):
        argv = list(er.JOBS[job]["argv"])
        if argv[0].startswith("workloads_bin/"):
            argv[0] = str(COLLECT / argv[0])
        err = open(run_dir / f"stderr_{job.replace(':', '_t')}.txt", "wb")
        p = subprocess.Popen(argv, cwd=str(COLLECT), stdout=subprocess.DEVNULL, stderr=err,
                             creationflags=CREATE_NO_WINDOW)
        err.close()
        return p

    def _run(self, policy):
        run_dir = DASH / "runs" / f"{datetime.now():%Y%m%d_%H%M%S}_{policy}"
        run_dir.mkdir(parents=True, exist_ok=True)
        window = self.args.window
        soc = None
        try:
            if self.energy_ok:
                soc = energy.collect_background(int(window), str(run_dir / "energy"))
                time.sleep(1.0)
            b0, t0 = er.cpu_busy(), time.perf_counter()
            procs = [(j, self._launch(j, run_dir), time.perf_counter()) for j in self.jobs]
            applier_log = run_dir / "applier.jsonl"
            applier = None
            if POLICIES[policy]["applier"]:
                cmd = [sys.executable, str(SERVICE / "main.py"), "apply", "--out", str(applier_log),
                       "--summary-out", str(run_dir / "applier_summary.json")]
                for j, p, _ in procs:
                    cmd += ["--job", f"{p.pid}:{er.JOBS[j]['process']}"]
                extra = list(POLICIES[policy]["applier"])
                if self.fake_topo:
                    # Dev laptop (no E-cores, no CPU sets for them): decisions only, nothing applied.
                    if "--mechanism" in extra:
                        i = extra.index("--mechanism")
                        del extra[i:i + 2]
                    extra.append("--dry-run")
                cmd += extra
                with open(run_dir / "applier_stdout.txt", "w") as out:
                    applier = subprocess.Popen(cmd, cwd=str(SERVICE), stdout=out, stderr=subprocess.STDOUT,
                                               creationflags=CREATE_NO_WINDOW)
            with self.lock:
                self.run.update({"status": "running", "_t0": t0, "_b0": b0, "_applier_log": str(applier_log),
                                 "jobs": [{"job": j, "pid": p.pid, "process": er.JOBS[j]["process"], "end": None}
                                          for j, p, _ in procs]})
            ends = {}
            while len(ends) < len(procs):
                for k, (j, p, ts) in enumerate(procs):
                    if k not in ends and p.poll() is not None:
                        ends[k] = time.perf_counter() - ts
                        with self.lock:
                            self.run["jobs"][k]["end"] = round(ends[k], 1)
                            self.run["jobs"][k]["returncode"] = p.returncode
                time.sleep(0.1)
            batch = time.perf_counter() - t0
            split = er.busy_split(b0, er.cpu_busy(), self.topo)
            service = None
            if applier is not None:
                try:
                    applier.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    applier.terminate()
                try:
                    service = json.loads((run_dir / "applier_summary.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    service = None
            with self.lock:
                self.run.update({"status": "measuring_energy" if soc else "done", "batch_s": round(batch, 1),
                                 "p_share": (split or {}).get("p_share"), "elapsed": round(batch, 1),
                                 "service": self._service_view(self.run)})
            result = {"policy": policy, "label": POLICIES[policy]["label"], "time": self.run["started"],
                      "batch_s": round(batch, 1), "p_share": (split or {}).get("p_share"),
                      "jobs": {j["job"]: j["end"] for j in self.run["jobs"]},
                      "service_cpu": (service or {}).get("applier_cpu_share_of_one_core"),
                      "energy_j": None, "avg_power_w": None, "window_sec": window if soc else None,
                      "energy_truncated": bool(soc and batch > window - 1)}
            if soc is not None:
                soc.wait(timeout=window + 180)
                try:
                    e = energy.parse_output_dir(str(run_dir / "energy"))
                    result["energy_j"] = round(e.get("total_energy_mj", 0) / 1000, 1)
                    result["avg_power_w"] = round(e.get("avg_power_mw", 0) / 1000, 1)
                except Exception as exc:
                    result["energy_error"] = repr(exc)
                for f in (run_dir / "energy").glob("*.etl"):
                    f.unlink()
            (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            with self.lock:
                self.history.append(result)
                self.run["status"] = "done"
                self.run["result"] = result
        except Exception as exc:
            with self.lock:
                self.run["status"] = "error"
                self.run["error"] = repr(exc)


def make_handler(demo):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _file(self, path):
            try:
                path = path.resolve()
                if not (str(path).startswith(str(DASH)) and path.is_file()):
                    return self._send(404, {"error": "not found"})
                ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
                self._send(200, path.read_bytes(), ctype)
            except OSError:
                self._send(404, {"error": "not found"})

        def do_GET(self):
            p = self.path.split("?")[0]
            if p in ("/", "/index.html"):
                return self._file(STATIC / "index.html")
            if p.startswith("/static/"):
                return self._file(STATIC / p[len("/static/"):])
            if p == "/api/config":
                return self._send(200, demo.config())
            if p == "/api/state":
                return self._send(200, demo.state())
            if p == "/api/results":
                return self._file(DASH / "results.json")
            if p == "/api/replay":
                return self._file(DASH / "replay" / "index.json")
            if p.startswith("/api/replay/"):
                name = p.rsplit("/", 1)[1]
                if not all(c.isalnum() or c == "_" for c in name):
                    return self._send(400, {"error": "bad name"})
                return self._file(DASH / "replay" / f"{name}.json")
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path == "/api/run":
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(n) or b"{}")
                except ValueError:
                    return self._send(400, {"error": "bad json"})
                ok, msg = demo.start(body.get("policy"))
                return self._send(200 if ok else 409, {"ok": ok, "message": msg})
            self._send(404, {"error": "not found"})

    return H


def main():
    ap = argparse.ArgumentParser(description="Stage 5 live demo dashboard")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--window", type=float, default=52.0, help="energy window per run, s (Stage 4 AC: 52)")
    ap.add_argument("--scale", type=float, default=1.0, help="shrink the jobs (dev laptop only)")
    ap.add_argument("--fake-topology", action="store_true", help="dev laptop: pretend a third of the CPUs are P-cores")
    ap.add_argument("--no-energy", action="store_true", help="skip SoC Watch")
    ap.add_argument("--with-full-speed", action="store_true",
                    help="also show the 'Full speed' live button (hidden by default; the measured full-speed "
                         "baseline is always in the Results tab)")
    args = ap.parse_args()
    missing = [a for j in BATCH for a in er.JOBS[j]["argv"]
               if a.startswith(("workloads_bin/", "workloads_data/")) and not (COLLECT / a).exists()]
    if missing:
        raise SystemExit(f"Missing benchmark inputs (collect/workload_setup.py): {sorted(set(missing))}")
    demo = Demo(args)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(demo))
    print(f"Dashboard: http://localhost:{args.port}   (energy: {'on' if demo.energy_ok else 'off'}"
          f"{'; simulated core layout' if demo.fake_topo else ''})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
