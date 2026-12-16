"""Route job runner – runs the LALSOT route pipeline stages on this PC (GPU) one job at a time.

Start it with tools\\route\\ROUTE_RUNNER.bat. It watches tools\\route\\jobs\\ for <name>.json job files
({"stage": "...", "params": {...}}), runs each once with route_pipeline.py (re-loaded for every job, so an
updated pipeline file is used at once) and writes <name>.status.json + route_log.txt next to it.
Only the stages defined in route_pipeline.py can run. Close the window (or add a job with stage "stop")
to end it; it also ends by itself after 12 idle hours.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_ROOT = HERE.parents[1]                 # ...\VisionTrackStudio
JOBS = HERE / "jobs"
LOG = HERE / "route_log.txt"
IDLE_LIMIT = 12 * 3600

sys.path.insert(0, str(APP_ROOT))
sys.path.insert(0, str(HERE))
os.chdir(APP_ROOT)


def log(msg: str):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


class Job:
    def __init__(self, path: Path):
        self.path = path
        self.name = path.stem
        self.status_path = path.with_name(self.name + ".status.json")
        self.state = {"job": self.name, "state": "running", "progress": 0, "total": 0, "message": "starting",
                      "started": time.strftime("%Y-%m-%d %H:%M:%S"), "updated": time.time(), "result": None}
        self._last = 0.0

    def write(self, force=False):
        now = time.time()
        if not force and now - self._last < 2.0:
            return
        self._last = now
        self.state["updated"] = now
        tmp = self.status_path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(self.state, indent=1, default=str), encoding="utf-8")
            os.replace(tmp, self.status_path)
        except Exception:
            pass

    # used by the pipeline
    def report(self, i, n=0, msg=""):
        self.state.update(progress=i, total=n, message=str(msg))
        self.write()

    def log(self, msg):
        log(f"[{self.name}] {msg}")
        self.state["message"] = str(msg)
        self.write()

    @property
    def stop_requested(self) -> bool:
        return (JOBS / "STOP").exists() or (JOBS / f"{self.name}.cancel").exists()


def main():
    JOBS.mkdir(parents=True, exist_ok=True)
    lock = HERE / "runner.lock"
    lock.write_text(str(os.getpid()), encoding="utf-8")
    (JOBS / "STOP").unlink(missing_ok=True)
    log(f"Route runner started (python {sys.version.split()[0]}, app {APP_ROOT})")
    last_work = time.time()
    try:
        while True:
            hb = HERE / "runner_heartbeat.txt"
            try:
                hb.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
            except Exception:
                pass
            todo = sorted(p for p in JOBS.glob("*.json") if not p.name.endswith(".status.json")
                          and not p.with_name(p.stem + ".status.json").exists())
            if not todo:
                if time.time() - last_work > IDLE_LIMIT or (JOBS / "STOP").exists():
                    log("Runner idle – exiting")
                    break
                time.sleep(5)
                continue
            jp = todo[0]
            job = Job(jp)
            try:
                spec = json.loads(jp.read_text(encoding="utf-8"))
            except Exception as e:
                job.state.update(state="failed", message=f"bad job file: {e}")
                job.write(True)
                continue
            stage = spec.get("stage", "")
            if stage == "stop":
                job.state.update(state="done", message="runner stopped")
                job.write(True)
                log("Stop job received")
                break
            log(f"=== job {job.name}: stage {stage}")
            job.write(True)
            t0 = time.time()
            try:
                import route_pipeline

                importlib.reload(route_pipeline)
                fn = route_pipeline.STAGES.get(stage)
                if fn is None:
                    raise ValueError(f"unknown stage {stage!r}")
                res = fn(job, **(spec.get("params") or {}))
                job.state.update(state="done", result=res, message="done", elapsed=round(time.time() - t0, 1))
                log(f"=== job {job.name} done in {time.time() - t0:.0f}s")
            except Exception as e:
                tb = traceback.format_exc()
                job.state.update(state="failed", message=f"{type(e).__name__}: {e}", trace=tb[-6000:],
                                 elapsed=round(time.time() - t0, 1))
                log(f"=== job {job.name} FAILED: {e}\n{tb}")
            job.write(True)
            last_work = time.time()
    finally:
        try:
            lock.unlink(missing_ok=True)
        except Exception:
            pass


if __name__ == "__main__":
    main()
