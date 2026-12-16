"""Training worker – runs in a separate process so the UI never freezes.

Launched as:  python main.py --train-worker <config.json>
Emits machine-readable progress lines on stdout:  @@EVT {"event": ..., ...}
Stop gracefully by creating the file given in config["stop_file"].
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from pathlib import Path


def emit(event: str, **kw):
    try:
        sys.stdout.write("\n@@EVT " + json.dumps({"event": event, **kw}, default=str) + "\n")
        sys.stdout.flush()
    except Exception:
        pass


def _f(v):
    try:
        v = float(v)
        return None if math.isnan(v) or math.isinf(v) else round(v, 5)
    except Exception:
        return None


def run(cfg_path: str) -> int:
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    stop_file = Path(cfg["stop_file"])
    stop_file.unlink(missing_ok=True)
    emit("status", message="Loading training engine…")
    try:
        from ultralytics import YOLO
        from ultralytics.utils import SETTINGS as U

        if cfg.get("weights_dir"):
            try:
                U.update({"weights_dir": cfg["weights_dir"]})
            except Exception:
                pass
    except Exception as e:
        emit("error", message=f"Could not import ultralytics: {e}", trace=traceback.format_exc())
        return 2

    state = {"batch": 0, "nb": 0, "t_epoch": time.time(), "t_start": time.time(), "last_emit": 0.0}

    def on_train_start(trainer):
        state["t_start"] = time.time()
        try:
            state["nb"] = len(trainer.train_loader)
        except Exception:
            state["nb"] = 0
        emit("start", epochs=trainer.epochs, device=str(trainer.device), batches=state["nb"],
             save_dir=str(trainer.save_dir), start_epoch=getattr(trainer, "start_epoch", 0))

    def on_train_epoch_start(trainer):
        state["batch"] = 0
        state["t_epoch"] = time.time()

    def on_train_batch_end(trainer):
        state["batch"] += 1
        now = time.time()
        if stop_file.exists():
            trainer.stop = True
            emit("status", message="Stopping after this step…")
        if now - state["last_emit"] > 0.4 or state["batch"] == state["nb"]:
            state["last_emit"] = now
            losses = {}
            try:
                tl = trainer.tloss
                if isinstance(tl, dict):
                    losses = {k: _f(v) for k, v in tl.items()}
                else:
                    vals = tl.tolist() if hasattr(tl, "tolist") else [float(tl)]
                    if not isinstance(vals, list):
                        vals = [vals]
                    losses = {n: _f(v) for n, v in zip(trainer.loss_names, vals)}
            except Exception:
                pass
            emit("batch", epoch=trainer.epoch + 1, epochs=trainer.epochs, batch=state["batch"], batches=state["nb"],
                 losses=losses, elapsed=round(now - state["t_start"], 1))

    def on_fit_epoch_end(trainer):
        metrics = {k: _f(v) for k, v in (trainer.metrics or {}).items()}
        try:
            tl = trainer.label_loss_items(trainer.tloss, prefix="train")
            metrics.update({k: _f(v) for k, v in tl.items()})
        except Exception:
            pass
        try:
            metrics.update({k: _f(v) for k, v in trainer.lr.items()})
        except Exception:
            pass
        emit("epoch", epoch=trainer.epoch + 1, epochs=trainer.epochs, metrics=metrics,
             fitness=_f(getattr(trainer, "fitness", None)), best_fitness=_f(getattr(trainer, "best_fitness", None)),
             epoch_time=round(time.time() - state["t_epoch"], 1), elapsed=round(time.time() - state["t_start"], 1))
        if stop_file.exists():
            trainer.stop = True

    try:
        model = YOLO(cfg["model"])
        if cfg.get("model_yaml_task_weights"):
            model = model.load(cfg["model_yaml_task_weights"])
        model.add_callback("on_train_start", on_train_start)
        model.add_callback("on_train_epoch_start", on_train_epoch_start)
        model.add_callback("on_train_batch_end", on_train_batch_end)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        args = dict(cfg["args"])
        emit("status", message="Preparing dataset & model…")
        model.train(**args)
        trainer = model.trainer
        best = Path(trainer.best) if trainer and Path(trainer.best).exists() else None
        last = Path(trainer.last) if trainer and Path(trainer.last).exists() else None
        final = {}
        try:
            final = {k: _f(v) for k, v in (trainer.metrics or {}).items()}
        except Exception:
            pass
        emit("done", best=str(best or last or ""), last=str(last or ""), save_dir=str(trainer.save_dir),
             metrics=final, stopped=bool(stop_file.exists()), elapsed=round(time.time() - state["t_start"], 1))
        return 0
    except KeyboardInterrupt:
        emit("error", message="Training interrupted")
        return 1
    except Exception as e:
        emit("error", message=str(e), trace=traceback.format_exc())
        return 1
    finally:
        try:
            stop_file.unlink(missing_ok=True)
        except Exception:
            pass


if __name__ == "__main__":  # pragma: no cover
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.exit(run(sys.argv[1]))
