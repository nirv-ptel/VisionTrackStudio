"""Self-test of the packaged software.

    "VisionTrack Worker.exe" --selftest report.txt      (packaged)
    python main.py --selftest report.txt                (from source)

Runs every engine part the app depends on inside the build – libraries, video reading, YOLO detection,
the railway starter model, YOLOE text prompts (CLIP), SAM, tracking outlines, ByteTrack tracking, Excel export, a short
training run through the real training-worker process, and building all GUI pages – and writes a
PASS/FAIL report. Exit code 0 means everything passed.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path


def run(report_path: str) -> int:
    report = Path(report_path).resolve()
    report.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    passed: dict[str, bool] = {}
    tmp = Path(tempfile.mkdtemp(prefix="vts_selftest_"))
    ctx: dict = {}

    def log(msg: str = ""):
        lines.append(msg)
        try:
            print(msg, flush=True)
        except Exception:
            pass
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def step(name: str, fn):
        t = time.time()
        try:
            info = fn()
            passed[name] = True
            log(f"PASS  {name:<20} {time.time() - t:6.1f}s  {info or ''}")
        except Exception as e:  # keep going: report every part
            passed[name] = False
            log(f"FAIL  {name:<20} {time.time() - t:6.1f}s  {type(e).__name__}: {e}")
            log("      " + traceback.format_exc().rstrip().replace("\n", "\n      "))

    from .config import APP_DIR, APP_NAME, APP_VERSION, DATA_DIR, SETTINGS

    log(f"{APP_NAME} {APP_VERSION} self-test   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"frozen={bool(getattr(sys, 'frozen', False))}  python={platform.python_version()}  "
        f"os={platform.platform()}  cpu_count={os.cpu_count()}")
    log(f"app folder:  {APP_DIR}")
    log(f"data folder: {DATA_DIR}")
    log("")

    # 1 ------------------------------------------------------------------ libraries
    def libraries():
        import importlib

        vers = [f"python {platform.python_version()}"]
        for mod in ("torch", "torchvision", "ultralytics", "cv2", "numpy", "PIL", "PySide6", "clip", "lap",
                    "openpyxl", "qtawesome", "pyqtgraph"):
            m = importlib.import_module(mod)          # required: a missing one fails this step
            vers.append(f"{mod} {getattr(m, '__version__', '?')}")
        for mod in ("polars", "matplotlib", "yaml", "psutil"):   # used by some Ultralytics versions only
            try:
                m = importlib.import_module(mod)
                vers.append(f"{mod} {getattr(m, '__version__', '?')}")
            except ImportError:
                vers.append(f"{mod} (not installed)")
        return ", ".join(vers)

    step("libraries", libraries)

    # 2 ------------------------------------------------------------------ video + images
    def video():
        import cv2
        import numpy as np

        frames = []
        src = APP_DIR / "samples" / "demo_video.mp4"
        if src.exists():
            cap = cv2.VideoCapture(str(src))
            while len(frames) < 12:
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(f)
            cap.release()
        note = f"{len(frames)} frames from {src.name}"
        if not frames:  # samples not shipped – synthetic frames keep the other tests meaningful
            rng = np.random.default_rng(0)
            frames = [rng.integers(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(12)]
            note = "synthetic frames (samples\\demo_video.mp4 not found)"
        ctx["frames"] = frames
        ctx["image"] = str(tmp / "frame.jpg")
        if not cv2.imwrite(ctx["image"], frames[0]):
            raise RuntimeError("cv2.imwrite failed")
        return note

    step("video read", video)

    from .ai.engine import ENGINE

    # 3 ------------------------------------------------------------------ YOLO
    def yolo():
        m = ENGINE.get_yolo("yolo26n.pt")
        r = m.predict(ctx["image"], imgsz=640, conf=0.25, device="cpu", verbose=False)[0]
        return f"{len(r.boxes)} boxes · weights {ENGINE.ensure_weight('yolo26n.pt')}"

    step("YOLO detect", yolo)

    def gpu():
        import torch

        info = ENGINE.torch_info()
        build = torch.version.cuda
        parts = [f"CUDA {build} build" if build else
                 f"ROCm {info['hip_build']} build" if info.get("hip_build") else
                 "Intel XPU build" if info.get("xpu_build") else "CPU-only build"]
        if build:
            flags = getattr(torch._C, "_cuda_getArchFlags", lambda: "")()
            if flags:
                parts.append(f"GPU archs {flags}")
            parts.append(f"cuDNN {torch.backends.cudnn.version()}")   # loads cuDNN: fails if its DLLs are missing
        if info.get("cuda"):
            from ultralytics import YOLO

            m = YOLO(ENGINE.ensure_weight("yolo26n.pt"))
            r = m.predict(ctx["image"], imgsz=640, device=ENGINE.gpu_device(), verbose=False)[0]
            parts.append(f"ran on {info['gpu']} via {info['backend']}"
                         + (f" ({info['vram']} GB)" if info.get("vram") else "") + f": {len(r.boxes)} boxes")
        else:
            parts.append("no usable GPU → CPU" + (f" ({info['gpu_problem']})" if info.get("gpu_problem") else ""))
        from .ai.engine import _nvidia_details, _windows_gpu_names

        names = _windows_gpu_names()
        if names:
            parts.append("graphics: " + ", ".join(names))
        nv = _nvidia_details()
        if nv.get("gpus"):
            parts.append("NVIDIA driver " + str(nv.get("driver")) + ": " +
                         ", ".join(f"{g['name']} (compute {g['cc']})" for g in nv["gpus"]))
        return " · ".join(parts)

    step("GPU", gpu)

    def starter():
        p = APP_DIR / "samples" / "railview_starter_model.pt"
        if not p.exists():
            return "skipped (samples\\railview_starter_model.pt not shipped)"
        names = ENGINE.model_class_names(str(p))
        m = ENGINE.get_yolo(str(p))
        r = m.predict(ctx["image"], imgsz=ENGINE.model_imgsz(str(p)), conf=0.25, device="cpu", verbose=False)[0]
        return f"{len(r.boxes)} boxes · classes {names}"

    step("railway model", starter)

    # 4 ------------------------------------------------------------------ YOLOE + CLIP text prompts
    def yoloe():
        shapes = ENGINE.text_detect(ctx["image"], ["railway sleeper | concrete sleeper", "electric pole | mast"],
                                    conf=0.1, want="box", imgsz=640)
        return f"{len(shapes)} shapes"

    step("YOLOE text (CLIP)", yoloe)

    # 5 ------------------------------------------------------------------ SAM
    def sam():
        h, w = ctx["frames"][0].shape[:2]
        polys = ENGINE.sam_boxes(ctx["image"], [[w * 0.3, h * 0.3, w * 0.7, h * 0.7]])
        return f"{len(polys)} polygon(s), {len(polys[0]) if polys and polys[0] else 0} points"

    step("SAM segment", sam)

    def outlines():
        # the Video Tracking outline path (fast box prompts) – a box object and a line ("rail") object
        from .ai.shapes import ShapeMaker, parts_of

        f = ctx["frames"][0]
        h, w = f.shape[:2]
        sm = ShapeMaker(1, line_classes={1}, device="cpu",
                        weight=ENGINE.ensure_weight(SETTINGS.get("sam_model", "mobile_sam.pt")))
        dets = [(1, 0, 0.9, w * 0.3, h * 0.3, w * 0.7, h * 0.7, None), (2, 1, 0.9, w * 0.45, h * 0.1, w * 0.55, h * 0.95, None)]
        out = sm.apply(f, dets)
        if sm.error:
            raise RuntimeError(sm.error)
        return (f"{len(parts_of(out[0][7]))} outline part(s), line {'ok' if parts_of(out[1][7]) else 'missing'}, "
                f"{'fast' if sm.sam and sm.sam.fast else 'standard'} SAM path")

    step("object outlines", outlines)

    # 6 ------------------------------------------------------------------ tracking (ByteTrack needs lap)
    def track():
        from ultralytics import YOLO

        from .ai import tracking

        m = YOLO(ENGINE.ensure_weight("yolo26n.pt"))
        cfg = tracking.make_tracker_yaml("bytetrack", 30, tmp)
        ids = set()
        for f in ctx["frames"]:
            r = m.track(f, persist=True, tracker=cfg, conf=0.1, device="cpu", verbose=False)[0]
            if r.boxes is not None and r.boxes.id is not None:
                ids.update(int(i) for i in r.boxes.id.tolist())
        return f"{len(ctx['frames'])} frames · {len(ids)} track ids"

    step("tracking", track)

    # 7 ------------------------------------------------------------------ Excel report
    def excel():
        from openpyxl import Workbook
        from openpyxl.drawing.image import Image as XLImage

        wb = Workbook()
        ws = wb.active
        ws.append(["Asset", "Count"])
        ws.append(["Sleeper", 4])
        ws.add_image(XLImage(ctx["image"]), "D2")
        out = tmp / "report.xlsx"
        wb.save(out)
        return f"{out.stat().st_size // 1024} KB"

    step("Excel export", excel)

    # 8 ------------------------------------------------------------------ training through the worker process
    def training():
        import cv2

        ds = tmp / "dataset"
        for split in ("train", "val"):
            (ds / "images" / split).mkdir(parents=True, exist_ok=True)
            (ds / "labels" / split).mkdir(parents=True, exist_ok=True)
            for i in range(4):
                f = cv2.resize(ctx["frames"][i * 2 % len(ctx["frames"])], (160, 128))
                cv2.imwrite(str(ds / "images" / split / f"img{i}.jpg"), f)
                (ds / "labels" / split / f"img{i}.txt").write_text("0 0.5 0.5 0.3 0.4\n1 0.25 0.3 0.1 0.2\n")
        (ds / "data.yaml").write_text(
            f"path: {json.dumps(str(ds))}\ntrain: images/train\nval: images/val\nnames:\n  0: sleeper\n  1: mast\n",
            encoding="utf-8")
        from .config import WEIGHTS_DIR

        cfg = {"model": ENGINE.ensure_weight("yolo26n.pt"),
               "args": {"data": str(ds / "data.yaml"), "epochs": 1, "imgsz": 96, "batch": 2, "workers": 1,
                        "device": "cpu", "project": str(tmp / "runs"), "name": "selftest", "exist_ok": True,
                        "plots": True, "verbose": True, "amp": False, "val": True},
               "stop_file": str(tmp / ".stop"), "weights_dir": str(WEIGHTS_DIR)}
        cfg_path = tmp / "train.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        if getattr(sys, "frozen", False):
            worker = Path(sys.executable).with_name("VisionTrack Worker.exe")
            cmd = [str(worker if worker.exists() else sys.executable), "--train-worker", str(cfg_path)]
        else:
            cmd = [sys.executable, str(APP_DIR / "main.py"), "--train-worker", str(cfg_path)]
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        flags = 0x08000000 if sys.platform.startswith("win") else 0  # CREATE_NO_WINDOW
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                           cwd=str(tmp), timeout=900, creationflags=flags)
        events = []
        for ln in p.stdout.splitlines():
            if ln.startswith("@@EVT "):
                try:
                    events.append(json.loads(ln[6:]))
                except Exception:
                    pass
        kinds = [e.get("event") for e in events]
        done = [e for e in events if e.get("event") == "done"]
        if p.returncode != 0 or not done:
            err = [e for e in events if e.get("event") == "error"]
            detail = (err[-1].get("trace") or err[-1].get("message")) if err else (p.stdout[-1500:] + p.stderr[-1500:])
            raise RuntimeError(f"worker exit {p.returncode}, events {kinds}\n{detail}")
        best = Path(done[-1].get("best", ""))
        if not best.exists():
            raise RuntimeError(f"no model file written ({best})")
        n_batch = kinds.count("batch")
        return f"1 epoch · {n_batch} progress events · {best.name} {best.stat().st_size // 1024} KB"

    step("training worker", training)

    # 9 ------------------------------------------------------------------ GUI: theme, icons, every page
    def gui():
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QGuiApplication
        from PySide6.QtWidgets import QApplication

        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
        app = QApplication.instance() or QApplication([sys.argv[0]])
        from . import ux
        from .theme import app_icon, apply_theme

        apply_theme(app)
        app.setWindowIcon(app_icon())
        ux.install(app)
        from .mainwindow import MainWindow

        w = MainWindow()
        app.processEvents()
        n = w.findChildren(__import__("PySide6.QtWidgets", fromlist=["QWidget"]).QWidget)
        w.close()
        w.deleteLater()
        app.processEvents()
        return f"main window built ({len(n)} widgets) · Qt platform {QGuiApplication.platformName()}"

    step("GUI pages", gui)

    # ------------------------------------------------------------------ summary
    ok = all(passed.values())
    log("")
    log(f"RESULT: {'ALL PASSED' if ok else 'FAILED'}  ({sum(passed.values())}/{len(passed)} parts passed)")
    return 0 if ok else 1
