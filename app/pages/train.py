"""Training page: configure, launch (separate process), monitor live, register model."""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt
from PySide6.QtGui import QFont, QTextCursor
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QGridLayout,
                               QHBoxLayout, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QSpinBox, QTabWidget,
                               QVBoxLayout, QWidget)

from ..ai.engine import ENGINE
from ..config import APP_DIR, BASE_MODELS, WEIGHTS_DIR
from ..project import timestamp_name
from ..theme import C, icon
from ..widgets import Badge, Card, PageHeader, StatCard, button, label, toast
from .base import Page

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _mk_plot(title: str):
    import pyqtgraph as pg

    pg.setConfigOptions(antialias=True)
    w = pg.PlotWidget()
    w.setBackground(C["surface"])
    w.showGrid(x=True, y=True, alpha=0.12)
    for ax in ("left", "bottom"):
        a = w.getAxis(ax)
        a.setPen(pg.mkPen(C["border2"]))
        a.setTextPen(pg.mkPen(C["muted"]))
    w.setTitle(f"<span style='color:{C['text2']}; font-size:11pt'>{title}</span>")
    w.addLegend(offset=(-10, 10), labelTextColor=C["text2"], brush=pg.mkBrush(C["surface2"]))
    w.setMinimumHeight(230)
    w.setMouseEnabled(x=False, y=False)
    w.getPlotItem().setMenuEnabled(False)
    w.getPlotItem().hideButtons()
    return w


class TrainPage(Page):
    title = "Train"

    def __init__(self, win):
        super().__init__(win)
        self.proc: QProcess | None = None
        self.cfg_path = None
        self.stop_file = None
        self.run_info = {}
        self.history: dict[str, list] = {}
        self.epochs_x: list[int] = []
        self.epoch_times: list[float] = []
        self._buf = ""
        self._t0 = 0.0

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 16)
        root.setSpacing(16)
        self.header = PageHeader("Train a model", "Train a custom YOLO26 model on your dataset. "
                                                  "Training runs in the background – you can keep working.")
        self.b_start = button("  Start training", "rocket-launch-outline", "Primary")
        self.b_start.setMinimumHeight(38)
        self.b_start.clicked.connect(self.start)
        self.b_stop = button("  Stop", "stop", "Danger")
        self.b_stop.setMinimumHeight(38)
        self.b_stop.clicked.connect(self.stop)
        self.b_stop.setEnabled(False)
        self.header.add_action(self.b_stop)
        self.header.add_action(self.b_start)
        root.addWidget(self.header)

        body = QHBoxLayout()
        body.setSpacing(16)
        root.addLayout(body, 1)
        body.addWidget(self._build_config(), 0)
        body.addWidget(self._build_monitor(), 1)

    # ================================================================ config
    def _build_config(self):
        from PySide6.QtWidgets import QScrollArea

        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sa.setFixedWidth(420)
        card = Card("Configuration")
        form = QFormLayout()
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignLeft)
        self.dataset = QComboBox()
        self.dataset.currentIndexChanged.connect(self._on_dataset)
        form.addRow("Dataset", self.dataset)
        self.ds_info = label("", "Small", wrap=True)
        form.addRow("", self.ds_info)
        self.base = QComboBox()
        form.addRow("Start from", self.base)
        preset_row = QGridLayout()
        preset_row.setSpacing(6)
        self.preset_btns = {}
        self.preset_group = QButtonGroup(self)
        self.preset_group.setExclusive(True)
        for n, (t, fn, tip) in enumerate((("Pro  (recommended)", "pro",
                                           "Professional settings: pretrained start, high resolution for small "
                                           "railway parts, cosine LR, early stopping, late mosaic switch-off"),
                                          ("Quick test", "quick", "Fast test run – checks that everything works"),
                                          ("Balanced", "balanced", "Standard 640 px training"),
                                          ("Best", "best", "Longer training, bigger model"),
                                          ("Rail HD", "rail", "Highest resolution for very small parts "
                                                              "(clips, fasteners, insulators)"))):
            b = button(t, tip=tip, checkable=True)
            b.clicked.connect(lambda _=False, k=fn: self.apply_preset(k))
            self.preset_group.addButton(b)
            self.preset_btns[fn] = b
            if n == 0:
                preset_row.addWidget(b, 0, 0, 1, 2)
            else:
                preset_row.addWidget(b, 1 + (n - 1) // 2, (n - 1) % 2)
        pw = QWidget()
        pw.setLayout(preset_row)
        preset_row.setContentsMargins(0, 0, 0, 0)
        form.addRow("Presets", pw)
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 2000)
        self.epochs.setValue(50)
        form.addRow("Epochs", self.epochs)
        self.imgsz = QComboBox()
        for s in (320, 416, 512, 640, 800, 960, 1280):
            self.imgsz.addItem(str(s), s)
        self.imgsz.setCurrentText("640")
        form.addRow("Image size", self.imgsz)
        self.batch = QSpinBox()
        self.batch.setRange(-1, 256)
        self.batch.setSpecialValueText("Auto")
        self.batch.setValue(8)
        form.addRow("Batch size", self.batch)
        self.device = QComboBox()
        form.addRow("Device", self.device)
        self.patience = QSpinBox()
        self.patience.setRange(0, 1000)
        self.patience.setValue(30)
        self.patience.setToolTip("Stop early if accuracy has not improved for this many epochs (0 = never)")
        form.addRow("Early stop patience", self.patience)
        self.run_name = QLineEdit()
        form.addRow("Model name", self.run_name)
        card.lay.addLayout(form)

        self.adv_toggle = QCheckBox("Show advanced options")
        card.add(self.adv_toggle)
        self.adv = QWidget()
        af = QFormLayout(self.adv)
        af.setContentsMargins(0, 0, 0, 0)
        af.setSpacing(8)
        self.optimizer = QComboBox()
        self.optimizer.addItems(["auto", "SGD", "AdamW", "Adam", "MuSGD"])
        af.addRow("Optimizer", self.optimizer)
        self.lr0 = QDoubleSpinBox()
        self.lr0.setDecimals(4)
        self.lr0.setRange(0.0001, 0.5)
        self.lr0.setSingleStep(0.001)
        self.lr0.setValue(0.01)
        af.addRow("Learning rate", self.lr0)
        self.workers = QSpinBox()
        self.workers.setRange(0, 16)
        self.workers.setValue(min(4, max(0, (os.cpu_count() or 2) // 2)))
        af.addRow("Data workers", self.workers)
        self.fliplr = QDoubleSpinBox()
        self.fliplr.setRange(0, 1)
        self.fliplr.setSingleStep(0.1)
        self.fliplr.setValue(0.5)
        af.addRow("Flip left-right prob.", self.fliplr)
        self.degrees = QDoubleSpinBox()
        self.degrees.setRange(0, 180)
        self.degrees.setValue(0)
        af.addRow("Rotation (±deg)", self.degrees)
        self.scale = QDoubleSpinBox()
        self.scale.setRange(0, 0.9)
        self.scale.setSingleStep(0.1)
        self.scale.setValue(0.5)
        af.addRow("Scale jitter", self.scale)
        self.mosaic = QCheckBox("Mosaic augmentation")
        self.mosaic.setChecked(True)
        af.addRow("", self.mosaic)
        self.cache = QCheckBox("Cache images in RAM (faster)")
        af.addRow("", self.cache)
        self.cos_lr = QCheckBox("Cosine LR schedule")
        self.cos_lr.setChecked(True)
        af.addRow("", self.cos_lr)
        self.close_mosaic = QSpinBox()
        self.close_mosaic.setRange(0, 100)
        self.close_mosaic.setValue(15)
        self.close_mosaic.setToolTip("Turn mosaic augmentation off for the last N epochs – the model finishes on "
                                     "realistic, un-mixed images (0 = keep mosaic on)")
        af.addRow("Mosaic off for last", self.close_mosaic)
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        self.seed.setValue(0)
        self.seed.setToolTip("Same seed + same data = repeatable result")
        af.addRow("Random seed", self.seed)
        self.adv.setVisible(False)
        self.adv_toggle.toggled.connect(self.adv.setVisible)
        card.add(self.adv)
        self.hint = label("", "Small", wrap=True)
        card.add(self.hint)
        card.add(None)
        sa.setWidget(card)
        return sa

    # =============================================================== monitor
    def _build_monitor(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)
        prog = Card()
        top = QHBoxLayout()
        self.state_badge = Badge("Idle", C["muted"])
        top.addWidget(self.state_badge)
        self.state_text = label("Configure the run on the left and press Start training.", "Muted")
        top.addWidget(self.state_text, 1)
        self.eta = label("", "Muted")
        top.addWidget(self.eta)
        prog.lay.addLayout(top)
        self.bar_epoch = QProgressBar()
        self.bar_epoch.setFixedHeight(12)
        prog.add(self.bar_epoch)
        r2 = QHBoxLayout()
        self.epoch_label = label("Epoch –", "Small")
        r2.addWidget(self.epoch_label)
        self.bar_batch = QProgressBar()
        self.bar_batch.setFixedHeight(6)
        r2.addWidget(self.bar_batch, 1)
        self.loss_label = label("", "Small")
        r2.addWidget(self.loss_label)
        prog.lay.addLayout(r2)
        lay.addWidget(prog)

        tiles = QHBoxLayout()
        tiles.setSpacing(12)
        self.t_map50 = StatCard("mAP@50", "–", "target", C["success"])
        self.t_map = StatCard("mAP@50-95", "–", "bullseye-arrow" if False else "crosshairs-gps", C["accent"])
        self.t_p = StatCard("Precision", "–", "check-circle-outline", C["cyan"])
        self.t_r = StatCard("Recall", "–", "radar", C["warning"])
        for t in (self.t_map50, self.t_map, self.t_p, self.t_r):
            tiles.addWidget(t)
        lay.addLayout(tiles)

        tabs = QTabWidget()
        charts = QWidget()
        cl = QHBoxLayout(charts)
        cl.setContentsMargins(0, 8, 0, 0)
        cl.setSpacing(12)
        try:
            self.plot_metrics = _mk_plot("Accuracy (higher is better)")
            self.plot_loss = _mk_plot("Loss (lower is better)")
            cl.addWidget(self.plot_metrics)
            cl.addWidget(self.plot_loss)
            self._curves = {}
        except Exception as e:  # pyqtgraph missing
            self.plot_metrics = self.plot_loss = None
            cl.addWidget(label(f"Charts unavailable: {e}", "Muted"))
        tabs.addTab(charts, icon("chart-line"), "Charts")
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(4000)
        f = QFont("Consolas")
        f.setStyleHint(QFont.Monospace)
        f.setPointSize(9)
        self.console.setFont(f)
        self.console.setStyleSheet(f"QPlainTextEdit {{ background: {C['canvas']}; color: #C9D1E0; border-radius: 8px; }}")
        tabs.addTab(self.console, icon("console" if False else "file-document-outline"), "Log")
        lay.addWidget(tabs, 1)
        self.result_card = Card("Result")
        self.result_text = label("", "Muted", wrap=True)
        self.result_card.add(self.result_text)
        rr = QHBoxLayout()
        self.b_res_track = button("  Track a video with this model", "video-outline", "Primary")
        self.b_res_track.clicked.connect(lambda: self.win.goto("track"))
        self.b_res_folder = button("  Open results folder", "folder-open-outline")
        rr.addWidget(self.b_res_track)
        rr.addWidget(self.b_res_folder)
        rr.addStretch(1)
        self.result_card.lay.addLayout(rr)
        self.result_card.setVisible(False)
        lay.addWidget(self.result_card)
        return w

    # ============================================================= refresh
    def refresh(self):
        if self.project is None:
            return
        cur = self.dataset.currentData()
        self.dataset.blockSignals(True)
        self.dataset.clear()
        for d in self.project.datasets:
            if d.get("format") == "coco":
                continue
            self.dataset.addItem(icon("database-outline", C["accent"]),
                                 f"{d['name']}  ·  {d.get('total_images', 0)} imgs  ·  {d.get('task')}", d["path"])
        if cur:
            i = self.dataset.findData(cur)
            if i >= 0:
                self.dataset.setCurrentIndex(i)
        self.dataset.blockSignals(False)
        self._on_dataset()
        info = ENGINE.torch_info()
        self.device.blockSignals(True)
        cur_dev = self.device.currentData()
        self.device.clear()
        self.device.addItem("Auto", "auto")
        self.device.addItem("CPU", "cpu")
        if info.get("cuda"):
            self.device.addItem(f"GPU · {info.get('gpu')}", ENGINE.gpu_device())
        if cur_dev:
            i = self.device.findData(cur_dev)
            if i >= 0:
                self.device.setCurrentIndex(i)
        self.device.blockSignals(False)
        if not self.run_name.text() and not self.is_running():
            self.run_name.setText(timestamp_name("model"))
        if not self.is_running() and not getattr(self, "_preset_done", False):
            self.apply_preset("pro")
            self._preset_done = True
        gpu = info.get("cuda")
        self.hint.setText(("GPU detected – training will be fast." if gpu else
                           "Training on CPU: the Pro preset uses the Nano model at 960 px – expect about "
                           "1–2 min per epoch per 100 images. Early stopping ends the run once it stops improving.")
                          + (f"\n{info['gpu_problem']}" if info.get("gpu_problem") else "")
                          + "\nMore verified images → better accuracy.")
        if self.dataset.count() == 0:
            self.ds_info.setText("No dataset yet – build one on the Dataset page (or it will be built automatically).")

    def on_navigate(self, dataset=None, **kw):
        if dataset:
            self.refresh()
            i = self.dataset.findData(dataset)
            if i >= 0:
                self.dataset.setCurrentIndex(i)

    def _ds(self):
        path = self.dataset.currentData()
        for d in self.project.datasets if self.project else []:
            if d["path"] == path:
                return d
        return None

    def _on_dataset(self):
        d = self._ds()
        self.base.clear()
        if d is None:
            self.ds_info.setText("")
            return
        c = d.get("counts", {})
        self.ds_info.setText(f"{d.get('task')} · {len(d.get('classes', []))} classes · "
                             f"{c.get('train', {}).get('images', 0)} train / {c.get('val', {}).get('images', 0)} val")
        task = d.get("task", "detect")
        for fname, desc in BASE_MODELS[task]:
            self.base.addItem(icon("cube-outline"), desc, fname)
        for m in self.project.models:
            if m.get("task") == task and Path(m["path"]).exists():
                self.base.addItem(icon("brain", C["accent"]), f"Continue from my model: {m['name']}", m["path"])
        self.base.addItem(icon("flask-outline" if False else "school-outline"), "From scratch (no pretrained weights – slow)",
                          f"scratch:{'yolo26n-seg.yaml' if task == 'segment' else 'yolo26n.yaml'}")
        self._select_base(getattr(self, "_preset", "pro"))

    def _select_base(self, k):
        """Pretrained base model for a preset (index into BASE_MODELS: 0 Nano, 1 Small, 2 Medium)."""
        gpu = ENGINE.torch_info().get("cuda")
        idx = {"quick": 0, "balanced": 1 if gpu else 0, "pro": 1 if gpu else 0, "rail": 1 if gpu else 0,
               "best": 2 if gpu else 1}.get(k, 0)
        if self.base.count() > idx:
            self.base.setCurrentIndex(idx)

    def apply_preset(self, k):
        """Fill the form with a training recipe. 'pro' is the default for new runs."""
        gpu = ENGINE.torch_info().get("cuda")
        # shared, professional baseline
        self.optimizer.setCurrentText("auto")     # Ultralytics picks AdamW/SGD + learning rate from dataset size
        self.lr0.setValue(0.01)
        self.fliplr.setValue(0.5)                 # rails/sleepers look the same mirrored
        self.degrees.setValue(0.0)                # camera is mounted level – no rotation
        self.scale.setValue(0.5)
        self.mosaic.setChecked(True)
        self.cos_lr.setChecked(True)
        self.close_mosaic.setValue(15)
        self.seed.setValue(0)
        self.cache.setChecked(self._cache_fits(960 if not gpu else 1280))
        batch = -1 if gpu else 8
        if k == "quick":
            self.epochs.setValue(15)
            self.imgsz.setCurrentText("512" if not gpu else "640")
            self.patience.setValue(10)
            self.cos_lr.setChecked(False)
            self.close_mosaic.setValue(3)
        elif k == "balanced":
            self.epochs.setValue(100 if gpu else 50)
            self.imgsz.setCurrentText("640")
            self.patience.setValue(30)
            self.close_mosaic.setValue(10)
        elif k == "pro":
            self.epochs.setValue(250 if gpu else 150)
            self.imgsz.setCurrentText("1280" if gpu else "960")   # Small on GPU, Nano on CPU
            self.patience.setValue(50 if gpu else 40)
        elif k == "rail":  # small railway parts (clips, fasteners, insulators) need higher resolution
            self.epochs.setValue(150 if gpu else 60)
            self.imgsz.setCurrentText("1280" if gpu else "960")
            self.patience.setValue(40)
            if not gpu:
                batch = 4
        else:  # best
            self.epochs.setValue(300 if gpu else 100)
            self.imgsz.setCurrentText("800" if gpu else "640")
            self.patience.setValue(60 if gpu else 50)
        self.batch.setValue(batch)
        self._preset = k
        self._select_base(k)
        b = getattr(self, "preset_btns", {}).get(k)
        if b is not None:
            b.setChecked(True)

    def _cache_fits(self, imgsz: int) -> bool:
        """RAM caching speeds training up a lot – only switch it on when the images clearly fit in memory."""
        try:
            import psutil

            d = self._ds()
            c = (d or {}).get("counts", {})
            n = sum(c.get(s, {}).get("images", 0) for s in ("train", "val", "test")) or 200
            need = n * imgsz * imgsz * 3 * 0.75          # letterboxed uint8 images
            return need < 0.35 * psutil.virtual_memory().available
        except Exception:
            return False

    # ============================================================ running
    def is_running(self):
        return self.proc is not None and self.proc.state() != QProcess.NotRunning

    def start(self):
        if self.is_running():
            return
        p = self.project
        self.win.pages["annotate"].commit()
        d = self._ds()
        if d is None:
            if p.stats()["status"]["verified"] == 0:
                QMessageBox.information(self, "No dataset", "Verify some images first, then build a dataset.")
                return
            r = QMessageBox.question(self, "No dataset", "No dataset has been built yet. Build one now from your "
                                                         "verified images with default settings?")
            if r != QMessageBox.Yes:
                return
            from ..dataset_export import export_dataset

            try:
                task = "yolo-segment" if p.stats()["polygons"] > p.stats()["boxes"] else "yolo-detect"
                info = export_dataset(p, timestamp_name("v"), task, "verified", (80, 20, 0), 42, {})
            except Exception as e:
                QMessageBox.warning(self, "Dataset", str(e))
                return
            p.add_dataset(info)
            p.save()
            self.refresh()
            d = self._ds()
        if not Path(d["yaml"]).exists():
            QMessageBox.warning(self, "Dataset missing", "The dataset files are missing. Build the dataset again.")
            return
        # make sure data.yaml points at the dataset's current location (project may have been moved)
        try:
            yp = Path(d["yaml"])
            lines = yp.read_text(encoding="utf-8").splitlines()
            lines = [f"path: {yp.parent.as_posix()}" if ln.startswith("path:") else ln for ln in lines]
            yp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception:
            pass
        base = self.base.currentData()
        name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in self.run_name.text().strip()) or \
            timestamp_name("model")
        if (p.runs_dir / name).exists():
            name = timestamp_name(name)
        dev = self.device.currentData()
        if dev == "auto":
            dev = ENGINE.gpu_device() or "cpu"
        nvidia_like = dev.replace(",", "").isdigit()      # CUDA / ROCm device index
        model_arg = base
        if base.startswith("scratch:"):
            model_arg = base.split(":", 1)[1]
        elif not Path(base).exists():
            try:
                self.state_text.setText(f"Downloading {base}…")
                self.repaint()
                model_arg = ENGINE.ensure_weight(base)
            except Exception as e:
                QMessageBox.critical(self, "Download failed", f"Could not download {base}:\n{e}")
                return
        args = {
            "data": d["yaml"], "epochs": self.epochs.value(), "imgsz": self.imgsz.currentData(),
            "batch": self.batch.value() if self.batch.value() != 0 else 8, "device": dev,
            "patience": self.patience.value() or 1000, "project": str(p.runs_dir), "name": name, "exist_ok": False,
            "workers": self.workers.value(), "optimizer": self.optimizer.currentText(), "lr0": self.lr0.value(),
            "fliplr": self.fliplr.value(), "degrees": self.degrees.value(), "scale": self.scale.value(),
            "mosaic": 1.0 if self.mosaic.isChecked() else 0.0, "cache": "ram" if self.cache.isChecked() else False,
            "cos_lr": self.cos_lr.isChecked(), "close_mosaic": self.close_mosaic.value(), "seed": self.seed.value(),
            "plots": True, "verbose": True, "amp": nvidia_like,
        }
        if args["batch"] == -1 and not nvidia_like:     # auto batch size needs CUDA memory stats
            args["batch"] = 8
        if nvidia_like:
            try:  # the GPU mixed-precision check needs yolo26n.pt – keep it in the shared weights folder
                ENGINE.ensure_weight("yolo26n.pt")
            except Exception:
                args["amp"] = False
        run_dir = p.runs_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        self.stop_file = run_dir / f".stop_{name}"
        cfg = {"model": model_arg, "args": args, "stop_file": str(self.stop_file), "weights_dir": str(WEIGHTS_DIR)}
        self.cfg_path = run_dir / f".train_{name}.json"
        self.cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        self.run_info = {"name": name, "dataset": d, "base": base, "args": args, "started": time.time()}

        self._reset_monitor()
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUTF8", "1")
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(str(p.root))
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._finished)
        if getattr(sys, "frozen", False):
            # packaged software: a console helper exe gives a reliable stdout pipe (Qt hides its window)
            worker = Path(sys.executable).with_name("VisionTrack Worker.exe")
            prog = str(worker) if worker.exists() else sys.executable
            pargs = ["--train-worker", str(self.cfg_path)]
        else:
            exe = Path(sys.executable)
            # use the console interpreter for the worker (reliable stdout pipe); Qt hides its window
            if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
                exe = exe.parent / "python.exe"
            prog, pargs = str(exe), [str(APP_DIR / "main.py"), "--train-worker", str(self.cfg_path)]
        self._log(f"$ {Path(prog).name} {' '.join(pargs)}\n")
        self.proc.start(prog, pargs)
        self._t0 = time.time()
        self._set_state("Starting", C["accent"], "Launching training process…")
        self.b_start.setEnabled(False)
        self.b_stop.setEnabled(True)
        self.result_card.setVisible(False)

    def stop(self):
        if not self.is_running():
            return
        if self.stop_file is not None and not self.stop_file.exists():
            self.stop_file.write_text("stop")
            self._set_state("Stopping", C["warning"], "Finishing the current step and saving the best model…")
            self.b_stop.setText("  Force stop")
        else:
            self.force_stop()

    def force_stop(self):
        if self.is_running():
            self.proc.kill()
            self.proc.waitForFinished(3000)

    def shutdown(self):
        self.force_stop()

    def _reset_monitor(self):
        self.history = {}
        self.epochs_x = []
        self.epoch_times = []
        self.console.clear()
        self._buf = ""
        self.bar_epoch.setValue(0)
        self.bar_batch.setValue(0)
        self.b_stop.setText("  Stop")
        for t in (self.t_map50, self.t_map, self.t_p, self.t_r):
            t.set_value("–")
        if self.plot_metrics is not None:
            self.plot_metrics.clear()
            self.plot_loss.clear()
            self._curves = {}

    def _set_state(self, badge, color, text):
        self.state_badge.setText(badge)
        self.state_badge.set_color(color)
        self.state_text.setText(text)

    def _log(self, text):
        self.console.moveCursor(QTextCursor.End)
        self.console.insertPlainText(text)
        self.console.moveCursor(QTextCursor.End)

    def _read(self):
        data = bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if "\r" in line:
                line = [s for s in line.split("\r") if s.strip()][-1] if line.strip() else ""
            line = ANSI.sub("", line)
            k = line.find("@@EVT ")
            if k >= 0:
                if line[:k].strip():
                    self._log(line[:k] + "\n")
                try:
                    self._event(json.loads(line[k + 6:]))
                except Exception:
                    pass
            elif line.strip():
                self._log(line + "\n")

    def _event(self, ev):
        e = ev.get("event")
        if e == "status":
            self.state_text.setText(ev.get("message", ""))
        elif e == "start":
            self.run_info["save_dir"] = ev.get("save_dir")
            self.run_info["epochs"] = ev.get("epochs")
            self.bar_epoch.setRange(0, ev.get("epochs", 1))
            self._set_state("Training", C["success"], f"Training on {ev.get('device')} · {ev.get('batches')} batches/epoch")
        elif e == "batch":
            self.bar_batch.setRange(0, max(1, ev.get("batches", 1)))
            self.bar_batch.setValue(ev.get("batch", 0))
            self.epoch_label.setText(f"Epoch {ev.get('epoch')}/{ev.get('epochs')}")
            ls = ev.get("losses") or {}
            self.loss_label.setText("  ".join(f"{k.replace('_loss', '')} {v:.3f}" for k, v in ls.items() if v is not None))
            self._update_eta(ev.get("epoch", 1), ev.get("epochs", 1), ev.get("batch", 0), ev.get("batches", 1))
        elif e == "epoch":
            ep = ev.get("epoch", 0)
            self.bar_epoch.setValue(ep)
            self.epoch_times.append(ev.get("epoch_time", 0))
            m = ev.get("metrics") or {}
            self.epochs_x.append(ep)
            for k, v in m.items():
                self.history.setdefault(k, []).append(v)
            self._update_tiles(m)
            self._update_plots()
            self._update_eta(ep, ev.get("epochs", 1), 0, 1)
        elif e == "done":
            self.run_info["done"] = ev
        elif e == "error":
            self.run_info["error"] = ev.get("message")
            self._log("\nERROR: " + ev.get("message", "") + "\n" + (ev.get("trace") or "") + "\n")

    def _metric(self, m, name):
        for suffix in ("(M)", "(B)"):
            v = m.get(f"metrics/{name}{suffix}")
            if v is not None:
                return v
        return None

    def _update_tiles(self, m):
        for tile, key in ((self.t_map50, "mAP50"), (self.t_map, "mAP50-95"), (self.t_p, "precision"),
                          (self.t_r, "recall")):
            v = self._metric(m, key)
            if v is not None:
                hist = [x for x in self.history.get(f"metrics/{key}(B)", []) if x is not None]
                best = max(hist) if hist else v
                tile.set_value(f"{v * 100:.1f}%", f"best {best * 100:.1f}%")

    def _update_plots(self):
        if self.plot_metrics is None:
            return
        import pyqtgraph as pg

        colors = [C["success"], C["accent"], C["cyan"], C["warning"], "#EC4899", "#A855F7", "#84CC16", "#F97316"]

        def curve(plot, key, name, col, dash=False):
            ys = self.history.get(key)
            if not ys:
                return
            xs = self.epochs_x[-len(ys):]
            pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
            if not pts:
                return
            c = self._curves.get(key)
            if c is None:
                pen = pg.mkPen(col, width=2, style=Qt.DashLine if dash else Qt.SolidLine)
                c = plot.plot([], [], pen=pen, name=name, symbol="o" if len(pts) < 30 else None, symbolSize=5,
                              symbolBrush=col, symbolPen=None)
                self._curves[key] = c
            c.setData([p[0] for p in pts], [p[1] for p in pts])

        mets = [("mAP50(B)", "mAP50"), ("mAP50-95(B)", "mAP50-95"), ("precision(B)", "precision"),
                ("recall(B)", "recall"), ("mAP50(M)", "mask mAP50")]
        for i, (k, n) in enumerate(mets):
            curve(self.plot_metrics, f"metrics/{k}", n, colors[i])
        loss_keys = [k for k in self.history if k.startswith("train/") or k.startswith("val/")]
        for i, k in enumerate(sorted(loss_keys)):
            curve(self.plot_loss, k, k.replace("_loss", ""), colors[i % len(colors)], dash=k.startswith("val/"))

    def _update_eta(self, epoch, epochs, batch, batches):
        el = time.time() - self._t0
        if self.epoch_times:
            per = sum(self.epoch_times[-5:]) / len(self.epoch_times[-5:])
            rem = per * (epochs - epoch) + per * (1 - batch / max(1, batches)) * (1 if batch else 0)
        elif batch:
            per_b = el / batch
            rem = per_b * (batches - batch) + per_b * batches * (epochs - epoch)
        else:
            rem = 0
        self.eta.setText(f"Elapsed {_fmt(el)}   ·   Remaining ≈ {_fmt(rem)}")

    def _finished(self, code, status):
        self.b_start.setEnabled(True)
        self.b_stop.setEnabled(False)
        self.b_stop.setText("  Stop")
        self._read()
        done = self.run_info.get("done")
        if done and done.get("best") and Path(done["best"]).exists():
            info = self._register(done)
            self._set_state("Finished", C["success"], "Training complete – model saved to the project." +
                            (" (stopped early)" if done.get("stopped") else ""))
            self.result_card.setVisible(True)
            self.result_text.setText(
                f"Model '{info['name']}' · mAP50 {100 * (info.get('map50') or 0):.1f}% · "
                f"mAP50-95 {100 * (info.get('map') or 0):.1f}% · precision {100 * (info.get('precision') or 0):.1f}% · "
                f"recall {100 * (info.get('recall') or 0):.1f}%\nIt is now the active model for tracking and auto-labelling.")
            from ..mainwindow import open_folder

            self._result_dir = done.get("save_dir")
            if not getattr(self, "_res_connected", False):
                self.b_res_folder.clicked.connect(lambda: open_folder(self._result_dir))
                self._res_connected = True
            toast(f"Training finished · mAP50 {100 * (info.get('map50') or 0):.1f}%", "success", 6000)
            try:
                from PySide6.QtWidgets import QApplication

                QApplication.alert(self.win)
            except Exception:
                pass
        else:
            err = self.run_info.get("error") or f"Training process ended (code {code})."
            self._set_state("Failed", C["danger"], err[:200])
            if self.run_info.get("error"):
                QMessageBox.critical(self, "Training failed", self.run_info["error"][:2000] +
                                     "\n\nSee the Log tab for details.")
        for f in (self.cfg_path, self.stop_file):
            try:
                if f:
                    Path(f).unlink(missing_ok=True)
            except Exception:
                pass
        self.win.project_changed()

    def _register(self, done) -> dict:
        p = self.project
        name = self.run_info["name"]
        dst = p.models_dir / f"{name}.pt"
        shutil.copy2(done["best"], dst)
        m = done.get("metrics") or {}
        info = {
            "name": name,
            "path": str(dst),
            "task": self.run_info["dataset"].get("task", "detect"),
            "classes": self.run_info["dataset"].get("classes", []),
            "base": Path(self.run_info["base"]).name,
            "epochs": len(self.epochs_x),
            "imgsz": self.run_info["args"].get("imgsz"),
            "dataset": self.run_info["dataset"].get("name"),
            "map50": self._metric(m, "mAP50") or _last(self.history.get("metrics/mAP50(B)")),
            "map": self._metric(m, "mAP50-95") or _last(self.history.get("metrics/mAP50-95(B)")),
            "precision": self._metric(m, "precision") or _last(self.history.get("metrics/precision(B)")),
            "recall": self._metric(m, "recall") or _last(self.history.get("metrics/recall(B)")),
            "run_dir": done.get("save_dir"),
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "train_time_s": done.get("elapsed"),
        }
        p.add_model(info)
        p.active_model = info["path"]
        p.save()
        ENGINE.reset_device_cache()
        return info


def _last(xs):
    xs = [x for x in (xs or []) if x is not None]
    return xs[-1] if xs else None


def _fmt(sec):
    sec = int(max(0, sec))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"
