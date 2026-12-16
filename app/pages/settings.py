"""Settings page: device, AI models, editor preferences, model downloads."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QMessageBox,
                               QSlider, QVBoxLayout)

from ..ai.engine import ENGINE
from ..ai.tasks import run_task
from ..config import (APP_DIR, APP_NAME, APP_VERSION, BASE_MODELS, DATA_DIR, SAM_MODELS, SETTINGS, WEIGHTS_DIR,
                      YOLOE_MODELS)
from ..theme import C
from ..widgets import Card, PageHeader, ProgressDialog, button, label, toast
from .base import Page, scroll_page


class SettingsPage(Page):
    title = "Settings"

    def __init__(self, win):
        super().__init__(win)
        lay = scroll_page(self)
        lay.addWidget(PageHeader("Settings", "Preferences are saved next to the application (portable)."))

        c = Card("Compute", "Where AI inference and training run.")
        f = QFormLayout()
        f.setSpacing(10)
        self.device = QComboBox()
        self.device.addItem("Automatic (GPU if available)", "auto")
        self.device.addItem("CPU only", "cpu")
        self.device.addItem("GPU 0 (NVIDIA CUDA / AMD ROCm)", "0")
        self.device.addItem("GPU 1 (NVIDIA CUDA / AMD ROCm)", "1")
        self.device.addItem("Intel GPU (XPU)", "xpu:0")
        self.device.currentIndexChanged.connect(self._device_changed)
        f.addRow("Device", self.device)
        self.dev_info = label("", "Small", wrap=True)
        f.addRow("", self.dev_info)
        c.lay.addLayout(f)
        lay.addWidget(c)

        c2 = Card("AI assistant models", "Used by Auto-label and the AI Magic tool. Downloaded automatically on first use.")
        f2 = QFormLayout()
        f2.setSpacing(10)
        self.yoloe = QComboBox()
        for k, t in YOLOE_MODELS:
            self.yoloe.addItem(t, k)
        self.yoloe.currentIndexChanged.connect(lambda: self._set("yoloe_model", self.yoloe.currentData(), True))
        f2.addRow("Open-vocabulary detector (YOLOE-26)", self.yoloe)
        self.sam = QComboBox()
        for k, t in SAM_MODELS:
            self.sam.addItem(t, k)
        self.sam.currentIndexChanged.connect(lambda: self._set("sam_model", self.sam.currentData(), True))
        f2.addRow("Segmentation (Segment Anything)", self.sam)
        self.simplify = QDoubleSpinBox()
        self.simplify.setRange(0.3, 10)
        self.simplify.setSingleStep(0.5)
        self.simplify.setSuffix(" px")
        self.simplify.valueChanged.connect(lambda v: self._set("polygon_simplify", v))
        f2.addRow("Polygon simplification", self.simplify)
        c2.lay.addLayout(f2)
        row = QHBoxLayout()
        b = button("  Download all AI models now", "download", "Primary")
        b.setToolTip("Useful before working offline")
        b.clicked.connect(self.download_all)
        row.addWidget(b)
        b2 = button("  Open weights folder", "folder-open-outline")
        b2.clicked.connect(lambda: __import__("app.mainwindow", fromlist=["open_folder"]).open_folder(WEIGHTS_DIR))
        row.addWidget(b2)
        row.addStretch(1)
        c2.lay.addLayout(row)
        self.weights_info = label("", "Small", wrap=True)
        c2.add(self.weights_info)
        lay.addWidget(c2)

        c3 = Card("Editor")
        f3 = QFormLayout()
        self.autosave = QCheckBox("Auto-save project every few seconds")
        self.autosave.toggled.connect(lambda v: self._set("autosave", v))
        f3.addRow("", self.autosave)
        self.fill = QSlider(Qt.Horizontal)
        self.fill.setRange(0, 150)
        self.fill.valueChanged.connect(self._fill_changed)
        f3.addRow("Shape fill opacity", self.fill)
        c3.lay.addLayout(f3)
        lay.addWidget(c3)

        c4 = Card("About")
        c4.add(label(f"{APP_NAME}  v{APP_VERSION}", "SectionTitle"))
        c4.add(label("Image labelling · AI auto-annotation · dataset builder · YOLO training · video object tracking.\n"
                     "Built with PySide6 (Qt) and Ultralytics YOLO26 / YOLOE / SAM.\n"
                     f"Application folder: {APP_DIR}" +
                     (f"\nData folder: {DATA_DIR}" if DATA_DIR != APP_DIR else ""), "Muted", wrap=True))
        c4.add(label("Note: Ultralytics models are licensed under AGPL-3.0 – check the licence before commercial "
                     "distribution.", "Small", wrap=True))
        lay.addWidget(c4)
        lay.addStretch(1)
        self._load()

    def _load(self):
        for combo, key in ((self.device, "device"), (self.yoloe, "yoloe_model"), (self.sam, "sam_model")):
            combo.blockSignals(True)
            i = combo.findData(SETTINGS.get(key))
            combo.setCurrentIndex(max(0, i))
            combo.blockSignals(False)
        self.simplify.blockSignals(True)
        self.simplify.setValue(float(SETTINGS.get("polygon_simplify", 1.5)))
        self.simplify.blockSignals(False)
        self.autosave.setChecked(bool(SETTINGS.get("autosave", True)))
        self.fill.setValue(int(SETTINGS.get("fill_opacity", 45)))

    def refresh(self):
        info = ENGINE.torch_info()
        if info.get("error"):
            self.dev_info.setText(info["error"])
            self.dev_info.setStyleSheet(f"color: {C['danger']};")
        else:
            gpu = (f"{info.get('backend') or 'GPU'}: {info['gpu']}" + (f" ({info['vram']} GB)" if info.get("vram") else "")
                   if info.get("cuda") else "No usable GPU detected – everything runs on the CPU (slower training).")
            build = (f"CUDA {info['cuda_build']} build" if info.get("cuda_build") else
                     f"ROCm {info['hip_build']} build" if info.get("hip_build") else
                     "Intel XPU build" if info.get("xpu_build") else "CPU-only build")
            problem = info.get("gpu_problem")
            self.dev_info.setText(f"{gpu}\nPyTorch {info['torch']} ({build}) · Ultralytics {info['ultralytics']} · "
                                  f"currently using: {ENGINE.device()}" + (f"\n{problem}" if problem else ""))
            self.dev_info.setStyleSheet(f"color: {C['warning']};" if problem else "")
        files = sorted(WEIGHTS_DIR.glob("*.*"))
        size = sum(f.stat().st_size for f in files) / 1024 ** 2
        self.weights_info.setText(f"{len(files)} model files downloaded ({size:.0f} MB): " +
                                  ", ".join(f.name for f in files) if files else "No models downloaded yet.")

    def _set(self, key, value, reset=False):
        SETTINGS.set(key, value)
        if reset:
            ENGINE.reset_device_cache()

    def _device_changed(self):
        self._set("device", self.device.currentData(), True)
        self.win._update_device_label()
        self.refresh()

    def _fill_changed(self, v):
        SETTINGS.set("fill_opacity", v)
        ann = getattr(self.win, "pages", {}).get("annotate")
        if ann is not None:
            ann.canvas.fill_alpha = v
            ann.canvas.update()

    def download_all(self):
        names = [SETTINGS.get("yoloe_model"), "mobileclip2_b.ts", SETTINGS.get("sam_model"), "yolo26n.pt",
                 "yolo26n-seg.pt", "yolo26s.pt", "yolo26s-seg.pt"]
        dlg = ProgressDialog("Downloading AI models", self)

        def job(ctx):
            for i, n in enumerate(names):
                ctx.report(i, len(names), f"Downloading {n}…")
                ENGINE.ensure_weight(n)
            return len(names)

        def done(n):
            dlg.accept()
            self.refresh()
            if n:
                toast("All AI models are ready", "success")

        def err(msg):
            dlg.accept()
            QMessageBox.critical(self, "Download failed", msg + "\n\nCheck your internet connection.")

        t = run_task(job, done, err, dlg.update_progress, parent=self)
        dlg.cancelled.connect(t.cancel)
        dlg.exec()
