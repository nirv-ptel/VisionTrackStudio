"""Models page: trained model library, test, export, activate."""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QMessageBox, QScrollArea, QVBoxLayout, QWidget)

from ..ai.engine import ENGINE
from ..ai.tasks import run_task
from ..config import IMAGE_EXTS
from ..theme import C, icon
from ..widgets import Badge, Card, EmptyState, PageHeader, ProgressDialog, button, label, toast
from .base import Page, scroll_page


class ImagePreviewDialog(QDialog):
    def __init__(self, parent, title, bgr, text=""):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1100, 760)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        rgb = bgr[:, :, ::-1].copy()
        h, w = rgb.shape[:2]
        img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.pm = QPixmap.fromImage(img)
        self.lbl = QLabel()
        self.lbl.setAlignment(Qt.AlignCenter)
        self.lbl.setStyleSheet(f"background: {C['canvas']}; border-radius: 8px;")
        lay.addWidget(self.lbl, 1)
        if text:
            lay.addWidget(label(text, "Muted", wrap=True))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.lbl.setPixmap(self.pm.scaled(self.lbl.size() * 0.98, Qt.KeepAspectRatio, Qt.SmoothTransformation))


class ModelCard(QFrame):
    def __init__(self, page, m: dict, active: bool):
        super().__init__()
        self.setObjectName("Card")
        if active:
            self.setStyleSheet(f"QFrame#Card {{ border: 1px solid {C['accent']}; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)
        top = QHBoxLayout()
        ic = QLabel()
        ic.setPixmap(icon("brain", C["accent"] if active else C["text2"]).pixmap(26, 26))
        top.addWidget(ic)
        col = QVBoxLayout()
        col.setSpacing(2)
        t = label(m.get("name", Path(m["path"]).stem), "SectionTitle")
        col.addWidget(t)
        sub = f"{m.get('created', '')}  ·  base {m.get('base', '?')}  ·  {m.get('epochs', '?')} epochs  ·  " \
              f"img {m.get('imgsz', '?')}  ·  dataset {m.get('dataset', '-')}"
        col.addWidget(label(sub, "Small", wrap=True))
        top.addLayout(col, 1)
        top.addWidget(Badge(m.get("task", "detect"), C["cyan"]))
        if active:
            top.addWidget(Badge("ACTIVE", C["success"]))
        if m.get("imported"):
            top.addWidget(Badge("imported", C["warning"]))
        lay.addLayout(top)
        g = QHBoxLayout()
        for name, key, col_ in (("mAP@50", "map50", C["success"]), ("mAP@50-95", "map", C["accent"]),
                                ("Precision", "precision", C["cyan"]), ("Recall", "recall", C["warning"])):
            v = m.get(key)
            box = QFrame()
            box.setStyleSheet(f"background: {C['bg2']}; border-radius: 8px;")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(12, 8, 12, 8)
            bl.setSpacing(0)
            bl.addWidget(label(name, "Small"))
            vl = label(f"{v * 100:.1f}%" if isinstance(v, (int, float)) else "–")
            vl.setStyleSheet(f"font-size: 18px; font-weight: 700; color: {col_}; background: transparent;")
            bl.addWidget(vl)
            g.addWidget(box)
        lay.addLayout(g)
        cls = m.get("classes") or []
        lay.addWidget(label("Classes: " + (", ".join(cls) if cls else "–"), "Muted", wrap=True))
        br = QHBoxLayout()
        br.setSpacing(8)
        if not active:
            b = button("  Set active", "check-circle-outline", "Primary")
            b.clicked.connect(lambda: page.set_active(m))
            br.addWidget(b)
        b = button("  Test on image", "image-search-outline")
        b.clicked.connect(lambda: page.test_image(m))
        br.addWidget(b)
        b = button("  Track video", "video-outline")
        b.clicked.connect(lambda: page.track(m))
        br.addWidget(b)
        b = button("  Export", "export")
        b.clicked.connect(lambda: page.export(m))
        br.addWidget(b)
        if m.get("run_dir") and Path(m["run_dir"]).exists():
            b = button("  Training report", "chart-line")
            b.clicked.connect(lambda: page.report(m))
            br.addWidget(b)
        br.addStretch(1)
        b = button("", "delete-outline", "Danger", tip="Delete model")
        b.clicked.connect(lambda: page.delete(m))
        br.addWidget(b)
        lay.addLayout(br)


class ModelsPage(Page):
    title = "Models"

    def __init__(self, win):
        super().__init__(win)
        self.lay = scroll_page(self)
        self.header = PageHeader("Models", "Your trained models. The active model is used for video tracking "
                                           "and 'My trained model' auto-labelling.")
        b = button("  Import .pt model", "upload")
        b.clicked.connect(self.import_model)
        self.header.add_action(b)
        b2 = button("  Train new", "rocket-launch-outline", "Primary")
        b2.clicked.connect(lambda: self.win.goto("train"))
        self.header.add_action(b2)
        self.lay.addWidget(self.header)
        self.list_box = QVBoxLayout()
        self.list_box.setSpacing(14)
        self.lay.addLayout(self.list_box)
        self.lay.addStretch(1)

    def refresh(self):
        if self.project is None:
            return
        while self.list_box.count():
            it = self.list_box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        models = [m for m in self.project.models if Path(m["path"]).exists()]
        if len(models) != len(self.project.models):
            self.project.models = models
            self.project.mark_dirty()
        if not models:
            e = EmptyState("brain", "No models yet", "Verify your images, build a dataset and train your first model. "
                                                     "You can also import an existing YOLO .pt model.")
            b = button("  Go to training", "rocket-launch-outline", "Primary")
            b.clicked.connect(lambda: self.win.goto("train"))
            e.button_row.addWidget(b)
            e.setMinimumHeight(380)
            self.list_box.addWidget(e)
            return
        for m in models:
            self.list_box.addWidget(ModelCard(self, m, m["path"] == self.project.active_model))

    # ------------------------------------------------------------------
    def set_active(self, m):
        self.project.active_model = m["path"]
        self.project.save()
        self.refresh()
        toast(f"'{m['name']}' is now the active model", "success")

    def track(self, m):
        self.project.active_model = m["path"]
        self.project.mark_dirty()
        self.win.goto("track", model=m["path"])

    def import_model(self):
        f, _ = QFileDialog.getOpenFileName(self, "Import YOLO model", "", "PyTorch model (*.pt)")
        if not f:
            return
        try:
            names = ENGINE.model_class_names(f)
            task = getattr(ENGINE.get_yolo(f), "task", "detect")
        except Exception as e:
            QMessageBox.critical(self, "Import", f"This file is not a valid Ultralytics YOLO model:\n{e}")
            return
        dst = self.project.models_dir / Path(f).name
        if dst.exists():
            dst = self.project.models_dir / f"{Path(f).stem}_{datetime.now().strftime('%H%M%S')}.pt"
        shutil.copy2(f, dst)
        self.project.add_model({"name": dst.stem, "path": str(dst), "task": task, "classes": names, "base": "imported",
                                "imported": True, "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
        self.project.save()
        self.refresh()
        toast(f"Imported model with {len(names)} classes", "success")

    def test_image(self, m):
        exts = " ".join("*" + e for e in sorted(IMAGE_EXTS))
        f, _ = QFileDialog.getOpenFileName(self, "Choose an image to test", str(self.project.images_dir),
                                           f"Images ({exts})")
        if not f:
            return
        dlg = ProgressDialog("Running model", self, cancellable=False)

        def job(ctx):
            mdl = ENGINE.get_yolo(m["path"])
            r = mdl.predict(f, conf=0.25, device=ENGINE.device(), verbose=False)[0]
            n = len(r.boxes) if r.boxes is not None else 0
            speed = sum(r.speed.values()) if r.speed else 0
            return r.plot(line_width=2), n, speed

        def done(res):
            dlg.accept()
            if res is None:
                return
            im, n, speed = res
            ImagePreviewDialog(self, f"{m['name']} — {Path(f).name}", im,
                               f"{n} object(s) detected · {speed:.0f} ms").exec()

        def err(msg):
            dlg.accept()
            QMessageBox.critical(self, "Error", msg)

        run_task(job, done, err, parent=self)
        dlg.exec()

    def export(self, m):
        from PySide6.QtWidgets import QInputDialog

        fmts = [("ONNX (.onnx) – universal", "onnx"), ("TorchScript (.torchscript)", "torchscript"),
                ("OpenVINO – fast on Intel CPUs", "openvino"), ("Copy .pt file to a folder…", "pt")]
        item, ok = QInputDialog.getItem(self, "Export model", "Format:", [t for t, _ in fmts], 0, False)
        if not ok:
            return
        fmt = dict(fmts)[item]
        if fmt == "pt":
            d = QFileDialog.getExistingDirectory(self, "Copy model to…")
            if d:
                shutil.copy2(m["path"], Path(d) / Path(m["path"]).name)
                toast("Model copied", "success")
            return
        dlg = ProgressDialog(f"Exporting to {fmt}", self, cancellable=False)

        def job(ctx):
            from ultralytics import YOLO

            return YOLO(m["path"]).export(format=fmt, imgsz=m.get("imgsz") or 640)

        def done(out):
            dlg.accept()
            from ..mainwindow import open_folder

            toast(f"Exported: {Path(str(out)).name}", "success", 5000)
            open_folder(Path(str(out)).parent)

        def err(msg):
            dlg.accept()
            QMessageBox.critical(self, "Export failed", msg)

        run_task(job, done, err, parent=self)
        dlg.exec()

    def report(self, m):
        rd = Path(m["run_dir"])
        img = None
        for name in ("results.png", "confusion_matrix_normalized.png", "BoxPR_curve.png"):
            if (rd / name).exists():
                img = rd / name
                break
        if img is None:
            from ..mainwindow import open_folder

            open_folder(rd)
            return
        import cv2
        import numpy as np

        bgr = cv2.imdecode(np.fromfile(str(img), dtype=np.uint8), cv2.IMREAD_COLOR)
        d = ImagePreviewDialog(self, f"Training report — {m['name']}", bgr, f"More charts in: {rd}")
        d.exec()

    def delete(self, m):
        if QMessageBox.question(self, "Delete model", f"Delete model '{m['name']}'?") != QMessageBox.Yes:
            return
        try:
            Path(m["path"]).unlink(missing_ok=True)
        except Exception:
            pass
        self.project.remove_model(m["path"])
        self.project.save()
        ENGINE.reset_device_cache()
        self.refresh()
