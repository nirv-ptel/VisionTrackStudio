"""Dataset page: statistics, split, augmentation, export (YOLO / COCO), dataset versions."""
from __future__ import annotations

import shutil
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGridLayout, QHBoxLayout, QHeaderView, QLineEdit,
                               QMessageBox, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..ai.tasks import run_task
from ..charts import HBarChart, StackedBar
from ..dataset_export import FORMATS, export_dataset, select_images, split_keys
from ..project import timestamp_name
from ..theme import C, STATUS_COLORS, icon
from ..widgets import Card, PageHeader, ProgressDialog, StatCard, button, label, toast
from .base import Page, scroll_page


class DatasetPage(Page):
    title = "Dataset"

    def __init__(self, win):
        super().__init__(win)
        lay = scroll_page(self)
        self.header = PageHeader("Dataset", "Turn your verified labels into a training dataset.")
        lay.addWidget(self.header)

        row = QHBoxLayout()
        row.setSpacing(14)
        self.s_ready = StatCard("Ready for training", "0", "check-decagram", C["success"])
        self.s_train = StatCard("Train images", "0", "school-outline", C["accent"])
        self.s_val = StatCard("Validation images", "0", "chart-line", C["cyan"])
        self.s_inst = StatCard("Labelled objects", "0", "vector-square", C["warning"])
        for s in (self.s_ready, self.s_train, self.s_val, self.s_inst):
            row.addWidget(s)
        lay.addLayout(row)

        two = QHBoxLayout()
        two.setSpacing(14)
        # ---------------- settings card
        cfg = Card("Build a dataset version", "Every export is saved as a new version you can train on.")
        form = QFormLayout()
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignLeft)
        self.name = QLineEdit()
        form.addRow("Version name", self.name)
        self.fmt = QComboBox()
        for k, t in FORMATS.items():
            self.fmt.addItem(t, k)
        self.fmt.currentIndexChanged.connect(self._update_preview)
        form.addRow("Format", self.fmt)
        self.fmt_hint = label("", "Small", wrap=True)
        self.fmt_hint.setVisible(False)
        form.addRow("", self.fmt_hint)
        self.include = QComboBox()
        self.include.addItem("Verified images only (recommended)", "verified")
        self.include.addItem("Verified + labelled images that need review", "labeled")
        self.include.currentIndexChanged.connect(self._update_preview)
        form.addRow("Include", self.include)
        srow = QHBoxLayout()
        self.train_pct = QSpinBox()
        self.train_pct.setRange(10, 100)
        self.train_pct.setValue(80)
        self.train_pct.setSuffix(" % train")
        self.val_pct = QSpinBox()
        self.val_pct.setRange(0, 60)
        self.val_pct.setValue(20)
        self.val_pct.setSuffix(" % val")
        self.test_pct = QSpinBox()
        self.test_pct.setRange(0, 40)
        self.test_pct.setValue(0)
        self.test_pct.setSuffix(" % test")
        for s in (self.train_pct, self.val_pct, self.test_pct):
            s.valueChanged.connect(self._update_preview)
            srow.addWidget(s)
        sw = QWidget()
        sw.setLayout(srow)
        srow.setContentsMargins(0, 0, 0, 0)
        form.addRow("Split", sw)
        self.seed = QSpinBox()
        self.seed.setRange(0, 99999)
        self.seed.setValue(42)
        form.addRow("Random seed", self.seed)
        cfg.lay.addLayout(form)
        cfg.add(label("Offline augmentation (extra training copies)", "SectionTitle"))
        cfg.add(label("Useful for small datasets. Training also applies its own random augmentation.", "Small",
                      wrap=True))
        arow = QHBoxLayout()
        arow.addWidget(label("Copies per train image", "Muted"))
        self.copies = QSpinBox()
        self.copies.setRange(0, 10)
        self.copies.setValue(0)
        self.copies.valueChanged.connect(self._update_preview)
        arow.addWidget(self.copies)
        arow.addStretch(1)
        cfg.lay.addLayout(arow)
        g = QGridLayout()
        self.aug = {}
        opts = [("fliph", "Horizontal flip", True), ("flipv", "Vertical flip", False), ("rot90", "Rotate 90°", False),
                ("brightness", "Brightness / contrast", True), ("color", "Colour shift", True),
                ("blur", "Blur", True), ("noise", "Noise", True), ("gray", "Greyscale", False)]
        for i, (k, t, on) in enumerate(opts):
            cb = QCheckBox(t)
            cb.setChecked(on)
            self.aug[k] = cb
            g.addWidget(cb, i // 2, i % 2)
        cfg.lay.addLayout(g)
        self.preview = label("", "Muted", wrap=True)
        cfg.add(self.preview)
        brow = QHBoxLayout()
        self.b_export = button("  Build dataset", "database-export-outline" if False else "export", "Primary")
        self.b_export.setMinimumHeight(38)
        self.b_export.clicked.connect(self.export)
        brow.addWidget(self.b_export)
        b2 = button("  Build && Train", "rocket-launch-outline")
        b2.setMinimumHeight(38)
        b2.clicked.connect(lambda: self.export(then_train=True))
        brow.addWidget(b2)
        brow.addStretch(1)
        cfg.lay.addLayout(brow)
        cfg.add(None)
        two.addWidget(cfg, 3)

        # ---------------- stats card
        st = Card("Label statistics")
        self.status_bar = StackedBar()
        st.add(self.status_bar)
        st.add(label("Objects per asset group", "SectionTitle"))
        self.group_chart = HBarChart()
        st.add(self.group_chart)
        st.add(label("Objects per class", "SectionTitle"))
        self.class_chart = HBarChart()
        st.add(self.class_chart)
        st.add(label("Images containing each class", "SectionTitle"))
        self.img_chart = HBarChart()
        st.add(self.img_chart)
        self.warn = label("", "Small", wrap=True)
        st.add(self.warn)
        st.add(None)
        two.addWidget(st, 2)
        lay.addLayout(two)

        # ---------------- versions table
        vc = Card("Dataset versions")
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Name", "Format", "Images", "Train", "Val", "Created", ""])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for c in range(1, 7):
            self.table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.table.setMinimumHeight(180)
        vc.add(self.table)
        lay.addWidget(vc)
        lay.addStretch(1)

    # ------------------------------------------------------------------
    def refresh(self):
        if self.project is None:
            return
        p = self.project
        st = p.stats()
        self.name.setText(timestamp_name("v"))
        self.status_bar.set_items([("Verified", st["status"]["verified"], STATUS_COLORS["verified"]),
                                   ("Needs review", st["status"]["review"], STATUS_COLORS["review"]),
                                   ("Unlabeled", st["status"]["unlabeled"], C["border2"])])
        self.class_chart.set_items([(c["name"], st["per_class"][i], c["color"]) for i, c in enumerate(p.classes)
                                    if st["per_class"][i] > 0])
        from ..railway import GROUP_COLOR, GROUPS

        order = [g for g, _, _ in GROUPS]
        self.group_chart.set_items([(g, n, GROUP_COLOR.get(g, C["muted"])) for g, n in
                                    sorted(st["per_group"].items(), key=lambda x: order.index(x[0]) if x[0] in order else 99)])
        self.img_chart.set_items([(c["name"], st["per_class_images"][i], c["color"]) for i, c in enumerate(p.classes)
                                  if st["per_class_images"][i] > 0])
        warns = []
        few = [f"{c['name']} ({st['per_class'][i]})" for i, c in enumerate(p.classes) if 0 < st["per_class"][i] < 20]
        empty = [c["name"] for i, c in enumerate(p.classes) if st["per_class"][i] == 0]
        if few:
            warns.append("• Few labels – aim for 50+: " + ", ".join(few))
        if empty:
            warns.append(f"• No labels yet ({len(empty)} classes, not learned): " + ", ".join(empty[:12]) +
                         ("…" if len(empty) > 12 else ""))
        if st["status"]["verified"] < 10:
            warns.append("• Fewer than 10 verified images – verify more for a useful model.")
        self.warn.setText("\n".join(warns) if warns else "Looks good! Balanced classes train best.")
        self.warn.setStyleSheet(f"color: {C['warning'] if warns else C['success']};")
        self._update_preview()
        self._fill_table()

    def _ratios(self):
        return (self.train_pct.value(), self.val_pct.value(), self.test_pct.value())

    def _update_preview(self):
        if self.project is None:
            return
        keys = select_images(self.project, self.include.currentData())
        sp = split_keys(keys, self._ratios(), self.seed.value())
        n_inst = sum(len(self.project.images[k].get("shapes", [])) for k in keys)
        extra = len(sp["train"]) * self.copies.value()
        self.s_ready.set_value(len(keys), "images selected")
        self.s_train.set_value(len(sp["train"]) + extra, f"+{extra} augmented" if extra else "")
        self.s_val.set_value(len(sp["val"]) or len(sp["train"]), "" if sp["val"] else "(uses train images)")
        self.s_inst.set_value(n_inst, f"{len(self.project.classes)} classes")
        self.preview.setText(f"Will create {len(sp['train']) + extra} train, {len(sp['val'])} val and {len(sp['test'])} "
                             f"test images.")
        self._update_fmt_hint(keys)

    def _update_fmt_hint(self, keys):
        """Rails (line classes) on a Detection dataset: lines are then straight, a Segmentation model follows curves."""
        from ..railway import shape_of

        p = self.project
        line_ids = {i for i, c in enumerate(p.classes) if shape_of(c) == "line"}
        names = sorted({p.classes[s["cls"]]["name"] for k in keys for s in p.images[k].get("shapes", [])
                        if s["cls"] in line_ids})
        show = bool(names) and self.fmt.currentData() == "yolo-detect"
        if show:
            self.fmt_hint.setText(f"{', '.join(names[:3])} will be shown as a line. With Detection the line is "
                                  "straight – fine for straight track; choose Segmentation so it also follows curves.")
        self.fmt_hint.setVisible(show)

    def _fill_table(self):
        ds = self.project.datasets
        self.table.setRowCount(len(ds))
        for r, d in enumerate(ds):
            c = d.get("counts", {})
            vals = [d.get("name"), FORMATS.get(d.get("format"), d.get("format")), d.get("total_images", 0),
                    c.get("train", {}).get("images", 0), c.get("val", {}).get("images", 0), d.get("created", "")]
            for col, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                if col == 0:
                    it.setIcon(icon("database-outline", C["accent"]))
                self.table.setItem(r, col, it)
            w = QWidget()
            hl = QHBoxLayout(w)
            hl.setContentsMargins(4, 2, 4, 2)
            hl.setSpacing(4)
            from ..mainwindow import open_folder

            b = button("", "folder-open-outline", tip="Open folder")
            b.setFixedSize(32, 28)
            b.clicked.connect(lambda _=False, pth=d["path"]: open_folder(pth))
            hl.addWidget(b)
            if d.get("format") != "coco":
                b2 = button("", "rocket-launch-outline", tip="Train on this dataset")
                b2.setFixedSize(32, 28)
                b2.clicked.connect(lambda _=False, pth=d["path"]: self.win.goto("train", dataset=pth))
                hl.addWidget(b2)
            b3 = button("", "delete-outline", "Danger", tip="Delete this version")
            b3.setFixedSize(32, 28)
            b3.clicked.connect(lambda _=False, pth=d["path"]: self._delete(pth))
            hl.addWidget(b3)
            self.table.setCellWidget(r, 6, w)
            self.table.setRowHeight(r, 38)

    def _delete(self, path):
        if QMessageBox.question(self, "Delete dataset", "Delete this dataset version and its files?") != QMessageBox.Yes:
            return
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass
        self.project.remove_dataset(path)
        self.project.save()
        self.refresh()

    # ------------------------------------------------------------------
    def export(self, then_train=False):
        p = self.project
        if p is None:
            return
        self.win.pages["annotate"].commit()
        name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in self.name.text().strip()) or timestamp_name("v")
        if (p.datasets_dir / name).exists():
            if QMessageBox.question(self, "Overwrite", f"Dataset '{name}' exists. Overwrite?") != QMessageBox.Yes:
                return
        fmt = self.fmt.currentData()
        if then_train and fmt == "coco":
            fmt = "yolo-segment" if p.stats()["polygons"] > p.stats()["boxes"] else "yolo-detect"
        aug = {k: cb.isChecked() for k, cb in self.aug.items()}
        aug["copies"] = self.copies.value()
        include = self.include.currentData()
        ratios = self._ratios()
        seed = self.seed.value()
        dlg = ProgressDialog("Building dataset", self)

        def job(ctx):
            return export_dataset(p, name, fmt, include, ratios, seed, aug, progress=ctx.report)

        def done(info):
            dlg.accept()
            if info is None:
                return
            p.add_dataset(info)
            p.save()
            self.refresh()
            self.win.project_changed()
            toast(f"Dataset '{name}' created · {info['total_images']} images", "success")
            if then_train:
                self.win.goto("train", dataset=info["path"])

        def err(msg):
            dlg.accept()
            QMessageBox.warning(self, "Dataset", msg.split("\n\n")[0])

        t = run_task(job, done, err, dlg.update_progress, parent=self)
        dlg.cancelled.connect(t.cancel)
        dlg.exec()
