"""Video tracking page: railway assets & defects in normal or 360° videos – find-timeline, asset register,
counting line, Excel report."""
from __future__ import annotations

import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame,
                               QGridLayout, QHBoxLayout, QHeaderView, QLabel, QListWidget, QListWidgetItem, QMenu,
                               QMessageBox, QScrollArea, QSlider, QSpinBox, QSplitter, QTableWidget,
                               QTableWidgetItem, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ..ai.engine import ENGINE
from ..ai.pano import DEFAULT_VIEWS, VIEW_PRESETS, PanoComposer, PanoViews, is_equirect
from ..ai.shapes import hull_of, scale_poly, shift_poly
from ..ai.tasks import run_task
from ..ai.tracking import (LineCounter, OverlayOptions, SnapshotStore, TrackSummary, analyze_video, asset_register,
                           counts_until, export_annotated_video, export_detections_csv, export_report_xlsx,
                           export_tracks_csv, fmt_time, hex_to_bgr, hud_lines, make_tracker_yaml, render_overlay,
                           render_views, trails_for)
from ..charts import Timeline
from ..config import CLASS_COLORS, VIDEO_EXTS
from ..project import timestamp_name
from ..railway import GROUP_COLOR, GROUP_ICON, GROUPS, infer_group, shape_of
from ..theme import C, icon
from ..widgets import ProgressDialog, button, divider, label, toast, tool_button
from .base import Page

PRETRAINED = "yolo26n.pt"


class VideoView(QWidget):
    lineChanged = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.img: QImage | None = None
        self.src_w = self.src_h = 0
        self.line = None
        self.line_mode = False
        self._drag = None
        self.placeholder = "Open a video (normal or 360°) or a camera to start"
        self.setMinimumSize(480, 300)
        self.setMouseTracking(True)

    def set_frame(self, img: QImage, src_w: int, src_h: int):
        self.img = img
        self.src_w, self.src_h = src_w, src_h
        self.update()

    def _target(self) -> QRectF:
        if not self.img or self.src_w == 0:
            return QRectF()
        s = min(self.width() / self.src_w, self.height() / self.src_h)
        w, h = self.src_w * s, self.src_h * s
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _to_src(self, p: QPointF):
        t = self._target()
        if t.isEmpty():
            return None
        x = (p.x() - t.left()) / t.width() * self.src_w
        y = (p.y() - t.top()) / t.height() * self.src_h
        return max(0, min(self.src_w, x)), max(0, min(self.src_h, y))

    def mousePressEvent(self, e):
        pt = self._to_src(e.position())
        if pt is not None and self.line_mode and e.button() == Qt.LeftButton:
            self._drag = [pt[0], pt[1], pt[0], pt[1]]
            self.update()

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            pt = self._to_src(e.position())
            if pt:
                self._drag[2], self._drag[3] = pt
                self.update()

    def mouseReleaseEvent(self, e):
        if self._drag is not None:
            d = self._drag
            self._drag = None
            if abs(d[2] - d[0]) + abs(d[3] - d[1]) > 10:
                self.line = tuple(d)
                self.line_mode = False
                self.setCursor(Qt.ArrowCursor)
                self.lineChanged.emit(self.line)
            self.update()

    def set_line_mode(self, on: bool):
        self.line_mode = on
        self.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(C["canvas"]))
        if self.img is None:
            p.setPen(QColor(C["muted"]))
            p.drawText(self.rect(), Qt.AlignCenter, self.placeholder)
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        t = self._target()
        p.drawImage(t, self.img)
        if self._drag is not None:
            sx, sy = t.width() / self.src_w, t.height() / self.src_h
            a = QPointF(t.left() + self._drag[0] * sx, t.top() + self._drag[1] * sy)
            b = QPointF(t.left() + self._drag[2] * sx, t.top() + self._drag[3] * sy)
            p.setPen(QPen(QColor(C["cyan"]), 3, Qt.DashLine))
            p.drawLine(a, b)
        if self.line_mode:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 170))
            r = QRectF(t.left() + 12, t.top() + 12, 330, 30)
            p.drawRoundedRect(r, 8, 8)
            p.setPen(QColor(C["cyan"]))
            p.drawText(r, Qt.AlignCenter, "Drag across the video to draw a counting line")


def bgr_to_qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def _card(title: str):
    f = QFrame()
    f.setObjectName("Card")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(8)
    if title:
        lay.addWidget(label(title, "SectionTitle"))
    return f, lay


class TrackPage(Page):
    title = "Video Tracking"

    def __init__(self, win):
        super().__init__(win)
        self.video_path: str | None = None
        self.camera_index: int | None = None
        self.fps = 30.0
        self.total = 0
        self.raw_w = self.raw_h = 0
        self.src_w = self.src_h = 0
        self.cache: list = []
        self.names: dict = {}
        self.colors_bgr: dict = {}
        self.colors_hex: dict = {}
        self.meta: dict = {}          # cls -> {"group", "defect"}
        self.analyzed = False
        self.task = None
        self.pos = 0
        self.play_cap = None
        self.pano: PanoViews | None = None
        self.summary = TrackSummary()
        self.snapshots = SnapshotStore()
        self.presence: dict[int, np.ndarray] = {}
        self.heat = None
        self.counter = LineCounter(None)
        self.line_events: list = []
        self.highlight = None
        self._line_mem: dict = {}     # rail track → which box diagonal it runs along (keeps lines steady)
        self._line_calib: dict = {}   # model class → where the rail sits inside its box (from the labels)
        self._last_disp = 0.0
        self._last_stats = 0.0
        self._last_frame = None
        self._raw_frame = None
        self._model_used = ""
        self._composer = None
        self._sel_tid = None
        self._heading = None          # 360 videos: direction of travel per frame (views turn with the track)

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 16, 22, 12)
        root.setSpacing(10)
        from ..widgets import PageHeader

        self.header = PageHeader("Video Tracking", "Find, track and count railway assets & defects in any video – "
                                                   "normal, drone or 360° trolley camera.")
        b = button("  Open video", "movie-open-outline", "Primary")
        b.clicked.connect(self.open_video_dialog)
        self.header.add_action(b)
        b = button("  Camera", "camera-outline")
        b.clicked.connect(self.open_camera)
        self.header.add_action(b)
        self.b_history = button("  Saved results", "history")
        self.b_history.setToolTip("Re-open an earlier analysis without processing the video again")
        self.b_history.clicked.connect(self._history_menu)
        self.header.add_action(self.b_history)
        self.b_export = button("  Export", "export")
        m = QMenu(self.b_export)
        m.addAction(icon("file-excel-outline"), "Asset && defect report (.xlsx + photos)…", self.export_report)
        m.addAction(icon("movie-open-outline"), "Annotated video (.mp4, 360° or normal)…", self.export_video)
        m.addAction(icon("file-document-outline"), "Asset register (.csv)…", self.export_tracks)
        m.addAction(icon("format-list-bulleted"), "All detections per frame (.csv)…", self.export_dets)
        m.addAction(icon("camera-iris"), "Snapshot of current frame (.png)…", self.snapshot)
        self.b_export.setMenu(m)
        self.header.add_action(self.b_export)
        root.addWidget(self.header)

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        root.addWidget(split, 1)
        split.addWidget(self._build_player())
        split.addWidget(self._build_side())
        split.setStretchFactor(0, 1)
        split.setSizes([1000, 400])
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

    # ================================================================ UI
    def _build_player(self):
        w = QFrame()
        w.setObjectName("Card")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)
        self.view = VideoView()
        self.view.lineChanged.connect(self._line_changed)
        lay.addWidget(self.view, 1)
        self.found_banner = QLabel("")
        self.found_banner.setVisible(False)
        lay.addWidget(self.found_banner)
        ctr = QHBoxLayout()
        ctr.setSpacing(6)
        self.b_play = tool_button("play", "Play / pause  (Space)", size=22)
        self.b_play.clicked.connect(self.toggle_play)
        ctr.addWidget(self.b_play)
        b = tool_button("skip-previous", "Previous frame")
        b.clicked.connect(lambda: self.seek(self.pos - 1))
        ctr.addWidget(b)
        b = tool_button("skip-next", "Next frame")
        b.clicked.connect(lambda: self.seek(self.pos + 1))
        ctr.addWidget(b)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderMoved.connect(self.seek)
        ctr.addWidget(self.slider, 1)
        self.time_label = label("00:00.0 / 00:00.0", "Small")
        self.time_label.setMinimumWidth(130)
        ctr.addWidget(self.time_label)
        self.speed = QComboBox()
        for s in ("0.25x", "0.5x", "1x", "1.5x", "2x", "4x"):
            self.speed.addItem(s, float(s[:-1]))
        self.speed.setCurrentText("1x")
        self.speed.currentIndexChanged.connect(self._update_timer)
        ctr.addWidget(self.speed)
        self.b_addframe = tool_button("image-plus", "Add this frame to the project images (current detections become "
                                                   "labels to review) – improves your model")
        self.b_addframe.clicked.connect(lambda: self._add_frame_to_dataset())
        ctr.addWidget(self.b_addframe)
        lay.addLayout(ctr)
        tl = QHBoxLayout()
        tl.addWidget(label("Found", "Small"))
        self.timeline = Timeline()
        self.timeline.seekRequested.connect(self.seek)
        tl.addWidget(self.timeline, 1)
        lay.addLayout(tl)
        self.progress_label = label("", "Small")
        lay.addWidget(self.progress_label)
        return w

    def _build_side(self):
        """Right panel: Setup / Display / Results tabs + a pinned action bar (no long scrolling)."""
        from PySide6.QtWidgets import QButtonGroup, QRadioButton, QTabWidget

        panel = QFrame()
        panel.setObjectName("Card")
        panel.setMinimumWidth(360)
        panel.setMaximumWidth(470)
        pl0 = QVBoxLayout(panel)
        pl0.setContentsMargins(0, 4, 0, 0)
        pl0.setSpacing(0)
        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        self.side_tabs = tabs
        pl0.addWidget(tabs, 1)

        def scroll_tab(title, ic):
            sa = QScrollArea()
            sa.setWidgetResizable(True)
            sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            body = QWidget()
            lay = QVBoxLayout(body)
            lay.setContentsMargins(14, 12, 14, 12)
            lay.setSpacing(8)
            sa.setWidget(body)
            tabs.addTab(sa, icon(ic), title)
            return lay

        # ============================ SETUP
        l0 = scroll_tab("Setup", "tune-variant")
        l0.addWidget(label("Source", "SectionTitle"))
        self.src_label = label("No video loaded – use 'Open video' above.", "Small", wrap=True)
        l0.addWidget(self.src_label)
        self.pano_on = QCheckBox("360° video – split into camera views")
        self.pano_on.setToolTip("For equirectangular 360° videos (e.g. trolley-mounted 360 camera). Each selected "
                                "virtual view is analysed like a normal camera.")
        self.pano_on.toggled.connect(self._pano_changed)
        l0.addWidget(self.pano_on)
        self.pano_box = QWidget()
        pl = QVBoxLayout(self.pano_box)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(6)
        self.view_list = QListWidget()
        self.view_list.setFixedHeight(128)
        for k, lbl, yaw, pitch, fov in VIEW_PRESETS:
            it = QListWidgetItem(f"{lbl}")
            it.setToolTip(f"yaw {yaw}°, pitch {pitch}°, FOV {fov}°")
            it.setData(Qt.UserRole, k)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if k in DEFAULT_VIEWS else Qt.Unchecked)
            self.view_list.addItem(it)
        self.view_list.itemChanged.connect(lambda _: self._pano_changed())
        pl.addWidget(self.view_list)
        pg = QGridLayout()
        pg.setVerticalSpacing(6)
        pg.addWidget(label("Front direction", "Small"), 0, 0)
        self.yaw = QDoubleSpinBox()
        self.yaw.setRange(-180, 180)
        self.yaw.setSuffix("°")
        self.yaw.setSingleStep(15)
        self.yaw.setToolTip("Rotate all views if the camera's 'front' is not the direction of travel")
        self.yaw.valueChanged.connect(lambda _: self._pano_changed())
        pg.addWidget(self.yaw, 0, 1)
        pg.addWidget(label("View size", "Small"), 1, 0)
        self.view_size = QComboBox()
        for t, wh in (("960×540", (960, 540)), ("1280×720", (1280, 720)), ("1920×1080", (1920, 1080))):
            self.view_size.addItem(t, wh)
        self.view_size.setCurrentIndex(1)
        self.view_size.currentIndexChanged.connect(lambda _: self._pano_changed())
        pg.addWidget(self.view_size, 1, 1)
        pg.setColumnStretch(1, 1)
        pl.addLayout(pg)
        l0.addWidget(self.pano_box)
        self.pano_box.setVisible(False)
        l0.addWidget(divider())

        l0.addWidget(label("Detection & tracking", "SectionTitle"))
        g = QGridLayout()
        g.setVerticalSpacing(6)
        g.addWidget(label("Model", "Small"), 0, 0)
        self.model = QComboBox()
        self.model.currentIndexChanged.connect(self._model_changed)
        g.addWidget(self.model, 0, 1)
        g.addWidget(label("Tracker", "Small"), 1, 0)
        self.tracker = QComboBox()
        self.tracker.addItem("ByteTrack (fast)", "bytetrack")
        self.tracker.addItem("BoT-SORT (camera motion)", "botsort")
        self.tracker.setCurrentIndex(1)
        self.tracker.setToolTip("BoT-SORT compensates camera motion – better for moving trolley / train cameras")
        g.addWidget(self.tracker, 1, 1)
        g.addWidget(label("Confidence", "Small"), 2, 0)
        cr = QHBoxLayout()
        self.conf = QSlider(Qt.Horizontal)
        self.conf.setRange(5, 95)
        self.conf.setValue(35)
        self.conf_lbl = label("0.35", "Small")
        self.conf.valueChanged.connect(lambda v: self.conf_lbl.setText(f"{v / 100:.2f}"))
        cr.addWidget(self.conf, 1)
        cr.addWidget(self.conf_lbl)
        g.addLayout(cr, 2, 1)
        g.addWidget(label("Image size", "Small"), 3, 0)
        self.imgsz = QComboBox()
        for sz in (480, 640, 800, 960, 1280):
            self.imgsz.addItem(str(sz), sz)
        self.imgsz.setCurrentText("640")
        self.imgsz.setToolTip("Use the same size the model was trained with (larger = small objects, slower)")
        g.addWidget(self.imgsz, 3, 1)
        g.addWidget(label("Shape", "Small"), 4, 0)
        from ..config import SETTINGS

        self.shapes = QCheckBox("Object outline, not a box")
        self.shapes.setChecked(bool(SETTINGS.get("track_shapes", True)))
        self.shapes.setToolTip("Every object is shown with its real outline (car-shaped, sleeper-shaped …) instead of a "
                               "rectangle.\nRails, tongue / check rails and wires become a centre line that follows "
                               "the rail and moves with it.\nWorks with any model: a detection model's boxes are "
                               "outlined with SAM, a segmentation model uses its own masks.")
        self.shapes.toggled.connect(lambda on: self._save_setting("track_shapes", bool(on)))
        g.addWidget(self.shapes, 4, 1)
        g.setColumnStretch(1, 1)
        l0.addLayout(g)
        self.adv_track = QCheckBox("More options")
        l0.addWidget(self.adv_track)
        adv = QWidget()
        ag = QGridLayout(adv)
        ag.setContentsMargins(0, 0, 0, 0)
        ag.setVerticalSpacing(6)
        ag.addWidget(label("Process every", "Small"), 0, 0)
        self.stride = QSpinBox()
        self.stride.setRange(1, 30)
        self.stride.setSuffix(" frame(s)")
        self.stride.setToolTip("Skip frames for faster analysis on CPU (1 = every frame, most accurate)")
        ag.addWidget(self.stride, 0, 1)
        ag.addWidget(label("Track memory", "Small"), 1, 0)
        self.buffer = QSpinBox()
        self.buffer.setRange(5, 600)
        self.buffer.setValue(45)
        self.buffer.setSuffix(" frames")
        self.buffer.setToolTip("How long a lost object keeps its ID (e.g. when hidden behind something)")
        ag.addWidget(self.buffer, 1, 1)
        ag.addWidget(label("Confirm after", "Small"), 2, 0)
        self.min_frames = QSpinBox()
        self.min_frames.setRange(1, 60)
        self.min_frames.setValue(3)
        self.min_frames.setSuffix(" frames")
        self.min_frames.setToolTip("An object is counted only after it was seen in this many frames "
                                   "(removes flicker / false alarms)")
        ag.addWidget(self.min_frames, 2, 1)
        ag.addWidget(label("Outline every", "Small"), 3, 0)
        self.shape_every = QSpinBox()
        self.shape_every.setRange(0, 15)
        self.shape_every.setSpecialValueText("Auto")
        self.shape_every.setSuffix(" frame(s)")
        self.shape_every.setValue(int(SETTINGS.get("track_shape_every", 0)))
        self.shape_every.setToolTip("How often each object's outline is measured again.\nAuto = every frame with an "
                                    "NVIDIA / AMD / Intel Arc GPU, every 3rd frame on a CPU.\nIn between, the last "
                                    "outline moves with the tracked object, so it still follows the video.")
        self.shape_every.valueChanged.connect(lambda v: self._save_setting("track_shape_every", int(v)))
        ag.addWidget(self.shape_every, 3, 1)
        self.tiled = QCheckBox("Small-object mode (tiles – clips, fasteners)")
        self.tiled.setToolTip("Also analyses 4 zoomed tiles of each HD frame. Finds small parts, ~3× slower.")
        ag.addWidget(self.tiled, 4, 0, 1, 2)
        self.beep = QCheckBox("Sound alert on new defect / object")
        self.beep.setChecked(True)
        ag.addWidget(self.beep, 5, 0, 1, 2)
        ag.setColumnStretch(1, 1)
        adv.setVisible(False)
        self.adv_track.toggled.connect(adv.setVisible)
        l0.addWidget(adv)
        l0.addWidget(divider())
        fr = QHBoxLayout()
        fr.addWidget(label("Find these assets / defects", "SectionTitle"), 1)
        b_all = tool_button("checkbox-multiple-marked-outline", "Select all")
        b_all.clicked.connect(lambda: self._check_all_classes(True))
        b_none = tool_button("checkbox-multiple-blank-outline", "Select none")
        b_none.clicked.connect(lambda: self._check_all_classes(False))
        fr.addWidget(b_all)
        fr.addWidget(b_none)
        l0.addLayout(fr)
        self.class_tree = QTreeWidget()
        self.class_tree.setHeaderHidden(True)
        self.class_tree.setMinimumHeight(160)
        l0.addWidget(self.class_tree, 1)

        # ============================ DISPLAY
        l2 = scroll_tab("Display", "eye-outline")
        self.view_mode_box = QWidget()
        vm = QVBoxLayout(self.view_mode_box)
        vm.setContentsMargins(0, 0, 0, 0)
        vm.setSpacing(4)
        vm.addWidget(label("360° video shown as", "SectionTitle"))
        self.vm_views = QRadioButton("Camera views (grid)")
        self.vm_pano = QRadioButton("360° panorama (equirectangular)")
        self.vm_views.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.vm_views)
        grp.addButton(self.vm_pano)
        self.vm_pano.toggled.connect(lambda _: self._view_mode_changed())
        vm.addWidget(self.vm_views)
        vm.addWidget(self.vm_pano)
        vm.addWidget(divider())
        l2.addWidget(self.view_mode_box)
        self.view_mode_box.setVisible(False)
        l2.addWidget(label("Overlay", "SectionTitle"))
        g2 = QGridLayout()
        self.opt = {}
        for i, (k, t, on) in enumerate([("masks", "Outlines (shape)", True), ("boxes", "Boxes", False),
                                         ("labels", "Class names", True), ("ids", "Track IDs", True),
                                         ("conf", "Confidence", False), ("trails", "Motion trails", False),
                                         ("hud", "Info overlay", True), ("heatmap", "Heatmap", False)]):
            cb = QCheckBox(t)
            cb.setChecked(on)
            cb.toggled.connect(lambda _=False: self._rerender())
            self.opt[k] = cb
            g2.addWidget(cb, i // 2, i % 2)
        self.opt["masks"].setToolTip("Each object's real outline; rails as a centre line. Objects without an outline "
                                     "(analysed with 'Object outline' off) are shown with their box.")
        self.opt["boxes"].setToolTip("Rectangles around the objects (also on top of the outlines when both are ticked)")
        l2.addLayout(g2)
        l2.addWidget(divider())
        l2.addWidget(label("Counting line", "SectionTitle"))
        l2.addWidget(label("Objects whose centre crosses the line are counted (IN / OUT).", "Small", wrap=True))
        lr = QHBoxLayout()
        self.b_line = button("  Draw line", "vector-line", checkable=True)
        self.b_line.setToolTip("Drag across the video to draw a counting line")
        self.b_line.toggled.connect(self.view.set_line_mode)
        lr.addWidget(self.b_line)
        b = button("  Sleeper counter", "view-sequential-outline")
        b.setToolTip("Place a horizontal line across the track – sleepers / clips passing under the camera are counted")
        b.clicked.connect(self.auto_line)
        lr.addWidget(b)
        b = button("", "close", tip="Remove counting line")
        b.clicked.connect(self._clear_line)
        lr.addWidget(b)
        lr.addStretch(1)
        l2.addLayout(lr)
        l2.addStretch(1)

        # ============================ RESULTS
        rt = QWidget()
        rl = QVBoxLayout(rt)
        rl.setContentsMargins(14, 12, 14, 12)
        rl.setSpacing(8)
        tabs.addTab(rt, icon("format-list-bulleted"), "Results")
        self.stats_grid = QGridLayout()
        self.stats_grid.setVerticalSpacing(3)
        rl.addLayout(self.stats_grid)
        self.line_label = label("", "Small", wrap=True)
        rl.addWidget(self.line_label)
        rl.addWidget(divider())
        h = QHBoxLayout()
        h.addWidget(label("Asset register", "SectionTitle"))
        h.addStretch(1)
        self.log_filter = QComboBox()
        self.log_filter.addItem("All", "all")
        self.log_filter.addItem("Assets", "assets")
        self.log_filter.addItem("Defects", "defects")
        self.log_filter.addItem("Rejected", "rejected")
        self.log_filter.currentIndexChanged.connect(lambda _: self._update_log())
        h.addWidget(self.log_filter)
        rl.addLayout(h)
        self.log_count = label("", "Small")
        rl.addWidget(self.log_count)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Asset ID", "Object", "Seen at", "Dur."])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setMinimumHeight(120)
        self.table.cellClicked.connect(self._log_clicked)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._log_menu)
        rl.addWidget(self.table, 1)
        # asset detail
        self.detail = QFrame()
        self.detail.setStyleSheet(f"QFrame {{ background: {C['bg2']}; border-radius: 10px; }}")
        dl = QHBoxLayout(self.detail)
        dl.setContentsMargins(8, 8, 8, 8)
        dl.setSpacing(10)
        self.detail_img = QLabel()
        self.detail_img.setFixedSize(128, 96)
        self.detail_img.setAlignment(Qt.AlignCenter)
        self.detail_img.setStyleSheet(f"background: {C['canvas']}; border-radius: 6px;")
        dl.addWidget(self.detail_img)
        dc = QVBoxLayout()
        dc.setSpacing(4)
        self.detail_text = label("Select an asset to see its photo.", "Small", wrap=True)
        dc.addWidget(self.detail_text, 1)
        drow = QHBoxLayout()
        self.b_reject = button(" Reject", "close-circle-outline", tip="Wrong detection – remove it from counts and "
                                                                       "reports (can be restored)")
        self.b_reject.clicked.connect(self._toggle_reject)
        self.b_reject.setEnabled(False)
        drow.addWidget(self.b_reject)
        drow.addStretch(1)
        dc.addLayout(drow)
        dl.addLayout(dc, 1)
        rl.addWidget(self.detail)

        # ============================ pinned action bar
        bar = QFrame()
        bar.setStyleSheet(f"QFrame {{ border-top: 1px solid {C['border']}; background: transparent; }}")
        br = QHBoxLayout(bar)
        br.setContentsMargins(12, 10, 12, 12)
        br.setSpacing(8)
        self.b_analyze = button("  Analyze && track", "radar", "Primary")
        self.b_analyze.setMinimumHeight(38)
        self.b_analyze.clicked.connect(self.analyze)
        br.addWidget(self.b_analyze, 1)
        self.b_stop = button("", "stop", "Danger", tip="Stop analysis")
        self.b_stop.setMinimumHeight(38)
        self.b_stop.setEnabled(False)
        self.b_stop.clicked.connect(self.stop_analysis)
        br.addWidget(self.b_stop)
        self.b_report = button("", "file-excel-outline", tip="Asset & defect report (.xlsx)")
        self.b_report.setMinimumHeight(38)
        self.b_report.clicked.connect(self.export_report)
        br.addWidget(self.b_report)
        pl0.addWidget(bar)
        return panel

    @staticmethod
    def _save_setting(key, value):
        from ..config import SETTINGS

        SETTINGS.set(key, value)

    def _check_all_classes(self, on: bool):
        for k in range(self.class_tree.topLevelItemCount()):
            self.class_tree.topLevelItem(k).setCheckState(0, Qt.Checked if on else Qt.Unchecked)

    # ============================================================ project
    def refresh(self):
        if self.project is None:
            return
        cur = self.model.currentData()
        self.model.blockSignals(True)
        self.model.clear()
        for m in self.project.models:
            if Path(m["path"]).exists():
                tag = " (active)" if m["path"] == self.project.active_model else ""
                self.model.addItem(icon("brain", C["accent"]), f"{m['name']}{tag}", m["path"])
        self.model.addItem(icon("cube-outline"), "Pretrained YOLO26n – 80 common objects (demo)", PRETRAINED)
        want = cur or self.project.active_model
        i = self.model.findData(want) if want else 0
        self.model.setCurrentIndex(max(0, i))
        self.model.blockSignals(False)
        if self.model.currentData() != getattr(self, "_loaded_model", None):
            self._model_changed()
        elif getattr(self, "_raw_names", None) and not (self.task is not None and self.task.isRunning()):
            # project classes may have been renamed / recoloured meanwhile (e.g. standard railway names)
            old = dict(self.names)
            ticked = set(self._selected_classes())
            self._set_names(self._raw_names)
            if self.names != old:
                self._fill_class_tree(pretrained=(self.model.currentData() == PRETRAINED))
                for k in range(self.class_tree.topLevelItemCount()):
                    gi = self.class_tree.topLevelItem(k)
                    for j in range(gi.childCount()):
                        it = gi.child(j)
                        it.setCheckState(0, Qt.Checked if it.data(0, Qt.UserRole) in ticked else Qt.Unchecked)
                if self.analyzed:
                    self._rerender()
        self._update_buttons()

    def on_navigate(self, model=None, **kw):
        if model:
            i = self.model.findData(model)
            if i >= 0:
                self.model.setCurrentIndex(i)

    def on_hide(self):
        self.pause()

    def shutdown(self):
        self.pause()
        if self.task is not None and self.task.isRunning():
            self.task.cancel()
            self.task.wait(3000)

    def _class_meta(self, name: str):
        if self.project is not None:
            # model names may be older names of a renamed class (e.g. "sleeper" → "PSC sleeper")
            j = self.project.class_lookup().get(name.lower(), -1)
            if j < 0:
                from ..railway import standard_name

                j = self.project.class_lookup().get((standard_name(name) or "").lower(), -1)
            if j >= 0:
                m = self.project.class_meta(j)
                return j, m
        g = infer_group(name)
        return -1, {"group": g, "defect": g == "Defects", "shape": shape_of({"name": name})}

    def _model_changed(self):
        path = self.model.currentData()
        if not path:
            return
        try:
            names = ENGINE.model_class_names(ENGINE.ensure_weight(PRETRAINED) if path == PRETRAINED else path)
        except Exception as e:
            self.class_tree.clear()
            self.class_tree.addTopLevelItem(QTreeWidgetItem([f"Could not load model: {e}"]))
            return
        self._loaded_model = path
        self._set_names({i: n for i, n in enumerate(names)})
        self._fill_class_tree(pretrained=(path == PRETRAINED))

    def _set_names(self, names: dict):
        self._raw_names = dict(names)       # as the model knows them
        self.names = dict(names)
        self.colors_hex, self.meta = {}, {}
        self._line_calib = {}
        try:
            cal = self.project.line_calibration() if self.project is not None else {}
        except Exception:
            cal = {}
        for i, n in self.names.items():
            j, m = self._class_meta(str(n))
            if j >= 0:      # show the project's (standard) class name, e.g. model "sleeper" → "PSC sleeper"
                self.names[i] = self.project.classes[j]["name"]
                if cal.get(j):
                    self._line_calib[i] = cal[j]
            self.meta[i] = m
            self.colors_hex[i] = self.project.class_color(j) if j >= 0 else CLASS_COLORS[i % len(CLASS_COLORS)]
        self.colors_bgr = {i: hex_to_bgr(c) for i, c in self.colors_hex.items()}

    def _fill_class_tree(self, pretrained=False):
        self.class_tree.blockSignals(True)
        self.class_tree.clear()
        order = [g for g, _, _ in GROUPS]
        groups: dict[str, list[int]] = {}
        for i in self.names:
            groups.setdefault(self.meta[i]["group"], []).append(i)
        for g in sorted(groups, key=lambda g: (order.index(g) if g in order else 99, g)):
            gi = QTreeWidgetItem([f"{g}  ({len(groups[g])})"])
            gi.setIcon(0, icon(GROUP_ICON.get(g, "shape-outline"), GROUP_COLOR.get(g, C["muted"])))
            gi.setFlags(gi.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsAutoTristate)
            self.class_tree.addTopLevelItem(gi)
            for i in groups[g]:
                n = self.names[i]
                it = QTreeWidgetItem([n])
                it.setIcon(0, icon("alert-octagon-outline" if self.meta[i]["defect"] else "circle", self.colors_hex[i]))
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setData(0, Qt.UserRole, i)
                on = (not pretrained) or n in ("person", "car", "train", "traffic light")
                it.setCheckState(0, Qt.Checked if on else Qt.Unchecked)
                gi.addChild(it)
        self.class_tree.expandAll() if len(self.names) <= 40 else None
        self.class_tree.blockSignals(False)

    def _selected_classes(self):
        ids = []
        for k in range(self.class_tree.topLevelItemCount()):
            gi = self.class_tree.topLevelItem(k)
            for j in range(gi.childCount()):
                it = gi.child(j)
                if it.checkState(0) == Qt.Checked and it.data(0, Qt.UserRole) is not None:
                    ids.append(int(it.data(0, Qt.UserRole)))
        return ids

    def _defect_ids(self):
        return {i for i, m in self.meta.items() if m.get("defect")}

    def _line_ids(self):
        """Classes drawn as a line (rails, tongue / check rails, wires) instead of a box."""
        return {i for i, m in self.meta.items() if m.get("shape") == "line"}

    def _meta_fn(self, c):
        return self.meta.get(c, {"group": "Other", "defect": False})

    # ============================================================== source
    def open_video_dialog(self):
        exts = " ".join("*" + e for e in sorted(VIDEO_EXTS))
        f, _ = QFileDialog.getOpenFileName(self, "Open video", "", f"Videos ({exts});;All files (*)")
        if f:
            self.open_video(f)

    def open_video(self, path: str, ask_saved: bool = True):
        if self.task is not None and self.task.isRunning():
            toast("Stop the current analysis first", "warning")
            return
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            QMessageBox.warning(self, "Video", "Could not open this video file.\n\nTip: Insta360 .insv files must "
                                              "first be exported as 360° MP4 (equirectangular) in Insta360 Studio.")
            return
        self.pause()
        self.video_path = str(path)
        self.camera_index = None
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if self.fps <= 1 or self.fps > 240:
            self.fps = 30.0
        self.total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            QMessageBox.warning(self, "Video", "Could not read frames from this video.")
            return
        self.raw_h, self.raw_w = frame.shape[:2]
        self._raw_frame = frame
        eq = is_equirect(self.raw_w, self.raw_h)
        self._heading = self._load_heading(path) if eq else None
        self.pano_on.blockSignals(True)
        self.pano_on.setChecked(eq)
        self.pano_on.blockSignals(False)
        self.pano_box.setVisible(eq)
        self.view_mode_box.setVisible(eq)
        self.vm_pano.blockSignals(True)
        (self.vm_pano if eq else self.vm_views).setChecked(True)   # 360 videos are shown as 360° by default
        self.vm_pano.blockSignals(False)
        self.b_line.setEnabled(not eq)
        self._build_pano()
        self._reset_analysis()
        self._show_raw(frame)
        self.slider.setRange(0, max(0, self.total - 1))
        self.src_label.setText(f"{Path(path).name}\n{self.raw_w}×{self.raw_h} · {self.fps:.1f} fps · "
                               f"{self.total} frames · {fmt_time(self.total / self.fps)}"
                               + ("\n360° equirectangular video detected" if eq else "")
                               + ("\nDirection of travel: followed automatically (heading file)" if self._heading
                                  else ""))
        if eq:
            toast("360° video detected – it will be split into the selected camera views", "info", 4500)
        self._update_time()
        self._update_buttons()
        self.side_tabs.setCurrentIndex(0)
        saved = self._find_saved(path) if ask_saved else None
        if saved is not None and QMessageBox.question(
                self, "Saved results", f"This video was analysed before ({saved[1]}).\n\nLoad the saved results "
                                       f"instead of analysing again?") == QMessageBox.Yes:
            self._load_analysis(saved[0])

    def open_camera(self):
        from PySide6.QtWidgets import QInputDialog

        idx, ok = QInputDialog.getInt(self, "Camera", "Camera index (0 = default webcam):", 0, 0, 10)
        if not ok:
            return
        cap = cv2.VideoCapture(idx)
        ok2, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        if not ok2:
            QMessageBox.warning(self, "Camera", f"Could not open camera {idx}.")
            return
        self.pause()
        self.camera_index = idx
        self.video_path = None
        self.fps = 30.0
        self.total = 0
        self.raw_h, self.raw_w = frame.shape[:2]
        self._raw_frame = frame
        self._build_pano()
        self._reset_analysis()
        self._show_raw(frame)
        self.src_label.setText(f"Camera {idx} · {self.raw_w}×{self.raw_h}\nPress 'Analyze & track' to start live "
                               f"tracking. The stream is recorded so you can replay and export it.")
        self._update_buttons()

    # ---------------------------------------------------------------- 360
    def _selected_views(self):
        return [self.view_list.item(r).data(Qt.UserRole) for r in range(self.view_list.count())
                if self.view_list.item(r).checkState() == Qt.Checked]

    def _build_pano(self):
        if self.pano_on.isChecked():
            w, h = self.view_size.currentData()
            self.pano = PanoViews(self._selected_views(), w, h, self.yaw.value(), heading=self._heading)
            self.src_w, self.src_h = self.pano.mosaic_size()
        else:
            self.pano = None
            self.src_w, self.src_h = self.raw_w, self.raw_h
        self._composer = None
        self.view_mode_box.setVisible(self.pano is not None)

    def _pano_changed(self):
        self.pano_box.setVisible(self.pano_on.isChecked())
        if self.task is not None and self.task.isRunning():
            return
        if self.analyzed:
            if QMessageBox.question(self, "Change views", "Changing the 360° settings clears the current analysis. "
                                                          "Continue?") != QMessageBox.Yes:
                self._sync_pano_controls()
                return
            self._reset_analysis()
        self._build_pano()
        self._clear_line()
        if self._raw_frame is not None:
            self._show_raw(self._raw_frame)

    def _sync_pano_controls(self):
        """Put the 360° controls back to the settings used by the current analysis."""
        ws = (self.pano_on, self.view_list, self.yaw, self.view_size)
        for w in ws:
            w.blockSignals(True)
        self.pano_on.setChecked(self.pano is not None)
        if self.pano is not None:
            for r in range(self.view_list.count()):
                it = self.view_list.item(r)
                it.setCheckState(Qt.Checked if it.data(Qt.UserRole) in self.pano.views else Qt.Unchecked)
            self.yaw.setValue(self.pano.yaw_offset)
            i = self.view_size.findData((self.pano.out_w, self.pano.out_h))
            if i >= 0:
                self.view_size.setCurrentIndex(i)
        for w in ws:
            w.blockSignals(False)
        self.pano_box.setVisible(self.pano is not None)

    def _prep(self, raw):
        """Raw video frame → frame in analysis space (360 mosaic or unchanged)."""
        return self.pano.mosaic(raw, self.pos) if self.pano is not None else raw

    def _show_raw(self, raw):
        frame = self._prep(raw)
        self._last_frame = frame
        dets = self.cache[self.pos] if self.pos < len(self.cache) else []
        self._render(frame, dets or [], self.pos)

    def _reset_analysis(self):
        self.cache = []
        self.analyzed = False
        self.summary = TrackSummary(self.min_frames.value())
        self.snapshots = SnapshotStore()
        self.presence = {}
        self.heat = np.zeros((36, 64), np.float32)
        self.counter = LineCounter(self.view.line)
        self.line_events = []
        self.highlight = None
        self._line_mem = {}
        self.pos = 0
        self.table.setRowCount(0)
        self.timeline.set_data(self.total, [], 0, [])
        self.found_banner.setVisible(False)
        self._update_stats()
        if hasattr(self, "detail_img"):
            self._show_detail(None)
        if self.play_cap is not None:
            self.play_cap.release()
            self.play_cap = None

    def _update_buttons(self):
        has_src = self.video_path is not None or self.camera_index is not None
        running = self.task is not None and self.task.isRunning()
        self.b_analyze.setEnabled(has_src and not running)
        self.b_stop.setEnabled(running)
        self.b_export.setEnabled(self.analyzed and self.video_path is not None and not running)
        self.b_report.setEnabled(self.analyzed and not running)
        self.b_addframe.setEnabled(self._last_frame is not None and not running and self.project is not None)
        self.b_play.setEnabled(self.video_path is not None and not running)
        self.slider.setEnabled(self.video_path is not None and not running)
        for w in (self.pano_on, self.view_list, self.yaw, self.view_size):
            w.setEnabled(not running)

    # ============================================================ analysis
    def analyze(self):
        if self.task is not None and self.task.isRunning():
            return
        model = self.model.currentData()
        if not model:
            QMessageBox.information(self, "Model", "Train a model first, or use the pretrained model.")
            return
        if model == PRETRAINED:
            model = ENGINE.ensure_weight(PRETRAINED)
        classes = self._selected_classes()
        if not classes:
            QMessageBox.information(self, "Objects", "Tick at least one asset / defect to find.")
            return
        if self.pano_on.isChecked() and not self._selected_views():
            QMessageBox.information(self, "360° views", "Select at least one camera view.")
            return
        self.pause()
        self._build_pano()
        self._reset_analysis()
        tracker_cfg = make_tracker_yaml(self.tracker.currentData(), self.buffer.value(),
                                        (self.project.root / ".cache") if self.project else Path("."))
        every = self.shape_every.value() or (1 if ENGINE.gpu_device() else 3)
        params = {"conf": self.conf.value() / 100, "iou": 0.5, "imgsz": self.imgsz.currentData(),
                  "classes": classes if len(classes) < len(self.names) else None, "stride": self.stride.value(),
                  "tracker_cfg": tracker_cfg, "masks": True, "tiled": self.tiled.isChecked(),
                  "shapes": self.shapes.isChecked(), "shape_every": every, "line_classes": self._line_ids(),
                  "line_calib": dict(self._line_calib)}
        source = self.camera_index if self.camera_index is not None else self.video_path
        record = None
        if self.camera_index is not None:
            record = str(self.project.videos_dir / f"camera_{timestamp_name('rec')}.mp4")
            self._record_path = record
        cache, pano, snaps = self.cache, self.pano, self.snapshots
        self._model_used = Path(str(self.model.currentData())).name
        self._defects = self._defect_ids()

        def job(ctx):
            return analyze_video(ctx, source, model, params, cache, record, pano=pano, snapshots=snaps)

        self.task = run_task(job, self._analysis_done, self._analysis_error, self._analysis_progress,
                             self._analysis_frame, parent=self)
        self._update_buttons()
        self.side_tabs.setCurrentIndex(2)
        self.progress_label.setText("Loading model…")

    def stop_analysis(self):
        if self.task is not None:
            self.task.cancel()
            self.progress_label.setText("Stopping…")

    def _analysis_progress(self, i, n, msg):
        if n:
            self.progress_label.setText(f"Analyzing {i}/{n} frames ({100 * i / n:.0f}%) · {msg}")
        else:
            self.progress_label.setText(f"Live · {i} frames · {msg}")

    def _analysis_frame(self, item):
        _, idx, frame, dets = item[:4]
        self.pos = idx
        self._last_frame = frame
        if len(item) > 4 and item[4] is not None:
            self._raw_frame = item[4]
        view_of = self.pano.view_of if self.pano is not None else None
        confirmed = self.summary.update(idx, dets, view_of)
        for d in dets:
            arr = self.presence.get(d[1])
            need = idx + 1
            if arr is None or len(arr) < need:
                size = max(self.total, need) if self.total else max(need * 2, 1024)
                new = np.zeros(size, bool)
                if arr is not None:
                    new[: len(arr)] = arr
                arr = new
                self.presence[d[1]] = arr
            arr[idx] = True
            cx = (d[3] + d[5]) / 2 / max(1, self.src_w)
            cy = (d[4] + d[6]) / 2 / max(1, self.src_h)
            self.heat[min(35, int(cy * 36)), min(63, int(cx * 64))] += 1
        if self.counter.line:
            self.line_events += self.counter.update(idx, dets)
        if confirmed:
            self._on_found(confirmed, idx)
        now = time.time()
        if now - self._last_disp > 0.03:
            self._last_disp = now
            self._render(frame, dets, idx)
            if self.total:
                self.slider.setValue(idx)
            self._update_time()
        if now - self._last_stats > 0.5:
            self._last_stats = now
            self._update_stats(dets)
            self._update_timeline()
            self._update_log()

    def _on_found(self, tids, idx):
        defects, assets = [], []
        for tid in tids:
            t = self.summary.tracks[tid]
            c = TrackSummary.cls_of(t)
            (defects if self.meta.get(c, {}).get("defect") else assets).append(f"{self.names.get(c, c)} #{tid}")
        tm = fmt_time(idx / self.fps)
        if defects:
            self.found_banner.setText(f"⚠  DEFECT: {', '.join(defects[:3])}{'…' if len(defects) > 3 else ''}  at {tm}")
            self.found_banner.setStyleSheet(f"background: {C['danger_soft']}; color: #FCA5A5; border: 1px solid #7F1D1D;"
                                            f" border-radius: 8px; padding: 6px 12px; font-weight: 700;")
        else:
            self.found_banner.setText(f"●  Found {', '.join(assets[:4])}{'…' if len(assets) > 4 else ''}  at {tm}")
            self.found_banner.setStyleSheet(f"background: {C['success_soft']}; color: #86EFAC; border: 1px solid "
                                            f"#166534; border-radius: 8px; padding: 6px 12px; font-weight: 600;")
        self.found_banner.setVisible(True)
        if self.beep.isChecked() and (defects or len(self.summary.tracks) < 200):
            from PySide6.QtWidgets import QApplication

            QApplication.beep()

    def _analysis_done(self, res):
        self._update_buttons()
        if res is None:
            self.progress_label.setText("Analysis failed")
            return
        if self.camera_index is not None and getattr(self, "_record_path", None) and Path(self._record_path).exists():
            self.video_path = self._record_path
            self.camera_index = None
            self.total = res["frames"]
            self.fps = res["fps"]
            self.src_label.setText(f"Camera recording: {Path(self.video_path).name}\n{self.total} frames")
        else:
            self.total = max(self.total, len(self.cache))
        self.presence = {}
        for i, dets in enumerate(self.cache):
            for d in dets or ():
                if not self.summary.is_confirmed(d[0]):
                    continue
                arr = self.presence.get(d[1])
                if arr is None:
                    arr = np.zeros(self.total, bool)
                    self.presence[d[1]] = arr
                if i < len(arr):
                    arr[i] = True
        self.analyzed = True
        self._recount_line()
        self.slider.setRange(0, max(0, self.total - 1))
        self._update_buttons()
        self._update_timeline()
        self._update_log()
        self._update_stats(self.cache[self.pos] if self.pos < len(self.cache) else [])
        conf = self.summary.confirmed()
        n_def = sum(1 for t in conf if self.meta.get(TrackSummary.cls_of(t), {}).get("defect"))
        el = res.get("elapsed", 0)
        self.progress_label.setText(f"{'Stopped' if res.get('cancelled') else 'Done'} · {len(self.cache)} frames in "
                                    f"{el:.0f}s · {len(conf) - n_def} assets · {n_def} defects. "
                                    f"Export → Asset & defect report for the Excel register.")
        toast(f"Tracking finished: {len(conf) - n_def} assets, {n_def} defects", "error" if n_def else "success", 6000)
        if res.get("shape_note"):
            toast(res["shape_note"] + " – boxes are shown instead.", "warning", 9000)
        self._save_analysis()

    def _analysis_error(self, msg):
        self._update_buttons()
        self.progress_label.setText("Error")
        QMessageBox.critical(self, "Tracking error", msg)

    # ============================================================ render
    def _hidden_ids(self):
        mf = self.summary.min_frames
        return {tid for tid, t in self.summary.tracks.items() if t["frames"] < mf or t.get("rejected")}

    def _opts(self) -> OverlayOptions:
        o = {k: cb.isChecked() for k, cb in self.opt.items()}
        o["highlight"] = self.highlight
        o["defects"] = self._defect_ids()
        o["hide_ids"] = self._hidden_ids()
        o["line_classes"] = self._line_ids()
        o["line_memory"] = self._line_mem
        o["line_calib"] = self._line_calib
        return OverlayOptions(**o)

    def _pano_display(self) -> bool:
        return self.pano is not None and self.vm_pano.isChecked() and self._raw_frame is not None

    def _render_panorama(self, dets, idx, opts, tr, lc, hud):
        raw = self._raw_frame
        dw = min(2400, raw.shape[1])
        dw -= dw % 2
        dh = dw // 2
        if self._composer is None or self._composer.eq_w != dw:
            self._composer = PanoComposer(self.pano, dw, dh)
        views = self.pano.render(raw, idx)
        ann, masks = render_views(views, dets, self.pano, self.names, self.colors_bgr, opts, tr, self.view.line, lc,
                                  hud)
        out = self._composer.compose(raw, ann, masks, self.pano.yaw_at(idx))
        self.view.set_frame(bgr_to_qimage(out), dw, dh)

    def _view_mode_changed(self):
        pano = self.vm_pano.isChecked()
        self.b_line.setEnabled(not pano)
        if pano:
            self.b_line.setChecked(False)
        self._rerender()

    def _render(self, frame, dets, idx):
        opts = self._opts()
        if self._pano_display():
            tr = trails_for(self.cache, idx, opts.trail_len) if opts.trails else None
            lc = counts_until(self.line_events, idx) if self.view.line else None
            visible = [d for d in dets if d[0] not in opts.hide_ids]
            hud = hud_lines(visible, self.names, idx, self.fps,
                            sum(1 for t in self.summary.confirmed() if t["first"] <= idx))
            opts.heatmap = False
            self._render_panorama(dets, idx, opts, tr, lc, hud)
            return
        s = min(1.0, 1600 / max(1, frame.shape[1]))
        tr = trails_for(self.cache, idx, opts.trail_len) if opts.trails else None
        line = self.view.line
        lc = counts_until(self.line_events, idx) if line else None
        visible = [d for d in dets if d[0] not in opts.hide_ids]
        hud = hud_lines(visible, self.names, idx, self.fps,
                        sum(1 for t in self.summary.confirmed() if t["first"] <= idx))
        if s < 1.0:
            frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            dets = [(d[0], d[1], d[2], d[3] * s, d[4] * s, d[5] * s, d[6] * s, scale_poly(d[7], s)) for d in dets]
            if tr:
                tr = {k: [(int(x * s), int(y * s)) for x, y in v] for k, v in tr.items()}
            if line:
                line = tuple(v * s for v in line)
        out = render_overlay(frame, dets, self.names, self.colors_bgr, opts, tr, line, lc, hud, self.heat)
        if self.pano is not None:
            self.pano.draw_labels(out, s)
        self.view.set_frame(bgr_to_qimage(out), self.src_w, self.src_h)

    def _rerender(self):
        if self._last_frame is not None:
            dets = self.cache[self.pos] if self.pos < len(self.cache) else []
            self._render(self._last_frame, dets or [], self.pos)

    # ============================================================ playback
    def _ensure_cap(self):
        if self.play_cap is None and self.video_path:
            self.play_cap = cv2.VideoCapture(self.video_path)
            self._cap_pos = 0
        return self.play_cap

    def seek(self, idx: int):
        if self.video_path is None or (self.task is not None and self.task.isRunning()):
            return
        idx = max(0, min(max(0, self.total - 1), int(idx)))
        cap = self._ensure_cap()
        if cap is None:
            return
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, raw = cap.read()
        if not ok:
            return
        self._cap_pos = idx + 1
        self._show(idx, raw)

    def _show(self, idx, raw):
        self.pos = idx
        self._raw_frame = raw
        frame = self._prep(raw)
        self._last_frame = frame
        dets = self.cache[idx] if idx < len(self.cache) else []
        self._render(frame, dets or [], idx)
        self.slider.blockSignals(True)
        self.slider.setValue(idx)
        self.slider.blockSignals(False)
        self.timeline.set_pos(idx)
        self._update_time()
        if time.time() - self._last_stats > 0.25 or not self.timer.isActive():
            self._last_stats = time.time()
            self._update_stats(dets or [])

    def toggle_play(self):
        if self.timer.isActive():
            self.pause()
        else:
            self.play()

    def play(self):
        if self.video_path is None:
            return
        if self.pos >= self.total - 1:
            self.seek(0)
        cap = self._ensure_cap()
        if cap is None:
            return
        if getattr(self, "_cap_pos", None) != self.pos + 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, self.pos + 1)
            self._cap_pos = self.pos + 1
        self._update_timer()
        self.timer.start()
        self.b_play.setIcon(icon("pause", C["text2"], "#FFFFFF"))

    def pause(self):
        self.timer.stop()
        self.b_play.setIcon(icon("play", C["text2"], "#FFFFFF"))

    def _update_timer(self):
        sp = self.speed.currentData() or 1.0
        self.timer.setInterval(max(5, int(1000 / (self.fps * sp))))

    def _tick(self):
        cap = self._ensure_cap()
        ok, raw = cap.read() if cap is not None else (False, None)
        if not ok:
            self.pause()
            return
        idx = self._cap_pos
        self._cap_pos += 1
        self._show(idx, raw)
        if idx >= self.total - 1:
            self.pause()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Space:
            self.toggle_play()
        elif e.key() == Qt.Key_Right:
            self.seek(self.pos + 1)
        elif e.key() == Qt.Key_Left:
            self.seek(self.pos - 1)
        else:
            super().keyPressEvent(e)

    # =============================================================== stats
    def _update_time(self):
        self.time_label.setText(f"{fmt_time(self.pos / self.fps)} / {fmt_time(self.total / self.fps if self.total else 0)}")

    def _update_stats(self, dets=None):
        while self.stats_grid.count():
            it = self.stats_grid.takeAt(0)
            if it.widget():
                it.widget().hide()          # hide at once – deleteLater() alone leaves a ghost for one paint
                it.widget().deleteLater()
        hidden = self._hidden_ids()
        dets = [d for d in (dets or []) if d[0] not in hidden]
        now = Counter(d[1] for d in dets)
        uniq = self.summary.per_class_unique()
        by_group: dict[str, int] = {}
        for c, n in uniq.items():
            g = self.meta.get(c, {}).get("group", "Other")
            by_group[g] = by_group.get(g, 0) + n
        r = 0
        if by_group:
            wrap = QWidget()
            fl = QHBoxLayout(wrap)
            fl.setContentsMargins(0, 0, 0, 4)
            fl.setSpacing(6)
            for g, n in sorted(by_group.items(), key=lambda x: -x[1])[:6]:
                col = GROUP_COLOR.get(g, C["muted"])
                chip = QLabel(f"{g}  <b>{n}</b>")
                qc = QColor(col)
                chip.setStyleSheet(f"background: rgba({qc.red()},{qc.green()},{qc.blue()},38); color: {col};"
                                   f" border-radius: 8px; padding: 3px 8px; font-size: 11px;")
                fl.addWidget(chip)
            fl.addStretch(1)
            self.stats_grid.addWidget(wrap, r, 0, 1, 3)
            r += 1
        for c_, w in enumerate([label("Object", "Small"), label("In frame", "Small"), label("Total found", "Small")]):
            self.stats_grid.addWidget(w, r, c_)
        r += 1
        classes = sorted(set(list(now.keys()) + list(uniq.keys())),
                         key=lambda c: (not self.meta.get(c, {}).get("defect"), -uniq.get(c, 0)))
        if not classes:
            self.stats_grid.addWidget(label("No objects yet", "Muted"), r, 0, 1, 3)
        for c in classes[:24]:
            dfc = self.meta.get(c, {}).get("defect")
            nm = QLabel(f"<span style='color:{self.colors_hex.get(c, '#999')}'>{'▲' if dfc else '●'}</span>  "
                        f"{self.names.get(c, c)}")
            if dfc:
                nm.setStyleSheet("color: #FCA5A5;")
            self.stats_grid.addWidget(nm, r, 0)
            v1 = label(str(now.get(c, 0)))
            v1.setStyleSheet("font-weight: 700;")
            self.stats_grid.addWidget(v1, r, 1)
            v2 = label(str(uniq.get(c, 0)))
            v2.setStyleSheet(f"font-weight: 700; color: {C['danger'] if dfc else C['cyan']};")
            self.stats_grid.addWidget(v2, r, 2)
            r += 1
        if self.view.line:
            lc = counts_until(self.line_events, self.pos)
            tin = sum(v["in"] for v in lc.values())
            tout = sum(v["out"] for v in lc.values())
            det = "  ·  ".join(f"{self.names.get(c, c)} {v['in'] + v['out']}" for c, v in lc.items())
            self.line_label.setText(f"Counting line → total {tin + tout}  (IN {tin} · OUT {tout})" +
                                    (f"\n{det}" if det else ""))
        else:
            self.line_label.setText("Tip: 'Sleeper counter' places a line across the track to count sleepers / "
                                    "clips passing under the camera.")

    def _update_timeline(self):
        rows = []
        for c in sorted(self.presence, key=lambda c: (not self.meta.get(c, {}).get("defect"), c)):
            rows.append((self.names.get(c, str(c)), self.colors_hex.get(c, "#999"), self.presence[c]))
        total = self.total if self.total else len(self.cache)
        self.timeline.set_data(total, rows, len(self.cache), [e[0] for e in self.line_events])
        self.timeline.set_pos(self.pos)

    def _update_log(self):
        f = self.log_filter.currentData()
        if f == "rejected":
            rows = []
            for t in sorted(self.summary.rejected(), key=lambda t: t["first"]):
                c = TrackSummary.cls_of(t)
                m = self._meta_fn(c)
                rows.append({"asset_id": f"#{t['id']}", "track": t["id"], "cls": c, "class": self.names.get(c, str(c)),
                             "group": m["group"], "defect": m["defect"], "view": t.get("view", ""),
                             "first": t["first"], "last": t["last"]})
        else:
            rows = asset_register(self.summary, self.names, self._meta_fn)
            if f == "assets":
                rows = [r for r in rows if not r["defect"]]
            elif f == "defects":
                rows = [r for r in rows if r["defect"]]
        rows = rows[-2000:]
        self.table.setRowCount(len(rows))
        red = QColor("#FCA5A5")
        grey = QColor(C["muted"])
        for i, r in enumerate(rows):
            vals = [r["asset_id"], r["class"] + (f"  ·  {r['view']}" if r["view"] else ""),
                    fmt_time(r["first"] / self.fps), f"{(r['last'] - r['first']) / self.fps:.1f}s"]
            for col, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                if col == 1:
                    it.setIcon(icon("alert-octagon-outline" if r["defect"] else "circle",
                                    self.colors_hex.get(r["cls"], "#999")))
                    it.setToolTip(f"{r['group']}")
                if f == "rejected":
                    it.setForeground(grey)
                elif r["defect"]:
                    it.setForeground(red)
                it.setData(Qt.UserRole, r["track"])
                it.setData(Qt.UserRole + 1, r["asset_id"])
                self.table.setItem(i, col, it)
        conf = self.summary.confirmed()
        n_def = sum(1 for t in conf if self.meta.get(TrackSummary.cls_of(t), {}).get("defect"))
        n_rej = len(self.summary.rejected())
        self.log_count.setText(f"{len(conf) - n_def} assets  ·  {n_def} defects" +
                               (f"  ·  {n_rej} rejected" if n_rej else ""))

    def _log_clicked(self, row, col):
        it = self.table.item(row, 0)
        if it is None:
            return
        tid = it.data(Qt.UserRole)
        t = self.summary.tracks.get(tid)
        if not t:
            return
        self.highlight = tid
        self.pause()
        best = self.snapshots.best.get(tid)
        self.seek(best[2] if best else t["first"])
        self._show_detail(tid, it.data(Qt.UserRole + 1))

    def _show_detail(self, tid, asset_id=""):
        from PySide6.QtGui import QPixmap

        self._sel_tid = tid
        t = self.summary.tracks.get(tid)
        if t is None:
            self.detail_img.clear()
            self.detail_text.setText("Select an asset to see its photo.")
            self.b_reject.setEnabled(False)
            return
        snap = self.snapshots.best.get(tid)
        if snap is not None:
            pm = QPixmap()
            pm.loadFromData(snap[1])
            self.detail_img.setPixmap(pm.scaled(self.detail_img.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            self.detail_img.clear()
        c = TrackSummary.cls_of(t)
        m = self._meta_fn(c)
        rej = t.get("rejected")
        self.detail_text.setText(
            f"<b>{asset_id or '#' + str(tid)}</b> · {self.names.get(c, c)}<br>"
            f"<span style='color:{C['muted']}'>{m['group']}{' · ' + t['view'] if t.get('view') else ''}<br>"
            f"{fmt_time(t['first'] / self.fps)} → {fmt_time(t['last'] / self.fps)} · {t['frames']} frames · "
            f"max {t['conf_max']:.2f}</span>" + ("<br><span style='color:#FCA5A5'>rejected</span>" if rej else ""))
        self.b_reject.setEnabled(True)
        self.b_reject.setText(" Restore" if rej else " Reject")

    def _toggle_reject(self, tid=None):
        tid = tid if tid is not None else self._sel_tid
        t = self.summary.tracks.get(tid)
        if t is None:
            return
        t["rejected"] = not t.get("rejected")
        self._after_review_change()
        self._show_detail(tid)
        toast("Detection rejected – removed from counts & report" if t["rejected"] else "Detection restored",
              "info", 2000)

    def _after_review_change(self):
        self.presence = {}
        for i, dets in enumerate(self.cache):
            for d in dets or ():
                if not self.summary.is_confirmed(d[0]):
                    continue
                arr = self.presence.get(d[1])
                if arr is None:
                    arr = np.zeros(max(self.total, len(self.cache)), bool)
                    self.presence[d[1]] = arr
                if i < len(arr):
                    arr[i] = True
        self._update_log()
        self._update_timeline()
        self._update_stats(self.cache[self.pos] if self.pos < len(self.cache) else [])
        self._rerender()
        self._save_analysis()

    def _log_menu(self, pos):
        it = self.table.itemAt(pos)
        if it is None:
            return
        row = it.row()
        tid = self.table.item(row, 0).data(Qt.UserRole)
        t = self.summary.tracks.get(tid)
        if t is None:
            return
        m = QMenu(self)
        m.addAction(icon("play"), "Go to this asset", lambda: self._log_clicked(row, 0))
        m.addAction(icon("close-circle-outline"), "Restore" if t.get("rejected") else "Reject (wrong detection)",
                    lambda: self._toggle_reject(tid))
        m.addAction(icon("image-plus"), "Add this frame to project images",
                    lambda: (self._log_clicked(row, 0), self._add_frame_to_dataset()))
        m.exec(self.table.viewport().mapToGlobal(pos))

    # ======================================================= frame → dataset
    def _add_frame_to_dataset(self):
        """Save the current frame (each 360° view separately) into the project with detections as labels."""
        if self.project is None or self._last_frame is None:
            return
        frame = self._last_frame
        dets = self.cache[self.pos] if self.pos < len(self.cache) else []
        hidden = self._hidden_ids()
        dets = [d for d in (dets or []) if d[0] not in hidden]
        if self.pano is not None:
            tiles = [(v, ox, oy, self.pano.out_w, self.pano.out_h) for v, (ox, oy) in
                     zip(self.pano.views, self.pano.offsets())]
        else:
            tiles = [("", 0, 0, frame.shape[1], frame.shape[0])]
        stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in
                       Path(self.video_path or "camera").stem)[:40]
        added = labels = skipped = 0
        from ..railway import standard_name

        lookup = self.project.class_lookup()

        def proj_class(n):
            n = str(n)
            j = lookup.get(n.lower(), -1)
            return j if j >= 0 else lookup.get((standard_name(n) or "").lower(), -1)

        from ..ai.lines import buffer_line, default_width, line_geometry, polygon_width, to_gray

        line_ids = self._line_ids()
        for v, ox, oy, w, h in tiles:
            img = frame[oy:oy + h, ox:ox + w]
            gray = None
            shapes = []
            for d in dets:
                cx, cy = (d[3] + d[5]) / 2, (d[4] + d[6]) / 2
                if not (ox <= cx < ox + w and oy <= cy < oy + h):
                    continue
                j = proj_class(self.names.get(d[1], ""))
                if j < 0:
                    skipped += 1
                    continue
                if d[1] in line_ids:     # rail / wire → a line label, like the Line tool draws
                    poly = shift_poly(d[7], -ox, -oy, np.float64)
                    if poly is None and gray is None:
                        gray = to_gray(img)
                    box = (d[3] - ox, d[4] - oy, d[5] - ox, d[6] - oy)
                    ln = line_geometry(gray, box, poly, w, self._line_mem, (d[0], d[1]) if d[0] >= 0 else None,
                                       self._line_calib.get(d[1]))
                    lw = default_width(w)
                    if poly is not None:
                        lw = min(max(polygon_width(poly, ln), 3.0), max(6.0, w * 0.03))
                    pts = [[round(float(min(max(x, 0), w)), 2), round(float(min(max(y, 0), h)), 2)]
                           for x, y in buffer_line(ln, lw)]
                    if len(pts) >= 3:
                        shapes.append({"cls": j, "type": "polygon", "points": pts, "conf": round(d[2], 3),
                                       "source": "ai"})
                        continue
                outline = hull_of(d[7])      # a sleeper cut in pieces by the rails → one outline round it
                if outline is not None and len(outline) >= 3:
                    pts = [[round(float(min(max(x - ox, 0), w)), 2), round(float(min(max(y - oy, 0), h)), 2)]
                           for x, y in outline.reshape(-1, 2)]
                    shapes.append({"cls": j, "type": "polygon", "points": pts, "conf": round(d[2], 3), "source": "ai"})
                else:
                    shapes.append({"cls": j, "type": "box", "conf": round(d[2], 3), "source": "ai",
                                   "points": [[max(0.0, d[3] - ox), max(0.0, d[4] - oy)],
                                              [min(float(w), d[5] - ox), min(float(h), d[6] - oy)]]})
            name = f"{stem}{'_' + v if v else ''}_t{self.pos:06d}.jpg"
            out = self.project.images_dir / name
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 94])
            if not ok:
                continue
            buf.tofile(str(out))
            k = self.project.register_image_file(out)
            if k:
                self.project.set_shapes(k, shapes, status="review" if shapes else "unlabeled")
                added += 1
                labels += len(shapes)
        if added:
            self.project.save()
            self.win.project_changed()
            msg = f"Added {added} image(s) with {labels} labels to review (Annotate → Needs review)"
            if skipped:
                msg += f" · {skipped} detections skipped (class not in project)"
            toast(msg, "success", 5000)
        else:
            toast("This frame is already in the project", "info")

    # =================================================== save / load results
    def _analysis_dir(self) -> Path:
        d = self.project.videos_dir / ".analysis"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _heading_file(self, video_path: str) -> Path:
        return self._analysis_file(video_path).with_suffix(".heading.json")

    def _load_heading(self, video_path: str):
        """Direction of travel of a 360 video ({"frames", "yaw"}), saved next to its analysis, if there is one."""
        if self.project is None or not video_path:
            return None
        try:
            import json

            f = self._heading_file(video_path)
            if f.exists():
                h = json.loads(f.read_text(encoding="utf-8"))
                if h.get("frames") and len(h["frames"]) == len(h.get("yaw", [])):
                    return {"frames": h["frames"], "yaw": h["yaw"]}
        except Exception as e:
            print("heading file:", e)
        return None

    def _analysis_file(self, video_path: str) -> Path:
        import hashlib

        h = hashlib.md5(str(Path(video_path).resolve()).lower().encode()).hexdigest()[:8]
        stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in Path(video_path).stem)[:40]
        return self._analysis_dir() / f"{stem}_{h}.vta"

    def _save_analysis(self):
        if self.project is None or not self.analyzed or not self.video_path:
            return
        import pickle

        data = {"v": 1, "video": self.video_path, "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "pano": self.pano.to_dict() if self.pano is not None else None, "fps": self.fps, "total": self.total,
                "names": self.names, "model": self._model_used, "cache": self.cache, "tracks": self.summary.tracks,
                "min_frames": self.summary.min_frames, "snapshots": self.snapshots.best, "line": self.view.line,
                "raw": (self.raw_w, self.raw_h)}
        try:
            f = self._analysis_file(self.video_path)
            tmp = f.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(f)
        except Exception as e:
            print("save analysis failed:", e)

    def _saved_list(self):
        import pickle

        out = []
        if self.project is None:
            return out
        for f in sorted(self._analysis_dir().glob("*.vta"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                with open(f, "rb") as fh:
                    d = pickle.load(fh)
                n = sum(1 for t in d["tracks"].values() if t["frames"] >= d["min_frames"] and not t.get("rejected"))
                out.append((f, d["video"], d["date"], n, d.get("pano") is not None))
            except Exception:
                continue
        return out

    def _find_saved(self, video_path):
        if self.project is None:
            return None
        f = self._analysis_file(video_path)
        if f.exists():
            return f, datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        return None

    def _history_menu(self):
        items = self._saved_list()
        m = QMenu(self)
        if not items:
            a = m.addAction("No saved results yet – results are saved automatically after each analysis")
            a.setEnabled(False)
        for f, video, date, n, is360 in items[:20]:
            m.addAction(icon("panorama-sphere-outline" if is360 else "movie-open-outline"),
                        f"{Path(video).name}   ·   {date}   ·   {n} objects", lambda f=f: self._load_analysis(f))
        m.exec(self.b_history.mapToGlobal(self.b_history.rect().bottomLeft()))

    def _load_analysis(self, f):
        import pickle

        if self.task is not None and self.task.isRunning():
            toast("Stop the current analysis first", "warning")
            return
        try:
            with open(f, "rb") as fh:
                d = pickle.load(fh)
        except Exception as e:
            QMessageBox.warning(self, "Saved results", f"Could not read saved results:\n{e}")
            return
        video = d["video"]
        if not Path(video).exists():
            r, _ = QFileDialog.getOpenFileName(self, f"Locate video {Path(video).name}", "",
                                               "Videos (*.mp4 *.mov *.avi *.mkv);;All files (*)")
            if not r:
                return
            video = r
        self.open_video(video, ask_saved=False)
        if self.video_path != video:
            return
        pz = d.get("pano")
        if pz and pz.get("heading"):
            self._heading = pz["heading"]
        ws = (self.pano_on, self.view_list, self.yaw, self.view_size)
        for w in ws:
            w.blockSignals(True)
        self.pano_on.setChecked(pz is not None)
        if pz:
            for r in range(self.view_list.count()):
                it = self.view_list.item(r)
                it.setCheckState(Qt.Checked if it.data(Qt.UserRole) in pz["views"] else Qt.Unchecked)
            self.yaw.setValue(pz["yaw_offset"])
            i = self.view_size.findData((pz["out_w"], pz["out_h"]))
            if i >= 0:
                self.view_size.setCurrentIndex(i)
        for w in ws:
            w.blockSignals(False)
        self.pano_box.setVisible(pz is not None)
        self._build_pano()
        self._reset_analysis()
        self._set_names(d["names"])
        self.fps, self.total = d["fps"], d["total"]
        self.cache = d["cache"]
        self._line_mem = {}
        self.summary = TrackSummary(d["min_frames"])
        self.summary.tracks = d["tracks"]
        self.snapshots = SnapshotStore()
        self.snapshots.best = d["snapshots"]
        self._model_used = d.get("model", "")
        self.view.line = d.get("line")
        self.analyzed = True
        self._recount_line()
        self._after_review_change()
        self.slider.setRange(0, max(0, self.total - 1))
        self._update_buttons()
        self.side_tabs.setCurrentIndex(2)
        self.seek(0)
        toast(f"Loaded saved results from {d['date']}", "success")

    # ========================================================= counting line
    def auto_line(self):
        if self.src_w == 0:
            toast("Open a video first", "info")
            return
        if self.pano is not None:
            views = self.pano.views
            vi = views.index("track") if "track" in views else views.index("down") if "down" in views else 0
            ox, oy = self.pano.offsets()[vi]
            w, h = self.pano.out_w, self.pano.out_h
        else:
            ox, oy, w, h = 0, 0, self.src_w, self.src_h
        y = oy + h * 0.72
        self.view.line = (ox + w * 0.12, y, ox + w * 0.88, y)
        self._line_changed(self.view.line)
        toast("Counting line placed – objects crossing it are counted", "success")

    def _line_changed(self, line):
        self.b_line.setChecked(False)
        self._recount_line()
        self._rerender()
        self._update_stats(self.cache[self.pos] if self.pos < len(self.cache) else [])
        self._update_timeline()

    def _clear_line(self):
        self.view.line = None
        self.counter = LineCounter(None)
        self.line_events = []
        self._rerender()
        self._update_stats(self.cache[self.pos] if self.pos < len(self.cache) else [])
        self._update_timeline()

    def _recount_line(self):
        self.counter = LineCounter(self.view.line)
        self.line_events = []
        if self.view.line:
            for i, dets in enumerate(self.cache):
                self.line_events += self.counter.update(i, dets or [])

    # ============================================================= exports
    def _default_out(self, suffix):
        base = Path(self.video_path).stem if self.video_path else "tracking"
        return str((self.project.videos_dir if self.project else Path.home()) / f"{base}{suffix}")

    def export_report(self):
        if not self.analyzed:
            return
        f, _ = QFileDialog.getSaveFileName(self, "Save asset & defect report",
                                           self._default_out(f"_report_{datetime.now():%Y%m%d_%H%M}.xlsx"),
                                           "Excel workbook (*.xlsx)")
        if not f:
            return
        dlg = ProgressDialog("Creating asset & defect report", self)
        info = {"project": self.project.name if self.project else "", "video": Path(self.video_path).name,
                "model": self._model_used, "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "frames": len(self.cache), "views": ", ".join(self.pano.labels()) if self.pano else "-"}
        summary, snaps, names, fps = self.summary, self.snapshots, dict(self.names), self.fps
        lc = counts_until(self.line_events, len(self.cache)) if self.view.line else None
        meta_fn = self._meta_fn

        def job(ctx):
            return export_report_xlsx(f, summary, snaps, names, fps, meta_fn, info, lc, progress=ctx.report)

        def done(res):
            dlg.accept()
            if res:
                from ..mainwindow import open_folder

                toast(f"Report saved: {Path(res[0]).name} · {res[2]} rows", "success", 6000)
                open_folder(Path(res[0]).parent)

        def err(msg):
            dlg.accept()
            QMessageBox.critical(self, "Report failed", msg)

        t = run_task(job, done, err, dlg.update_progress, parent=self)
        dlg.cancelled.connect(t.cancel)
        dlg.exec()

    def _ask_video_format(self):
        """For 360° sources: choose 360° (equirectangular) or camera-views output. Returns (fmt, max_width)."""
        from PySide6.QtWidgets import QButtonGroup, QDialog, QDialogButtonBox, QRadioButton

        d = QDialog(self)
        d.setWindowTitle("Export annotated video")
        d.setMinimumWidth(460)
        lay = QVBoxLayout(d)
        lay.setContentsMargins(22, 20, 22, 18)
        lay.setSpacing(10)
        lay.addWidget(label("Export annotated video", "SectionTitle"))
        r360 = QRadioButton("360° video (equirectangular) – recommended")
        rviews = QRadioButton("Camera views grid (normal flat video)")
        r360.setChecked(True)
        g = QButtonGroup(d)
        g.addButton(r360)
        g.addButton(rviews)
        lay.addWidget(r360)
        lay.addWidget(label("Boxes, IDs and trails are drawn into the original 360° video. It plays as a 360° sphere "
                            "in VLC, Insta360 Player, YouTube (360° metadata is added).", "Small", wrap=True))
        lay.addWidget(rviews)
        row = QHBoxLayout()
        row.addWidget(label("360° resolution", "Small"))
        res = QComboBox()
        opts = [(f"Original ({self.raw_w}×{self.raw_h})", 100000)]
        for w in (3840, 2880, 1920):
            if w < self.raw_w:
                opts.append((f"{w}×{w // 2}" + ("  (faster)" if w <= 2880 else ""), w))
        for t, w in opts:
            res.addItem(t, w)
        if self.raw_w > 3840:
            res.setCurrentIndex(1)
        row.addWidget(res, 1)
        lay.addLayout(row)
        r360.toggled.connect(res.setEnabled)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok = bb.button(QDialogButtonBox.Ok)
        ok.setObjectName("Primary")
        ok.setText("Export")
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        lay.addWidget(bb)
        if not d.exec():
            return None, None
        return ("360" if r360.isChecked() else "views"), res.currentData()

    def export_video(self):
        if not self.analyzed or not self.video_path:
            return
        fmt, max_w = "views", 3840
        if self.pano is not None:
            fmt, max_w = self._ask_video_format()
            if fmt is None:
                return
        suffix = "_tracked_360.mp4" if fmt == "360" else "_tracked.mp4"
        f, _ = QFileDialog.getSaveFileName(self, "Save annotated video", self._default_out(suffix), "MP4 video (*.mp4)")
        if not f:
            return
        dlg = ProgressDialog("Exporting 360° video" if fmt == "360" else "Exporting annotated video", self)
        opts = self._opts()
        cache, names, colors = self.cache, dict(self.names), dict(self.colors_bgr)
        line, events, heat, vp, pano = self.view.line, list(self.line_events), self.heat.copy(), self.video_path, self.pano

        def job(ctx):
            return export_annotated_video(ctx, vp, f, cache, names, colors, opts, line, events, heat, pano=pano,
                                          max_width=max_w, output=fmt)

        def done(out):
            dlg.accept()
            if out:
                from ..mainwindow import open_folder

                toast(f"Saved {Path(out).name}" + (" – 360° video" if fmt == "360" else ""), "success", 5000)
                open_folder(Path(out).parent)

        def err(msg):
            dlg.accept()
            QMessageBox.critical(self, "Export failed", msg)

        t = run_task(job, done, err, dlg.update_progress, parent=self)
        dlg.cancelled.connect(t.cancel)
        dlg.exec()

    def export_tracks(self):
        if not self.analyzed:
            return
        f, _ = QFileDialog.getSaveFileName(self, "Save asset register", self._default_out("_assets.csv"), "CSV (*.csv)")
        if f:
            export_tracks_csv(f, self.summary, self.names, self.fps, self._meta_fn)
            toast("Asset register saved", "success")

    def export_dets(self):
        if not self.analyzed:
            return
        f, _ = QFileDialog.getSaveFileName(self, "Save detections", self._default_out("_detections.csv"), "CSV (*.csv)")
        if f:
            export_detections_csv(f, self.cache, self.names, self.fps)
            toast("Detections saved", "success")

    def snapshot(self):
        if self.view.img is None:
            return
        f, _ = QFileDialog.getSaveFileName(self, "Save snapshot", self._default_out(f"_frame{self.pos}.png"),
                                           "PNG image (*.png)")
        if f:
            self.view.img.save(f)
            toast("Snapshot saved", "success")
