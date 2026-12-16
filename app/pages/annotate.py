"""Annotation studio: label images with boxes / polygons, AI assist, verify workflow."""
from __future__ import annotations

import copy
import json

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
                               QFrame, QHBoxLayout, QLabel, QLineEdit, QListView, QListWidget, QListWidgetItem,
                               QMenu, QMessageBox, QProgressBar, QRadioButton, QScrollArea, QSlider, QSplitter,
                               QToolButton, QVBoxLayout, QWidget, QCheckBox, QPushButton)

from ..ai.engine import ENGINE
from ..ai.tasks import run_task
from ..canvas import AnnotationCanvas, is_unreviewed
from ..dialogs import ClassDialog, ShortcutsDialog
from ..imagelist import ImageListModel, KeyRole, ListDelegate
from ..project import shape_bbox
from ..theme import C, STATUS_COLORS, STATUS_LABELS, icon
from ..widgets import (Badge, ColorDot, ElidedLabel, ProgressDialog, button, divider, label, load_qimage, toast,
                       tool_button)
from .base import Page

AI_METHODS = [
    ("smart", "Smart – best available (recommended)",
     "Uses your trained model for the classes it knows, your own labels as examples for the other classes and the "
     "class descriptions for the rest. Duplicates and broken pieces are merged automatically."),
    ("text", "Text description (zero-shot)",
     "Finds objects from the class name / AI description. Best to start a new project."),
    ("visual", "Learn from my labels (examples)",
     "Label a few images by hand first – AI then finds similar-looking objects (works for distinct items like "
     "masts, signals, boxes)."),
    ("model", "My trained model",
     "Best for railway parts: label 30–50 images by hand, train a Quick model, then auto-label the rest with it "
     "and just correct. Repeat – it gets better every round."),
]


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    u = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / u if u > 0 else 0.0


def merge_shapes(existing, new, thr=0.6):
    out = list(existing)
    for s in new:
        bb = shape_bbox(s)
        if any(e["cls"] == s["cls"] and iou(shape_bbox(e), bb) > thr for e in out):
            continue
        out.append(s)
    return out


class ClassRow(QWidget):
    def __init__(self, idx, cls, count, defect=False):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 3, 8, 3)
        lay.setSpacing(9)
        lay.addWidget(ColorDot(cls["color"], 12))
        k = QLabel(str(idx + 1) if idx < 9 else "")
        k.setFixedWidth(18)
        k.setAlignment(Qt.AlignCenter)
        if idx < 9:
            k.setStyleSheet(f"color:{C['muted']}; background:{C['surface3']}; border-radius:4px; font-size:10px;")
        lay.addWidget(k)
        n = QLabel(cls["name"])
        n.setStyleSheet("background: transparent;")
        from ..railway import hint_of

        if hint_of(cls):
            n.setToolTip(hint_of(cls))
        lay.addWidget(n, 1)
        if defect:
            d = QLabel()
            d.setPixmap(icon("alert-octagon-outline", C["danger"]).pixmap(14, 14))
            d.setToolTip("Defect class")
            d.setStyleSheet("background: transparent;")
            lay.addWidget(d)
        from ..railway import shape_of

        shp = shape_of(cls)
        if shp in ("polygon", "line"):
            sh = QLabel()
            sh.setPixmap(icon("vector-polygon" if shp == "polygon" else "vector-polyline", C["muted"]).pixmap(13, 13))
            sh.setToolTip(f"Draw with the {shp} tool")
            sh.setStyleSheet("background: transparent;")
            lay.addWidget(sh)
        c = QLabel(str(count))
        c.setStyleSheet(f"color:{C['muted']}; background: transparent;")
        lay.addWidget(c)


class GroupHeader(QWidget):
    def __init__(self, group, color, icon_name, count):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 6, 8, 1)
        lay.setSpacing(6)
        ic = QLabel()
        ic.setPixmap(icon(icon_name, color).pixmap(14, 14))
        lay.addWidget(ic)
        t = QLabel(group.upper())
        t.setStyleSheet(f"color:{color}; font-size:10px; font-weight:700; letter-spacing:1px; background: transparent;")
        lay.addWidget(t, 1)
        c = QLabel(str(count))
        c.setStyleSheet(f"color:{C['muted']}; font-size:10px; background: transparent;")
        lay.addWidget(c)


class BatchDialog(QDialog):
    def __init__(self, parent, counts: dict):
        super().__init__(parent)
        self.setWindowTitle("Auto-label many images")
        self.setMinimumWidth(460)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 18)
        lay.setSpacing(12)
        lay.addWidget(label("Auto-label many images", "SectionTitle"))
        lay.addWidget(label("AI will pre-label the chosen images. They are marked 'Needs review' so you can check "
                            "and correct them afterwards.", "Muted", wrap=True))
        form = QFormLayout()
        self.scope = QComboBox()
        self.scope.addItem(f"Unlabeled images ({counts.get('unlabeled', 0)})", "unlabeled")
        self.scope.addItem(f"Unlabeled + needs review ({counts.get('unlabeled', 0) + counts.get('review', 0)})",
                           "not_verified")
        self.scope.addItem(f"All images ({sum(counts.values())}) – verified ones are skipped", "all")
        form.addRow("Images", self.scope)
        self.mode = QComboBox()
        self.mode.addItem("Keep existing labels, add new ones", "merge")
        self.mode.addItem("Replace existing labels", "replace")
        form.addRow("Existing labels", self.mode)
        lay.addLayout(form)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok = bb.button(QDialogButtonBox.Ok)
        ok.setObjectName("Primary")
        ok.setText("Start auto-labelling")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)


class RemoveAIDialog(QDialog):
    """Remove AI labels from many images at once (e.g. undo a bad auto-label run)."""

    def __init__(self, parent, project):
        super().__init__(parent)
        from PySide6.QtWidgets import QDoubleSpinBox

        self.project = project
        self.setWindowTitle("Remove AI labels")
        self.setMinimumWidth(480)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 18)
        lay.setSpacing(12)
        lay.addWidget(label("Remove AI labels", "SectionTitle"))
        lay.addWidget(label("Your own (manual) labels are never touched. Images left without labels go back to "
                            "'Unlabeled'.", "Muted", wrap=True))
        form = QFormLayout()
        form.setVerticalSpacing(10)
        self.form = form
        self.scope = QComboBox()
        self.scope.addItem("Images not verified yet", "not_verified")
        self.scope.addItem("All images (also verified ones)", "all")
        form.addRow("Images", self.scope)
        self.which = QComboBox()
        self.which.addItem("AI labels not checked yet (dashed)", "unchecked")
        self.which.addItem("All AI labels", "all")
        self.which.addItem("AI labels below a confidence", "low")
        form.addRow("Labels", self.which)
        self.thr = QDoubleSpinBox()
        self.thr.setRange(0.01, 0.99)
        self.thr.setSingleStep(0.05)
        self.thr.setDecimals(2)
        self.thr.setValue(0.40)
        form.addRow("Confidence below", self.thr)
        self.cls = QComboBox()
        self.cls.addItem("All classes", -1)
        for i, c in enumerate(project.classes):
            self.cls.addItem(icon("circle", c["color"]), c["name"], i)
        form.addRow("Class", self.cls)
        lay.addLayout(form)
        self.preview = label("", "", wrap=True)
        self.preview.setStyleSheet(f"color:{C['warning']}; font-weight:600;")
        lay.addWidget(self.preview)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = bb.button(QDialogButtonBox.Ok)
        self.ok.setObjectName("Danger")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        for w in (self.scope, self.which, self.cls):
            w.currentIndexChanged.connect(self._update)
        self.thr.valueChanged.connect(self._update)
        self._update()

    def match(self, s) -> bool:
        if s.get("source") != "ai":
            return False
        c = self.cls.currentData()
        if c is not None and c >= 0 and s["cls"] != c:
            return False
        w = self.which.currentData()
        if w == "unchecked":
            return not s.get("reviewed")
        if w == "low":
            return s.get("conf") is not None and s["conf"] < self.thr.value()
        return True

    def plan(self):
        """[(key, remaining shapes, removed count)] for the chosen options."""
        out = []
        only_open = self.scope.currentData() == "not_verified"
        for k in self.project.order:
            rec = self.project.images[k]
            if only_open and rec.get("status") == "verified":
                continue
            shapes = rec.get("shapes", [])
            keep = [s for s in shapes if not self.match(s)]
            if len(keep) != len(shapes):
                out.append((k, keep, len(shapes) - len(keep)))
        return out

    def _update(self):
        try:
            self.form.setRowVisible(self.thr, self.which.currentData() == "low")
        except AttributeError:  # Qt < 6.4
            self.thr.setEnabled(self.which.currentData() == "low")
        pl = self.plan()
        n = sum(r for _, _, r in pl)
        self.preview.setText(f"{n} AI label{'s' if n != 1 else ''} will be removed from {len(pl)} image"
                             f"{'s' if len(pl) != 1 else ''}." if n else "No AI labels match these options.")
        self.ok.setText(f"Remove {n} labels" if n else "Remove")
        self.ok.setEnabled(n > 0)


class AnnotatePage(Page):
    title = "Annotate"

    def __init__(self, win):
        super().__init__(win)
        self.key: str | None = None
        self.undo: list[str] = []
        self.undo_pos = -1
        self._ai_task = None
        self._loading = False
        self.prev_key = None

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(1)
        root.addWidget(split)
        split.addWidget(self._build_left())
        split.addWidget(self._build_center())
        split.addWidget(self._build_right())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        split.setSizes([260, 900, 320])
        self._shortcuts()

    # ================================================================ UI
    def _build_left(self):
        f = QFrame()
        f.setObjectName("PanelLeft")
        f.setMinimumWidth(240)
        f.setMaximumWidth(420)
        lay = QVBoxLayout(f)
        lay.setContentsMargins(12, 14, 12, 12)
        lay.setSpacing(8)
        top = QHBoxLayout()
        top.addWidget(label("Images", "SectionTitle"))
        top.addStretch(1)
        self.img_count = label("", "Small")
        top.addWidget(self.img_count)
        lay.addLayout(top)
        self.filter = QComboBox()
        for k, t in (("all", "All images"), ("unlabeled", "Unlabeled"), ("review", "Needs review"),
                     ("verified", "Verified")):
            self.filter.addItem(t, k)
        self.filter.currentIndexChanged.connect(self._apply_filter)
        lay.addWidget(self.filter)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search…")
        self.search.addAction(icon("magnify"), QLineEdit.LeadingPosition)
        self.search.textChanged.connect(self._apply_filter)
        lay.addWidget(self.search)
        self.model = ImageListModel(self.win.thumbs, self)
        self.list = QListView()
        self.list.setModel(self.model)
        self.list.setItemDelegate(ListDelegate(self.model, self.list))
        self.list.setUniformItemSizes(True)
        self.list.setMouseTracking(True)
        self.list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list.selectionModel().currentChanged.connect(self._on_list_current)
        lay.addWidget(self.list, 1)
        self.prog_label = label("", "Small")
        lay.addWidget(self.prog_label)
        self.prog = QProgressBar()
        self.prog.setFixedHeight(8)
        lay.addWidget(self.prog)
        return f

    def _build_center(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        tb = QFrame()
        tb.setObjectName("Toolbar")
        tl = QHBoxLayout(tb)
        tl.setContentsMargins(10, 7, 10, 7)
        tl.setSpacing(4)
        self.tool_group = QButtonGroup(self)
        self.tool_buttons = {}
        for mode, ic, tip in (("select", "cursor-default-outline", "Select / edit  (V)"),
                              ("box", "vector-square", "Bounding box  (B)"),
                              ("polygon", "vector-polygon", "Polygon  (P)  – areas: ballast, vegetation"),
                              ("line", "vector-polyline", "Line  (L)  – rails, wires: click along the centre line,\n"
                                                          "[ ] or Shift+wheel = width, Enter = finish"),
                              ("ai", "auto-fix", "AI Magic – click an object or drag a box  (S)")):
            b = tool_button(ic, tip, checkable=True, size=20)
            b.setFixedSize(38, 34)
            b.clicked.connect(lambda _=False, m=mode: self.set_mode(m))
            self.tool_group.addButton(b)
            self.tool_buttons[mode] = b
            tl.addWidget(b)
        self.mode_label = label("Box", "Small")
        self.mode_label.setVisible(False)
        tl.addWidget(divider(True))
        self.b_undo = tool_button("undo", "Undo  (Ctrl+Z)")
        self.b_undo.clicked.connect(self.do_undo)
        self.b_redo = tool_button("redo", "Redo  (Ctrl+Y)")
        self.b_redo.clicked.connect(self.do_redo)
        tl.addWidget(self.b_undo)
        tl.addWidget(self.b_redo)
        tl.addWidget(divider(True))
        b = tool_button("fit-to-screen-outline", "Fit to window  (F)  ·  mouse wheel = zoom")
        b.clicked.connect(lambda: self.canvas.fit())
        tl.addWidget(b)
        b = tool_button("magnify-plus-outline", "Actual size (100%)")
        b.clicked.connect(lambda: self.canvas.zoom_actual())
        tl.addWidget(b)
        self.zoom_label = label("100%", "Small")
        self.zoom_label.setFixedWidth(46)          # fixed: zooming never changes the toolbar layout
        self.zoom_label.setAlignment(Qt.AlignCenter)
        tl.addWidget(self.zoom_label)
        tl.addWidget(divider(True))
        self.b_labels = tool_button("label-outline", "Show / hide label names  (H)", checkable=True)
        self.b_labels.setChecked(True)
        self.b_labels.toggled.connect(self._toggle_labels)
        self.b_fill = tool_button("format-color-fill", "Fill shapes", checkable=True)
        self.b_fill.setChecked(True)
        self.b_fill.toggled.connect(self._toggle_fill)
        tl.addWidget(self.b_labels)
        tl.addWidget(self.b_fill)
        self.b_loupe = tool_button("magnify-scan", "Magnifier while drawing  (M)", checkable=True)
        self.b_loupe.setChecked(True)
        self.b_loupe.toggled.connect(self._toggle_loupe)
        tl.addWidget(self.b_loupe)
        self.b_keys = tool_button("keyboard-outline", "Keyboard shortcuts  (F1)")
        self.b_keys.clicked.connect(lambda: ShortcutsDialog(self).exec())
        tl.addWidget(self.b_keys)
        tl.addStretch(1)
        self.b_ai_here = button(" AI label", "auto-fix", icon_color=C["cyan"])
        self.b_ai_here.setToolTip("Run AI on this image using the method selected in the AI Assist panel")
        self.b_ai_here.clicked.connect(self.ai_current)
        tl.addWidget(self.b_ai_here)
        lay.addWidget(tb)

        self.canvas = AnnotationCanvas()
        self.canvas.shapesChanged.connect(self._on_shapes_changed)
        self.canvas.selectionChanged.connect(self._on_canvas_selection)
        self.canvas.zoomChanged.connect(lambda z: self.zoom_label.setText(f"{z * 100:.0f}%"))
        self.canvas.aiPointRequested.connect(self._ai_point)
        self.canvas.aiBoxRequested.connect(self._ai_box)
        self.canvas.convertToPolygonRequested.connect(self._convert_polygons)
        self.canvas.modeChanged.connect(self._on_mode_changed)
        self.canvas.shapeCreated.connect(self._on_shape_created)
        self.canvas.classPickRequested.connect(lambda i, gp: self.class_picker(i, gp))
        self.canvas.currentClassChanged.connect(self._on_current_class)
        lay.addWidget(self.canvas, 1)

        # status strip: every text here has a fixed / elided width, so nothing that changes while you work
        # (image name, status, mouse position) can resize the canvas and make the image jump.
        sb = QFrame()
        sb.setObjectName("StatusStrip")
        sl = QHBoxLayout(sb)
        sl.setContentsMargins(10, 7, 10, 7)
        sl.setSpacing(8)
        self.b_prev = tool_button("chevron-left", "Previous image  (A)")
        self.b_prev.clicked.connect(lambda: self.step(-1))
        self.b_next = tool_button("chevron-right", "Next image  (D)")
        self.b_next.clicked.connect(lambda: self.step(1))
        sl.addWidget(self.b_prev)
        sl.addWidget(self.b_next)
        self.st_badge = Badge("Needs review")
        self.st_badge.setAlignment(Qt.AlignCenter)
        self.st_badge.setFixedWidth(self.st_badge.sizeHint().width() + 4)
        sl.addWidget(self.st_badge)
        info = QVBoxLayout()
        info.setSpacing(0)
        self.st_name = ElidedLabel("", min_width=50)
        self.st_name.setStyleSheet("font-weight: 600;")
        self.st_size = ElidedLabel("", "Small", Qt.ElideRight, min_width=50)
        info.addWidget(self.st_name)
        info.addWidget(self.st_size)
        sl.addLayout(info, 1)
        self.b_unverify = button("", "undo", tip="Unverify – mark this image as needing review again")
        self.b_unverify.clicked.connect(self.unverify)
        sl.addWidget(self.b_unverify)
        self.b_nothing = button(" No objects", "close-circle-outline")
        self.b_nothing.setToolTip("This image contains none of the objects – keep it as a verified negative example")
        self.b_nothing.clicked.connect(self.mark_empty)
        sl.addWidget(self.b_nothing)
        self.b_verify = button("  Verify && Next", "check-decagram", "Success")
        self.b_verify.setMinimumHeight(34)
        self.b_verify.setToolTip("Mark this image as correct and go to the next one  (Ctrl+Enter)")
        self.b_verify.clicked.connect(self.verify_next)
        sl.addWidget(self.b_verify)
        lay.addWidget(sb)
        self.set_mode("box")
        # the splitter uses this fixed minimum instead of the children's (text dependent) minimum widths;
        # on narrow windows the buttons switch to compact (icon) versions instead of being cut off
        w.setMinimumWidth(420)
        self._compact = None
        w.installEventFilter(self)
        return w

    def eventFilter(self, obj, ev):
        from PySide6.QtCore import QEvent

        if ev.type() == QEvent.Resize and obj is self.canvas.parentWidget():
            self._apply_compact(obj.width())
        return super().eventFilter(obj, ev)

    def _apply_compact(self, width: int):
        level = 0 if width >= 660 else 1 if width >= 580 else 2
        if level == self._compact:
            return
        self._compact = level
        self.b_nothing.setText("" if level else " No objects")
        self.b_ai_here.setText("" if level else " AI label")
        self.b_verify.setText("  Verify" if level >= 2 else "  Verify && Next")
        self.b_keys.setVisible(level < 2)

    def _build_right(self):
        from PySide6.QtWidgets import QTabWidget

        f = QFrame()
        f.setObjectName("PanelRight")
        f.setMinimumWidth(300)
        f.setMaximumWidth(460)
        outer = QVBoxLayout(f)
        outer.setContentsMargins(0, 6, 0, 0)
        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        self.right_tabs = tabs
        outer.addWidget(tabs)

        # ================= tab 1: classes + labels (no page scrolling; lists scroll inside)
        t1 = QWidget()
        t1l = QVBoxLayout(t1)
        t1l.setContentsMargins(0, 0, 0, 0)
        vs = QSplitter(Qt.Vertical)
        vs.setChildrenCollapsible(False)
        vs.setHandleWidth(7)
        t1l.addWidget(vs)

        top = QWidget()
        lay = QVBoxLayout(top)
        lay.setContentsMargins(12, 10, 12, 6)
        lay.setSpacing(6)
        h = QHBoxLayout()
        h.addWidget(label("Classes", "SectionTitle"))
        h.addStretch(1)
        b = tool_button("book-open-variant", "Class guide – what each object looks like and how to label it")
        b.clicked.connect(self.open_guide)
        h.addWidget(b)
        b = tool_button("train", "Add railway asset & defect classes from the template")
        b.clicked.connect(self.add_railway_classes)
        h.addWidget(b)
        b = tool_button("plus", "Add class")
        b.clicked.connect(self.add_class)
        h.addWidget(b)
        lay.addLayout(h)
        self.class_filter = QLineEdit()
        self.class_filter.setPlaceholderText("Filter classes…")
        self.class_filter.addAction(icon("magnify"), QLineEdit.LeadingPosition)
        self.class_filter.textChanged.connect(lambda _: self._fill_classes())
        lay.addWidget(self.class_filter)
        self.class_list = QListWidget()
        self.class_list.setMinimumHeight(90)
        self.class_list.currentItemChanged.connect(self._on_class_item)
        self.class_list.itemDoubleClicked.connect(self._class_double)
        self.class_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.class_list.customContextMenuRequested.connect(self._class_menu)
        lay.addWidget(self.class_list, 1)
        self.std_link = QPushButton("")
        self.std_link.setObjectName("Link")
        self.std_link.setCursor(Qt.PointingHandCursor)
        self.std_link.setStyleSheet("text-align: left; padding-left: 0;")
        self.std_link.clicked.connect(self.open_guide)
        self.std_link.hide()
        lay.addWidget(self.std_link)
        self.ask_class = QCheckBox("Ask class after drawing  (Q = picker)")
        self.ask_class.setToolTip("Show the class picker after every new box / polygon (fast with many classes).\n"
                                  "1–9 = quick class · double-click a class to edit it")
        lay.addWidget(self.ask_class)
        self.auto_tool = QCheckBox("Tool follows the class shape")
        self.auto_tool.setToolTip("Choosing a class switches to the right drawing tool, e.g. Line for Rail,\n"
                                  "Polygon for Ballast bed, Box for PSC sleeper.")
        self.auto_tool.setChecked(True)
        lay.addWidget(self.auto_tool)
        # reference: what the current class looks like + how to draw it
        rh = QHBoxLayout()
        rh.setSpacing(4)
        self.ref_toggle = QToolButton()
        self.ref_toggle.setCheckable(True)
        self.ref_toggle.setAutoRaise(True)
        self.ref_toggle.setText(" Reference")
        self.ref_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.ref_toggle.setStyleSheet(f"QToolButton {{ color: {C['text2']}; font-weight: 600; border: none; "
                                      f"padding: 2px 0; }} QToolButton:checked {{ background: transparent; }}")
        rh.addWidget(self.ref_toggle)
        rh.addStretch(1)
        lay.addLayout(rh)
        from ..class_guide import ReferenceCard

        self.ref_box = QWidget()
        rb_l = QVBoxLayout(self.ref_box)
        rb_l.setContentsMargins(0, 0, 0, 0)
        self.ref_card = ReferenceCard()
        self.ref_card.open_image.connect(self._open_from_guide)
        self.ref_card.use_tool.connect(self.set_mode)
        self.ref_card.open_guide.connect(self.open_guide)
        rb_l.addWidget(self.ref_card)
        lay.addWidget(self.ref_box)
        self.ref_toggle.toggled.connect(self._toggle_ref)
        from ..config import SETTINGS

        on = bool(SETTINGS.get("annotate_reference", True))
        self.ref_toggle.setChecked(on)
        self._toggle_ref(on)
        vs.addWidget(top)

        bottom = QWidget()
        lay = QVBoxLayout(bottom)
        lay.setContentsMargins(12, 6, 12, 10)
        lay.setSpacing(6)
        h = QHBoxLayout()
        self.labels_title = label("Labels on this image", "SectionTitle")
        h.addWidget(self.labels_title)
        h.addStretch(1)
        b = tool_button("content-copy", "Copy labels from previous image  (Ctrl+D)")
        b.clicked.connect(self.copy_from_previous)
        h.addWidget(b)
        self.b_cleanup = tool_button("broom", "Clean up: accept or delete AI labels, low-confidence labels, "
                                              "labels of one class…")
        self.b_cleanup.setPopupMode(QToolButton.InstantPopup)
        self.b_cleanup.setStyleSheet("QToolButton::menu-indicator { image: none; width: 0px; }")
        self.cleanup_menu = QMenu(self.b_cleanup)
        self.cleanup_menu.aboutToShow.connect(self._fill_cleanup_menu)
        self.b_cleanup.setMenu(self.cleanup_menu)
        h.addWidget(self.b_cleanup)
        lay.addLayout(h)

        # "AI labels to check" banner with one-click accept
        self.review_bar = QFrame()
        self.review_bar.setObjectName("ReviewBar")
        self.review_bar.setStyleSheet(
            f"QFrame#ReviewBar {{ background: {C['warning_soft']}; border: 1px solid #5A4212; border-radius: 8px; }}"
            f"QFrame#ReviewBar QLabel {{ background: transparent; color: {C['warning']}; }}")
        rb = QHBoxLayout(self.review_bar)
        rb.setContentsMargins(9, 5, 5, 5)
        rb.setSpacing(6)
        self.review_text = QLabel("")
        self.review_text.setWordWrap(True)
        self.review_text.setToolTip("Dashed = AI label not checked yet.\nClick a label on the image → small bar: "
                                    "class ▾ · ✓ accept · delete.\nDrag corners / points to fix it (it is then "
                                    "accepted automatically).\nCtrl + drag moves a label with any tool · Del deletes "
                                    "· Ctrl+Z undo.")
        rb.addWidget(self.review_text, 1)
        b = button(" Accept all", "check-all")
        b.setToolTip("Mark every AI label on this image as correct")
        b.clicked.connect(self.accept_all)
        rb.addWidget(b)
        lay.addWidget(self.review_bar)
        self.review_bar.hide()

        self.shape_list = QListWidget()
        self.shape_list.setMinimumHeight(80)
        self.shape_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.shape_list.setToolTip("Click = select on the image · Ctrl/Shift+click = select several · Del = delete")
        self.shape_list.currentRowChanged.connect(self._on_shape_row)
        self.shape_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.shape_list.customContextMenuRequested.connect(self._shape_menu)
        lay.addWidget(self.shape_list, 1)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.shape_class = QComboBox()
        self.shape_class.setToolTip("Class of the selected label(s)")
        self.shape_class.activated.connect(self._change_selected_class)
        row.addWidget(self.shape_class, 1)
        self.b_accept_sel = tool_button("check-bold", "Accept selected AI label(s) – they are correct")
        self.b_accept_sel.clicked.connect(self.accept_selected)
        row.addWidget(self.b_accept_sel)
        self.b_delete_sel = tool_button("delete-outline", "Delete selected label(s)  (Del)")
        self.b_delete_sel.clicked.connect(self.delete_selected_labels)
        row.addWidget(self.b_delete_sel)
        lay.addLayout(row)
        vs.addWidget(bottom)
        vs.setStretchFactor(0, 3)
        vs.setStretchFactor(1, 2)
        tabs.addTab(t1, icon("tag-multiple-outline"), "Labels")

        # ================= tab 2: AI assist
        t2 = QScrollArea()
        t2.setWidgetResizable(True)
        t2.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        al = QVBoxLayout(body)
        al.setContentsMargins(14, 12, 14, 14)
        al.setSpacing(9)
        t2.setWidget(body)
        al.addWidget(label("Method", "Small"))
        self.ai_method = QComboBox()
        for k, t, _ in AI_METHODS:
            self.ai_method.addItem(t, k)
        self.ai_method.currentIndexChanged.connect(self._ai_method_changed)
        al.addWidget(self.ai_method)
        self.ai_hint = label("", "Small", wrap=True)
        al.addWidget(self.ai_hint)
        self.ai_model = QComboBox()
        al.addWidget(self.ai_model)
        orow = QHBoxLayout()
        orow.addWidget(label("Output", "Small"))
        self.out_auto = QRadioButton("Auto")
        self.out_auto.setToolTip("Use each class's preferred shape (e.g. polygon for rails, ballast, wires)")
        self.out_box = QRadioButton("Box")
        self.out_poly = QRadioButton("Polygon")
        self.out_box.setToolTip("Always create boxes")
        self.out_poly.setToolTip("Always create polygons (segmentation)")
        self.out_auto.setChecked(True)
        orow.addWidget(self.out_auto)
        orow.addWidget(self.out_box)
        orow.addWidget(self.out_poly)
        orow.addStretch(1)
        al.addLayout(orow)
        crow = QHBoxLayout()
        crow.addWidget(label("Confidence", "Small"))
        self.conf = QSlider(Qt.Horizontal)
        self.conf.setRange(5, 90)
        self.conf.setValue(25)
        self.conf_label = label("0.25", "Small")
        self.conf.valueChanged.connect(lambda v: self.conf_label.setText(f"{v / 100:.2f}"))
        crow.addWidget(self.conf, 1)
        crow.addWidget(self.conf_label)
        al.addLayout(crow)
        self.ai_tiles = QCheckBox("Small parts (slower)")
        self.ai_tiles.setToolTip("For clips, bolts, insulators, number plates: also looks at 4 zoomed-in parts of the\n"
                                 "image, so small objects are found too. About 5× slower.")
        al.addWidget(self.ai_tiles)
        al.addWidget(divider())
        b1 = button("  Auto-label this image", "auto-fix", "Primary")
        b1.setMinimumHeight(36)
        b1.clicked.connect(self.ai_current)
        al.addWidget(b1)
        b2 = button("  Auto-label all images…", "checkbox-multiple-marked-outline")
        b2.clicked.connect(self.ai_batch)
        al.addWidget(b2)
        b3 = button("  Boxes → polygons (AI)", "vector-polygon")
        b3.setToolTip("Turn every box on this image into a precise polygon using Segment Anything")
        b3.clicked.connect(lambda: self._convert_polygons(None))
        al.addWidget(b3)
        b4 = button("  Remove AI labels…", "robot-off-outline")
        b4.setToolTip("Undo an auto-label run: remove AI labels from many images at once\n"
                      "(all AI labels, only unchecked ones, or only low-confidence ones)")
        b4.clicked.connect(self.remove_ai_labels)
        al.addWidget(b4)
        al.addWidget(label("AI Magic tool (S): click an object or drag a box around it on the image – the exact "
                           "outline is created with the selected class.", "Small", wrap=True))
        al.addStretch(1)
        tabs.addTab(t2, icon("auto-fix"), "AI Assist")
        self._ai_method_changed()
        return f

    def _shortcuts(self):
        def sc(seq, fn):
            s = QShortcut(QKeySequence(seq), self)
            s.setContext(Qt.WidgetWithChildrenShortcut)
            s.activated.connect(fn)
            return s

        sc("V", lambda: self.set_mode("select"))
        sc("B", lambda: self.set_mode("box"))
        sc("W", lambda: self.set_mode("box"))
        sc("P", lambda: self.set_mode("polygon"))
        sc("L", lambda: self.set_mode("line"))
        sc("M", lambda: self.b_loupe.toggle())
        sc("S", lambda: self.set_mode("ai"))
        sc("D", lambda: self.step(1))
        sc("A", lambda: self.step(-1))
        sc("PgDown", lambda: self.step(1))
        sc("PgUp", lambda: self.step(-1))
        sc("F", lambda: self.canvas.fit())
        sc("H", lambda: self.b_labels.toggle())
        sc("Ctrl+Z", self.do_undo)
        sc("Ctrl+Y", self.do_redo)
        sc("Ctrl+Shift+Z", self.do_redo)
        sc("Ctrl+Return", self.verify_next)
        sc("Ctrl+Enter", self.verify_next)
        sc("Ctrl+D", self.copy_from_previous)
        sc("F1", lambda: ShortcutsDialog(self).exec())
        sc("Q", lambda: self.class_picker())
        sc(QKeySequence.Delete, self.delete_selected_labels)
        for i in range(9):
            sc(str(i + 1), lambda i=i: self.choose_class(i))

    # ============================================================ project
    def set_project(self, project):
        self.commit()
        self.project = project
        self.key = None
        self.model.set_project(project)
        self.canvas.set_image(None)
        if project is not None:
            self.ask_class.setChecked(len(project.classes) > 9)
        self.refresh()

    def refresh(self):
        if self.project is None:
            return
        self._fill_classes()
        self._fill_models()
        self._update_std_link()
        if self.ref_toggle.isChecked():
            self.ref_card.set_class(self.project, self.canvas.current_class)
        self.model.reload()
        self._update_progress()
        if self.key is None or self.key not in self.project.images:
            if self.model.keys:
                self.open_key(self.model.keys[0])
            else:
                self.key = None
                self.canvas.set_image(None)
                self._update_status()
        else:
            rec = self.project.images[self.key]
            if rec.get("shapes", []) != self.canvas.shapes:  # changed elsewhere (e.g. Images page)
                self.canvas.set_shapes(rec.get("shapes", []))
                self._dirty = False
                self.undo = [json.dumps(self.canvas.shapes)]
                self.undo_pos = 0
                self._fill_shapes()
            self._select_in_list(self.key)
            self._update_status()

    def on_hide(self):
        self.commit()

    def on_navigate(self, key=None, filter=None, **kw):
        if filter:
            i = self.filter.findData(filter)
            if i >= 0:
                self.filter.setCurrentIndex(i)
            if self.model.keys:
                self.open_key(self.model.keys[0])
        if key:
            if key not in self.model.keys:
                self.filter.setCurrentIndex(0)
            self.open_key(key)

    def commit(self):
        """Write current canvas shapes into the project (only if the user edited them)."""
        if self.project is None or self.key is None or self.key not in self.project.images:
            return
        if not getattr(self, "_dirty", False):
            return
        shapes = self.canvas.get_shapes()
        if shapes != self.project.images[self.key].get("shapes", []):
            self.project.set_shapes(self.key, shapes)
        self._dirty = False

    # ============================================================== list
    def _apply_filter(self):
        self.commit()
        self.model.set_filter(self.filter.currentData(), self.search.text())
        if self.key and self.model.row_of(self.key) >= 0:
            self._select_in_list(self.key)
        self.img_count.setText(f"{len(self.model.keys)}")

    def _select_in_list(self, key):
        r = self.model.row_of(key)
        if r >= 0:
            idx = self.model.index(r)
            self._loading = True
            self.list.setCurrentIndex(idx)
            self.list.scrollTo(idx, QAbstractItemView.EnsureVisible)
            self._loading = False

    def _on_list_current(self, cur, prev):
        if self._loading or not cur.isValid():
            return
        k = cur.data(KeyRole)
        if k and k != self.key:
            self.open_key(k)

    def open_key(self, key):
        if self.project is None or key not in self.project.images:
            return
        self.commit()
        if self.key and self.key != key:
            self.prev_key = self.key
        self.key = key
        pm = None
        img = load_qimage(self.project.image_path(key))
        if not img.isNull():
            from PySide6.QtGui import QPixmap

            pm = QPixmap.fromImage(img)
        rec = self.project.images[key]
        self.canvas.verified = rec.get("status") == "verified"
        self.canvas.set_image(pm, rec.get("shapes", []))
        self._dirty = False
        self.undo = [json.dumps(self.canvas.shapes)]
        self.undo_pos = 0
        self._select_in_list(key)
        self._fill_shapes()
        self._update_status()

    def step(self, d: int):
        if not self.model.keys:
            return
        r = self.model.row_of(self.key) if self.key else -1
        r = max(0, min(len(self.model.keys) - 1, r + d))
        self.open_key(self.model.keys[r])

    def _update_progress(self):
        st = self.project.stats()
        n = st["images"]
        v = st["status"]["verified"]
        self.prog.setRange(0, max(1, n))
        self.prog.setValue(v)
        self.prog_label.setText(f"{v} of {n} verified  ·  {st['status']['review']} to review")
        self.img_count.setText(f"{len(self.model.keys)}")

    def _update_status(self):
        if self.project is None or self.key is None:
            self.st_name.setText("No image")
            self.st_size.setText("")
            self.st_badge.setText("")
            return
        rec = self.project.images[self.key]
        st = rec.get("status", "unlabeled")
        self.st_badge.setText(STATUS_LABELS[st])
        self.st_badge.set_color(STATUS_COLORS[st])
        r = self.model.row_of(self.key)
        self.st_name.setText(f"{self.key}   ({r + 1}/{len(self.model.keys)})")
        self.st_size.setText(f"{rec['w']} × {rec['h']} px")
        self.b_unverify.setEnabled(st == "verified")
        self.canvas.verified = st == "verified"

    # ============================================================ classes
    def _class_order(self):
        """Class indices ordered by group (template order) for display."""
        from ..railway import GROUPS

        order = [g for g, _, _ in GROUPS]
        groups: dict[str, list[int]] = {}
        for i in range(len(self.project.classes)):
            g = self.project.class_meta(i)["group"]
            groups.setdefault(g, []).append(i)
        keys = sorted(groups, key=lambda g: (order.index(g) if g in order else len(order), g))
        return [(g, groups[g]) for g in keys]

    def _fill_classes(self):
        from ..railway import GROUP_COLOR, GROUP_ICON

        cur = self.canvas.current_class if self.project and self.project.classes else 0
        flt = self.class_filter.text().strip().lower() if hasattr(self, "class_filter") else ""
        self.class_list.blockSignals(True)
        self.class_list.clear()
        st = self.project.stats()
        grouped = self._class_order()
        show_headers = len(grouped) > 1
        rows = 0
        for g, idxs in grouped:
            idxs = [i for i in idxs if not flt or flt in self.project.classes[i]["name"].lower() or flt in g.lower()]
            if not idxs:
                continue
            if show_headers:
                hi = QListWidgetItem()
                hi.setFlags(Qt.NoItemFlags)
                hi.setSizeHint(QSize(100, 26))
                self.class_list.addItem(hi)
                self.class_list.setItemWidget(hi, GroupHeader(g, GROUP_COLOR.get(g, C["muted"]),
                                                              GROUP_ICON.get(g, "shape-outline"),
                                                              sum(st["per_class"][i] for i in idxs)))
                rows += 1
            for i in idxs:
                c = self.project.classes[i]
                it = QListWidgetItem()
                it.setData(Qt.UserRole, i)
                it.setSizeHint(QSize(100, 32))
                self.class_list.addItem(it)
                self.class_list.setItemWidget(it, ClassRow(i, c, st["per_class"][i], self.project.class_meta(i)["defect"]))
                rows += 1
        n = len(self.project.classes)
        self.class_list.blockSignals(False)
        if n:
            self._select_class_item(min(cur, n - 1))
            self.canvas.set_current_class(min(cur, n - 1))
        self.canvas.set_classes(self.project.classes)
        self.shape_class.clear()
        for c in self.project.classes:
            self.shape_class.addItem(icon("circle", c["color"]), c["name"])

    def _select_class_item(self, idx):
        self.class_list.blockSignals(True)
        for r in range(self.class_list.count()):
            it = self.class_list.item(r)
            if it.data(Qt.UserRole) == idx:
                self.class_list.setCurrentItem(it)
                break
        self.class_list.blockSignals(False)

    def _on_class_item(self, it, prev=None):
        if it is not None and it.data(Qt.UserRole) is not None:
            self.canvas.set_current_class(int(it.data(Qt.UserRole)))

    def _class_double(self, it):
        if it is not None and it.data(Qt.UserRole) is not None:
            self.edit_class(int(it.data(Qt.UserRole)))

    def choose_class(self, i):
        if self.project is None or i >= len(self.project.classes):
            return
        self._select_class_item(i)
        self.canvas.set_current_class(i)
        if 0 <= self.canvas.selected < len(self.canvas.shapes):
            self.canvas.set_shape_class(self.canvas.selected, i)

    def class_picker(self, shape_idx: int | None = None, pos=None):
        """Grouped popup menu to pick a class (keyboard: Q, or after drawing)."""
        if self.project is None or not self.project.classes:
            return
        from PySide6.QtGui import QCursor

        from ..railway import GROUP_COLOR, GROUP_ICON

        m = QMenu(self)
        grouped = self._class_order()
        for gi, (g, idxs) in enumerate(grouped):
            if len(grouped) > 1:
                if gi:
                    m.addSeparator()
                h = m.addAction(icon(GROUP_ICON.get(g, "shape-outline"), GROUP_COLOR.get(g, C["muted"])), g.upper())
                h.setEnabled(False)
            for i in idxs:
                c = self.project.classes[i]
                a = m.addAction(icon("alert-octagon-outline" if self.project.class_meta(i)["defect"] else "circle",
                                     c["color"]), f"{c['name']}" + (f"   ({i + 1})" if i < 9 else ""))
                a.setData(i)
                if i == self.canvas.current_class:
                    m.setActiveAction(a)
        a = m.exec(pos or QCursor.pos())
        if a is None or a.data() is None:
            return
        ci = int(a.data())
        self._select_class_item(ci)
        self.canvas.set_current_class(ci)
        if shape_idx is None:
            shape_idx = self.canvas.selected
        if shape_idx is not None and 0 <= shape_idx < len(self.canvas.shapes):
            self.canvas.set_shape_class(shape_idx, ci)

    def _on_shape_created(self, idx):
        if self.ask_class.isChecked():
            from PySide6.QtCore import QTimer

            QTimer.singleShot(0, lambda: self.class_picker(idx))

    def add_railway_classes(self):
        from ..dialogs import RailwayTemplateDialog

        d = RailwayTemplateDialog(self.project.class_names(), self)
        if d.exec():
            self.commit()
            added, updated = self.project.add_template_classes(d.class_dicts())
            self._fill_classes()
            self.win.project_changed()
            if len(self.project.classes) > 9:
                self.ask_class.setChecked(True)
            toast(f"Railway template: {added} classes added, {updated} updated", "success")

    def add_class(self):
        from ..config import CLASS_COLORS

        used = {c["color"] for c in self.project.classes}
        col = next((c for c in CLASS_COLORS if c not in used), CLASS_COLORS[0])
        d = ClassDialog(self, color=col)
        if d.exec():
            name, color, prompt = d.values()
            meta = d.meta()
            try:
                i = self.project.add_class(name, color, prompt, meta["group"], meta["shape"], meta["defect"])
            except ValueError as e:
                QMessageBox.warning(self, "Class", str(e))
                return
            self.canvas.set_current_class(i)
            self._fill_classes()
            self.win.project_changed()

    def edit_class(self, i):
        c = self.project.classes[i]
        meta = self.project.class_meta(i)
        d = ClassDialog(self, c["name"], c["color"], c.get("prompt", ""), "Edit class", meta["group"], meta["shape"],
                        meta["defect"])
        if d.exec():
            name, color, prompt = d.values()
            m = d.meta()
            j = self.project.class_index(name)
            if j >= 0 and j != i:
                r = QMessageBox.question(self, "Merge classes",
                                         f"A class named '{self.project.classes[j]['name']}' already exists.\n\n"
                                         f"Merge '{c['name']}' into it? All its labels will be moved and "
                                         f"'{c['name']}' will be removed.")
                if r != QMessageBox.Yes:
                    return
                self.commit()
                self.project.remove_class(i, reassign_to=j)
                self.canvas.set_current_class(j - 1 if j > i else j)
                self._fill_classes()
                if self.key:
                    self.canvas.set_shapes(self.project.images[self.key]["shapes"])
                    self._dirty = False
                self._fill_shapes()
                self.model.reload()
                self.win.project_changed()
                toast(f"Merged into '{name}'", "success")
                return
            try:
                self.project.update_class(i, name, color, prompt, m["group"], m["shape"], m["defect"])
            except ValueError as e:
                QMessageBox.warning(self, "Class", str(e))
                return
            self._fill_classes()
            self._fill_shapes()
            self.canvas.update()
            self.model.reload()

    def delete_class(self, i):
        c = self.project.classes[i]
        n = self.project.stats()["per_class"][i]
        msg = f"Delete class '{c['name']}'?"
        if n:
            msg += f"\n\n{n} label(s) of this class will be deleted too."
        if QMessageBox.question(self, "Delete class", msg) != QMessageBox.Yes:
            return
        self.commit()
        self.project.remove_class(i)
        self._fill_classes()
        if self.key:
            self.canvas.set_shapes(self.project.images[self.key]["shapes"])
        self._fill_shapes()
        self.win.project_changed()

    def _class_menu(self, pos):
        it = self.class_list.itemAt(pos)
        if it is None or it.data(Qt.UserRole) is None:
            m = QMenu(self)
            m.addAction(icon("plus"), "Add class…", self.add_class)
            m.addAction(icon("train"), "Add railway classes…", self.add_railway_classes)
            m.exec(self.class_list.viewport().mapToGlobal(pos))
            return
        i = int(it.data(Qt.UserRole))
        m = QMenu(self)
        m.addAction(icon("pencil-outline"), "Edit…", lambda: self.edit_class(i))
        if i > 0:
            m.addAction(icon("arrow-up"), "Move up (changes shortcut number)", lambda: self._move_class(i, i - 1))
        if i < len(self.project.classes) - 1:
            m.addAction(icon("arrow-down"), "Move down", lambda: self._move_class(i, i + 1))
        m.addSeparator()
        m.addAction(icon("delete-outline", C["danger"]), "Delete…", lambda: self.delete_class(i))
        m.exec(self.class_list.viewport().mapToGlobal(pos))

    def _move_class(self, i, j):
        self.commit()
        self.project.move_class(i, j)
        self.canvas.set_current_class(j)
        self._fill_classes()
        if self.key:
            self.canvas.set_shapes(self.project.images[self.key]["shapes"])
        self._fill_shapes()

    # ============================================================= shapes
    def _fill_shapes(self):
        from PySide6.QtGui import QColor

        sel_rows = set(self._selected_rows()) if self.shape_list.count() == len(self.canvas.shapes) else set()
        self.shape_list.blockSignals(True)
        self.shape_list.clear()
        names = self.project.class_names()
        for i, s in enumerate(self.canvas.shapes):
            name = names[s["cls"]] if 0 <= s["cls"] < len(names) else "?"
            if s.get("source") == "ai":
                conf = f" {s['conf']:.2f}" if s.get("conf") is not None else ""
                src = f"AI{conf}" + ("  ✓" if s.get("reviewed") else "  · check" if not self.canvas.verified else "")
            else:
                src = "manual"
            it = QListWidgetItem(icon("vector-square" if s["type"] == "box" else "vector-polygon",
                                      self.project.class_color(s["cls"])), f"  {name}    ·  {src}")
            if is_unreviewed(s) and not self.canvas.verified:
                it.setForeground(QColor(C["warning"]))
                it.setToolTip("AI label – not checked yet (dashed on the image)")
            self.shape_list.addItem(it)
        self.shape_list.setCurrentRow(self.canvas.selected)
        for r in sel_rows:
            if r < self.shape_list.count():
                self.shape_list.item(r).setSelected(True)
        self.shape_list.blockSignals(False)
        self.labels_title.setText(f"Labels on this image  ({len(self.canvas.shapes)})")
        self._sync_shape_class()
        self._update_review_bar()

    def _update_review_bar(self):
        n = sum(1 for s in self.canvas.shapes if is_unreviewed(s)) if not self.canvas.verified else 0
        if n:
            self.review_text.setText(f"<b>{n} AI label{'s' if n != 1 else ''} to check</b><br>"
                                     f"<span style='font-size:11px'>click one on the image to review it</span>")
        self.review_bar.setVisible(bool(n))

    def _selected_rows(self) -> list[int]:
        rows = sorted({ix.row() for ix in self.shape_list.selectedIndexes()})
        rows = [r for r in rows if 0 <= r < len(self.canvas.shapes)]
        if not rows and 0 <= self.canvas.selected < len(self.canvas.shapes):
            rows = [self.canvas.selected]
        return rows

    def _on_shape_row(self, r):
        self.canvas.select(r)

    def _on_canvas_selection(self, idx):
        self.shape_list.blockSignals(True)
        if idx < 0:
            self.shape_list.clearSelection()
        self.shape_list.setCurrentRow(idx)
        if 0 <= idx < self.shape_list.count():
            self.shape_list.scrollToItem(self.shape_list.item(idx))
        self.shape_list.blockSignals(False)
        self._sync_shape_class()

    def _sync_shape_class(self):
        rows = self._selected_rows()
        ok = bool(rows)
        self.shape_class.setEnabled(ok)
        self.b_delete_sel.setEnabled(ok)
        self.b_accept_sel.setEnabled(any(is_unreviewed(self.canvas.shapes[r]) for r in rows) and
                                     not self.canvas.verified)
        if ok:
            self.shape_class.setCurrentIndex(self.canvas.shapes[rows[0]]["cls"])

    def _change_selected_class(self, ci):
        rows = self._selected_rows()
        if len(rows) > 1:
            self.canvas.set_class_for(rows, ci)
        elif rows:
            self.canvas.set_shape_class(rows[0], ci)

    def delete_selected_labels(self):
        """Delete the selected label(s) – from the image or several rows of the list (Del)."""
        if self.canvas._poly:          # while drawing a polygon Del is ignored
            return
        rows = self._selected_rows()
        if not rows:
            return
        self.canvas.delete_indices(rows)
        if len(rows) > 1:
            toast(f"Deleted {len(rows)} labels  ·  Ctrl+Z to undo", "info", 2200)

    def accept_selected(self):
        n = self.canvas.accept(self._selected_rows())
        if n:
            toast(f"Accepted {n} AI label{'s' if n != 1 else ''}", "success", 1500)

    def accept_all(self):
        n = self.canvas.accept(None)
        if n:
            toast(f"Accepted {n} AI label{'s' if n != 1 else ''} – Ctrl+Enter to verify this image", "success", 2200)

    def _delete_where(self, pred, what: str):
        idxs = [i for i, s in enumerate(self.canvas.shapes) if pred(s)]
        if not idxs:
            toast(f"No {what} on this image", "info", 1600)
            return
        self.canvas.delete_indices(idxs)
        toast(f"Deleted {len(idxs)} {what}  ·  Ctrl+Z to undo", "info", 2500)

    def _fill_cleanup_menu(self):
        m = self.cleanup_menu
        m.clear()
        shapes = self.canvas.shapes
        n_ai = sum(1 for s in shapes if s.get("source") == "ai")
        n_new = sum(1 for s in shapes if is_unreviewed(s))
        a = m.addAction(icon("check-all", C["success"]), f"Accept all AI labels  ({n_new})", self.accept_all)
        a.setEnabled(n_new > 0 and not self.canvas.verified)
        m.addSeparator()
        a = m.addAction(icon("robot-off-outline"), f"Delete AI labels not checked yet  ({n_new})",
                        lambda: self._delete_where(is_unreviewed, "unchecked AI labels"))
        a.setEnabled(n_new > 0)
        a = m.addAction(icon("robot-off-outline"), f"Delete all AI labels  ({n_ai})",
                        lambda: self._delete_where(lambda s: s.get("source") == "ai", "AI labels"))
        a.setEnabled(n_ai > 0)
        a = m.addAction(icon("percent-outline"), "Delete AI labels below confidence…", self._delete_low_conf)
        a.setEnabled(any(s.get("conf") is not None for s in shapes))
        cm = m.addMenu(icon("tag-outline"), "Delete all labels of class")
        counts = {}
        for s in shapes:
            counts[s["cls"]] = counts.get(s["cls"], 0) + 1
        for ci in sorted(counts):
            if 0 <= ci < len(self.project.classes):
                c = self.project.classes[ci]
                cm.addAction(icon("circle", c["color"]), f"{c['name']}  ({counts[ci]})",
                             lambda ci=ci, nm=c["name"]: self._delete_where(lambda s: s["cls"] == ci,
                                                                             f"'{nm}' labels"))
        cm.setEnabled(bool(counts))
        m.addSeparator()
        a = m.addAction(icon("delete-sweep-outline", C["danger"]), f"Delete ALL labels on this image  ({len(shapes)})",
                        self.clear_all)
        a.setEnabled(bool(shapes))

    def _delete_low_conf(self):
        from PySide6.QtWidgets import QInputDialog

        thr, ok = QInputDialog.getDouble(self, "Delete low-confidence AI labels",
                                         "Delete AI labels with confidence below:", 0.40, 0.01, 0.99, 2)
        if ok:
            self._delete_where(lambda s: s.get("source") == "ai" and s.get("conf") is not None and s["conf"] < thr,
                               f"AI labels below {thr:.2f}")

    def _shape_menu(self, pos):
        it = self.shape_list.itemAt(pos)
        if it is None:
            return
        i = self.shape_list.row(it)
        if not it.isSelected():
            self.shape_list.setCurrentRow(i)
        rows = self._selected_rows()
        many = len(rows) > 1
        m = QMenu(self)
        if any(is_unreviewed(self.canvas.shapes[r]) for r in rows) and not self.canvas.verified:
            m.addAction(icon("check-bold", C["success"]), "Accept (AI label is correct)", self.accept_selected)
        cm = m.addMenu(icon("tag-outline"), f"Change class ({len(rows)} labels)" if many else "Change class")
        for ci, c in enumerate(self.project.classes):
            cm.addAction(icon("circle", c["color"]), c["name"], lambda ci=ci: self._change_selected_class(ci))
        if not many and self.canvas.shapes[i]["type"] == "box":
            m.addAction(icon("vector-polygon"), "Convert to polygon (AI)", lambda: self._convert_polygons([i]))
        m.addSeparator()
        m.addAction(icon("delete-outline", C["danger"]), f"Delete {len(rows)} labels" if many else "Delete    Del",
                    self.delete_selected_labels)
        m.exec(self.shape_list.viewport().mapToGlobal(pos))

    def _on_shapes_changed(self):
        self._dirty = True
        snap = json.dumps(self.canvas.shapes)
        if not self.undo or self.undo[self.undo_pos] != snap:
            self.undo = self.undo[: self.undo_pos + 1] + [snap]
            self.undo = self.undo[-200:]
            self.undo_pos = len(self.undo) - 1
        self._after_edit()

    def _after_edit(self):
        self.commit()
        self._fill_shapes()
        if self.key:
            self.model.refresh_key(self.key)
        self._update_status()

    def do_undo(self):
        if self.undo_pos > 0:
            self._dirty = True
            self.undo_pos -= 1
            self.canvas.set_shapes(json.loads(self.undo[self.undo_pos]))
            self._after_edit()

    def do_redo(self):
        if self.undo_pos < len(self.undo) - 1:
            self._dirty = True
            self.undo_pos += 1
            self.canvas.set_shapes(json.loads(self.undo[self.undo_pos]))
            self._after_edit()

    def _replace_shapes(self, shapes):
        self.canvas.set_shapes(shapes)
        self._on_shapes_changed()

    def clear_all(self):
        if not self.canvas.shapes:
            return
        self._replace_shapes([])

    def copy_from_previous(self):
        if not self.prev_key or self.prev_key not in self.project.images or not self.key:
            toast("No previous image to copy from", "info")
            return
        prev = self.project.get_shapes(self.prev_key)
        if not prev:
            toast("The previous image has no labels", "info")
            return
        W, H = self.project.images[self.key]["w"], self.project.images[self.key]["h"]
        for s in prev:
            s["points"] = [[min(max(x, 0), W), min(max(y, 0), H)] for x, y in s["points"]]
            s["source"] = "manual"
        self._replace_shapes(merge_shapes(self.canvas.get_shapes(), prev, 0.9))
        toast(f"Copied {len(prev)} labels from previous image", "success", 1800)

    # ============================================================= modes
    def set_mode(self, mode):
        self.canvas.set_mode(mode)

    def _on_mode_changed(self, mode):
        b = self.tool_buttons.get(mode)
        if b:
            b.setChecked(True)
        self.mode_label.setText({"select": "Select", "box": "Box", "polygon": "Polygon", "line": "Line",
                                 "ai": "AI Magic"}[mode])

    def _toggle_loupe(self, on):
        self.canvas.magnifier = on
        self.canvas.update()

    def _on_current_class(self, idx):
        """Reference card follows the class; the drawing tool follows the class's shape (box / polygon / line)."""
        if self.project is None:
            return
        if hasattr(self, "ref_card"):
            if self.ref_toggle.isChecked():
                self.ref_card.set_class(self.project, idx)
            else:
                self._ref_pending = True
        if hasattr(self, "auto_tool") and self.auto_tool.isChecked() and self.canvas.mode in ("box", "polygon", "line") and \
                0 <= idx < len(self.project.classes) and not self.canvas._poly:
            from ..railway import shape_of

            want = shape_of(self.project.classes[idx])
            if want != self.canvas.mode:
                self.set_mode(want)

    def open_guide(self):
        if self.project is None:
            return
        from ..class_guide import ClassGuideDialog

        self.commit()
        d = ClassGuideDialog(self.project, self.canvas.current_class, self)
        d.add_template.connect(self._add_template_classes)
        d.open_image.connect(self._open_from_guide)
        d.standardised.connect(self._after_standardise)
        d.exec()

    def _add_template_classes(self, items):
        added, updated = self.project.add_template_classes(items)
        self._fill_classes()
        self.win.project_changed()
        if added:
            self.choose_class(len(self.project.classes) - 1)
        toast(f"Added {items[0]['name']}" if len(items) == 1 else f"{added} classes added", "success")

    def _open_from_guide(self, key):
        if self.filter.currentData() not in (None, "all"):
            i = self.filter.findData("all")
            if i >= 0:
                self.filter.setCurrentIndex(i)
        self.open_key(key)

    def _after_standardise(self):
        self._fill_classes()
        self._fill_shapes()
        self.canvas.update()
        self.model.reload()
        self.win.project_changed()
        self.project.save()
        self._update_std_link()
        toast("Class names updated to the standard railway names", "success")

    def _update_std_link(self):
        from ..railway import rename_plan

        n = len(rename_plan(self.project.class_names())) if self.project else 0
        self.std_link.setVisible(n > 0)
        self.std_link.setText(f"Use standard railway names ({n})  →")

    def _toggle_ref(self, on):
        self.ref_box.setVisible(on)
        self.ref_toggle.setIcon(icon("chevron-down" if on else "chevron-right", C["muted"]))
        if on and self.project is not None:
            self.ref_card.set_class(self.project, self.canvas.current_class)
        from ..config import SETTINGS

        try:
            SETTINGS.set("annotate_reference", bool(on))
        except Exception:
            pass

    def _toggle_labels(self, on):
        self.canvas.show_labels = on
        self.canvas.update()

    def _toggle_fill(self, on):
        self.canvas.show_fill = on
        self.canvas.update()

    # ============================================================ status
    def verify_next(self):
        if self.key is None:
            return
        self.commit()
        cur = self.key
        r = self.model.row_of(cur)
        self.project.set_status(cur, "verified")
        # move to the next image in the current list
        filt = self.filter.currentData()
        keys = list(self.model.keys)
        nxt = None
        if r + 1 < len(keys):
            nxt = keys[r + 1]
        if filt not in ("all", "verified"):
            self.model.reload()
            if nxt is None and self.model.keys:
                nxt = self.model.keys[min(r, len(self.model.keys) - 1)]
        else:
            self.model.refresh_key(cur)
        self._update_progress()
        self.win.project_changed()
        if nxt and nxt in self.project.images:
            self.open_key(nxt)
        else:
            self.open_key(cur)
            toast("All images in this list are done!", "success")

    def mark_empty(self):
        if self.key is None:
            return
        if self.canvas.shapes and QMessageBox.question(self, "No objects",
                                                       "Remove all labels and mark as a verified empty image?") != QMessageBox.Yes:
            return
        self.canvas.set_shapes([])
        self._on_shapes_changed()
        self.verify_next()

    def unverify(self):
        if self.key is None:
            return
        rec = self.project.images[self.key]
        rec["status"] = "review" if rec.get("shapes") else "unlabeled"
        self.project.mark_dirty()
        self.model.refresh_key(self.key)
        self._update_status()
        self._update_progress()
        self._fill_shapes()
        self.canvas.update()

    # ================================================================ AI
    def _fill_models(self):
        self.ai_model.clear()
        for m in self.project.models:
            self.ai_model.addItem(icon("brain"), f"{m.get('name')}  (mAP50 {m.get('map50', 0) or 0:.2f})", m["path"])
        if self.project.active_model:
            i = self.ai_model.findData(self.project.active_model)
            if i >= 0:
                self.ai_model.setCurrentIndex(i)
        self._ai_method_changed()

    def _ai_method_changed(self):
        k = self.ai_method.currentData()
        self.ai_hint.setText(next(h for kk, _, h in AI_METHODS if kk == k))
        self.ai_model.setVisible(k in ("model", "smart") and self.ai_model.count() > 0)
        if k == "model" and self.ai_model.count() == 0:
            self.ai_hint.setText("No trained model yet – train one on the Train page first.")
            self.ai_model.setVisible(True)
        if k == "smart" and self.ai_model.count() == 0:
            self.ai_hint.setText(self.ai_hint.text() + "\n\nNo trained model yet: label 30–50 images, train once "
                                 "(Train page) and this gets much better.")

    def _ai_params(self):
        return {"method": self.ai_method.currentData(), "conf": self.conf.value() / 100,
                "want": self._want(), "model": self.ai_model.currentData(), "tiles": self.ai_tiles.isChecked()}

    def _want(self):
        if self.out_poly.isChecked():
            return "polygon"
        if self.out_box.isChecked():
            return "box"
        from ..railway import shape_of

        return ["polygon" if shape_of(c) in ("polygon", "line") else "box" for c in self.project.classes]

    def _want_for(self, cls):
        w = self._want()
        return w[cls] if isinstance(w, list) and 0 <= cls < len(w) else (w if isinstance(w, str) else "box")

    def _check_ai_ready(self, method) -> bool:
        if not self.project.classes:
            QMessageBox.information(self, "Classes", "Add at least one class first (right panel → +).")
            return False
        if method == "model" and not self.ai_model.currentData():
            QMessageBox.information(self, "No model", "Train a model first, or choose another AI method.")
            return False
        if method == "smart" and not self.ai_model.currentData() and not self._visual_examples():
            pass   # text descriptions only – still works, just weaker
        if method == "visual" and not self._visual_examples():
            QMessageBox.information(self, "No examples",
                                    "Label a few objects by hand first (at least 1 image per class, ideally 3–5).\n"
                                    "Then AI learns what your objects look like and finds similar ones.")
            return False
        info = ENGINE.torch_info()
        if info.get("error"):
            QMessageBox.critical(self, "AI engine", info["error"])
            return False
        return True

    def _visual_examples(self, max_images=12, per_class=4):
        """Pick labelled images (verified first) that cover every class."""
        p = self.project
        cand = [k for k in p.order if p.images[k].get("shapes")]
        cand.sort(key=lambda k: 0 if p.images[k].get("status") == "verified" else 1)
        have = [0] * len(p.classes)
        chosen = []
        for k in cand:
            cls = {s["cls"] for s in p.images[k]["shapes"]}
            if any(0 <= c < len(have) and have[c] < per_class for c in cls):
                chosen.append(k)
                for c in cls:
                    if 0 <= c < len(have):
                        have[c] += 1
            if len(chosen) >= max_images:
                break
        ex = []
        for k in chosen:
            shapes = p.images[k]["shapes"]
            boxes = [list(shape_bbox(s)) for s in shapes if 0 <= s["cls"] < len(p.classes)]
            clss = [s["cls"] for s in shapes if 0 <= s["cls"] < len(p.classes)]
            ex.append((str(p.image_path(k)), boxes, clss))
        return ex

    def _prompts(self):
        from ..railway import prompts_of

        return [prompts_of(c) for c in self.project.classes]

    def _run_single(self, image_key, prm, ctx=None):
        """Worker-side: run the chosen AI method on one image and return cleaned shapes."""
        from ..ai.postprocess import clean_shapes
        from ..railway import shape_of

        p = self.project
        path = str(p.image_path(image_key))
        n = len(p.classes)
        tiles = prm.get("tiles", False)
        zconf = max(0.05, prm["conf"] * 0.5)        # zero-shot / example scores are lower than a trained model's
        method = prm["method"]
        if method == "text":
            shapes = ENGINE.text_detect(path, self._prompts(), zconf, want=prm["want"], tiles=tiles)
        elif method == "visual":
            shapes = ENGINE.visual_detect(path, zconf, want=prm["want"], tiles=tiles)
        elif method == "model":
            shapes = ENGINE.model_detect(prm["model"], path, p.class_lookup(), prm["conf"], want=prm["want"],
                                         tiles=tiles)
        else:  # smart
            shapes, covered = [], set()
            if prm.get("model"):
                covered = set(ENGINE.model_class_map(prm["model"], p.class_lookup()).values())
                shapes += ENGINE.model_detect(prm["model"], path, p.class_lookup(), prm["conf"], want=prm["want"],
                                              tiles=tiles)
            if len(covered) < n:
                if prm.get("visual_ready"):
                    extra = ENGINE.visual_detect(path, zconf, want=prm["want"], tiles=tiles)
                    learned = getattr(ENGINE, "visual_present", set())
                else:
                    extra = ENGINE.text_detect(path, self._prompts(), zconf, want=prm["want"], tiles=tiles)
                    learned = set()
                # rails / wires from a text description alone come out as blobs over the whole track –
                # those classes need your own examples or a trained model
                thin = {i for i, c in enumerate(p.classes) if shape_of(c) == "line"}
                shapes += [s for s in extra if s["cls"] not in covered and (s["cls"] not in thin or s["cls"] in learned)]
        rec = p.images.get(image_key, {})
        area = {i for i, c in enumerate(p.classes) if shape_of(c) in ("polygon", "line")}
        shapes = clean_shapes(shapes, rec.get("w", 1920), rec.get("h", 1080), area)
        if prm["want"] != "box":     # rails come back as a line label, not a box (unless boxes were asked for)
            shapes = self._as_line_labels(shapes, path, rec)
        return shapes

    def _as_line_labels(self, shapes, path, rec):
        """AI boxes / masks of line classes (rails, wires) → centre line with a width, like the Line tool."""
        from ..ai.lines import read_gray, shape_as_line
        from ..railway import shape_of

        line_ids = {i for i, c in enumerate(self.project.classes) if shape_of(c) == "line"}
        if not any(s["cls"] in line_ids for s in shapes):
            return shapes
        gray = read_gray(path) if any(s["cls"] in line_ids and s["type"] == "box" for s in shapes) else None
        W = rec.get("w") or (gray.shape[1] if gray is not None else 1920)
        H = rec.get("h") or (gray.shape[0] if gray is not None else 1080)
        try:
            cal = self.project.line_calibration()
        except Exception:
            cal = {}
        return [shape_as_line(s, gray, W, H, cal.get(s["cls"])) if s["cls"] in line_ids else s for s in shapes]

    def _prepare_job(self, prm):
        """What has to be prepared once before running (visual examples) – called on the UI thread."""
        n = len(self.project.classes)
        if prm["method"] == "visual":
            return self._visual_examples(), n
        if prm["method"] == "smart":
            covered = set()
            if prm.get("model"):
                try:
                    covered = set(ENGINE.model_class_map(prm["model"], self.project.class_lookup()).values())
                except Exception:
                    covered = set()
            if len(covered) < n:
                ex = self._visual_examples()
                if ex and any(c not in covered for _, _, cl in ex for c in cl):
                    return ex, n
        return None, n

    def ai_current(self):
        if self.key is None:
            return
        prm = self._ai_params()
        if not self._check_ai_ready(prm["method"]) or self._ai_busy():
            return
        key = self.key
        examples, n = self._prepare_job(prm)
        prompts = self._prompts()
        prm["visual_ready"] = examples is not None
        self.canvas.set_busy("AI is looking for objects…  (first run downloads the model)")

        def job(ctx):
            if examples is not None:
                ctx.report(0, 0, "Learning from your examples…")
                ENGINE.prepare_visual(examples, n, fallback_prompts=prompts)
            return self._run_single(key, prm, ctx)

        def done(shapes):
            self.canvas.set_busy("")
            self._ai_task = None
            if shapes is None or self.key != key:
                return
            before = len(self.canvas.shapes)
            merged = merge_shapes(self.canvas.get_shapes(), shapes)
            self._replace_shapes(merged)
            added = len(merged) - before
            if added:
                self._enter_review_mode()
            toast(f"AI added {added} label(s) – click one to accept, fix or delete it" if added else
                  (f"AI found {len(shapes)} object(s), all already labelled" if shapes else
                   "AI found nothing – try a lower confidence or a clearer description"),
                  "success" if shapes else "warning", 3500)

        self._ai_task = run_task(job, done, self._ai_error, parent=self)

    def _enter_review_mode(self):
        """After AI labelling: Select tool (click = select, drag = move, corners = resize, Del = delete)."""
        self.set_mode("select")
        self.right_tabs.setCurrentIndex(0)

    def remove_ai_labels(self):
        if self.project is None:
            return
        self.commit()
        d = RemoveAIDialog(self, self.project)
        if not d.exec():
            return
        plan = d.plan()
        if not plan:
            return
        p = self.project
        removed = 0
        for k, keep, r in plan:
            rec = p.images[k]
            status = "verified" if rec.get("status") == "verified" else ("review" if keep else "unlabeled")
            p.set_shapes(k, keep, status=status)
            removed += r
        p.save()
        if self.key and any(k == self.key for k, _, _ in plan):
            self.canvas.set_shapes(p.images[self.key]["shapes"])
            self._dirty = False
            self.undo = [json.dumps(self.canvas.shapes)]
            self.undo_pos = 0
        self.model.reload()
        self._fill_shapes()
        self._fill_classes()
        self._update_progress()
        self._update_status()
        self.win.project_changed()
        toast(f"Removed {removed} AI labels from {len(plan)} images", "success", 3500)

    def _ai_busy(self):
        if self._ai_task is not None and self._ai_task.isRunning():
            toast("AI is still working…", "info")
            return True
        return False

    def _ai_error(self, msg):
        self.canvas.set_busy("")
        self._ai_task = None
        QMessageBox.critical(self, "AI error", msg)

    def _ai_point(self, x, y):
        if self.key is None or self._ai_busy():
            return
        if not self.project.classes:
            QMessageBox.information(self, "Classes", "Add a class first.")
            return
        key, cls = self.key, self.canvas.current_class
        want = self._want_for(cls)
        path = str(self.project.image_path(key))
        self.canvas.set_busy("Segmenting object…")

        def job(ctx):
            return ENGINE.sam_point(path, x, y)

        self._ai_task = run_task(job, lambda poly: self._sam_done(key, cls, want, poly), self._ai_error, parent=self)

    def _ai_box(self, box):
        if self.key is None or self._ai_busy():
            return
        key, cls = self.key, self.canvas.current_class
        want = self._want_for(cls)
        path = str(self.project.image_path(key))
        self.canvas.set_busy("Segmenting object…")

        def job(ctx):
            r = ENGINE.sam_boxes(path, [box])
            return r[0] if r else []

        self._ai_task = run_task(job, lambda poly: self._sam_done(key, cls, want, poly, box), self._ai_error,
                                 parent=self)

    def _sam_done(self, key, cls, want, poly, fallback_box=None):
        self.canvas.set_busy("")
        self._ai_task = None
        if self.key != key:
            return
        if not poly or len(poly) < 3:
            if fallback_box:
                x1, y1, x2, y2 = fallback_box
                self.canvas.add_shape({"cls": cls, "type": "box", "points": [[x1, y1], [x2, y2]], "conf": None,
                                       "source": "manual"})
            else:
                toast("Could not find an object there – try clicking its centre or drag a box", "warning")
            return
        if want == "box":
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            shape = {"cls": cls, "type": "box", "points": [[min(xs), min(ys)], [max(xs), max(ys)]], "conf": None,
                     "source": "manual"}
        else:
            shape = {"cls": cls, "type": "polygon", "points": poly, "conf": None, "source": "manual"}
        self.canvas.add_shape(shape)
        self._on_shape_created(len(self.canvas.shapes) - 1)

    def _convert_polygons(self, indices):
        if self.key is None or self._ai_busy():
            return
        shapes = self.canvas.get_shapes()
        if indices is None:
            indices = [i for i, s in enumerate(shapes) if s["type"] == "box"]
        indices = [i for i in indices if 0 <= i < len(shapes) and shapes[i]["type"] == "box"]
        if not indices:
            toast("No boxes to convert", "info")
            return
        key = self.key
        path = str(self.project.image_path(key))
        boxes = [list(shape_bbox(shapes[i])) for i in indices]
        self.canvas.set_busy(f"Converting {len(boxes)} box(es) to polygons…")

        def job(ctx):
            return ENGINE.sam_boxes(path, boxes)

        def done(polys):
            self.canvas.set_busy("")
            self._ai_task = None
            if polys is None or self.key != key:
                return
            cur = self.canvas.get_shapes()
            ok = 0
            for i, poly in zip(indices, polys):
                if poly and len(poly) >= 3 and i < len(cur):
                    cur[i]["type"] = "polygon"
                    cur[i]["points"] = poly
                    ok += 1
            self._replace_shapes(cur)
            toast(f"Converted {ok} of {len(indices)} boxes", "success")

        self._ai_task = run_task(job, done, self._ai_error, parent=self)

    def ai_batch(self):
        if self.project is None:
            return
        prm = self._ai_params()
        if not self._check_ai_ready(prm["method"]) or self._ai_busy():
            return
        self.commit()
        d = BatchDialog(self, self.project.stats()["status"])
        if not d.exec():
            return
        scope, mode = d.scope.currentData(), d.mode.currentData()
        p = self.project
        keys = []
        for k in p.order:
            st = p.images[k].get("status", "unlabeled")
            if st == "verified":
                continue
            if scope == "unlabeled" and st != "unlabeled":
                continue
            keys.append(k)
        if not keys:
            toast("No images match – nothing to do", "info")
            return
        examples, n = self._prepare_job(prm)
        prompts = self._prompts()
        prm["visual_ready"] = examples is not None
        dlg = ProgressDialog(f"Auto-labelling {len(keys)} images", self)
        stats = {"images": 0, "objects": 0}

        def job(ctx):
            if examples is not None:
                ctx.report(0, 0, "Learning from your examples…")
                ENGINE.prepare_visual(examples, n, fallback_prompts=prompts)
            ctx.report(0, len(keys), "Loading AI model…")
            for i, k in enumerate(keys):
                ctx.report(i, len(keys), f"{k}  ·  {stats['objects']} objects found so far")
                shapes = self._run_single(k, prm, ctx)
                ctx.emit((k, shapes))
            return True

        def partial(item):
            k, shapes = item
            if k not in p.images:
                return
            old = p.images[k].get("shapes", [])
            new = shapes if mode == "replace" else merge_shapes(old, shapes)
            p.set_shapes(k, new, status="review" if new else "unlabeled")
            stats["images"] += 1
            stats["objects"] += len(shapes)
            self.model.refresh_key(k)
            if k == self.key:
                self.canvas.set_shapes(new)
                self._dirty = False
                self._fill_shapes()

        def done(res):
            dlg.accept()
            self._ai_task = None
            self.model.reload()
            self._update_progress()
            self._fill_classes()
            self.win.project_changed()
            p.save()
            toast(f"Auto-labelled {stats['images']} images · {stats['objects']} objects. Now review them!", "success",
                  5000)
            i = self.filter.findData("review")
            self.filter.setCurrentIndex(i)
            if self.model.keys:
                self.open_key(self.model.keys[0])
            if stats["objects"]:
                self._enter_review_mode()

        def err(msg):
            dlg.accept()
            self._ai_error(msg)

        self._ai_task = run_task(job, done, err, dlg.update_progress, partial, parent=self)
        dlg.cancelled.connect(self._ai_task.cancel)
        dlg.exec()
