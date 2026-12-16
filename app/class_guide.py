"""Class reference: what an object looks like and how to label it.

* ReferenceView     – the drawing of a class (class_art) or, for custom classes, a placeholder.
* ExampleStrip      – real crops of this class from the user's own labels.
* ReferenceCard     – drawing + name + "draw as" + hint + real examples (used in the Annotate panel).
* ClassGuideDialog  – all classes of the project (and the rest of the railway template) in one place,
                      plus the one-click "standard names" fix.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImageReader, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QDialog, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QSizePolicy, QSplitter, QVBoxLayout, QWidget)

from .class_art import paint_reference
from .railway import (GROUP_COLOR, GROUP_ICON, GROUPS, SHAPE_NAMES, hint_of, rename_plan, shape_of,
                      standard_name, template_class_dicts)
from .theme import C, icon
from .widgets import ColorDot, label

SHAPE_ICON = {"box": "vector-square", "polygon": "vector-polygon", "line": "vector-polyline"}
SHAPE_HOW = {"box": "Box  (B)", "polygon": "Polygon  (P)", "line": "Line  (L)"}


# ------------------------------------------------------------------ drawing
class ReferenceView(QWidget):
    """16:10 drawing of a class with its label guide."""

    def __init__(self, parent=None, min_w=220):
        super().__init__(parent)
        self.name = ""
        self.color = QColor(C["accent"])
        self.setMinimumSize(min_w, int(min_w * 0.625))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        return int(w * 0.625)

    def sizeHint(self):
        return QSize(320, 200)

    def set_class(self, name: str, color):
        self.name, self.color = name, QColor(color)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        h = min(self.height(), int(w * 0.625))
        r = QRectF(0, 0, w, h)
        if not self.name or not paint_reference(p, r, self.name, self.color):
            path = QPainterPath()
            path.addRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
            p.fillPath(path, QColor(C["surface"]))
            p.setPen(QPen(QColor(C["border2"]), 1, Qt.DashLine))
            p.drawPath(path)
            p.setPen(QColor(C["muted"]))
            p.drawText(r.adjusted(16, 0, -16, 0), Qt.AlignCenter | Qt.TextWordWrap,
                       "No reference drawing for this custom class.\nYour own labelled examples appear below.")
        p.end()


# ------------------------------------------------------------------ real examples
_CROP_CACHE: dict[tuple, QPixmap] = {}


def crop_pixmap(path: Path, box, size: int = 96, aspect: float = 1.4) -> QPixmap | None:
    """Crop of one labelled object with some context, shaped like the tile (read straight from the file)."""
    key = (str(path), tuple(round(v) for v in box), size, aspect)
    if key in _CROP_CACHE:
        return _CROP_CACHE[key]
    x1, y1, x2, y2 = box
    bw, bh = max(2.0, x2 - x1) * 1.25, max(2.0, y2 - y1) * 1.25
    if bw / bh > aspect:
        bh = bw / aspect
    else:
        bw = bh * aspect
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    r = QRect(int(cx - bw / 2), int(cy - bh / 2), int(bw), int(bh))
    rd = QImageReader(str(path))
    full = rd.size()
    if not full.isValid():
        return None
    r = r.intersected(QRect(0, 0, full.width(), full.height()))
    if r.width() < 2 or r.height() < 2:
        return None
    rd.setClipRect(r)
    sc = min(1.0, 2 * size / max(r.width(), r.height()))
    rd.setScaledSize(QSize(max(1, int(r.width() * sc)), max(1, int(r.height() * sc))))
    img = rd.read()
    if img.isNull():
        return None
    pm = QPixmap.fromImage(img)
    if len(_CROP_CACHE) > 400:
        _CROP_CACHE.clear()
    _CROP_CACHE[key] = pm
    return pm


def examples_of(project, cls: int, n: int = 4) -> list[tuple[str, tuple]]:
    """Up to n labelled objects of a class, verified images and manual labels first, different images."""
    out = []
    order = sorted(project.order, key=lambda k: 0 if project.images[k].get("status") == "verified" else 1)
    for k in order:
        shapes = [s for s in project.images[k].get("shapes", []) if s["cls"] == cls]
        if not shapes:
            continue
        shapes.sort(key=lambda s: (s.get("source") == "ai", -_area(s)))
        s = shapes[0]
        pts = s["points"]
        out.append((k, (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts),
                        max(p[1] for p in pts))))
        if len(out) >= n:
            break
    return out


def _area(s):
    xs = [p[0] for p in s["points"]]
    ys = [p[1] for p in s["points"]]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


class ExampleStrip(QWidget):
    """Row of real crops; click one to open that image."""
    open_image = Signal(str)

    def __init__(self, n=4, size=72, parent=None):
        super().__init__(parent)
        self.n, self.size = n, size
        self.items: list[tuple[str, QPixmap]] = []
        self.color = QColor(C["accent"])
        self.empty_text = "No labels of this class yet"
        self.setMinimumHeight(size)
        self.setMouseTracking(True)
        self._hover = -1

    def sizeHint(self):
        return QSize(self.n * (self.size + 6), self.size)

    def set_items(self, items, color):
        self.items, self.color = items, QColor(color)
        self.update()

    def _rect(self, i):
        w = (self.width() - (self.n - 1) * 6) / self.n
        return QRectF(i * (w + 6), 0, w, self.height())

    def mouseMoveEvent(self, e):
        h = next((i for i in range(len(self.items)) if self._rect(i).contains(e.position())), -1)
        if h != self._hover:
            self._hover = h
            self.setCursor(Qt.PointingHandCursor if h >= 0 else Qt.ArrowCursor)
            self.setToolTip(f"{self.items[h][0]} – click to open" if h >= 0 else "")
            self.update()

    def leaveEvent(self, _):
        self._hover = -1
        self.update()

    def mousePressEvent(self, e):
        if self._hover >= 0:
            self.open_image.emit(self.items[self._hover][0])

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        if not self.items:
            p.setPen(QPen(QColor(C["border2"]), 1, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
            p.setPen(QColor(C["muted"]))
            f = p.font()
            f.setPixelSize(11)
            p.setFont(f)
            p.drawText(self.rect(), Qt.AlignCenter, self.empty_text)
            p.end()
            return
        for i in range(self.n):
            r = self._rect(i)
            path = QPainterPath()
            path.addRoundedRect(r, 5, 5)
            p.fillPath(path, QColor(C["canvas"]))
            if i < len(self.items):
                pm = self.items[i][1]
                if pm is not None and not pm.isNull():
                    s = pm.size().scaled(r.size().toSize(), Qt.KeepAspectRatio)
                    tr = QRectF(r.center().x() - s.width() / 2, r.center().y() - s.height() / 2, s.width(),
                                s.height())
                    p.save()
                    p.setClipPath(path)
                    p.drawPixmap(tr, pm, QRectF(pm.rect()))
                    p.restore()
                pen = QPen(self.color if i == self._hover else QColor(C["border2"]), 1.5 if i == self._hover else 1)
                p.setPen(pen)
                p.setBrush(Qt.NoBrush)
                p.drawPath(path)
        p.end()


# ------------------------------------------------------------------ card (Annotate panel)
class ReferenceCard(QFrame):
    """Compact 'what is this / how to draw it' card for the current class (drawing left, text right)."""
    open_image = Signal(str)
    use_tool = Signal(str)
    open_guide = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("RefCard")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        top = QHBoxLayout()
        top.setSpacing(10)
        self.view = ReferenceView(min_w=136)
        self.view.setFixedSize(136, 85)
        self.view.setCursor(Qt.PointingHandCursor)
        self.view.setToolTip("Open the class guide")
        self.view.mousePressEvent = lambda e: self.open_guide.emit()
        top.addWidget(self.view, 0, Qt.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(4)
        self.name = label("", "FieldLabel")
        col.addWidget(self.name)
        self.shape_btn = QPushButton("")
        self.shape_btn.setObjectName("Chip")
        self.shape_btn.setCursor(Qt.PointingHandCursor)
        self.shape_btn.setToolTip("Switch to this drawing tool")
        self.shape_btn.clicked.connect(lambda: self.use_tool.emit(self._shape))
        col.addWidget(self.shape_btn, 0, Qt.AlignLeft)
        self.hint = label("", "Small", wrap=True)
        self.hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        col.addWidget(self.hint)
        col.addStretch(1)
        top.addLayout(col, 1)
        lay.addLayout(top)
        self.examples = ExampleStrip(4, 40)
        self.examples.setFixedHeight(40)
        self.examples.open_image.connect(self.open_image)
        lay.addWidget(self.examples)
        self._shape = "box"

    def set_class(self, project, idx: int):
        if project is None or not (0 <= idx < len(project.classes)):
            self.view.set_class("", C["accent"])
            self.name.setText("")
            self.hint.setText("")
            self.examples.set_items([], C["accent"])
            return
        c = project.classes[idx]
        self.view.set_class(c["name"], c["color"])
        self.name.setText(c["name"])
        self._shape = shape_of(c)
        self.shape_btn.setText(" " + SHAPE_HOW[self._shape])
        self.shape_btn.setIcon(icon(SHAPE_ICON[self._shape], C["text2"]))
        h = hint_of(c) or "Draw a tight label around each object of this class."
        self.hint.setText(h if len(h) < 120 else h[:117].rsplit(" ", 1)[0] + " …")
        self.hint.setToolTip(h)
        self.examples.empty_text = "No labels of this class yet"
        self._pending = (project, idx, c["color"])
        if not hasattr(self, "_timer"):
            self._timer = QTimer(self)
            self._timer.setSingleShot(True)
            self._timer.setInterval(160)          # quick class switching (1–9) never waits for image reads
            self._timer.timeout.connect(self._load_examples)
        self._timer.start()

    def _load_examples(self):
        project, idx, col = self._pending
        if not (0 <= idx < len(project.classes)):
            return
        items = [(k, crop_pixmap(project.image_path(k), b, 80)) for k, b in examples_of(project, idx, 4)]
        self.examples.set_items(items, col)


# ------------------------------------------------------------------ dialog
class ClassGuideDialog(QDialog):
    """Every class with its drawing, how to label it and real examples."""
    add_template = Signal(list)       # template class dicts to add
    open_image = Signal(str)
    standardised = Signal()

    def __init__(self, project, current: int = 0, parent=None):
        super().__init__(parent)
        self.project = project
        self.setWindowTitle("Class guide")
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        head = QWidget()
        hl = QVBoxLayout(head)
        hl.setContentsMargins(22, 16, 22, 12)
        hl.setSpacing(4)
        hl.addWidget(label("Class guide", "SheetTitle"))
        hl.addWidget(label("What each railway object looks like and how to draw its label. The dashed shape in "
                           "the drawing is exactly what you draw on your photo.", "Muted", wrap=True))
        outer.addWidget(head)

        # standard-name banner
        self.banner = QFrame()
        self.banner.setObjectName("InfoBar")
        bl = QHBoxLayout(self.banner)
        bl.setContentsMargins(22, 8, 16, 8)
        self.banner_text = QLabel("")
        self.banner_text.setWordWrap(True)
        bl.addWidget(self.banner_text, 1)
        b = QPushButton("Use standard names")
        b.setObjectName("Primary")
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(self._standardise)
        bl.addWidget(b)
        outer.addWidget(self.banner)
        line = QFrame()
        line.setObjectName("Divider")
        outer.addWidget(line)

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        outer.addWidget(split, 1)
        self.list = QListWidget()
        self.list.setMinimumWidth(230)
        self.list.setMaximumWidth(320)
        self.list.currentItemChanged.connect(self._show)
        split.addWidget(self.list)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(22, 16, 22, 16)
        rl.setSpacing(10)
        self.view = ReferenceView(min_w=420)
        rl.addWidget(self.view, 0, Qt.AlignHCenter)
        row = QHBoxLayout()
        self.title = label("", "PageTitle")
        row.addWidget(self.title, 1)
        self.group_chip = label("", "SpecKey")
        row.addWidget(self.group_chip)
        rl.addLayout(row)
        self.how = label("", "FieldLabel")
        rl.addWidget(self.how)
        self.hint = label("", "Muted", wrap=True)
        rl.addWidget(self.hint)
        self.ai_desc = label("", "Small", wrap=True)
        rl.addWidget(self.ai_desc)
        rl.addSpacing(4)
        self.ex_title = label("From your images", "FieldLabel")
        rl.addWidget(self.ex_title)
        self.examples = ExampleStrip(5, 84)
        self.examples.open_image.connect(self._open)
        rl.addWidget(self.examples)
        rl.addStretch(1)
        brow = QHBoxLayout()
        brow.addStretch(1)
        self.b_add = QPushButton("Add to project")
        self.b_add.setObjectName("Primary")
        self.b_add.setCursor(Qt.PointingHandCursor)
        self.b_add.clicked.connect(self._add)
        brow.addWidget(self.b_add)
        b_close = QPushButton("Close")
        b_close.setCursor(Qt.PointingHandCursor)
        b_close.clicked.connect(self.accept)
        brow.addWidget(b_close)
        rl.addLayout(brow)
        split.addWidget(right)
        split.setStretchFactor(1, 1)

        self._fill(current)
        self.resize(1000, 760)
        self._fit_screen()

    def _fit_screen(self):
        scr = (self.parentWidget().screen() if self.parentWidget() else self.screen()).availableGeometry()
        self.resize(min(self.width(), scr.width() - 40), min(self.height(), scr.height() - 50))

    # -- data
    def _entries(self):
        """[(kind, payload)] – kind 'p' = project class idx, 't' = template dict, 'h' = header."""
        p = self.project
        out = []
        in_proj = set()
        groups: dict[str, list[int]] = {}
        from .railway import class_group

        for i, c in enumerate(p.classes):
            groups.setdefault(class_group(c), []).append(i)
            in_proj.add((standard_name(c["name"]) or c["name"]).lower())
        order = [g for g, _, _ in GROUPS]
        for g in sorted(groups, key=lambda g: order.index(g) if g in order else 99):
            out.append(("h", g))
            out += [("p", i) for i in groups[g]]
        rest = [t for t in template_class_dicts() if t["name"].lower() not in in_proj]
        if rest:
            out.append(("h", "Not in project yet"))
            out += [("t", t) for t in rest]
        return out

    def _fill(self, current=0):
        self.list.blockSignals(True)
        self.list.clear()
        sel = None
        for kind, pl in self._entries():
            it = QListWidgetItem()
            if kind == "h":
                it.setText(pl.upper())
                it.setFlags(Qt.NoItemFlags)
                it.setForeground(QColor(GROUP_COLOR.get(pl, C["muted"])))
                f = it.font()
                f.setPointSizeF(f.pointSizeF() * 0.85)
                f.setBold(True)
                it.setFont(f)
                if pl in GROUP_ICON:
                    it.setIcon(icon(GROUP_ICON[pl], GROUP_COLOR[pl]))
            elif kind == "p":
                c = self.project.classes[pl]
                it.setText(c["name"])
                it.setIcon(icon("circle", c["color"]))
                it.setData(Qt.UserRole, ("p", pl))
                if pl == current:
                    sel = it
            else:
                it.setText(pl["name"])
                it.setIcon(icon("circle-outline", pl["color"]))
                it.setForeground(QColor(C["muted"]))
                it.setData(Qt.UserRole, ("t", pl))
            self.list.addItem(it)
        self.list.blockSignals(False)
        if sel is None:
            sel = next((self.list.item(i) for i in range(self.list.count()) if self.list.item(i).data(Qt.UserRole)),
                       None)
        if sel:
            self.list.setCurrentItem(sel)
            self._show(sel)
        plan = rename_plan(self.project.class_names())
        self.banner.setVisible(bool(plan))
        if plan:
            self.banner_text.setText("Standard railway names make labels, models and reports clearer:  " +
                                     ",  ".join(f"<b>{o}</b> → <b>{n}</b>" for _, o, n in plan) +
                                     ".  Your labels and trained models keep working.")

    def _show(self, it, _prev=None):
        if it is None or not it.data(Qt.UserRole):
            return
        kind, pl = it.data(Qt.UserRole)
        if kind == "p":
            c = self.project.classes[pl]
            idx = pl
        else:
            c, idx = pl, None
        from .railway import class_group, prompts_of

        self.view.set_class(c["name"], c["color"])
        self.title.setText(c["name"])
        g = class_group(c)
        self.group_chip.setText(g)
        sh = shape_of(c)
        self.how.setText(f"Draw as: {SHAPE_NAMES[sh]}" + {"box": "  ·  tool B", "polygon": "  ·  tool P",
                                                          "line": "  ·  tool L"}[sh])
        self.hint.setText(hint_of(c) or "Draw a tight label around each object of this class.")
        self.ai_desc.setText("AI looks for: " + "  ·  ".join(prompts_of(c)))
        if idx is not None:
            items = [(k, crop_pixmap(self.project.image_path(k), b, 140)) for k, b in examples_of(self.project, idx, 5)]
            self.examples.empty_text = "No labels of this class yet"
        else:
            items = []
            self.examples.empty_text = "Not in this project yet – add it to start labelling"
        self.examples.set_items(items, c["color"])
        self.b_add.setVisible(kind == "t")
        self._current = (kind, pl)

    def _add(self):
        kind, pl = getattr(self, "_current", (None, None))
        if kind != "t":
            return
        self.add_template.emit([pl])
        self._fill(len(self.project.classes) - 1)

    def _open(self, key):
        self.open_image.emit(key)
        self.accept()

    def _standardise(self):
        plan = rename_plan(self.project.class_names())
        if not plan:
            return
        txt = "\n".join(f"   {o}  →  {n}" for _, o, n in plan)
        if QMessageBox.question(self, "Standard names", f"Rename these classes?\n\n{txt}\n\nAll labels stay. "
                                                        f"Your trained model still recognises the old names.") \
                != QMessageBox.Yes:
            return
        self.project.standardise_classes()
        self.standardised.emit()
        self._fill(0)
