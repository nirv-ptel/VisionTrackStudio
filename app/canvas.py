"""Annotation canvas: draw / edit bounding boxes and polygons with zoom & pan."""
from __future__ import annotations

import copy
import math

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QAction, QBrush, QColor, QCursor, QFont, QFontMetrics, QPainter, QPainterPath, QPen,
                           QPixmap, QPolygonF)
from PySide6.QtWidgets import QMenu, QToolTip, QWidget

from .theme import C, icon

HANDLE = 5.0          # handle half-size in screen px
HIT = 8.0             # hit tolerance in screen px
MIN_BOX = 3.0         # minimum box size in image px
BAR_H = 26.0          # floating edit bar (selected label) height in screen px

ACTION_TIPS = {"class": "Change class  (Q or 1–9)", "accept": "Accept – this AI label is correct",
               "delete": "Delete this label  (Del)"}


def is_unreviewed(s: dict) -> bool:
    return s.get("source") == "ai" and not s.get("reviewed")


def mark_reviewed(s: dict):
    """An AI label the user touched (moved / resized / re-classed / accepted) counts as reviewed."""
    if s.get("source") == "ai":
        s["reviewed"] = True


class AnnotationCanvas(QWidget):
    shapesChanged = Signal()                 # a finished edit (push undo, save)
    selectionChanged = Signal(int)
    cursorMoved = Signal(float, float)
    zoomChanged = Signal(float)
    modeChanged = Signal(str)
    aiPointRequested = Signal(float, float)
    aiBoxRequested = Signal(list)
    classChangeRequested = Signal(int, int)  # shape idx, new class
    shapeCreated = Signal(int)               # a new shape was drawn by the user
    convertToPolygonRequested = Signal(list) # shape indices
    classPickRequested = Signal(int, QPoint) # shape idx, global position for the class picker
    currentClassChanged = Signal(int)

    MODES = ("select", "box", "polygon", "line", "ai")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(300, 200)
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.pixmap: QPixmap | None = None
        self.shapes: list[dict] = []
        self.classes: list[dict] = []
        self.current_class = 0
        self.mode = "box"
        self.scale = 1.0
        self.offset = QPointF(0, 0)
        self.selected = -1
        self.hovered = -1
        self.hover_handle = None
        self.show_labels = True
        self.show_fill = True
        from .config import SETTINGS

        self.fill_alpha = int(SETTINGS.get("fill_opacity", 45))
        self.hidden_classes: set[int] = set()
        self.verified = False
        self.busy_text = ""
        # interaction state
        self._drag = None           # dict describing current drag
        self._poly: list[QPointF] = []   # in-progress polygon (image coords)
        self._mouse_img = QPointF(-1, -1)
        self._mouse_scr = QPointF(-1, -1)
        self._space = False
        self._user_view = False
        self._ai_box_start = None
        self._line_w: list[float] = []       # per-vertex width of the line being drawn (image px)
        self.line_width: float | None = None # current line width (image px); None = automatic from image size
        self._clickbox = None                # first corner of a click-click box
        self.magnifier = True
        self._actions: list[tuple[QRectF, str]] = []   # floating edit bar of the selected label
        self._hover_action = None
        self._label_font = QFont(self.font())
        self._label_font.setPointSizeF(8.5)
        self._label_font.setBold(True)

    # ================================================================= API
    def set_classes(self, classes: list[dict]):
        self.classes = classes
        self.update()

    def set_image(self, pixmap: QPixmap | None, shapes: list[dict] | None = None, keep_view=False):
        self.pixmap = pixmap
        self.shapes = copy.deepcopy(shapes or [])
        self.selected = -1
        self.hovered = -1
        self._poly = []
        self._drag = None
        if not keep_view:
            self._user_view = False
            self.fit()
        self.selectionChanged.emit(-1)
        self.update()

    def set_shapes(self, shapes: list[dict], keep_selection=False):
        sel = self.selected
        self.shapes = copy.deepcopy(shapes)
        self.selected = sel if keep_selection and 0 <= sel < len(self.shapes) else -1
        self.hovered = -1
        self.selectionChanged.emit(self.selected)
        self.update()

    def get_shapes(self) -> list[dict]:
        return copy.deepcopy(self.shapes)

    def set_mode(self, mode: str):
        if mode not in self.MODES:
            return
        if self._poly and mode != self.mode:
            self._poly = []
            self._line_w = []
        self._clickbox = None
        self.mode = mode
        self._drag = None
        self._update_cursor()
        self.modeChanged.emit(mode)
        self.update()

    def set_current_class(self, idx: int):
        self.current_class = idx
        self.currentClassChanged.emit(idx)
        self.update()

    def select(self, idx: int):
        self.selected = idx if 0 <= idx < len(self.shapes) else -1
        self.selectionChanged.emit(self.selected)
        self.update()

    def set_busy(self, text: str):
        self.busy_text = text
        self.update()

    def add_shape(self, shape: dict, select=True):
        self.shapes.append(shape)
        if select:
            self.selected = len(self.shapes) - 1
            self.selectionChanged.emit(self.selected)
        self.shapesChanged.emit()
        self.update()

    def delete_selected(self):
        if 0 <= self.selected < len(self.shapes):
            self.delete_indices([self.selected])

    def delete_indices(self, indices):
        """Delete several labels at once (one undo step)."""
        drop = {i for i in indices if 0 <= i < len(self.shapes)}
        if not drop:
            return
        self.shapes = [s for i, s in enumerate(self.shapes) if i not in drop]
        self.selected = -1
        self.hovered = -1
        self._actions = []
        self.selectionChanged.emit(-1)
        self.shapesChanged.emit()
        self.update()

    def set_shape_class(self, idx: int, cls: int):
        if 0 <= idx < len(self.shapes):
            self.shapes[idx]["cls"] = cls
            mark_reviewed(self.shapes[idx])
            self.shapesChanged.emit()
            self.update()

    def set_class_for(self, indices, cls: int):
        n = 0
        for i in indices:
            if 0 <= i < len(self.shapes):
                self.shapes[i]["cls"] = cls
                mark_reviewed(self.shapes[i])
                n += 1
        if n:
            self.shapesChanged.emit()
            self.update()

    def accept(self, indices=None):
        """Mark AI labels as reviewed (solid outline). None = all labels on this image."""
        idxs = range(len(self.shapes)) if indices is None else indices
        n = 0
        for i in idxs:
            if 0 <= i < len(self.shapes) and is_unreviewed(self.shapes[i]):
                mark_reviewed(self.shapes[i])
                n += 1
        if n:
            self.shapesChanged.emit()
            self.update()
        return n

    # ------------------------------------------------------------- view
    def fit(self):
        self._user_view = False
        if not self.pixmap or self.pixmap.isNull():
            self.scale = 1.0
            self.offset = QPointF(0, 0)
            return
        pw, ph = self.pixmap.width(), self.pixmap.height()
        w, h = max(self.width() - 40, 50), max(self.height() - 40, 50)
        self.scale = min(w / pw, h / ph)
        self.offset = QPointF((self.width() - pw * self.scale) / 2, (self.height() - ph * self.scale) / 2)
        self.zoomChanged.emit(self.scale)
        self.update()

    def zoom_by(self, factor: float, anchor: QPointF | None = None):
        if not self.pixmap:
            return
        if anchor is None:
            anchor = QPointF(self.width() / 2, self.height() / 2)
        new = max(0.02, min(40.0, self.scale * factor))
        img_pt = self.to_img(anchor)
        self.scale = new
        self.offset = QPointF(anchor.x() - img_pt.x() * new, anchor.y() - img_pt.y() * new)
        self.zoomChanged.emit(self.scale)
        self.update()

    def zoom_actual(self):
        self._user_view = True
        self.zoom_by(1.0 / self.scale)

    def to_img(self, p: QPointF) -> QPointF:
        return QPointF((p.x() - self.offset.x()) / self.scale, (p.y() - self.offset.y()) / self.scale)

    def to_scr(self, p) -> QPointF:
        x, y = (p.x(), p.y()) if isinstance(p, QPointF) else (p[0], p[1])
        return QPointF(x * self.scale + self.offset.x(), y * self.scale + self.offset.y())

    def _clamp(self, p: QPointF) -> QPointF:
        if not self.pixmap:
            return p
        return QPointF(min(max(p.x(), 0.0), float(self.pixmap.width())),
                       min(max(p.y(), 0.0), float(self.pixmap.height())))

    # ---------------------------------------------------------- geometry
    def _color(self, cls: int) -> QColor:
        if 0 <= cls < len(self.classes):
            return QColor(self.classes[cls].get("color", "#9CA3AF"))
        return QColor("#9CA3AF")

    def _name(self, cls: int) -> str:
        if 0 <= cls < len(self.classes):
            return self.classes[cls]["name"]
        return f"class {cls}"

    @staticmethod
    def _bbox(s) -> tuple[float, float, float, float]:
        xs = [p[0] for p in s["points"]]
        ys = [p[1] for p in s["points"]]
        return min(xs), min(ys), max(xs), max(ys)

    def _handles(self, idx: int) -> list[tuple[str, QPointF]]:
        s = self.shapes[idx]
        if s["type"] == "box":
            x1, y1, x2, y2 = self._bbox(s)
            xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
            pts = {"tl": (x1, y1), "tr": (x2, y1), "br": (x2, y2), "bl": (x1, y2),
                   "t": (xm, y1), "r": (x2, ym), "b": (xm, y2), "l": (x1, ym)}
            return [(k, self.to_scr(v)) for k, v in pts.items()]
        return [(i, self.to_scr(p)) for i, p in enumerate(s["points"])]

    def _hit_handle(self, pos: QPointF):
        if not (0 <= self.selected < len(self.shapes)):
            return None
        for key, hp in self._handles(self.selected):
            if abs(hp.x() - pos.x()) <= HIT and abs(hp.y() - pos.y()) <= HIT:
                return key
        return None

    def _shape_polygon(self, s) -> QPolygonF:
        if s["type"] == "box":
            x1, y1, x2, y2 = self._bbox(s)
            return QPolygonF([QPointF(x1, y1), QPointF(x2, y1), QPointF(x2, y2), QPointF(x1, y2)])
        return QPolygonF([QPointF(p[0], p[1]) for p in s["points"]])

    def _hit_shape(self, pos: QPointF) -> int:
        ip = self.to_img(pos)
        best, best_area = -1, float("inf")
        for i, s in enumerate(self.shapes):
            if s["cls"] in self.hidden_classes:
                continue
            poly = self._shape_polygon(s)
            inside = poly.containsPoint(ip, Qt.OddEvenFill)
            if not inside:
                # near the outline?
                tol = HIT / self.scale
                n = poly.count()
                for k in range(n):
                    a, b = poly.at(k), poly.at((k + 1) % n)
                    if _dist_seg(ip, a, b) <= tol:
                        inside = True
                        break
            if inside:
                x1, y1, x2, y2 = self._bbox(s)
                area = (x2 - x1) * (y2 - y1)
                if area < best_area:
                    best, best_area = i, area
        return best

    def _nearest_edge(self, idx: int, ip: QPointF):
        pts = self.shapes[idx]["points"]
        best, bd = None, float("inf")
        for k in range(len(pts)):
            a = QPointF(*pts[k])
            b = QPointF(*pts[(k + 1) % len(pts)])
            d = _dist_seg(ip, a, b)
            if d < bd:
                best, bd = k, d
        return best, bd

    # ============================================================ events
    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.pixmap and not self._user_view:
            self.fit()

    def wheelEvent(self, e):
        if not self.pixmap:
            return
        delta = e.angleDelta().y()
        if delta == 0:
            return
        if self.mode == "line" and e.modifiers() & Qt.ShiftModifier:
            self.change_line_width(1.15 if delta > 0 else 1 / 1.15)
            return
        factor = 1.15 if delta > 0 else 1 / 1.15
        self._user_view = True
        self.zoom_by(factor, e.position())

    def mousePressEvent(self, e):
        if not self.pixmap:
            return
        self.setFocus()
        pos = e.position()
        ip = self._clamp(self.to_img(pos))
        # --- panning: middle button, or space + left
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and self._space):
            self._drag = {"kind": "pan", "start": pos, "offset": QPointF(self.offset)}
            self.setCursor(Qt.ClosedHandCursor)
            return
        if e.button() == Qt.RightButton:
            if self.mode in ("polygon", "line") and self._poly:
                self._poly.pop()
                if self.mode == "line" and self._line_w:
                    self._line_w.pop()
                self.update()
                return
            if self._clickbox is not None:
                self._clickbox = None
                self.update()
                return
            self._context_menu(pos, e.globalPosition().toPoint())
            return
        if e.button() != Qt.LeftButton:
            return

        # --- floating edit bar of the selected label (class / accept / delete) works in every mode
        act = self._hit_action(pos)
        if act is not None and not self._poly:
            self._run_action(act, e.globalPosition().toPoint())
            return

        # --- handles of the selected shape are editable in every mode
        h = self._hit_handle(pos)
        if h is not None and self.mode not in ("polygon", "line") and self._clickbox is None:
            self._drag = {"kind": "handle", "handle": h, "orig": copy.deepcopy(self.shapes[self.selected]),
                          "start": ip, "moved": False}
            return

        # --- Ctrl + click / drag on a label = select & move it, whatever tool is active
        if e.modifiers() & Qt.ControlModifier and not self._poly:
            idx = self._hit_shape(pos)
            if idx >= 0:
                self.select(idx)
                self._drag = {"kind": "move", "start": ip, "orig": copy.deepcopy(self.shapes[idx]), "moved": False}
                self.setCursor(Qt.SizeAllCursor)
                return

        if self.mode == "select":
            idx = self._hit_shape(pos)
            if idx >= 0:
                self.select(idx)
                self._drag = {"kind": "move", "start": ip, "orig": copy.deepcopy(self.shapes[idx]), "moved": False}
                self.setCursor(Qt.SizeAllCursor)
            else:
                self.select(-1)
                self._drag = {"kind": "pan", "start": pos, "offset": QPointF(self.offset)}
                self.setCursor(Qt.ClosedHandCursor)
        elif self.mode == "box":
            if self._clickbox is not None:           # second click of a click-click box
                self._finish_box(self._clickbox, ip)
                self._clickbox = None
                return
            self._drag = {"kind": "newbox", "start": ip, "end": ip}
        elif self.mode == "line":
            self._poly.append(ip)
            self._line_w.append(self.current_line_width())
            self.update()
        elif self.mode == "polygon":
            if len(self._poly) >= 3 and self._near_first(pos):
                self._finish_polygon()
            else:
                self._poly.append(ip)
            self.update()
        elif self.mode == "ai":
            self._drag = {"kind": "aibox", "start": ip, "end": ip, "spos": pos}

    def mouseMoveEvent(self, e):
        pos = e.position()
        self._mouse_scr = pos
        ip = self.to_img(pos)
        self._mouse_img = ip
        self.cursorMoved.emit(ip.x(), ip.y())
        d = self._drag
        if d is None:
            # hover feedback: edit-bar buttons, handles and the label under the cursor (all tools)
            act = self._hit_action(pos) if not self._poly else None
            if act != self._hover_action:
                self._hover_action = act
                if act:
                    QToolTip.showText(e.globalPosition().toPoint(), ACTION_TIPS.get(act, ""), self)
                else:
                    QToolTip.hideText()
            h = self._hit_handle(pos) if self.mode not in ("polygon", "line") and act is None else None
            self.hover_handle = h
            idx = self._hit_shape(pos) if (self.mode not in ("polygon", "line") and act is None and not self._space) else -1
            if idx != self.hovered:
                self.hovered = idx
            self._update_cursor()
            self.update()
            return
        cip = self._clamp(ip)
        kind = d["kind"]
        if kind == "pan":
            delta = pos - d["start"]
            self.offset = d["offset"] + delta
            self._user_view = True
        elif kind in ("newbox", "aibox"):
            d["end"] = cip
        elif kind == "move":
            s = self.shapes[self.selected]
            dx, dy = cip.x() - d["start"].x(), cip.y() - d["start"].y()
            # keep the shape inside the image
            x1, y1, x2, y2 = self._bbox(d["orig"])
            W, H = self.pixmap.width(), self.pixmap.height()
            dx = min(max(dx, -x1), W - x2)
            dy = min(max(dy, -y1), H - y2)
            s["points"] = [[p[0] + dx, p[1] + dy] for p in d["orig"]["points"]]
            d["moved"] = True
        elif kind == "handle":
            self._apply_handle(d, cip)
            d["moved"] = True
        self.update()

    def mouseReleaseEvent(self, e):
        d = self._drag
        self._drag = None
        self._update_cursor()
        if d is None:
            return
        kind = d["kind"]
        if kind == "newbox":
            a, b = d["start"], d["end"]
            x1, x2 = sorted([a.x(), b.x()])
            y1, y2 = sorted([a.y(), b.y()])
            if (x2 - x1) >= MIN_BOX and (y2 - y1) >= MIN_BOX:
                self._finish_box(a, b)
            else:  # a simple click: select the label under the cursor, or start a click-click box
                hit = self._hit_shape(self.to_scr(a))
                if hit >= 0:
                    self.select(hit)
                else:
                    self.select(-1)
                    self._clickbox = a
        elif kind == "aibox":
            a, b = d["start"], d["end"]
            if abs(b.x() - a.x()) * self.scale < 6 and abs(b.y() - a.y()) * self.scale < 6:
                self.aiPointRequested.emit(a.x(), a.y())
            else:
                x1, x2 = sorted([a.x(), b.x()])
                y1, y2 = sorted([a.y(), b.y()])
                self.aiBoxRequested.emit([x1, y1, x2, y2])
        elif kind in ("move", "handle"):
            if d.get("moved"):
                s = self.shapes[self.selected]
                if s["type"] == "box":
                    x1, y1, x2, y2 = self._bbox(s)
                    s["points"] = [[round(x1, 2), round(y1, 2)], [round(x2, 2), round(y2, 2)]]
                else:
                    s["points"] = [[round(p[0], 2), round(p[1], 2)] for p in s["points"]]
                s["source"] = s.get("source", "manual")
                mark_reviewed(s)
                self.shapesChanged.emit()
        self.update()

    def mouseDoubleClickEvent(self, e):
        if not self.pixmap:
            return
        pos = e.position()
        if self.mode == "line":
            # the double-click's first click already added a point – drop the duplicate
            if len(self._poly) >= 2 and math.hypot(self._poly[-1].x() - self._poly[-2].x(),
                                                   self._poly[-1].y() - self._poly[-2].y()) * self.scale < 4:
                self._poly.pop()
                self._line_w.pop()
            if len(self._poly) >= 2:
                self._finish_line()
            return
        if self.mode == "polygon":
            if len(self._poly) >= 3:
                self._finish_polygon()
            return
        # insert a vertex on a polygon edge
        if 0 <= self.selected < len(self.shapes) and self.shapes[self.selected]["type"] == "polygon":
            ip = self.to_img(pos)
            k, dist = self._nearest_edge(self.selected, ip)
            if k is not None and dist <= HIT * 1.5 / self.scale:
                self.shapes[self.selected]["points"].insert(k + 1, [round(ip.x(), 2), round(ip.y(), 2)])
                mark_reviewed(self.shapes[self.selected])
                self.shapesChanged.emit()
                self.update()
                return
        if self.mode == "select":
            idx = self._hit_shape(pos)
            if idx >= 0:
                self.select(idx)

    def keyPressEvent(self, e):
        k = e.key()
        if k == Qt.Key_Space and not e.isAutoRepeat():
            self._space = True
            self._update_cursor()
            return
        if k in (Qt.Key_Return, Qt.Key_Enter) and self.mode == "polygon" and len(self._poly) >= 3:
            self._finish_polygon()
            return
        if k in (Qt.Key_Return, Qt.Key_Enter) and self.mode == "line" and len(self._poly) >= 2:
            self._finish_line()
            return
        if k in (Qt.Key_BracketLeft, Qt.Key_BracketRight) and self.mode == "line":
            self.change_line_width(1.15 if k == Qt.Key_BracketRight else 1 / 1.15)
            return
        if k == Qt.Key_Escape:
            if self._clickbox is not None:
                self._clickbox = None
            elif self._poly:
                self._poly = []
                self._line_w = []
            elif self._drag:
                self._drag = None
            else:
                self.select(-1)
            self.update()
            return
        if k == Qt.Key_Backspace and self._poly:
            if self.mode == "line" and self._line_w:
                self._line_w.pop()
            self._poly.pop()
            self.update()
            return
        if k in (Qt.Key_Delete, Qt.Key_Backspace):
            self.delete_selected()
            return
        if k in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down) and 0 <= self.selected < len(self.shapes):
            step = 10 if e.modifiers() & Qt.ShiftModifier else 1
            dx = {Qt.Key_Left: -step, Qt.Key_Right: step}.get(k, 0)
            dy = {Qt.Key_Up: -step, Qt.Key_Down: step}.get(k, 0)
            s = self.shapes[self.selected]
            s["points"] = [[p[0] + dx, p[1] + dy] for p in s["points"]]
            mark_reviewed(s)
            self.shapesChanged.emit()
            self.update()
            return
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self._space = False
            self._update_cursor()
            return
        super().keyReleaseEvent(e)

    def leaveEvent(self, e):
        self._mouse_scr = QPointF(-1, -1)
        self.hovered = -1
        self.hover_handle = None
        self._hover_action = None
        self.update()

    # ------------------------------------------------ floating edit bar
    def _hit_action(self, pos: QPointF):
        for r, key in self._actions:
            if r.contains(pos):
                return key
        return None

    def _run_action(self, key: str, gpos):
        idx = self.selected
        if not (0 <= idx < len(self.shapes)):
            return
        self._hover_action = None
        QToolTip.hideText()
        if key == "delete":
            self.delete_indices([idx])
        elif key == "accept":
            self.accept([idx])
        elif key == "class":
            self.classPickRequested.emit(idx, gpos)

    # ---------------------------------------------------------- helpers
    def _near_first(self, pos: QPointF) -> bool:
        if not self._poly:
            return False
        fp = self.to_scr(self._poly[0])
        return math.hypot(fp.x() - pos.x(), fp.y() - pos.y()) <= HIT + 2

    def _finish_polygon(self):
        if len(self._poly) >= 3:
            pts = [[round(p.x(), 2), round(p.y(), 2)] for p in self._poly]
            self._poly = []
            self.add_shape({"cls": self.current_class, "type": "polygon", "points": pts, "conf": None,
                            "source": "manual"})
            self.shapeCreated.emit(len(self.shapes) - 1)
        self.update()

    def _finish_box(self, a: QPointF, b: QPointF):
        x1, x2 = sorted([a.x(), b.x()])
        y1, y2 = sorted([a.y(), b.y()])
        if (x2 - x1) < MIN_BOX or (y2 - y1) < MIN_BOX:
            return
        self.add_shape({"cls": self.current_class, "type": "box",
                        "points": [[round(x1, 2), round(y1, 2)], [round(x2, 2), round(y2, 2)]],
                        "conf": None, "source": "manual"})
        self.shapeCreated.emit(len(self.shapes) - 1)

    # ---- line tool (rails, wires): a centre line with a width, saved as a polygon
    def current_line_width(self) -> float:
        if self.line_width is None:
            w = self.pixmap.width() if self.pixmap else 1920
            self.line_width = max(4.0, round(w * 0.009, 1))
        return self.line_width

    def change_line_width(self, f: float):
        self.line_width = max(1.0, min(400.0, self.current_line_width() * f))
        if self._poly and self._line_w:          # the point being placed next uses the new width;
            self._line_w[-1] = self.line_width   # also adjust the last placed point (feels natural)
        self.update()

    @staticmethod
    def line_outline(pts: list[QPointF], widths: list[float]) -> list[QPointF]:
        """Buffer a polyline (one width per vertex) into a closed outline."""
        n = len(pts)
        if n < 2:
            return []
        left, right = [], []
        for i in range(n):
            a = pts[max(0, i - 1)]
            b = pts[min(n - 1, i + 1)]
            dx, dy = b.x() - a.x(), b.y() - a.y()
            ln = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / ln, dx / ln
            h = widths[i] / 2 if i < len(widths) else widths[-1] / 2
            left.append(QPointF(pts[i].x() + nx * h, pts[i].y() + ny * h))
            right.append(QPointF(pts[i].x() - nx * h, pts[i].y() - ny * h))
        return left + right[::-1]

    def _finish_line(self):
        if len(self._poly) >= 2:
            out = self.line_outline(self._poly, self._line_w or [self.current_line_width()])
            W, H = self.pixmap.width(), self.pixmap.height()
            pts = [[round(min(max(q.x(), 0), W), 2), round(min(max(q.y(), 0), H), 2)] for q in out]
            self.add_shape({"cls": self.current_class, "type": "polygon", "points": pts, "conf": None,
                            "source": "manual"})
            self.shapeCreated.emit(len(self.shapes) - 1)
        self._poly = []
        self._line_w = []
        self.update()

    def _apply_handle(self, d, ip: QPointF):
        s = self.shapes[self.selected]
        h = d["handle"]
        if s["type"] == "box":
            x1, y1, x2, y2 = self._bbox(d["orig"])
            if isinstance(h, str):
                if "l" in h:
                    x1 = ip.x()
                if "r" in h:
                    x2 = ip.x()
                if "t" in h:
                    y1 = ip.y()
                if "b" in h:
                    y2 = ip.y()
            xa, xb = sorted([x1, x2])
            ya, yb = sorted([y1, y2])
            s["points"] = [[xa, ya], [xb, yb]]
        else:
            if isinstance(h, int) and h < len(s["points"]):
                s["points"][h] = [ip.x(), ip.y()]

    def _update_cursor(self):
        if self._drag and self._drag["kind"] == "pan":
            self.setCursor(Qt.ClosedHandCursor)
            return
        if self._space:
            self.setCursor(Qt.OpenHandCursor)
            return
        if self._hover_action:
            self.setCursor(Qt.PointingHandCursor)
            return
        h = self.hover_handle
        if h is not None:
            if isinstance(h, int):
                self.setCursor(Qt.PointingHandCursor)
            elif h in ("tl", "br"):
                self.setCursor(Qt.SizeFDiagCursor)
            elif h in ("tr", "bl"):
                self.setCursor(Qt.SizeBDiagCursor)
            elif h in ("t", "b"):
                self.setCursor(Qt.SizeVerCursor)
            else:
                self.setCursor(Qt.SizeHorCursor)
            return
        if self.mode == "select":
            self.setCursor(Qt.PointingHandCursor if self.hovered >= 0 else Qt.ArrowCursor)
        elif self.mode in ("box", "polygon", "line", "ai"):
            self.setCursor(Qt.CrossCursor)

    def _context_menu(self, pos: QPointF, gpos):
        idx = self._hit_shape(pos)
        if idx < 0 and not (0 <= self.selected < len(self.shapes)):
            return
        if idx >= 0:
            self.select(idx)
        idx = self.selected
        s = self.shapes[idx]
        menu = QMenu(self)
        if is_unreviewed(s):
            menu.addAction(icon("check-bold", C["success"]), "Accept – AI label is correct", lambda: self.accept([idx]))
        cm = menu.addMenu(icon("tag-outline"), "Change class")
        for ci, c in enumerate(self.classes):
            a = QAction(f"{ci + 1}.  {c['name']}", cm)
            a.setCheckable(True)
            a.setChecked(ci == s["cls"])
            a.triggered.connect(lambda _=False, ci=ci: self.set_shape_class(idx, ci))
            cm.addAction(a)
        if s["type"] == "polygon":
            ip = self.to_img(pos)
            h = self._hit_handle(pos)
            if isinstance(h, int) and len(s["points"]) > 3:
                menu.addAction(icon("close"), "Delete this point",
                               lambda: (s["points"].pop(h), mark_reviewed(s), self.shapesChanged.emit(), self.update()))
            menu.addAction(icon("vector-square"), "Convert to box", lambda: self._to_box(idx))
        else:
            menu.addAction(icon("auto-fix"), "Convert to polygon (AI segment)",
                           lambda: self.convertToPolygonRequested.emit([idx]))
        menu.addAction(icon("content-copy"), "Duplicate", lambda: self._duplicate(idx))
        menu.addSeparator()
        menu.addAction(icon("delete-outline", C["danger"]), "Delete    Del", self.delete_selected)
        menu.exec(gpos)

    def _to_box(self, idx):
        s = self.shapes[idx]
        x1, y1, x2, y2 = self._bbox(s)
        s["type"] = "box"
        s["points"] = [[x1, y1], [x2, y2]]
        mark_reviewed(s)
        self.shapesChanged.emit()
        self.update()

    def _duplicate(self, idx):
        s = copy.deepcopy(self.shapes[idx])
        s["points"] = [[p[0] + 10, p[1] + 10] for p in s["points"]]
        s["source"] = "manual"
        self.add_shape(s)

    # ============================================================ painting
    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(C["canvas"]))
        if not self.pixmap or self.pixmap.isNull():
            p.setPen(QColor(C["muted"]))
            p.drawText(self.rect(), Qt.AlignCenter, "No image selected")
            p.end()
            return
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.scale < 3)
        target = QRectF(self.offset.x(), self.offset.y(), self.pixmap.width() * self.scale,
                        self.pixmap.height() * self.scale)
        # soft shadow frame
        p.fillRect(target.adjusted(-1, -1, 1, 1), QColor(0, 0, 0, 160))
        p.drawPixmap(target, self.pixmap, QRectF(self.pixmap.rect()))

        # shapes
        order = [i for i in range(len(self.shapes)) if i != self.selected] + (
            [self.selected] if 0 <= self.selected < len(self.shapes) else [])
        for i in order:
            s = self.shapes[i]
            if s["cls"] in self.hidden_classes:
                continue
            self._paint_shape(p, i, s)
        if self.show_labels:
            for i in order:
                s = self.shapes[i]
                if s["cls"] not in self.hidden_classes:
                    self._paint_label(p, i, s)
        self._actions = []
        if 0 <= self.selected < len(self.shapes) and self.shapes[self.selected]["cls"] not in self.hidden_classes:
            self._paint_handles(p, self.selected)
            if self._drag is None and not self._poly:
                self._paint_edit_bar(p, self.selected)

        # in-progress drawing
        d = self._drag
        col = self._color(self.current_class)
        if d and d["kind"] in ("newbox", "aibox"):
            a, b = self.to_scr(d["start"]), self.to_scr(d["end"])
            r = QRectF(a, b).normalized()
            c2 = QColor(C["cyan"]) if d["kind"] == "aibox" else col
            fill = QColor(c2)
            fill.setAlpha(40)
            p.setPen(QPen(c2, 2, Qt.DashLine if d["kind"] == "aibox" else Qt.SolidLine))
            p.setBrush(fill)
            p.drawRect(r)
            iw, ih = abs(d["end"].x() - d["start"].x()), abs(d["end"].y() - d["start"].y())
            self._paint_tag(p, r.bottomRight() + QPointF(-2, 4), f"{int(iw)} × {int(ih)}", QColor(C["surface3"]),
                            anchor="tr")
        if self._clickbox is not None and self._mouse_scr.x() >= 0:
            a, b = self.to_scr(self._clickbox), self._mouse_scr
            r = QRectF(a, b).normalized()
            fill = QColor(col)
            fill.setAlpha(30)
            p.setPen(QPen(col, 1.6, Qt.DashLine))
            p.setBrush(fill)
            p.drawRect(r)
            p.setBrush(QColor("white"))
            p.setPen(QPen(col, 1.5))
            p.drawEllipse(a, 3.5, 3.5)
            self._paint_tag(p, b + QPointF(12, 14), "2nd click = opposite corner  ·  Esc", col, anchor="tl")
        if self._poly and self.mode == "line":
            pts = list(self._poly)
            ws = list(self._line_w)
            if self._mouse_scr.x() >= 0:
                pts.append(self._clamp(self.to_img(self._mouse_scr)))
                ws.append(self.current_line_width())
            out = self.line_outline(pts, ws)
            if len(out) >= 3:
                fill = QColor(col)
                fill.setAlpha(60)
                p.setBrush(fill)
                p.setPen(QPen(col, 1.4))
                p.drawPolygon(QPolygonF([self.to_scr(q) for q in out]))
            sp = [self.to_scr(q) for q in pts]
            p.setPen(QPen(QColor(255, 255, 255, 200), 1, Qt.DashLine))
            for k in range(len(sp) - 1):
                p.drawLine(sp[k], sp[k + 1])
            for k, q in enumerate(sp[:len(self._poly)]):
                p.setBrush(QColor("white"))
                p.setPen(QPen(col, 1.5))
                p.drawEllipse(q, 3.5, 3.5)
        if self._poly and self.mode == "polygon":
            pts = [self.to_scr(q) for q in self._poly]
            fill = QColor(col)
            fill.setAlpha(35)
            p.setBrush(fill)
            p.setPen(QPen(col, 2))
            path = QPainterPath(pts[0])
            for q in pts[1:]:
                path.lineTo(q)
            if self._mouse_scr.x() >= 0:
                path.lineTo(self._mouse_scr)
            p.drawPath(path)
            p.setPen(QPen(col, 1, Qt.DashLine))
            if self._mouse_scr.x() >= 0:
                p.drawLine(self._mouse_scr, pts[0])
            for k, q in enumerate(pts):
                r = 6 if (k == 0 and self._near_first(self._mouse_scr)) else 3.5
                p.setBrush(QColor("white") if k else col)
                p.setPen(QPen(col, 1.5))
                p.drawEllipse(q, r, r)

        # crosshair guides in drawing modes
        if self.mode == "line" and self._mouse_scr.x() >= 0 and target.contains(self._mouse_scr):
            w = self.current_line_width()
            p.setPen(QPen(QColor(255, 255, 255, 150), 1))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(self._mouse_scr, max(2.0, w * self.scale / 2), max(2.0, w * self.scale / 2))
            msg = (f"{self._name(self.current_class)}  ·  width {w:.0f}px  ·  [ ] change  ·  Enter = finish"
                   if self._poly else f"{self._name(self.current_class)}  ·  click along the centre line")
            self._paint_tag(p, self._mouse_scr + QPointF(14, 16), msg, col, anchor="tl")
        if self.mode in ("box", "ai") and self._mouse_scr.x() >= 0 and not self._space and (
                d is None or d["kind"] in ("newbox", "aibox")) and self._clickbox is None:
            ms = self._mouse_scr
            if target.contains(ms):
                p.setPen(QPen(QColor(255, 255, 255, 110), 1, Qt.DashLine))
                p.drawLine(QPointF(target.left(), ms.y()), QPointF(target.right(), ms.y()))
                p.drawLine(QPointF(ms.x(), target.top()), QPointF(ms.x(), target.bottom()))
                if self.mode == "box" and d is None:
                    self._paint_tag(p, ms + QPointF(12, 14), self._name(self.current_class), col, anchor="tl")
                elif self.mode == "ai" and d is None:
                    self._paint_tag(p, ms + QPointF(12, 14), "AI: click object or drag box", QColor(C["cyan"]),
                                    anchor="tl", dark_text=True)

        # cursor position (drawn on the canvas so hovering never changes the page layout)
        ms = self._mouse_scr
        if ms.x() >= 0 and target.contains(ms):
            ip = self.to_img(ms)
            self._paint_tag(p, QPointF(8, self.height() - 8), f"x {ip.x():.0f}   y {ip.y():.0f}",
                            QColor(12, 15, 22, 200), anchor="bl")

        # magnifier: exact corners / points on small objects without zooming in
        if (self.magnifier and ms.x() >= 0 and target.contains(ms) and not self._space
                and self.mode in ("box", "polygon", "line", "ai") and self.scale < 2.5
                and (self._drag is None or self._drag["kind"] in ("newbox", "aibox", "handle"))):
            self._paint_loupe(p, ms)

        # busy overlay
        if self.busy_text:
            fm = QFontMetrics(self.font())
            w = fm.horizontalAdvance(self.busy_text) + 48
            r = QRectF((self.width() - w) / 2, 18, w, 36)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(20, 24, 34, 235))
            p.drawRoundedRect(r, 18, 18)
            p.setBrush(QColor(C["cyan"]))
            p.drawEllipse(QPointF(r.left() + 18, r.center().y()), 4, 4)
            p.setPen(QColor(C["text"]))
            p.drawText(r.adjusted(28, 0, -10, 0), Qt.AlignVCenter | Qt.AlignLeft, self.busy_text)
        p.end()

    def _paint_loupe(self, p: QPainter, ms: QPointF):
        R = 62.0                                   # loupe radius (screen px)
        z = 3.0                                    # magnification relative to the current view
        ip = self.to_img(ms)
        half = R / (self.scale * z)                # half size of the source area (image px)
        src = QRectF(ip.x() - half, ip.y() - half, 2 * half, 2 * half)
        cx, cy = ms.x() + R + 22, ms.y() - R - 22
        if cx + R > self.width() - 4:
            cx = ms.x() - R - 22
        if cy - R < 4:
            cy = ms.y() + R + 22
        c = QPointF(cx, cy)
        dst = QRectF(cx - R, cy - R, 2 * R, 2 * R)
        path = QPainterPath()
        path.addEllipse(c, R, R)
        p.save()
        p.setClipPath(path)
        p.fillRect(dst, QColor(C["canvas"]))
        p.setRenderHint(QPainter.SmoothPixmapTransform, False)
        p.drawPixmap(dst, self.pixmap, src)
        # labels inside the loupe (outline only)
        sc = R / half
        for s in self.shapes:
            pts = [QPointF(cx + (q[0] - ip.x()) * sc, cy + (q[1] - ip.y()) * sc) for q in s["points"]]
            p.setPen(QPen(self._color(s["cls"]), 1.2))
            p.setBrush(Qt.NoBrush)
            if s["type"] == "box":
                p.drawRect(QRectF(pts[0], pts[1]).normalized())
            else:
                p.drawPolygon(QPolygonF(pts))
        p.setPen(QPen(QColor(255, 255, 255, 230), 1))
        p.drawLine(QPointF(cx - R, cy), QPointF(cx - 5, cy))
        p.drawLine(QPointF(cx + 5, cy), QPointF(cx + R, cy))
        p.drawLine(QPointF(cx, cy - R), QPointF(cx, cy - 5))
        p.drawLine(QPointF(cx, cy + 5), QPointF(cx, cy + R))
        p.restore()
        p.setPen(QPen(QColor(0, 0, 0, 160), 3))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(c, R, R)
        p.setPen(QPen(self._color(self.current_class), 1.6))
        p.drawEllipse(c, R, R)

    def _paint_edit_bar(self, p: QPainter, idx: int):
        """Small floating toolbar next to the selected label: class ▾ · accept (AI) · delete."""
        s = self.shapes[idx]
        col = self._color(s["cls"])
        x1, y1, x2, y2 = self._bbox(s)
        a, b = self.to_scr((x1, y1)), self.to_scr((x2, y2))
        fm = QFontMetrics(self.font())
        name = fm.elidedText(self._name(s["cls"]), Qt.ElideRight, 150)
        items = [("class", 12 + 10 + 7 + fm.horizontalAdvance(name) + 22)]
        if is_unreviewed(s) and not self.verified:
            items.append(("accept", BAR_H + 4))
        items.append(("delete", BAR_H + 4))
        W = sum(w for _, w in items)
        x, y = a.x(), b.y() + 7
        if y + BAR_H > self.height() - 30:          # no room below → above the label, right aligned
            x, y = b.x() - W, a.y() - BAR_H - 24
        x = min(max(x, 4.0), self.width() - W - 4.0)
        y = min(max(y, 4.0), self.height() - BAR_H - 30.0)
        bar = QRectF(x, y, W, BAR_H)
        p.save()
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(QPen(QColor(C["border2"]), 1))
        p.setBrush(QColor(22, 26, 36, 238))
        p.drawRoundedRect(bar, 7, 7)
        cx = x
        for k, (key, w) in enumerate(items):
            r = QRectF(cx, y, w, BAR_H)
            self._actions.append((r, key))
            if key == self._hover_action:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(255, 255, 255, 28))
                p.drawRoundedRect(r.adjusted(2, 2, -2, -2), 5, 5)
            if k:
                p.setPen(QPen(QColor(C["border2"]), 1))
                p.drawLine(QPointF(cx, y + 5), QPointF(cx, y + BAR_H - 5))
            if key == "class":
                p.setPen(Qt.NoPen)
                p.setBrush(col)
                p.drawEllipse(QPointF(cx + 14, y + BAR_H / 2), 5, 5)
                p.setPen(QColor(C["text"]))
                p.drawText(QRectF(cx + 25, y, w - 45, BAR_H), Qt.AlignVCenter | Qt.AlignLeft, name)
                icon("chevron-down", C["text2"]).paint(p, int(cx + w - 20), int(y + 5), 16, 16)
            elif key == "accept":
                icon("check-bold", C["success"]).paint(p, int(cx + (w - 16) / 2), int(y + 5), 16, 16)
            else:
                icon("delete-outline", C["danger"]).paint(p, int(cx + (w - 16) / 2), int(y + 5), 16, 16)
            cx += w
        p.restore()

    def _paint_shape(self, p: QPainter, i: int, s: dict):
        col = self._color(s["cls"])
        sel, hov = i == self.selected, i == self.hovered
        unreviewed = s.get("source") == "ai" and not self.verified and not s.get("reviewed")
        pen = QPen(col, 2.4 if sel else 2.3 if hov else 1.8)
        if unreviewed:
            pen.setStyle(Qt.DashLine)
        pen.setCosmetic(True)
        p.setPen(pen)
        if self.show_fill:
            fill = QColor(col)
            fill.setAlpha(min(255, self.fill_alpha + (45 if sel else 25 if hov else 0)))
            p.setBrush(fill)
        else:
            p.setBrush(Qt.NoBrush)
        if s["type"] == "box":
            x1, y1, x2, y2 = self._bbox(s)
            p.drawRect(QRectF(self.to_scr((x1, y1)), self.to_scr((x2, y2))))
        else:
            p.drawPolygon(QPolygonF([self.to_scr(q) for q in s["points"]]))
            if not sel:
                p.setPen(Qt.NoPen)
                p.setBrush(col)
                if self.scale > 0.6:
                    for q in s["points"]:
                        p.drawEllipse(self.to_scr(q), 1.8, 1.8)

    def _paint_label(self, p: QPainter, i: int, s: dict):
        col = self._color(s["cls"])
        x1, y1, x2, y2 = self._bbox(s)
        tl = self.to_scr((x1, y1))
        txt = self._name(s["cls"])
        if s.get("conf") is not None and s.get("source") == "ai":
            txt += f"  {s['conf']:.2f}"
        self._paint_tag(p, tl + QPointF(-1, -2), txt, col, anchor="bl")

    def _paint_tag(self, p: QPainter, pt: QPointF, text: str, col: QColor, anchor="bl", dark_text=None):
        p.save()
        p.setFont(self._label_font)
        fm = QFontMetrics(self._label_font)
        w = fm.horizontalAdvance(text) + 12
        h = fm.height() + 4
        if anchor == "bl":
            r = QRectF(pt.x(), pt.y() - h, w, h)
            if r.top() < 0:
                r.moveTop(pt.y() + 3)
        elif anchor == "tr":
            r = QRectF(pt.x() - w, pt.y(), w, h)
        else:
            r = QRectF(pt.x(), pt.y(), w, h)
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawRoundedRect(r, 4, 4)
        lum = 0.299 * col.red() + 0.587 * col.green() + 0.114 * col.blue()
        if dark_text is None:
            dark_text = lum > 160
        p.setPen(QColor("#0B0E14") if dark_text else QColor("white"))
        p.drawText(r, Qt.AlignCenter, text)
        p.restore()

    def _paint_handles(self, p: QPainter, idx: int):
        s = self.shapes[idx]
        col = self._color(s["cls"])
        for key, hp in self._handles(idx):
            hot = key == self.hover_handle
            r = HANDLE + (1.5 if hot else 0)
            p.setPen(QPen(col, 1.6))
            p.setBrush(QColor("white") if not hot else col)
            if s["type"] == "box":
                p.drawRect(QRectF(hp.x() - r, hp.y() - r, 2 * r, 2 * r))
            else:
                p.drawEllipse(hp, r - 0.5, r - 0.5)


def _dist_seg(p: QPointF, a: QPointF, b: QPointF) -> float:
    ax, ay, bx, by, px, py = a.x(), a.y(), b.x(), b.y(), p.x(), p.y()
    dx, dy = bx - ax, by - ay
    L = dx * dx + dy * dy
    if L == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))
