"""Lightweight painted charts matching the app theme."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .theme import C


class HBarChart(QWidget):
    """Horizontal bars: [(label, value, color)]."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: list[tuple[str, float, str]] = []
        self.bar_h = 18
        self.gap = 10
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

    def set_items(self, items):
        self.items = list(items)
        self.setMinimumHeight(max(60, len(self.items) * (self.bar_h + self.gap) + 10))
        self.updateGeometry()
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if not self.items:
            p.setPen(QColor(C["muted"]))
            p.drawText(self.rect(), Qt.AlignCenter, "No data yet")
            return
        fm = QFontMetrics(self.font())
        label_w = min(160, max(fm.horizontalAdvance(t) for t, _, _ in self.items) + 12)
        val_w = max(fm.horizontalAdvance(str(int(v))) for _, v, _ in self.items) + 14
        mx = max((v for _, v, _ in self.items), default=1) or 1
        W = self.width() - label_w - val_w
        y = 4
        for text, v, col in self.items:
            p.setPen(QColor(C["text2"]))
            p.drawText(QRectF(0, y, label_w - 8, self.bar_h), Qt.AlignVCenter | Qt.AlignLeft,
                       fm.elidedText(text, Qt.ElideRight, label_w - 10))
            track = QRectF(label_w, y + 3, W, self.bar_h - 6)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(C["surface3"]))
            p.drawRoundedRect(track, 6, 6)
            bw = max(4.0, W * v / mx) if v > 0 else 0
            if bw:
                p.setBrush(QColor(col))
                p.drawRoundedRect(QRectF(label_w, y + 3, bw, self.bar_h - 6), 6, 6)
            p.setPen(QColor(C["text"]))
            p.drawText(QRectF(label_w + W + 6, y, val_w, self.bar_h), Qt.AlignVCenter | Qt.AlignLeft, str(int(v)))
            y += self.bar_h + self.gap


class StackedBar(QWidget):
    """Single segmented progress bar with legend: [(label, value, color)]."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items = []
        self.setMinimumHeight(52)

    def set_items(self, items):
        self.items = list(items)
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        total = sum(v for _, v, _ in self.items)
        bar = QRectF(0, 4, self.width(), 12)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(C["surface3"]))
        p.drawRoundedRect(bar, 6, 6)
        if total > 0:
            x = 0.0
            p.save()
            from PySide6.QtGui import QPainterPath

            clip = QPainterPath()
            clip.addRoundedRect(bar, 6, 6)
            p.setClipPath(clip)
            for _, v, col in self.items:
                w = self.width() * v / total
                p.setBrush(QColor(col))
                p.drawRect(QRectF(x, 4, w, 12))
                x += w
            p.restore()
        fm = QFontMetrics(self.font())
        x = 0
        for text, v, col in self.items:
            p.setBrush(QColor(col))
            p.setPen(Qt.NoPen)
            p.drawEllipse(QRectF(x, 30, 9, 9))
            pct = f" {100 * v / total:.0f}%" if total else ""
            s = f"{text}  {int(v)}{pct}"
            p.setPen(QColor(C["text2"]))
            p.drawText(int(x + 14), 39, s)
            x += 14 + fm.horizontalAdvance(s) + 22


class Timeline(QWidget):
    """Video timeline: per-class presence rows + playhead. Click / drag to seek."""
    seekRequested = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.total = 0
        self.rows: list[tuple[str, str, object]] = []   # (name, color, numpy bool array)
        self.pos = 0
        self.processed = 0
        self.events: list[int] = []
        self.setMinimumHeight(44)
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)
        self._hover_x = -1

    def set_data(self, total: int, rows, processed: int | None = None, events=None):
        self.total = max(0, int(total))
        self.rows = rows
        if processed is not None:
            self.processed = processed
        if events is not None:
            self.events = events
        h = 18 + max(1, len(rows)) * 9
        self.setMinimumHeight(min(120, h))
        self.update()

    def set_pos(self, pos: int):
        self.pos = pos
        self.update()

    def _x_to_frame(self, x):
        if self.total <= 0:
            return 0
        return int(max(0, min(self.total - 1, x / max(1, self.width()) * self.total)))

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.total > 0:
            self.seekRequested.emit(self._x_to_frame(e.position().x()))

    def mouseMoveEvent(self, e):
        self._hover_x = e.position().x()
        if e.buttons() & Qt.LeftButton and self.total > 0:
            self.seekRequested.emit(self._x_to_frame(e.position().x()))
        self.update()

    def leaveEvent(self, e):
        self._hover_x = -1
        self.update()

    def paintEvent(self, e):
        import numpy as np

        p = QPainter(self)
        W, H = self.width(), self.height()
        p.fillRect(self.rect(), QColor(C["bg"]))
        if self.total <= 0:
            p.setPen(QColor(C["muted"]))
            p.drawText(self.rect(), Qt.AlignCenter, "Timeline – run analysis to see where objects appear")
            return
        # processed region
        pw = W * min(1.0, self.processed / self.total)
        p.fillRect(QRectF(0, 0, pw, H), QColor(C["surface"]))
        n = max(1, len(self.rows))
        top = 6
        rh = (H - 14) / n
        bins = max(1, W)
        for r, (name, col, arr) in enumerate(self.rows):
            if arr is None or len(arr) == 0:
                continue
            a = np.asarray(arr[: self.total], dtype=bool)
            if len(a) < self.total:
                a = np.pad(a, (0, self.total - len(a)))
            # downsample to pixel bins
            idx = np.arange(bins)
            lo = np.minimum((idx * self.total / bins).astype(int), self.total - 1)
            hi = np.maximum(lo + 1, ((idx + 1) * self.total / bins).astype(int))
            hi = np.minimum(hi, self.total)
            cs = np.concatenate([[0], np.cumsum(a)])
            occ = (cs[hi] - cs[lo]) > 0
            qc = QColor(col)
            p.setPen(Qt.NoPen)
            p.setBrush(qc)
            y = top + r * rh
            x = 0
            while x < bins:
                if occ[x]:
                    x2 = x
                    while x2 < bins and occ[x2]:
                        x2 += 1
                    p.drawRect(QRectF(x, y + 1, x2 - x, max(2.0, rh - 3)))
                    x = x2
                else:
                    x += 1
        # event markers (line crossings)
        p.setPen(QPen(QColor(C["cyan"]), 1))
        for f in self.events[-500:]:
            x = W * f / self.total
            p.drawLine(int(x), H - 6, int(x), H)
        # playhead
        x = W * self.pos / self.total
        p.setPen(QPen(QColor("white"), 2))
        p.drawLine(int(x), 0, int(x), H)
        if self._hover_x >= 0:
            p.setPen(QPen(QColor(255, 255, 255, 70), 1))
            p.drawLine(int(self._hover_x), 0, int(self._hover_x), H)
