"""Import dialogs for normal video and 360° video / photos.

Layout rule for both dialogs: header and footer are fixed, only the middle part may scroll, and the
dialog is sized to the screen it opens on – so the Cancel / Import buttons are always visible.
"""
from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QDialog, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox,
                               QVBoxLayout, QWidget)

from .theme import C
from .widgets import label

MONO = ["Cascadia Mono", "Consolas", "DejaVu Sans Mono", "monospace"]
AMBER = "#E8A33D"


def _mono(px: int = 12, bold=False) -> QFont:
    f = QFont()
    f.setFamilies(MONO)
    f.setPixelSize(px)
    if bold:
        f.setWeight(QFont.DemiBold)
    return f


def _np_to_pixmap(img) -> QPixmap:
    import cv2

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


def _timecode(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# =============================================================== building blocks
class SpecStrip(QWidget):
    """A row of small 'key / value' readouts, like the metadata line of a camera clip."""

    def __init__(self, items: list[tuple[str, str]], parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self._vals: dict[str, QLabel] = {}
        for i, (key, value) in enumerate(items):
            if i:
                sep = QFrame()
                sep.setObjectName("VDivider")
                sep.setFixedHeight(28)
                lay.addWidget(sep)
            box = QWidget()
            v = QVBoxLayout(box)
            v.setContentsMargins(0 if i == 0 else 14, 0, 14, 0)
            v.setSpacing(2)
            v.addWidget(label(key, "SpecKey"))
            val = label(value, "SpecVal")
            v.addWidget(val)
            self._vals[key] = val
            lay.addWidget(box)
        lay.addStretch(1)

    def set(self, key: str, value: str):
        if key in self._vals:
            self._vals[key].setText(value)


class Segmented(QWidget):
    """Row of joined toggle buttons. currentData() / setCurrentData() like a combo box."""
    changed = Signal(object)

    def __init__(self, options: list[tuple[str, object]], parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self._data = []
        n = len(options)
        for i, (text, data) in enumerate(options):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setObjectName("SegFirst" if i == 0 else "SegLast" if i == n - 1 else "SegMid")
            b.setProperty("seg", True)
            self.group.addButton(b, i)
            lay.addWidget(b)
            self._data.append(data)
        lay.addStretch(1)
        self.group.idClicked.connect(lambda i: self.changed.emit(self._data[i]))

    def currentData(self):
        i = self.group.checkedId()
        return self._data[i] if i >= 0 else None

    def setCurrentData(self, data, emit=False):
        hit = False
        for i, d in enumerate(self._data):
            if d == data:
                self.group.button(i).setChecked(True)
                hit = True
        if not hit:  # custom value: nothing checked
            self.group.setExclusive(False)
            for b in self.group.buttons():
                b.setChecked(False)
            self.group.setExclusive(True)
        if emit and hit:
            self.changed.emit(data)


class SheetDialog(QDialog):
    """Header + scrollable body + pinned footer. Never taller than the screen."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.head = QWidget()
        self.head.setObjectName("SheetHead")
        hl = QVBoxLayout(self.head)
        hl.setContentsMargins(24, 18, 24, 14)
        hl.setSpacing(12)
        self.title_lbl = label(title, "SheetTitle")
        hl.addWidget(self.title_lbl)
        self.head_lay = hl
        outer.addWidget(self.head)
        line = QFrame()
        line.setObjectName("Divider")
        outer.addWidget(line)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.body = QWidget()
        self.body.setObjectName("SheetBody")
        self.body_lay = QVBoxLayout(self.body)
        self.body_lay.setContentsMargins(24, 18, 24, 18)
        self.body_lay.setSpacing(16)
        self.scroll.setWidget(self.body)
        outer.addWidget(self.scroll, 1)

        self.foot = QFrame()
        self.foot.setObjectName("SheetFoot")
        fl = QHBoxLayout(self.foot)
        fl.setContentsMargins(24, 12, 20, 12)
        fl.setSpacing(10)
        self.readout = QLabel()
        self.readout.setObjectName("Readout")
        self.readout.setTextFormat(Qt.RichText)
        fl.addWidget(self.readout, 1)
        self.b_cancel = QPushButton("Cancel")
        self.b_cancel.setCursor(Qt.PointingHandCursor)
        self.b_cancel.setMinimumHeight(34)
        self.b_cancel.clicked.connect(self.reject)
        self.b_ok = QPushButton("OK")
        self.b_ok.setObjectName("Primary")
        self.b_ok.setCursor(Qt.PointingHandCursor)
        self.b_ok.setMinimumHeight(34)
        self.b_ok.setMinimumWidth(150)
        self.b_ok.setDefault(True)
        self.b_ok.setAutoDefault(True)
        self.b_cancel.setAutoDefault(False)
        fl.addWidget(self.b_cancel)
        fl.addWidget(self.b_ok)
        outer.addWidget(self.foot)
        self._fitted = False

    def set_readout(self, big: str, small: str):
        self.readout.setText(f"<span style='font-family:Cascadia Mono,Consolas,DejaVu Sans Mono,monospace; "
                             f"font-size:17px; font-weight:600; color:{C['text']}'>{big}</span>"
                             f"<span style='color:{C['muted']}; font-size:12px'>&nbsp;&nbsp;{small}</span>")

    def fit_to_screen(self):
        """Open at the natural size, but never larger than the available screen area."""
        scr = (self.parentWidget().screen() if self.parentWidget() else self.screen()).availableGeometry()
        self.body.adjustSize()
        bh = self.body.sizeHint()
        w = max(bh.width() + 2, self.head.sizeHint().width(), self.foot.sizeHint().width())
        h = self.head.sizeHint().height() + 1 + bh.height() + 2 + self.foot.sizeHint().height()
        w = min(w + 4, scr.width() - 48)
        h = min(h, scr.height() - 56)          # leave room for the window title bar
        self.resize(w, h)
        self.setMaximumHeight(scr.height() - 40)
        if self.parentWidget():
            top = self.parentWidget().window()
            c = top.frameGeometry().center()
        else:
            c = scr.center()
        x = min(max(scr.left() + 8, c.x() - w // 2), scr.right() - w - 8)
        y = min(max(scr.top() + 8, c.y() - h // 2 - 16), scr.bottom() - h - 40)
        self.move(x, max(scr.top(), y))

    def showEvent(self, e):
        if not self._fitted:
            self._fitted = True
            self.fit_to_screen()
        super().showEvent(e)


def _field(title: str, widget, note: str = "") -> QWidget:
    """Label above control (+ optional note) – reads faster than a two-column form."""
    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(6)
    v.addWidget(label(title, "FieldLabel"))
    if isinstance(widget, QWidget):
        v.addWidget(widget)
    else:
        v.addLayout(widget)
    if note:
        n = label(note, "Small", wrap=True)
        v.addWidget(n)
    v.addStretch(1)
    return w


# =============================================================== normal video
class FilmTimeline(QWidget):
    """Thumbnail strip with a ruler underneath that marks every frame that will be taken."""

    THUMB_H = 62

    def __init__(self, duration: float, parent=None):
        super().__init__(parent)
        self.duration = max(0.001, duration)
        self.thumbs: list[QPixmap | None] = []
        self.every = 1.0
        self.maxn = 300
        self.setMinimumHeight(self.THUMB_H + 44)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def sizeHint(self):
        return QSize(620, self.THUMB_H + 44)

    def n_slots(self) -> int:
        return max(3, int((self.width()) / (self.THUMB_H * 16 / 9)))

    def set_sampling(self, every: float, maxn: int):
        self.every, self.maxn = every, maxn
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        W = self.width()
        th = self.THUMB_H
        # --- strip
        strip = QRectF(0, 0, W, th)
        path = QPainterPath()
        path.addRoundedRect(strip, 6, 6)
        p.setClipPath(path)
        p.fillRect(strip, QColor(C["canvas"]))
        n = max(1, len(self.thumbs)) if self.thumbs else self.n_slots()
        sw = W / n
        for i in range(n):
            r = QRectF(i * sw, 0, sw, th)
            pm = self.thumbs[i] if i < len(self.thumbs) else None
            if pm is not None and not pm.isNull():
                s = pm.size().scaled(int(r.width()) + 1, int(r.height()) + 1, Qt.KeepAspectRatioByExpanding)
                sx = (s.width() - r.width()) / 2
                sy = (s.height() - r.height()) / 2
                p.drawPixmap(r, pm.scaled(s, Qt.IgnoreAspectRatio, Qt.SmoothTransformation),
                             QRectF(sx, sy, r.width(), r.height()))
            if i:
                p.fillRect(QRectF(i * sw - 1, 0, 2, th), QColor(C["canvas"]))
        p.setClipping(False)
        # --- ruler
        y0 = th + 8
        p.setPen(QPen(QColor(C["border2"]), 1))
        p.drawLine(QPointF(0, y0 + 10), QPointF(W, y0 + 10))
        taken = int(self.duration / self.every) + 1 if self.every > 0 else 1
        used = min(taken, self.maxn)
        px_per_s = W / self.duration
        step_px = self.every * px_per_s
        acc = QColor(C["accent_hover"])
        dim = QColor(C["surface3"])
        if step_px >= 3:
            for i in range(taken):
                x = min(W - 1, i * step_px)
                p.setPen(QPen(acc if i < used else dim, 2 if step_px > 8 else 1))
                p.drawLine(QPointF(x, y0 + 3), QPointF(x, y0 + 17))
        else:  # too dense to draw one by one: a solid band
            end = min(W, (used - 1) * step_px if used < taken else W)
            p.fillRect(QRectF(0, y0 + 5, end, 10), acc)
            if end < W:
                p.fillRect(QRectF(end, y0 + 5, W - end, 10), dim)
        if used < taken:  # where 'maximum frames' stops the extraction
            x = (used - 1) * step_px
            p.setPen(QPen(QColor(AMBER), 1, Qt.DashLine))
            p.drawLine(QPointF(x, 0), QPointF(x, y0 + 20))
        # time labels
        p.setFont(_mono(10))
        p.setPen(QColor(C["muted"]))
        for i in range(5):
            t = self.duration * i / 4
            x = W * i / 4
            txt = _timecode(t)
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(txt)
            tx = 0 if i == 0 else W - tw if i == 4 else x - tw / 2
            p.drawText(QPointF(tx, y0 + 33), txt)
        p.end()


class ExtractFramesDialog(SheetDialog):
    """Normal video → frames. Public API used by the Images page: .every .maxn .skip_similar"""

    def __init__(self, video_path: str, fps: float, frames: int, parent=None):
        super().__init__("Extract frames from video", parent)
        self.path = video_path
        self.fps = fps or 30
        self.frames = frames
        self.dur = frames / self.fps if self.fps else 0

        self.spec = SpecStrip([("File", Path(video_path).name), ("Length", _timecode(self.dur)),
                               ("Frame rate", f"{self.fps:.2f} fps".replace(".00", "")),
                               ("Frames", f"{frames:,}"), ("Resolution", "–")])
        self.spec._vals["File"].setMaximumWidth(260)
        self.spec._vals["File"].setToolTip(video_path)
        self.head_lay.addWidget(self.spec)

        self.film = FilmTimeline(self.dur)
        self.body_lay.addWidget(self.film)

        # --- sampling
        self.every = QDoubleSpinBox()
        self.every.setRange(0.05, 3600)
        self.every.setDecimals(2)
        self.every.setSingleStep(0.25)
        self.every.setSuffix(" s")
        self.every.setFixedWidth(96)
        self.every_seg = Segmented([("¼ s", 0.25), ("½ s", 0.5), ("1 s", 1.0), ("2 s", 2.0), ("5 s", 5.0)])
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(self.every_seg)
        row.addWidget(label("or", "Small"))
        row.addWidget(self.every)
        row.addStretch(1)
        self.every_note = label("", "Small")
        f_every = _field("Take one frame every", row)
        f_every.layout().addWidget(self.every_note)

        self.maxn = QSpinBox()
        self.maxn.setRange(1, 100000)
        self.maxn.setValue(300)
        self.maxn.setFixedWidth(110)
        f_max = _field("Stop after", self._suffix(self.maxn, "frames"))

        self.skip_similar = QCheckBox("Skip near-duplicate frames")
        self.skip_similar.setChecked(True)
        skip_box = QVBoxLayout()
        skip_box.setSpacing(3)
        skip_box.addWidget(self.skip_similar)
        skip_box.addWidget(label("Useful when the camera stands still – the same view is not saved twice.",
                                 "Small", wrap=True))

        grid = QGridLayout()
        grid.setHorizontalSpacing(28)
        grid.setVerticalSpacing(16)
        grid.addWidget(f_every, 0, 0, 1, 2)
        grid.addWidget(f_max, 1, 0)
        sw = QWidget()
        sw.setLayout(skip_box)
        skip_box.setContentsMargins(0, 20, 0, 0)
        grid.addWidget(sw, 1, 1)
        grid.setColumnStretch(1, 1)
        self.body_lay.addLayout(grid)
        self.body_lay.addStretch(1)

        self.every.valueChanged.connect(self._changed)
        self.maxn.valueChanged.connect(self._changed)
        self.every_seg.changed.connect(lambda v: self.every.setValue(v))
        self.every.setValue(1.0 if self.dur > 20 else 0.5)
        self._changed()
        self.b_ok.clicked.connect(self.accept)
        self.setMinimumWidth(560)

        self._cap = None
        self._thumb_i = 0
        QTimer.singleShot(30, self._load_next_thumb)

    @staticmethod
    def _suffix(w, text):
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(w)
        row.addWidget(label(text, "Muted"))
        row.addStretch(1)
        return row

    def count(self) -> int:
        if not self.dur:
            return self.maxn.value()
        return min(self.maxn.value(), int(self.dur / self.every.value()) + 1)

    def _changed(self):
        e = self.every.value()
        self.every_seg.setCurrentData(round(e, 2))
        step = max(1, int(round(e * self.fps)))
        self.every_note.setText(f"= every {step}{'st' if step == 1 else 'th'} video frame")
        n = self.count()
        self.film.set_sampling(e, self.maxn.value())
        taken = int(self.dur / e) + 1 if self.dur else n
        small = "images will be added"
        if taken > self.maxn.value():
            small += f"  ·  stops at {_timecode((n - 1) * e)} of {_timecode(self.dur)}"
        self.set_readout(f"≈ {n:,}", small)
        self.b_ok.setText(f"Extract {n:,} frames")

    # thumbnails load one by one after the dialog is visible – opening never waits for the video decoder
    def _load_next_thumb(self):
        if not self.isVisible() and self._thumb_i > 0:
            return
        try:
            import cv2

            if self._cap is None:
                self._cap = cv2.VideoCapture(self.path)
                w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                if w and h:
                    self.spec.set("Resolution", f"{w}×{h}")
                self._slots = self.film.n_slots()
                self.film.thumbs = [None] * self._slots
            i = self._thumb_i
            if i >= self._slots or self.frames <= 0:
                self._cap.release()
                return
            pos = int((i + 0.5) / self._slots * self.frames)
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ok, fr = self._cap.read()
            if ok:
                h = self.film.THUMB_H * 2
                fr = cv2.resize(fr, (int(fr.shape[1] * h / fr.shape[0]), h), interpolation=cv2.INTER_AREA)
                self.film.thumbs[i] = _np_to_pixmap(fr)
                self.film.update()
            self._thumb_i += 1
            QTimer.singleShot(0, self._load_next_thumb)
        except Exception:
            pass

    def done(self, r):
        try:
            if self._cap is not None:
                self._cap.release()
        except Exception:
            pass
        self._thumb_i = 10 ** 6
        super().done(r)


# =============================================================== 360°
class PanoMap(QWidget):
    """The whole 360° frame, with the area each view sees drawn on top. Click an area to toggle that view."""
    toggled = Signal(str)
    hovered = Signal(str)
    yaw_dragged = Signal(int)

    MW, MH = 360, 180   # mask resolution (1 px = 1°)

    def __init__(self, frame, parent=None):
        super().__init__(parent)
        import cv2

        small = cv2.resize(frame, (1024, 512), interpolation=cv2.INTER_AREA)
        self.pm = _np_to_pixmap(small)
        self.masks: dict[str, object] = {}
        self.outlines: dict[str, list] = {}
        self.centers: dict[str, tuple[float, float]] = {}
        self.selected: set[str] = set()
        self.hover = ""
        self.yaw = 0.0
        self.names: dict[str, str] = {}
        self.setMouseTracking(True)
        self.setMinimumSize(420, 210)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        return w // 2

    def sizeHint(self):
        return QSize(560, 280)

    def set_views(self, presets, yaw):
        """presets: [(key, label, yaw, pitch, fov)]. Footprints are computed from the real projection."""
        import cv2
        import numpy as np

        from .ai.pano import perspective_maps

        self.yaw = yaw
        for k, lbl, y, pt, fov in presets:
            self.names[k] = lbl
            mx, my = perspective_maps(self.MW, self.MH, y + yaw, pt, fov, 48, 27)
            m = np.zeros((self.MH, self.MW), np.uint8)
            xi = np.clip(mx.astype(int), 0, self.MW - 1)
            yi = np.clip(my.astype(int), 0, self.MH - 1)
            m[yi, xi] = 255
            m = cv2.dilate(m, np.ones((9, 9), np.uint8))
            m = cv2.erode(m, np.ones((5, 5), np.uint8))
            self.masks[k] = m
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            self.outlines[k] = [c.reshape(-1, 2) for c in cs if len(c) > 2]
            cx, cy = mx[13, 24], my[13, 24]
            self.centers[k] = (float(cx) / self.MW, float(cy) / self.MH)
        self.update()

    def _img_rect(self) -> QRectF:
        w = self.width()
        h = min(self.height(), w / 2)
        w = h * 2
        return QRectF((self.width() - w) / 2, 0, w, h)

    def _key_at(self, pos) -> str:
        r = self._img_rect()
        if not r.contains(pos):
            return ""
        for k, (cx, cy) in self.centers.items():   # the number badges win
            bx = r.x() + cx * r.width()
            by = r.y() + min(max(cy, 0.05), 0.95) * r.height()
            if abs(pos.x() - bx) <= 11 and abs(pos.y() - by) <= 11:
                return k
        x = int((pos.x() - r.x()) / r.width() * self.MW)
        y = int((pos.y() - r.y()) / r.height() * self.MH)
        x, y = min(x, self.MW - 1), min(y, self.MH - 1)
        hits = [(int(m.sum()), k) for k, m in self.masks.items() if m[y, x]]
        return min(hits)[1] if hits else ""     # smallest area wins where views overlap

    def _front_x(self) -> float:
        r = self._img_rect()
        return r.x() + ((self.yaw + 180) % 360) / 360 * r.width()

    def _yaw_at(self, x) -> int:
        r = self._img_rect()
        v = (x - r.x()) / r.width() * 360 - 180
        v = int(round(v / 5) * 5)
        return max(-180, min(180, v))

    def mouseMoveEvent(self, e):
        if getattr(self, "_drag", False):
            self.yaw_dragged.emit(self._yaw_at(e.position().x()))
            return
        if abs(e.position().x() - self._front_x()) < 6:
            self.setCursor(Qt.SizeHorCursor)
            self.setToolTip("Drag to set the direction of travel")
            if self.hover:
                self.hover = ""
                self.hovered.emit("")
                self.update()
            return
        k = self._key_at(e.position())
        if k != self.hover or self.cursor().shape() == Qt.SizeHorCursor:
            self.hover = k
            self.setCursor(Qt.PointingHandCursor if k else Qt.ArrowCursor)
            self.setToolTip(self.names.get(k, ""))
            self.hovered.emit(k)
            self.update()

    def leaveEvent(self, _):
        if self.hover:
            self.hover = ""
            self.hovered.emit("")
            self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            if abs(e.position().x() - self._front_x()) < 6:
                self._drag = True
                return
            k = self._key_at(e.position())
            if k:
                self.toggled.emit(k)

    def mouseReleaseEvent(self, e):
        self._drag = False

    def set_hover(self, k):
        if k != self.hover:
            self.hover = k
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self._img_rect()
        clip = QPainterPath()
        clip.addRoundedRect(r, 6, 6)
        p.setClipPath(clip)
        p.drawPixmap(r, self.pm, QRectF(self.pm.rect()))
        p.fillRect(r, QColor(5, 7, 11, 120))          # dim the frame so the view areas read clearly
        sx, sy = r.width() / self.MW, r.height() / self.MH

        # 30° grid, horizon stronger
        for i in range(1, 12):
            x = r.x() + i * 30 * sx
            p.setPen(QPen(QColor(255, 255, 255, 18), 1))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        for j in range(1, 6):
            y = r.y() + j * 30 * sy
            p.setPen(QPen(QColor(255, 255, 255, 40 if j == 3 else 18), 1))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))

        order = [k for k in self.masks if k not in self.selected] + [k for k in self.masks if k in self.selected]
        for k in order:
            sel = k in self.selected
            hov = k == self.hover
            col = QColor(C["accent_hover"]) if sel else QColor(255, 255, 255)
            for c in self.outlines.get(k, []):
                path = QPainterPath()
                path.moveTo(r.x() + c[0][0] * sx, r.y() + c[0][1] * sy)
                for x, y in c[1:]:
                    path.lineTo(r.x() + x * sx, r.y() + y * sy)
                path.closeSubpath()
                if sel or hov:
                    fill = QColor(col)
                    fill.setAlpha(70 if sel and hov else 46 if sel else 26)
                    p.fillPath(path, fill)
                pen_c = QColor(col)
                pen_c.setAlpha(255 if sel else 170 if hov else 70)
                pen = QPen(pen_c, 1.6 if sel or hov else 1, Qt.SolidLine if sel or hov else Qt.DashLine)
                p.setPen(pen)
                p.drawPath(path)
        # view numbers at the centre of each area
        p.setFont(_mono(10, True))
        for i, k in enumerate(self.masks):
            cx, cy = self.centers[k]
            cx = r.x() + cx * r.width()
            cy = r.y() + min(max(cy, 0.05), 0.95) * r.height()
            sel = k in self.selected
            badge = QRectF(cx - 9, cy - 9, 18, 18)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(C["accent"]) if sel else QColor(20, 24, 32, 200))
            p.drawRoundedRect(badge, 4, 4)
            p.setPen(QColor("#FFFFFF") if sel else QColor(C["text2"]))
            p.drawText(badge, Qt.AlignCenter, str(i + 1))

        # direction of travel
        fx = r.x() + ((self.yaw + 180) % 360) / 360 * r.width()
        p.setPen(QPen(QColor(AMBER), 1.4))
        p.drawLine(QPointF(fx, r.top()), QPointF(fx, r.bottom()))
        p.setFont(_mono(10, True))
        txt = "FRONT"
        tw = p.fontMetrics().horizontalAdvance(txt) + 10
        tag = QRectF(min(max(fx - tw / 2, r.left() + 2), r.right() - tw - 2), r.top() + 6, tw, 16)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(AMBER))
        p.drawRoundedRect(tag, 3, 3)
        p.setPen(QColor("#1A1305"))
        p.drawText(tag, Qt.AlignCenter, txt)
        p.setClipping(False)
        p.setPen(QPen(QColor(C["border2"]), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
        p.end()


class ViewTile(QWidget):
    """Preview of one virtual camera. Click to include / exclude it."""
    clicked = Signal(str)
    hovered = Signal(str)

    PW, PH = 148, 83

    def __init__(self, key: str, num: int, title: str, parent=None):
        super().__init__(parent)
        self.key, self.num, self.title = key, num, title
        self.pm: QPixmap | None = None
        self.checked = False
        self.hot = False
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(self.PW + 8, self.PH + 30)
        self.setToolTip(title)

    def setChecked(self, v: bool):
        self.checked = v
        self.update()

    def isChecked(self):
        return self.checked

    def set_hot(self, v):
        if v != self.hot:
            self.hot = v
            self.update()

    def enterEvent(self, _):
        self.hot = True
        self.hovered.emit(self.key)
        self.update()

    def leaveEvent(self, _):
        self.hot = False
        self.hovered.emit("")
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.clicked.emit(self.key)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        img = QRectF(4, 4, self.PW, self.PH)
        if self.checked:
            p.setPen(QPen(QColor(C["accent"]), 2))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(img.adjusted(-2, -2, 2, 2), 7, 7)
        elif self.hot:
            p.setPen(QPen(QColor(C["border2"]), 1.5))
            p.drawRoundedRect(img.adjusted(-2, -2, 2, 2), 7, 7)
        clip = QPainterPath()
        clip.addRoundedRect(img, 5, 5)
        p.save()
        p.setClipPath(clip)
        p.fillRect(img, QColor(C["canvas"]))
        if self.pm is not None:
            p.drawPixmap(img, self.pm, QRectF(self.pm.rect()))
        if not self.checked:
            p.fillRect(img, QColor(11, 14, 20, 110 if self.hot else 150))
        p.restore()
        # number chip
        chip = QRectF(9, 9, 18, 18)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(C["accent"]) if self.checked else QColor(11, 14, 20, 210))
        p.drawRoundedRect(chip, 4, 4)
        p.setFont(_mono(10, True))
        p.setPen(QColor("#FFFFFF") if self.checked else QColor(C["text2"]))
        p.drawText(chip, Qt.AlignCenter, str(self.num))
        # title
        f = QFont(self.font())
        f.setPixelSize(12)
        f.setWeight(QFont.DemiBold if self.checked else QFont.Normal)
        p.setFont(f)
        p.setPen(QColor(C["text"]) if self.checked else QColor(C["muted"]))
        t = p.fontMetrics().elidedText(self.title, Qt.ElideRight, self.PW)
        p.drawText(QRectF(4, self.PH + 9, self.PW, 18), Qt.AlignLeft | Qt.AlignVCenter, t)
        p.end()


SHORT_TITLES = {
    "front": "Front", "track": "Track ahead", "down": "Straight down", "left": "Left side",
    "right": "Right side", "back": "Back", "ohe": "Up · OHE wires", "left_up": "Left-up · masts",
    "right_up": "Right-up · masts",
}


class Pano360Dialog(SheetDialog):
    """Split 360° (equirectangular) videos / photos into normal camera views for labelling.

    Public API used by the Images page: views(), .out_size.currentData(), .yaw.value(), .every, .maxn, .skip
    """

    def __init__(self, first_frame, is_video: bool, fps: float = 30, frames: int = 0, n_files: int = 1,
                 parent=None, source_name: str = ""):
        super().__init__("Import 360° camera views", parent)
        from .ai.pano import DEFAULT_VIEWS, VIEW_PRESETS, PanoViews

        self._PanoViews = PanoViews
        self._presets = VIEW_PRESETS
        self.frame = first_frame
        self.is_video = is_video
        self.fps = fps or 30
        self.frames = frames
        self.n_files = n_files
        self.dur = frames / self.fps if is_video and self.fps else 0

        h, w = first_frame.shape[:2] if first_frame is not None else (0, 0)
        items = []
        if source_name:
            items.append(("File" if is_video else "First photo", source_name))
        if is_video:
            items += [("Length", _timecode(self.dur)), ("Frame rate", f"{self.fps:.2f} fps".replace(".00", "")),
                      ("Frames", f"{frames:,}")]
        else:
            items.append(("Photos", str(n_files)))
        items.append(("Panorama", f"{w}×{h}"))
        self.spec = SpecStrip(items)
        if source_name:
            k = items[0][0]
            self.spec._vals[k].setMaximumWidth(240)
        self.head_lay.addWidget(self.spec)

        cols = QHBoxLayout()
        cols.setSpacing(26)
        self.body_lay.addLayout(cols, 1)

        # ---- left: panorama map + direction of travel
        left = QVBoxLayout()
        left.setSpacing(8)
        cols.addLayout(left, 11)
        left.addWidget(label("Where each view looks", "FieldLabel"))
        self.map = PanoMap(first_frame)
        left.addWidget(self.map)
        left.addWidget(label("Click an outlined area to include that view. Drag the amber line if the camera's front "
                             "is not the direction of travel.", "Small", wrap=True))

        self.yaw = QSlider(Qt.Horizontal)
        self.yaw.setRange(-180, 180)
        self.yaw.setSingleStep(5)
        self.yaw.setPageStep(15)
        self.yaw.setValue(0)
        self.yaw.setToolTip("Rotate if the camera's front is not the direction of travel")
        self.yaw_val = label("0°", "SpecVal")
        self.yaw_val.setFixedWidth(44)
        self.yaw_val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        b_reset = QPushButton("Reset")
        b_reset.setObjectName("Link")
        b_reset.setCursor(Qt.PointingHandCursor)
        b_reset.clicked.connect(lambda: self.yaw.setValue(0))
        yrow = QHBoxLayout()
        yrow.setContentsMargins(0, 4, 0, 0)
        yrow.setSpacing(10)
        yrow.addWidget(label("Front direction", "FieldLabel"))
        yrow.addWidget(self.yaw, 1)
        yrow.addWidget(self.yaw_val)
        yrow.addWidget(b_reset)
        left.addLayout(yrow)
        self.map.yaw_dragged.connect(self.yaw.setValue)

        # ---- right: views
        right = QVBoxLayout()
        right.setSpacing(10)
        cols.addLayout(right, 10)
        vh = QHBoxLayout()
        vh.setSpacing(4)
        self.views_title = label("Views", "FieldLabel")
        vh.addWidget(self.views_title)
        vh.addStretch(1)
        for t, fn in (("Railway set", lambda: self._set_views(DEFAULT_VIEWS)),
                      ("All", lambda: self._set_views([k for k, *_ in VIEW_PRESETS])),
                      ("None", lambda: self._set_views([]))):
            b = QPushButton(t)
            b.setObjectName("Link")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(fn)
            vh.addWidget(b)
        right.addLayout(vh)
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        self.tiles: dict[str, ViewTile] = {}
        for i, (k, lbl, *_r) in enumerate(VIEW_PRESETS):
            t = ViewTile(k, i + 1, SHORT_TITLES.get(k, lbl))
            t.setToolTip(lbl)
            t.clicked.connect(self._toggle)
            t.hovered.connect(self.map.set_hover)
            grid.addWidget(t, i // 3, i % 3)
            self.tiles[k] = t
        right.addLayout(grid)
        self.map.toggled.connect(self._toggle)
        self.map.hovered.connect(self._hover_tile)

        # ---- output settings (row under both columns)
        line = QFrame()
        line.setObjectName("Divider")
        self.body_lay.addWidget(line)
        out = QHBoxLayout()
        out.setSpacing(10)

        def tag(t):
            lb = label(t, "FieldLabel")
            return lb

        self.out_size = Segmented([("1280×720", (1280, 720)), ("1920×1080", (1920, 1080)), ("1024×1024", (1024, 1024))])
        self.out_size.setCurrentData((1920, 1080))
        self.out_size.setToolTip("Size of each saved view image – 1920×1080 recommended")
        out.addWidget(tag("Image size"))
        out.addWidget(self.out_size)

        self.every = QDoubleSpinBox()
        self.every.setRange(0.1, 3600)
        self.every.setValue(1.0)
        self.every.setSingleStep(0.5)
        self.every.setSuffix(" s")
        self.every.setFixedWidth(92)
        self.maxn = QSpinBox()
        self.maxn.setRange(1, 100000)
        self.maxn.setValue(200)
        self.maxn.setFixedWidth(96)
        self.skip = QCheckBox("Skip near-duplicates")
        self.skip.setToolTip("When the trolley stands still the same frame is not saved again")
        self.skip.setChecked(True)
        if is_video:
            out.addSpacing(22)
            out.addWidget(tag("One frame every"))
            out.addWidget(self.every)
            out.addSpacing(22)
            out.addWidget(tag("Stop after"))
            out.addWidget(self.maxn)
            out.addWidget(label("frames", "Muted"))
            out.addSpacing(22)
            out.addWidget(self.skip)
        out.addStretch(1)
        self.body_lay.addLayout(out)

        # ---- behaviour
        self._yaw_timer = QTimer(self)
        self._yaw_timer.setSingleShot(True)
        self._yaw_timer.setInterval(70)
        self._yaw_timer.timeout.connect(self._update_previews)
        self.yaw.valueChanged.connect(self._yaw_moved)
        for wdg in (self.every, self.maxn):
            wdg.valueChanged.connect(self._update_summary)
        self.out_size.changed.connect(self._update_summary)
        self.b_ok.clicked.connect(self._ok)
        self._set_views(DEFAULT_VIEWS)
        self._small = None
        self._update_previews()

    # -- views
    def _set_views(self, keys):
        for k, t in self.tiles.items():
            t.setChecked(k in keys)
        self._sync()

    def _toggle(self, k):
        t = self.tiles[k]
        t.setChecked(not t.isChecked())
        self._sync()

    def _hover_tile(self, k):
        for kk, t in self.tiles.items():
            t.set_hot(kk == k)

    def _sync(self):
        self.map.selected = set(self.views())
        self.map.update()
        n = len(self.views())
        self.views_title.setText(f"Views  <span style='color:{C['muted']}; font-weight:400'>{n} of "
                                 f"{len(self.tiles)} selected</span>")
        self._update_summary()

    def views(self) -> list[str]:
        return [k for k, t in self.tiles.items() if t.isChecked()]

    # -- yaw / previews
    def _yaw_moved(self, v):
        self.yaw_val.setText(f"{v:+d}°" if v else "0°")
        self.map.yaw = v
        self.map.update()
        self._yaw_timer.start()

    def _update_previews(self):
        import cv2

        if self.frame is None:
            return
        if self._small is None:
            self._small = cv2.resize(self.frame, (1920, 960)) if self.frame.shape[1] > 1920 else self.frame
        yaw = self.yaw.value()
        pv = self._PanoViews(list(self.tiles), ViewTile.PW * 2, ViewTile.PH * 2, yaw)
        for k, img in zip(pv.views, pv.render(self._small)):
            self.tiles[k].pm = _np_to_pixmap(img)
            self.tiles[k].update()
        self.map.set_views(self._presets, yaw)

    # -- summary
    def frame_count(self) -> int:
        if not self.is_video:
            return self.n_files
        if not self.dur:
            return self.maxn.value()
        return min(self.maxn.value(), int(self.dur / self.every.value()) + 1)

    def _update_summary(self, *_):
        nv = len(self.views())
        nf = self.frame_count()
        total = nv * nf
        unit = "frames" if self.is_video else "photos"
        wh = self.out_size.currentData() or (1920, 1080)
        self.set_readout(f"≈ {total:,}" if self.is_video else f"{total:,}",
                         f"images  ·  {nv} view{'s' if nv != 1 else ''} × {nf:,} {unit}  ·  {wh[0]}×{wh[1]} JPG")
        self.b_ok.setText(f"Import {total:,} images" if total else "Import")
        self.b_ok.setEnabled(nv > 0)

    def _ok(self):
        if not self.views():
            QMessageBox.warning(self, "Views", "Select at least one view.")
            return
        self.accept()
