"""Reusable UI building blocks."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import (QEasingCurve, QObject, QPropertyAnimation, QRect, QRunnable, QSize, Qt,
                            QThreadPool, QTimer, Signal)
from PySide6.QtGui import QColor, QImage, QImageReader, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QColorDialog, QDialog, QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel,
                               QProgressBar, QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget)

from .theme import C, icon


# ----------------------------------------------------------------- layout utils
def vbox(*widgets, spacing=8, margins=(0, 0, 0, 0)) -> QVBoxLayout:
    lay = QVBoxLayout()
    lay.setSpacing(spacing)
    lay.setContentsMargins(*margins)
    for w in widgets:
        _add(lay, w)
    return lay


def hbox(*widgets, spacing=8, margins=(0, 0, 0, 0)) -> QHBoxLayout:
    lay = QHBoxLayout()
    lay.setSpacing(spacing)
    lay.setContentsMargins(*margins)
    for w in widgets:
        _add(lay, w)
    return lay


def _add(lay, w):
    if w is None:
        lay.addStretch(1)
    elif isinstance(w, int):
        lay.addSpacing(w)
    elif isinstance(w, (QHBoxLayout, QVBoxLayout)):
        lay.addLayout(w)
    else:
        lay.addWidget(w)


def label(text="", obj="", wrap=False, sel=False) -> QLabel:
    lb = QLabel(text)
    if obj:
        lb.setObjectName(obj)
    lb.setWordWrap(wrap)
    if sel:
        lb.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return lb


def divider(vertical=False) -> QFrame:
    f = QFrame()
    f.setObjectName("VDivider" if vertical else "Divider")
    return f


def button(text="", icon_name=None, obj="", tip="", checkable=False, icon_color=None) -> QPushButton:
    b = QPushButton(text)
    if obj:
        b.setObjectName(obj)
    if icon_name:
        col = icon_color or ("#FFFFFF" if obj in ("Primary", "Success") else C["text2"])
        if obj == "Danger":
            col = "#FCA5A5"
        b.setIcon(icon(icon_name, col))
        b.setIconSize(QSize(16, 16))
    if tip:
        b.setToolTip(tip)
    b.setCheckable(checkable)
    b.setCursor(Qt.PointingHandCursor)
    return b


def tool_button(icon_name, tip="", checkable=False, size=18) -> QToolButton:
    b = QToolButton()
    b.setIcon(icon(icon_name, C["text2"], "#FFFFFF"))
    b.setIconSize(QSize(size, size))
    b.setToolTip(tip)
    b.setCheckable(checkable)
    b.setCursor(Qt.PointingHandCursor)
    b.setAutoRaise(True)
    return b


# ----------------------------------------------------------------------- cards
class Card(QFrame):
    def __init__(self, title: str = "", subtitle: str = "", parent=None, padding=15):
        super().__init__(parent)
        self.setObjectName("Card")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(padding, padding, padding, padding)
        self.lay.setSpacing(10)
        self.header = None
        if title:
            self.header = QHBoxLayout()
            self.header.setSpacing(8)
            tl = QVBoxLayout()
            tl.setSpacing(2)
            self.title_label = label(title, "SectionTitle")
            tl.addWidget(self.title_label)
            if subtitle:
                tl.addWidget(label(subtitle, "Small", wrap=True))
            self.header.addLayout(tl, 1)
            self.lay.addLayout(self.header)

    def add(self, w):
        _add(self.lay, w)
        return w

    def add_header_widget(self, w):
        if self.header is not None:
            self.header.addWidget(w)


class StatCard(QFrame):
    def __init__(self, title: str, value: str = "0", icon_name: str = "information-outline",
                 accent: str = C["accent"], parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(80)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 11, 14, 11)
        lay.setSpacing(14)
        ic = QLabel()
        ic.setFixedSize(42, 42)
        ic.setAlignment(Qt.AlignCenter)
        qc = QColor(accent)
        ic.setStyleSheet(f"background: rgba({qc.red()},{qc.green()},{qc.blue()},38); border-radius: 11px;")
        ic.setPixmap(icon(icon_name, accent).pixmap(22, 22))
        lay.addWidget(ic, 0, Qt.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(0)
        self.value_label = label(value, "StatValue")
        self.title_label = label(title, "StatLabel")
        self.sub_label = label("", "Small")
        from PySide6.QtWidgets import QSizePolicy as _SP

        for lb in (self.title_label, self.sub_label):
            lb.setSizePolicy(_SP.Ignored, _SP.Preferred)
        self.setMinimumWidth(120)
        col.addWidget(self.title_label)
        col.addWidget(self.value_label)
        col.addWidget(self.sub_label)
        lay.addLayout(col, 1)

    def set_value(self, value, sub: str = ""):
        self.value_label.setText(str(value))
        self.sub_label.setText(sub)
        self.sub_label.setVisible(bool(sub))


class PageHeader(QWidget):
    def __init__(self, title: str, subtitle: str = "", parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        col = QVBoxLayout()
        col.setSpacing(3)
        self.title = label(title, "PageTitle")
        self.subtitle = label(subtitle, "PageSubtitle", wrap=True)
        col.addWidget(self.title)
        col.addWidget(self.subtitle)
        self.subtitle.setVisible(bool(subtitle))
        lay.addLayout(col, 1)
        self.actions = QHBoxLayout()
        self.actions.setSpacing(8)
        lay.addLayout(self.actions)

    def add_action(self, w):
        self.actions.addWidget(w)
        return w


class Badge(QLabel):
    def __init__(self, text="", color=C["accent"], parent=None):
        super().__init__(text, parent)
        self.setObjectName("Badge")
        self.set_color(color)

    def set_color(self, color):
        qc = QColor(color)
        self.setStyleSheet(
            f"QLabel#Badge {{ background: rgba({qc.red()},{qc.green()},{qc.blue()},40); color: {color};"
            f" border: 1px solid rgba({qc.red()},{qc.green()},{qc.blue()},90); }}")


class ColorButton(QPushButton):
    colorChanged = Signal(str)

    def __init__(self, color="#6366F1", parent=None):
        super().__init__(parent)
        self.setFixedSize(34, 30)
        self.setCursor(Qt.PointingHandCursor)
        self._color = color
        self._apply()
        self.clicked.connect(self._pick)

    def color(self):
        return self._color

    def set_color(self, c):
        self._color = c
        self._apply()

    def _apply(self):
        self.setStyleSheet(f"QPushButton {{ background: {self._color}; border: 2px solid {C['border2']}; border-radius: 8px; }}"
                           f"QPushButton:hover {{ border-color: white; }}")

    def _pick(self):
        c = QColorDialog.getColor(QColor(self._color), self, "Choose class colour")
        if c.isValid():
            self.set_color(c.name())
            self.colorChanged.emit(c.name())


class ColorDot(QLabel):
    def __init__(self, color, size=10, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.setStyleSheet(f"background: {color}; border-radius: {size // 2}px;")


class EmptyState(QWidget):
    def __init__(self, icon_name: str, title: str, text: str = "", parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter)
        lay.setSpacing(8)
        ic = QLabel()
        ic.setAlignment(Qt.AlignCenter)
        ic.setPixmap(icon(icon_name, C["border2"]).pixmap(64, 64))
        lay.addWidget(ic)
        t = label(title, "SectionTitle")
        t.setAlignment(Qt.AlignCenter)
        lay.addWidget(t)
        if text:
            s = label(text, "Muted", wrap=True)
            s.setAlignment(Qt.AlignCenter)
            s.setMaximumWidth(420)
            lay.addWidget(s, 0, Qt.AlignHCenter)
        self.button_row = QHBoxLayout()
        self.button_row.setAlignment(Qt.AlignCenter)
        lay.addLayout(self.button_row)


# ----------------------------------------------------------------------- toast
class Toast(QFrame):
    """Transient notification in the bottom-right corner of the main window."""
    _active: list = []

    COLORS = {"info": C["accent"], "success": C["success"], "warning": C["warning"], "error": C["danger"]}
    ICONS = {"info": "information-outline", "success": "check-circle-outline", "warning": "alert-circle-outline",
             "error": "alert-circle-outline"}

    def __init__(self, parent: QWidget, text: str, kind: str = "info", ms: int = 3200):
        super().__init__(parent)
        col = self.COLORS.get(kind, C["accent"])
        self.setStyleSheet(f"QFrame {{ background: {C['surface2']}; border: 1px solid {C['border2']};"
                           f" border-left: 4px solid {col}; border-radius: 10px; }}"
                           f"QLabel {{ background: transparent; border: none; }}")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 10, 16, 10)
        lay.setSpacing(10)
        ic = QLabel()
        ic.setPixmap(icon(self.ICONS.get(kind, "information-outline"), col).pixmap(20, 20))
        lay.addWidget(ic)
        t = QLabel(text)
        t.setWordWrap(True)
        t.setMaximumWidth(380)
        lay.addWidget(t)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Click to dismiss")
        self.adjustSize()
        self._eff = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self._eff)
        self._eff.setOpacity(0.0)
        self.anim = QPropertyAnimation(self._eff, b"opacity", self)
        self.anim.setDuration(220)
        self.anim.setStartValue(0.0)
        self.anim.setEndValue(1.0)
        self.anim.setEasingCurve(QEasingCurve.OutCubic)
        Toast._active.append(self)
        mine = [t for t in Toast._active if t.parent() is parent and not getattr(t, "_closing", False)]
        for old in mine[:-2]:          # keep at most 2 notifications on screen
            old._fade_out()
        self._reposition_all(parent)
        self.show()
        self.raise_()
        self.anim.start()
        QTimer.singleShot(ms, self._fade_out)

    def mousePressEvent(self, e):
        self._fade_out()

    @classmethod
    def _reposition_all(cls, parent):
        y = parent.height() - 84
        for t in reversed([t for t in cls._active if t.parent() is parent]):
            t.adjustSize()
            y -= t.height()
            t.move(parent.width() - t.width() - 24, y)
            y -= 10

    def _fade_out(self):
        if getattr(self, "_closing", False):
            return
        self._closing = True
        self.anim.stop()
        self.anim.setStartValue(self._eff.opacity())
        self.anim.setEndValue(0.0)
        self.anim.finished.connect(self._close)
        self.anim.start()

    def _close(self):
        if self in Toast._active:
            Toast._active.remove(self)
        p = self.parent()
        self.deleteLater()
        if p is not None:
            Toast._reposition_all(p)


_toast_host: QWidget | None = None


def set_toast_host(w: QWidget):
    global _toast_host
    _toast_host = w


def toast(text: str, kind: str = "info", ms: int = 3200):
    if _toast_host is not None:
        Toast(_toast_host, text, kind, ms)


# ------------------------------------------------------------- busy dialog
class ProgressDialog(QDialog):
    cancelled = Signal()

    def __init__(self, title: str, parent=None, cancellable=True):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(460)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 22, 24, 20)
        lay.setSpacing(12)
        self.title = label(title, "SectionTitle")
        lay.addWidget(self.title)
        self.msg = label("Starting…", "Muted", wrap=True)
        lay.addWidget(self.msg)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        lay.addWidget(self.bar)
        row = QHBoxLayout()
        self.count = label("", "Small")
        row.addWidget(self.count, 1)
        self.cancel_btn = button("Cancel", "close")
        self.cancel_btn.clicked.connect(self._cancel)
        self.cancel_btn.setVisible(cancellable)
        row.addWidget(self.cancel_btn)
        lay.addLayout(row)
        self._cancelled = False

    def update_progress(self, i: int, n: int, msg: str = ""):
        if n > 0:
            self.bar.setRange(0, n)
            self.bar.setValue(i)
            self.count.setText(f"{i} / {n}")
        else:
            self.bar.setRange(0, 0)
        if msg:
            self.msg.setText(msg)

    def _cancel(self):
        self._cancelled = True
        self.cancel_btn.setEnabled(False)
        self.msg.setText("Cancelling…")
        self.cancelled.emit()

    def was_cancelled(self):
        return self._cancelled

    def reject(self):  # Esc
        self._cancel()


# ------------------------------------------------------------- thumbnails
class _ThumbSignals(QObject):
    ready = Signal(str, QImage)


class _ThumbJob(QRunnable):
    def __init__(self, key: str, src: Path, cache: Path, size: int, signals: _ThumbSignals):
        super().__init__()
        self.key, self.src, self.cache, self.size, self.signals = key, src, cache, size, signals

    def run(self):
        img = QImage()
        try:
            if self.cache.exists() and self.cache.stat().st_mtime >= self.src.stat().st_mtime:
                img = QImage(str(self.cache))
            if img.isNull():
                r = QImageReader(str(self.src))
                r.setAutoTransform(True)
                sz = r.size()
                if sz.isValid() and sz.width() > 0:
                    s = sz.scaled(self.size, self.size, Qt.KeepAspectRatio)
                    r.setScaledSize(s)
                img = r.read()
                if not img.isNull():
                    self.cache.parent.mkdir(parents=True, exist_ok=True)
                    img.save(str(self.cache), "JPG", 85)
        except Exception:
            pass
        self.signals.ready.emit(self.key, img)


class ThumbnailCache(QObject):
    thumbReady = Signal(str)

    def __init__(self, size=256, parent=None):
        super().__init__(parent)
        self.size = size
        self.pix: dict[str, QPixmap] = {}
        self.pending: set[str] = set()
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(4)
        self.signals = _ThumbSignals()
        self.signals.ready.connect(self._on_ready)
        self.project = None

    def set_project(self, project):
        self.project = project
        self.pix.clear()
        self.pending.clear()

    def get(self, key: str) -> QPixmap | None:
        p = self.pix.get(key)
        if p is not None:
            return p
        if self.project is not None and key not in self.pending:
            self.pending.add(key)
            self.pool.start(_ThumbJob(key, self.project.image_path(key), self.project.thumbs_dir / (key + ".jpg"),
                                      self.size, self.signals))
        return None

    def invalidate(self, key: str):
        self.pix.pop(key, None)

    def _on_ready(self, key: str, img: QImage):
        self.pending.discard(key)
        if not img.isNull():
            self.pix[key] = QPixmap.fromImage(img)
        self.thumbReady.emit(key)


def load_qimage(path) -> QImage:
    r = QImageReader(str(path))
    r.setAutoTransform(True)
    return r.read()


def rounded_pixmap(pm: QPixmap, radius=8) -> QPixmap:
    out = QPixmap(pm.size())
    out.fill(Qt.transparent)
    p = QPainter(out)
    p.setRenderHint(QPainter.Antialiasing)
    path = QPainterPath()
    path.addRoundedRect(0, 0, pm.width(), pm.height(), radius, radius)
    p.setClipPath(path)
    p.drawPixmap(0, 0, pm)
    p.end()
    return out


def elided(text: str, width: int, font_metrics) -> str:
    return font_metrics.elidedText(text, Qt.ElideMiddle, width)


class ElidedLabel(QLabel):
    """A label whose text never widens the layout: long text is shortened with '…' (full text in the tooltip).

    Changing its text therefore never resizes neighbouring widgets (no layout 'jumps')."""

    def __init__(self, text="", obj="", mode=Qt.ElideMiddle, min_width=40, parent=None):
        super().__init__(parent)
        if obj:
            self.setObjectName(obj)
        self._full = ""
        self._mode = mode
        self.setMinimumWidth(min_width)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setText(text)

    def setText(self, text):  # noqa: N802 (Qt naming)
        self._full = text or ""
        self.setToolTip(self._full if len(self._full) > 12 else "")
        self._refresh()

    def text(self):  # noqa: D401
        return self._full

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._refresh()

    def _refresh(self):
        w = max(10, self.contentsRect().width())
        super().setText(self.fontMetrics().elidedText(self._full, self._mode, w))

    def sizeHint(self):
        s = super().sizeHint()
        return QSize(min(self.fontMetrics().horizontalAdvance(self._full) + 4, 600), s.height())

    def minimumSizeHint(self):
        return QSize(self.minimumWidth(), super().minimumSizeHint().height())
