"""Global UX behaviour.

WheelGuard: scrolling the page must never change a value by accident.
Combo boxes, spin boxes, sliders and tab bars only react to the mouse wheel when they have keyboard focus
(i.e. after the user clicked them). Otherwise the wheel scrolls the surrounding page / panel.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (QAbstractScrollArea, QAbstractSpinBox, QApplication, QComboBox, QDialog, QSlider,
                               QTabBar, QWidget)

GUARDED = (QComboBox, QAbstractSpinBox, QSlider)
TITLE_BAR = 34      # approx. height of the window title bar (not part of the dialog geometry)


def _fit_dialog(d: QDialog):
    """Every dialog must fit on the screen: never taller / wider than the free screen area, never off-screen
    (so the OK / Cancel buttons at the bottom are always reachable, e.g. on 1366×768 laptops)."""
    try:
        scr = (d.parentWidget().screen() if d.parentWidget() else d.screen()).availableGeometry()
    except Exception:
        return
    max_w, max_h = scr.width() - 24, scr.height() - TITLE_BAR - 12
    if d.width() > max_w or d.height() > max_h:
        d.resize(min(d.width(), max_w), min(d.height(), max_h))
    # Qt centres the dialog on its parent right after this event – only correct the position afterwards,
    # and only when it would stick out of the screen.
    from PySide6.QtCore import QTimer

    QTimer.singleShot(0, lambda: _keep_on_screen(d, scr))


def _keep_on_screen(d: QDialog, scr):
    try:
        if not d.isVisible():
            return
        g = d.geometry()
        x = min(max(g.x(), scr.left() + 8), scr.right() - g.width() - 8)
        y = min(max(g.y(), scr.top() + TITLE_BAR), scr.bottom() - g.height() - 8)
        if (x, y) != (g.x(), g.y()):
            d.move(x, y)
    except RuntimeError:      # dialog already deleted
        pass


class WheelGuard(QObject):
    def eventFilter(self, obj, ev):
        t = ev.type()
        if t == QEvent.Show and isinstance(obj, QDialog) and obj.isWindow():
            _fit_dialog(obj)
            return False
        if t == QEvent.Polish and isinstance(obj, GUARDED):
            obj.setFocusPolicy(Qt.StrongFocus)          # wheel must not give focus
            if isinstance(obj, QComboBox) and not obj.property("_vt_sized"):
                # long item texts must not force panels wider than the screen
                obj.setProperty("_vt_sized", True)
                obj.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
                obj.setMinimumContentsLength(6)
            return False
        if t != QEvent.Wheel or not isinstance(obj, QWidget):
            return False
        target = None
        w = obj
        while w is not None:
            if isinstance(w, GUARDED + (QTabBar,)):
                target = w
                break
            if isinstance(w, QAbstractScrollArea):      # e.g. an open combo popup list – let it scroll
                return False
            w = w.parentWidget()
        if target is None:
            return False
        p = target.parentWidget()
        while p is not None and not isinstance(p, QAbstractScrollArea):
            p = p.parentWidget()
        # Inside a scrollable page, drop-downs / sliders / tabs never change on the wheel – the page scrolls.
        # Spin boxes may still be fine-tuned with the wheel, but only after the user clicked into them.
        if isinstance(target, QAbstractSpinBox) and target.hasFocus():
            return False
        if p is None and not isinstance(target, QTabBar) and target.hasFocus():
            return False
        if p is not None:
            vp = p.viewport()
            gp = ev.globalPosition()
            local = QPointF(vp.mapFromGlobal(gp.toPoint()))
            fwd = QWheelEvent(local, gp, ev.pixelDelta(), ev.angleDelta(), ev.buttons(), ev.modifiers(),
                              ev.phase(), ev.inverted())
            QApplication.sendEvent(vp, fwd)
        return True


_guard = None


def install(app: QApplication):
    global _guard
    if _guard is None:
        _guard = WheelGuard(app)
        app.installEventFilter(_guard)
    return _guard
