"""Startup splash screen."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QFrame, QLabel, QProgressBar, QVBoxLayout, QWidget

from .config import APP_NAME, APP_VERSION
from .theme import C, icon


class Splash(QWidget):
    def __init__(self):
        super().__init__(None, Qt.SplashScreen | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(460, 280)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        card = QFrame()
        card.setStyleSheet(f"QFrame {{ border-radius: 18px; border: 1px solid {C['border2']};"
                           f" background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #1A1D3A, stop:0.6 {C['surface']},"
                           f" stop:1 #0F2530); }} QLabel {{ border: none; background: transparent; }}")
        outer.addWidget(card)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(34, 30, 34, 26)
        lay.setSpacing(8)
        ic = QLabel()
        ic.setPixmap(icon("cube-scan", C["cyan"]).pixmap(56, 56))
        lay.addWidget(ic)
        t = QLabel(APP_NAME)
        t.setStyleSheet("font-size: 26px; font-weight: 800; color: white;")
        lay.addWidget(t)
        s = QLabel("Label · Train · Track")
        s.setStyleSheet(f"color: {C['cyan']}; font-weight: 600;")
        lay.addWidget(s)
        lay.addStretch(1)
        self.msg = QLabel(f"Loading…   v{APP_VERSION}")
        self.msg.setStyleSheet(f"color: {C['muted']}; font-size: 11px;")
        lay.addWidget(self.msg)
        bar = QProgressBar()
        bar.setRange(0, 0)
        bar.setFixedHeight(4)
        lay.addWidget(bar)
        scr = self.screen().availableGeometry() if self.screen() else None
        if scr:
            self.move(scr.center().x() - self.width() // 2, scr.center().y() - self.height() // 2)

    def finish_later(self, win):
        def show():
            win.showMaximized()
            QTimer.singleShot(350, self.close)

        QTimer.singleShot(250, show)
