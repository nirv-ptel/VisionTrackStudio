from __future__ import annotations

from PySide6.QtWidgets import QScrollArea, QVBoxLayout, QWidget


class Page(QWidget):
    title = ""

    def __init__(self, win):
        super().__init__()
        self.setObjectName("Page")
        self.win = win
        self.project = None

    def set_project(self, project):
        self.project = project
        self.refresh()

    def on_show(self):
        self.refresh()

    def on_hide(self):
        pass

    def refresh(self):
        pass


def scroll_page(parent: QWidget, margins=(24, 18, 24, 20), spacing=14):
    """Create a scrollable content area inside `parent`, return its layout."""
    outer = QVBoxLayout(parent)
    outer.setContentsMargins(0, 0, 0, 0)
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    body = QWidget()
    body.setObjectName("Page")
    lay = QVBoxLayout(body)
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    sa.setWidget(body)
    outer.addWidget(sa)
    return lay
