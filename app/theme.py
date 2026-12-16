"""Professional dark theme + icon helper."""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QIcon, QPalette
from PySide6.QtWidgets import QApplication

C = {
    "bg": "#0B0E14",
    "bg2": "#10141C",
    "surface": "#151A23",
    "surface2": "#1B212D",
    "surface3": "#232A38",
    "border": "#262D3B",
    "border2": "#323B4D",
    "text": "#E7EAF0",
    "text2": "#AEB6C6",
    "muted": "#7C8699",
    "accent": "#6366F1",
    "accent_hover": "#7C7FF5",
    "accent_press": "#5153D6",
    "accent_soft": "#23264A",
    "cyan": "#22D3EE",
    "success": "#22C55E",
    "success_soft": "#12321F",
    "warning": "#F59E0B",
    "warning_soft": "#3A2A0E",
    "danger": "#EF4444",
    "danger_soft": "#3B1616",
    "canvas": "#07090D",
}

STATUS_COLORS = {
    "unlabeled": C["muted"],
    "review": C["warning"],
    "verified": C["success"],
}
STATUS_LABELS = {"unlabeled": "Unlabeled", "review": "Needs review", "verified": "Verified"}

FONT_FAMILY = "Segoe UI"


def icon(name: str, color: str | None = None, color_active: str | None = None) -> QIcon:
    """Return a Material Design icon (qtawesome), or an empty icon if unavailable."""
    try:
        import qtawesome as qta

        kw = {"color": color or C["text2"]}
        if color_active:
            kw["color_active"] = color_active
        return qta.icon("mdi6." + name, **kw)
    except Exception:
        return QIcon()


QSS = """
* {{ font-family: "{font}", "Segoe UI Variable", "Inter", "Helvetica Neue", Arial; font-size: 13px; color: {text}; }}
QMainWindow, QDialog {{ background: {bg}; }}
QWidget#Page {{ background: {bg}; }}
QToolTip {{ background: {surface3}; color: {text}; border: 1px solid {border2}; padding: 6px 8px; border-radius: 6px; }}

/* ---------- Sidebar ---------- */
QFrame#Sidebar {{ background: {bg2}; border-right: 1px solid {border}; }}
QLabel#Brand {{ font-size: 16px; font-weight: 700; color: {text}; }}
QLabel#BrandSub {{ font-size: 11px; color: {muted}; }}
QPushButton#NavButton {{
    text-align: left; padding: 10px 14px; border: none; border-radius: 9px;
    color: {text2}; background: transparent; font-size: 13px; font-weight: 500;
}}
QPushButton#NavButton:hover {{ background: {surface2}; color: {text}; }}
QPushButton#NavButton:checked {{ background: {accent_soft}; color: #FFFFFF; font-weight: 600; }}
QPushButton#NavButton:disabled {{ color: #4A5366; }}
QLabel#NavSection {{ color: {muted}; font-size: 10px; font-weight: 700; letter-spacing: 1px; padding: 10px 14px 4px 14px; }}
QFrame#ProjectChip {{ background: {surface}; border: 1px solid {border}; border-radius: 10px; }}

/* ---------- Typography ---------- */
QLabel#PageTitle {{ font-size: 20px; font-weight: 700; }}
QLabel#PageSubtitle {{ font-size: 13px; color: {muted}; }}
QLabel#SectionTitle {{ font-size: 14px; font-weight: 650; color: {text}; }}
QLabel#Muted {{ color: {muted}; }}
QLabel#Small {{ color: {muted}; font-size: 11px; }}
QLabel#StatValue {{ font-size: 23px; font-weight: 700; }}
QLabel#StatLabel {{ color: {muted}; font-size: 12px; }}
QLabel#Badge {{ padding: 2px 8px; border-radius: 9px; font-size: 11px; font-weight: 600; }}

/* ---------- Cards ---------- */
QFrame#Card {{ background: {surface}; border: 1px solid {border}; border-radius: 12px; }}
QFrame#CardFlat {{ background: {surface}; border: none; border-radius: 12px; }}
QFrame#Panel {{ background: {bg2}; border: none; }}
QFrame#PanelLeft {{ background: {bg2}; border-right: 1px solid {border}; }}
QFrame#PanelRight {{ background: {bg2}; border-left: 1px solid {border}; }}
QFrame#Toolbar {{ background: {bg2}; border-bottom: 1px solid {border}; }}
QFrame#StatusStrip {{ background: {bg2}; border-top: 1px solid {border}; }}
QFrame#Divider {{ background: {border}; max-height: 1px; min-height: 1px; }}
QFrame#VDivider {{ background: {border}; max-width: 1px; min-width: 1px; }}

/* ---------- Buttons ---------- */
QPushButton {{
    background: {surface2}; border: 1px solid {border2}; border-radius: 8px;
    padding: 7px 14px; color: {text}; font-weight: 500;
}}
QPushButton:hover {{ background: {surface3}; border-color: #3E4860; }}
QPushButton:pressed {{ background: {surface}; }}
QPushButton:disabled {{ color: #566074; background: {surface}; border-color: {border}; }}
QPushButton:checked {{ background: {accent_soft}; border-color: {accent}; color: #FFFFFF; }}
QPushButton#Primary {{ background: {accent}; border: 1px solid {accent}; color: white; font-weight: 600; }}
QPushButton#Primary:hover {{ background: {accent_hover}; border-color: {accent_hover}; }}
QPushButton#Primary:pressed {{ background: {accent_press}; }}
QPushButton#Primary:disabled {{ background: #34375E; border-color: #34375E; color: #9DA0C9; }}
QPushButton#Success {{ background: #16A34A; border: 1px solid #16A34A; color: white; font-weight: 600; }}
QPushButton#Success:hover {{ background: #1DBA57; }}
QPushButton#Danger {{ background: transparent; border: 1px solid #5A2323; color: #FCA5A5; }}
QPushButton#Danger:hover {{ background: {danger_soft}; border-color: {danger}; }}
QPushButton#Ghost {{ background: transparent; border: 1px solid transparent; color: {text2}; }}
QPushButton#Ghost:hover {{ background: {surface2}; color: {text}; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 7px; padding: 5px; color: {text2}; }}
QToolButton:hover {{ background: {surface2}; border-color: {border}; }}
QToolButton:checked {{ background: {accent_soft}; border-color: {accent}; color: white; }}
QToolButton:disabled {{ color: #4A5366; }}
QToolButton::menu-indicator {{ image: none; }}

/* ---------- Inputs ---------- */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {bg}; border: 1px solid {border2}; border-radius: 8px; padding: 6px 9px;
    selection-background-color: {accent}; color: {text};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{ border-color: {accent}; }}
QLineEdit:disabled, QSpinBox:disabled, QComboBox:disabled {{ color: #5E677A; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: url({ui}/down.png); width: 10px; height: 10px; margin-right: 8px; }}
QComboBox QAbstractItemView {{ min-width: 240px; background: {surface2}; border: 1px solid {border2}; selection-background-color: {accent_soft}; outline: none; padding: 4px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-origin: border; subcontrol-position: top right; width: 18px; border: none; background: transparent; margin-top: 2px; margin-right: 3px; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right; width: 18px; border: none; background: transparent; margin-bottom: 2px; margin-right: 3px; }}
QSpinBox::up-button:hover, QSpinBox::down-button:hover, QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {{ background: {surface3}; border-radius: 4px; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({ui}/up.png); width: 9px; height: 9px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({ui}/down.png); width: 9px; height: 9px; }}
QCheckBox, QRadioButton {{ spacing: 8px; color: {text2}; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 16px; height: 16px; border: 1px solid {border2}; background: {bg}; }}
QCheckBox::indicator {{ border-radius: 4px; }}
QRadioButton::indicator {{ border-radius: 8px; }}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; image: url({ui}/check.png); }}
QListWidget::indicator {{ width: 16px; height: 16px; border: 1px solid {border2}; background: {bg}; border-radius: 4px; }}
QListWidget::indicator:checked {{ background: {accent}; border-color: {accent}; image: url({ui}/check.png); }}
QRadioButton::indicator:checked {{ background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5, stop:0 white, stop:0.35 white, stop:0.45 {accent}, stop:1 {accent}); border-color: {accent}; }}

QSlider::groove:horizontal {{ height: 4px; background: {surface3}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: white; border: 3px solid {accent}; width: 10px; height: 10px; margin: -6px 0; border-radius: 8px; }}

QProgressBar {{ background: {surface3}; border: none; border-radius: 5px; height: 10px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 {accent}, stop:1 {cyan}); border-radius: 5px; }}

/* ---------- Lists / tables ---------- */
QListView, QListWidget, QTreeView, QTableView, QTableWidget {{
    background: {bg2}; border: none; outline: none; alternate-background-color: {surface};
}}
QListWidget::item, QListView::item {{ border-radius: 7px; padding: 4px; }}
QListWidget::item:hover, QListView::item:hover {{ background: {surface}; }}
QListWidget::item:selected, QListView::item:selected {{ background: {accent_soft}; color: white; }}
QTableView, QTableWidget {{ gridline-color: {border}; selection-background-color: {accent_soft}; selection-color: white; }}
QHeaderView::section {{ background: {surface}; color: {muted}; border: none; border-bottom: 1px solid {border}; padding: 7px 8px; font-weight: 600; font-size: 11px; }}
QTableCornerButton::section {{ background: {surface}; border: none; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {surface3}; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: #3A4458; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {surface3}; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}

QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {muted}; padding: 8px 12px; border: none; border-bottom: 2px solid transparent; font-weight: 600; }}
QTabBar::tab:selected {{ color: {text}; border-bottom: 2px solid {accent}; }}
QTabBar::tab:hover {{ color: {text}; }}

QMenu {{ background: {surface2}; border: 1px solid {border2}; border-radius: 8px; padding: 5px; }}
QMenu::item {{ padding: 7px 26px 7px 12px; border-radius: 5px; }}
QMenu::item:selected {{ background: {accent_soft}; }}
QMenu::separator {{ height: 1px; background: {border2}; margin: 4px 6px; }}
QMenu::icon {{ padding-left: 8px; }}

QGroupBox {{ border: 1px solid {border}; border-radius: 10px; margin-top: 16px; padding: 12px 10px 10px 10px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 5px; color: {text2}; }}
QSplitter::handle {{ background: {border}; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:vertical {{ height: 1px; }}
QMessageBox {{ background: {surface}; }}
QMessageBox QLabel {{ color: {text}; }}
QStatusBar {{ background: {bg2}; color: {muted}; border-top: 1px solid {border}; }}
QStatusBar QLabel {{ color: {muted}; }}

/* ---------- Import sheets (video / 360°) ---------- */
QWidget#SheetHead {{ background: {bg}; }}
QWidget#SheetBody {{ background: {bg}; }}
QFrame#SheetFoot {{ background: {bg2}; border-top: 1px solid {border}; }}
QLabel#SheetTitle {{ font-size: 17px; font-weight: 650; color: {text}; }}
QLabel#SpecKey {{ font-size: 11px; color: {muted}; }}
QLabel#SpecVal {{ font-family: "Cascadia Mono", "Consolas", "DejaVu Sans Mono", monospace; font-size: 12px; color: {text}; }}
QLabel#FieldLabel {{ font-size: 12px; font-weight: 600; color: {text2}; }}
QPushButton[seg="true"] {{ background: {bg}; border: 1px solid {border2}; border-radius: 0; padding: 6px 12px; color: {text2}; min-width: 34px; }}
QPushButton[seg="true"]:hover {{ background: {surface2}; color: {text}; }}
QPushButton[seg="true"]:checked {{ background: {accent_soft}; border-color: {accent}; color: #FFFFFF; }}
QPushButton#SegFirst {{ border-top-left-radius: 7px; border-bottom-left-radius: 7px; }}
QPushButton#SegLast {{ border-top-right-radius: 7px; border-bottom-right-radius: 7px; }}
QPushButton#SegMid, QPushButton#SegLast {{ margin-left: -1px; }}
QPushButton#Chip {{ background: {surface2}; border: 1px solid {border2}; border-radius: 11px; padding: 3px 10px; color: {text2}; font-size: 11px; }}
QPushButton#Chip:hover {{ border-color: {accent}; color: {text}; }}
QFrame#InfoBar {{ background: {accent_soft}; border: none; }}
QFrame#InfoBar QLabel {{ color: {text}; }}
QPushButton#Link {{ background: transparent; border: none; padding: 3px 6px; color: {accent_hover}; font-weight: 500; }}
QPushButton#Link:hover {{ color: #FFFFFF; text-decoration: underline; }}
"""


def apply_theme(app: QApplication):
    app.setStyle("Fusion")
    font = QFont(FONT_FAMILY, 10)
    font.setStyleStrategy(QFont.PreferAntialias)
    app.setFont(font)
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(C["bg"]))
    pal.setColor(QPalette.WindowText, QColor(C["text"]))
    pal.setColor(QPalette.Base, QColor(C["bg2"]))
    pal.setColor(QPalette.AlternateBase, QColor(C["surface"]))
    pal.setColor(QPalette.Text, QColor(C["text"]))
    pal.setColor(QPalette.Button, QColor(C["surface2"]))
    pal.setColor(QPalette.ButtonText, QColor(C["text"]))
    pal.setColor(QPalette.Highlight, QColor(C["accent"]))
    pal.setColor(QPalette.HighlightedText, QColor("#FFFFFF"))
    pal.setColor(QPalette.ToolTipBase, QColor(C["surface3"]))
    pal.setColor(QPalette.ToolTipText, QColor(C["text"]))
    pal.setColor(QPalette.PlaceholderText, QColor(C["muted"]))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor("#5E677A"))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#5E677A"))
    app.setPalette(pal)
    ui = _ui_images()
    app.setStyleSheet(QSS.format(font=FONT_FAMILY, ui=ui, **C))


def _ui_images() -> str:
    """Render small UI glyphs (arrows, check) to PNG files for use in the stylesheet."""
    import tempfile
    from pathlib import Path

    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QPainter, QPainterPath, QPen, QPixmap

    d = Path(tempfile.gettempdir()) / "visiontrack_ui"
    d.mkdir(parents=True, exist_ok=True)

    def draw(name, pts, color, width=2.2, size=20):
        pm = QPixmap(size, size)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor(color), width * size / 12)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        path = QPainterPath(QPointF(*[v * size for v in pts[0]]))
        for q in pts[1:]:
            path.lineTo(QPointF(*[v * size for v in q]))
        p.drawPath(path)
        p.end()
        pm.save(str(d / name))

    draw("down.png", [(0.2, 0.36), (0.5, 0.66), (0.8, 0.36)], C["text2"], 1.4)
    draw("up.png", [(0.2, 0.64), (0.5, 0.34), (0.8, 0.64)], C["text2"], 1.4)
    draw("check.png", [(0.22, 0.52), (0.42, 0.72), (0.8, 0.3)], "#FFFFFF", 1.6)
    return d.as_posix()


def app_icon() -> QIcon:
    """Generate the application icon (gradient tile + cube glyph)."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QLinearGradient, QPainter, QPixmap

    ic = QIcon()
    glyph = icon("cube-scan", "#FFFFFF")
    for s in (16, 24, 32, 48, 64, 128, 256):
        pm = QPixmap(s, s)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        g = QLinearGradient(0, 0, s, s)
        g.setColorAt(0, QColor(C["accent"]))
        g.setColorAt(1, QColor(C["cyan"]))
        p.setBrush(g)
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(0, 0, s, s), s * 0.22, s * 0.22)
        m = int(s * 0.18)
        glyph.paint(p, m, m, s - 2 * m, s - 2 * m)
        p.end()
        ic.addPixmap(pm)
    return ic
