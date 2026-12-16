"""Main application window with sidebar navigation."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QPushButton, QStackedWidget, QVBoxLayout, QWidget)

from .config import APP_NAME, APP_VERSION, SETTINGS
from .dialogs import NewProjectDialog
from .project import Project, is_project_dir
from .theme import C, icon
from .widgets import ThumbnailCache, label, set_toast_host, toast


class MainWindow(QMainWindow):
    NAV = [
        ("WORKSPACE", None, None),
        ("dashboard", "Dashboard", "view-dashboard-outline"),
        ("images", "Images", "image-multiple-outline"),
        ("annotate", "Annotate", "vector-square"),
        ("TRAINING", None, None),
        ("dataset", "Dataset", "database-outline"),
        ("train", "Train", "brain"),
        ("models", "Models", "cube-outline"),
        ("DEPLOY", None, None),
        ("track", "Video Tracking", "video-outline"),
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1480, 920)
        self.setMinimumSize(1100, 700)
        self.project: Project | None = None
        self.thumbs = ThumbnailCache(256, self)

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_sidebar())
        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)
        set_toast_host(central)

        from .pages.annotate import AnnotatePage
        from .pages.dashboard import DashboardPage
        from .pages.dataset import DatasetPage
        from .pages.images import ImagesPage
        from .pages.models import ModelsPage
        from .pages.settings import SettingsPage
        from .pages.track import TrackPage
        from .pages.train import TrainPage

        self.pages = {
            "dashboard": DashboardPage(self),
            "images": ImagesPage(self),
            "annotate": AnnotatePage(self),
            "dataset": DatasetPage(self),
            "train": TrainPage(self),
            "models": ModelsPage(self),
            "track": TrackPage(self),
            "settings": SettingsPage(self),
        }
        for p in self.pages.values():
            self.stack.addWidget(p)
        self.current = "dashboard"

        self.autosave = QTimer(self)
        self.autosave.setInterval(2500)
        self.autosave.timeout.connect(self._autosave)
        self.autosave.start()

        QShortcut(QKeySequence("Ctrl+S"), self, activated=self.save_project)
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.open_project_dialog)
        QShortcut(QKeySequence("Ctrl+N"), self, activated=self.new_project)
        self._update_nav_enabled()
        compact = SETTINGS.get("sidebar_compact", None)
        if compact is None:  # first start: small screens get the compact (icon) sidebar
            try:
                from PySide6.QtGui import QGuiApplication

                compact = QGuiApplication.primaryScreen().availableGeometry().width() < 1500
            except Exception:
                compact = False
        if compact:
            self.set_compact(True)
        self.goto("dashboard")

    # ------------------------------------------------------------ sidebar
    def _build_sidebar(self) -> QFrame:
        sb = QFrame()
        self.sidebar = sb
        sb.setObjectName("Sidebar")
        sb.setFixedWidth(236)
        lay = QVBoxLayout(sb)
        lay.setContentsMargins(14, 18, 14, 14)
        lay.setSpacing(4)
        brand = QHBoxLayout()
        logo = QLabel()
        logo.setFixedSize(36, 36)
        logo.setAlignment(Qt.AlignCenter)
        logo.setStyleSheet(f"background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 {C['accent']}, stop:1 {C['cyan']});"
                           f" border-radius: 10px;")
        logo.setPixmap(icon("cube-scan", "#FFFFFF").pixmap(22, 22))
        brand.addWidget(logo)
        self.brand_text = QWidget()
        bt = QVBoxLayout(self.brand_text)
        bt.setContentsMargins(0, 0, 0, 0)
        bt.setSpacing(0)
        bt.addWidget(label("VisionTrack", "Brand"))
        bt.addWidget(label(f"Railway Edition · v{APP_VERSION}", "BrandSub"))
        brand.addWidget(self.brand_text)
        brand.addStretch(1)
        lay.addLayout(brand)
        lay.addSpacing(14)
        self._section_labels = []

        chip = QFrame()
        self.chip = chip
        chip.setObjectName("ProjectChip")
        cl = QHBoxLayout(chip)
        cl.setContentsMargins(10, 8, 6, 8)
        ic = QLabel()
        ic.setPixmap(icon("folder-open-outline", C["accent"]).pixmap(18, 18))
        cl.addWidget(ic)
        cc = QVBoxLayout()
        cc.setSpacing(0)
        self.chip_name = label("No project", "")
        self.chip_name.setStyleSheet("font-weight: 600;")
        self.chip_sub = label("Create or open a project", "Small")
        cc.addWidget(self.chip_name)
        cc.addWidget(self.chip_sub)
        cl.addLayout(cc, 1)
        sw = QPushButton()
        sw.setObjectName("Ghost")
        sw.setIcon(icon("swap-horizontal", C["text2"]) if False else icon("dots-vertical", C["text2"]))
        sw.setFixedSize(28, 28)
        sw.setToolTip("Project menu")
        sw.setCursor(Qt.PointingHandCursor)
        sw.clicked.connect(self._project_menu)
        self._chip_btn = sw
        cl.addWidget(sw)
        lay.addWidget(chip)
        lay.addSpacing(8)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons: dict[str, QPushButton] = {}
        for key, text, ic in self.NAV:
            if text is None:
                sl = label(key, "NavSection")
                self._section_labels.append(sl)
                lay.addWidget(sl)
                continue
            b = QPushButton(f"   {text}")
            b.setObjectName("NavButton")
            b.setIcon(icon(ic, C["text2"], "#FFFFFF"))
            b.setIconSize(QSize(18, 18))
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self.goto(k))
            b.setProperty("full_text", f"   {text}")
            b.setToolTip(text)
            self.nav_group.addButton(b)
            self.nav_buttons[key] = b
            lay.addWidget(b)
        lay.addStretch(1)
        b = QPushButton("   Settings")
        b.setObjectName("NavButton")
        b.setIcon(icon("cog-outline", C["text2"], "#FFFFFF"))
        b.setIconSize(QSize(18, 18))
        b.setCheckable(True)
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(lambda: self.goto("settings"))
        b.setProperty("full_text", "   Settings")
        b.setToolTip("Settings")
        self.nav_group.addButton(b)
        self.nav_buttons["settings"] = b
        lay.addWidget(b)
        self.b_collapse = QPushButton("   Collapse")
        self.b_collapse.setObjectName("NavButton")
        self.b_collapse.setProperty("full_text", "   Collapse")
        self.b_collapse.setIcon(icon("chevron-double-left", C["muted"]))
        self.b_collapse.setIconSize(QSize(18, 18))
        self.b_collapse.setCursor(Qt.PointingHandCursor)
        self.b_collapse.setToolTip("Collapse / expand the sidebar")
        self.b_collapse.clicked.connect(lambda: self.set_compact(not self.compact))
        lay.addWidget(self.b_collapse)
        self.compact = False
        self.device_label = label("", "Small")
        self.device_label.setContentsMargins(14, 8, 0, 0)
        lay.addWidget(self.device_label)
        self.device_label.setText("●  Detecting hardware…")
        QTimer.singleShot(200, self._detect_hardware)
        return sb

    def set_compact(self, on: bool):
        self.compact = on
        self.sidebar.setFixedWidth(68 if on else 236)
        self.brand_text.setVisible(not on)
        self.chip.setVisible(not on)
        for sl in self._section_labels:
            sl.setVisible(not on)
        for b in list(self.nav_buttons.values()) + [self.b_collapse]:
            b.setText("" if on else b.property("full_text"))
            b.setStyleSheet("padding: 10px 0px; text-align: center;" if on else "")
        self.b_collapse.setIcon(icon("chevron-double-right" if on else "chevron-double-left", C["muted"]))
        self.device_label.setVisible(not on)
        SETTINGS.set("sidebar_compact", on)

    def _detect_hardware(self):
        from .ai.engine import ENGINE
        from .ai.tasks import run_task

        def done(_):
            self._update_device_label()
            page = self.pages.get(self.current)
            if page is not None:
                page.refresh()

        run_task(lambda ctx: ENGINE.torch_info(), done, lambda m: self._update_device_label(), parent=self)

    def _update_device_label(self):
        from .ai.engine import ENGINE

        if not ENGINE.info_ready:
            return
        info = ENGINE.torch_info()
        dev = ENGINE.device()
        if info.get("error"):
            txt, col = "AI engine not installed", C["danger"]
        elif dev == "cpu":
            txt, col = ("●  CPU mode · GPU not used" if info.get("gpu_problem") else "●  CPU mode"), C["warning"]
        else:
            txt, col = f"●  GPU · {info.get('gpu') or dev}", C["success"]
        self.device_label.setText(txt)
        self.device_label.setStyleSheet(f"color: {col};")
        self.device_label.setToolTip(info.get("gpu_problem") or "")

    def _project_menu(self):
        from PySide6.QtWidgets import QMenu

        m = QMenu(self)
        m.addAction(icon("folder-plus-outline"), "New project…  (Ctrl+N)", self.new_project)
        m.addAction(icon("folder-open-outline"), "Open project…  (Ctrl+O)", self.open_project_dialog)
        rec = [p for p in SETTINGS.get("recent_projects", []) if is_project_dir(p)]
        if rec:
            sub = m.addMenu(icon("history"), "Recent")
            for p in rec[:8]:
                sub.addAction(Path(p).name + "   —   " + p, lambda p=p: self.open_project(p))
        if self.project:
            m.addSeparator()
            m.addAction(icon("content-save-outline"), "Save  (Ctrl+S)", self.save_project)
            m.addAction(icon("open-in-new"), "Show project folder", lambda: open_folder(self.project.root))
            m.addAction(icon("close"), "Close project", self.close_project)
        m.exec(self._chip_btn.mapToGlobal(self._chip_btn.rect().bottomLeft()))

    def _update_nav_enabled(self):
        has = self.project is not None
        for k, b in self.nav_buttons.items():
            if k not in ("dashboard", "settings"):
                b.setEnabled(has)
        if has:
            st = self.project.stats()
            self.chip_name.setText(self.project.name)
            self.chip_sub.setText(f"{st['images']} images · {st['classes']} classes")
        else:
            self.chip_name.setText("No project")
            self.chip_sub.setText("Create or open a project")
        self.setWindowTitle(f"{self.project.name} — {APP_NAME}" if has else APP_NAME)

    # --------------------------------------------------------- navigation
    def goto(self, name: str, /, **kwargs):
        if name not in self.pages:
            return
        if name not in ("dashboard", "settings") and self.project is None:
            toast("Create or open a project first", "warning")
            name = "dashboard"
        old = self.pages.get(self.current)
        if old is not None and old is not self.pages[name]:
            old.on_hide()
        self.current = name
        page = self.pages[name]
        self.stack.setCurrentWidget(page)
        self.nav_buttons[name].setChecked(True)
        page.on_show()
        if kwargs and hasattr(page, "on_navigate"):
            page.on_navigate(**kwargs)

    def project_changed(self):
        """Call after changes that affect counts shown elsewhere."""
        self._update_nav_enabled()

    # ------------------------------------------------------------ project
    def new_project(self):
        dlg = NewProjectDialog(self)
        if dlg.exec():
            try:
                p = Project.create(dlg.folder(), dlg.name.text().strip(), dlg.class_list(), dlg.desc.text().strip())
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Could not create project:\n{e}")
                return
            self._set_project(p)
            toast(f"Project '{p.name}' created", "success")
            self.goto("images")

    def open_project_dialog(self):
        d = QFileDialog.getExistingDirectory(self, "Open project folder", str(Path(SETTINGS.get("recent_projects", [""])[0]
                                                                                   if SETTINGS.get("recent_projects") else "").parent))
        if d:
            self.open_project(d)

    def open_project(self, path):
        if not is_project_dir(path):
            QMessageBox.warning(self, "Not a project", f"No VisionTrack project was found in:\n{path}")
            return
        try:
            p = Project.open(path)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not open project:\n{e}")
            return
        self._set_project(p)
        toast(f"Opened '{p.name}'", "success")
        self.goto("dashboard")

    def close_project(self):
        if not self._confirm_leave():
            return
        self.save_project()
        self._set_project(None)
        self.goto("dashboard")

    def _set_project(self, p: Project | None):
        if self.project is not None and self.project.dirty:
            self.project.save()
        self.project = p
        self.thumbs.set_project(p)
        if p is not None:
            SETTINGS.add_recent(str(p.root))
        for page in self.pages.values():
            page.set_project(p)
        self._update_nav_enabled()

    def save_project(self):
        if self.project is not None:
            ann = self.pages.get("annotate")
            if ann is not None:
                ann.commit()
            try:
                self.project.save()
                toast("Project saved", "success", 1500)
            except Exception as e:
                QMessageBox.critical(self, "Save failed", str(e))

    def _autosave(self):
        if self.project is not None and self.project.dirty and SETTINGS.get("autosave", True):
            try:
                self.project.save()
            except Exception:
                pass

    def _confirm_leave(self) -> bool:
        tr = self.pages.get("train")
        if tr is not None and tr.is_running():
            r = QMessageBox.question(self, "Training running",
                                     "A training run is in progress. Stop it and continue?")
            if r != QMessageBox.Yes:
                return False
            tr.force_stop()
        return True

    def closeEvent(self, e):
        if not self._confirm_leave():
            e.ignore()
            return
        for p in self.pages.values():
            try:
                p.on_hide()
                if hasattr(p, "shutdown"):
                    p.shutdown()
            except Exception:
                pass
        if self.project is not None:
            ann = self.pages.get("annotate")
            if ann is not None:
                ann.commit()
            try:
                self.project.save()
            except Exception:
                pass
        e.accept()


def open_folder(path):
    import os
    import subprocess
    import sys

    path = str(path)
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # noqa
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass
