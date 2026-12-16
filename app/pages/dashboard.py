"""Dashboard / welcome page."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QVBoxLayout,
                               QWidget)

from ..charts import HBarChart, StackedBar
from ..config import APP_NAME, APP_VERSION, SETTINGS
from ..project import is_project_dir
from ..theme import C, STATUS_COLORS, icon
from ..widgets import Card, PageHeader, StatCard, button, divider, label
from .base import Page, scroll_page


class StepCard(QFrame):
    def __init__(self, n: int, icon_name: str, title: str, text: str, action_text: str, on_click):
        super().__init__()
        self.setObjectName("Card")
        self.setMinimumHeight(170)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 14)
        lay.setSpacing(8)
        top = QHBoxLayout()
        self.num = QLabel(str(n))
        self.num.setFixedSize(26, 26)
        self.num.setAlignment(Qt.AlignCenter)
        top.addWidget(self.num)
        top.addStretch(1)
        ic = QLabel()
        ic.setPixmap(icon(icon_name, C["accent"]).pixmap(22, 22))
        top.addWidget(ic)
        lay.addLayout(top)
        lay.addWidget(label(title, "SectionTitle"))
        t = label(text, "Small", wrap=True)
        lay.addWidget(t, 1)
        self.status = label("", "Small")
        lay.addWidget(self.status)
        self.btn = button(action_text)
        self.btn.clicked.connect(on_click)
        lay.addWidget(self.btn)
        self.set_state("todo")

    def set_state(self, state: str, text: str = ""):
        col = {"done": C["success"], "current": C["accent"], "todo": C["border2"]}[state]
        fg = "white" if state != "todo" else C["text2"]
        self.num.setStyleSheet(f"background:{col}; color:{fg}; border-radius:13px; font-weight:700;")
        self.status.setText(text)
        self.status.setStyleSheet(f"color: {C['success'] if state == 'done' else C['muted']};")
        self.btn.setObjectName("Primary" if state == "current" else "")
        self.btn.style().unpolish(self.btn)
        self.btn.style().polish(self.btn)


class DashboardPage(Page):
    title = "Dashboard"

    def __init__(self, win):
        super().__init__(win)
        self.stack = QStackedWidget(self)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.stack)
        self.welcome = QWidget()
        self.home = QWidget()
        self.stack.addWidget(self.welcome)
        self.stack.addWidget(self.home)
        self._build_welcome()
        self._build_home()

    # ----------------------------------------------------------- welcome
    def _build_welcome(self):
        lay = scroll_page(self.welcome, margins=(48, 44, 48, 40), spacing=22)
        hero = QFrame()
        hero.setObjectName("Card")
        hero.setStyleSheet(
            f"QFrame#Card {{ border: 1px solid {C['border']}; border-radius: 16px;"
            f" background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #1A1D3A, stop:0.55 {C['surface']}, stop:1 #0F2530); }}")
        h = QHBoxLayout(hero)
        h.setContentsMargins(36, 34, 36, 34)
        col = QVBoxLayout()
        col.setSpacing(10)
        t = label(APP_NAME, "PageTitle")
        t.setStyleSheet("font-size: 30px; font-weight: 800;")
        col.addWidget(t)
        col.addWidget(label("Railway asset & defect tracking – rails, sleepers, ballast, fasteners, points & crossings, "
                            "OHE and signals. Train your own AI from your images and find every asset in any video.",
                            "PageSubtitle", wrap=True))
        steps = label("Import images  →  AI auto-label  →  Verify & edit  →  Build dataset  →  Train  →  Track video",
                      "Muted", wrap=True)
        steps.setStyleSheet(f"color: {C['cyan']}; font-weight: 600;")
        col.addWidget(steps)
        col.addSpacing(10)
        row = QHBoxLayout()
        b1 = button("  New Project", "folder-plus-outline", "Primary")
        b1.setMinimumHeight(40)
        b1.clicked.connect(self.win.new_project)
        b2 = button("  Open Project", "folder-open-outline")
        b2.setMinimumHeight(40)
        b2.clicked.connect(self.win.open_project_dialog)
        row.addWidget(b1)
        row.addWidget(b2)
        row.addStretch(1)
        col.addLayout(row)
        h.addLayout(col, 3)
        big = QLabel()
        big.setPixmap(icon("cube-scan", C["accent"]).pixmap(150, 150))
        big.setAlignment(Qt.AlignCenter)
        h.addWidget(big, 1)
        lay.addWidget(hero)

        grid = QGridLayout()
        grid.setSpacing(16)
        feats = [
            ("train", "Railway template", "40 ready asset & defect classes in 9 groups – Rails to Signals."),
            ("panorama-sphere-outline", "360° trolley camera", "Split 360° videos into track, side and OHE views."),
            ("auto-fix", "AI assisted labelling", "Learn from your labels, AI Magic segmentation, batch auto-label."),
            ("brain", "One-click training", "Train YOLO26 models on CPU or GPU with live charts."),
            ("alert-octagon-outline", "Defect alerts", "Missing clips, broken sleepers, ballast – red alerts & log."),
            ("file-excel-outline", "Asset register", "Excel report with asset IDs, photos, counts & defects."),
        ]
        for i, (ic, tt, tx) in enumerate(feats):
            c = Card()
            r = QHBoxLayout()
            il = QLabel()
            il.setPixmap(icon(ic, C["cyan"]).pixmap(24, 24))
            r.addWidget(il, 0, Qt.AlignTop)
            cc = QVBoxLayout()
            cc.addWidget(label(tt, "SectionTitle"))
            cc.addWidget(label(tx, "Small", wrap=True))
            r.addLayout(cc, 1)
            c.lay.addLayout(r)
            grid.addWidget(c, i // 3, i % 3)
        lay.addLayout(grid)

        self.recent_card = Card("Recent projects")
        self.recent_box = QVBoxLayout()
        self.recent_box.setSpacing(6)
        self.recent_card.lay.addLayout(self.recent_box)
        lay.addWidget(self.recent_card)
        lay.addStretch(1)

    def _fill_recent(self):
        while self.recent_box.count():
            it = self.recent_box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        rec = [p for p in SETTINGS.get("recent_projects", []) if is_project_dir(p)]
        if not rec:
            self.recent_box.addWidget(label("No recent projects yet – create your first project above.", "Muted"))
            return
        for p in rec[:6]:
            b = QPushButton(f"  {Path(p).name}      {p}")
            b.setIcon(icon("folder-outline" if False else "folder-open-outline", C["accent"]))
            b.setObjectName("Ghost")
            b.setStyleSheet("text-align: left; padding: 9px 10px;")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, p=p: self.win.open_project(p))
            self.recent_box.addWidget(b)

    # -------------------------------------------------------------- home
    def _build_home(self):
        lay = scroll_page(self.home)
        self.header = PageHeader("Project", "")
        b = button("  Import images", "image-plus", "Primary")
        b.clicked.connect(lambda: self.win.goto("images", action="import"))
        self.header.add_action(b)
        b2 = button("  Open annotator", "vector-square")
        b2.clicked.connect(lambda: self.win.goto("annotate"))
        self.header.add_action(b2)
        lay.addWidget(self.header)

        row = QHBoxLayout()
        row.setSpacing(14)
        self.s_images = StatCard("Images", "0", "image-multiple-outline", C["accent"])
        self.s_verified = StatCard("Verified", "0", "check-decagram", C["success"])
        self.s_ann = StatCard("Annotations", "0", "vector-square", C["cyan"])
        self.s_classes = StatCard("Classes", "0", "tag-outline", C["warning"])
        self.s_models = StatCard("Trained models", "0", "brain", "#EC4899")
        self.s_defects = StatCard("Defects labelled", "0", "alert-octagon-outline", C["danger"])
        for s in (self.s_images, self.s_verified, self.s_ann, self.s_classes, self.s_defects, self.s_models):
            row.addWidget(s)
        lay.addLayout(row)

        wf = Card("Workflow", "Follow these steps to build your own object tracker")
        g = QHBoxLayout()
        g.setSpacing(12)
        self.steps = [
            StepCard(1, "image-plus", "Import", "Add photos of your objects, or extract frames from a video.",
                     "Images", lambda: self.win.goto("images")),
            StepCard(2, "auto-fix", "Auto-label", "Let AI find the objects using a text description or examples.",
                     "Auto-label", lambda: self.win.goto("annotate")),
            StepCard(3, "check-decagram", "Verify", "Check every image, fix boxes/polygons and mark as verified.",
                     "Review", lambda: self.win.goto("annotate", filter="review")),
            StepCard(4, "database-outline", "Dataset", "Split train/validation, augment and export the dataset.",
                     "Dataset", lambda: self.win.goto("dataset")),
            StepCard(5, "brain", "Train", "Train your custom model and watch accuracy improve live.",
                     "Train", lambda: self.win.goto("train")),
            StepCard(6, "video-outline", "Track", "Load any video – your objects are found and tracked.",
                     "Track video", lambda: self.win.goto("track")),
        ]
        for s in self.steps:
            g.addWidget(s)
        wf.lay.addLayout(g)
        lay.addWidget(wf)

        two = QHBoxLayout()
        two.setSpacing(14)
        self.progress_card = Card("Labelling progress")
        self.stacked = StackedBar()
        self.progress_card.add(self.stacked)
        self.progress_card.add(divider())
        self.progress_card.add(label("Objects per asset group", "SectionTitle"))
        self.group_chart = HBarChart()
        self.progress_card.add(self.group_chart)
        self.progress_card.add(label("Objects per class", "SectionTitle"))
        self.class_chart = HBarChart()
        self.progress_card.add(self.class_chart)
        two.addWidget(self.progress_card, 3)

        self.sys_card = Card("System")
        self.sys_grid = QGridLayout()
        self.sys_grid.setVerticalSpacing(8)
        self.sys_card.lay.addLayout(self.sys_grid)
        self.sys_card.add(None)
        self.model_label = label("", "Small", wrap=True)
        self.sys_card.add(label("Active model", "SectionTitle"))
        self.sys_card.add(self.model_label)
        two.addWidget(self.sys_card, 2)
        lay.addLayout(two)
        lay.addStretch(1)

    def _sys_info(self):
        while self.sys_grid.count():
            it = self.sys_grid.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        from ..ai.engine import ENGINE

        if not ENGINE.info_ready:
            self.sys_grid.addWidget(label("Detecting hardware…", "Muted"), 0, 0)
            return
        info = ENGINE.torch_info()
        rows = [
            ("Compute device", (f"GPU · {info.get('gpu')} ({info.get('backend')})" if info.get("cuda")
                                else "CPU (no usable GPU found)")),
            ("Device setting", SETTINGS.get("device", "auto")),
            ("PyTorch", info.get("torch") or "not installed"),
            ("Ultralytics", info.get("ultralytics") or "not installed"),
            ("App version", APP_VERSION),
        ]
        if info.get("vram"):
            rows.insert(1, ("GPU memory", f"{info['vram']} GB"))
        if info.get("gpu_problem"):
            rows.insert(1, ("GPU note", info["gpu_problem"]))
        for r, (k, v) in enumerate(rows):
            self.sys_grid.addWidget(label(k, "Muted"), r, 0)
            vl = label(str(v))
            vl.setWordWrap(True)
            self.sys_grid.addWidget(vl, r, 1)
        if info.get("error"):
            e = label(info["error"], wrap=True)
            e.setStyleSheet(f"color: {C['danger']};")
            self.sys_grid.addWidget(e, len(rows), 0, 1, 2)

    # ----------------------------------------------------------- refresh
    def refresh(self):
        if self.project is None:
            self.stack.setCurrentWidget(self.welcome)
            self._fill_recent()
            return
        self.stack.setCurrentWidget(self.home)
        p = self.project
        st = p.stats()
        self.header.title.setText(p.name)
        self.header.subtitle.setText(str(p.root))
        self.header.subtitle.setVisible(True)
        n = st["images"]
        ver = st["status"]["verified"]
        self.s_images.set_value(n, f"{st['status']['unlabeled']} unlabeled")
        self.s_verified.set_value(ver, f"{(100 * ver / n):.0f}% of images" if n else "")
        self.s_ann.set_value(st["annotations"], f"{st['boxes']} box · {st['polygons']} poly")
        self.s_classes.set_value(st["classes"], f"{len([g for g in st['per_group']])} asset groups")
        self.s_models.set_value(st["models"], f"{st['datasets']} dataset versions")
        self.stacked.set_items([("Verified", ver, STATUS_COLORS["verified"]),
                                ("Needs review", st["status"]["review"], STATUS_COLORS["review"]),
                                ("Unlabeled", st["status"]["unlabeled"], C["border2"])])
        self.class_chart.set_items([(c["name"], st["per_class"][i], c["color"]) for i, c in enumerate(p.classes)
                                    if st["per_class"][i] > 0 or len(p.classes) <= 12])
        from ..railway import GROUP_COLOR, GROUPS

        order = [g for g, _, _ in GROUPS]
        self.group_chart.set_items([(g, n, GROUP_COLOR.get(g, C["muted"])) for g, n in
                                    sorted(st["per_group"].items(), key=lambda x: order.index(x[0]) if x[0] in order else 99)])
        self.s_defects.set_value(st["defects"], "labelled defect objects")
        # workflow states
        labeled = st["status"]["review"] + ver
        states = [
            ("done", f"{n} images") if n else ("current", "No images yet"),
            ("done", f"{labeled} labelled") if labeled else ("current" if n else "todo", ""),
            ("done", f"{ver} verified") if ver and st["status"]["review"] == 0 and st["status"]["unlabeled"] == 0
            else (("current", f"{ver} verified · {st['status']['review']} to review") if labeled else ("todo", "")),
            ("done", f"{st['datasets']} exported") if st["datasets"] else ("current" if ver else "todo", ""),
            ("done", f"{st['models']} trained") if st["models"] else ("current" if st["datasets"] else "todo", ""),
            ("current", "Ready") if st["models"] else ("todo", ""),
        ]
        # only one 'current' – the first one
        seen_current = False
        for s, (state, text) in zip(self.steps, states):
            if state == "current":
                if seen_current:
                    state = "todo"
                seen_current = True
            s.set_state(state, text)
        self._sys_info()
        am = p.active_model
        self.model_label.setText(Path(am).name if am else "No trained model yet – finish the workflow to train one.")
