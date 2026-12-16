"""Dialogs: new project, class editor, shortcuts help, frame extraction."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QRadioButton, QSpinBox, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from .config import CLASS_COLORS, PROJECTS_DIR
from .project import is_project_dir
from .railway import CLASSES as RAIL_CLASSES
from .railway import GROUP_COLOR, GROUP_ICON, GROUPS, template_class_dicts
from .theme import C, icon
from .widgets import ColorButton, button, label


class TemplateTree(QTreeWidget):
    """Grouped, checkable list of railway template classes."""

    def __init__(self, existing: list[str] | None = None, parent=None):
        super().__init__(parent)
        self.setHeaderLabels(["Asset / defect class", "Shape", "Notes"])
        self.setColumnCount(3)
        self.setRootIsDecorated(True)
        self.setUniformRowHeights(True)
        self.setAlternatingRowColors(True)
        self.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.header().setSectionResizeMode(2, QHeaderView.Stretch)
        from .railway import standard_name

        existing_low = {e.lower() for e in (existing or [])} | \
            {(standard_name(e) or e).lower() for e in (existing or [])}
        self._groups = {}
        for g, col, ic in GROUPS:
            gi = QTreeWidgetItem([g, "", ""])
            gi.setIcon(0, icon(ic, col))
            gi.setFlags(gi.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsAutoTristate)
            f = gi.font(0)
            f.setBold(True)
            gi.setFont(0, f)
            self.addTopLevelItem(gi)
            self._groups[g] = gi
        for n, g, col, prompt, shape, defect, default, hint in RAIL_CLASSES:
            it = QTreeWidgetItem([n, shape, hint])
            it.setIcon(0, icon("alert-octagon-outline" if defect else "circle", col))
            it.setToolTip(0, f"AI description: {prompt}")
            it.setToolTip(2, hint)
            it.setData(0, Qt.UserRole, n)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            already = n.lower() in existing_low
            it.setCheckState(0, Qt.Checked if (default or already) else Qt.Unchecked)
            if already:
                it.setText(2, "already in project – will get group/shape info")
            self._groups[g].addChild(it)
        self.expandAll()

    def selected_names(self) -> list[str]:
        out = []
        for gi in self._groups.values():
            for k in range(gi.childCount()):
                it = gi.child(k)
                if it.checkState(0) == Qt.Checked:
                    out.append(it.data(0, Qt.UserRole))
        return out

    def set_all(self, checked: bool):
        for gi in self._groups.values():
            gi.setCheckState(0, Qt.Checked if checked else Qt.Unchecked)


class RailwayTemplateDialog(QDialog):
    """Add railway classes to an existing project."""

    def __init__(self, existing: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Railway asset classes")
        self.resize(820, 680)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 18)
        lay.setSpacing(10)
        lay.addWidget(label("Railway assets & defects", "PageTitle"))
        lay.addWidget(label("Tick the assets you want to label and track. Classes are grouped (Rails, Sleepers, Ballast, "
                            "Fasteners & Clips, Points & Crossings, OHE, Signals, Track-side, Defects). "
                            "Existing classes with the same name keep their labels.", "Muted", wrap=True))
        self.tree = TemplateTree(existing)
        lay.addWidget(self.tree, 1)
        row = QHBoxLayout()
        b1 = button("Select all")
        b1.clicked.connect(lambda: self.tree.set_all(True))
        b2 = button("Select none")
        b2.clicked.connect(lambda: self.tree.set_all(False))
        row.addWidget(b1)
        row.addWidget(b2)
        row.addStretch(1)
        lay.addLayout(row)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        _style_buttons(bb, "Add classes")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def class_dicts(self) -> list[dict]:
        return template_class_dicts(self.tree.selected_names())


def _style_buttons(bb: QDialogButtonBox, ok_text="OK"):
    ok = bb.button(QDialogButtonBox.Ok)
    if ok:
        ok.setObjectName("Primary")
        ok.setText(ok_text)
        ok.setCursor(Qt.PointingHandCursor)
    cancel = bb.button(QDialogButtonBox.Cancel)
    if cancel:
        cancel.setCursor(Qt.PointingHandCursor)


class NewProjectDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Create new project")
        self.resize(860, 760)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(26, 24, 26, 20)
        lay.setSpacing(12)
        lay.addWidget(label("Create a new project", "PageTitle"))
        lay.addWidget(label("A project keeps your images, labels, datasets, trained models and tracking results "
                            "together in one folder.", "Muted", wrap=True))
        form = QFormLayout()
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignLeft)
        self.name = QLineEdit()
        self.name.setPlaceholderText("e.g. Section ABC – km 120 to 135")
        form.addRow("Project name", self.name)
        row = QHBoxLayout()
        self.location = QLineEdit(str(PROJECTS_DIR))
        b = button("Browse…", "folder-open-outline")
        b.clicked.connect(self._browse)
        row.addWidget(self.location, 1)
        row.addWidget(b)
        w = QWidget()
        w.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        form.addRow("Location", w)
        self.desc = QLineEdit()
        self.desc.setPlaceholderText("Optional – section, division, camera setup…")
        form.addRow("Description", self.desc)
        trow = QHBoxLayout()
        self.t_rail = QRadioButton("Railway assets && defects (recommended)")
        self.t_custom = QRadioButton("Custom classes")
        self.t_rail.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.t_rail)
        grp.addButton(self.t_custom)
        trow.addWidget(self.t_rail)
        trow.addWidget(self.t_custom)
        trow.addStretch(1)
        tw = QWidget()
        tw.setLayout(trow)
        trow.setContentsMargins(0, 0, 0, 0)
        form.addRow("Template", tw)
        lay.addLayout(form)
        self.tree = TemplateTree()
        lay.addWidget(self.tree, 1)
        sel = QHBoxLayout()
        self.b_all = button("Select all")
        self.b_all.clicked.connect(lambda: self.tree.set_all(True))
        self.b_none = button("Select none")
        self.b_none.clicked.connect(lambda: self.tree.set_all(False))
        sel.addWidget(self.b_all)
        sel.addWidget(self.b_none)
        sel.addStretch(1)
        lay.addLayout(sel)
        lay.addWidget(label("Extra classes (optional, one per line):", "Small"))
        self.classes = QPlainTextEdit()
        self.classes.setPlaceholderText("e.g. trolley refuge\nwater column")
        self.classes.setFixedHeight(70)
        lay.addWidget(self.classes)
        self.path_hint = label("", "Small")
        lay.addWidget(self.path_hint)
        self.name.textChanged.connect(self._hint)
        self.location.textChanged.connect(self._hint)
        self.t_rail.toggled.connect(self._template_changed)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        _style_buttons(bb, "Create project")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self._hint()

    def _template_changed(self):
        on = self.t_rail.isChecked()
        for w in (self.tree, self.b_all, self.b_none):
            w.setVisible(on)
        self.classes.setFixedHeight(70 if on else 260)

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Choose location", self.location.text())
        if d:
            self.location.setText(d)

    def folder(self) -> Path:
        name = "".join(ch if ch.isalnum() or ch in " -_" else "_" for ch in self.name.text().strip()).strip()
        return Path(self.location.text().strip()) / (name or "Untitled")

    def _hint(self):
        self.path_hint.setText(f"Project folder: {self.folder()}")

    def class_list(self) -> list:
        """Template class dicts (railway) followed by extra class names."""
        out: list = []
        if self.t_rail.isChecked():
            out += template_class_dicts(self.tree.selected_names())
        names_low = [c["name"].lower() if isinstance(c, dict) else c.lower() for c in out]
        for ln in self.classes.toPlainText().replace(",", "\n").splitlines():
            ln = ln.strip()
            if ln and ln.lower() not in names_low:
                out.append(ln)
                names_low.append(ln.lower())
        return out

    def _accept(self):
        if not self.name.text().strip():
            QMessageBox.warning(self, "Project name", "Please enter a project name.")
            return
        f = self.folder()
        if f.exists() and any(f.iterdir()):
            if is_project_dir(f):
                QMessageBox.warning(self, "Exists", "A project already exists in this folder. Use Open Project.")
            else:
                QMessageBox.warning(self, "Folder not empty", f"The folder already exists and is not empty:\n{f}")
            return
        if not self.class_list():
            QMessageBox.warning(self, "Classes", "Select or type at least one class.")
            return
        self.accept()


class ClassDialog(QDialog):
    def __init__(self, parent=None, name="", color=None, prompt="", title="Add class", group="", shape="box",
                 defect=False):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(500)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 18)
        lay.setSpacing(12)
        lay.addWidget(label(title, "SectionTitle"))
        form = QFormLayout()
        form.setSpacing(10)
        self.name = QLineEdit(name)
        self.name.setPlaceholderText("Class name, e.g. OHE mast")
        form.addRow("Name", self.name)
        self.group = QComboBox()
        self.group.setEditable(True)
        for g, col, ic in GROUPS:
            self.group.addItem(icon(ic, col), g)
        self.group.addItem("Other")
        if group:
            i = self.group.findText(group)
            if i >= 0:
                self.group.setCurrentIndex(i)
            else:
                self.group.setEditText(group)
        else:
            self.group.setCurrentText("Other")
        form.addRow("Group", self.group)
        self.color = ColorButton(color or CLASS_COLORS[0])
        form.addRow("Colour", self.color)
        self.shape = QComboBox()
        self.shape.addItem(icon("vector-square"), "Box", "box")
        self.shape.addItem(icon("vector-polygon"), "Polygon", "polygon")
        self.shape.addItem(icon("vector-polyline"), "Line (rails, wires)", "line")
        self.shape.setCurrentIndex({"polygon": 1, "line": 2}.get(shape, 0))
        form.addRow("Preferred shape", self.shape)
        self.defect = QCheckBox("This class is a defect (red alert + defect report)")
        self.defect.setChecked(bool(defect))
        form.addRow("", self.defect)
        self.prompt = QLineEdit(prompt)
        self.prompt.setPlaceholderText("Optional – describe the object for AI (e.g. 'steel mast')")
        form.addRow("AI description", self.prompt)
        lay.addLayout(form)
        lay.addWidget(label("Tip: the AI description is used by Auto-label (text). Short, visual words work best. "
                            "For railway parts, 'Learn from my labels' or your trained model work much better.",
                            "Small", wrap=True))
        self.group.currentTextChanged.connect(lambda g: self.defect.setChecked(True) if g == "Defects" else None)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        _style_buttons(bb, "Save")
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _ok(self):
        if not self.name.text().strip():
            self.name.setFocus()
            return
        self.accept()

    def values(self):
        return self.name.text().strip(), self.color.color(), self.prompt.text().strip()

    def meta(self):
        return {"group": self.group.currentText().strip() or "Other", "shape": self.shape.currentData(),
                "defect": self.defect.isChecked()}


class ShortcutsDialog(QDialog):
    ROWS = [
        ("Tools", ""),
        ("V", "Select / edit tool"),
        ("B  or  W", "Box tool – drag, or click two corners"),
        ("P", "Polygon tool – areas (ballast, vegetation)"),
        ("L", "Line tool – rails, wires (click along the centre)"),
        ("[  ]  /  Shift + wheel", "Line width thinner / thicker"),
        ("S", "AI Magic tool (click an object or drag a box)"),
        ("M", "Magnifier on / off"),
        ("Navigation", ""),
        ("D  /  →  (Page Down)", "Next image"),
        ("A  /  ←  (Page Up)", "Previous image"),
        ("Ctrl + Enter", "Verify image & go to next"),
        ("Mouse wheel", "Zoom at cursor"),
        ("Middle drag / Space + drag", "Pan"),
        ("F", "Fit image to window"),
        ("H", "Hide / show labels"),
        ("Ctrl + S", "Save project"),
        ("Editing", ""),
        ("1 … 9", "Choose class (also changes selected label)"),
        ("Q", "Class picker (all classes, grouped)"),
        ("Click a label", "Select it – bar: class ▾ · ✓ accept AI · delete"),
        ("Ctrl + drag a label", "Move it with any tool"),
        ("Drag corners / points", "Resize / reshape (AI label is then accepted)"),
        ("Delete", "Delete selected label(s)"),
        ("Arrow keys (Shift = 10px)", "Nudge selected label"),
        ("Double-click polygon edge", "Insert a point"),
        ("Right-click", "Remove last point while drawing · menu"),
        ("Enter / double-click", "Finish polygon or line"),
        ("Esc", "Cancel drawing / deselect"),
        ("Ctrl + Z  /  Ctrl + Y", "Undo / Redo"),
        ("Ctrl + D", "Copy labels from previous image"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Keyboard shortcuts")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 18)
        lay.addWidget(label("Keyboard shortcuts", "PageTitle"))
        cols = QHBoxLayout()
        cols.setSpacing(36)
        lay.addLayout(cols)
        sections, cur = [], None
        for k, v in self.ROWS:
            if not v:
                cur = (k, [])
                sections.append(cur)
            else:
                cur[1].append((k, v))
        # two columns: Tools + Navigation | Editing
        for part in (sections[:2], sections[2:]):
            g = QGridLayout()
            g.setHorizontalSpacing(16)
            g.setVerticalSpacing(5)
            r = 0
            for title, rows in part:
                t = label(title.upper(), "NavSection")
                t.setContentsMargins(0, 8 if r else 0, 0, 0)
                g.addWidget(t, r, 0, 1, 2)
                r += 1
                for k, v in rows:
                    kl = QLabel(k)
                    kl.setStyleSheet(f"background:{C['surface3']}; border:1px solid {C['border2']}; "
                                     f"border-radius:6px; padding:2px 7px; font-family: Consolas, monospace; "
                                     f"font-size:11px;")
                    g.addWidget(kl, r, 0, Qt.AlignLeft)
                    g.addWidget(label(v, "Muted"), r, 1)
                    r += 1
            g.setRowStretch(r, 1)
            cols.addLayout(g)
        bb = QDialogButtonBox(QDialogButtonBox.Ok)
        _style_buttons(bb, "Got it")
        bb.accepted.connect(self.accept)
        lay.addWidget(bb)


# Video / 360° import dialogs live in media_dialogs.py (pinned footer, screen-sized).
from .media_dialogs import ExtractFramesDialog, Pano360Dialog  # noqa: E402,F401
