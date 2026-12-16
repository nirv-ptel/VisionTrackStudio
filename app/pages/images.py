"""Images library page: import images / folders / video frames, browse, filter, delete."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QHBoxLayout, QLineEdit, QListView,
                               QMenu, QMessageBox, QSlider, QStackedWidget, QVBoxLayout, QWidget)

from ..ai.tasks import run_task
from ..config import IMAGE_EXTS, VIDEO_EXTS
from ..dialogs import ExtractFramesDialog
from ..imagelist import GridDelegate, ImageListModel, KeyRole
from ..theme import C, icon
from ..widgets import EmptyState, PageHeader, ProgressDialog, button, label, toast
from .base import Page


class ImagesPage(Page):
    title = "Images"

    def __init__(self, win):
        super().__init__(win)
        self.setAcceptDrops(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 18, 24, 14)
        lay.setSpacing(14)
        self.header = PageHeader("Image Library", "Import the photos that contain the objects you want to track.")
        b1 = button("  Add images", "image-plus", "Primary")
        b1.clicked.connect(self.import_files)
        m = QMenu(b1)
        m.addAction(icon("image-plus"), "Add image files…", self.import_files)
        m.addAction(icon("folder-open-outline"), "Add a whole folder…", self.import_folder)
        m.addAction(icon("movie-open-outline"), "Extract frames from a video…", self.import_video)
        m.addAction(icon("panorama-sphere-outline"), "360° video → camera views…", self.import_360_video)
        m.addAction(icon("panorama-variant-outline"), "360° photos → camera views…", self.import_360_photos)
        b1.setMenu(m)
        self.header.add_action(b1)
        b360 = button("  360° video", "panorama-sphere-outline")
        b360.setToolTip("Split a 360° (equirectangular) trolley / drone video into normal camera views")
        b360.clicked.connect(self.import_360_video)
        self.header.add_action(b360)
        bv = button("  From video", "movie-open-outline")
        bv.clicked.connect(self.import_video)
        self.header.add_action(bv)
        lay.addWidget(self.header)

        bar = QHBoxLayout()
        bar.setSpacing(10)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search file name…")
        self.search.addAction(icon("magnify"), QLineEdit.LeadingPosition)
        self.search.setMaximumWidth(300)
        self.search.textChanged.connect(lambda t: self._filter())
        bar.addWidget(self.search)
        self.status = QComboBox()
        for k, t in (("all", "All images"), ("unlabeled", "Unlabeled"), ("review", "Needs review"),
                     ("verified", "Verified")):
            self.status.addItem(t, k)
        self.status.currentIndexChanged.connect(lambda _: self._filter())
        bar.addWidget(self.status)
        self.count_label = label("", "Muted")
        bar.addWidget(self.count_label)
        bar.addStretch(1)
        bar.addWidget(label("Size", "Small"))
        self.size_slider = QSlider(Qt.Horizontal)
        self.size_slider.setRange(110, 300)
        self.size_slider.setValue(170)
        self.size_slider.setFixedWidth(120)
        self.size_slider.valueChanged.connect(self._resize_thumbs)
        bar.addWidget(self.size_slider)
        self.b_open = button("  Annotate", "vector-square")
        self.b_open.clicked.connect(self._open_selected)
        bar.addWidget(self.b_open)
        self.b_del = button("  Remove", "delete-outline", "Danger")
        self.b_del.clicked.connect(self.remove_selected)
        bar.addWidget(self.b_del)
        lay.addLayout(bar)

        self.stack = QStackedWidget()
        self.model = ImageListModel(win.thumbs, self)
        self.view = QListView()
        self.view.setViewMode(QListView.IconMode)
        self.view.setResizeMode(QListView.Adjust)
        self.view.setMovement(QListView.Static)
        self.view.setUniformItemSizes(True)
        self.view.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.view.setMouseTracking(True)
        self.view.setSpacing(2)
        self.view.setModel(self.model)
        self.delegate = GridDelegate(self.model, self.view)
        self.view.setItemDelegate(self.delegate)
        self.view.setStyleSheet(f"QListView {{ background: {C['bg']}; }}")
        self.view.doubleClicked.connect(lambda idx: self.win.goto("annotate", key=idx.data(KeyRole)))
        self.view.setContextMenuPolicy(Qt.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._context)
        self.empty = EmptyState("image-multiple-outline", "No images yet",
                                "Drag & drop images or a folder here, or use the buttons above. "
                                "Tip: 50–300 varied photos per object give good results.")
        eb = button("  Add images", "image-plus", "Primary")
        eb.clicked.connect(self.import_files)
        self.empty.button_row.addWidget(eb)
        eb3 = button("  360° video", "panorama-sphere-outline")
        eb3.clicked.connect(self.import_360_video)
        self.empty.button_row.addWidget(eb3)
        eb2 = button("  Extract from video", "movie-open-outline")
        eb2.clicked.connect(self.import_video)
        self.empty.button_row.addWidget(eb2)
        self.stack.addWidget(self.view)
        self.stack.addWidget(self.empty)
        lay.addWidget(self.stack, 1)

    # ------------------------------------------------------------------
    def set_project(self, project):
        self.project = project
        self.model.set_project(project)
        self.refresh()

    def refresh(self):
        if self.project is None:
            return
        self.model.reload()
        n = len(self.project.order)
        self.stack.setCurrentWidget(self.empty if n == 0 else self.view)
        st = self.project.stats()["status"]
        self.header.subtitle.setText(f"{n} images  ·  {st['verified']} verified  ·  {st['review']} need review  ·  "
                                     f"{st['unlabeled']} unlabeled")
        self._update_count()

    def on_navigate(self, action=None, **kw):
        if action == "import":
            self.import_files()

    def _filter(self):
        self.model.set_filter(self.status.currentData(), self.search.text())
        self._update_count()

    def _update_count(self):
        self.count_label.setText(f"{len(self.model.keys)} shown")

    def _resize_thumbs(self, v):
        self.delegate.size = v
        self.view.doItemsLayout()

    def selected_keys(self) -> list[str]:
        return [i.data(KeyRole) for i in self.view.selectionModel().selectedIndexes()]

    def _open_selected(self):
        ks = self.selected_keys()
        self.win.goto("annotate", key=ks[0] if ks else None)

    def _context(self, pos):
        ks = self.selected_keys()
        if not ks:
            return
        m = QMenu(self)
        m.addAction(icon("vector-square"), "Open in annotator", lambda: self.win.goto("annotate", key=ks[0]))
        m.addAction(icon("check-decagram"), f"Mark {len(ks)} as verified", lambda: self._set_status(ks, "verified"))
        m.addAction(icon("progress-check"), f"Mark {len(ks)} as needs review", lambda: self._set_status(ks, "review"))
        m.addAction(icon("broom"), f"Clear labels of {len(ks)}", lambda: self._clear(ks))
        m.addSeparator()
        m.addAction(icon("delete-outline", C["danger"]), f"Remove {len(ks)} image(s)", self.remove_selected)
        m.exec(self.view.viewport().mapToGlobal(pos))

    def _set_status(self, keys, status):
        for k in keys:
            if status == "review" and not self.project.images[k].get("shapes"):
                self.project.images[k]["status"] = "unlabeled"
            else:
                self.project.set_status(k, status)
        self.project.mark_dirty()
        self.refresh()
        self.win.project_changed()

    def _clear(self, keys):
        if QMessageBox.question(self, "Clear labels", f"Remove all labels from {len(keys)} image(s)?") != QMessageBox.Yes:
            return
        for k in keys:
            self.project.set_shapes(k, [], status="unlabeled")
        self.refresh()

    # ------------------------------------------------------------ import
    def import_files(self):
        if self.project is None:
            return
        exts = " ".join("*" + e for e in sorted(IMAGE_EXTS))
        files, _ = QFileDialog.getOpenFileNames(self, "Add images", "", f"Images ({exts})")
        if files:
            self._import(files)

    def import_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Add all images from folder")
        if d:
            files = [str(p) for p in sorted(Path(d).rglob("*")) if p.suffix.lower() in IMAGE_EXTS]
            if not files:
                toast("No images found in that folder", "warning")
                return
            self._import(files)

    def _import(self, files):
        dlg = ProgressDialog("Importing images", self)
        proj = self.project

        def job(ctx):
            return proj.add_images(files, progress=lambda i, n, name: ctx.report(i, n, f"Copying {name}"))

        def done(res):
            dlg.accept()
            self.refresh()
            self.win.project_changed()
            if res:
                toast(f"Added {len(res)} images", "success")
                proj.save()

        def err(msg):
            dlg.accept()
            QMessageBox.critical(self, "Import failed", msg)

        t = run_task(job, done, err, dlg.update_progress, parent=self)
        dlg.cancelled.connect(t.cancel)
        dlg.exec()

    def import_video(self):
        if self.project is None:
            return
        exts = " ".join("*" + e for e in sorted(VIDEO_EXTS))
        f, _ = QFileDialog.getOpenFileName(self, "Choose video", "", f"Videos ({exts})")
        if not f:
            return
        import cv2

        cap = cv2.VideoCapture(f)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if n <= 0:
            QMessageBox.warning(self, "Video", "Could not read this video.")
            return
        d = ExtractFramesDialog(f, fps, n, self)
        if not d.exec():
            return
        every, maxn, skip = d.every.value(), d.maxn.value(), d.skip_similar.isChecked()
        proj = self.project
        dlg = ProgressDialog("Extracting frames", self)

        def job(ctx):
            import cv2
            import numpy as np

            cap = cv2.VideoCapture(f)
            step = max(1, int(round(every * fps)))
            stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in Path(f).stem)[:40]
            keys = []
            prev = None
            idx = 0
            target = min(maxn, n // step + 1)
            while len(keys) < maxn:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok:
                    break
                small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32)
                if skip and prev is not None and np.abs(small - prev).mean() < 4.0:
                    idx += step
                    continue
                prev = small
                name = f"{stem}_f{idx:06d}.jpg"
                out = proj.images_dir / name
                ok2, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
                if ok2:
                    buf.tofile(str(out))
                    k = proj.register_image_file(out)
                    if k:
                        keys.append(k)
                ctx.report(len(keys), target, f"Frame {idx} → {name}")
                idx += step
                if idx >= n:
                    break
            cap.release()
            return keys

        def done(res):
            dlg.accept()
            self.refresh()
            self.win.project_changed()
            if res:
                toast(f"Extracted {len(res)} frames", "success")
                proj.save()
            elif res is not None:
                toast("No new frames – these frames are already in the project", "info")

        def err(msg):
            dlg.accept()
            QMessageBox.critical(self, "Extraction failed", msg)

        t = run_task(job, done, err, dlg.update_progress, parent=self)
        dlg.cancelled.connect(t.cancel)
        dlg.exec()

    # ---------------------------------------------------------------- 360°
    def import_360_video(self):
        if self.project is None:
            return
        exts = " ".join("*" + e for e in sorted(VIDEO_EXTS))
        f, _ = QFileDialog.getOpenFileName(self, "Choose 360° video (equirectangular MP4)", "", f"Videos ({exts})")
        if not f:
            return
        import cv2

        cap = cv2.VideoCapture(f)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, first = cap.read()
        cap.release()
        if not ok:
            QMessageBox.warning(self, "360° video", "Could not read this video.\n\nInsta360 .insv files must first be "
                                                   "exported as a 360° MP4 (equirectangular) from Insta360 Studio.")
            return
        from ..ai.pano import is_equirect

        if not is_equirect(first.shape[1], first.shape[0]):
            r = QMessageBox.question(self, "Not 360°?", f"This video is {first.shape[1]}×{first.shape[0]} – a 360° "
                                                        f"equirectangular video is normally 2:1 (e.g. 5760×2880).\n\n"
                                                        f"Continue anyway?")
            if r != QMessageBox.Yes:
                return
        from ..dialogs import Pano360Dialog

        d = Pano360Dialog(first, True, fps, n, parent=self, source_name=Path(f).name)
        if not d.exec():
            return
        views, (vw, vh), yaw = d.views(), d.out_size.currentData(), d.yaw.value()
        every, maxn, skip = d.every.value(), d.maxn.value(), d.skip.isChecked()
        proj = self.project
        dlg = ProgressDialog("Extracting 360° views", self)

        def job(ctx):
            import cv2
            import numpy as np

            from ..ai.pano import PanoViews

            pv = PanoViews(views, vw, vh, yaw)
            cap = cv2.VideoCapture(f)
            step = max(1, int(round(every * fps)))
            stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in Path(f).stem)[:40]
            keys, prev, idx, taken = [], None, 0, 0
            target = min(maxn, n // step + 1)
            while taken < maxn:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok:
                    break
                small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 32)).astype(np.float32)
                if skip and prev is not None and np.abs(small - prev).mean() < 3.0:
                    idx += step
                    continue
                prev = small
                for v, img in zip(pv.views, pv.render(frame)):
                    out = proj.images_dir / f"{stem}_{v}_f{idx:06d}.jpg"
                    ok2, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 93])
                    if ok2:
                        buf.tofile(str(out))
                        k = proj.register_image_file(out)
                        if k:
                            keys.append(k)
                taken += 1
                ctx.report(taken, target, f"Frame {idx}: {len(pv.views)} views")
                idx += step
                if n and idx >= n:
                    break
            cap.release()
            return keys

        self._run_import_job(job, dlg, "views")

    def import_360_photos(self):
        if self.project is None:
            return
        exts = " ".join("*" + e for e in sorted(IMAGE_EXTS))
        files, _ = QFileDialog.getOpenFileNames(self, "Choose 360° photos (equirectangular)", "", f"Images ({exts})")
        if not files:
            return
        import cv2
        import numpy as np

        first = cv2.imdecode(np.fromfile(files[0], dtype=np.uint8), cv2.IMREAD_COLOR)
        if first is None:
            QMessageBox.warning(self, "360° photos", "Could not read the first photo.")
            return
        from ..dialogs import Pano360Dialog

        d = Pano360Dialog(first, False, n_files=len(files), parent=self, source_name=Path(files[0]).name)
        if not d.exec():
            return
        views, (vw, vh), yaw = d.views(), d.out_size.currentData(), d.yaw.value()
        proj = self.project
        dlg = ProgressDialog("Splitting 360° photos", self)

        def job(ctx):
            import cv2
            import numpy as np

            from ..ai.pano import PanoViews

            pv = PanoViews(views, vw, vh, yaw)
            keys = []
            for i, fp in enumerate(files):
                ctx.report(i, len(files), Path(fp).name)
                img = cv2.imdecode(np.fromfile(fp, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in Path(fp).stem)[:40]
                for v, im in zip(pv.views, pv.render(img)):
                    out = proj.images_dir / f"{stem}_{v}.jpg"
                    ok2, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 93])
                    if ok2:
                        buf.tofile(str(out))
                        k = proj.register_image_file(out)
                        if k:
                            keys.append(k)
            return keys

        self._run_import_job(job, dlg, "views")

    def _run_import_job(self, job, dlg, what="images"):
        proj = self.project

        def done(res):
            dlg.accept()
            self.refresh()
            self.win.project_changed()
            if res:
                toast(f"Added {len(res)} {what}", "success")
                proj.save()
            elif res is not None:
                toast("Nothing new was added (already in the project?)", "info")

        def err(msg):
            dlg.accept()
            QMessageBox.critical(self, "Import failed", msg)

        t = run_task(job, done, err, dlg.update_progress, parent=self)
        dlg.cancelled.connect(t.cancel)
        dlg.exec()

    def remove_selected(self):
        ks = self.selected_keys()
        if not ks:
            toast("Select images first (click, Ctrl+click, Shift+click)", "info")
            return
        r = QMessageBox.question(self, "Remove images", f"Remove {len(ks)} image(s) and their labels from the project?\n"
                                                        "The image files in the project folder will be deleted.")
        if r != QMessageBox.Yes:
            return
        self.project.remove_images(ks)
        self.project.save()
        self.refresh()
        self.win.project_changed()
        toast(f"Removed {len(ks)} images", "success")

    # ---------------------------------------------------------- drag&drop
    def dragEnterEvent(self, e):
        if self.project is not None and e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        files = []
        vids = []
        for u in e.mimeData().urls():
            p = Path(u.toLocalFile())
            if p.is_dir():
                files += [str(x) for x in sorted(p.rglob("*")) if x.suffix.lower() in IMAGE_EXTS]
            elif p.suffix.lower() in IMAGE_EXTS:
                files.append(str(p))
            elif p.suffix.lower() in VIDEO_EXTS:
                vids.append(str(p))
        if files:
            self._import(files)
        elif vids:
            toast("Use 'From video' to extract frames from a video", "info")
