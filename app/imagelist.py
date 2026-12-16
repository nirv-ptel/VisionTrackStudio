"""Image list model + delegates (grid gallery & compact list)."""
from __future__ import annotations

from PySide6.QtCore import QAbstractListModel, QModelIndex, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QStyle, QStyledItemDelegate

from .theme import C, STATUS_COLORS, STATUS_LABELS

KeyRole = Qt.UserRole + 1


class ImageListModel(QAbstractListModel):
    def __init__(self, thumbs, parent=None):
        super().__init__(parent)
        self.thumbs = thumbs
        self.project = None
        self.keys: list[str] = []
        self.filter_status = "all"
        self.search = ""
        thumbs.thumbReady.connect(self._thumb_ready)

    def set_project(self, project):
        self.project = project
        self.reload()

    def set_filter(self, status: str | None = None, search: str | None = None):
        if status is not None:
            self.filter_status = status
        if search is not None:
            self.search = search.strip().lower()
        self.reload()

    def reload(self):
        self.beginResetModel()
        if self.project is None:
            self.keys = []
        else:
            ks = []
            for k in self.project.order:
                rec = self.project.images.get(k)
                if rec is None:
                    continue
                if self.filter_status != "all" and rec.get("status", "unlabeled") != self.filter_status:
                    continue
                if self.search and self.search not in k.lower():
                    continue
                ks.append(k)
            self.keys = ks
        self.endResetModel()

    def refresh_key(self, key: str):
        try:
            r = self.keys.index(key)
        except ValueError:
            return
        idx = self.index(r)
        self.dataChanged.emit(idx, idx)

    def _thumb_ready(self, key: str):
        self.refresh_key(key)

    def row_of(self, key: str) -> int:
        try:
            return self.keys.index(key)
        except ValueError:
            return -1

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.keys)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or index.row() >= len(self.keys):
            return None
        k = self.keys[index.row()]
        if role in (Qt.DisplayRole, KeyRole):
            return k
        if role == Qt.ToolTipRole and self.project:
            rec = self.project.images.get(k, {})
            return (f"{k}\n{rec.get('w')}×{rec.get('h')}  ·  {len(rec.get('shapes', []))} labels  ·  "
                    f"{STATUS_LABELS.get(rec.get('status', 'unlabeled'))}")
        return None


class GridDelegate(QStyledItemDelegate):
    def __init__(self, model: ImageListModel, parent=None):
        super().__init__(parent)
        self.model = model
        self.size = 170

    def sizeHint(self, option, index):
        return QSize(self.size + 12, self.size + 44)

    def paint(self, p: QPainter, opt, index):
        k = index.data(KeyRole)
        proj = self.model.project
        if proj is None or k is None:
            return
        rec = proj.images.get(k, {})
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(opt.rect).adjusted(5, 5, -5, -5)
        sel = bool(opt.state & QStyle.State_Selected)
        hov = bool(opt.state & QStyle.State_MouseOver)
        p.setPen(QPen(QColor(C["accent"]) if sel else QColor(C["border2"] if hov else C["border"]), 2 if sel else 1))
        p.setBrush(QColor(C["surface2"] if (sel or hov) else C["surface"]))
        p.drawRoundedRect(r, 10, 10)
        img_r = QRectF(r.left() + 6, r.top() + 6, r.width() - 12, r.height() - 42)
        path = QPainterPath()
        path.addRoundedRect(img_r, 7, 7)
        p.save()
        p.setClipPath(path)
        p.fillRect(img_r, QColor(C["canvas"]))
        pm = self.model.thumbs.get(k)
        if pm is not None and not pm.isNull():
            s = pm.size().scaled(img_r.size().toSize(), Qt.KeepAspectRatio)
            tr = QRectF(img_r.center().x() - s.width() / 2, img_r.center().y() - s.height() / 2, s.width(), s.height())
            p.drawPixmap(tr.toRect(), pm)
            # draw annotation outlines on the thumbnail
            w, h = rec.get("w", 1) or 1, rec.get("h", 1) or 1
            sx, sy = tr.width() / w, tr.height() / h
            for sh in rec.get("shapes", [])[:60]:
                col = QColor(proj.class_color(sh["cls"]))
                p.setPen(QPen(col, 1.5))
                col.setAlpha(50)
                p.setBrush(col)
                pts = sh["points"]
                if sh["type"] == "box":
                    (x1, y1), (x2, y2) = pts[0], pts[1]
                    p.drawRect(QRectF(tr.left() + x1 * sx, tr.top() + y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy))
                else:
                    from PySide6.QtCore import QPointF
                    from PySide6.QtGui import QPolygonF

                    p.drawPolygon(QPolygonF([QPointF(tr.left() + x * sx, tr.top() + y * sy) for x, y in pts]))
        p.restore()
        # status pill
        st = rec.get("status", "unlabeled")
        col = QColor(STATUS_COLORS.get(st, C["muted"]))
        fm = QFontMetrics(opt.font)
        n = len(rec.get("shapes", []))
        pill_txt = f"{n}" if n else ""
        pr = QRectF(img_r.right() - 30, img_r.top() + 6, 24, 18) if pill_txt else None
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 170))
        if pr:
            p.drawRoundedRect(pr, 9, 9)
            p.setPen(QColor("white"))
            p.drawText(pr, Qt.AlignCenter, pill_txt)
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawEllipse(QRectF(r.left() + 10, r.bottom() - 25, 9, 9))
        p.setPen(QColor(C["text"] if sel else C["text2"]))
        name = fm.elidedText(k, Qt.ElideMiddle, int(r.width() - 34))
        p.drawText(QRectF(r.left() + 25, r.bottom() - 32, r.width() - 30, 24), Qt.AlignVCenter | Qt.AlignLeft, name)
        p.restore()


class ListDelegate(QStyledItemDelegate):
    def __init__(self, model: ImageListModel, parent=None):
        super().__init__(parent)
        self.model = model

    def sizeHint(self, option, index):
        return QSize(200, 58)

    def paint(self, p: QPainter, opt, index):
        k = index.data(KeyRole)
        proj = self.model.project
        if proj is None or k is None:
            return
        rec = proj.images.get(k, {})
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(opt.rect).adjusted(4, 2, -4, -2)
        sel = bool(opt.state & QStyle.State_Selected)
        hov = bool(opt.state & QStyle.State_MouseOver)
        if sel or hov:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(C["accent_soft"] if sel else C["surface"]))
            p.drawRoundedRect(r, 8, 8)
        th = QRectF(r.left() + 6, r.top() + 5, 64, r.height() - 10)
        path = QPainterPath()
        path.addRoundedRect(th, 5, 5)
        p.save()
        p.setClipPath(path)
        p.fillRect(th, QColor(C["canvas"]))
        pm = self.model.thumbs.get(k)
        if pm is not None and not pm.isNull():
            s = pm.size().scaled(th.size().toSize(), Qt.KeepAspectRatioByExpanding)
            p.drawPixmap(QRect(int(th.center().x() - s.width() / 2), int(th.center().y() - s.height() / 2),
                               s.width(), s.height()), pm)
        p.restore()
        fm = QFontMetrics(opt.font)
        tx = th.right() + 10
        p.setPen(QColor("white" if sel else C["text"]))
        p.drawText(QRectF(tx, r.top() + 7, r.right() - tx - 6, 20), Qt.AlignLeft | Qt.AlignVCenter,
                   fm.elidedText(k, Qt.ElideMiddle, int(r.right() - tx - 8)))
        st = rec.get("status", "unlabeled")
        col = QColor(STATUS_COLORS.get(st, C["muted"]))
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawEllipse(QRectF(tx, r.top() + 34, 8, 8))
        p.setPen(QColor(C["muted"]))
        n = len(rec.get("shapes", []))
        p.drawText(QRectF(tx + 13, r.top() + 28, r.right() - tx - 16, 20), Qt.AlignLeft | Qt.AlignVCenter,
                   fm.elidedText(f"{STATUS_LABELS.get(st)}  ·  {n} label{'s' if n != 1 else ''}", Qt.ElideRight,
                                 int(r.right() - tx - 18)))
        p.restore()
