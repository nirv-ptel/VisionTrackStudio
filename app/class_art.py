"""Reference drawings for the railway classes.

Every template class gets a small technical drawing: the scene is drawn in muted greys, the object of the class
is drawn in the class colour, and a dashed guide shows how the label should be drawn on a photo
(box / polygon / line). The drawings are painted with QPainter, so they are sharp at any size and need no
image files.

paint_reference(painter, rect, class_name, colour) -> bool   (False = no drawing for this class)
"""
from __future__ import annotations

import math
import random

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPixmap, QPolygonF

from .railway import standard_name

VW, VH = 320.0, 200.0      # virtual canvas (16:10)

# muted scene palette
SKY = QColor("#1A222E")
SKY2 = QColor("#212B39")
GROUND = QColor("#2B2822")
SHOULDER = QColor("#35322B")
BALLAST = QColor("#3B3C42")
STONE = QColor("#4C4D55")
SLEEPER = QColor("#6E717B")
SLEEPER_EDGE = QColor("#575A63")
RAIL = QColor("#A3ACBA")
RAIL_DARK = QColor("#6F7785")
STEEL = QColor("#7F8796")
CONCRETE = QColor("#8A8C90")
DARK = QColor("#252A33")
WIRE = QColor("#8C94A3")
GREEN = QColor("#3E5A34")

# class → (scene, element key, variant)
ART = {
    "Rail": ("track", "rail", None),
    "Fish plate joint": ("seat", "fishplate", None),
    "Welded joint": ("seat", "weld", None),
    "Insulated rail joint": ("seat", "gij", None),
    "PSC sleeper": ("track", "sleeper", None),
    "Wooden sleeper": ("track", "sleeper", "wood"),
    "Steel sleeper": ("track", "sleeper", "steel"),
    "Ballast bed": ("track", "ballast", None),
    "Ballast shoulder": ("track", "shoulder", None),
    "ERC clip": ("seat", "clip", None),
    "GFN liner": ("seat", "liner", None),
    "Rubber pad": ("seat", "pad", None),
    "Fish bolt": ("seat", "bolt", None),
    "Tongue rail": ("turnout", "tongue", None),
    "Crossing nose": ("turnout", "crossing", None),
    "Check rail": ("turnout", "check", None),
    "Point machine": ("turnout", "machine", None),
    "Stretcher bar": ("turnout", "stretcher", None),
    "OHE mast": ("track", "mast", None),
    "Mast foundation": ("track", "foundation", None),
    "Cantilever": ("track", "cantilever", None),
    "OHE insulator": ("track", "insulator", None),
    "OHE wire": ("track", "wire", None),
    "OHE portal": ("track", "portal", "portal"),
    "Mast number plate": ("track", "plate", None),
    "Anchor wire": ("track", "anchor", None),
    "Colour light signal": ("track", "signal_head", None),
    "Signal post": ("track", "signal_post", None),
    "Location box": ("track", "locbox", None),
    "Axle counter": ("seat", "axle", None),
    "Sign board": ("track", "board", None),
    "Km post": ("track", "kmpost", None),
    "LC gate": ("track", "gate", "gate"),
    "Cable marker": ("track", "marker", None),
    "Missing ERC clip": ("seat", "missing", None),
    "Cracked sleeper": ("seat", "crack", None),
    "Ballast deficiency": ("track", "deficiency", "deficiency"),
    "Vegetation on track": ("track", "vegetation", "vegetation"),
    "Joint gap": ("seat", "gap", None),
    "Broken insulator": ("track", "broken_ins", "broken"),
    "Foreign object": ("track", "object", "object"),
}

SHAPE_OF = {}   # filled lazily from railway template


def has_art(name: str) -> bool:
    std = standard_name(name) or name
    return std in ART


def _shape(name: str) -> str:
    from .railway import template

    t = template(name)
    return t["shape"] if t else "box"


# ===================================================================== painter helper
class _Art:
    def __init__(self, p: QPainter, key: str, colour: QColor):
        self.p = p
        self.key = key
        self.col = QColor(colour)
        self.guides: list[tuple[str, object]] = []    # ("box", QRectF) / ("poly", QPolygonF) / ("line", [pts], w)

    def hl(self, k: str) -> bool:
        return k == self.key

    def fill(self, k: str, base: QColor) -> QColor:
        if self.hl(k):
            c = QColor(self.col)
            return c
        return base

    def poly(self, pts, brush: QColor, pen: QColor | None = None, w: float = 0.8):
        self.p.setBrush(brush)
        self.p.setPen(QPen(pen, w) if pen is not None else Qt.NoPen)
        self.p.drawPolygon(QPolygonF([QPointF(*q) for q in pts]))

    def rect(self, r: QRectF, brush: QColor, pen: QColor | None = None, w: float = 0.8, radius: float = 0):
        self.p.setBrush(brush)
        self.p.setPen(QPen(pen, w) if pen is not None else Qt.NoPen)
        if radius:
            self.p.drawRoundedRect(r, radius, radius)
        else:
            self.p.drawRect(r)

    def line(self, a, b, col: QColor, w: float = 1.0, style=Qt.SolidLine):
        pen = QPen(col, w, style)
        pen.setCapStyle(Qt.RoundCap)
        self.p.setPen(pen)
        self.p.drawLine(QPointF(*a), QPointF(*b))

    def guide_box(self, r: QRectF, pad: float = 1.5):
        self.guides.append(("box", r.adjusted(-pad, -pad, pad, pad)))

    def guide_poly(self, pts):
        self.guides.append(("poly", QPolygonF([QPointF(*q) for q in pts])))

    def guide_line(self, pts, w: float = 3):
        self.guides.append(("line", [QPointF(*q) for q in pts], w))


# ===================================================================== scenes
def _track(a: _Art, variant):
    p = a.p
    rnd = random.Random(7)
    hz = 78.0
    vp = 160.0
    # sky + ground
    a.rect(QRectF(0, 0, VW, hz), SKY)
    a.rect(QRectF(0, hz * 0.55, VW, hz * 0.45), SKY2)
    a.rect(QRectF(0, hz, VW, VH - hz), GROUND)
    # far tree line
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#2A3328"))
    for i in range(26):
        x = i * 13 + rnd.uniform(-3, 3)
        if 140 < x < 180:
            continue
        p.drawEllipse(QPointF(x, hz - 1), rnd.uniform(5, 9), rnd.uniform(2.5, 4.5))

    def X(off, t):          # lateral offset (at t=1) → screen x at depth t
        return vp + off * t

    def Y(t):
        return hz + 122 * t

    # shoulder + ballast
    sh = [(X(-150, 1.05), Y(1.05)), (X(150, 1.05), Y(1.05)), (vp + 4, hz), (vp - 4, hz)]
    a.poly(sh, a.fill("shoulder", SHOULDER))
    bal = [(X(-95, 1.05), Y(1.05)), (X(95, 1.05), Y(1.05)), (vp + 2.4, hz), (vp - 2.4, hz)]
    a.poly(bal, a.fill("ballast", BALLAST))
    if a.hl("shoulder"):
        a.guide_poly([(X(-150, 1.0), Y(1.0)), (X(-95, 1.0), Y(1.0)), (vp - 2.4, hz + 1), (vp - 4, hz + 1)])
    if a.hl("ballast"):
        a.guide_poly([(X(-95, 1.0), Y(1.0)), (X(95, 1.0), Y(1.0)), (X(95, 0.2), Y(0.2)), (X(-95, 0.2), Y(0.2))])
    # stone texture
    p.setPen(Qt.NoPen)
    st = QColor(a.fill("ballast", STONE))
    st = st.lighter(125) if a.hl("ballast") else st
    p.setBrush(st)
    for _ in range(420):
        t = rnd.uniform(0.08, 1.0) ** 0.8
        off = rnd.uniform(-92, 92)
        r = 1.1 * t + 0.2
        p.drawEllipse(QPointF(X(off, t), Y(t)), r, r * 0.7)

    # defect overlays on ballast
    if variant == "deficiency":
        pts = [(X(-80, 0.62), Y(0.62)), (X(-30, 0.66), Y(0.66)), (X(-24, 0.48), Y(0.48)), (X(-70, 0.44), Y(0.44))]
        a.poly(pts, a.fill("deficiency", QColor("#4A3B2A")))
        a.guide_poly(pts)
    if variant == "vegetation":
        p.setBrush(a.fill("vegetation", GREEN))
        blob = []
        for k in range(14):
            ang = k / 14 * math.tau
            rr = 1 + 0.25 * math.sin(k * 2.3)
            blob.append((X(55, 0.7) + 30 * rr * math.cos(ang), Y(0.7) + 10 * rr * math.sin(ang)))
        a.poly(blob, a.fill("vegetation", GREEN))
        p.setPen(QPen(a.fill("vegetation", GREEN).lighter(130), 0.8))
        for k in range(18):
            bx = X(55, 0.7) + rnd.uniform(-26, 26)
            by = Y(0.7) + rnd.uniform(-3, 4)
            p.drawLine(QPointF(bx, by), QPointF(bx + rnd.uniform(-2, 2), by - rnd.uniform(3, 7)))
        a.guide_poly(blob)

    # sleepers
    sl = SLEEPER
    if variant == "wood":
        sl = QColor("#6B5844")
    elif variant == "steel":
        sl = QColor("#596273")
    ts = [1 / (1 + 0.36 * k) for k in range(16)]
    seats = []
    for k, t in enumerate(ts):
        y = Y(t)
        hw = 74 * t
        th = 7.5 * t + 0.4
        r = QRectF(X(-hw / t, t), y - th, 2 * hw, th)
        c = a.fill("sleeper", sl)
        a.rect(r, c, SLEEPER_EDGE if not a.hl("sleeper") else c.darker(130), 0.6)
        if a.hl("sleeper") and k < 4:
            a.guide_box(r)
        seats.append((t, y, th))
    # rails
    for off in (-50, 50):
        for t0, t1 in ((1.05, 0.0),):
            w0, w1 = 3.4, 0.25
            pts = [(X(off, t0) - w0, Y(t0)), (X(off, t0) + w0, Y(t0)), (X(off, t1) + w1, Y(t1)), (X(off, t1) - w1, Y(t1))]
            a.poly(pts, a.fill("rail", RAIL_DARK))
            hpts = [(X(off, t0) - w0 * 0.45, Y(t0)), (X(off, t0) + w0 * 0.45, Y(t0)), (X(off, t1), Y(t1))]
            a.poly(hpts, a.fill("rail", RAIL).lighter(115) if a.hl("rail") else RAIL)
        if a.hl("rail") and off < 0:
            a.guide_line([(X(off, 1.0), Y(1.0)), (X(off, 0.55), Y(0.55)), (X(off, 0.25), Y(0.25)),
                          (X(off, 0.08), Y(0.08))], 6)
    # clips at the near seats
    for t, y, th in seats[:5]:
        for off in (-50, 50):
            for s in (-1, 1):
                cx = X(off, t) + s * 6 * t
                c = QRectF(cx - 2.6 * t, y - th * 0.85, 5.2 * t, th * 0.7)
                a.rect(c, QColor("#5F8C99"), None)

    # foreign object (bag on the track)
    if variant == "object":
        r = QRectF(X(10, 0.5) - 9, Y(0.5) - 7, 18, 7)
        a.rect(r, a.fill("object", QColor("#8C7A2E")), None, radius=2.5)
        a.guide_box(r, 2)

    # ---------- LC gate variant: road band + boom
    if variant == "gate":
        t = 0.42
        road = [(0, Y(t) - 9), (VW, Y(t) - 9), (VW, Y(t) + 4), (0, Y(t) + 4)]
        a.poly(road, QColor("#3A3936"))
        post = QRectF(36, Y(t) - 30, 4, 30)
        a.rect(post, a.fill("gate", QColor("#9A9A9A")))
        boom = [(38, Y(t) - 28), (128, Y(t) - 28), (128, Y(t) - 25), (38, Y(t) - 25)]
        a.poly(boom, a.fill("gate", QColor("#B8B8B8")))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#A33A3A") if not a.hl("gate") else QColor("#FFFFFF"))
        for i in range(5):
            p.drawRect(QRectF(46 + i * 17, Y(t) - 28, 7, 3))
        if a.hl("gate"):
            a.guide_box(QRectF(34, Y(t) - 31, 96, 32))

    # ---------- right side: OHE masts
    def mast(x, base, top, w, near):
        foot = QRectF(x - w * 2, base - w * 1.1, w * 4, w * 1.4)
        if near:
            a.rect(foot, a.fill("foundation", CONCRETE), QColor("#6E7074"), 0.6)
            if a.hl("foundation"):
                a.guide_box(foot)
        m = QRectF(x - w / 2, top, w, base - top - w * 0.9)
        a.rect(m, a.fill("mast", STEEL), QColor("#626A78") if not a.hl("mast") else None, 0.6)
        # lattice ticks
        p.setPen(QPen(QColor(0, 0, 0, 60), 0.6))
        yy = top + 4
        while yy < base - w:
            p.drawLine(QPointF(x - w / 2, yy), QPointF(x + w / 2, yy + 3))
            yy += 6
        if near and a.hl("mast"):
            a.guide_box(QRectF(x - w * 2, top, w * 4, base - top + w * 0.3))
        return m

    mx, mb, mt = 262.0, 150.0, 22.0
    if variant != "portal":
        mast(214, 112, 52, 2.6, False)
        mast(mx, mb, mt, 6.0, True)
        # number plate
        pl = QRectF(mx - 2.4, 98, 4.8, 12)
        a.rect(pl, a.fill("plate", QColor("#C9A227")), None)
        if a.hl("plate"):
            a.guide_box(pl, 2)
        # cantilever (tube + stay) towards the track
        cy = 40.0
        col = a.fill("cantilever", STEEL)
        a.line((mx - 3, cy), (170, cy + 6), col, 2.0)
        a.line((mx - 3, cy - 12), (190, cy + 4.5), col, 1.4)
        a.line((176, cy + 5.6), (176, cy + 13), col, 1.2)
        if a.hl("cantilever"):
            a.guide_box(QRectF(168, cy - 14, mx - 168, 29))
        # insulators near the mast
        for (ix, iy) in ((mx - 12, cy + 0.6), (mx - 12, cy - 11.4)):
            ic = a.fill("insulator", QColor("#8A6A4F"))
            if variant == "broken" and iy > cy - 5:
                ic = a.fill("broken_ins", QColor("#8A6A4F"))
            p.setPen(Qt.NoPen)
            p.setBrush(ic)
            for k in range(5):
                p.drawEllipse(QPointF(ix + k * 2.4, iy + k * 0.15), 1.3, 3.4)
            r = QRectF(ix - 2.8, iy - 4.4, 14.5, 9)
            if a.hl("insulator") and iy > cy - 5:
                a.guide_box(r, 1)
            if variant == "broken" and iy > cy - 5:
                a.line((ix + 2, iy - 4), (ix + 6, iy + 4), QColor("#F5F5F5"), 1.1)
                if a.hl("broken_ins"):
                    a.guide_box(r, 1)
        # anchor wire from the far mast
        if variant is None or a.hl("anchor"):
            a.line((214, 56), (236, 118), a.fill("anchor", WIRE), 1.0 if a.hl("anchor") else 0.6)
            if a.hl("anchor"):
                a.guide_line([(214, 56), (236, 118)], 4)
            a.rect(QRectF(233, 116, 6, 3), QColor("#77797D"))
    else:
        # portal across the tracks
        col = a.fill("portal", STEEL)
        a.rect(QRectF(70, 26, 6, 132), col)
        a.rect(QRectF(246, 26, 6, 132), col)
        a.rect(QRectF(66, 22, 190, 8), col)
        p.setPen(QPen(QColor(0, 0, 0, 70), 0.6))
        for x in range(70, 252, 8):
            p.drawLine(QPointF(x, 22), QPointF(x + 5, 30))
        a.guide_box(QRectF(64, 20, 194, 140))
    # wires (contact + catenary) above the track
    wcol = a.fill("wire", WIRE)
    a.line((vp + 1, hz - 4), (178, 0), wcol, 1.2 if a.hl("wire") else 0.7)
    a.line((vp + 1, hz - 7), (200, 0), wcol, 1.0 if a.hl("wire") else 0.6)
    p.setPen(QPen(wcol, 0.5))
    for k in range(5):
        tx = vp + 1 + (178 - vp - 1) * (k + 1) / 6
        ty = (hz - 4) * (1 - (k + 1) / 6)
        bx = vp + 1 + (200 - vp - 1) * (k + 1) / 6
        by = (hz - 7) * (1 - (k + 1) / 6)
        p.drawLine(QPointF(tx, ty), QPointF(bx, by))
    if a.hl("wire"):
        a.guide_line([(vp + 1, hz - 4), (170, 38), (178, 0)], 4)

    # ---------- left side: signal, location box, km post, marker, sign board
    sx, sb, stp = 92.0, 128.0, 44.0
    pc = a.fill("signal_post", QColor("#8C929C"))
    a.rect(QRectF(sx - 1.6, stp, 3.2, sb - stp), pc)
    p.setPen(QPen(pc.darker(120), 0.5))
    for yy in range(int(stp + 8), int(sb), 5):          # ladder rungs
        p.drawLine(QPointF(sx + 2.5, yy), QPointF(sx + 6, yy))
    p.drawLine(QPointF(sx + 2.5, stp + 6), QPointF(sx + 2.5, sb))
    p.drawLine(QPointF(sx + 6, stp + 6), QPointF(sx + 6, sb))
    head = QRectF(sx - 6, stp - 22, 12, 24)
    a.rect(head, a.fill("signal_head", DARK), QColor("#11141A"), 0.6, radius=2)
    lamps = (QColor("#7A2B2B"), QColor("#7A6A2B"), QColor("#2B6A3E"))
    if a.hl("signal_head"):
        lamps = (QColor("#FF5A5A"), QColor("#FFD25A"), QColor("#5AFF8C"))
    p.setPen(Qt.NoPen)
    for i, lc in enumerate(lamps):
        p.setBrush(lc)
        p.drawEllipse(QPointF(sx, stp - 17 + i * 7), 2.4, 2.4)
    if a.hl("signal_head"):
        a.guide_box(head)
    if a.hl("signal_post"):
        a.guide_box(QRectF(sx - 7, stp - 23, 14, sb - stp + 24))
    lb = QRectF(26, 128, 30, 26)
    a.rect(lb, a.fill("locbox", QColor("#8D9198")), QColor("#6A6E75"), 0.6)
    p.setPen(QPen(QColor(0, 0, 0, 70), 0.6))
    p.drawLine(QPointF(41, 130), QPointF(41, 152))
    a.rect(QRectF(24, 125, 34, 4), a.fill("locbox", QColor("#9EA2A9")))
    if a.hl("locbox"):
        a.guide_box(QRectF(24, 125, 34, 29))
    kp = QRectF(66, 160, 6, 13)
    a.rect(kp, a.fill("kmpost", QColor("#C8C8C2")), None, radius=1.5)
    if a.hl("kmpost"):
        a.guide_box(kp, 2)
    mk = QRectF(40, 182, 9, 5)
    a.rect(mk, a.fill("marker", QColor("#A8A8A2")), None)
    if a.hl("marker"):
        a.guide_box(mk, 2)
    bp = QRectF(296, 112, 2, 30)
    a.rect(bp, QColor("#7E848E"))
    bd = QRectF(284, 104, 26, 13)
    a.rect(bd, a.fill("board", QColor("#B79B2C")), QColor("#2A2A2A"), 0.6)
    p.setPen(QPen(QColor("#2A2A2A"), 0.9))
    p.drawLine(QPointF(bd.left() + 5, bd.center().y()), QPointF(bd.right() - 5, bd.center().y()))
    if a.hl("board"):
        a.guide_box(QRectF(283, 103, 28, 40))


def _seat(a: _Art, variant):
    """Top view of the rail seats: sleepers, two rails, clips, joint."""
    p = a.p
    rnd = random.Random(3)
    a.rect(QRectF(0, 0, VW, VH), BALLAST)
    p.setPen(Qt.NoPen)
    p.setBrush(STONE)
    for _ in range(520):
        r = rnd.uniform(1.2, 2.6)
        p.drawEllipse(QPointF(rnd.uniform(0, VW), rnd.uniform(0, VH)), r, r * 0.75)
    sleepers = [QRectF(14, 14, 292, 34), QRectF(14, 84, 292, 34), QRectF(14, 154, 292, 34)]
    for i, r in enumerate(sleepers):
        a.rect(r, SLEEPER, SLEEPER_EDGE, 0.8, radius=2)
    # crack on the third sleeper
    crack = [(150, 154), (156, 162), (151, 170), (159, 178), (154, 188)]
    path = QPainterPath(QPointF(*crack[0]))
    for q in crack[1:]:
        path.lineTo(QPointF(*q))
    p.setPen(QPen(a.fill("crack", QColor("#2F3138")), 1.6 if a.hl("crack") else 1.1))
    p.setBrush(Qt.NoBrush)
    p.drawPath(path)
    if a.hl("crack"):
        a.rect(sleepers[2], QColor(a.col.red(), a.col.green(), a.col.blue(), 50))
        a.guide_box(sleepers[2])
    rails = (88.0, 222.0)
    # pads (visible edge under the rail foot)
    for rx in rails:
        for r in sleepers:
            pad = QRectF(rx - 15, r.top() - 1.5, 30, r.height() + 3)
            a.rect(pad, a.fill("pad", QColor("#202226")))
            if a.hl("pad") and r is sleepers[0] and rx == rails[0]:
                a.guide_box(pad)
    # rails: foot + head; the right rail has a joint between sleeper 1 and 2
    for rx in rails:
        a.rect(QRectF(rx - 11, 0, 22, VH), a.fill("rail_", RAIL_DARK))
        a.rect(QRectF(rx - 4.5, 0, 9, VH), RAIL)
    # liners + clips at every seat
    for rx in rails:
        for r in sleepers:
            for s in (-1, 1):
                missing = (rx == rails[0] and r is sleepers[1] and s == 1)
                lx = rx + s * 13.5
                ln = QRectF(lx - 3, r.center().y() - 7, 6, 14)
                a.rect(ln, a.fill("liner", QColor("#1C1D21")))
                if a.hl("liner") and r is sleepers[0] and rx == rails[0] and s == -1:
                    a.guide_box(ln, 1.5)
                cx = rx + s * 21
                cy = r.center().y()
                if missing:
                    p.setPen(QPen(a.fill("missing", QColor("#55585F")), 1.0, Qt.DashLine))
                    p.setBrush(Qt.NoBrush)
                    p.drawEllipse(QPointF(cx, cy), 8, 6)
                    if a.hl("missing"):
                        a.guide_box(QRectF(cx - 12, cy - 10, 24, 20))
                    continue
                path = QPainterPath()
                path.moveTo(cx + s * 7, cy - 5)
                path.cubicTo(cx - s * 2, cy - 9, cx - s * 9, cy - 3, cx - s * 5, cy)
                path.cubicTo(cx - s * 9, cy + 3, cx - s * 2, cy + 9, cx + s * 7, cy + 5)
                pen = QPen(a.fill("clip", QColor("#6E9BA8")), 3.2)
                pen.setCapStyle(Qt.RoundCap)
                p.setPen(pen)
                p.setBrush(Qt.NoBrush)
                p.drawPath(path)
                if a.hl("clip") and r is sleepers[0]:
                    a.guide_box(QRectF(cx - 10, cy - 10, 20, 20), 0.5)
    # fish-plate joint on the right rail between sleeper 1 and 2
    jx, jy = rails[1], 66.0
    is_gij = variant == "gij" or a.hl("gij")
    pc = a.fill("gij" if is_gij else "fishplate", QColor("#5C6472") if not is_gij else QColor("#4F5A4A"))
    for x0 in (jx - 21, jx + 12):
        a.rect(QRectF(x0, jy - 16, 9, 32), pc, pc.darker(140), 0.8, radius=1.5)
    p.setPen(Qt.NoPen)
    for k in range(4):
        by = jy - 11.5 + k * 7.7
        for s in (-1, 1):
            p.setBrush(a.fill("bolt", QColor("#B5BCC6")))
            p.drawEllipse(QPointF(jx + s * 16.5, by), 2.4, 2.4)
            if a.hl("bolt") and k == 0 and s == 1:
                a.guide_box(QRectF(jx + s * 16.5 - 3.5, by - 3.5, 7, 7), 0.5)
    gap_col = a.fill("gap", QColor("#15171B"))
    a.rect(QRectF(jx - 4.5, jy - (2.6 if a.hl("gap") else 1), 9, 5.2 if a.hl("gap") else 2), gap_col)
    if is_gij:
        a.rect(QRectF(jx - 4.5, jy - 1, 9, 2), QColor("#D6D3C2"))
    if a.hl("fishplate") or a.hl("gij"):
        a.guide_box(QRectF(jx - 22, jy - 17, 44, 34))
    if a.hl("gap"):
        a.guide_box(QRectF(jx - 7, jy - 6, 14, 12))
    # weld collar on the left rail between sleeper 2 and 3
    wx, wy = rails[0], 136.0
    a.rect(QRectF(wx - 7, wy - 4, 14, 8), a.fill("weld", QColor("#8E949E")), QColor("#5D636D"), 0.6, radius=3)
    if a.hl("weld"):
        a.guide_box(QRectF(wx - 8, wy - 5, 16, 10))
    # axle counter clamped on the left rail between sleeper 1 and 2
    ax, ay = rails[0] - 20, 66.0
    ac = QRectF(ax - 8, ay - 7, 14, 14)
    a.rect(ac, a.fill("axle", QColor("#6B7A55")), QColor("#3B4430"), 0.6, radius=2)
    a.line((ax + 6, ay), (rails[0] - 11, ay), a.fill("axle", QColor("#6B7A55")), 2)
    if a.hl("axle"):
        a.guide_box(QRectF(ax - 9, ay - 8, 22, 16))


def _turnout(a: _Art, variant):
    p = a.p
    rnd = random.Random(5)
    a.rect(QRectF(0, 0, VW, VH), BALLAST)
    p.setPen(Qt.NoPen)
    p.setBrush(STONE)
    for _ in range(450):
        r = rnd.uniform(1.2, 2.4)
        p.drawEllipse(QPointF(rnd.uniform(0, VW), rnd.uniform(0, VH)), r, r * 0.75)
    for x in range(8, int(VW), 20):         # sleepers (bearers)
        a.rect(QRectF(x, 30, 9, 150), SLEEPER, SLEEPER_EDGE, 0.6)
    ya, yb = 64.0, 146.0                    # stock rails

    def rail_path(pts, col, w):
        path = QPainterPath(QPointF(*pts[0]))
        for q in pts[1:]:
            path.lineTo(QPointF(*q))
        pen = QPen(col, w)
        pen.setCapStyle(Qt.FlatCap)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

    rail_path([(0, ya), (VW, ya)], RAIL, 5)
    rail_path([(0, yb), (VW, yb)], RAIL, 5)
    # diverging route
    div = [(60, yb - 5), (140, yb - 18), (220, yb - 42), (VW, yb - 76)]
    div2 = [(60, ya + 5), (150, ya + 12), (230, ya + 2), (VW, ya - 30)]
    # tongue rails (thin, tapered at the tip)
    tcol = a.fill("tongue", QColor("#B9C0CC"))
    rail_path([(60, ya + 4), (160, ya + 5)], tcol, 3.6)
    rail_path(div[:3], tcol, 3.6)
    if a.hl("tongue"):
        a.guide_line([(60, yb - 5), (140, yb - 18), (200, yb - 36)], 6)
    rail_path([(160, ya + 5), (240, ya + 5)], RAIL, 4)
    rail_path([(200, yb - 36), (230, yb - 46), (VW, yb - 76)], RAIL, 4)
    # crossing nose (V)
    cx, cy = 252.0, 100.0
    v = [(cx, cy), (VW, cy - 20), (VW, cy - 12), (cx + 10, cy), (VW, cy + 12), (VW, cy + 20)]
    a.poly(v, a.fill("crossing", QColor("#8C94A2")), QColor("#5E6674"), 0.6)
    rail_path([(222, cy - 14), (cx - 4, cy - 4), (VW, cy - 30)], a.fill("crossing", RAIL_DARK), 3)
    if a.hl("crossing"):
        a.guide_box(QRectF(cx - 32, cy - 33, VW - cx + 30, 56))
    # check rails opposite the crossing
    ccol = a.fill("check", QColor("#7C8594"))
    rail_path([(214, ya + 9), (300, ya + 9)], ccol, 3)
    if a.hl("check"):
        a.guide_line([(214, ya + 9), (300, ya + 9)], 6)
    # stretcher bar
    sc = a.fill("stretcher", QColor("#6A717E"))
    a.rect(QRectF(82, ya + 4, 5, yb - ya - 10), sc)
    if a.hl("stretcher"):
        a.guide_box(QRectF(80, ya + 2, 9, yb - ya - 6))
    # point machine + drive rod
    pm = QRectF(28, 162, 44, 22)
    a.rect(pm, a.fill("machine", QColor("#58616E")), QColor("#3A414C"), 0.8, radius=2)
    a.line((70, 168), (84, yb - 6), QColor("#6A717E"), 2.2)
    if a.hl("machine"):
        a.guide_box(pm)


# ===================================================================== public API
def paint_reference(p: QPainter, rect: QRectF, name: str, colour: QColor | str | None = None,
                    with_guide: bool = True, label_text: str | None = None) -> bool:
    std = standard_name(name) or name
    if std not in ART:
        return False
    scene, key, variant = ART[std]
    col = QColor(colour) if colour is not None else QColor("#22D3EE")
    if col.lightness() < 110:          # very dark class colours would disappear in the drawing
        col = col.lighter(160)
    p.save()
    p.setRenderHint(QPainter.Antialiasing, True)
    s = min(rect.width() / VW, rect.height() / VH)
    ox = rect.x() + (rect.width() - VW * s) / 2
    oy = rect.y() + (rect.height() - VH * s) / 2
    clip = QPainterPath()
    clip.addRoundedRect(QRectF(ox, oy, VW * s, VH * s), 6, 6)
    p.setClipPath(clip)
    p.translate(ox, oy)
    p.scale(s, s)
    a = _Art(p, key, col)
    {"track": _track, "seat": _seat, "turnout": _turnout}[scene](a, variant)
    if with_guide:
        _paint_guides(a, s, label_text or name, _shape(std))
    p.restore()
    return True


def _paint_guides(a: _Art, s: float, text: str, shape: str):
    p = a.p
    col = QColor(a.col)
    dash = QPen(QColor("#FFFFFF"), 1.3 / s, Qt.DashLine)
    dash.setDashPattern([4, 3])
    first = None
    for g in a.guides:
        if g[0] == "box":
            r = g[1]
            fill = QColor(col)
            fill.setAlpha(38)
            p.setBrush(fill)
            p.setPen(QPen(col, 1.8 / s))
            p.drawRect(r)
            p.setPen(dash)
            p.setBrush(Qt.NoBrush)
            p.drawRect(r)
            hs = 2.6 / s
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#FFFFFF"))
            for c in (r.topLeft(), r.topRight(), r.bottomLeft(), r.bottomRight()):
                p.drawRect(QRectF(c.x() - hs, c.y() - hs, 2 * hs, 2 * hs))
            first = first or r.topLeft()
        elif g[0] == "poly":
            poly = g[1]
            fill = QColor(col)
            fill.setAlpha(55)
            p.setBrush(fill)
            p.setPen(QPen(col, 1.8 / s))
            p.drawPolygon(poly)
            p.setPen(dash)
            p.setBrush(Qt.NoBrush)
            p.drawPolygon(poly)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#FFFFFF"))
            for q in poly:
                p.drawEllipse(q, 2.4 / s, 2.4 / s)
            br = poly.boundingRect()
            first = first or br.topLeft()
        else:
            pts, w = g[1], g[2]
            pen = QPen(QColor(col.red(), col.green(), col.blue(), 90), w)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            p.setPen(pen)
            path = QPainterPath(pts[0])
            for q in pts[1:]:
                path.lineTo(q)
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
            p.setPen(dash)
            p.drawPath(path)
            p.setPen(QPen(col, 1.2 / s))
            p.setBrush(QColor("#FFFFFF"))
            for q in pts:
                p.drawEllipse(q, 2.6 / s, 2.6 / s)
            first = first or min(pts, key=lambda q: q.y())
    if first is None or not text:
        return
    # name tag
    f = QFont()
    f.setPixelSize(max(4, int(round(10.5 / s))))
    f.setBold(True)
    p.setFont(f)
    fm = p.fontMetrics()
    tw = fm.horizontalAdvance(text) + 8
    th = fm.height() + 2
    x = min(max(2, first.x()), VW - tw - 2)
    y = first.y() - th - 2
    if y < 2:
        y = first.y() + 3
    tag = QRectF(x, y, tw, th)
    p.setPen(Qt.NoPen)
    p.setBrush(col)
    p.drawRoundedRect(tag, 2, 2)
    p.setPen(QColor("#0B0E14") if col.lightness() > 120 else QColor("#FFFFFF"))
    p.drawText(tag, Qt.AlignCenter, text)


def reference_pixmap(name: str, colour=None, w: int = 320, h: int = 200, dpr: float = 1.0) -> QPixmap | None:
    pm = QPixmap(int(w * dpr), int(h * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    ok = paint_reference(p, QRectF(0, 0, w, h), name, colour)
    p.end()
    return pm if ok else None
