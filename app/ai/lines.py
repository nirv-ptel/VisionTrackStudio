"""Line geometry for long thin classes (rails, tongue / check rails, OHE wires).

A rail is a line, not a box. Detection models still return a box for it, and segmentation models a thin
mask, so this module turns either into a centre line:

* mask polygon (segmentation model) -> centre line along the mask, follows curves;
* box only (detection model)        -> the box diagonal the rail actually runs along. Which of the two
  diagonals is decided from the picture: grey values averaged along the right diagonal keep the rail's
  bright/dark edges, along the wrong one they blur out. When the picture does not decide it, the
  previous choice of the same track is kept, else the position in the frame decides (a rail left of
  the centre runs "/", right of the centre "\\" – the usual cab / trolley view).
  A model box is as wide as the labels it learned from (a rail label drawn wide at the near end gives a
  wide box), so corner to corner can miss the rail. `calibrate` learns from the project's own rail
  labels where the centre line sits inside its box; the line is then moved there.

Everything works in pixel coordinates of the image that is passed in.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

SLASH, BACKSLASH = "/", "\\"


# ------------------------------------------------------------------ shapes with several parts
def parts_of(poly) -> list[np.ndarray]:
    """A detection shape as a list of outlines (k×2 arrays).

    A shape is None, one outline (k×2 array or a list of [x, y]) or several outlines (a list of k×2 arrays,
    e.g. a sleeper that the two rails cut into three visible pieces)."""
    if poly is None:
        return []
    if isinstance(poly, np.ndarray):
        return [poly.reshape(-1, 2)] if poly.size >= 6 else []
    if isinstance(poly, (list, tuple)) and poly:
        if isinstance(poly[0], np.ndarray) and poly[0].ndim == 2:
            return [p.reshape(-1, 2) for p in poly if p is not None and p.size >= 6]
        a = np.asarray(poly, np.float64).reshape(-1, 2)
        return [a] if len(a) >= 3 else []
    return []


def poly_area(pts) -> float:
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return 0.0
    return 0.5 * abs(float(np.dot(pts[:, 0], np.roll(pts[:, 1], -1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], -1))))


# ------------------------------------------------------------------ mask -> centre line
def centerline_from_polygon(poly, n_points: int = 14, max_side: int = 480) -> np.ndarray | None:
    """Centre line (k×2 float32, near end first) of a thin polygon such as a rail mask (one or more parts)."""
    parts = [np.asarray(p, np.float64).reshape(-1, 2) for p in parts_of(poly)]
    if not parts:
        return None
    pts = np.concatenate(parts, 0)
    x1, y1 = pts.min(0)
    x2, y2 = pts.max(0)
    w, h = x2 - x1, y2 - y1
    if max(w, h) < 3:
        return None
    sc = min(4.0, max_side / max(w, h))
    W, H = int(w * sc) + 3, int(h * sc) + 3
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round((p - [x1, y1]) * sc + 1).astype(np.int32) for p in parts], 1)
    ys, xs = np.nonzero(m)
    if len(xs) < 6:
        return None
    P = np.stack([xs, ys], 1).astype(np.float64)
    mu = P.mean(0)
    evals, evecs = np.linalg.eigh(np.cov((P - mu).T))
    u, v = evecs[:, 1], evecs[:, 0]          # main axis, cross axis
    t = (P - mu) @ u
    o = (P - mu) @ v
    t0, t1 = float(t.min()), float(t.max())
    if t1 - t0 < 2:
        return None
    nb = int(min(24, max(4, (t1 - t0) / 6)))
    edges = np.linspace(t0, t1, nb + 1)
    idx = np.clip(np.digitize(t, edges) - 1, 0, nb - 1)
    bt, bo, bw = [], [], []
    for b in range(nb):
        sel = idx == b
        k = int(sel.sum())
        if k < 2:
            continue
        bt.append(float(t[sel].mean()))
        bo.append(float(np.median(o[sel])))
        bw.append(k)
    if len(bt) < 2:
        return None
    bt, bo, bw = np.array(bt), np.array(bo), np.array(bw, np.float64)
    deg = 2 if len(bt) >= 5 else 1
    coef = np.polyfit(bt, bo, deg, w=np.sqrt(bw))
    ts = np.linspace(t0, t1, max(2, n_points))
    os_ = np.polyval(coef, ts)
    line = mu + ts[:, None] * u + os_[:, None] * v          # mask pixel coordinates
    line = (line - 1) / sc + [x1, y1]
    return order_near_first(line.astype(np.float32))


def order_near_first(line: np.ndarray) -> np.ndarray:
    """Near end first: the lower end in the picture (larger y); left first for a flat line."""
    a, b = line[0], line[-1]
    if abs(b[1] - a[1]) >= 0.25 * abs(b[0] - a[0]):
        return line if a[1] >= b[1] else line[::-1].copy()
    return line if a[0] <= b[0] else line[::-1].copy()


def polygon_width(poly, line: np.ndarray) -> float:
    """Mean width of a thin polygon (one or more parts) = area / centre-line length."""
    area = sum(poly_area(p) for p in parts_of(poly))
    length = line_length(line)
    return area / length if length > 1 else 0.0


def line_length(line) -> float:
    pts = np.asarray(line, np.float64).reshape(-1, 2)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) >= 2 else 0.0


def resample_line(line, n: int = 16) -> np.ndarray:
    """n points spaced evenly along a polyline (keeps its end points)."""
    pts = np.asarray(line, np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return pts.astype(np.float32)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 1e-6:
        return np.repeat(pts[:1], n, 0).astype(np.float32)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], 1).astype(np.float32)


def mean_distance(line, ref) -> float:
    """Mean distance of the points of `line` from the polyline `ref` (pixels)."""
    p = resample_line(line, 12).astype(np.float64)
    r = np.asarray(ref, np.float64).reshape(-1, 2)
    best = np.full(len(p), np.inf)
    for a, b in zip(r[:-1], r[1:]):
        d = b - a
        L2 = float(d @ d)
        t = np.clip(((p - a) @ d) / L2, 0, 1) if L2 > 1e-9 else np.zeros(len(p))
        q = a + t[:, None] * d
        best = np.minimum(best, np.linalg.norm(p - q, axis=1))
    return float(best.mean())


# ------------------------------------------------------------------ box -> diagonal
def _corners(box, kind: str) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    if kind == SLASH:   # bottom-left -> top-right
        return np.array([[x1, y2], [x2, y1]], np.float32)
    return np.array([[x2, y2], [x1, y1]], np.float32)   # bottom-right -> top-left


def _along_score(gray: np.ndarray, a: np.ndarray, b: np.ndarray, half: int) -> float:
    """Contrast of the grey profile across the line after averaging along it (≈ a 2-angle Radon test)."""
    L = float(np.hypot(*(b - a)))
    if L < 8:
        return 0.0
    ux, uy = (b - a) / L
    nx, ny = -uy, ux
    s = np.linspace(0.08, 0.92, int(min(120, max(24, L / 3))))
    off = np.arange(-half, half + 1, dtype=np.float32)
    X = (a[0] + s[None, :] * (b[0] - a[0]) + off[:, None] * nx).astype(np.float32)
    Y = (a[1] + s[None, :] * (b[1] - a[1]) + off[:, None] * ny).astype(np.float32)
    smp = cv2.remap(gray, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    prof = smp.mean(1)
    return float(np.abs(np.diff(prof)).sum())


def to_gray(img: np.ndarray) -> np.ndarray:
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (0, 0), 1.0)


def choose_diagonal(gray: np.ndarray | None, box, img_w: float, prev: str | None = None) -> tuple[str, float]:
    """(kind, confidence ratio ≥ 1) of the diagonal a rail runs along inside `box`."""
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    w, h = x2 - x1, y2 - y1
    ratio, best = 1.0, None
    if gray is not None and min(w, h) >= 6:
        half = int(min(28, max(4, min(w, h) * 0.12, max(w, h) * 0.02)))
        s1 = _along_score(gray, *_corners(box, SLASH), half)
        s2 = _along_score(gray, *_corners(box, BACKSLASH), half)
        if max(s1, s2) > 1e-3:
            best = SLASH if s1 >= s2 else BACKSLASH
            ratio = max(s1, s2) / max(1e-3, min(s1, s2))
    if prev is not None and (best is None or ratio < 1.5):   # keep a track's direction unless clearly wrong
        return prev, ratio
    if best is not None and ratio >= 1.12:
        return best, ratio
    cx = (x1 + x2) / 2
    return (SLASH if cx < img_w / 2 else BACKSLASH), ratio


def line_from_box(gray, box, img_w: float, memory: dict | None = None, key=None, calib: dict | None = None
                  ) -> np.ndarray:
    prev = memory.get(key) if (memory is not None and key is not None) else None
    kind, _ = choose_diagonal(gray, box, img_w, prev)
    if memory is not None and key is not None:
        memory[key] = kind
    return apply_calibration(box, kind, calib)


def line_geometry(gray, box, poly, img_w: float, memory: dict | None = None, key=None,
                  calib: dict | None = None) -> np.ndarray:
    """Centre line of a rail detection: from its mask when there is one, else from its box."""
    if parts_of(poly):
        ln = centerline_from_polygon(poly)
        if ln is not None:
            return ln
    return line_from_box(gray, box, img_w, memory, key, calib)


# ------------------------------------------------------------------ learn box -> line from the labels
def _endpoint_fracs(box, line) -> list[float]:
    """Where a centre line's ends sit inside its box, as inward fractions from the diagonal corners
    [near x, near y, far x, far y]."""
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
    kind = SLASH if (line[0][0] - line[-1][0]) * (line[0][1] - line[-1][1]) < 0 else BACKSLASH
    a, b = _corners(box, kind)
    n, f = np.asarray(line[0], np.float64), np.asarray(line[-1], np.float64)
    if np.hypot(*(n - a)) > np.hypot(*(f - a)):
        n, f = f, n
    c = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    ia, ib = np.sign(c - a), np.sign(c - b)
    return [(n[0] - a[0]) * ia[0] / bw, (n[1] - a[1]) * ia[1] / bh, (f[0] - b[0]) * ib[0] / bw, (f[1] - b[1]) * ib[1] / bh]


def calibrate(polygons) -> dict | None:
    """From hand-drawn rail labels (polygons / Line-tool outlines): where the centre line sits in the box.
    Separate for tall boxes (rails seen from the cab) and flat boxes (side views). None = too few labels."""
    tall, flat = [], []
    for pts in polygons:
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        if len(pts) < 3:
            continue
        ln = centerline_from_polygon(pts, n_points=2, max_side=240)
        if ln is None:
            continue
        box = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
        (tall if box[3] - box[1] >= box[2] - box[0] else flat).append(_endpoint_fracs(box, ln))
    out = {}
    for name, v in (("tall", tall), ("flat", flat)):
        if len(v) >= 3:
            out[name] = [float(x) for x in np.clip(np.median(np.array(v), 0), -0.1, 0.45)]
    return out or None


def apply_calibration(box, kind: str, calib: dict | None) -> np.ndarray:
    a, b = _corners(box, kind)
    if not calib:
        return np.array([a, b], np.float32)
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    bw, bh = x2 - x1, y2 - y1
    fr = calib.get("tall" if bh >= bw else "flat")
    if not fr:
        return np.array([a, b], np.float32)
    c = np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float32)
    ia, ib = np.sign(c - a), np.sign(c - b)
    a2 = a + ia * np.array([fr[0] * bw, fr[1] * bh], np.float32)
    b2 = b + ib * np.array([fr[2] * bw, fr[3] * bh], np.float32)
    return np.array([a2, b2], np.float32)


# ------------------------------------------------------------------ line -> label polygon
def buffer_line(line, width: float) -> list[list[float]]:
    """Outline of a centre line with a width (same shape the Line tool of the Annotate page saves)."""
    pts = np.asarray(line, np.float64).reshape(-1, 2)
    n = len(pts)
    if n < 2:
        return []
    left, right = [], []
    h = max(0.5, width / 2)
    for i in range(n):
        a = pts[max(0, i - 1)]
        b = pts[min(n - 1, i + 1)]
        d = b - a
        ln = math.hypot(*d) or 1.0
        nx, ny = -d[1] / ln, d[0] / ln
        left.append([pts[i][0] + nx * h, pts[i][1] + ny * h])
        right.append([pts[i][0] - nx * h, pts[i][1] - ny * h])
    return left + right[::-1]


def default_width(img_w: float) -> float:
    """Default line width – the same as the Line tool's starting width."""
    return max(4.0, round(img_w * 0.009, 1))


def shape_as_line(shape: dict, gray, img_w: float, img_h: float, calib: dict | None = None) -> dict:
    """A box / mask label of a rail → a line label (centre line with a width, saved as a polygon)."""
    pts = np.asarray(shape["points"], np.float64).reshape(-1, 2)
    if shape.get("type") == "polygon" and len(pts) >= 3:
        line = centerline_from_polygon(pts)
        if line is None:
            return shape
        width = polygon_width(pts, line)
        width = min(max(width, 3.0), max(6.0, img_w * 0.03))
    else:
        box = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
        line = line_from_box(gray, box, img_w, calib=calib)
        width = default_width(img_w)
    poly = buffer_line(line, width)
    if len(poly) < 3:
        return shape
    out = dict(shape)
    out["type"] = "polygon"
    out["points"] = [[round(float(min(max(x, 0.0), img_w)), 2), round(float(min(max(y, 0.0), img_h)), 2)]
                     for x, y in poly]
    return out


def read_gray(path) -> np.ndarray | None:
    """Grey image from a path (works with non-ASCII Windows paths)."""
    try:
        data = np.fromfile(str(path), np.uint8)
        g = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        return None if g is None else cv2.GaussianBlur(g, (0, 0), 1.0)
    except Exception:
        return None
