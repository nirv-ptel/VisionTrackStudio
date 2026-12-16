"""Video object tracking: analysis, overlay rendering, line counting, exports."""
from __future__ import annotations

import csv
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .engine import ENGINE
from .shapes import parts_of, shape_bbox, shift_poly

# A detection tuple: (track_id, cls, conf, x1, y1, x2, y2, shape)
# shape: None (box only), one outline (k×2 int32 array) or several outlines (list of arrays) – see shapes.py


def hex_to_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def _ascii(t: str) -> str:
    return t.encode("ascii", "replace").decode().replace("?", "-") if not t.isascii() else t


def fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    ms = int((sec - int(sec)) * 10)
    return f"{h:d}:{m:02d}:{s:02d}.{ms}" if h else f"{m:02d}:{s:02d}.{ms}"


def make_tracker_yaml(kind: str, track_buffer: int, out_dir: Path) -> str:
    """Create a tracker config based on Ultralytics defaults with custom memory."""
    import ultralytics

    src = Path(ultralytics.__file__).parent / "cfg" / "trackers" / ("botsort.yaml" if kind == "botsort" else "bytetrack.yaml")
    lines = src.read_text(encoding="utf-8").splitlines()
    out = []
    for ln in lines:
        if ln.strip().startswith("track_buffer:"):
            ln = f"track_buffer: {int(track_buffer)}"
        out.append(ln)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"tracker_{kind}_{int(track_buffer)}.yaml"
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    return str(p)


# ------------------------------------------------------------------ detection
def _nms(boxes: np.ndarray, iou: float) -> np.ndarray:
    """Class-aware NMS on [x1,y1,x2,y2,conf,cls] rows. Returns kept indices."""
    if len(boxes) == 0:
        return np.zeros(0, int)
    import torch
    import torchvision

    b = torch.as_tensor(boxes[:, :4], dtype=torch.float32)
    sc = torch.as_tensor(boxes[:, 4], dtype=torch.float32)
    cl = torch.as_tensor(boxes[:, 5], dtype=torch.int64)
    return torchvision.ops.batched_nms(b, sc, cl, iou).numpy()


def _tiles(w: int, h: int, grid=(2, 2), overlap=0.2):
    cols, rows = grid
    tw = int(w / (cols - (cols - 1) * overlap))
    th = int(h / (rows - (rows - 1) * overlap))
    xs = [int(round(i * (w - tw) / max(1, cols - 1))) for i in range(cols)]
    ys = [int(round(j * (h - th) / max(1, rows - 1))) for j in range(rows)]
    return [(x, y, tw, th) for y in ys for x in xs]


class Detector:
    """Runs the YOLO model on one image (optionally tiled for small objects like clips / fasteners)."""

    def __init__(self, model_path: str, params: dict):
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.task = getattr(self.model, "task", "detect")
        self.want_masks = self.task == "segment" and params.get("masks", True)
        self.conf = params.get("conf", 0.3)
        self.iou = params.get("iou", 0.5)
        self.imgsz = params.get("imgsz", 640)
        self.classes = params.get("classes") or None
        self.tiled = bool(params.get("tiled", False))
        self.device = ENGINE.device()
        names = self.model.names
        self.names = names if isinstance(names, dict) else dict(enumerate(names))

    def _run(self, imgs):
        return self.model.predict(imgs, conf=self.conf, iou=self.iou, imgsz=self.imgsz, classes=self.classes,
                                  device=self.device, verbose=False, retina_masks=False)

    def detect(self, img: np.ndarray):
        """Returns (boxes Nx6 [x1,y1,x2,y2,conf,cls], polygons list[np.ndarray|None])."""
        h, w = img.shape[:2]
        tiled = self.tiled and min(w, h) >= 1.2 * self.imgsz  # tiling only helps on high-resolution frames
        if not tiled:
            parts = [(img, 0, 0)]
        else:
            parts = [(img, 0, 0)] + [(img[y:y + th, x:x + tw], x, y) for x, y, tw, th in _tiles(w, h)]
        results = self._run([p[0] for p in parts])
        rows, polys = [], []
        for k, (r, (pimg, ox, oy)) in enumerate(zip(results, parts)):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            b = r.boxes.data.cpu().numpy()[:, :6].copy()
            if k > 0:  # tile: drop boxes cut by an inner tile border (partial objects)
                ph, pw = pimg.shape[:2]
                m = 3
                cut = ((b[:, 0] < m) & (ox > 0)) | ((b[:, 1] < m) & (oy > 0)) | \
                      ((b[:, 2] > pw - m) & (ox + pw < w)) | ((b[:, 3] > ph - m) & (oy + ph < h))
                keep_idx = np.flatnonzero(~cut)
                b = b[keep_idx]
            else:
                keep_idx = np.arange(len(b))
            b[:, [0, 2]] += ox
            b[:, [1, 3]] += oy
            ps = None
            if self.want_masks and r.masks is not None:
                try:
                    ps = r.masks.xy
                except Exception:
                    ps = None
            for i, src_i in enumerate(keep_idx):
                rows.append(b[i])
                p = None
                if ps is not None and src_i < len(ps) and len(ps[src_i]) >= 3:
                    p = ps[src_i].astype(np.float32)
                    if len(p) > 60:
                        p = cv2.approxPolyDP(p.reshape(-1, 1, 2), 1.5, True).reshape(-1, 2)
                    p = p + np.array([ox, oy], np.float32)
                polys.append(p)
        if not rows:
            return np.zeros((0, 6), np.float32), []
        boxes = np.stack(rows).astype(np.float32)
        if tiled and len(boxes) > 1:
            keep = _nms(boxes, self.iou)
            boxes = boxes[keep]
            polys = [polys[i] for i in keep]
        return boxes, polys


def make_tracker(tracker_yaml: str, frame_rate: float = 30):
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML, IterableSimpleNamespace

    cfg = IterableSimpleNamespace(**YAML.load(tracker_yaml))
    cfg.device = ENGINE.device() if ENGINE.device() != "cpu" else "cpu"
    if hasattr(cfg, "with_reid"):
        cfg.with_reid = False
    return TRACKER_MAP[cfg.tracker_type](args=cfg)


def track_step(tracker, boxes: np.ndarray, polys: list, img: np.ndarray, ox=0, oy=0, shaper=None) -> list[tuple]:
    """Feed detections to a tracker; return detection tuples in (offset) mosaic coordinates.
    With a ShapeMaker, every tracked object also gets its outline (rails: a centre line)."""
    from ultralytics.engine.results import Boxes

    det = Boxes(boxes if len(boxes) else np.zeros((0, 6), np.float32), img.shape[:2])
    tracks = tracker.update(det, img)
    local, raw = [], []
    for t in tracks if tracks is not None else []:
        x1, y1, x2, y2, tid, sc, cl, idx = t[:8]
        idx = int(idx)
        poly = polys[idx] if 0 <= idx < len(polys) else None
        local.append((int(tid), int(cl), float(sc), float(x1), float(y1), float(x2), float(y2), poly))
        raw.append(boxes[idx, :4].astype(np.float32) if 0 <= idx < len(boxes) else None)
    if shaper is not None:
        local = shaper.apply(img, local, raw)
    return [(d[0], d[1], d[2], d[3] + ox, d[4] + oy, d[5] + ox, d[6] + oy, shift_poly(d[7], ox, oy))
            for d in local]


# ------------------------------------------------------------------ counting
def _side(ax, ay, bx, by, px, py):
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def _segments_cross(p1, p2, a, b) -> bool:
    d1 = _side(*a, *b, *p1)
    d2 = _side(*a, *b, *p2)
    d3 = _side(*p1, *p2, *a)
    d4 = _side(*p1, *p2, *b)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


class LineCounter:
    """Counts objects whose centre crosses a line (both directions)."""

    def __init__(self, line: tuple[float, float, float, float] | None):
        self.line = line
        self.prev: dict[int, tuple[float, float]] = {}
        self.counted: set[tuple[int, str]] = set()
        self.events: list[tuple[int, int, int, str]] = []   # frame, tid, cls, dir
        self.counts = defaultdict(lambda: {"in": 0, "out": 0})

    def update(self, frame_idx: int, dets):
        if not self.line:
            return []
        a = (self.line[0], self.line[1])
        b = (self.line[2], self.line[3])
        new = []
        for d in dets:
            tid = d[0]
            if tid < 0:
                continue
            c = ((d[3] + d[5]) / 2, (d[4] + d[6]) / 2)
            p = self.prev.get(tid)
            if p is not None and _segments_cross(p, c, a, b):
                direction = "in" if _side(*a, *b, *c) > 0 else "out"
                key = (tid, direction)
                if key not in self.counted:
                    self.counted.add(key)
                    self.counts[d[1]][direction] += 1
                    ev = (frame_idx, tid, d[1], direction)
                    self.events.append(ev)
                    new.append(ev)
            self.prev[tid] = c
        return new

    def totals(self):
        tin = sum(v["in"] for v in self.counts.values())
        tout = sum(v["out"] for v in self.counts.values())
        return tin, tout


def counts_until(events, frame_idx):
    c = defaultdict(lambda: {"in": 0, "out": 0})
    for f, _tid, cls, d in events:
        if f <= frame_idx:
            c[cls][d] += 1
    return c


# ------------------------------------------------------------------ summary
class TrackSummary:
    """Per-track statistics. A track is *confirmed* once seen in `min_frames` frames (filters flicker)."""

    def __init__(self, min_frames: int = 1):
        self.tracks: dict[int, dict] = {}
        self.min_frames = max(1, int(min_frames))

    def update(self, idx: int, dets, view_of=None) -> list[int]:
        """Returns track ids that became confirmed in this frame."""
        new = []
        for d in dets:
            tid = d[0]
            if tid < 0:
                continue
            t = self.tracks.get(tid)
            if t is None:
                t = {"id": tid, "first": idx, "last": idx, "frames": 0, "conf_sum": 0.0, "conf_max": 0.0,
                     "cls_votes": Counter(), "view": view_of((d[3] + d[5]) / 2, (d[4] + d[6]) / 2) if view_of else ""}
                self.tracks[tid] = t
            t["last"] = idx
            t["frames"] += 1
            t["conf_sum"] += d[2]
            t["conf_max"] = max(t["conf_max"], d[2])
            t["cls_votes"][d[1]] += 1
            if t["frames"] == self.min_frames:
                new.append(tid)
        return new

    def confirmed(self) -> list[dict]:
        return [t for t in self.tracks.values() if t["frames"] >= self.min_frames and not t.get("rejected")]

    def rejected(self) -> list[dict]:
        return [t for t in self.tracks.values() if t.get("rejected")]

    def is_confirmed(self, tid) -> bool:
        t = self.tracks.get(tid)
        return t is not None and t["frames"] >= self.min_frames and not t.get("rejected")

    @staticmethod
    def cls_of(t):
        return t["cls_votes"].most_common(1)[0][0] if t["cls_votes"] else -1

    def per_class_unique(self) -> Counter:
        return Counter(self.cls_of(t) for t in self.confirmed())


class SnapshotStore:
    """Keeps the best-looking crop (confidence × size) of every track as small JPEG bytes."""

    def __init__(self, max_side: int = 256):
        self.best: dict[int, tuple[float, bytes, int]] = {}
        self.max_side = max_side

    def update(self, idx: int, frame: np.ndarray, dets):
        H, W = frame.shape[:2]
        for d in dets:
            tid = d[0]
            if tid < 0:
                continue
            x1, y1, x2, y2 = d[3], d[4], d[5], d[6]
            area = max(1.0, (x2 - x1) * (y2 - y1))
            score = d[2] * (area ** 0.5)
            cur = self.best.get(tid)
            if cur is not None and cur[0] >= score:
                continue
            pw, ph = (x2 - x1) * 0.15 + 6, (y2 - y1) * 0.15 + 6
            xa, ya = int(max(0, x1 - pw)), int(max(0, y1 - ph))
            xb, yb = int(min(W, x2 + pw)), int(min(H, y2 + ph))
            if xb - xa < 4 or yb - ya < 4:
                continue
            crop = frame[ya:yb, xa:xb]
            s = self.max_side / max(crop.shape[:2])
            if s < 1:
                crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if ok:
                self.best[tid] = (score, buf.tobytes(), idx)


# ------------------------------------------------------------------ rendering
class OverlayOptions:
    def __init__(self, **kw):
        self.boxes = kw.get("boxes", True)
        self.labels = kw.get("labels", True)
        self.ids = kw.get("ids", True)
        self.conf = kw.get("conf", True)
        self.trails = kw.get("trails", True)
        self.masks = kw.get("masks", True)
        self.hud = kw.get("hud", True)
        self.trail_len = kw.get("trail_len", 40)
        self.highlight: int | None = kw.get("highlight", None)
        self.heatmap = kw.get("heatmap", False)
        self.defects: set = set(kw.get("defects", ()))      # class ids that are defects
        self.hide_ids: set = set(kw.get("hide_ids", ()))    # unconfirmed / filtered track ids
        self.line_classes: set = set(kw.get("line_classes", ()))   # rails / wires: drawn as a line, not a box
        lm = kw.get("line_memory")
        self.line_memory: dict = lm if lm is not None else {}      # track → chosen box diagonal (steady lines)
        self.line_calib: dict = dict(kw.get("line_calib") or {})   # class → where the rail sits in its box


def trails_for(cache, idx: int, length: int) -> dict[int, list[tuple[int, int]]]:
    tr = defaultdict(list)
    start = max(0, idx - length)
    for f in range(start, min(idx + 1, len(cache))):
        for d in cache[f] or ():
            if d[0] >= 0:
                tr[d[0]].append((int((d[3] + d[5]) / 2), int((d[4] + d[6]) / 2)))
    return tr


def _draw_line(img, ln, col, th, highlight=False, defect=False):
    """A rail / wire: dark casing + coloured centre line + small end caps."""
    pts = np.round(np.asarray(ln, np.float32)).astype(np.int32).reshape(-1, 1, 2)
    w = th * (4 if highlight else 3)
    if defect:
        cv2.polylines(img, [pts], False, (40, 40, 235), w + th * 6, cv2.LINE_AA)
    cv2.polylines(img, [pts], False, (20, 20, 20), w + th * 2, cv2.LINE_AA)
    cv2.polylines(img, [pts], False, (255, 255, 255) if highlight else col, w, cv2.LINE_AA)
    for p in (pts[0, 0], pts[-1, 0]):
        cv2.circle(img, (int(p[0]), int(p[1])), w, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(img, (int(p[0]), int(p[1])), max(1, w - th), col, -1, cv2.LINE_AA)


def _label_anchor(ln) -> tuple[int, int]:
    """Where a line's name tag goes: a little way in from its near end."""
    pts = np.asarray(ln, np.float32).reshape(-1, 2)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    target = 0.22 * float(seg.sum())
    acc = 0.0
    for k, s in enumerate(seg):
        if acc + s >= target and s > 0:
            p = pts[k] + (pts[k + 1] - pts[k]) * ((target - acc) / s)
            return int(p[0]) + 6, int(p[1])
        acc += s
    return int(pts[0][0]) + 6, int(pts[0][1])


def render_overlay(frame: np.ndarray, dets, names: dict, colors: dict, opts: OverlayOptions, trails=None,
                   line=None, line_counts=None, hud_text: list[str] | None = None, heat=None) -> np.ndarray:
    img = frame.copy()
    if opts.hide_ids:
        dets = [d for d in dets if d[0] not in opts.hide_ids]
    H, W = img.shape[:2]
    th = max(1, int(round(min(W, H) / 400)))
    fs = max(0.45, min(W, H) / 1400)

    if heat is not None and opts.heatmap and heat.max() > 0:
        hm = cv2.resize((heat / heat.max() * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
        hm = cv2.GaussianBlur(hm, (0, 0), sigmaX=max(3, W / 80))
        col = cv2.applyColorMap(hm, cv2.COLORMAP_TURBO)
        mask = (hm > 8)[..., None]
        img = np.where(mask, cv2.addWeighted(img, 0.55, col, 0.45, 0), img)

    shaped = set()       # detections drawn with their outline (index in dets)
    if opts.masks:
        overlay = img.copy()
        for k, d in enumerate(dets):
            if d[1] in opts.line_classes:          # rails / wires get a centre line instead
                continue
            parts = [p.reshape(-1, 1, 2).astype(np.int32) for p in parts_of(d[7])]
            if parts:
                cv2.fillPoly(overlay, parts, colors.get(d[1], (200, 200, 200)), cv2.LINE_AA)
                shaped.add(k)
        if shaped:
            img = cv2.addWeighted(overlay, 0.42, img, 0.58, 0)

    if opts.trails and trails:
        ids_now = {d[0] for d in dets}
        cls_of = {d[0]: d[1] for d in dets}
        for tid, pts in trails.items():
            if tid not in ids_now or len(pts) < 2 or cls_of.get(tid) in opts.line_classes:
                continue
            col = colors.get(cls_of.get(tid, 0), (200, 200, 200))
            n = len(pts)
            for k in range(1, n):
                t = max(1, int(th * 2 * k / n))
                cv2.line(img, pts[k - 1], pts[k], col, t, cv2.LINE_AA)

    gray = None
    tags = []
    for k, d in enumerate(dets):
        tid, c, cf, x1, y1, x2, y2, _poly = d
        col = colors.get(c, (200, 200, 200))
        p1 = (int(x1), int(y1))
        hl = opts.highlight is not None and tid == opts.highlight
        if c in opts.line_classes:
            # rails / wires: a centre line (from the mask, or the box diagonal the rail runs along)
            from .lines import line_geometry, to_gray

            if gray is None and not parts_of(_poly):
                gray = to_gray(frame)
            key = (tid, c) if tid >= 0 else None
            ln = line_geometry(gray, (x1, y1, x2, y2), _poly, W, opts.line_memory, key, opts.line_calib.get(c))
            if opts.boxes or opts.masks:
                _draw_line(img, ln, col, th, hl, c in opts.defects)
            p1 = _label_anchor(ln)
            if not (opts.boxes or opts.masks):
                continue
        if k in shaped:
            # the object's own outline (like a segmentation view)
            parts = [p.reshape(-1, 1, 2).astype(np.int32) for p in parts_of(_poly)]
            if c in opts.defects:
                cv2.polylines(img, parts, True, (40, 40, 235), th * 5, cv2.LINE_AA)
            edge = (255, 255, 255) if hl else tuple(int(v + (255 - v) * 0.35) for v in col)
            cv2.polylines(img, parts, True, edge, th * (3 if hl else 2), cv2.LINE_AA)
            bb = shape_bbox(_poly)
            p1 = (int(bb[0]), int(bb[1]))
        if c not in opts.line_classes and (opts.boxes or (opts.masks and k not in shaped)):
            # the box (also when an object has no outline, so nothing goes missing)
            b1, b2 = (int(x1), int(y1)), (int(x2), int(y2))
            if c in opts.defects:  # defects: red double frame
                cv2.rectangle(img, (b1[0] - th * 3, b1[1] - th * 3), (b2[0] + th * 3, b2[1] + th * 3), (40, 40, 235),
                              th * 2, cv2.LINE_AA)
            cv2.rectangle(img, b1, b2, (255, 255, 255) if hl else col, th * (3 if hl else 2), cv2.LINE_AA)
            # corner accents
            L = max(6, int(min(x2 - x1, y2 - y1) * 0.18))
            for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
                cx, cy = int(cx), int(cy)
                cv2.line(img, (cx, cy), (cx + dx * L, cy), col, th * 3, cv2.LINE_AA)
                cv2.line(img, (cx, cy), (cx, cy + dy * L), col, th * 3, cv2.LINE_AA)
            p1 = b1
        elif c not in opts.line_classes and k not in shaped:
            continue        # Boxes and Shapes both off: nothing drawn, so no floating label either
        if opts.labels or opts.ids:
            parts = []
            if opts.ids and tid >= 0:
                parts.append(f"#{tid}")
            if c in opts.defects:
                parts.append("DEFECT:")
            if opts.labels:
                parts.append(_ascii(str(names.get(c, c))))
            if opts.conf:
                parts.append(f"{cf:.2f}")
            tags.append((" ".join(parts), p1, col))

    for text, p1, col in tags:       # name tags last, so no outline or line is drawn over them
        (tw, tht), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, th))
        ty = p1[1] - 4 if p1[1] - tht - 8 > 0 else p1[1] + tht + 8
        x0 = int(min(max(0, p1[0]), max(0, W - tw - 8)))
        cv2.rectangle(img, (x0, ty - tht - 5), (x0 + tw + 8, ty + bl - 1), col, -1)
        lum = 0.299 * col[2] + 0.587 * col[1] + 0.114 * col[0]
        cv2.putText(img, text, (x0 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (15, 15, 15) if lum > 150 else (255, 255, 255), max(1, th), cv2.LINE_AA)

    if line is not None:
        a = (int(line[0]), int(line[1]))
        b = (int(line[2]), int(line[3]))
        cv2.line(img, a, b, (0, 0, 0), th * 5, cv2.LINE_AA)
        cv2.line(img, a, b, (238, 211, 34), th * 3, cv2.LINE_AA)
        for pt in (a, b):
            cv2.circle(img, pt, th * 5, (238, 211, 34), -1, cv2.LINE_AA)
        if line_counts is not None:
            tin = sum(v["in"] for v in line_counts.values())
            tout = sum(v["out"] for v in line_counts.values())
            txt = f"IN {tin}   OUT {tout}"
            (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs * 1.2, th + 1)
            mx, my = (a[0] + b[0]) // 2, (a[1] + b[1]) // 2
            cv2.rectangle(img, (mx - tw // 2 - 8, my - tht - 16), (mx + tw // 2 + 8, my - 6), (20, 20, 20), -1)
            cv2.putText(img, txt, (mx - tw // 2, my - 11), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.2, (238, 211, 34), th + 1,
                        cv2.LINE_AA)

    if opts.hud and hud_text:
        pad = 10
        sizes = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, th))[0] for t in hud_text]
        bw = max(s[0] for s in sizes) + pad * 2
        lh = max(s[1] for s in sizes) + 10
        bh = lh * len(hud_text) + pad
        roi = img[8:8 + bh, 8:8 + bw]
        if roi.size:
            img[8:8 + bh, 8:8 + bw] = cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)
        for k, t in enumerate(hud_text):
            cv2.putText(img, t, (8 + pad, 8 + pad + lh * (k + 1) - 8), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        (240, 240, 240), max(1, th), cv2.LINE_AA)
    return img


def hud_lines(dets, names, idx, fps, n_unique=None) -> list[str]:
    cnt = Counter(d[1] for d in dets)
    lines = [f"{fmt_time(idx / max(fps, 1e-6))}   frame {idx}"]
    if cnt:
        lines.append("  ".join(f"{names.get(c, c)}: {n}" for c, n in sorted(cnt.items())))
    else:
        lines.append("no objects")
    if n_unique is not None:
        lines.append(f"unique tracked: {n_unique}")
    return lines


# ------------------------------------------------------------------ analysis
def open_capture(source):
    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(int(source))
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(source))
        return cap
    return cv2.VideoCapture(str(source))


def analyze_video(ctx, source, model_path: str, params: dict, cache: list, record_path: str | None = None,
                  pano=None, snapshots: SnapshotStore | None = None):
    """Detection + multi-object tracking over a video / camera (optionally a 360° video split into views).

    Appends per-frame detections (mosaic coordinates for 360°) to `cache` and streams
    ctx.emit(("frame", idx, frame_bgr, dets)) for live display.
    """
    cap = open_capture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1 or fps > 240:
        fps = 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    is_cam = isinstance(source, int) or (isinstance(source, str) and source.isdigit())
    if is_cam:
        n = 0
    det = Detector(model_path, params)
    n_views = len(pano.views) if pano is not None else 1
    trackers = [make_tracker(params.get("tracker_cfg") or _default_tracker_yaml(), fps) for _ in range(n_views)]
    shapers = [None] * n_views
    if params.get("shapes"):
        # every object's outline (SAM on each box) and rails as a centre line that follows the rail
        from ..config import SETTINGS
        from .shapes import ShapeMaker

        ctx.report(0, n, "Loading the shape model (SAM)…")
        weight = ENGINE.ensure_weight(SETTINGS.get("sam_model", "mobile_sam.pt"))
        shapers = [ShapeMaker(params.get("shape_every", 1), params.get("line_classes", ()), params.get("line_calib"),
                              det.device, weight) for _ in range(n_views)]
    stride = max(1, int(params.get("stride", 1)))
    writer = None
    start_idx = int(params.get("start_frame", 0))
    if start_idx and not is_cam:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
        while len(cache) < start_idx:
            cache.append([])
    idx = start_idx
    last = []
    t0 = time.time()
    offsets = pano.offsets() if pano is not None else [(0, 0)]
    # frames between processed ones only need decoding, not colour conversion / 360 views / display (much faster
    # for 8K 360 video); their detections are those of the last processed frame
    grab_skipped = bool(params.get("grab_skipped")) and stride > 1 and not record_path
    try:
        while True:
            if ctx.cancel_requested:
                break
            if grab_skipped and (idx - start_idx) % stride != 0:
                if not cap.grab():
                    break
                if idx < len(cache):
                    cache[idx] = last
                else:
                    cache.append(last)
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if record_path and writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(record_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if writer is not None:
                writer.write(frame)
            if pano is not None:
                views = pano.render(frame, idx)
                shown = pano.compose(views)
            else:
                views = [frame]
                shown = frame
            if (idx - start_idx) % stride == 0:
                last = []
                for vi, (img, (ox, oy)) in enumerate(zip(views, offsets)):
                    boxes, polys = det.detect(img)
                    last += track_step(trackers[vi], boxes, polys, img, ox, oy, shapers[vi])
            dets = last
            if idx < len(cache):
                cache[idx] = dets
            else:
                cache.append(dets)
            if snapshots is not None:
                snapshots.update(idx, shown, dets)
            ctx.emit(("frame", idx, shown, dets, frame if pano is not None else None))
            done = idx + 1
            el = time.time() - t0
            speed = (done - start_idx) / el if el > 0 else 0
            ctx.report(done, n, f"{speed:.1f} fps")
            idx += 1
            if is_cam and params.get("max_seconds") and el > params["max_seconds"]:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    shape_note = next((s.error for s in shapers if s is not None and s.error), None)
    shape_stats: dict = {}
    for s in shapers:
        for k, v in (s.stats if s is not None else {}).items():
            shape_stats[k] = shape_stats.get(k, 0) + v
    if shape_stats:
        print("shapes:", shape_stats)
    return {"frames": idx, "fps": fps, "total": n, "cancelled": ctx.cancel_requested,
            "elapsed": time.time() - t0, "names": det.names, "task": det.task, "shape_note": shape_note,
            "shape_stats": shape_stats}


def _default_tracker_yaml():
    import ultralytics

    return str(Path(ultralytics.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml")


def render_views(views, dets, pano, names, colors, opts: OverlayOptions, trails=None, line=None, line_counts=None,
                 hud_text=None):
    """Draw overlays on each 360° camera view (mosaic coordinates → view coordinates).
    Returns (annotated views, overlay masks) for projection back into the 360° frame."""
    from .pano import overlay_mask

    ann, masks = [], []
    W, H = pano.out_w, pano.out_h
    if opts.hide_ids:
        dets = [d for d in dets if d[0] not in opts.hide_ids]
    for vi, (img, (ox, oy)) in enumerate(zip(views, pano.offsets())):
        local = []
        for d in dets:
            cx, cy = (d[3] + d[5]) / 2, (d[4] + d[6]) / 2
            if ox <= cx < ox + W and oy <= cy < oy + H:
                local.append((d[0], d[1], d[2], d[3] - ox, d[4] - oy, d[5] - ox, d[6] - oy, shift_poly(d[7], -ox, -oy)))
        tr = None
        if trails:
            ids = {d[0] for d in local}
            tr = {k: [(x - ox, y - oy) for x, y in v] for k, v in trails.items() if k in ids}
        ln = None
        if line is not None:
            mx, my = (line[0] + line[2]) / 2, (line[1] + line[3]) / 2
            if ox <= mx < ox + W and oy <= my < oy + H:
                ln = (line[0] - ox, line[1] - oy, line[2] - ox, line[3] - oy)
        if not local and ln is None and not (hud_text and vi == 0 and opts.hud):
            ann.append(img)
            masks.append(None)
            continue
        out = render_overlay(img, local, names, colors, opts, tr, ln, line_counts if ln else None,
                             hud_text if vi == 0 else None, None)
        ann.append(out)
        masks.append(overlay_mask(out, img))
    return ann, masks


def export_annotated_video(ctx, video_path: str, out_path: str, cache: list, names: dict, colors: dict,
                           opts: OverlayOptions, line=None, line_events=None, heat=None, pano=None, max_width=3840,
                           output: str = "views"):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Cannot open the source video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    as360 = pano is not None and output == "360"
    composer = None
    if as360:
        from .pano import PanoComposer

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        s0 = min(1.0, max_width / max(1, w))
        w, h = int(w * s0) // 2 * 2, int(h * s0) // 2 * 2
        ctx.report(0, 0, "Preparing 360° projection…")
        composer = PanoComposer(pano, w, h)
    elif pano is not None:
        w, h = pano.mosaic_size()
    else:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = min(1.0, max_width / max(1, w))
    ow, oh = int(w * s) // 2 * 2, int(h * s) // 2 * 2
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or len(cache))
    writer = None
    for fourcc in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*fourcc), fps, (ow, oh))
        if writer.isOpened():
            break
        writer.release()
        writer = None
    if writer is None:
        raise RuntimeError("Could not create the output video file")
    seen = set()
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets = cache[idx] if idx < len(cache) else []
            seen.update(d[0] for d in dets if d[0] >= 0 and d[0] not in opts.hide_ids)
            tr = trails_for(cache, idx, opts.trail_len) if opts.trails else None
            lc = counts_until(line_events or [], idx) if line else None
            hud = hud_lines([d for d in dets if d[0] not in opts.hide_ids], names, idx, fps, len(seen))
            if as360:
                views = pano.render(frame, idx)
                ann, masks = render_views(views, dets, pano, names, colors, opts, tr, line, lc, hud)
                out = composer.compose(frame, ann, masks, pano.yaw_at(idx))
            else:
                if pano is not None:
                    frame = pano.mosaic(frame, idx)
                out = render_overlay(frame, dets, names, colors, opts, tr, line, lc, hud, heat)
                if pano is not None:
                    pano.draw_labels(out)
            if (ow, oh) != (out.shape[1], out.shape[0]):
                out = cv2.resize(out, (ow, oh), interpolation=cv2.INTER_AREA)
            writer.write(out)
            idx += 1
            ctx.report(idx, n, f"Rendering frame {idx}/{n}")
    finally:
        cap.release()
        writer.release()
    if as360:
        try:
            from .pano import inject_spherical_metadata

            ctx.report(n, n, "Adding 360° metadata…")
            inject_spherical_metadata(out_path)
        except Exception as e:  # the video is still valid without metadata
            print("360 metadata failed:", e)
    return out_path


def ensure_package(module: str, progress=None, pip_name: str | None = None):
    """Import a module, installing it into the app's Python environment on first use if missing."""
    import importlib

    try:
        importlib.import_module(module)
        return
    except ImportError:
        pass
    import subprocess
    import sys

    if getattr(sys, "frozen", False):
        raise RuntimeError(f"The '{pip_name or module}' component is missing from this build of VisionTrack Studio.\n"
                           "Rebuild the software with BUILD_SOFTWARE.bat.")
    if progress:
        progress(0, 0, f"Installing {pip_name or module} (first time only)…")
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        exe = exe.parent / "python.exe"
    flags = 0x08000000 if sys.platform.startswith("win") else 0  # CREATE_NO_WINDOW
    r = subprocess.run([str(exe), "-m", "pip", "install", pip_name or module], capture_output=True, text=True,
                       creationflags=flags)
    if r.returncode != 0:
        raise RuntimeError(f"Could not install {pip_name or module}. Run setup.bat again.\n\n{r.stderr[-800:]}")
    importlib.invalidate_caches()
    importlib.import_module(module)


def asset_register(summary: TrackSummary, names: dict, meta_fn) -> list[dict]:
    """Confirmed tracks → asset rows with IDs like OHE-0001 / DEF-0003 (ordered by first appearance)."""
    from ..railway import GROUP_CODE

    counters: Counter = Counter()
    rows = []
    for t in sorted(summary.confirmed(), key=lambda t: (t["first"], t["id"])):
        c = TrackSummary.cls_of(t)
        meta = meta_fn(c)
        code = "DEF" if meta["defect"] else GROUP_CODE.get(meta["group"], "OBJ")
        counters[code] += 1
        rows.append({"asset_id": f"{code}-{counters[code]:04d}", "track": t["id"], "cls": c,
                     "class": names.get(c, str(c)), "group": meta["group"], "defect": meta["defect"],
                     "view": t.get("view", ""), "first": t["first"], "last": t["last"], "frames": t["frames"],
                     "avg_conf": t["conf_sum"] / max(1, t["frames"]), "max_conf": t["conf_max"]})
    return rows


def export_tracks_csv(path: str, summary: TrackSummary, names: dict, fps: float, meta_fn=None):
    meta_fn = meta_fn or (lambda c: {"group": "", "defect": False})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["asset_id", "track_id", "class", "group", "defect", "view", "first_seen_s", "last_seen_s",
                    "duration_s", "first_frame", "last_frame", "frames_visible", "avg_conf", "max_conf"])
        for r in asset_register(summary, names, meta_fn):
            w.writerow([r["asset_id"], r["track"], r["class"], r["group"], "yes" if r["defect"] else "", r["view"],
                        round(r["first"] / fps, 3), round(r["last"] / fps, 3), round((r["last"] - r["first"]) / fps, 3),
                        r["first"], r["last"], r["frames"], round(r["avg_conf"], 4), round(r["max_conf"], 4)])


def export_report_xlsx(path: str, summary: TrackSummary, snapshots: SnapshotStore, names: dict, fps: float,
                       meta_fn, info: dict, line_counts: dict | None = None, progress=None, max_images: int = 1500):
    """Railway asset & defect report: Summary, Asset register (with photos), Defects; snapshots folder."""
    ensure_package("openpyxl", progress)
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    path = Path(path)
    snap_dir = path.with_name(path.stem + "_snapshots")
    snap_dir.mkdir(parents=True, exist_ok=True)
    rows = asset_register(summary, names, meta_fn)
    wb = Workbook()
    HDR = PatternFill("solid", fgColor="1F2937")
    HFONT = Font(bold=True, color="FFFFFF")
    RED = PatternFill("solid", fgColor="FDE2E2")
    thin = Side(style="thin", color="D1D5DB")
    BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)

    # ---------------------------------------------------------------- Summary
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = "Railway Asset & Defect Report"
    ws["A1"].font = Font(bold=True, size=16)
    meta_rows = [("Project", info.get("project", "")), ("Video", info.get("video", "")),
                 ("Model", info.get("model", "")), ("Analysed", info.get("date", "")),
                 ("Duration", fmt_time(info.get("frames", 0) / max(fps, 1e-6))), ("Frames", info.get("frames", 0)),
                 ("360° views", info.get("views", "-")), ("Confirm after", f"{summary.min_frames} frames"),
                 ("Total assets", sum(1 for r in rows if not r["defect"])),
                 ("Total defects", sum(1 for r in rows if r["defect"]))]
    for i, (k, v) in enumerate(meta_rows, start=3):
        ws.cell(i, 1, k).font = Font(bold=True)
        ws.cell(i, 2, v)
    r0 = 3 + len(meta_rows) + 1
    heads = ["Group", "Class", "Count", "Defect"]
    for j, h in enumerate(heads, 1):
        c = ws.cell(r0, j, h)
        c.fill, c.font, c.border = HDR, HFONT, BORDER
    per = Counter((r["group"], r["class"], r["defect"]) for r in rows)
    rr = r0 + 1
    for (g, cl, dfc), cnt in sorted(per.items(), key=lambda x: (x[0][2], x[0][0], x[0][1])):
        for j, v in enumerate([g, cl, cnt, "yes" if dfc else ""], 1):
            c = ws.cell(rr, j, v)
            c.border = BORDER
            if dfc:
                c.fill = RED
        rr += 1
    rr += 1
    ws.cell(rr, 1, "Per group").font = Font(bold=True, size=12)
    rr += 1
    for j, h in enumerate(["Group", "Count"], 1):
        c = ws.cell(rr, j, h)
        c.fill, c.font, c.border = HDR, HFONT, BORDER
    for g, cnt in sorted(Counter(r["group"] for r in rows).items()):
        rr += 1
        ws.cell(rr, 1, g).border = BORDER
        ws.cell(rr, 2, cnt).border = BORDER
    if line_counts:
        rr += 2
        ws.cell(rr, 1, "Counting line").font = Font(bold=True, size=12)
        rr += 1
        for j, h in enumerate(["Class", "IN", "OUT"], 1):
            c = ws.cell(rr, j, h)
            c.fill, c.font, c.border = HDR, HFONT, BORDER
        for cl, v in line_counts.items():
            rr += 1
            ws.cell(rr, 1, names.get(cl, str(cl)))
            ws.cell(rr, 2, v["in"])
            ws.cell(rr, 3, v["out"])
    for col, wdt in zip("ABCD", (26, 34, 12, 10)):
        ws.column_dimensions[col].width = wdt

    # ------------------------------------------------------ register sheets
    def sheet(title, data):
        s = wb.create_sheet(title)
        cols = ["Asset ID", "Photo", "Class", "Group", "View", "First seen", "Last seen", "Duration (s)", "Frames",
                "Avg conf", "Max conf", "Track #", "Photo file"]
        widths = [12, 22, 30, 20, 20, 12, 12, 12, 9, 10, 10, 9, 36]
        for j, (h, wdt) in enumerate(zip(cols, widths), 1):
            c = s.cell(1, j, h)
            c.fill, c.font, c.border = HDR, HFONT, BORDER
            c.alignment = Alignment(horizontal="center", vertical="center")
            s.column_dimensions[get_column_letter(j)].width = wdt
        s.freeze_panes = "A2"
        return s

    reg = sheet("Asset register", rows)
    dfs = sheet("Defects", rows)
    rows_by_sheet = {reg: 2, dfs: 2}
    n = len(rows)
    for k, r in enumerate(rows):
        if progress:
            progress(k, n, f"Writing {r['asset_id']}")
        snap = snapshots.best.get(r["track"]) if snapshots else None
        fname = ""
        if snap is not None:
            fname = f"{r['asset_id']}_{r['class'].replace('/', '-').replace(' ', '_')}.jpg"
            (snap_dir / fname).write_bytes(snap[1])
        targets = [reg] + ([dfs] if r["defect"] else [])
        for s in targets:
            i = rows_by_sheet[s]
            vals = [r["asset_id"], "", r["class"], r["group"], r["view"], fmt_time(r["first"] / fps),
                    fmt_time(r["last"] / fps), round((r["last"] - r["first"]) / fps, 2), r["frames"],
                    round(r["avg_conf"], 3), round(r["max_conf"], 3), r["track"], fname]
            for j, v in enumerate(vals, 1):
                c = s.cell(i, j, v)
                c.border = BORDER
                c.alignment = Alignment(vertical="center")
                if r["defect"]:
                    c.fill = RED
            if fname:
                s.cell(i, 13).hyperlink = f"{snap_dir.name}/{fname}"
                s.cell(i, 13).font = Font(color="2563EB", underline="single")
            if fname and i - 1 <= max_images:
                try:
                    img = XLImage(str(snap_dir / fname))
                    sc = min(150 / img.width, 80 / img.height, 1.0)
                    img.width, img.height = int(img.width * sc), int(img.height * sc)
                    s.add_image(img, f"B{i}")
                    s.row_dimensions[i].height = 64
                except Exception:
                    pass
            rows_by_sheet[s] = i + 1
    wb.save(str(path))
    return str(path), str(snap_dir), len(rows)


def export_detections_csv(path: str, cache: list, names: dict, fps: float):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "track_id", "class", "conf", "x1", "y1", "x2", "y2"])
        for i, dets in enumerate(cache):
            for d in dets or ():
                w.writerow([i, round(i / fps, 3), d[0], names.get(d[1], d[1]), round(d[2], 4),
                            round(d[3], 1), round(d[4], 1), round(d[5], 1), round(d[6], 1)])
