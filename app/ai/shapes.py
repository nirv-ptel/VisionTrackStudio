"""Object shapes for video tracking: the outline of every object instead of only its box.

A detection model gives a box per object. Here each box is handed to SAM (Segment Anything) as a prompt,
which returns the object's real outline – a car-shaped outline for a car, a sleeper-shaped one for a sleeper.
Rails, tongue / check rails and wires are long and thin: their outline becomes a centre line that follows the
rail (also on curves) and moves with it from frame to frame.

Speed: SAM's image encoder runs once per frame and every box of that frame is then cheap. On a CPU it can
run every few frames only; in between, each object's last outline is moved and scaled with its tracked box.

Shapes are stored in the detection tuple (index 7) as a list of int32 outlines (several parts when, for
example, the rails cut a sleeper into three visible pieces). Old saved results hold one outline (an array);
`parts_of` reads both.
"""
from __future__ import annotations

import cv2
import numpy as np

from .lines import (buffer_line, centerline_from_polygon, default_width, line_from_box, line_length, mean_distance,
                    parts_of, poly_area, polygon_width, resample_line, to_gray)

__all__ = ["ShapeMaker", "parts_of", "shift_poly", "scale_poly", "main_part", "hull_of", "has_shape", "shape_bbox"]


# ------------------------------------------------------------------ helpers for the shape field of a detection
def has_shape(poly) -> bool:
    return bool(parts_of(poly))


def _same_kind(poly, parts):
    """Return `parts` in the same container type as `poly` (a single array stays a single array)."""
    if isinstance(poly, np.ndarray):
        return parts[0] if parts else None
    return parts or None


def shift_poly(poly, dx: float, dy: float, dtype=np.int32):
    parts = parts_of(poly)
    if not parts:
        return None
    off = np.array([dx, dy], np.float64)
    return _same_kind(poly, [np.round(p.astype(np.float64) + off).astype(dtype) for p in parts])


def scale_poly(poly, s: float):
    parts = parts_of(poly)
    if not parts:
        return None
    return _same_kind(poly, [np.round(p.astype(np.float64) * s).astype(np.int32) for p in parts])


def main_part(poly) -> np.ndarray | None:
    parts = parts_of(poly)
    if not parts:
        return None
    return max(parts, key=poly_area)


def hull_of(poly) -> np.ndarray | None:
    """One outline around all parts (for a label: a sleeper cut in three pieces → the whole sleeper)."""
    parts = parts_of(poly)
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    pts = np.concatenate([p.astype(np.float32) for p in parts], 0).reshape(-1, 1, 2)
    return cv2.convexHull(pts).reshape(-1, 2)


def shape_bbox(poly):
    parts = parts_of(poly)
    if not parts:
        return None
    pts = np.concatenate(parts, 0)
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def _warp(parts, box0, box1):
    """Move / scale outlines that belonged to box0 so they fit box1."""
    x0, y0, x2, y2 = box0
    u0, v0, u2, v2 = box1
    sx = (u2 - u0) / max(1e-3, x2 - x0)
    sy = (v2 - v0) / max(1e-3, y2 - y0)
    return [((p.astype(np.float64) - [x0, y0]) * [sx, sy] + [u0, v0]) for p in parts]


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def mask_parts(mask: np.ndarray, ox: int = 0, oy: int = 0, min_frac: float = 0.06, max_parts: int = 6
               ) -> list[np.ndarray]:
    """Binary mask → its outlines (largest first). Specks smaller than min_frac of the largest piece are dropped."""
    m = mask.astype(np.uint8)
    if not m.any():
        return []
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return []
    areas = [cv2.contourArea(c) for c in cnts]
    big = max(areas)
    order = np.argsort(areas)[::-1]
    out = []
    for i in order[:max_parts]:
        if areas[i] < max(12.0, min_frac * big):
            break
        c = cnts[i].astype(np.float32)
        eps = max(0.8, 0.003 * cv2.arcLength(c, True))
        a = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        while len(a) > 160:
            eps *= 1.5
            a = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(a) >= 3:
            out.append((a + [ox, oy]).astype(np.int32))
    return out


# ------------------------------------------------------------------ SAM
class _Sam:
    """SAM with box prompts. Uses the encoder once per frame and turns SAM's low-resolution mask of each box
    into full resolution only inside that box (much faster than full-frame masks for every box)."""

    def __init__(self, weight: str, device: str):
        from ultralytics import SAM

        self.model = SAM(weight)
        self.device = device
        # a first tiny call builds the predictor on the chosen device
        self.model.predict(np.zeros((64, 64, 3), np.uint8), bboxes=[[0, 0, 8, 8]], imgsz=1024, device=device,
                           verbose=False)
        self.pred = self.model.predictor
        self.fast = True

    def boxes(self, img: np.ndarray, boxes: np.ndarray, pad: float = 0.04) -> list[tuple[np.ndarray, int, int] | None]:
        """For each box: (bool mask of the padded box region, x0, y0) or None."""
        if len(boxes) == 0:
            return []
        H, W = img.shape[:2]
        regions = []
        for x1, y1, x2, y2 in boxes[:, :4]:
            px, py = (x2 - x1) * pad + 3, (y2 - y1) * pad + 3
            regions.append((int(max(0, x1 - px)), int(max(0, y1 - py)), int(min(W, np.ceil(x2 + px))),
                            int(min(H, np.ceil(y2 + py)))))
        if self.fast:
            try:
                return self._fast(img, boxes, regions)
            except Exception as e:  # other SAM versions: use the normal (slower) call
                print("SAM fast path unavailable, using full masks:", e)
                self.fast = False
        r = self.model(img, bboxes=boxes[:, :4].tolist(), device=self.device, verbose=False)[0]
        if r.masks is None:
            return [None] * len(boxes)
        data = r.masks.data.cpu().numpy()
        out = []
        for i, (X1, Y1, X2, Y2) in enumerate(regions):
            if i >= len(data) or X2 - X1 < 2 or Y2 - Y1 < 2:
                out.append(None)
                continue
            m = data[i]
            if m.shape[:2] != (H, W):
                m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            out.append((m[Y1:Y2, X1:X2] > 0, X1, Y1))
        return out

    def _fast(self, img, boxes, regions):
        import torch

        p = self.pred
        p.set_image(img)
        H, W = img.shape[:2]
        sz = int(p.imgsz[0] if isinstance(p.imgsz, (list, tuple)) else p.imgsz)
        r = min(sz / H, sz / W)
        with torch.inference_mode():
            prompts = p._prepare_prompts((sz, sz), (H, W), bboxes=np.asarray(boxes[:, :4], np.float32))
            pm, _ = p._inference_features(p.features, *prompts, False)
        low = pm.float().cpu().numpy()                     # N × L × L logits of the letterboxed input
        thr = float(getattr(p.model, "mask_threshold", 0.0))
        f = low.shape[-1] / sz
        out = []
        for i, (X1, Y1, X2, Y2) in enumerate(regions):
            if i >= len(low) or X2 - X1 < 2 or Y2 - Y1 < 2:
                out.append(None)
                continue
            xs = ((np.arange(X1, X2) + 0.5) * r * f - 0.5).astype(np.float32)
            ys = ((np.arange(Y1, Y2) + 0.5) * r * f - 0.5).astype(np.float32)
            mx, my = np.meshgrid(xs, ys)
            crop = cv2.remap(low[i], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            out.append((crop > thr, X1, Y1))
        return out


# ------------------------------------------------------------------ per video / per 360° view
class ShapeMaker:
    """Adds an outline (or a rail centre line) to every tracked detection of one camera / 360° view."""

    def __init__(self, every: int = 1, line_classes=(), line_calib: dict | None = None, device: str = "cpu",
                 weight: str | None = None, smooth: float = 0.5):
        self.every = max(1, int(every))
        self.line_classes = set(line_classes or ())
        self.line_calib = dict(line_calib or {})
        self.device = device
        self.weight = weight
        self.smooth = float(smooth)
        self.mem: dict = {}          # track id → {"box", "parts" | "line"+"width", "age", "seen"}
        self.diag_mem: dict = {}     # rail track → which box diagonal (fallback lines)
        self.sam: _Sam | None = None
        self.error: str | None = None
        self.frame = 0
        self.sam_frames = 0
        self.stats: dict = {}        # how each shape was made (for checks / the log)

    # ------------------------------------------------------------ loading
    def _get_sam(self):
        if self.sam is None and self.error is None:
            try:
                self.sam = _Sam(self.weight, self.device)
            except Exception as e:      # no SAM weights offline etc. → boxes / box lines only
                self.error = f"Object shapes are off – SAM could not be loaded: {e}"
                print(self.error)
        return self.sam

    # ------------------------------------------------------------ main
    def apply(self, img: np.ndarray, dets: list[tuple], raw_boxes: list | None = None) -> list[tuple]:
        """dets: (tid, cls, conf, x1, y1, x2, y2, poly) in `img` coordinates. raw_boxes[i]: the detector's own box
        for det i (a better SAM prompt than the tracker's smoothed box), or None."""
        self.frame += 1
        if not dets:
            self._forget()
            return dets
        H, W = img.shape[:2]
        refresh = False
        for d in dets:
            m = self.mem.get(d[0]) if d[0] >= 0 else None
            if parts_of(d[7]):
                continue                     # segmentation model: has its own shape
            if m is None or m["age"] + 1 >= self.every or _iou(m["box"], d[3:7]) < 0.45:
                refresh = True
                break
        masks = None
        if refresh and self._get_sam() is not None:
            prompts = np.array([(raw_boxes[i] if raw_boxes and i < len(raw_boxes) and raw_boxes[i] is not None
                                 else d[3:7]) for i, d in enumerate(dets)], np.float32).reshape(-1, 4)
            prompts[:, [0, 2]] = prompts[:, [0, 2]].clip(0, W - 1)
            prompts[:, [1, 3]] = prompts[:, [1, 3]].clip(0, H - 1)
            try:
                masks = self.sam.boxes(img, prompts)
                self.sam_frames += 1
            except Exception as e:
                print("SAM failed on this frame:", e)
                masks = None
        gray = None
        out = []
        for i, d in enumerate(dets):
            tid, c = d[0], d[1]
            box = (float(d[3]), float(d[4]), float(d[5]), float(d[6]))
            m = self.mem.get(tid) if tid >= 0 else None
            fresh_parts = None
            if parts_of(d[7]):
                fresh_parts = [p.astype(np.float64) for p in parts_of(d[7])]
            elif masks is not None and i < len(masks) and masks[i] is not None:
                mk, x0, y0 = masks[i]
                bw, bh = box[2] - box[0], box[3] - box[1]
                fp = mask_parts(mk, x0, y0)
                if fp and sum(poly_area(p) for p in fp) >= 0.02 * max(1.0, bw * bh):
                    fresh_parts = [p.astype(np.float64) for p in fp]
            if c in self.line_classes:
                if gray is None:
                    gray = to_gray(img)
                poly = self._rail(tid, c, box, fresh_parts, m, gray, W, masks is not None)
            else:
                poly = self._object(tid, box, fresh_parts, m, masks is not None)
            out.append((d[0], d[1], d[2], d[3], d[4], d[5], d[6], poly))
        self._forget({d[0] for d in dets})
        return out

    def _forget(self, alive=()):
        for k in list(self.mem):
            if k in alive:
                continue
            self.mem[k]["seen"] = self.mem[k].get("seen", 0) + 1
            if self.mem[k]["seen"] > 90:
                del self.mem[k]
                self.diag_mem.pop(k, None)

    def _count(self, key):
        self.stats[key] = self.stats.get(key, 0) + 1

    # ------------------------------------------------------------ ordinary objects
    def _object(self, tid, box, parts, m, refreshed):
        if parts is not None:
            if tid >= 0:
                self.mem[tid] = {"box": box, "parts": parts, "age": 0, "seen": 0}
            self._count("outline")
            return [np.round(p).astype(np.int32) for p in parts]
        if m is not None and "parts" in m and not (refreshed and m["age"] >= 2 * self.every):
            m["age"] += 1
            m["seen"] = 0
            warped = _warp(m["parts"], m["box"], box)
            self._count("outline moved")
            return [np.round(p).astype(np.int32) for p in warped]
        self._count("box only")
        return None                          # no shape → drawn as a box

    # ------------------------------------------------------------ rails / wires
    def rail_line(self, parts, box, diag) -> tuple[np.ndarray, float] | None:
        """Centre line + width of a rail mask, or None when the mask is not a plausible rail of this box
        (too short, too wide = ballast / whole track, or far from where the rail runs in the box)."""
        if parts is None:
            return None
        ln = centerline_from_polygon(parts)
        if ln is None:
            return None
        bw, bh = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
        wd = polygon_width(parts, ln)
        if line_length(ln) < 0.45 * line_length(diag):
            return None
        if wd > max(6.0, 0.45 * min(bw, bh)):
            return None
        if mean_distance(ln, diag) > max(14.0, 0.33 * min(bw, bh)):
            return None
        return ln, wd

    def _rail(self, tid, c, box, parts, m, gray, img_w, refreshed):
        key = tid if tid >= 0 else None
        diag = line_from_box(gray, box, img_w, self.diag_mem, key, self.line_calib.get(c))
        got = self.rail_line(parts, box, diag)
        fresh = got is not None
        if fresh:
            line, width = got
            self._count("rail from mask")
        elif m is not None and "line" in m and m["age"] < 3 * self.every:
            line, width = _warp([m["line"]], m["box"], box)[0], m["width"]     # last good line, moved with the box
            self._count("rail moved")
        else:
            line, width = diag, default_width(img_w)                            # box only: the calibrated diagonal
            self._count("rail from box")
        line = resample_line(line, 16).astype(np.float64)
        if m is not None and "line" in m and self.smooth > 0:
            prev = _warp([m["line"]], m["box"], box)[0]
            if mean_distance(line, prev) <= 0.12 * max(line_length(line), 1.0):
                line = (1 - self.smooth) * line + self.smooth * prev          # steady line, no jitter
        width = float(min(max(width or 3.0, 3.0), max(6.0, img_w * 0.03)))
        if tid >= 0:
            self.mem[tid] = {"box": box, "line": line, "width": width, "seen": 0,
                             "age": 0 if fresh else ((m["age"] + 1) if m else 0)}
        outline = np.round(np.asarray(buffer_line(line, width), np.float64)).astype(np.int32)
        return outline if len(outline) >= 3 else None
