"""Clean-up of raw AI detections before they are shown as labels.

Raw detectors (zero-shot, example-based and freshly trained models) typically return
  * several overlapping pieces of one tall object (an OHE mast close to the camera),
  * the same object twice under two different classes,
  * one huge box over half of the picture,
  * duplicates from the full-image pass and the small-part tiles.
This module merges / removes those, so the user only has to check sensible labels.
"""
from __future__ import annotations

import numpy as np


def _bbox(s) -> tuple[float, float, float, float]:
    pts = np.asarray(s["points"], dtype=np.float64).reshape(-1, 2)
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def _inter(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(a) -> float:
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def _union_polygon(polys: list, box) -> list:
    """Union of several polygons (rasterised inside their common box)."""
    import cv2

    from .engine import mask_to_polygon

    x1, y1, x2, y2 = box
    sc = min(1.0, 1200.0 / max(1.0, max(x2 - x1, y2 - y1)))
    w, h = int((x2 - x1) * sc) + 3, int((y2 - y1) * sc) + 3
    m = np.zeros((h, w), np.uint8)
    for pts in polys:
        q = ((np.asarray(pts, np.float64) - [x1, y1]) * sc + 1).astype(np.int32)
        cv2.fillPoly(m, [q], 1)
    poly = mask_to_polygon(m.astype(np.float32))
    return [[round((px - 1) / sc + x1, 2), round((py - 1) / sc + y1, 2)] for px, py in poly]


def clean_shapes(shapes: list[dict], img_w: int, img_h: int, area_classes: set[int] | None = None,
                 merge_thr: float = 0.6, cross_iou: float = 0.8, max_area: float = 0.55) -> list[dict]:
    """
    area_classes: classes that may legitimately cover a large area (ballast bed, vegetation, rails…).
    merge_thr:   same-class boxes whose overlap / smaller-area ≥ this are pieces of one object → merged.
    cross_iou:   two different classes on (almost) the same box → keep the more confident one.
    max_area:    boxes larger than this share of the image are dropped (except area classes).
    """
    area_classes = area_classes or set()
    img_area = float(max(1, img_w * img_h))
    items = []
    for s in shapes:
        b = _bbox(s)
        if _area(b) < 4:
            continue
        if s["cls"] not in area_classes and _area(b) / img_area > max_area:
            continue
        items.append([s, b])
    items.sort(key=lambda t: -(t[0].get("conf") or 0))

    # 1) same class: merge pieces of one object into one label
    merged: list[list] = []
    for s, b in items:
        hit = None
        if s["cls"] not in area_classes or s["type"] == "box":
            for m in merged:
                if m[0]["cls"] != s["cls"]:
                    continue
                inter = _inter(b, m[1])
                if inter and inter / max(1e-6, min(_area(b), _area(m[1]))) >= merge_thr:
                    hit = m
                    break
        if hit is None:
            merged.append([dict(s), b, [s]])
            continue
        hit[2].append(s)
        u = (min(b[0], hit[1][0]), min(b[1], hit[1][1]), max(b[2], hit[1][2]), max(b[3], hit[1][3]))
        hit[1] = u
    out = []
    for s, b, parts in merged:
        if len(parts) > 1:
            if s["type"] == "polygon":
                polys = [p["points"] for p in parts if p["type"] == "polygon"]
                poly = _union_polygon(polys, b) if polys else []
                if len(poly) >= 3:
                    s["points"] = poly
                else:
                    s["type"] = "box"
                    s["points"] = [[round(b[0], 2), round(b[1], 2)], [round(b[2], 2), round(b[3], 2)]]
            else:
                s["points"] = [[round(b[0], 2), round(b[1], 2)], [round(b[2], 2), round(b[3], 2)]]
        out.append((s, _bbox(s)))

    # 2) different classes on the same object → keep the more confident one
    keep = []
    for s, b in out:
        dup = False
        for k, kb in keep:
            if k["cls"] == s["cls"]:
                continue
            inter = _inter(b, kb)
            if inter and inter / (_area(b) + _area(kb) - inter) >= cross_iou:
                dup = True
                break
        if not dup:
            keep.append((s, b))
    return [s for s, _ in keep]
