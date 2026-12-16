"""360° (equirectangular) camera support: render virtual perspective views and mosaics.

A 360 camera on a trolley sees everything at once – track below, OHE above, signals and masts at the sides.
Detectors work much better on normal (perspective) images, so every 360 frame is split into virtual cameras.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

# key, label, yaw (° right), pitch (° up), horizontal FOV (°)
VIEW_PRESETS = [
    ("front", "Front", 0, -8, 100),
    ("track", "Track ahead (down-front)", 0, -40, 100),
    ("close", "Track close-up (steep, ahead)", 0, -55, 85),
    ("down", "Under trolley (straight down)", 0, -88, 110),
    ("left", "Left side", -80, -5, 100),
    ("right", "Right side", 80, -5, 100),
    ("back", "Back", 180, -8, 100),
    ("ohe", "Up - OHE / wires", 0, 55, 100),
    ("left_up", "Left-up (masts, signals)", -75, 25, 100),
    ("right_up", "Right-up (masts, signals)", 75, 25, 100),
]
PRESET = {k: (lbl, y, p, f) for k, lbl, y, p, f in VIEW_PRESETS}
DEFAULT_VIEWS = ["track", "left", "right", "ohe"]


def is_equirect(w: int, h: int) -> bool:
    return h > 0 and abs(w / h - 2.0) < 0.04 and w >= 1920


def perspective_maps(src_w: int, src_h: int, yaw: float, pitch: float, fov: float, out_w: int, out_h: int):
    """cv2.remap maps for a virtual pinhole camera looking at (yaw, pitch)."""
    f = (out_w / 2) / math.tan(math.radians(fov) / 2)
    u, v = np.meshgrid(np.arange(out_w, dtype=np.float32) - (out_w - 1) / 2,
                       np.arange(out_h, dtype=np.float32) - (out_h - 1) / 2)
    x, y, z = u, v, np.full_like(u, f)
    n = np.sqrt(x * x + y * y + z * z)
    x, y, z = x / n, y / n, z / n
    p = math.radians(pitch)
    y2 = y * math.cos(p) - z * math.sin(p)
    z2 = y * math.sin(p) + z * math.cos(p)
    yw = math.radians(yaw)
    x3 = x * math.cos(yw) + z2 * math.sin(yw)
    z3 = -x * math.sin(yw) + z2 * math.cos(yw)
    lon = np.arctan2(x3, z3)
    lat = np.arcsin(np.clip(y2, -1, 1))
    mx = ((lon / (2 * math.pi) + 0.5) * src_w).astype(np.float32)
    my = ((lat / math.pi + 0.5) * src_h).astype(np.float32)
    mx = np.mod(mx, src_w).astype(np.float32)
    my = np.clip(my, 0, src_h - 1).astype(np.float32)
    return mx, my


class PanoViews:
    """Renders selected virtual views from equirectangular frames (maps are cached).

    `heading` (optional) follows the direction of travel through the video: {"frames": [...], "yaw": [...]}
    gives the forward yaw (degrees) at those frame numbers. 360 cameras with a direction lock keep the picture
    pointing one way while the track curves, so a fixed "front" would drift off the track; with a heading the
    views turn with the track. Turning an equirectangular frame round its vertical axis is a plain sideways
    shift, so this only adds an offset to the cached maps."""

    def __init__(self, views: list[str], out_w: int = 1280, out_h: int = 720, yaw_offset: float = 0.0,
                 heading: dict | None = None):
        self.views = [v for v in views if v in PRESET] or list(DEFAULT_VIEWS)
        self.out_w, self.out_h = int(out_w), int(out_h)
        self.yaw_offset = float(yaw_offset)
        self._maps = {}
        n = len(self.views)
        self.cols = 1 if n == 1 else 2 if n in (2, 4) else 3
        self.rows = math.ceil(n / self.cols)
        self.heading = None
        self._hf = self._hy = None
        self.set_heading(heading)

    def set_heading(self, heading: dict | None):
        self.heading = None
        self._hf = self._hy = None
        if heading and heading.get("frames") and len(heading["frames"]) == len(heading.get("yaw", [])):
            fr = np.asarray(heading["frames"], np.float64)
            order = np.argsort(fr)
            self._hf = fr[order]
            self._hy = np.degrees(np.unwrap(np.radians(np.asarray(heading["yaw"], np.float64)[order])))
            self.heading = {"frames": [int(v) for v in self._hf], "yaw": [round(float(v), 2) for v in
                                                                         np.asarray(heading["yaw"])[order]]}

    def yaw_at(self, idx) -> float:
        """Extra yaw (degrees) of the views at frame `idx` (0 without a heading)."""
        if self._hf is None or idx is None:
            return 0.0
        return float(np.interp(float(idx), self._hf, self._hy))

    def _shifted(self, mx: np.ndarray, src_w: int, idx) -> np.ndarray:
        d = self.yaw_at(idx)
        if not d:
            return mx
        return np.mod(mx + np.float32(d / 360.0 * src_w), np.float32(src_w)).astype(np.float32)

    def labels(self) -> list[str]:
        return [PRESET[v][0] for v in self.views]

    def _get_maps(self, src_w, src_h):
        key = (src_w, src_h)
        if key not in self._maps:
            ms = []
            for v in self.views:
                _, yaw, pitch, fov = PRESET[v]
                ms.append(perspective_maps(src_w, src_h, yaw + self.yaw_offset, pitch, fov, self.out_w, self.out_h))
            self._maps = {key: ms}
        return self._maps[key]

    def render(self, frame: np.ndarray, idx: int | None = None) -> list[np.ndarray]:
        h, w = frame.shape[:2]
        return [cv2.remap(frame, self._shifted(mx, w, idx), my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
                for mx, my in self._get_maps(w, h)]

    def offsets(self) -> list[tuple[int, int]]:
        return [((i % self.cols) * self.out_w, (i // self.cols) * self.out_h) for i in range(len(self.views))]

    def mosaic_size(self) -> tuple[int, int]:
        return self.cols * self.out_w, self.rows * self.out_h

    def compose(self, views: list[np.ndarray]) -> np.ndarray:
        W, H = self.mosaic_size()
        out = np.zeros((H, W, 3), np.uint8)
        for img, (ox, oy), lbl in zip(views, self.offsets(), self.labels()):
            out[oy:oy + self.out_h, ox:ox + self.out_w] = img
        return out

    def draw_labels(self, img: np.ndarray, scale: float = 1.0):
        """Tile names + separators (drawn on a display/export copy)."""
        for (ox, oy), lbl in zip(self.offsets(), self.labels()):
            x, y = int(ox * scale), int(oy * scale)
            w, h = int(self.out_w * scale), int(self.out_h * scale)
            cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), (60, 60, 60), 2)
            fs = max(0.5, 0.8 * scale * self.out_w / 1280)
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
            cv2.rectangle(img, (x + w - tw - 22, y + 8), (x + w - 8, y + th + 20), (20, 20, 20), -1)
            cv2.putText(img, lbl, (x + w - tw - 15, y + th + 13), cv2.FONT_HERSHEY_SIMPLEX, fs, (238, 211, 34), 2,
                        cv2.LINE_AA)
        return img

    def view_of(self, x: float, y: float) -> str:
        c = min(self.cols - 1, max(0, int(x // self.out_w)))
        r = min(self.rows - 1, max(0, int(y // self.out_h)))
        i = r * self.cols + c
        return PRESET[self.views[i]][0] if i < len(self.views) else ""

    def mosaic(self, frame: np.ndarray, idx: int | None = None) -> np.ndarray:
        return self.compose(self.render(frame, idx))

    def to_dict(self):
        d = {"views": self.views, "out_w": self.out_w, "out_h": self.out_h, "yaw_offset": self.yaw_offset}
        if self.heading:
            d["heading"] = self.heading
        return d


# --------------------------------------------------------------------------- back-projection
def inverse_maps(eq_w: int, eq_h: int, yaw: float, pitch: float, fov: float, out_w: int, out_h: int):
    """Maps that sample a perspective view for every pixel of an equirectangular frame (inside the view's
    footprint). Returns (x0, y0, mapx, mapy) where the maps cover the region [y0:y0+h, x0:x0+w]."""
    f = (out_w / 2) / math.tan(math.radians(fov) / 2)
    yw, p = math.radians(yaw), math.radians(pitch)

    def uv(px, py):
        lon = (px + 0.5) / eq_w * 2 * math.pi - math.pi
        lat = (py + 0.5) / eq_h * math.pi - math.pi / 2
        x3 = np.cos(lat) * np.sin(lon)
        y2 = np.sin(lat) * np.ones_like(lon)
        z3 = np.cos(lat) * np.cos(lon)
        x = x3 * math.cos(yw) - z3 * math.sin(yw)
        z2 = x3 * math.sin(yw) + z3 * math.cos(yw)
        y = y2 * math.cos(p) + z2 * math.sin(p)
        z = -y2 * math.sin(p) + z2 * math.cos(p)
        zs = np.where(z > 1e-4, z, 1e-4)
        u = x / zs * f + (out_w - 1) / 2
        v = y / zs * f + (out_h - 1) / 2
        ok = (z > 1e-4) & (u >= -1) & (u <= out_w) & (v >= -1) & (v <= out_h)
        return u, v, ok

    # coarse pass → footprint bounding box
    step = 8
    cx, cy = np.meshgrid(np.arange(0, eq_w, step, dtype=np.float32), np.arange(0, eq_h, step, dtype=np.float32))
    _, _, ok = uv(cx, cy)
    if not ok.any():
        return 0, 0, None, None
    ys, xs = np.nonzero(ok)
    y0, y1 = max(0, ys.min() * step - step), min(eq_h, ys.max() * step + 2 * step)
    cols = np.unique(xs)
    if cols.min() == 0 and cols.max() == ok.shape[1] - 1:     # wraps around the ±180° seam
        x0, x1 = 0, eq_w
    else:
        x0, x1 = max(0, cols.min() * step - step), min(eq_w, cols.max() * step + 2 * step)
    gx, gy = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
    u, v, ok = uv(gx, gy)
    u = np.where(ok, u, -10).astype(np.float32)
    v = np.where(ok, v, -10).astype(np.float32)
    return int(x0), int(y0), u, v


class PanoComposer:
    """Projects annotated perspective views back into the equirectangular (360°) frame."""

    def __init__(self, pano: PanoViews, eq_w: int, eq_h: int):
        self.pano = pano
        self.eq_w, self.eq_h = int(eq_w), int(eq_h)
        self.maps = []
        for v in pano.views:
            _, yaw, pitch, fov = PRESET[v]
            self.maps.append(inverse_maps(self.eq_w, self.eq_h, yaw + pano.yaw_offset, pitch, fov,
                                          pano.out_w, pano.out_h))

    def compose(self, eq: np.ndarray, annotated: list[np.ndarray], masks: list[np.ndarray], yaw: float = 0.0
                ) -> np.ndarray:
        """`yaw`: the views' heading turn at this frame (PanoViews.yaw_at) – the overlay is turned with it."""
        if eq.shape[1] != self.eq_w or eq.shape[0] != self.eq_h:
            eq = cv2.resize(eq, (self.eq_w, self.eq_h), interpolation=cv2.INTER_AREA)
        shift = int(round(yaw / 360.0 * self.eq_w)) % self.eq_w if yaw else 0
        if shift:
            return np.roll(self._compose(np.roll(eq, -shift, axis=1), annotated, masks), shift, axis=1)
        return self._compose(eq, annotated, masks)

    def _compose(self, eq, annotated, masks):
        out = eq.copy()
        for (x0, y0, mx, my), img, m in zip(self.maps, annotated, masks):
            if mx is None or m is None or not m.any():
                continue
            wm = cv2.remap(m, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            if not wm.any():
                continue
            warped = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            h, w = wm.shape[:2]
            roi = out[y0:y0 + h, x0:x0 + w]
            sel = wm > 0
            roi[sel] = warped[sel]
        return out


def overlay_mask(annotated: np.ndarray, original: np.ndarray) -> np.ndarray:
    """Pixels changed by drawing (boxes, labels, trails…)."""
    d = cv2.absdiff(annotated, original).max(axis=2)
    m = (d > 10).astype(np.uint8) * 255
    return cv2.dilate(m, np.ones((3, 3), np.uint8))


# --------------------------------------------------------------------------- 360 metadata
_SPHERICAL_UUID = bytes.fromhex("ffcc8263f8554a938814587a02521fdd")
_SPHERICAL_XML = (
    '<?xml version="1.0"?><rdf:SphericalVideo xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
    'xmlns:GSpherical="http://ns.google.com/videos/1.0/spherical/">'
    "<GSpherical:Spherical>true</GSpherical:Spherical><GSpherical:Stitched>true</GSpherical:Stitched>"
    "<GSpherical:StitchingSoftware>VisionTrack Studio</GSpherical:StitchingSoftware>"
    "<GSpherical:ProjectionType>equirectangular</GSpherical:ProjectionType></rdf:SphericalVideo>").encode()


def _boxes(buf: bytes, start: int, end: int):
    i = start
    while i + 8 <= end:
        size = int.from_bytes(buf[i:i + 4], "big")
        typ = buf[i + 4:i + 8]
        hdr = 8
        if size == 1:
            size = int.from_bytes(buf[i + 8:i + 16], "big")
            hdr = 16
        elif size == 0:
            size = end - i
        if size < hdr:
            break
        yield i, size, typ, hdr
        i += size


def inject_spherical_metadata(path: str) -> bool:
    """Mark an MP4 as a 360° equirectangular video (Google Spherical Video V1), so 360 players
    (VLC, YouTube, Insta360 Player…) show it as a 360° sphere."""
    import os

    size = os.path.getsize(path)
    top = []
    with open(path, "rb") as f:
        i = 0
        while i + 8 <= size:
            f.seek(i)
            h = f.read(16)
            bsize = int.from_bytes(h[0:4], "big")
            typ = h[4:8]
            if bsize == 1:
                bsize = int.from_bytes(h[8:16], "big")
            elif bsize == 0:
                bsize = size - i
            if bsize < 8:
                return False
            top.append((i, bsize, typ))
            i += bsize
        moov = next((b for b in top if b[2] == b"moov"), None)
        mdat = next((b for b in top if b[2] == b"mdat"), None)
        if moov is None:
            return False
        f.seek(moov[0])
        mbuf = bytearray(f.read(moov[1]))
    if _SPHERICAL_UUID in mbuf:
        return True
    uuid_box = (8 + 16 + len(_SPHERICAL_XML)).to_bytes(4, "big") + b"uuid" + _SPHERICAL_UUID + _SPHERICAL_XML
    # find the video trak
    target = None
    for off, bsz, typ, hdr in _boxes(mbuf, 8, len(mbuf)):
        if typ != b"trak":
            continue
        if b"vide" in bytes(mbuf[off:off + bsz]) and b"hdlr" in bytes(mbuf[off:off + bsz]):
            target = (off, bsz)
            break
    if target is None:
        return False
    toff, tsz = target
    new = bytearray(mbuf[:toff + tsz]) + uuid_box + mbuf[toff + tsz:]
    delta = len(uuid_box)
    new[toff:toff + 4] = (tsz + delta).to_bytes(4, "big")
    new[0:4] = (len(new)).to_bytes(4, "big")
    # moov before mdat → chunk offsets move
    if mdat is not None and moov[0] < mdat[0]:
        _shift_chunk_offsets(new, delta)
    tmp = path + ".tmp360"
    with open(path, "rb") as src, open(tmp, "wb") as dst:
        for off, bsz, typ in top:
            if typ == b"moov":
                dst.write(new)
            else:
                src.seek(off)
                left = bsz
                while left > 0:
                    chunk = src.read(min(left, 8 << 20))
                    if not chunk:
                        break
                    dst.write(chunk)
                    left -= len(chunk)
    os.replace(tmp, path)
    return True


def _shift_chunk_offsets(moov: bytearray, delta: int):
    def walk(start, end):
        for off, bsz, typ, hdr in _boxes(moov, start, end):
            if typ in (b"trak", b"mdia", b"minf", b"stbl", b"edts"):
                walk(off + hdr, off + bsz)
            elif typ == b"stco":
                n = int.from_bytes(moov[off + 12:off + 16], "big")
                for k in range(n):
                    p = off + 16 + 4 * k
                    moov[p:p + 4] = (int.from_bytes(moov[p:p + 4], "big") + delta).to_bytes(4, "big")
            elif typ == b"co64":
                n = int.from_bytes(moov[off + 12:off + 16], "big")
                for k in range(n):
                    p = off + 16 + 8 * k
                    moov[p:p + 8] = (int.from_bytes(moov[p:p + 8], "big") + delta).to_bytes(8, "big")
    walk(8, len(moov))
