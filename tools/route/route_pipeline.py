"""LALSOT route pipeline – stages run by route_runner.py on the user's PC (GPU).

Each stage is a function stage(job, **params) -> JSON-able result, registered in STAGES.
job.report(i, n, msg) / job.log(msg) write progress; job.stop_requested asks to stop early.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_ROOT = HERE.parents[1]

# this file is re-loaded for every job: load the app's modules fresh too, so updated app files are used
for _m in [m for m in list(sys.modules) if m == "app" or m.startswith("app.")]:
    del sys.modules[_m]
WORK = HERE / "work"


def _local_config() -> dict:
    """PC-specific paths. tools/route/route_config.json (kept out of git) overrides the defaults below;
    copy route_config.example.json to route_config.json on a new PC and set its paths there."""
    f = HERE / "route_config.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except Exception as e:
        print(f"route_config.json could not be read ({e}) - using the default paths", flush=True)
        return {}


LOCAL_CFG = _local_config()
VIDEOS = LOCAL_CFG.get("videos") or {"p1": r"D:\LALSOT\main\part 1.mp4", "p2": r"D:\LALSOT\main\part 2.mp4"}


def _jsonable(o):
    try:
        json.dumps(o)
        return o
    except Exception:
        return str(o)


def _imwrite(path: Path, img, q=88):
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if ok:
        buf.tofile(str(path))
    return ok


def _read_at(cap, sec):
    import cv2

    cap.set(cv2.CAP_PROP_POS_MSEC, float(sec) * 1000.0)
    ok, fr = cap.read()
    return fr if ok else None


# ------------------------------------------------------------------ 0) probe
def probe(job, videos: dict | None = None):
    """Video facts, decode speed, GPU, disk space, sample frames and the direction of travel."""
    import cv2
    import numpy as np

    from app.ai.engine import ENGINE
    from app.ai.pano import perspective_maps

    out = WORK / "probe"
    out.mkdir(parents=True, exist_ok=True)
    res = {"python": sys.version.split()[0], "cv2": cv2.__version__, "app_root": str(APP_ROOT)}
    try:
        import torch
        import ultralytics

        res["torch"] = torch.__version__
        res["ultralytics"] = ultralytics.__version__
    except Exception as e:
        res["torch"] = f"error {e}"
    job.log("checking GPU")
    info = ENGINE.torch_info()
    res["gpu"] = {k: _jsonable(v) for k, v in info.items()}
    res["device"] = ENGINE.device()
    for d in ("C:\\", "D:\\"):
        try:
            u = shutil.disk_usage(d)
            res[f"free_{d[0]}"] = round(u.free / 1e9, 1)
        except Exception:
            pass
    res["ffmpeg"] = shutil.which("ffmpeg")
    try:
        import imageio_ffmpeg  # noqa: F401

        res["imageio_ffmpeg"] = True
    except Exception:
        res["imageio_ffmpeg"] = False
    vids = videos or VIDEOS
    res["videos"] = {}
    for vk, path in vids.items():
        job.log(f"probing {path}")
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            res["videos"][vk] = {"error": "cannot open"}
            continue
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        fourcc = "".join(chr((cc >> 8 * i) & 0xFF) for i in range(4)) if cc else ""
        v = {"w": w, "h": h, "fps": round(fps, 3), "frames": n, "duration_s": round(n / fps, 1) if fps else 0,
             "fourcc": fourcc, "size_gb": round(os.path.getsize(path) / 1e9, 2)}
        # decode speed (sequential) and seek speed
        t = time.time()
        k = 0
        for _ in range(45):
            ok, fr = cap.read()
            if not ok:
                break
            k += 1
        v["decode_fps"] = round(k / max(1e-6, time.time() - t), 2)
        t = time.time()
        for _ in range(45):
            if not cap.grab():
                break
        v["grab_fps"] = round(45 / max(1e-6, time.time() - t), 2)
        dur = v["duration_s"]
        t = time.time()
        for f in (0.2, 0.5, 0.8):
            _read_at(cap, dur * f)
        v["seek_s"] = round((time.time() - t) / 3, 2)
        # sample frames
        times = [30.0, 30.5, dur * 0.25, dur * 0.5, dur * 0.75, max(1.0, dur - 20)]
        v["samples"] = []
        for ti in times:
            fr = _read_at(cap, ti)
            if fr is None:
                continue
            small = cv2.resize(fr, (2048, 1024), interpolation=cv2.INTER_AREA)
            name = f"{vk}_eq_{int(ti * 10):06d}.jpg"
            _imwrite(out / name, small, 85)
            v["samples"].append(name)
            if ti in (30.0, dur * 0.5):
                for yaw in (0, 90, 180, 270):
                    mx, my = perspective_maps(fr.shape[1], fr.shape[0], yaw, -10, 100, 960, 540)
                    pv = cv2.remap(fr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
                    _imwrite(out / f"{vk}_yaw{yaw:03d}_{int(ti):05d}.jpg", pv, 85)
        # direction of travel from optical flow (focus of expansion on the horizon band)
        foes = []
        for ti in (30.0, dur * 0.3, dur * 0.5, dur * 0.7):
            a, b = _read_at(cap, ti), _read_at(cap, ti + 0.4)
            if a is None or b is None:
                continue
            ga = cv2.cvtColor(cv2.resize(a, (1024, 512), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            gb = cv2.cvtColor(cv2.resize(b, (1024, 512), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            flow = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 4, 21, 3, 5, 1.1, 0)
            band = flow[200:330, :, 0]                       # horizontal flow, rows near the horizon
            u = np.median(band, axis=0)
            u = np.convolve(np.concatenate([u[-40:], u, u[:40]]), np.ones(31) / 31, "same")[40:-40]
            kk = 60       # flow points away from the travel direction: u < 0 left of it, u > 0 right of it
            right = np.stack([np.roll(u, -j) for j in range(1, kk)]).mean(0)
            left = np.stack([np.roll(u, j) for j in range(1, kk)]).mean(0)
            score = right - left
            c = int(np.argmax(score))
            foes.append({"t": round(ti, 1), "yaw_travel": round(c / len(u) * 360 - 180, 1),
                         "strength": round(float(score[c]), 3), "mean_abs_u": round(float(np.abs(u).mean()), 3)})
        v["travel"] = foes
        cap.release()
        res["videos"][vk] = v
        job.log(f"{vk}: {w}x{h} {fps:.2f} fps {v['duration_s']} s, decode {v['decode_fps']} fps, travel {foes}")
    (out / "probe.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


# ------------------------------------------------------------------ heading (direction of travel) per frame
def canopy_yaw(eq):
    """Yaw (deg) of the trolley canopy = the BACKWARD direction (largest smooth patch below the horizon)."""
    import cv2
    import numpy as np

    W, H = 1024, 512
    im = cv2.resize(eq, (W, H), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 1.2).astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    y0, y1 = int(H * 0.56), int(H * 0.84)
    sm = (mag[y0:y1] < 10).astype(np.uint8)
    sm = cv2.morphologyEx(sm, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(np.hstack([sm, sm]), 8)
    best = None
    for i in range(1, n):
        if st[i][2] > W * 0.6:
            continue
        if best is None or st[i][4] > best[1]:
            best = (i, st[i][4], cen[i][0])
    if best is None:
        return None, 0
    return (best[2] % W) / W * 360 - 180, int(best[1])


def vp_yaw(eq, yaw0, pitch=-12.0, fov=90.0):
    """Refine a forward heading with the vanishing point of the rails seen in a view along yaw0.
    Returns (yaw, ok)."""
    import cv2
    import numpy as np

    from app.ai.pano import perspective_maps

    Wv, Hv = 800, 450
    mx, my = perspective_maps(eq.shape[1], eq.shape[0], yaw0, pitch, fov, Wv, Hv)
    v = cv2.remap(eq, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    g = cv2.cvtColor(v, cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 60, 160)
    e[: int(Hv * 0.45)] = 0
    lines = cv2.HoughLinesP(e, 1, np.pi / 360, 60, minLineLength=60, maxLineGap=8)
    if lines is None:
        return yaw0, False
    L = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        if min(ang, 180 - ang) < 20:
            continue
        L.append((x1, y1, x2, y2, math.hypot(x2 - x1, y2 - y1)))
    if len(L) < 2:
        return yaw0, False
    L = np.array(L, np.float64)
    d = L[:, 2:4] - L[:, 0:2]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    nrm = np.stack([-d[:, 1], d[:, 0]], 1)
    c = (nrm * L[:, 0:2]).sum(1)
    w = L[:, 4]
    f = (Wv / 2) / math.tan(math.radians(fov) / 2)
    horizon = (Hv - 1) / 2 - f * math.tan(math.radians(-pitch))
    best, bestp = -1.0, None
    rng = np.random.default_rng(0)
    for _ in range(300):
        i, j = rng.choice(len(L), 2, replace=False)
        A = np.stack([nrm[i], nrm[j]])
        if abs(np.linalg.det(A)) < 1e-3:
            continue
        p = np.linalg.solve(A, [c[i], c[j]])
        if not (-Wv * 0.25 < p[0] < Wv * 1.25 and abs(p[1] - horizon) < 70):
            continue
        sc = w[np.abs(nrm @ p - c) < 6].sum()
        if sc > best:
            best, bestp = sc, p
    if bestp is None:
        return yaw0, False
    inl = np.abs(nrm @ bestp - c) < 6
    if inl.sum() < 2:
        return yaw0, False
    p = np.linalg.lstsq(nrm[inl] * w[inl, None], c[inl] * w[inl], rcond=None)[0]
    if abs(p[1] - horizon) > 80:
        return yaw0, False
    return yaw0 + math.degrees(math.atan2(p[0] - (Wv - 1) / 2, f)), True


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def estimate_heading(eq_small):
    """Forward yaw (deg) of one equirect frame (about 2048×1024): opposite the canopy, refined on the rails."""
    cy, area = canopy_yaw(eq_small)
    if cy is None:
        return None, {"canopy": None}
    y0 = wrap180(cy + 180)
    y1, ok1 = vp_yaw(eq_small, y0)
    info = {"canopy": round(cy, 1), "area": area, "vp1": ok1}
    if ok1 and abs(wrap180(y1 - y0)) < 45:
        y2, ok2 = vp_yaw(eq_small, y1)
        if ok2 and abs(wrap180(y2 - y1)) < 10:
            info["vp2"] = True
            return wrap180(y2), info
        return wrap180(y1), info
    return y0, info


def smooth_heading(times, yaws, win_s=4.0):
    """Outlier-robust smoothing of a heading series (deg, wraps at ±180)."""
    import numpy as np

    t = np.asarray(times, np.float64)
    y = np.unwrap(np.radians(np.asarray(yaws, np.float64)))
    y = np.degrees(y)
    med = np.array([np.median(y[(t >= ti - win_s) & (t <= ti + win_s)]) for ti in t])
    good = np.abs(y - med) < 15
    if good.sum() >= 2:
        y2 = np.interp(t, t[good], y[good])
    else:
        y2 = med
    out = np.array([y2[(t >= ti - win_s / 2) & (t <= ti + win_s / 2)].mean() for ti in t])
    return [float(wrap180(v)) for v in out], [bool(g) for g in good]


# ------------------------------------------------------------------ 1) scan the videos
def scan(job, videos: dict | None = None, heading_every_s: float = 0.5, align_every_s: float = 1.0,
         keep_every_s: float = 4.0, start_s: float = 1.0):
    """One sequential pass per video: heading every 0.5 s, small 360 thumbnails every 1 s (route alignment),
    full-resolution 360 frames every 4 s (training images). Results in work/<video>/."""
    import cv2

    vids = videos or VIDEOS
    res = {}
    for vk, path in vids.items():
        out = WORK / vk
        (out / "align").mkdir(parents=True, exist_ok=True)
        (out / "frames").mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        h_step = max(1, int(round(heading_every_s * fps)))
        a_step = max(1, int(round(align_every_s * fps)))
        k_step = max(1, int(round(keep_every_s * fps)))
        first = int(start_s * fps)
        rows = []
        idx = -1
        t0 = time.time()
        while True:
            if job.stop_requested:
                break
            if not cap.grab():
                break
            idx += 1
            if idx < first:
                continue
            rel = idx - first
            need_h, need_a, need_k = rel % h_step == 0, rel % a_step == 0, rel % k_step == 0
            if not (need_h or need_a or need_k):
                continue
            ok, fr = cap.retrieve()
            if not ok or fr is None:
                continue
            small = cv2.resize(fr, (2048, 1024), interpolation=cv2.INTER_AREA)
            if need_h:
                yaw, info = estimate_heading(small)
                rows.append({"frame": idx, "t": round(idx / fps, 3), "yaw": None if yaw is None else round(yaw, 2),
                             **info})
            if need_a:
                _imwrite(out / "align" / f"{vk}_{idx:06d}.jpg", cv2.resize(small, (1024, 512),
                                                                          interpolation=cv2.INTER_AREA), 85)
            if need_k:
                _imwrite(out / "frames" / f"{vk}_{idx:06d}.jpg", fr, 92)
            if idx % (a_step * 5) == 0:
                el = time.time() - t0
                job.report(idx, n, f"{vk}: frame {idx}/{n} ({idx / max(el, 1e-6):.1f} fps)")
        cap.release()
        ts = [r["t"] for r in rows if r["yaw"] is not None]
        ys = [r["yaw"] for r in rows if r["yaw"] is not None]
        sm, good = smooth_heading(ts, ys) if len(ts) >= 3 else (ys, [True] * len(ys))
        k = 0
        for r in rows:
            if r["yaw"] is not None:
                r["smooth"], r["good"] = round(sm[k], 2), good[k]
                k += 1
        (out / "heading.json").write_text(json.dumps({"video": path, "fps": fps, "frames": n, "rows": rows},
                                                     indent=0), encoding="utf-8")
        res[vk] = {"frames_read": idx + 1, "heading_samples": len(rows), "outliers": sum(1 for g in good if not g),
                   "kept_frames": len(list((out / "frames").glob("*.jpg"))), "seconds": round(time.time() - t0)}
        job.log(f"{vk} scanned: {res[vk]}")
    return res


# ------------------------------------------------------------------ 2) build the project
PROJECT_DIR = APP_ROOT / "projects" / "LALSOT_route"
VIEWS = ["front", "track", "close", "left", "right", "ohe"]
EXTRA_CLASSES = ["OHE wire", "Check rail", "Mast foundation", "LC gate", "Cable marker", "Anchor wire",
                 "Missing ERC clip", "Vegetation on track", "Foreign object", "Joint gap"]
CUSTOM_CLASSES = [  # not in the railway template, but all over this route (keeps them out of masts / signals)
    {"name": "Lamp post", "group": "Track-side", "shape": "box", "defect": False,
     "prompt": "street light pole with a lamp | platform lamp post | tall thin light pole",
     "hint": "Platform / yard light pole (not an OHE mast, not a signal)."},
]
THRESHOLDS = {"Rail": 0.25, "PSC sleeper": 0.3, "Km post": 0.35, "Km post@text": 0.4, "Wooden sleeper": 0.5,
              "OHE mast": 0.45, "Cantilever": 0.3, "OHE insulator": 0.35, "OHE portal": 0.25,
              "Mast number plate": 0.35, "Colour light signal": 0.35, "Signal post": 0.45, "Location box": 0.55,
              "Sign board": 0.35, "LC gate": 0.5, "Mast foundation": None, "Point machine": 0.5,
              "Fish plate joint": 0.5, "ERC clip": None, "Cable marker": None, "Lamp post": 0.4}
RAILVIEW_MODEL = (LOCAL_CFG.get("base_model")
                  or r"C:\Users\Abcom\Documents\railview model DB\railview\models\model_20261129_102047.pt")


def heading_dict(vk: str) -> dict:
    """{"frames", "yaw"} (smoothed forward yaw) of a scanned video."""
    h = json.loads((WORK / vk / "heading.json").read_text(encoding="utf-8"))
    rows = [r for r in h["rows"] if r.get("smooth") is not None]
    return {"frames": [r["frame"] for r in rows], "yaw": [r["smooth"] for r in rows]}


def analysis_stem(video_path: str) -> str:
    """Same file name the Video Tracking page uses for a video's saved results."""
    import hashlib

    h = hashlib.md5(str(Path(video_path).resolve()).lower().encode()).hexdigest()[:8]
    stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in Path(video_path).stem)[:40]
    return f"{stem}_{h}"


def open_project():
    from app.project import Project

    return Project.open(PROJECT_DIR)


def build(job, views: list | None = None, out_w: int = 1280, out_h: int = 720, videos: dict | None = None):
    """Create the LALSOT project (railway classes) and add every kept 360 frame as 6 camera views."""
    import cv2
    import numpy as np

    from app.ai.pano import PRESET, PanoViews
    from app.project import Project
    from app.railway import template_class_dicts

    views = views or VIEWS
    vids = videos or VIDEOS
    if (PROJECT_DIR / "project.json").exists():
        p = Project.open(PROJECT_DIR)
    else:
        base = ["Rail", "Fish plate joint", "PSC sleeper", "Wooden sleeper", "Steel sleeper", "Ballast bed", "ERC clip",
                "Tongue rail", "Crossing nose", "Point machine", "OHE mast", "Cantilever", "OHE insulator",
                "OHE portal", "Mast number plate", "Colour light signal", "Signal post", "Location box",
                "Axle counter", "Sign board", "Km post"]
        p = Project.create(PROJECT_DIR, "LALSOT route", template_class_dicts(base + EXTRA_CLASSES),
                           "LALSOT route – two trolley runs (part 1, part 2) with a 360° camera. Images are 6 camera "
                           "views cut from the 360 video, turned with the direction of travel.")
    for c in CUSTOM_CLASSES:
        if p.class_index(c["name"]) < 0:
            p.add_class(c["name"], prompt=c["prompt"], group=c["group"], shape=c["shape"], defect=c["defect"],
                        hint=c["hint"])
    p.meta["route"] = {"videos": vids, "views": views, "view_size": [out_w, out_h],
                       "view_names": {v: PRESET[v][0] for v in views}}
    ana = p.videos_dir / ".analysis"
    ana.mkdir(parents=True, exist_ok=True)
    added = 0
    for vk, path in vids.items():
        hd = heading_dict(vk)
        (ana / f"{analysis_stem(path)}.heading.json").write_text(
            json.dumps({"video": path, **hd}), encoding="utf-8")
        pv = PanoViews(views, out_w, out_h, 0.0, heading=hd)
        frames = sorted((WORK / vk / "frames").glob("*.jpg"))
        fps = json.loads((WORK / vk / "heading.json").read_text(encoding="utf-8"))["fps"]
        for i, f in enumerate(frames):
            if job.stop_requested:
                break
            idx = int(f.stem.split("_")[-1])
            names = [f"{vk}_t{idx:06d}_{v}.jpg" for v in views]
            if all(n in p.images for n in names):
                continue
            img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            for v, im, name in zip(views, pv.render(img, idx), names):
                if name in p.images:
                    continue
                dst = p.images_dir / name
                ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok:
                    continue
                buf.tofile(str(dst))
                k = p.register_image_file(dst)
                if k:
                    p.images[k]["source"] = f"{Path(path).name} @ {idx / fps:.1f} s · {PRESET[v][0]}"
                    p.images[k]["video"] = {"part": vk, "frame": idx, "t": round(idx / fps, 2), "view": v}
                    added += 1
            job.report(i + 1, len(frames), f"{vk}: frame {i + 1}/{len(frames)} → {added} images")
            if i % 20 == 0:
                p.save()
        p.save()
    p.save()
    return {"project": str(PROJECT_DIR), "images": len(p.order), "added": added, "classes": len(p.classes)}


# ------------------------------------------------------------------ 3) automatic labels
# Zero-shot (text) classes: descriptions + the views where they can appear
TEXT_CLASSES = {
    "OHE mast": (["steel lattice electric pole beside railway track", "overhead line mast", "tall metal pole with "
                  "cross arm beside railway", "steel H-beam pole"], ["front", "left", "right", "track"]),
    "Lamp post": (["street light pole with a lamp", "platform lamp post", "tall thin light pole"],
                  ["front", "left", "right"]),
    "Cantilever": (["railway overhead cantilever bracket arm", "horizontal steel tube bracket on a pole holding "
                    "overhead wires"], ["front", "ohe", "left", "right"]),
    "OHE insulator": (["ceramic insulator on overhead railway line", "brown porcelain disc insulator",
                       "white insulator rod"], ["front", "ohe", "left", "right"]),
    "OHE portal": (["steel portal gantry across railway tracks", "overhead structure spanning tracks"],
                   ["front", "ohe", "left", "right"]),
    "Mast number plate": (["small yellow number plate on a pole", "number board on electric pole"],
                          ["front", "left", "right", "track"]),
    "Colour light signal": (["railway signal head with lights", "railway signal lamp", "traffic light"],
                            ["front", "left", "right"]),
    "Signal post": (["railway signal post with ladder", "signal pole"], ["front", "left", "right"]),
    "Location box": (["grey metal electrical cabinet beside railway", "relay box", "metal box on a concrete base"],
                     ["front", "left", "right", "track"]),
    "Sign board": (["railway sign board", "speed limit board", "whistle board", "station name board",
                    "black rectangular sign board on a post", "yellow warning board on a post"],
                   ["front", "left", "right", "track"]),
    "Km post": (["concrete kilometre post with painted numbers", "white concrete marker post with black numbers",
                 "small white concrete pillar beside railway"], ["front", "left", "right", "track"]),
    "LC gate": (["level crossing gate", "boom barrier across road"], ["front", "left", "right"]),
    "Mast foundation": (["square concrete foundation block of a pole", "concrete base of a mast"],
                        ["front", "left", "right", "track"]),
    "Point machine": (["point machine motor box beside track", "electric switch machine"], ["track", "close", "front"]),
    "Fish plate joint": (["rail joint with fish plate and bolts", "steel plate bolted to the side of a rail"],
                         ["close", "track"]),
    "ERC clip": (["elastic rail clip", "metal spring clip holding a rail to a concrete sleeper"], ["close"]),
    "Cable marker": (["small concrete cable marker block", "small white concrete marker stone"],
                     ["track", "left", "right", "front"]),
}
MODEL_CLASSES = {"Rail", "PSC sleeper", "Km post", "Wooden sleeper"}      # learnt well by the railview model
# (Km post also has a text description: the railview model knows only a few of them)


def _view_of(key: str) -> str:
    return key.rsplit("_", 1)[-1].split(".")[0]


def label(job, keys: list | None = None, yoloe: str = "yoloe-26l-seg.pt", text_conf: float = 0.05,
          model_conf: float = 0.2, imgsz: int = 1280, out: str = "labels_raw.json"):
    """Raw detections for every project image (kept with their scores in work/<out>; `apply_labels` turns
    them into project labels with per-class thresholds)."""
    import cv2
    import numpy as np

    from app.ai.engine import ENGINE, mask_to_polygon
    from app.ai.lines import centerline_from_polygon, line_from_box, line_length, polygon_width, to_gray
    from app.config import SETTINGS

    p = open_project()
    names = p.class_names()
    keys = keys or list(p.order)
    raw_path = WORK / out
    raw = json.loads(raw_path.read_text(encoding="utf-8")) if raw_path.exists() else {}
    # 1) the railview model (rails, sleepers, km posts)
    model = RAILVIEW_MODEL
    if not Path(model).exists():
        raise FileNotFoundError(f"base model not found: {model} - set \"base_model\" in tools/route/route_config.json")
    cls_map = ENGINE.model_class_map(model, p.class_lookup())
    m = ENGINE.get_yolo(model)
    dev = ENGINE.device()
    job.log(f"railview model classes mapped: {len(cls_map)}; device {dev}")
    # 2) YOLOE text prompts
    try:
        SETTINGS.data["yoloe_model"] = yoloe
        ENGINE.get_yoloe()
    except Exception as e:
        job.log(f"{yoloe} not available ({e}) – using yoloe-26s-seg.pt")
        SETTINGS.data["yoloe_model"] = "yoloe-26s-seg.pt"
        ENGINE.reset_device_cache()
    tnames = [n for n in TEXT_CLASSES if n in names]
    job.log(f"text classes: {tnames}")
    prompts = [TEXT_CLASSES[n][0] for n in tnames]
    sam = ENGINE.get_sam()
    rail = p.class_index("Rail")
    for i, k in enumerate(keys):
        if job.stop_requested:
            break
        if k in raw:
            continue
        path = str(p.image_path(k))
        view = _view_of(k)
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        H, W = img.shape[:2]
        dets = []
        r = m.predict(img, conf=model_conf, iou=0.6, imgsz=imgsz, device=dev, verbose=False)[0]
        if r.boxes is not None:
            for (x1, y1, x2, y2), c, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                                               r.boxes.conf.cpu().numpy()):
                j = cls_map.get(int(c), -1)
                if j < 0 or names[j] not in MODEL_CLASSES:
                    continue
                dets.append({"cls": j, "src": "model", "conf": round(float(cf), 3),
                             "box": [round(float(v), 1) for v in (x1, y1, x2, y2)]})
        # rails: SAM outline -> centre line with the rail's own width
        rb = [d for d in dets if d["cls"] == rail]
        if rb:
            gray = to_gray(img)
            try:
                rs = sam(img, bboxes=[d["box"] for d in rb], device=dev, verbose=False)[0]
                masks = rs.masks.data.cpu().numpy() if rs.masks is not None else []
            except Exception as e:
                job.log(f"SAM failed on {k}: {e}")
                masks = []
            for d, mk in zip(rb, list(masks) + [None] * (len(rb) - len(masks))):
                box = d["box"]
                diag = line_from_box(gray, box, W)
                poly = mask_to_polygon(cv2.resize(mk.astype(np.uint8), (W, H)) if mk is not None and
                                       mk.shape[:2] != (H, W) else mk) if mk is not None else []
                ln = centerline_from_polygon(poly) if len(poly) >= 3 else None
                bw, bh = box[2] - box[0], box[3] - box[1]
                if ln is not None:
                    wd = polygon_width(poly, ln)
                    # a rail is thin: a wide mask is ballast / the whole track, not the rail
                    if (line_length(ln) < 0.45 * line_length(diag) or wd > max(6.0, 0.45 * min(bw, bh))
                            or wd > max(6.0, 0.018 * W)):
                        ln = None
                if ln is None:
                    ln, wd = diag, max(4.0, W * 0.009)
                d["line"] = [[round(float(x), 1), round(float(y), 1)] for x, y in ln]
                d["width"] = round(float(min(max(wd, 3.0), W * 0.03)), 1)
        # zero-shot classes allowed in this view
        allowed = [n for n in tnames if view in TEXT_CLASSES[n][1]]
        if allowed:
            sh = ENGINE.text_detect(path, prompts, conf=text_conf, iou=0.6, want="box", imgsz=imgsz)
            for s_ in sh:
                n = tnames[s_["cls"]]
                if n not in allowed:
                    continue
                (x1, y1), (x2, y2) = s_["points"]
                dets.append({"cls": names.index(n), "src": "text", "conf": s_["conf"],
                             "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]})
        raw[k] = dets
        job.report(i + 1, len(keys), f"labelled {i + 1}/{len(keys)}: {k} ({len(dets)})")
        if i % 50 == 0:
            raw_path.write_text(json.dumps(raw), encoding="utf-8")
    raw_path.write_text(json.dumps(raw), encoding="utf-8")
    cnt = {}
    for dl in raw.values():
        for d in dl:
            cnt[names[d["cls"]]] = cnt.get(names[d["cls"]], 0) + 1
    return {"images": len(raw), "raw_detections": cnt}


def apply_labels(job, thresholds: dict | None = THRESHOLDS, default_text: float = 0.35, default_model: float = 0.35,
                 raw: str = "labels_raw.json", keep_verified: bool = True, max_box_frac: float = 0.6):
    """Raw detections -> project labels (status 'review', source 'ai'), with per-class score thresholds."""
    from app.ai.lines import buffer_line
    from app.ai.postprocess import clean_shapes
    from app.railway import shape_of

    p = open_project()
    names = p.class_names()
    th = thresholds or {}
    data = json.loads((WORK / raw).read_text(encoding="utf-8"))
    area = {i for i, c in enumerate(p.classes) if shape_of(c) in ("polygon", "line")}
    per = {}
    n_img = 0
    for k, dets in data.items():
        rec = p.images.get(k)
        if rec is None:
            continue
        if keep_verified and rec.get("status") == "verified":
            continue
        W, H = rec["w"], rec["h"]
        shapes = []
        for d in dets:
            n = names[d["cls"]]
            t = th.get(f"{n}@{d['src']}", th.get(n, default_text if d["src"] == "text" else default_model))
            if t is None or d["conf"] < t:
                continue
            x1, y1, x2, y2 = d["box"]
            if (x2 - x1) * (y2 - y1) > max_box_frac * W * H and n not in ("Rail",):
                continue
            if d.get("line"):
                pts = [[round(min(max(x, 0), W), 2), round(min(max(y, 0), H), 2)] for x, y in
                       buffer_line(d["line"], d.get("width", 6))]
                shapes.append({"cls": d["cls"], "type": "polygon", "points": pts, "conf": d["conf"], "source": "ai"})
            else:
                shapes.append({"cls": d["cls"], "type": "box", "points": [[x1, y1], [x2, y2]], "conf": d["conf"],
                               "source": "ai"})
        shapes = clean_shapes(shapes, W, H, area)
        p.set_shapes(k, shapes, status="review" if shapes else "unlabeled")
        n_img += 1
        for s_ in shapes:
            per[names[s_["cls"]]] = per.get(names[s_["cls"]], 0) + 1
    p.save()
    return {"images": n_img, "labels": per}


def _free_gpu(job=None):
    """Release GPU memory held by models of earlier jobs in this runner (the trainer runs in its own process
    and needs the GPU's memory)."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if job is not None:
                free, total = torch.cuda.mem_get_info()
                job.log(f"GPU memory free {free / 1e9:.2f} of {total / 1e9:.2f} GB "
                        f"(this runner holds {torch.cuda.memory_reserved() / 1e9:.2f} GB)")
    except Exception:
        pass


# ------------------------------------------------------------------ 4) dataset + training
def _route_split(keys, ratios=(0.85, 0.15, 0.0), seed=42, block_s=15.0, val_every=7):
    """Validation images = whole 15-second stretches of the route (all 6 views of those frames), so the
    accuracy is measured on places the model has not seen – not on the neighbour of a training frame."""
    train, val = [], []
    for k in keys:
        stem = Path(k).stem                         # p1_t000900_front
        try:
            part, t, _v = stem.split("_", 2)
            frame = int(t[1:])
        except Exception:
            train.append(k)
            continue
        g = int(frame / 30.0 / block_s) + (1000 if part == "p2" else 0)
        (val if g % val_every == 3 else train).append(k)
    return {"train": train, "val": val, "test": []}


def train(job, base: str | None = None, epochs: int = 60, imgsz: int = 960, batch: int = -1, patience: int = 15,
          name: str | None = None, include: str = "labeled", include_empty: bool = True):
    """Export a YOLO dataset from the project and train on the GPU (the app's own training worker)."""
    import subprocess
    from datetime import datetime

    from app import dataset_export
    from app.ai.engine import ENGINE
    from app.config import WEIGHTS_DIR
    from app.project import timestamp_name

    ENGINE.unload()
    _free_gpu(job)
    p = open_project()
    orig, orig_sel = dataset_export.split_keys, dataset_export.select_images
    dataset_export.split_keys = _route_split
    if include_empty:   # images without any object are kept as background examples (fewer false alarms)
        dataset_export.select_images = lambda proj, inc: list(proj.order)
    try:
        ds_name = timestamp_name("v")
        info = dataset_export.export_dataset(p, ds_name, "yolo-detect", include, (85, 15, 0), 42, {},
                                             progress=lambda i, n, m: job.report(i, n, f"dataset: {m}"))
    finally:
        dataset_export.split_keys, dataset_export.select_images = orig, orig_sel
    p.add_dataset(info)
    p.save()
    job.log(f"dataset {ds_name}: {info['counts']['train']['images']} train / {info['counts']['val']['images']} val")
    base = base or RAILVIEW_MODEL
    if not Path(base).exists():
        base = ENGINE.ensure_weight("yolo26s.pt")
    name = name or timestamp_name("lalsot")
    dev = ENGINE.gpu_device() or "cpu"
    cuda = dev.replace(",", "").isdigit()
    if cuda:
        ENGINE.ensure_weight("yolo26n.pt")             # AMP check
    args = {"data": info["yaml"], "epochs": epochs, "imgsz": imgsz, "batch": batch if cuda else 8, "device": dev,
            "patience": patience, "project": str(p.runs_dir), "name": name, "exist_ok": False, "workers": 4,
            "optimizer": "auto", "cos_lr": True, "close_mosaic": 10, "seed": 0, "plots": True, "verbose": True,
            "amp": cuda, "cache": False, "fliplr": 0.5, "mosaic": 1.0}
    run_dir = p.runs_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    stop_file = run_dir / f".stop_{name}"
    cfg_path = run_dir / f".train_{name}.json"
    cfg_path.write_text(json.dumps({"model": base, "args": args, "stop_file": str(stop_file),
                                    "weights_dir": str(WEIGHTS_DIR)}, indent=2), encoding="utf-8")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    proc = subprocess.Popen([sys.executable, str(APP_ROOT / "main.py"), "--train-worker", str(cfg_path)],
                            cwd=str(p.root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", env=env)
    done, hist, err = None, [], None
    t0 = time.time()
    with open(run_dir / f"{name}_log.txt", "w", encoding="utf-8") as lf:
        for line in proc.stdout:
            lf.write(line)
            if job.stop_requested and not stop_file.exists():
                stop_file.write_text("stop", encoding="utf-8")
            if not line.startswith("@@EVT "):
                continue
            try:
                ev = json.loads(line[6:])
            except Exception:
                continue
            e = ev.get("event")
            if e == "batch":
                job.report(ev.get("epoch", 0), ev.get("epochs", epochs),
                           f"epoch {ev.get('epoch')}/{ev.get('epochs')} batch {ev.get('batch')}/{ev.get('batches')}")
            elif e == "epoch":
                mt = ev.get("metrics") or {}
                hist.append({"epoch": ev.get("epoch"), "map50": mt.get("metrics/mAP50(B)"),
                             "map": mt.get("metrics/mAP50-95(B)"), "p": mt.get("metrics/precision(B)"),
                             "r": mt.get("metrics/recall(B)"), "t": ev.get("epoch_time")})
                job.state["history"] = hist[-200:]
                job.log(f"epoch {ev.get('epoch')}/{ev.get('epochs')} mAP50 {mt.get('metrics/mAP50(B)')} "
                        f"({ev.get('epoch_time')} s)")
            elif e == "done":
                done = ev
            elif e == "error":
                err = ev.get("message")
                job.log(f"training error: {err}\n{ev.get('trace', '')[-2000:]}")
            elif e in ("start", "status"):
                job.log(f"{e}: {ev.get('message') or ev.get('device')}")
    proc.wait()
    cfg_path.unlink(missing_ok=True)
    if not done or not done.get("best"):
        raise RuntimeError(f"training failed: {err or 'no result'}")
    dst = p.models_dir / f"{name}.pt"
    import shutil as _sh

    _sh.copy2(done["best"], dst)
    m = done.get("metrics") or {}
    last = hist[-1] if hist else {}
    minfo = {"name": name, "path": str(dst), "task": "detect", "classes": info["classes"], "base": Path(base).name,
             "epochs": len(hist), "imgsz": imgsz, "dataset": info["name"],
             "map50": m.get("metrics/mAP50(B)", last.get("map50")), "map": m.get("metrics/mAP50-95(B)", last.get("map")),
             "precision": m.get("metrics/precision(B)", last.get("p")), "recall": m.get("metrics/recall(B)", last.get("r")),
             "run_dir": done.get("save_dir"), "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
             "train_time_s": round(time.time() - t0, 1)}
    p = open_project()
    p.add_model(minfo)
    p.active_model = minfo["path"]
    p.save()
    per_class = evaluate(job, str(dst), info["yaml"], imgsz)
    (p.root / "models" / f"{name}_accuracy.json").write_text(json.dumps({"model": minfo, "per_class": per_class},
                                                                         indent=1), encoding="utf-8")
    return {"model": minfo, "per_class": per_class}


def pack(job, out: str = "pack_images.zip", what: str = "images"):
    """Put the project's images (and project.json) in one uncompressed zip, so they can be copied in one go."""
    import zipfile

    p = open_project()
    dst = WORK / out
    tmp = dst.with_suffix(".tmp")
    files = sorted((p.root / what).glob("*.jpg"))
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        z.write(p.root / "project.json", "project.json")
        for i, f in enumerate(files):
            z.write(f, f"{what}/{f.name}")
            if i % 50 == 0:
                job.report(i + 1, len(files), f"packing {i + 1}/{len(files)}")
    os.replace(tmp, dst)
    job.log(f"packed {len(files)} files into {dst} ({dst.stat().st_size / 1e6:.0f} MB)")
    return {"zip": str(dst), "files": len(files), "mb": round(dst.stat().st_size / 1e6)}


def _use_gpu(job, half: bool = True):
    """Make sure detection (and SAM outlines) run on the GPU, in half precision (faster on RTX cards).
    Stops with an error instead of silently tracking 8K video on the CPU."""
    import torch

    from app.ai import tracking as _trk
    from app.ai.engine import ENGINE
    from app.config import SETTINGS

    dev = ENGINE.gpu_device()
    if not dev or not torch.cuda.is_available():
        raise RuntimeError("No usable NVIDIA GPU (CUDA) found - stopped so it does not run for hours on the CPU")
    SETTINGS.data["device"] = dev          # this run only, not saved to the user's settings
    k = int(dev) if str(dev).isdigit() else 0
    free, total = torch.cuda.mem_get_info(k)
    job.log(f"GPU in use: {torch.cuda.get_device_name(k)} (device {dev}), {free / 1e9:.1f} of {total / 1e9:.1f} GB free"
            f"{', half precision' if half else ''}")
    if half and not getattr(_trk.Detector, "_route_half", False):
        try:   # newer Ultralytics: `quantize=16` (the old `half=True` prints a warning on every call)
            from ultralytics.cfg import DEFAULT_CFG_DICT
            fp16 = {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}
        except Exception:
            fp16 = {"half": True}

        def _run_half(self, imgs):
            extra = fp16 if str(self.device) not in ("cpu", "mps") else {}
            return self.model.predict(imgs, conf=self.conf, iou=self.iou, imgsz=self.imgsz, classes=self.classes,
                                      device=self.device, verbose=False, retina_masks=False, **extra)
        _trk.Detector._run = _run_half
        _trk.Detector._route_half = True
    return dev


def finish_train(job, run: str = "lalsot_20261210_153431", dataset: str = "v_20261210_153428", imgsz: int = 960,
                 note: str = ""):
    """Use the best weights of a training run that was cut short (PC slept / restarted): copy them into the
    project as a model, make it active and measure per-class accuracy - the same as the end of `train`."""
    import csv
    import shutil as _sh
    from datetime import datetime

    from app.ai.engine import ENGINE

    ENGINE.unload()
    _free_gpu(job)
    _use_gpu(job, half=False)
    p = open_project()
    info = next((d for d in p.datasets if d.get("name") == dataset), None)
    if info is None:
        raise RuntimeError(f"dataset {dataset} not found in the project")
    run_dir = p.runs_dir / run
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise RuntimeError(f"{best} not found")
    hist = []
    with open(run_dir / "results.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            r = {k.strip(): v for k, v in r.items()}
            hist.append({"epoch": int(float(r["epoch"])), "map50": float(r["metrics/mAP50(B)"]),
                         "map": float(r["metrics/mAP50-95(B)"]), "p": float(r["metrics/precision(B)"]),
                         "r": float(r["metrics/recall(B)"])})
    job.state["history"] = hist
    name = run
    dst = p.models_dir / f"{name}.pt"
    p.models_dir.mkdir(parents=True, exist_ok=True)
    try:   # drop the optimizer state (half the size, same accuracy)
        from ultralytics.utils.torch_utils import strip_optimizer

        strip_optimizer(str(best), s=str(dst))
    except Exception as e:
        job.log(f"strip_optimizer failed ({e}); copying best.pt as it is")
        _sh.copy2(best, dst)
    if not dst.exists():
        _sh.copy2(best, dst)
    job.log(f"model saved: {dst} ({dst.stat().st_size / 1e6:.0f} MB)")
    per_class, overall = evaluate(job, str(dst), info["yaml"], imgsz, overall=True)
    bi = max(range(len(hist)), key=lambda i: hist[i]["map50"]) if hist else None
    minfo = {"name": name, "path": str(dst), "task": "detect", "classes": info.get("classes"),
             "base": Path(RAILVIEW_MODEL).name, "epochs": len(hist), "best_epoch": hist[bi]["epoch"] if hist else None,
             "imgsz": imgsz, "dataset": info.get("name"),
             "map50": overall.get("map50"), "map": overall.get("map50_95"), "precision": overall.get("precision"),
             "recall": overall.get("recall"), "run_dir": str(run_dir),
             "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
             "note": note or "training stopped after the PC went to sleep; best epoch used"}
    p = open_project()
    p.add_model(minfo)
    p.active_model = minfo["path"]
    p.save()
    (p.root / "models" / f"{name}_accuracy.json").write_text(
        json.dumps({"model": minfo, "per_class": per_class, "history": hist}, indent=1), encoding="utf-8")
    job.log(f"model {name}: mAP50 {minfo['map50']} mAP50-95 {minfo['map']} P {minfo['precision']} R {minfo['recall']}")
    return {"model": minfo, "per_class": per_class}


def evaluate(job, model_path: str, data_yaml: str, imgsz: int = 960, overall: bool = False):
    """Per-class accuracy on the validation stretches (and, with overall=True, the totals)."""
    from ultralytics import YOLO

    from app.ai.engine import ENGINE

    m = YOLO(model_path)
    r = m.val(data=data_yaml, imgsz=imgsz, device=ENGINE.gpu_device() or "cpu", verbose=False, plots=False,
              batch=4, split="val")
    names = r.names if isinstance(r.names, dict) else dict(enumerate(r.names))
    out = {}
    try:
        idx = list(r.box.ap_class_index)
        nt = getattr(r, "nt_per_class", None)
        for k, ci in enumerate(idx):
            p_, r_, ap50, ap = r.box.class_result(k)
            out[names[int(ci)]] = {"precision": round(float(p_), 3), "recall": round(float(r_), 3),
                                   "map50": round(float(ap50), 3), "map50_95": round(float(ap), 3),
                                   "instances": int(nt[int(ci)]) if nt is not None else None}
    except Exception as e:
        job.log(f"per-class metrics: {e}")
    if not overall:
        return out
    tot = {}
    try:
        mp, mr, m50, m5095 = r.box.mean_results()
        tot = {"precision": round(float(mp), 3), "recall": round(float(mr), 3), "map50": round(float(m50), 3),
               "map50_95": round(float(m5095), 3)}
    except Exception as e:
        job.log(f"overall metrics: {e}")
    return out, tot


# ------------------------------------------------------------------ 5) track both videos with the new model
def track(job, videos: dict | None = None, model: str | None = None, stride: int = 3, conf: float = 0.35,
          imgsz: int = 960, shapes: bool = True, shape_every: int = 2, views: list | None = None):
    """Video Tracking of both 360 videos (6 views, turned with the direction of travel). Saves results the
    Video Tracking page opens directly (Saved results), plus an Excel asset report per run."""
    import pickle
    from datetime import datetime

    from app.ai.engine import ENGINE
    from app.ai.pano import PanoViews
    from app.ai.tracking import SnapshotStore, TrackSummary, analyze_video, export_report_xlsx, make_tracker_yaml
    from app.railway import shape_of

    ENGINE.unload()
    _free_gpu(job)
    _use_gpu(job)
    p = open_project()
    model = model or p.active_model
    names_m = ENGINE.model_class_names(model)
    lookup = p.class_lookup()
    proj_idx = {i: lookup.get(n.lower(), -1) for i, n in enumerate(names_m)}
    names = {i: (p.classes[proj_idx[i]]["name"] if proj_idx[i] >= 0 else n) for i, n in enumerate(names_m)}
    line_ids = {i for i, j in proj_idx.items() if j >= 0 and shape_of(p.classes[j]) == "line"}
    cal = p.line_calibration()
    line_calib = {i: cal[j] for i, j in proj_idx.items() if j in cal}
    meta = {i: p.class_meta(j) if j >= 0 else {"group": "Other", "defect": False} for i, j in proj_idx.items()}
    views = views or VIEWS
    vids = videos or VIDEOS
    ana = p.videos_dir / ".analysis"
    ana.mkdir(parents=True, exist_ok=True)
    tracker_cfg = make_tracker_yaml("botsort", 45, p.root / ".cache")
    res = {}
    m_time = Path(model).stat().st_mtime if model and Path(model).exists() else 0
    for vk, path in vids.items():
        done_f = ana / f"{analysis_stem(path)}.vta"
        if done_f.exists() and done_f.stat().st_mtime > m_time:
            # finished earlier with this model (the PC was shut down part-way through the job): keep it
            job.log(f"{vk}: already tracked with this model ({done_f.name}) - skipped")
            res[vk] = {"vta": str(done_f), "skipped": True}
            continue
        hd = heading_dict(vk)
        pano = PanoViews(views, 1280, 720, 0.0, heading=hd)
        summary = TrackSummary(3)
        snaps = SnapshotStore()
        cache: list = []

        class Ctx:
            cancel_requested = False

            def emit(self, item):
                _, idx, shown, dets = item[:4]
                summary.update(idx, dets, pano.view_of)

            _last = [0.0]

            def report(self, i, n, msg):
                # time based: with stride 3 only every 3rd frame reports, so "i % 30" never hit
                if time.time() - self._last[0] < 5 and i < n:
                    return
                self._last[0] = time.time()
                self.cancel_requested = job.stop_requested
                job.report(i, n, f"{vk}: {i}/{n} frames · {msg} · {len(summary.confirmed())} objects")

        params = {"conf": conf, "iou": 0.5, "imgsz": imgsz, "classes": None, "stride": stride,
                  "tracker_cfg": tracker_cfg, "masks": True, "tiled": False, "shapes": shapes,
                  "shape_every": shape_every, "line_classes": line_ids, "line_calib": line_calib,
                  "grab_skipped": True}
        job.log(f"tracking {path} with {Path(model).name}")
        r = analyze_video(Ctx(), path, model, params, cache, None, pano=pano, snapshots=snaps)
        f = ana / f"{analysis_stem(path)}.vta"
        data = {"v": 1, "video": path, "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "pano": pano.to_dict(),
                "fps": r["fps"], "total": max(r["total"], len(cache)), "names": names, "model": Path(model).name,
                "cache": cache, "tracks": summary.tracks, "min_frames": summary.min_frames,
                "snapshots": snaps.best, "line": None, "raw": (7680, 3840)}
        tmp = f.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, f)
        rep_dir = p.root / "reports"
        rep_dir.mkdir(exist_ok=True)
        xl = rep_dir / f"{vk}_assets.xlsx"
        try:
            export_report_xlsx(str(xl), summary, snaps, names, r["fps"], lambda c: meta.get(c, {"group": "Other",
                                                                                              "defect": False}),
                               {"project": p.name, "video": Path(path).name, "model": Path(model).name,
                                "date": data["date"], "frames": data["total"], "views": ", ".join(pano.labels())})
        except Exception as e:
            job.log(f"excel report failed: {e}")
        conf_tracks = summary.confirmed()
        per = {}
        for t in conf_tracks:
            n_ = names.get(TrackSummary.cls_of(t), "?")
            per[n_] = per.get(n_, 0) + 1
        res[vk] = {"frames": r["frames"], "seconds": round(r["elapsed"]), "objects": len(conf_tracks), "per_class": per,
                   "analysis": str(f), "shape_stats": r.get("shape_stats")}
        job.log(f"{vk} tracked: {res[vk]}")
        ENGINE.unload()
    return res


# ------------------------------------------------------------------ 6) compare run 1 and run 2
CONTINUOUS = {"Rail", "PSC sleeper", "Wooden sleeper", "Steel sleeper", "Ballast bed", "OHE wire", "Check rail",
              "Tongue rail", "Anchor wire", "Ballast shoulder", "ERC clip", "Cable marker"}


def _align_views(vk: str, views=("front", "left", "right"), size=(320, 180)):
    """Per second: (frame, t, [small views]) from the 1-per-second 360 thumbnails, turned with the heading."""
    import cv2
    import numpy as np

    from app.ai.pano import PanoViews

    hd = heading_dict(vk)
    fps = json.loads((WORK / vk / "heading.json").read_text(encoding="utf-8"))["fps"]
    pv = PanoViews(list(views), size[0], size[1], 0.0, heading=hd)
    for f in sorted((WORK / vk / "align").glob("*.jpg")):
        idx = int(f.stem.split("_")[-1])
        eq = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        if eq is None:
            continue
        yield idx, idx / fps, pv.render(eq, idx), eq


WIRE_MIN = 1.0      # look-up line contrast (grey levels) above which a contact wire is taken as present


def _wire_score(eq_small, yaw, size=240):
    """Overhead (contact) wire above the track: a thin dark line that runs the whole length of a look-up view,
    along the direction of travel. Score = contrast of the strongest such line, looking up ahead and behind.
    Tested on the two LALSOT runs: no wire < 0.4, wire 1.2 … 100."""
    import cv2
    import numpy as np

    from app.ai.pano import perspective_maps

    best = 0.0
    for dy in (0, 180):
        mx, my = perspective_maps(eq_small.shape[1], eq_small.shape[0], yaw + dy, 70, 70, size, size)
        v = cv2.cvtColor(cv2.remap(eq_small, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP),
                         cv2.COLOR_BGR2GRAY)
        bh = cv2.morphologyEx(v, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)))
        bh = cv2.GaussianBlur(bh.astype(np.float32), (1, 5), 0)
        for ang in range(-16, 17, 4):
            R = cv2.getRotationMatrix2D((size / 2, size / 2), ang, 1.0)
            r = cv2.warpAffine(bh, R, (size, size), flags=cv2.INTER_LINEAR)
            core = r[int(size * 0.12): int(size * 0.88), int(size * 0.2): int(size * 0.8)]
            col = np.percentile(core, 25, axis=0)          # a wire keeps its contrast over most of the height
            best = max(best, float(col.max() - np.median(col)))
    return round(best, 2)


def _tiny_desc(v, w=48, h=27, crop=0.72):
    """SeqSLAM-style place code: small grey picture, 4x4 patch-normalised. The bottom of each view is cut off
    so the trolley canopy (red in one run, blue in the other) does not count."""
    import cv2
    import numpy as np

    g = cv2.cvtColor(v, cv2.COLOR_BGR2GRAY)
    g = g[: int(g.shape[0] * crop)]
    s = cv2.resize(g, (w, int(h * crop)), interpolation=cv2.INTER_AREA).astype(np.float32)
    out = np.zeros_like(s)
    for y in range(0, s.shape[0], 4):
        for x in range(0, s.shape[1], 4):
            q = s[y:y + 4, x:x + 4]
            out[y:y + 4, x:x + 4] = (q - q.mean()) / (q.std() + 5)
    return out.ravel()


def _grad_desc(v, crop=0.72, cell=16, nb=9):
    """Edge-direction histogram per 16 px cell (HOG-like) of the upper part of a view."""
    import cv2
    import numpy as np

    g = cv2.cvtColor(v, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g[: int(g.shape[0] * crop)], (128, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    b = np.minimum(((np.arctan2(gy, gx) % np.pi) / np.pi * nb).astype(int), nb - 1)
    H, W = g.shape
    out = np.zeros((H // cell, W // cell, nb), np.float32)
    for k in range(nb):
        out[..., k] = cv2.resize(np.where(b == k, mag, 0), (W // cell, H // cell), interpolation=cv2.INTER_AREA)
    out /= np.linalg.norm(out, axis=2, keepdims=True) + 1e-3
    return np.sqrt(out).ravel()


def place_codes(views):
    """(tiny, gradient) unit vectors for one moment of the route (front + left + right views)."""
    import numpy as np

    a = np.concatenate([_tiny_desc(v) for v in views])
    b = np.concatenate([_grad_desc(v) for v in views])
    return a / (np.linalg.norm(a) + 1e-9), b / (np.linalg.norm(b) + 1e-9)


def _dtw(C, band_pen=0.02, free=0.15):
    """Monotonic alignment through a cost matrix. Both runs may start / end a little apart (the first and
    last `free` share of each run can be skipped); the cost is averaged over the path length."""
    import numpy as np

    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    L = np.zeros((n + 1, m + 1))
    D[0, : int(m * free) + 2] = 0.0
    D[: int(n * free) + 2, 0] = 0.0
    P = np.zeros((n + 1, m + 1), np.int8)
    for i in range(1, n + 1):
        ci = C[i - 1]
        for j in range(1, m + 1):
            a, b, c = D[i - 1, j - 1], D[i - 1, j] + band_pen, D[i, j - 1] + band_pen
            if a <= b and a <= c:
                D[i, j], P[i, j], L[i, j] = a + ci[j - 1], 0, L[i - 1, j - 1] + 1
            elif b <= c:
                D[i, j], P[i, j], L[i, j] = b + ci[j - 1], 1, L[i - 1, j] + 1
            else:
                D[i, j], P[i, j], L[i, j] = c + ci[j - 1], 2, L[i, j - 1] + 1
    cands = [(D[n, j] / max(1, L[n, j]), n, j) for j in range(int(m * (1 - free)), m + 1)] + \
            [(D[i, m] / max(1, L[i, m]), i, m) for i in range(int(n * (1 - free)), n + 1)]
    _, i, j = min(cands)
    path = []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        step = P[i, j]
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    return path[::-1]


def compare(job, videos: dict | None = None, bin_s: float = 10.0, min_conf: float = 0.45,
            match_s: float = 6.0, max_photos: int = 250):
    """Line up the two runs along the route and list what differs: assets (per class, per 10 s of route)
    and the overhead wiring. Excel + side-by-side photos in the project's reports folder."""
    import pickle

    import cv2
    import numpy as np

    from app.ai.pano import PanoViews
    from app.ai.tracking import TrackSummary, render_overlay, OverlayOptions, hex_to_bgr

    vids = videos or VIDEOS
    keys = list(vids)
    if len(keys) != 2:
        raise ValueError("compare needs exactly two runs")
    p = open_project()
    rep = p.root / "reports"
    (rep / "changes").mkdir(parents=True, exist_ok=True)
    desc, times, frames, wires = {}, {}, {}, {}
    for vk in keys:
        hd = heading_dict(vk)
        pv_y = PanoViews(["front"], 8, 8, 0.0, heading=hd)
        d1, d2, ts, fs, ws = [], [], [], [], []
        items = sorted((WORK / vk / "align").glob("*.jpg"))
        for k, (idx, t, vs, eq) in enumerate(_align_views(vk)):
            ws.append(_wire_score(eq, pv_y.yaw_at(idx)))
            x1, x2 = place_codes(vs)
            d1.append(x1)
            d2.append(x2)
            fs.append(idx)
            ts.append(t)
            if k % 10 == 0:
                job.report(k + 1, len(items), f"{vk}: route signature {k + 1}/{len(items)}")
        desc[vk] = (np.stack(d1), np.stack(d2))
        times[vk], frames[vk], wires[vk] = np.array(ts), np.array(fs), np.array(ws)
    a, b = keys
    np.savez_compressed(WORK / "compare_desc.npz", **{f"tiny_{k}": desc[k][0] for k in keys},
                        **{f"grad_{k}": desc[k][1] for k in keys},
                        **{f"times_{k}": times[k] for k in keys}, **{f"frames_{k}": frames[k] for k in keys},
                        **{f"wires_{k}": wires[k] for k in keys})

    def _z(M):
        return (M - M.mean()) / (M.std() + 1e-9)

    S_t = desc[a][0] @ desc[b][0].T
    S_g = desc[a][1] @ desc[b][1].T
    S = (_z(S_t) + _z(S_g)) / 2.0
    C = 1.0 - (S - S.mean(1, keepdims=True) * 0.5 - S.mean(0, keepdims=True) * 0.5)
    C = (C - C.min()) / (C.max() - C.min() + 1e-9)
    job.log("aligning the two runs…")
    path = _dtw(C, band_pen=0.02, free=0.02)
    pa = np.array([i for i, _ in path])
    pb = np.array([j for _, j in path])
    # one run-2 second per run-1 second (median of the path), monotonic
    map_ab = {}
    for i in np.unique(pa):
        map_ab[int(i)] = int(np.median(pb[pa == i]))
    ia = np.array(sorted(map_ab))
    jb = np.maximum.accumulate(np.array([map_ab[i] for i in ia]))
    t_a, t_b = times[a][ia], times[b][jb].astype(float)
    sim = np.array([S[i, j] for i, j in zip(ia, jb)])
    # smooth, strictly increasing run-1 -> run-2 time map (so it can be inverted)
    if len(t_b) >= 7:
        k_ = 7
        pad = np.concatenate([np.full(k_ // 2, t_b[0]), t_b, np.full(k_ // 2, t_b[-1])])
        t_b = np.convolve(pad, np.ones(k_) / k_, mode="valid")
    t_b = np.maximum.accumulate(t_b) + np.arange(len(t_b)) * 1e-3

    def a2b(t):
        return float(np.interp(t, t_a, t_b))

    def b2a(t):
        return float(np.interp(t, t_b, t_a))

    align = [{"t1": round(float(x), 2), "t2": round(float(y), 2), "sim": round(float(z), 3)}
             for x, y, z in zip(t_a, t_b, sim)]
    (rep / "route_alignment.json").write_text(json.dumps(align), encoding="utf-8")
    # side-by-side check pictures every 30 s
    tiles = []
    need_a = {int(frames[a][ia[k]]) for k in range(0, len(ia), 30)}
    need_b = {int(frames[b][jb[k]]) for k in range(0, len(ia), 30)}
    va = {idx: vs for idx, _, vs, _ in _align_views(a) if idx in need_a}
    vb = {idx: vs for idx, _, vs, _ in _align_views(b) if idx in need_b}
    for k in range(0, len(ia), 30):
        fa, fb = int(frames[a][ia[k]]), int(frames[b][jb[k]])
        if fa in va and fb in vb:
            ra = np.hstack(va[fa])
            rb = np.hstack(vb[fb])
            cv2.putText(ra, f"{a} {t_a[k]:.0f}s", (8, 24), 0, 0.7, (0, 0, 255), 2)
            cv2.putText(rb, f"{b} {t_b[k]:.0f}s  match {sim[k]:.1f}", (8, 24), 0, 0.7, (0, 0, 255), 2)
            tiles.append(np.vstack([ra, rb, np.zeros((6, ra.shape[1], 3), np.uint8)]))
    if tiles:
        _imwrite(WORK / "alignment_check.jpg", np.vstack(tiles), 80)
    # ---------------------------------------------------------------- assets per run (Video Tracking results)
    runs = {}
    for vk in keys:
        f = p.videos_dir / ".analysis" / f"{analysis_stem(vids[vk])}.vta"
        with open(f, "rb") as fh:
            runs[vk] = pickle.load(fh)
    names = runs[a]["names"]

    def assets(vk):
        d = runs[vk]
        fps = d["fps"]
        out = []
        for t in d["tracks"].values():
            if t["frames"] < d["min_frames"] or t.get("rejected"):
                continue
            c = TrackSummary.cls_of(t)
            n = names.get(c, str(c))
            if n in CONTINUOUS or t["conf_sum"] / max(1, t["frames"]) < min_conf:
                continue
            tm = (t["first"] + t["last"]) / 2 / fps
            out.append({"track": t["id"], "cls": c, "class": n, "t": tm, "view": t.get("view", ""),
                        "first": t["first"], "last": t["last"], "conf": t["conf_sum"] / max(1, t["frames"])})
        return out

    A = assets(a)
    B = assets(b)
    for x in A:
        x["pos"] = x["t"]                         # route position = run-1 seconds
    for x in B:
        x["pos"] = b2a(x["t"])
    t_end = float(t_a[-1])
    t_start = float(t_a[0])
    nb = int(math.ceil((t_end - t_start) / bin_s))
    cls_all = sorted({x["class"] for x in A + B})

    rows = []
    for n in cls_all:
        ca = [x for x in A if x["class"] == n and t_start <= x["pos"] <= t_end]
        cb = [x for x in B if x["class"] == n and t_start <= x["pos"] <= t_end]
        pairs = sorted(((abs(x["pos"] - y["pos"]), i, j) for i, x in enumerate(ca) for j, y in enumerate(cb)
                        if abs(x["pos"] - y["pos"]) <= match_s), key=lambda q: q[0])
        used_a, used_b = set(), set()
        for _, i, j in pairs:
            if i not in used_a and j not in used_b:
                used_a.add(i)
                used_b.add(j)
        for i, x in enumerate(ca):
            if i not in used_a:
                rows.append({"pos": round(x["pos"], 1), "from_s": round(x["pos"], 1), "to_s": round(x["pos"], 1),
                             "t2_from": round(a2b(x["pos"]), 1), "t2_to": round(a2b(x["pos"]), 1), "class": n,
                             "run1": 1, "run2": 0, "a": [x], "b": []})
        for j, y in enumerate(cb):
            if j not in used_b:
                rows.append({"pos": round(y["pos"], 1), "from_s": round(y["pos"], 1), "to_s": round(y["pos"], 1),
                             "t2_from": round(y["t"], 1), "t2_to": round(y["t"], 1), "class": n,
                             "run1": 0, "run2": 1, "a": [], "b": [y]})
    rows.sort(key=lambda r: r["pos"])
    job.log(f"{len(A)} objects in run 1, {len(B)} in run 2, {len(rows)} without a partner in the other run")
    # overhead wiring along the route (per bin): mean wire score in each run
    wa = wires[a][ia]
    wb = wires[b][jb]
    wire_rows = []
    for k in range(nb):
        lo, hi = t_start + k * bin_s, t_start + (k + 1) * bin_s
        sel = (t_a >= lo) & (t_a < hi)
        if sel.any():
            s1, s2 = float(np.mean(wa[sel] > WIRE_MIN)), float(np.mean(wb[sel] > WIRE_MIN))
            wire_rows.append({"bin": k, "from_s": round(lo, 1), "to_s": round(hi, 1), "t2_from": round(a2b(lo), 1),
                              "run1": round(float(np.median(wa[sel])), 2), "run2": round(float(np.median(wb[sel])), 2),
                              "wires1": s1 >= 0.5, "wires2": s2 >= 0.5})
    # ---------------------------------------------------------------- photos of every change
    pano_a = PanoViews(VIEWS, 1280, 720, 0.0, heading=heading_dict(a))
    pano_b = PanoViews(VIEWS, 1280, 720, 0.0, heading=heading_dict(b))
    colors = {i: hex_to_bgr(p.class_color(i)) for i in range(len(p.classes))}
    opts = OverlayOptions(boxes=True, masks=True, trails=False, hud=False, conf=False)
    caps = {vk: cv2.VideoCapture(vids[vk]) for vk in keys}

    def view_photo(vk, pano, fidx, view_name):
        cap = caps[vk]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
        ok, fr = cap.read()
        if not ok:
            return None
        vi = next((i for i, v in enumerate(pano.views) if pano.labels()[i] == view_name), 0)
        img = pano.render(fr, int(fidx))[vi]
        ox, oy = pano.offsets()[vi]
        dets = runs[vk]["cache"][int(fidx)] if int(fidx) < len(runs[vk]["cache"]) else []
        from app.ai.shapes import shift_poly

        loc = [(d[0], d[1], d[2], d[3] - ox, d[4] - oy, d[5] - ox, d[6] - oy, shift_poly(d[7], -ox, -oy))
               for d in dets if ox <= (d[3] + d[5]) / 2 < ox + pano.out_w and oy <= (d[4] + d[6]) / 2 < oy + pano.out_h]
        return render_overlay(img, loc, names, colors, opts)

    fps_a, fps_b = runs[a]["fps"], runs[b]["fps"]
    if len(rows) > max_photos:
        job.log(f"photos only for the first {max_photos} of {len(rows)} changes (by route position)")
    for n_, r in enumerate(rows[:max_photos]):
        job.report(n_ + 1, min(len(rows), max_photos), f"photos of changes {n_ + 1}/{min(len(rows), max_photos)}")
        ref = (r["a"] or r["b"])[0]
        view_name = ref["view"] or "Left side"
        if r["a"]:
            fa = int((r["a"][0]["first"] + r["a"][0]["last"]) / 2)
            fb = int(a2b(fa / fps_a) * fps_b)
        else:
            fb = int((r["b"][0]["first"] + r["b"][0]["last"]) / 2)
            fa = int(b2a(fb / fps_b) * fps_a)
        pa_ = view_photo(a, pano_a, fa, view_name)
        pb_ = view_photo(b, pano_b, fb, view_name)
        if pa_ is None or pb_ is None:
            continue
        for im, lbl in ((pa_, f"RUN 1 ({Path(vids[a]).name})  {fa / fps_a:.1f} s  {r['class']}: {r['run1']}"),
                        (pb_, f"RUN 2 ({Path(vids[b]).name})  {fb / fps_b:.1f} s  {r['class']}: {r['run2']}")):
            cv2.rectangle(im, (0, 0), (im.shape[1], 40), (20, 20, 20), -1)
            cv2.putText(im, lbl, (12, 28), 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        both = np.hstack([pa_, np.full((pa_.shape[0], 8, 3), 255, np.uint8), pb_])
        fn = f"change_{n_ + 1:03d}_{r['class'].replace(' ', '_')}_{int(r['from_s']):04d}s.jpg"
        _imwrite(rep / "changes" / fn, cv2.resize(both, (1920, 540)), 88)
        r["photo"] = fn
        r["f1"], r["f2"] = fa, fb
    # one look-up photo per stretch where the overhead wiring differs
    stretches, cur = [], None
    for w in wire_rows:
        if w["wires1"] != w["wires2"]:
            if cur and cur["wires1"] == w["wires1"] and abs(cur["to_s"] - w["from_s"]) < 1e-6:
                cur["to_s"] = w["to_s"]
            else:
                cur = {"from_s": w["from_s"], "to_s": w["to_s"], "wires1": w["wires1"], "wires2": w["wires2"]}
                stretches.append(cur)
        else:
            cur = None
    for n_, st in enumerate(stretches):
        mid = (st["from_s"] + st["to_s"]) / 2
        fa, fb = int(mid * fps_a), int(a2b(mid) * fps_b)
        pa_ = view_photo(a, pano_a, fa, "Up - OHE / wires")
        pb_ = view_photo(b, pano_b, fb, "Up - OHE / wires")
        if pa_ is None or pb_ is None:
            continue
        for im, lbl in ((pa_, f"RUN 1  {fa / fps_a:.1f} s  wires: {'yes' if st['wires1'] else 'NO'}"),
                        (pb_, f"RUN 2  {fb / fps_b:.1f} s  wires: {'yes' if st['wires2'] else 'NO'}")):
            cv2.rectangle(im, (0, 0), (im.shape[1], 40), (20, 20, 20), -1)
            cv2.putText(im, lbl, (12, 28), 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        both = np.hstack([pa_, np.full((pa_.shape[0], 8, 3), 255, np.uint8), pb_])
        fn = f"wires_{n_ + 1:02d}_{int(st['from_s']):04d}s-{int(st['to_s']):04d}s.jpg"
        _imwrite(rep / "changes" / fn, cv2.resize(both, (1920, 540)), 88)
        st["photo"] = fn
        for w in wire_rows:
            if st["from_s"] <= w["from_s"] < st["to_s"]:
                w["photo"] = fn
    for c in caps.values():
        c.release()
    # ---------------------------------------------------------------- Excel
    from app.ai.tracking import fmt_time as fmt_t

    xl = rep / "route_comparison.xlsx"
    _write_compare_xlsx(xl, rows, wire_rows, align, A, B, vids, keys, rep)
    summary = {}
    for n in cls_all:
        summary[n] = {"run1": sum(1 for x in A if x["class"] == n), "run2": sum(1 for x in B if x["class"] == n)}
    out = {"excel": str(xl), "changes": len(rows), "classes": summary,
           "wire_bins_run1": sum(1 for w in wire_rows if w["wires1"]), "wire_bins_run2": sum(1 for w in wire_rows
                                                                                           if w["wires2"]),
           "bins": len(wire_rows), "wire_stretches": [
               {"run1_from": fmt_t(x["from_s"]), "run1_to": fmt_t(x["to_s"]), "run2_from": fmt_t(a2b(x["from_s"])),
                "run2_to": fmt_t(a2b(x["to_s"])), "wires_run1": x["wires1"], "wires_run2": x["wires2"],
                "photo": x.get("photo", "")} for x in stretches],
           "photos": sum(1 for r in rows if r.get("photo"))}
    (rep / "route_comparison.json").write_text(json.dumps({"summary": out, "changes": [
        {k: v for k, v in r.items() if k not in ("a", "b")} for r in rows], "wires": wire_rows}, indent=1),
        encoding="utf-8")
    return out


def _write_compare_xlsx(path, rows, wire_rows, align, A, B, vids, keys, rep):
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font, PatternFill

    from app.ai.tracking import fmt_time

    wb = Workbook()
    HDR = PatternFill("solid", fgColor="1F2937")
    HF = Font(bold=True, color="FFFFFF")
    RED, GRN = PatternFill("solid", fgColor="FDE2E2"), PatternFill("solid", fgColor="DCFCE7")
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = "LALSOT route – run 1 vs run 2"
    ws["A1"].font = Font(bold=True, size=15)
    ws["A2"] = f"Run 1: {vids[keys[0]]}    Run 2: {vids[keys[1]]}"
    ws["A3"] = ("Route position = time in run 1. Run 2 is lined up with run 1 by matching what the 360 camera sees "
                "(see sheet Alignment). Counts are confirmed objects from Video Tracking. A change = an object in one run "
                "with no object of the same class within a few seconds of route in the other run. Check every change "
                "with its photo – a missed detection also shows up as a change.")
    ws["A3"].alignment = Alignment(wrap_text=True)
    ws.merge_cells("A3:F3")
    ws.row_dimensions[3].height = 48
    r0 = 5
    for j, h in enumerate(["Class", "Run 1", "Run 2", "Difference"], 1):
        c = ws.cell(r0, j, h)
        c.fill, c.font = HDR, HF
    cls_all = sorted({x["class"] for x in A + B})
    for k, n in enumerate(cls_all, r0 + 1):
        n1, n2 = sum(1 for x in A if x["class"] == n), sum(1 for x in B if x["class"] == n)
        for j, v in enumerate([n, n1, n2, n2 - n1], 1):
            ws.cell(k, j, v)
    k = r0 + len(cls_all) + 2
    w1 = sum(1 for w in wire_rows if w["wires1"])
    w2 = sum(1 for w in wire_rows if w["wires2"])
    ws.cell(k, 1, "Overhead wires seen").font = Font(bold=True)
    ws.cell(k + 1, 1, "Run 1")
    ws.cell(k + 1, 2, f"{w1} of {len(wire_rows)} route sections")
    ws.cell(k + 2, 1, "Run 2")
    ws.cell(k + 2, 2, f"{w2} of {len(wire_rows)} route sections")
    for col, wdt in zip("ABCDEF", (28, 14, 14, 14, 14, 14)):
        ws.column_dimensions[col].width = wdt
    # changes
    s = wb.create_sheet("Changes")
    heads = ["#", "Route position (run 1)", "Run 2 time", "Class", "Run 1", "Run 2", "Change", "Photo (run 1 | run 2)",
             "Photo file"]
    for j, h in enumerate(heads, 1):
        c = s.cell(1, j, h)
        c.fill, c.font = HDR, HF
    for col, wdt in zip("ABCDEFGHI", (5, 22, 16, 22, 8, 8, 22, 92, 40)):
        s.column_dimensions[col].width = wdt
    s.freeze_panes = "A2"
    for i, r in enumerate(rows, 2):
        ch = "missing in run 2" if r["run2"] < r["run1"] else "new in run 2"
        vals = [i - 1, fmt_time(r["pos"]), fmt_time(r["t2_from"]), r["class"],
                r["run1"], r["run2"], ch, "", r.get("photo", "")]
        for j, v in enumerate(vals, 1):
            c = s.cell(i, j, v)
            c.alignment = Alignment(vertical="center")
            c.fill = RED if r["run2"] < r["run1"] else GRN
        if r.get("photo"):
            s.cell(i, 9).hyperlink = f"changes/{r['photo']}"
            try:
                img = XLImage(str(rep / "changes" / r["photo"]))
                img.width, img.height = 640, 180
                s.add_image(img, f"H{i}")
                s.row_dimensions[i].height = 140
            except Exception:
                pass
    # wires
    s = wb.create_sheet("OHE wires")
    for j, h in enumerate(["Route position (run 1)", "Run 2 time", "Run 1 wire score", "Run 2 wire score",
                           "Run 1 wires", "Run 2 wires", "Photo"], 1):
        c = s.cell(1, j, h)
        c.fill, c.font = HDR, HF
    for i, w in enumerate(wire_rows, 2):
        vals = [f"{fmt_time(w['from_s'])} – {fmt_time(w['to_s'])}", fmt_time(w["t2_from"]), w["run1"], w["run2"],
                "yes" if w["wires1"] else "no", "yes" if w["wires2"] else "no", w.get("photo", "")]
        for j, v in enumerate(vals, 1):
            c = s.cell(i, j, v)
            if w["wires1"] != w["wires2"]:
                c.fill = RED
        if w.get("photo"):
            s.cell(i, 7).hyperlink = f"changes/{w['photo']}"
    for col in "ABCDEF":
        s.column_dimensions[col].width = 20
    s.column_dimensions["G"].width = 40
    # alignment
    s = wb.create_sheet("Alignment")
    for j, h in enumerate(["Run 1 time (s)", "Run 2 time (s)", "Similarity"], 1):
        c = s.cell(1, j, h)
        c.fill, c.font = HDR, HF
    for i, al in enumerate(align, 2):
        s.cell(i, 1, al["t1"])
        s.cell(i, 2, al["t2"])
        s.cell(i, 3, al["sim"])
    wb.save(str(path))


STAGES = {"probe": probe, "scan": scan, "build": build, "label": label, "apply_labels": apply_labels,
          "train": train, "finish_train": finish_train, "pack": pack, "evaluate": evaluate, "track": track,
          "compare": compare}
