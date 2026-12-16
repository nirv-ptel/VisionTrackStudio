"""AI engine: device detection, model download/cache, auto-labelling inference.

All heavy imports (torch / ultralytics) happen lazily so the UI starts instantly.
Every public method is safe to call from a worker thread (guarded by a lock).
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from ..config import BUNDLED_WEIGHTS_DIR, SETTINGS, WEIGHTS_DIR

_LOCK = threading.RLock()


def simplify_polygon(pts: np.ndarray, tol: float | None = None, max_points: int = 120) -> list[list[float]]:
    """Reduce polygon vertex count while keeping the outline."""
    import cv2

    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return []
    if tol is None:
        tol = float(SETTINGS.get("polygon_simplify", 1.5))
    peri = cv2.arcLength(pts.reshape(-1, 1, 2), True)
    eps = max(tol, 0.0025 * peri)
    approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), eps, True).reshape(-1, 2)
    while len(approx) > max_points:
        eps *= 1.4
        approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), eps, True).reshape(-1, 2)
    if len(approx) < 3:
        approx = pts[:: max(1, len(pts) // 8)]
    return [[round(float(x), 2), round(float(y), 2)] for x, y in approx]


def mask_to_polygon(mask: np.ndarray) -> list[list[float]]:
    import cv2

    m = (mask > 0.5).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return []
    c = max(cnts, key=cv2.contourArea)
    return simplify_polygon(c.reshape(-1, 2))


def _nvidia_driver_present() -> bool:
    """True when an NVIDIA display driver is installed (even if CUDA can't be used)."""
    import os
    import shutil
    import sys

    if sys.platform.startswith("win"):
        root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        return (root / "System32" / "nvcuda.dll").exists() or (root / "System32" / "nvidia-smi.exe").exists()
    return shutil.which("nvidia-smi") is not None or Path("/proc/driver/nvidia/version").exists()


# lowest NVIDIA driver each CUDA build of PyTorch runs on (Windows), and the GPU generations it has kernels for
_CUDA_NEEDS = {"12": ("528", "GeForce GTX 900 series up to RTX 40 series"),
               "13": ("580", "GeForce GTX 16xx and RTX 20 up to RTX 50 series")}


def _nvidia_details() -> dict:
    """GPU names, compute capability and driver version straight from the NVIDIA driver (works without CUDA)."""
    out: dict = {}
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            drv = pynvml.nvmlSystemGetDriverVersion()
            out["driver"] = drv.decode() if isinstance(drv, bytes) else str(drv)
            gpus = []
            for i in range(pynvml.nvmlDeviceGetCount()):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(h)
                name = name.decode() if isinstance(name, bytes) else str(name)
                try:
                    major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(h)
                    cc = f"{major}.{minor}"
                except Exception:
                    cc = ""
                gpus.append({"name": name, "cc": cc})
            out["gpus"] = gpus
        finally:
            pynvml.nvmlShutdown()
    except Exception as e:
        out["nvml_error"] = str(e)[:120]
    return out


def _version_lt(a: str, b: str) -> bool:
    try:
        return tuple(int(x) for x in a.split(".")[:2]) < tuple(int(x) for x in b.split(".")[:2])
    except Exception:
        return False


def _gpu_problem(torch, nv: dict, detail: str = "") -> str:
    """Plain-language reason why an installed NVIDIA GPU is not used, with the fix."""
    gpu = (nv.get("gpus") or [{}])[0]
    name = gpu.get("name") or "NVIDIA GPU"
    drv = nv.get("driver")
    card = f"{name}" + (f" (driver {drv})" if drv else "")
    build = torch.version.cuda
    if not build:
        return f"{card} found, but this is the CPU-only edition of the software. Use the GPU edition to train on it."
    need_drv, covers = _CUDA_NEEDS.get(build.split(".")[0], ("", ""))
    flags = getattr(torch._C, "_cuda_getArchFlags", lambda: "")() or ""
    archs = {f.replace("sm_", "") for f in flags.split() if f.startswith("sm_")}
    cc = gpu.get("cc", "").replace(".", "")
    if cc and archs and cc not in archs:
        newer = cc.isdigit() and int(cc) > max(int(a) for a in archs if a.isdigit())
        which = "the RTX 50 (CUDA 13) edition" if newer else "the CUDA 12.6 GPU edition"
        return (f"{card} found, but this GPU edition (CUDA {build}) has no support for this card "
                f"(compute {gpu.get('cc')}; it supports {covers}). Use {which}. Running on the CPU for now.")
    if need_drv and (not drv or _version_lt(drv, need_drv)):
        return (f"{card} found, but this GPU edition needs NVIDIA driver {need_drv} or newer. Update the graphics "
                f"driver (nvidia.com/drivers or the NVIDIA App), restart the PC, then start the app again. "
                f"Running on the CPU for now.")
    return (f"{card} found, but CUDA could not start ({detail[:160] or 'unknown reason'}). "
            "On laptops, make sure the NVIDIA GPU is not switched off (e.g. ASUS Armoury Crate GPU mode 'Eco'). "
            "Running on the CPU for now.")


def _windows_gpu_names() -> list[str]:
    import subprocess
    import sys

    if not sys.platform.startswith("win"):
        return []
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }"],
                           capture_output=True, text=True, timeout=15, creationflags=0x08000000)
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    except Exception:
        return []


def _other_gpu_problem(info: dict) -> str | None:
    """An Intel Arc / AMD Radeon GPU is present but this installation can't use it: say what to do."""
    import re
    import sys

    names = _windows_gpu_names()
    frozen = bool(getattr(sys, "frozen", False))
    for n in names:
        u = n.upper()
        if "INTEL" in u and "ARC" in u and not info.get("xpu_build"):
            fix = ("Use the Intel GPU edition of the software, or run it from source with setup.bat." if frozen else
                   "Run setup.bat again - it installs Intel GPU support automatically.")
            return f"{n} found, but this installation has no Intel GPU support. {fix} Running on the CPU for now."
        if re.search(r"RADEON", u) and re.search(r"RX\s*[79]\d{3}|PRO W7|AI PRO R9|[78][4-9]0M|80[4-6]0S", u) \
                and not info.get("hip_build"):
            fix = ("AMD GPUs work when VisionTrack Studio runs from source (setup.bat, Python 3.10 - 3.13)." if frozen else
                   "Run setup.bat again with Python 3.10 - 3.13 - it installs AMD GPU (ROCm) support automatically.")
            return f"{n} found, but this installation has no AMD GPU support. {fix} Running on the CPU for now."
    return None


class AIEngine:
    def __init__(self):
        self._models: dict[str, object] = {}
        self._yoloe_key = None          # which prompt set is loaded in the YOLOE model
        self._device = None
        self._info = None

    # ------------------------------------------------------------ environment
    @property
    def info_ready(self) -> bool:
        return self._info is not None

    def torch_info(self) -> dict:
        """What PyTorch can use on this PC. info["cuda"] is True when ANY GPU is usable (key kept for the pages);
        info["backend"] says which: CUDA (NVIDIA), ROCm (AMD), XPU (Intel) or MPS (Apple)."""
        if self._info is not None:
            return self._info
        info = {"torch": None, "cuda": False, "gpu": None, "ultralytics": None, "error": None,
                "backend": None, "gpu_device": None}
        try:
            import torch

            info["torch"] = torch.__version__
            info["cuda_build"] = torch.version.cuda          # None unless this is an NVIDIA (CUDA) build
            info["hip_build"] = getattr(torch.version, "hip", None)
            info["xpu_build"] = getattr(torch.version, "xpu", None)
            import warnings

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                backend = None
                if torch.cuda.is_available():                                  # NVIDIA CUDA or AMD ROCm (HIP)
                    backend = "cuda"
                elif getattr(torch, "xpu", None) is not None and torch.xpu.is_available():   # Intel Arc / Core Ultra
                    backend = "xpu"
                elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                    backend = "mps"                                             # Apple silicon
            if backend:
                dev = {"cuda": "cuda:0", "xpu": "xpu:0", "mps": "mps"}[backend]
                try:
                    if backend == "mps":
                        info["gpu"] = "Apple GPU"
                    else:
                        mod = getattr(torch, backend)
                        info["gpu"] = mod.get_device_name(0)
                        info["vram"] = round(mod.get_device_properties(0).total_memory / 1024 ** 3, 1)
                    # run a real kernel: a GPU that is too new / too old for this build fails here, not mid-training
                    x = torch.ones((1, 3, 16, 16), device=dev)
                    k = torch.ones((4, 3, 3, 3), device=dev)
                    float(torch.nn.functional.conv2d(x, k).sum())
                    info["cuda"] = True
                    info["backend"] = {"cuda": "ROCm" if info["hip_build"] else "CUDA",
                                       "xpu": "Intel XPU", "mps": "Apple MPS"}[backend]
                    info["gpu_device"] = {"cuda": "0", "xpu": "xpu:0", "mps": "mps"}[backend]
                except Exception as e:
                    info["cuda"] = False
                    first = (str(e).strip().splitlines() or [""])[0]
                    if backend == "cuda" and not info["hip_build"]:
                        nv = _nvidia_details()
                        info["nvidia"] = nv
                        info["gpu_problem"] = _gpu_problem(torch, nv, first)
                    else:
                        info["gpu_problem"] = (f"{info.get('gpu') or 'The GPU'} was found but could not run "
                                               f"({first[:160]}). Update the graphics driver. Running on the CPU for now.")
            elif _nvidia_driver_present() and not (info["hip_build"] or info["xpu_build"]):
                why = " ".join(str(w.message) for w in caught).strip()
                nv = _nvidia_details()
                info["nvidia"] = nv
                info["gpu_problem"] = _gpu_problem(torch, nv, why)
            else:
                info["gpu_problem"] = _other_gpu_problem(info)
        except Exception as e:  # pragma: no cover
            info["error"] = f"PyTorch not available: {e}"
        try:
            import ultralytics

            info["ultralytics"] = ultralytics.__version__
        except Exception as e:  # pragma: no cover
            info["error"] = (info["error"] or "") + f" Ultralytics not available: {e}"
        self._info = info
        return info

    def gpu_device(self) -> str | None:
        """Ultralytics device string of the usable GPU ('0', 'xpu:0', 'mps') or None."""
        info = self.torch_info()
        return info.get("gpu_device") if info.get("cuda") else None

    def device(self) -> str:
        pref = str(SETTINGS.get("device", "auto"))
        if pref != "auto":
            return pref
        return self.gpu_device() or "cpu"

    def reset_device_cache(self):
        self._models.clear()
        self._yoloe_key = None

    # ---------------------------------------------------------------- weights
    @staticmethod
    def weight_path(name: str) -> Path:
        return WEIGHTS_DIR / name

    def ensure_weight(self, name: str) -> str:
        """Return a local path for a named pretrained weight, downloading it if needed."""
        p = Path(name)
        if p.is_absolute() and p.exists():
            return str(p)
        local = self.weight_path(name)
        if local.exists() and local.stat().st_size > 100_000:
            return str(local)
        bundled = BUNDLED_WEIGHTS_DIR / name
        if bundled != local and bundled.exists() and bundled.stat().st_size > 100_000:
            return str(bundled)
        from ultralytics.utils.downloads import attempt_download_asset

        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        out = attempt_download_asset(str(local))
        if not Path(out).exists():
            raise RuntimeError(f"Could not download {name}. Check your internet connection.")
        return str(out)

    def _point_ultralytics_to_weights(self):
        try:
            from ultralytics.utils import SETTINGS as U

            if Path(U.get("weights_dir", "")) != WEIGHTS_DIR:
                U.update({"weights_dir": str(WEIGHTS_DIR)})
        except Exception:
            pass

    # ------------------------------------------------------------------ models
    def get_yolo(self, path: str):
        with _LOCK:
            key = "yolo:" + str(path)
            m = self._models.get(key)
            if m is None:
                from ultralytics import YOLO

                m = YOLO(self.ensure_weight(path) if not Path(path).exists() else path)
                self._models[key] = m
            return m

    def get_yoloe(self):
        with _LOCK:
            name = SETTINGS.get("yoloe_model", "yoloe-26s-seg.pt")
            key = "yoloe:" + name
            m = self._models.get(key)
            if m is None:
                self._check_clip()
                self._point_ultralytics_to_weights()
                self.ensure_weight("mobileclip2_b.ts")
                from ultralytics import YOLOE

                m = YOLOE(self.ensure_weight(name))
                self._models[key] = m
                self._yoloe_key = None
            return m

    def get_sam(self):
        with _LOCK:
            name = SETTINGS.get("sam_model", "mobile_sam.pt")
            key = "sam:" + name
            m = self._models.get(key)
            if m is None:
                from ultralytics import SAM

                m = SAM(self.ensure_weight(name))
                self._models[key] = m
            return m

    @staticmethod
    def _check_clip():
        try:
            import clip  # noqa: F401
        except Exception:
            raise RuntimeError(
                "The CLIP text encoder package is missing.\n\nRun setup.bat again, or install it with:\n"
                "pip install https://github.com/ultralytics/CLIP/archive/refs/heads/main.zip")

    # ----------------------------------------------------------- conversions
    @staticmethod
    def _results_to_shapes(r, cls_map: dict[int, int] | None, want: str, min_area: float = 4.0) -> list[dict]:
        """Convert an Ultralytics Results object to project shapes.

        want: "box" | "polygon"
        cls_map: model class idx -> project class idx (None = identity); missing keys are dropped.
        """
        shapes = []
        if r.boxes is None or len(r.boxes) == 0:
            return shapes
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        polys = None
        want_list = want if isinstance(want, (list, tuple)) else None
        if (want == "polygon" or (want_list and "polygon" in want_list)) and r.masks is not None:
            try:
                polys = r.masks.xy
            except Exception:
                polys = None
        for i in range(len(xyxy)):
            c = int(cls[i])
            if cls_map is not None:
                if c not in cls_map:
                    continue
                c = cls_map[c]
            x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
            if (x2 - x1) * (y2 - y1) < min_area:
                continue
            w_i = (want_list[c] if 0 <= c < len(want_list) else "box") if want_list else want
            if w_i == "polygon" and polys is not None and i < len(polys) and len(polys[i]) >= 3:
                pts = simplify_polygon(polys[i])
                if len(pts) >= 3:
                    shapes.append({"cls": c, "type": "polygon", "points": pts, "conf": round(float(conf[i]), 3),
                                   "source": "ai"})
                    continue
            shapes.append({"cls": c, "type": "box", "points": [[round(x1, 2), round(y1, 2)], [round(x2, 2), round(y2, 2)]],
                           "conf": round(float(conf[i]), 3), "source": "ai"})
        return shapes

    # ---------------------------------------------------- 1) text prompting
    @staticmethod
    def _as_lists(prompts) -> list[list[str]]:
        """Each class may have several descriptions ("a | b | c" or a list) – returns a list per class."""
        out = []
        for i, p in enumerate(prompts):
            if isinstance(p, (list, tuple)):
                parts = [str(x).strip() for x in p if str(x).strip()]
            else:
                parts = [x.strip() for x in str(p or "").split("|") if x.strip()]
            out.append(parts or [f"object {i}"])
        return out

    def _text_embeddings(self, m, prompts):
        """Prompt ensemble: average the normalised text embeddings of all descriptions of a class.
        Several plain descriptions are much more reliable for railway parts than one word."""
        import torch

        lists = self._as_lists(prompts)
        flat = [t for ps in lists for t in ps]
        pe = m.get_text_pe(flat).detach().float().reshape(len(flat), -1).cpu()
        pe = torch.nn.functional.normalize(pe, dim=-1)
        out, k = [], 0
        for ps in lists:
            e = pe[k:k + len(ps)].mean(0)
            k += len(ps)
            out.append(torch.nn.functional.normalize(e, dim=-1))
        return torch.stack(out)            # (n_classes, D)

    def _set_embeddings(self, m, names, emb):
        param = next(m.model.parameters())
        m.model.set_classes(names, emb.unsqueeze(0).to(param.device, dtype=param.dtype))
        m.predictor = None

    def text_detect(self, image_path: str, prompts: list, conf: float = 0.25, iou: float = 0.6,
                    want: str = "box", imgsz: int = 640, tiles: bool = False) -> list[dict]:
        """Open-vocabulary detection: prompts[i] describes project class i (str with " | " or list of str)."""
        with _LOCK:
            m = self.get_yoloe()
            lists = self._as_lists(prompts)
            key = ("text", tuple(tuple(x) for x in lists))
            if self._yoloe_key != key:
                self._set_embeddings(m, [f"class{i}" for i in range(len(lists))], self._text_embeddings(m, lists))
                self._yoloe_key = key
            return self._predict(m, image_path, None, want, conf, iou, imgsz, tiles)

    # --------------------------------------------- 2) visual (example) prompting
    def prepare_visual(self, examples: list[tuple[str, list[list[float]], list[int]]], n_classes: int,
                       fallback_prompts: list[str] | None = None, progress=None) -> list[int]:
        """Build per-class embeddings from labelled example images.

        examples: list of (image_path, [[x1,y1,x2,y2],...], [project_cls,...])
        Returns list of project classes that have at least one visual example.
        """
        import torch
        from ultralytics.models.yolo.yoloe import YOLOEVPDetectPredictor

        with _LOCK:
            m = self.get_yoloe()
            dev = self.device()
            sums: dict[int, torch.Tensor] = {}
            counts: dict[int, int] = {}
            pred = YOLOEVPDetectPredictor(overrides={"task": "detect", "mode": "predict", "save": False,
                                                     "verbose": False, "batch": 1, "device": dev, "imgsz": 640})
            for n, (img, boxes, clss) in enumerate(examples):
                if progress:
                    progress(n, len(examples), f"Learning from example {n + 1}/{len(examples)}")
                if not boxes:
                    continue
                uniq = sorted(set(clss))
                local = {c: i for i, c in enumerate(uniq)}
                m.model.model[-1].nc = len(uniq)
                pred.set_prompts({"bboxes": np.array(boxes, dtype=np.float32),
                                  "cls": np.array([local[c] for c in clss], dtype=np.int64)})
                pred.setup_model(model=m.model, verbose=False)
                vpe = pred.get_vpe(str(img))  # (1, k, D)
                vpe = vpe.detach().float().reshape(len(uniq), -1)
                for c, i in local.items():
                    sums[c] = sums.get(c, 0) + vpe[i].cpu()
                    counts[c] = counts.get(c, 0) + 1
            if not sums:
                raise RuntimeError("No labelled examples found. Draw at least one box for a class first.")
            names, embs = [], []
            text_pe = None
            present = sorted(sums)
            for c in range(n_classes):
                if c in sums:
                    e = sums[c] / counts[c]
                else:
                    if fallback_prompts is None:
                        continue
                    if text_pe is None:
                        text_pe = self._text_embeddings(m, fallback_prompts)
                    e = text_pe[c]
                e = torch.nn.functional.normalize(e, dim=-1)
                names.append(f"class{c}")
                embs.append(e)
            self._set_embeddings(m, names, torch.stack(embs))
            self._visual_map = {i: int(n[5:]) for i, n in enumerate(names)}
            self.visual_present = set(present)
            self._yoloe_key = ("visual", id(examples), len(examples))
            return present

    def visual_detect(self, image_path: str, conf: float = 0.25, iou: float = 0.6, want: str = "box",
                      imgsz: int = 640, tiles: bool = False) -> list[dict]:
        with _LOCK:
            m = self.get_yoloe()
            if not (self._yoloe_key and self._yoloe_key[0] == "visual"):
                raise RuntimeError("Visual examples not prepared")
            return self._predict(m, image_path, self._visual_map, want, conf, iou, imgsz, tiles)

    # ------------------------------------------------ 3) user's trained model
    def model_class_map(self, model_path: str, lookup) -> dict[int, int]:
        """model class idx → project class idx. lookup: list of names or {lower name/alias: idx}."""
        from ..railway import standard_name

        m = self.get_yolo(model_path)
        names = m.names if isinstance(m.names, dict) else dict(enumerate(m.names))
        if not isinstance(lookup, dict):
            lookup = {n.lower(): i for i, n in enumerate(lookup)}
        out = {}
        for k, v in names.items():
            low = str(v).lower()
            std = (standard_name(str(v)) or "").lower()
            if low in lookup:
                out[int(k)] = lookup[low]
            elif std and std in lookup:
                out[int(k)] = lookup[std]
        return out

    def model_imgsz(self, model_path: str, default: int = 640) -> int:
        """Image size the model was trained with (a 960 px model should also predict at 960)."""
        try:
            m = self.get_yolo(model_path)
            a = (getattr(m, "ckpt", None) or {}).get("train_args", {}) or m.overrides
            v = a.get("imgsz", default)
            return int(v[0] if isinstance(v, (list, tuple)) else v)
        except Exception:
            return default

    def model_detect(self, model_path: str, image_path: str, project_classes, conf: float = 0.25,
                     iou: float = 0.6, want: str = "box", imgsz: int | None = None, tiles: bool = False) -> list[dict]:
        with _LOCK:
            m = self.get_yolo(model_path)
            cls_map = self.model_class_map(model_path, project_classes)
            return self._predict(m, image_path, cls_map, want, conf, iou, imgsz or self.model_imgsz(model_path),
                                 tiles)

    # ------------------------------------------------- shared prediction (+ small-part tiles)
    def _predict(self, m, image_path, cls_map, want, conf, iou, imgsz, tiles=False) -> list[dict]:
        """Whole image, and optionally 2×2 overlapping tiles for small parts (clips, bolts, insulators)."""
        r = m.predict(str(image_path), conf=conf, iou=iou, imgsz=imgsz, device=self.device(), verbose=False,
                      retina_masks=False)[0]
        shapes = self._results_to_shapes(r, cls_map, want)
        if tiles:
            img = r.orig_img
            H, W = img.shape[:2]
            tw, th = int(W * 0.58), int(H * 0.58)
            for ox in (0, W - tw):
                for oy in (0, H - th):
                    crop = np.ascontiguousarray(img[oy:oy + th, ox:ox + tw])
                    rt = m.predict(crop, conf=conf, iou=iou, imgsz=imgsz, device=self.device(), verbose=False,
                                   retina_masks=False)[0]
                    for sh in self._results_to_shapes(rt, cls_map, want):
                        # drop parts cut by the tile border – the full-image pass or another tile has them
                        x1, y1 = min(p[0] for p in sh["points"]), min(p[1] for p in sh["points"])
                        x2, y2 = max(p[0] for p in sh["points"]), max(p[1] for p in sh["points"])
                        edge = 3
                        if (x1 < edge and ox > 0) or (y1 < edge and oy > 0) or \
                                (x2 > tw - edge and ox + tw < W) or (y2 > th - edge and oy + th < H):
                            continue
                        sh["points"] = [[round(p[0] + ox, 2), round(p[1] + oy, 2)] for p in sh["points"]]
                        shapes.append(sh)
        return shapes

    def model_class_names(self, model_path: str) -> list[str]:
        m = self.get_yolo(model_path)
        names = m.names if isinstance(m.names, dict) else dict(enumerate(m.names))
        return [names[k] for k in sorted(names)]

    # ------------------------------------------------------------- 4) SAM
    def sam_point(self, image_path: str, x: float, y: float) -> list[list[float]]:
        with _LOCK:
            s = self.get_sam()
            r = s(str(image_path), points=[[float(x), float(y)]], labels=[1], device=self.device(), verbose=False)[0]
            return self._best_sam_polygon(r)

    def sam_boxes(self, image_path: str, boxes: list[list[float]]) -> list[list[list[float]]]:
        """Segment each box → polygon (empty list when SAM fails for a box)."""
        if not boxes:
            return []
        with _LOCK:
            s = self.get_sam()
            r = s(str(image_path), bboxes=[[float(v) for v in b] for b in boxes], device=self.device(), verbose=False)[0]
            out = []
            if r.masks is None:
                return [[] for _ in boxes]
            data = r.masks.data.cpu().numpy()
            for i in range(len(boxes)):
                if i < len(data):
                    poly = mask_to_polygon(self._mask_to_orig(data[i], r.orig_shape))
                    out.append(poly)
                else:
                    out.append([])
            return out

    @staticmethod
    def _mask_to_orig(mask: np.ndarray, orig_shape) -> np.ndarray:
        import cv2

        h, w = orig_shape[:2]
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        return mask

    def _best_sam_polygon(self, r) -> list[list[float]]:
        if r.masks is None or len(r.masks.data) == 0:
            return []
        data = r.masks.data.cpu().numpy()
        # choose the mask with the largest area among returned candidates
        areas = data.reshape(len(data), -1).sum(1)
        m = data[int(np.argmax(areas))] if len(data) > 1 else data[0]
        return mask_to_polygon(self._mask_to_orig(m, r.orig_shape))

    # ------------------------------------------------------------ utilities
    def unload(self):
        with _LOCK:
            self._models.clear()
            self._yoloe_key = None
            try:
                import gc

                import torch

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


ENGINE = AIEngine()
