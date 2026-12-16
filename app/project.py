"""Project data model: classes, images, annotations, trained models, datasets.

Project folder layout::

    MyProject/
        project.json      # everything (classes, per-image annotations, models, datasets)
        images/           # imported images (copied)
        datasets/         # exported dataset versions (YOLO / COCO)
        runs/             # training runs
        models/           # final trained weights (.pt)
        videos/           # tracking outputs (annotated videos, CSV, recordings)
        .cache/thumbs/    # thumbnails

Shape format (image pixel coordinates)::

    {"cls": 0, "type": "box" | "polygon", "points": [[x, y], ...], "conf": 0.87 | None, "source": "manual" | "ai"}

    box -> points = [[x1, y1], [x2, y2]]
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

from .config import CLASS_COLORS, IMAGE_EXTS

PROJECT_FILE = "project.json"
SCHEMA_VERSION = 1


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def image_size(path: Path) -> tuple[int, int]:
    """Read image size quickly from the header."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            w, h = im.size
            try:  # honour EXIF orientation
                exif = im.getexif()
                if exif.get(0x0112) in (5, 6, 7, 8):
                    w, h = h, w
            except Exception:
                pass
            return int(w), int(h)
    except Exception:
        try:
            import cv2
            import numpy as np

            im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is not None:
                return int(im.shape[1]), int(im.shape[0])
        except Exception:
            pass
    return 0, 0


def shape_bbox(shape: dict) -> tuple[float, float, float, float]:
    pts = shape["points"]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def box_to_polygon(shape: dict) -> list[list[float]]:
    x1, y1, x2, y2 = shape_bbox(shape)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


class Project:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.name = self.root.name
        self.description = ""
        self.created = _now()
        self.classes: list[dict] = []           # {"name", "color", "prompt"}
        self.images: dict[str, dict] = {}       # key(filename) -> record
        self.order: list[str] = []
        self.models: list[dict] = []
        self.datasets: list[dict] = []
        self.active_model: str | None = None
        self.meta: dict = {}
        self.dirty = False
        self._listeners = []

    # ------------------------------------------------------------------ paths
    @property
    def images_dir(self) -> Path:
        return self.root / "images"

    @property
    def datasets_dir(self) -> Path:
        return self.root / "datasets"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def videos_dir(self) -> Path:
        return self.root / "videos"

    @property
    def thumbs_dir(self) -> Path:
        return self.root / ".cache" / "thumbs"

    def image_path(self, key: str) -> Path:
        return self.images_dir / key

    def ensure_dirs(self):
        for d in (self.images_dir, self.datasets_dir, self.runs_dir, self.models_dir, self.videos_dir, self.thumbs_dir):
            d.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------------- lifecycle
    @classmethod
    def create(cls, root: str | Path, name: str, classes: list[str] | None = None, description: str = "") -> "Project":
        p = cls(root)
        p.name = name
        p.description = description
        p.ensure_dirs()
        for c in classes or []:
            if isinstance(c, dict):
                p.add_template_classes([c])
            elif p.class_index(c) < 0:
                p.add_class(c)
        p.meta["template"] = "railway" if any(isinstance(c, dict) for c in classes or []) else "custom"
        p.save()
        return p

    @classmethod
    def open(cls, root: str | Path) -> "Project":
        root = Path(root)
        if root.is_file():
            root = root.parent
        f = root / PROJECT_FILE
        if not f.exists():
            raise FileNotFoundError(f"No {PROJECT_FILE} found in {root}")
        data = json.loads(f.read_text(encoding="utf-8"))
        p = cls(root)
        p.name = data.get("name", root.name)
        p.description = data.get("description", "")
        p.created = data.get("created", _now())
        p.classes = data.get("classes", [])
        p.images = data.get("images", {})
        p.order = [k for k in data.get("order", list(p.images.keys())) if k in p.images]
        for k in p.images:
            if k not in p.order:
                p.order.append(k)
        p.models = data.get("models", [])
        p.datasets = data.get("datasets", [])
        p.active_model = data.get("active_model")
        p.meta = data.get("meta", {})
        p.ensure_dirs()
        p._relocate_paths()
        # sanity: drop records whose file vanished
        missing = [k for k in p.order if not p.image_path(k).exists()]
        for k in missing:
            p.images.pop(k, None)
        if missing:
            p.order = [k for k in p.order if k in p.images]
            p.dirty = True
        return p

    def _relocate_paths(self):
        """If the project folder was moved/copied, re-point stored absolute paths into the new location."""
        def fix(path, sub):
            if not path or Path(path).exists():
                return path
            cand = self.root / sub / Path(path).name
            return str(cand) if cand.exists() else path

        for m in self.models:
            new = fix(m.get("path"), "models")
            if new != m.get("path"):
                if self.active_model == m.get("path"):
                    self.active_model = new
                m["path"] = new
                self.dirty = True
        if self.active_model and not Path(self.active_model).exists():
            self.active_model = fix(self.active_model, "models")
        for d in self.datasets:
            new = fix(d.get("path"), "datasets")
            if new != d.get("path"):
                d["path"] = new
                d["yaml"] = str(Path(new) / "data.yaml") if d.get("yaml") else ""
                self.dirty = True

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA_VERSION,
            "app": "VisionTrack Studio",
            "name": self.name,
            "description": self.description,
            "created": self.created,
            "modified": _now(),
            "classes": self.classes,
            "order": self.order,
            "images": self.images,
            "models": self.models,
            "datasets": self.datasets,
            "active_model": self.active_model,
            "meta": self.meta,
        }

    def save(self):
        self.root.mkdir(parents=True, exist_ok=True)
        f = self.root / PROJECT_FILE
        tmp = self.root / (PROJECT_FILE + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, f)
        # rolling backup (one per session-hour) to protect user work
        try:
            bdir = self.root / ".cache" / "backups"
            bdir.mkdir(parents=True, exist_ok=True)
            b = bdir / f"project_{datetime.now().strftime('%Y%m%d_%H')}.json"
            if not b.exists():
                shutil.copy2(f, b)
                backups = sorted(bdir.glob("project_*.json"))
                for old in backups[:-24]:
                    old.unlink(missing_ok=True)
        except Exception:
            pass
        self.dirty = False

    def mark_dirty(self):
        self.dirty = True

    # ---------------------------------------------------------------- classes
    def class_names(self) -> list[str]:
        return [c["name"] for c in self.classes]

    def class_color(self, idx: int) -> str:
        if 0 <= idx < len(self.classes):
            return self.classes[idx].get("color", CLASS_COLORS[idx % len(CLASS_COLORS)])
        return "#9CA3AF"

    def class_prompt(self, idx: int) -> str:
        c = self.classes[idx]
        return (c.get("prompt") or c["name"]).strip()

    def add_class(self, name: str, color: str | None = None, prompt: str = "", group: str | None = None,
                  shape: str = "box", defect: bool | None = None, hint: str = "") -> int:
        from .railway import infer_group

        name = name.strip()
        if not name:
            raise ValueError("Class name cannot be empty")
        if name.lower() in [n.lower() for n in self.class_names()]:
            raise ValueError(f"Class '{name}' already exists")
        used = {c.get("color") for c in self.classes}
        if color is None:
            color = next((c for c in CLASS_COLORS if c not in used), CLASS_COLORS[len(self.classes) % len(CLASS_COLORS)])
        group = group or infer_group(name)
        self.classes.append({"name": name, "color": color, "prompt": prompt, "group": group, "shape": shape,
                             "defect": bool(defect) if defect is not None else group == "Defects", "hint": hint})
        self.mark_dirty()
        return len(self.classes) - 1

    def add_template_classes(self, items: list[dict]) -> tuple[int, int]:
        """Add template classes; existing classes with the same name get the template's metadata.
        Returns (added, updated)."""
        added = updated = 0
        for t in items:
            i = self.class_index(t["name"])
            if i < 0:                       # same object under an older / hand-made name (e.g. "sleeper")
                i = self.class_lookup().get(t["name"].lower(), -1)
            if i >= 0:
                c = self.classes[i]
                for k in ("group", "shape", "defect", "hint"):
                    if k in t:
                        c[k] = t[k]
                if not c.get("prompt"):
                    c["prompt"] = t.get("prompt", "")
                updated += 1
            else:
                self.add_class(t["name"], t.get("color"), t.get("prompt", ""), t.get("group"), t.get("shape", "box"),
                               t.get("defect"), t.get("hint", ""))
                added += 1
        self.mark_dirty()
        return added, updated

    def standardise_classes(self) -> list[tuple[str, str]]:
        """Rename classes to the standard railway names and fill in group / shape / colour / prompts / hints.
        Labels stay attached (they reference the class index). Returns [(old, new)]."""
        from .railway import rename_plan, template

        done = []
        for i, old, new in rename_plan(self.class_names()):
            self.update_class(i, name=new)
            done.append((old, new))
        for c in self.classes:
            t = template(c["name"])
            if not t:
                continue
            for k in ("group", "shape", "defect", "hint"):
                c[k] = t[k]
            if not c.get("prompt"):
                c["prompt"] = t["prompt"]
            if c["name"] in dict(done).values() or c.get("color") in (None, "", "#6366F1", "#22D3EE", "#F59E0B"):
                c["color"] = t["color"]
        self.mark_dirty()
        return done

    def class_lookup(self) -> dict[str, int]:
        """lower-case name / alias / standard name → class index (to map model class names)."""
        from .railway import standard_name

        out = {}
        for i, c in enumerate(self.classes):
            for n in [c["name"], *c.get("aliases", [])]:
                out.setdefault(n.lower(), i)
                std = standard_name(n)
                if std:
                    out.setdefault(std.lower(), i)
        return out

    def class_meta(self, idx: int) -> dict:
        from .railway import class_group, is_defect, shape_of

        c = self.classes[idx] if 0 <= idx < len(self.classes) else {"name": "?"}
        return {"group": class_group(c), "defect": is_defect(c), "shape": shape_of(c)}

    def line_calibration(self) -> dict[int, dict]:
        """Line classes (rails, wires) → where the centre line sits inside a box, learned from this
        project's own labels (see ai.lines.calibrate). Cached until those labels change."""
        from .railway import shape_of

        line_ids = [i for i, c in enumerate(self.classes) if shape_of(c) == "line"]
        polys: dict[int, list] = {i: [] for i in line_ids}
        sig = []
        for k in self.order:
            for s in self.images[k].get("shapes", []):
                if s["cls"] in polys and s.get("type") == "polygon" and len(s.get("points", [])) >= 3:
                    polys[s["cls"]].append(s["points"])
                    sig.append((s["cls"], len(s["points"]), round(s["points"][0][0], 1), round(s["points"][0][1], 1)))
        key = (tuple(line_ids), hash(tuple(sig)))
        cached = getattr(self, "_line_cal_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        from .ai.lines import calibrate

        out = {}
        for i, pl in polys.items():
            cal = calibrate(pl) if len(pl) >= 3 else None
            if cal:
                out[i] = cal
        self._line_cal_cache = (key, out)
        return out

    def update_class(self, idx: int, name: str | None = None, color: str | None = None, prompt: str | None = None,
                     group: str | None = None, shape: str | None = None, defect: bool | None = None):
        c = self.classes[idx]
        if name is not None:
            name = name.strip()
            if not name:
                raise ValueError("Class name cannot be empty")
            others = [n.lower() for i, n in enumerate(self.class_names()) if i != idx]
            if name.lower() in others:
                raise ValueError(f"Class '{name}' already exists")
            if c["name"] != name:   # remember old names: trained models / reports still use them
                al = [a for a in c.get("aliases", []) if a.lower() != name.lower()]
                if c["name"] not in al:
                    al.append(c["name"])
                c["aliases"] = al
            c["name"] = name
        if color is not None:
            c["color"] = color
        if prompt is not None:
            c["prompt"] = prompt
        if group is not None:
            c["group"] = group
        if shape is not None:
            c["shape"] = shape
        if defect is not None:
            c["defect"] = bool(defect)
        self.mark_dirty()

    def remove_class(self, idx: int, reassign_to: int | None = None):
        """Delete a class. Shapes of that class are deleted or moved to `reassign_to`."""
        for rec in self.images.values():
            new = []
            for s in rec.get("shapes", []):
                if s["cls"] == idx:
                    if reassign_to is None:
                        continue
                    s["cls"] = reassign_to
                new.append(s)
            for s in new:
                if s["cls"] > idx:
                    s["cls"] -= 1
            rec["shapes"] = new
            self._refresh_status(rec)
        self.classes.pop(idx)
        self.mark_dirty()

    def move_class(self, idx: int, new_idx: int):
        if not (0 <= idx < len(self.classes) and 0 <= new_idx < len(self.classes)) or idx == new_idx:
            return
        order = list(range(len(self.classes)))
        order.insert(new_idx, order.pop(idx))
        mapping = {old: new for new, old in enumerate(order)}
        self.classes = [self.classes[o] for o in order]
        for rec in self.images.values():
            for s in rec.get("shapes", []):
                s["cls"] = mapping.get(s["cls"], s["cls"])
        self.mark_dirty()

    def class_index(self, name: str) -> int:
        low = name.strip().lower()
        for i, n in enumerate(self.class_names()):
            if n.lower() == low:
                return i
        return -1

    # ----------------------------------------------------------------- images
    def add_images(self, paths, copy_files: bool = True, progress=None) -> list[str]:
        """Import image files. Returns list of new keys."""
        self.ensure_dirs()
        added = []
        paths = [Path(p) for p in paths]
        total = len(paths)
        for i, src in enumerate(paths):
            if progress and progress(i, total, src.name) is False:
                break
            if src.suffix.lower() not in IMAGE_EXTS or not src.exists():
                continue
            key = self._unique_key(src.name)
            dst = self.image_path(key)
            try:
                if src.resolve() != dst.resolve():
                    if copy_files:
                        shutil.copy2(src, dst)
                    else:
                        shutil.move(str(src), dst)
            except Exception:
                continue
            w, h = image_size(dst)
            if w == 0:
                dst.unlink(missing_ok=True)
                continue
            self.images[key] = {"w": w, "h": h, "status": "unlabeled", "shapes": [], "added": _now(),
                                "source": str(src.name)}
            self.order.append(key)
            added.append(key)
        if added:
            self.mark_dirty()
        return added

    def register_image_file(self, file_in_images_dir: Path) -> str | None:
        """Register an image that is already inside images/ (e.g. extracted video frame)."""
        key = file_in_images_dir.name
        if key in self.images:
            return None
        w, h = image_size(file_in_images_dir)
        if w == 0:
            return None
        self.images[key] = {"w": w, "h": h, "status": "unlabeled", "shapes": [], "added": _now(), "source": key}
        self.order.append(key)
        self.mark_dirty()
        return key

    def _unique_key(self, name: str) -> str:
        stem, ext = os.path.splitext(name)
        stem = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in stem) or "image"
        ext = ext.lower()
        key = stem + ext
        n = 1
        while key in self.images or self.image_path(key).exists():
            key = f"{stem}_{n}{ext}"
            n += 1
        return key

    def remove_images(self, keys, delete_files: bool = True):
        keys = set(keys)
        for k in keys:
            self.images.pop(k, None)
            if delete_files:
                try:
                    self.image_path(k).unlink(missing_ok=True)
                except Exception:
                    pass
            try:
                (self.thumbs_dir / (k + ".jpg")).unlink(missing_ok=True)
            except Exception:
                pass
        self.order = [k for k in self.order if k not in keys]
        self.mark_dirty()

    # ------------------------------------------------------------ annotations
    def get_shapes(self, key: str) -> list[dict]:
        return copy.deepcopy(self.images.get(key, {}).get("shapes", []))

    def set_shapes(self, key: str, shapes: list[dict], status: str | None = None):
        rec = self.images.get(key)
        if rec is None:
            return
        rec["shapes"] = copy.deepcopy(shapes)
        if status:
            rec["status"] = status
        else:
            self._refresh_status(rec)
        rec["modified"] = _now()
        self.mark_dirty()

    def set_status(self, key: str, status: str):
        rec = self.images.get(key)
        if rec is None:
            return
        rec["status"] = status
        if status == "verified":
            rec["verified_at"] = _now()
        self.mark_dirty()

    @staticmethod
    def _refresh_status(rec: dict):
        if rec.get("status") == "verified":
            return
        rec["status"] = "review" if rec.get("shapes") else "unlabeled"

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        n = len(self.order)
        by_status = {"unlabeled": 0, "review": 0, "verified": 0}
        per_class = [0] * len(self.classes)
        per_class_img = [0] * len(self.classes)
        boxes = polys = 0
        for k in self.order:
            rec = self.images[k]
            by_status[rec.get("status", "unlabeled")] = by_status.get(rec.get("status", "unlabeled"), 0) + 1
            seen = set()
            for s in rec.get("shapes", []):
                c = s["cls"]
                if 0 <= c < len(per_class):
                    per_class[c] += 1
                    seen.add(c)
                if s["type"] == "box":
                    boxes += 1
                else:
                    polys += 1
            for c in seen:
                per_class_img[c] += 1
        per_group: dict[str, int] = {}
        defects = 0
        for i, cnt in enumerate(per_class):
            meta = self.class_meta(i)
            per_group[meta["group"]] = per_group.get(meta["group"], 0) + cnt
            if meta["defect"]:
                defects += cnt
        return {
            "images": n,
            "per_group": per_group,
            "defects": defects,
            "status": by_status,
            "per_class": per_class,
            "per_class_images": per_class_img,
            "annotations": boxes + polys,
            "boxes": boxes,
            "polygons": polys,
            "classes": len(self.classes),
            "models": len(self.models),
            "datasets": len(self.datasets),
        }

    # ----------------------------------------------------------------- models
    def add_model(self, info: dict):
        self.models = [m for m in self.models if m.get("path") != info.get("path")]
        self.models.insert(0, info)
        if not self.active_model:
            self.active_model = info.get("path")
        self.mark_dirty()

    def remove_model(self, path: str):
        self.models = [m for m in self.models if m.get("path") != path]
        if self.active_model == path:
            self.active_model = self.models[0]["path"] if self.models else None
        self.mark_dirty()

    def add_dataset(self, info: dict):
        self.datasets = [d for d in self.datasets if d.get("path") != info.get("path")]
        self.datasets.insert(0, info)
        self.mark_dirty()

    def remove_dataset(self, path: str):
        self.datasets = [d for d in self.datasets if d.get("path") != path]
        self.mark_dirty()


def is_project_dir(path: str | Path) -> bool:
    return (Path(path) / PROJECT_FILE).exists()


def timestamp_name(prefix: str) -> str:
    return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
