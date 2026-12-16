"""Dataset export: YOLO (detect / segment) and COCO, with split + offline augmentation."""
from __future__ import annotations

import json
import random
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from .project import Project, box_to_polygon, shape_bbox

FORMATS = {
    "yolo-detect": "YOLO – Detection (boxes)",
    "yolo-segment": "YOLO – Segmentation (polygons)",
    "coco": "COCO JSON (boxes + polygons)",
}


def select_images(project: Project, include: str) -> list[str]:
    keys = []
    for k in project.order:
        rec = project.images[k]
        st = rec.get("status", "unlabeled")
        if include == "verified" and st == "verified":
            keys.append(k)
        elif include == "labeled" and (st == "verified" or (st == "review" and rec.get("shapes"))):
            keys.append(k)
    return keys


def split_keys(keys: list[str], ratios=(0.8, 0.2, 0.0), seed=42) -> dict[str, list[str]]:
    keys = list(keys)
    rnd = random.Random(seed)
    rnd.shuffle(keys)
    n = len(keys)
    if n == 0:
        return {"train": [], "val": [], "test": []}
    tr, va, te = ratios
    tot = tr + va + te or 1
    n_val = int(round(n * va / tot))
    n_test = int(round(n * te / tot))
    if va > 0 and n >= 2 and n_val == 0:
        n_val = 1
    if n_val + n_test >= n:
        n_test = 0
        n_val = min(n_val, max(n - 1, 0))
    val = keys[:n_val]
    test = keys[n_val:n_val + n_test]
    train = keys[n_val + n_test:]
    return {"train": train, "val": val, "test": test}


# ----------------------------------------------------------------- augmentation
def _load_pil(path: Path):
    from PIL import Image, ImageOps

    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def _aug_geometry(points, op, W, H):
    out = []
    for x, y in points:
        if op == "fliph":
            out.append([W - x, y])
        elif op == "flipv":
            out.append([x, H - y])
        elif op == "rot90":      # 90° clockwise
            out.append([H - y, x])
        else:
            out.append([x, y])
    return out


def augment_image(im, shapes, ops: list[str], rnd: random.Random):
    """Apply a list of ops to a PIL image and its shapes. Returns (image, shapes)."""
    from PIL import Image, ImageEnhance, ImageFilter

    W, H = im.size
    shapes = [dict(s, points=[list(p) for p in s["points"]]) for s in shapes]
    for op in ops:
        if op in ("fliph", "flipv", "rot90"):
            for s in shapes:
                s["points"] = _aug_geometry(s["points"], op, W, H)
                if s["type"] == "box":
                    x1, y1, x2, y2 = shape_bbox(s)
                    s["points"] = [[x1, y1], [x2, y2]]
            if op == "fliph":
                im = im.transpose(Image.FLIP_LEFT_RIGHT)
            elif op == "flipv":
                im = im.transpose(Image.FLIP_TOP_BOTTOM)
            else:
                im = im.transpose(Image.ROTATE_270)  # PIL rotates counter-clockwise
                W, H = H, W
        elif op == "brightness":
            im = ImageEnhance.Brightness(im).enhance(rnd.uniform(0.6, 1.4))
            im = ImageEnhance.Contrast(im).enhance(rnd.uniform(0.7, 1.3))
        elif op == "color":
            im = ImageEnhance.Color(im).enhance(rnd.uniform(0.4, 1.6))
        elif op == "blur":
            im = im.filter(ImageFilter.GaussianBlur(radius=rnd.uniform(0.6, 2.0)))
        elif op == "noise":
            a = np.asarray(im).astype(np.int16)
            a = a + np.random.default_rng(rnd.randint(0, 10 ** 9)).normal(0, rnd.uniform(4, 14), a.shape).astype(np.int16)
            im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        elif op == "gray":
            im = im.convert("L").convert("RGB")
    return im, shapes


def pick_ops(aug: dict, rnd: random.Random) -> list[str]:
    candidates = [k for k in ("fliph", "flipv", "rot90", "brightness", "color", "blur", "noise", "gray") if aug.get(k)]
    if not candidates:
        return []
    k = rnd.randint(1, min(3, len(candidates)))
    ops = rnd.sample(candidates, k)
    order = ["rot90", "fliph", "flipv", "brightness", "color", "gray", "blur", "noise"]
    return sorted(ops, key=order.index)


# --------------------------------------------------------------------- writers
def _yolo_lines(shapes, W, H, task, n_classes) -> list[str]:
    lines = []
    for s in shapes:
        c = int(s["cls"])
        if not (0 <= c < n_classes):
            continue
        if task == "detect":
            x1, y1, x2, y2 = shape_bbox(s)
            x1, x2 = max(0.0, x1), min(float(W), x2)
            y1, y2 = max(0.0, y1), min(float(H), y2)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            w, h = (x2 - x1) / W, (y2 - y1) / H
            lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        else:
            pts = box_to_polygon(s) if s["type"] == "box" else s["points"]
            if len(pts) < 3:
                continue
            coords = []
            for x, y in pts:
                coords.append(f"{min(max(x / W, 0.0), 1.0):.6f}")
                coords.append(f"{min(max(y / H, 0.0), 1.0):.6f}")
            lines.append(f"{c} " + " ".join(coords))
    return lines


def export_dataset(project: Project, name: str, fmt: str = "yolo-detect", include: str = "verified",
                   ratios=(0.8, 0.2, 0.0), seed: int = 42, aug: dict | None = None, progress=None) -> dict:
    aug = aug or {}
    copies = int(aug.get("copies", 0))
    keys = select_images(project, include)
    if not keys:
        raise ValueError("No images match the selection. Verify some images first (or include 'needs review').")
    if not project.classes:
        raise ValueError("Add at least one class first.")
    out = project.datasets_dir / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    splits = split_keys(keys, ratios, seed)
    if not splits["val"]:
        splits["val"] = list(splits["train"])  # tiny datasets: validate on train
    nC = len(project.classes)
    rnd = random.Random(seed)
    counts = {sp: {"images": 0, "instances": [0] * nC} for sp in splits}
    total = sum(len(v) for v in splits.values()) + (len(splits["train"]) * copies)
    done = 0
    task = "segment" if fmt == "yolo-segment" else "detect"
    coco = {sp: {"images": [], "annotations": [], "categories": [
        {"id": i + 1, "name": c["name"], "supercategory": "object"} for i, c in enumerate(project.classes)]}
        for sp in splits}
    ann_id = 1

    def write_sample(split, stem, src_path, im_pil, shapes, W, H):
        nonlocal ann_id
        img_dir = out / ("images" if fmt != "coco" else split) / (split if fmt != "coco" else "")
        img_dir.mkdir(parents=True, exist_ok=True)
        if im_pil is None:
            dst = img_dir / (stem + src_path.suffix.lower())
            shutil.copy2(src_path, dst)
        else:
            dst = img_dir / (stem + ".jpg")
            im_pil.save(dst, "JPEG", quality=92)
        counts[split]["images"] += 1
        for s in shapes:
            if 0 <= s["cls"] < nC:
                counts[split]["instances"][s["cls"]] += 1
        if fmt == "coco":
            img_id = len(coco[split]["images"]) + 1
            coco[split]["images"].append({"id": img_id, "file_name": dst.name, "width": W, "height": H})
            for s in shapes:
                if not (0 <= s["cls"] < nC):
                    continue
                x1, y1, x2, y2 = shape_bbox(s)
                poly = box_to_polygon(s) if s["type"] == "box" else s["points"]
                seg = [float(v) for pt in poly for v in pt]
                area = _poly_area(poly)
                coco[split]["annotations"].append({
                    "id": ann_id, "image_id": img_id, "category_id": s["cls"] + 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1], "area": area, "segmentation": [seg], "iscrowd": 0})
                ann_id += 1
        else:
            lbl_dir = out / "labels" / split
            lbl_dir.mkdir(parents=True, exist_ok=True)
            (lbl_dir / (stem + ".txt")).write_text("\n".join(_yolo_lines(shapes, W, H, task, nC)), encoding="utf-8")

    for split, sk in splits.items():
        for k in sk:
            rec = project.images[k]
            src = project.image_path(k)
            stem = Path(k).stem
            W, H = rec["w"], rec["h"]
            shapes = rec.get("shapes", [])
            if progress:
                progress(done, total, f"{split}: {k}")
            write_sample(split, stem, src, None, shapes, W, H)
            done += 1
            if split == "train" and copies > 0:
                try:
                    base = _load_pil(src)
                except Exception:
                    continue
                for c in range(copies):
                    ops = pick_ops(aug, rnd)
                    if not ops:
                        break
                    im2, sh2 = augment_image(base, shapes, ops, rnd)
                    if progress:
                        progress(done, total, f"augment: {k} ({'+'.join(ops)})")
                    write_sample(split, f"{stem}_aug{c + 1}", src, im2, sh2, im2.size[0], im2.size[1])
                    done += 1

    names = [c["name"] for c in project.classes]
    if fmt == "coco":
        for split in splits:
            if counts[split]["images"]:
                (out / f"{split}.json").write_text(json.dumps(coco[split]), encoding="utf-8")
    else:
        yaml_lines = [f"# VisionTrack Studio dataset – {name}", f"path: {out.as_posix()}", "train: images/train",
                      "val: images/val"]
        if splits["test"]:
            yaml_lines.append("test: images/test")
        yaml_lines.append(f"nc: {nC}")
        yaml_lines.append("names:")
        for i, n in enumerate(names):
            yaml_lines.append(f"  {i}: {json.dumps(n, ensure_ascii=False)}")
        (out / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    (out / "classes.txt").write_text("\n".join(names), encoding="utf-8")

    info = {
        "name": name,
        "path": str(out),
        "yaml": str(out / "data.yaml") if fmt != "coco" else "",
        "format": fmt,
        "task": task,
        "classes": names,
        "include": include,
        "ratios": list(ratios),
        "augment": aug,
        "counts": {sp: {"images": v["images"], "instances": v["instances"]} for sp, v in counts.items()},
        "total_images": sum(v["images"] for v in counts.values()),
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if progress:
        progress(total, total, "Done")
    return info


def _poly_area(pts) -> float:
    if len(pts) < 3:
        return 0.0
    a = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2
