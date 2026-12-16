"""Application-wide paths, constants and persistent settings."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

APP_NAME = "VisionTrack Studio"
APP_VERSION = "1.3"
ORG_NAME = "VisionTrack"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".webm", ".mpg", ".mpeg"}


def app_dir() -> Path:
    """Folder that holds the application (portable install)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _writable(folder: Path) -> bool:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def data_dir(app_folder: Path) -> Path:
    """Folder for settings, projects, downloaded weights and logs.

    Normally this is the app folder itself (portable: copy the folder to any PC and it keeps its data).
    If the app was put somewhere read-only (e.g. C:\\Program Files), use %LOCALAPPDATA%\\VisionTrack Studio."""
    if _writable(app_folder):
        return app_folder
    base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    return base / APP_NAME


FROZEN = bool(getattr(sys, "frozen", False))
APP_DIR = app_dir()
DATA_DIR = data_dir(APP_DIR)
BUNDLED_WEIGHTS_DIR = APP_DIR / "weights"   # weights shipped with the software (read-only is fine)
WEIGHTS_DIR = DATA_DIR / "weights"
PROJECTS_DIR = DATA_DIR / "projects"
SETTINGS_FILE = DATA_DIR / "settings.json"
LOG_DIR = DATA_DIR / "logs"

for _d in (WEIGHTS_DIR, PROJECTS_DIR):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

# Class colour palette (high-contrast, colour-blind friendly-ish)
CLASS_COLORS = [
    "#6366F1", "#22D3EE", "#F59E0B", "#10B981", "#EF4444", "#EC4899", "#8B5CF6", "#84CC16",
    "#F97316", "#06B6D4", "#A855F7", "#14B8A6", "#EAB308", "#3B82F6", "#F43F5E", "#22C55E",
]

# Pretrained model catalogue (downloaded on demand from Ultralytics releases)
BASE_MODELS = {
    "detect": [
        ("yolo26n.pt", "YOLO26 Nano (fastest)"),
        ("yolo26s.pt", "YOLO26 Small (balanced)"),
        ("yolo26m.pt", "YOLO26 Medium (accurate)"),
        ("yolo26l.pt", "YOLO26 Large (GPU)"),
    ],
    "segment": [
        ("yolo26n-seg.pt", "YOLO26 Nano-Seg (fastest)"),
        ("yolo26s-seg.pt", "YOLO26 Small-Seg (balanced)"),
        ("yolo26m-seg.pt", "YOLO26 Medium-Seg (accurate)"),
        ("yolo26l-seg.pt", "YOLO26 Large-Seg (GPU)"),
    ],
}

YOLOE_MODELS = [
    ("yoloe-26s-seg.pt", "Small – fast"),
    ("yoloe-26m-seg.pt", "Medium – balanced"),
    ("yoloe-26l-seg.pt", "Large – most accurate"),
]

SAM_MODELS = [
    ("mobile_sam.pt", "MobileSAM – fast"),
    ("sam2.1_b.pt", "SAM 2.1 Base – accurate"),
]

DEFAULT_SETTINGS = {
    "device": "auto",              # auto | cpu | 0 | 1 ...
    "recent_projects": [],
    "yoloe_model": "yoloe-26s-seg.pt",
    "sam_model": "mobile_sam.pt",
    "autosave": True,
    "show_labels": True,
    "fill_opacity": 45,
    "polygon_simplify": 1.5,
    "confirm_delete": True,
}


class Settings:
    """Tiny JSON-backed settings store (portable, lives next to the app)."""

    def __init__(self, path: Path = SETTINGS_FILE):
        self.path = path
        self.data = dict(DEFAULT_SETTINGS)
        try:
            if path.exists():
                self.data.update(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            pass

    def get(self, key, default=None):
        return self.data.get(key, DEFAULT_SETTINGS.get(key, default))

    def set(self, key, value):
        self.data[key] = value
        self.save()

    def save(self):
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception:
            pass

    def add_recent(self, project_path: str):
        rec = [p for p in self.get("recent_projects", []) if p != project_path]
        rec.insert(0, project_path)
        self.set("recent_projects", rec[:10])


SETTINGS = Settings()
