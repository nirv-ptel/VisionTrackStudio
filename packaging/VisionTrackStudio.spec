# -*- mode: python ; coding: utf-8 -*-
# PyInstaller recipe for the standalone VisionTrack Studio software (used by BUILD_SOFTWARE.bat).
#
# Output: one folder with
#   VisionTrack Studio.exe   – the app (no console window)
#   VisionTrack Worker.exe   – console helper the app starts for training (reliable progress pipe)
#   _internal\               – Python runtime + libraries (the target PC needs no Python at all)
# The app's own source code is compiled to bytecode inside the archive; no .py files of the app are shipped.
import glob
import importlib.util
import os

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules, copy_metadata

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
ICON = os.path.join(ROOT, "app", "assets", "icon.ico")

datas = [(os.path.join(ROOT, "app", "assets"), os.path.join("app", "assets"))]
binaries = []
hiddenimports = [
    "lap", "openpyxl", "openpyxl.drawing.image", "clip", "ftfy", "regex", "psutil", "polars", "pynvml",
    "ultralytics.trackers.byte_tracker", "ultralytics.trackers.bot_sort", "ultralytics.trackers.utils.matching",
]
hiddenimports += collect_submodules("app")

# Third-party packages whose data files (yaml configs, fonts, vocab files) and lazy imports must be bundled.
for pkg in ("ultralytics", "clip", "qtawesome", "polars", "_polars_runtime_32"):
    try:
        d, b, h = collect_all(pkg, include_py_files=False)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception as e:  # optional package not installed
        print(f"[spec] skip {pkg}: {e}")

# torchvision loads its C++ ops (_C_stable / image_stable + their DLLs) with torch.ops.load_library, which
# PyInstaller cannot see. Without them NMS fails ("operator torchvision::nms does not exist").
_tv_spec = importlib.util.find_spec("torchvision")
if _tv_spec and _tv_spec.origin:
    _tv_dir = os.path.dirname(_tv_spec.origin)
    for _pat in ("*.pyd", "*.so", "*.dll", "*.dylib"):
        for _f in glob.glob(os.path.join(_tv_dir, _pat)):
            binaries.append((_f, "torchvision"))

datas += collect_data_files("pyqtgraph")
hiddenimports += collect_submodules(
    "pyqtgraph",
    filter=lambda n: not n.startswith(("pyqtgraph.examples", "pyqtgraph.opengl", "pyqtgraph.jupyter",
                                       "pyqtgraph.util.colorama", "pyqtgraph.canvas", "pyqtgraph.flowchart")))

# Package metadata: Ultralytics checks installed versions (importlib.metadata) before using lap / CLIP etc.
try:
    datas += copy_metadata("ultralytics", recursive=True)
except Exception as e:
    print(f"[spec] recursive metadata failed: {e}")
    datas += copy_metadata("ultralytics")
for dist in ("lap", "clip", "openpyxl", "PySide6", "qtawesome", "pyqtgraph", "ftfy", "regex", "torch", "torchvision",
             "opencv-python", "numpy", "pillow", "polars", "psutil", "matplotlib", "pyyaml", "requests", "tqdm"):
    try:
        datas += copy_metadata(dist)
    except Exception as e:
        print(f"[spec] no metadata for {dist}: {e}")

excludes = [
    "tkinter", "_tkinter", "IPython", "jupyter", "jupyter_client", "notebook", "ipykernel", "pytest",
    "tensorboard", "wandb", "mlflow", "clearml", "comet_ml", "neptune", "dvclive",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.QtWebChannel",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.Qt3DExtras", "PySide6.QtQuick3D", "PySide6.QtCharts",
    "PySide6.QtDataVisualization", "PySide6.QtGraphs", "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets",
    "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.QtLocation", "PySide6.QtPositioning", "PySide6.QtBluetooth",
    "PySide6.QtNfc", "PySide6.QtSensors", "PySide6.QtSerialPort", "PySide6.QtRemoteObjects", "PySide6.QtScxml",
    "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtSpatialAudio", "PySide6.QtTextToSpeech",
    "PyQt5", "PyQt6", "PySide2",
]

a = Analysis(
    [os.path.join(ROOT, "main.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,  # keep asserts: Ultralytics uses them for control flow
    # TorchScript / Ultralytics read source of some functions at runtime: ship .py next to the bytecode
    # for these third-party libraries only (the app itself stays bytecode-only).
    module_collection_mode={"torch": "pyz+py", "torchvision": "pyz+py", "ultralytics": "pyz+py", "clip": "pyz+py"},
)
pyz = PYZ(a.pure)

VERSION_FILE = os.path.join(SPECPATH, "version_info.txt")

app_exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="VisionTrack Studio",
    icon=ICON,
    version=VERSION_FILE,
    console=False,
    disable_windowed_traceback=False,
    upx=False,
    strip=False,
)
worker_exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="VisionTrack Worker",
    icon=ICON,
    version=VERSION_FILE,
    console=True,
    upx=False,
    strip=False,
)
coll = COLLECT(
    app_exe, worker_exe,
    a.binaries, a.datas,
    strip=False,
    upx=False,
    name="VisionTrack Studio",
)
