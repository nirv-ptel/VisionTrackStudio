"""VisionTrack Studio – entry point.

    python main.py                          -> start the desktop app
    python main.py <project folder>         -> start and open a project
    python main.py --train-worker cfg.json  -> (internal) training subprocess
    python main.py --selftest report.txt    -> (internal) check every engine part of the build
"""
from __future__ import annotations

import multiprocessing
import os
import sys
import traceback
from datetime import datetime

if getattr(sys, "frozen", False):
    # Packaged software has no pip: never let Ultralytics try to install packages at runtime
    # (it would start "<exe> -m pip install …", i.e. a second copy of the app).
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from app.config import DATA_DIR, LOG_DIR  # noqa: E402  (light module: paths + settings only)

APP_ROOT = DATA_DIR


def _ensure_streams():
    """pythonw.exe / the windowed exe have no console: route stdout/stderr to a log file so libraries can print."""
    if sys.stdout is None or sys.stderr is None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        f = open(LOG_DIR / "app.log", "a", encoding="utf-8", buffering=1)
        f.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} =====\n")
        if sys.stdout is None:
            sys.stdout = f
        if sys.stderr is None:
            sys.stderr = f


def _arg_after(flag: str) -> str:
    i = sys.argv.index(flag)
    if i + 1 >= len(sys.argv):
        sys.stderr.write(f"{flag} needs a file path\n")
        sys.exit(2)
    return sys.argv[i + 1]


def _run_worker():
    from app.ai.train_worker import run

    sys.exit(run(_arg_after("--train-worker")))


def _run_selftest():
    from app.selftest import run

    sys.exit(run(_arg_after("--selftest")))


def _install_excepthook():
    def hook(etype, value, tb):
        text = "".join(traceback.format_exception(etype, value, tb))
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(LOG_DIR / "errors.log", "a", encoding="utf-8") as f:
                f.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} =====\n{text}")
        except Exception:
            pass
        try:
            sys.__stderr__ and sys.__stderr__.write(text)
        except Exception:
            pass
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox

            if QApplication.instance() is not None:
                box = QMessageBox(QMessageBox.Critical, "Unexpected error",
                                  f"{etype.__name__}: {value}\n\nThe app will keep running. "
                                  f"Details were saved to logs/errors.log")
                box.setDetailedText(text)
                box.exec()
        except Exception:
            pass

    sys.excepthook = hook


def main():
    _ensure_streams()
    _install_excepthook()
    os.chdir(APP_ROOT)
    if sys.platform.startswith("win"):
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VisionTrack.Studio.1")
        except Exception:
            pass
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    from app.config import APP_NAME, ORG_NAME

    app.setApplicationName(APP_NAME)
    app.setOrganizationName(ORG_NAME)
    from app.theme import app_icon, apply_theme

    apply_theme(app)
    app.setWindowIcon(app_icon())
    from app import ux

    ux.install(app)

    from app.splash import Splash

    splash = Splash()
    splash.show()
    app.processEvents()

    from app.mainwindow import MainWindow

    win = MainWindow()
    splash.finish_later(win)
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if args and os.path.isdir(args[0]):
        win.open_project(args[0])
    sys.exit(app.exec())


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--train-worker" in sys.argv:
        _ensure_streams()
        _run_worker()
    elif "--selftest" in sys.argv:
        _ensure_streams()
        _run_selftest()
    else:
        main()
