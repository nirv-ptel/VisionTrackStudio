"""Generic background task runner (keeps the UI responsive)."""
from __future__ import annotations

import traceback

from PySide6.QtCore import QThread, Signal


class Cancelled(Exception):
    pass


class TaskThread(QThread):
    """Run `fn(ctx)` in a background thread.

    ctx.progress(i, n, msg)  -> report progress (raises Cancelled if cancel requested)
    ctx.emit(obj)            -> stream partial results to the UI (signal `partial`)
    ctx.cancelled            -> bool
    """

    progress = Signal(int, int, str)
    partial = Signal(object)
    result = Signal(object)
    error = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn
        self._cancel = False
        self.cancelled = False

    # context API -------------------------------------------------------
    def report(self, i: int, n: int, msg: str = ""):
        if self._cancel:
            raise Cancelled()
        self.progress.emit(int(i), int(n), str(msg))

    def emit(self, obj):
        self.partial.emit(obj)

    @property
    def cancel_requested(self):
        return self._cancel

    def cancel(self):
        self._cancel = True

    # thread ------------------------------------------------------------
    def run(self):
        try:
            out = self.fn(self)
            self.result.emit(out)
        except Cancelled:
            self.cancelled = True
            self.result.emit(None)
        except Exception as e:  # pragma: no cover - surfaced to user
            tb = traceback.format_exc()
            print(tb)
            self.error.emit(f"{e}\n\n{tb.splitlines()[-1] if tb else ''}".strip())


_running: set = set()


def run_task(fn, on_result=None, on_error=None, on_progress=None, on_partial=None, parent=None) -> TaskThread:
    t = TaskThread(fn, parent)
    if on_result:
        t.result.connect(on_result)
    if on_error:
        t.error.connect(on_error)
    if on_progress:
        t.progress.connect(on_progress)
    if on_partial:
        t.partial.connect(on_partial)
    _running.add(t)
    t.finished.connect(lambda: _running.discard(t))
    t.start()
    return t
