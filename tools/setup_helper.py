"""Small checks used by setup.bat (run with the .venv Python).

    python tools/setup_helper.py torch-ok <flavor>   exit 0 when the installed torch is the wanted build
                                                     (cpu, cu126, cu130, xpu, rocm-...)
    python tools/setup_helper.py verify <report>     import everything, test the GPU, write a short report
    python tools/setup_helper.py freeze <file>       pinned package list for the software build environment
"""
from __future__ import annotations

import platform
import sys
from pathlib import Path


def torch_ok(flavor: str) -> int:
    try:
        import torch
        import torchvision  # noqa: F401
    except Exception:
        return 1
    v = torch.__version__
    local = v.split("+", 1)[1] if "+" in v else ""
    if flavor == "cpu":
        return 0 if local in ("", "cpu") and not torch.version.cuda else 1
    if flavor.startswith("rocm"):
        return 0 if getattr(torch.version, "hip", None) else 1
    return 0 if local == flavor else 1


SKIP_PREFIXES = ("torch", "torchvision", "torchaudio", "clip", "pip", "setuptools", "wheel", "triton",
                 "pytorch-triton", "intel-", "intel_", "onemkl", "dpcpp", "mkl", "tbb", "tcmlib", "umf", "impi",
                 "oneccl", "rocm", "nvidia-", "cuda-")


def freeze(out: str) -> int:
    """Exact versions of the packages in this environment, without PyTorch and GPU runtime packages
    (the build environment gets those from the PyTorch / AMD index of its own GPU flavour)."""
    from importlib.metadata import distributions

    seen, lines = set(), []
    for d in distributions():
        name = (d.metadata["Name"] or "").strip()
        key = name.lower().replace("_", "-")
        if not name or key in seen:
            continue
        seen.add(key)
        if key == "nvidia-ml-py" or not key.startswith(SKIP_PREFIXES):
            lines.append(f"{name}=={d.version}")
    Path(out).write_text("\n".join(sorted(lines, key=str.lower)) + "\n", encoding="utf-8")
    print(f"{len(lines)} packages -> {out}")
    return 0


def verify(report: str) -> int:
    lines = [f"Python {platform.python_version()} ({sys.executable})"]
    ok = True
    try:
        import torch

        lines.append(f"PyTorch {torch.__version__}")
        backend = None
        if torch.cuda.is_available():
            backend = ("AMD ROCm" if getattr(torch.version, "hip", None) else "NVIDIA CUDA",
                       torch.cuda.get_device_name(0), "cuda")
        elif getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
            backend = ("Intel XPU", torch.xpu.get_device_name(0), "xpu")
        if backend:
            x = torch.ones((1, 3, 16, 16), device=backend[2])
            k = torch.ones((4, 3, 3, 3), device=backend[2])
            float(torch.nn.functional.conv2d(x, k).sum())
            lines.append(f"GPU: {backend[1]} via {backend[0]} - working")
        else:
            lines.append("GPU: none usable - the app will run on the CPU")
    except Exception as e:
        ok = False
        lines.append(f"PyTorch problem: {e}")
    for mod in ("ultralytics", "PySide6", "cv2", "clip", "lap", "openpyxl", "qtawesome", "pyqtgraph"):
        try:
            m = __import__(mod)
            lines.append(f"{mod} {getattr(m, '__version__', 'ok')}")
        except Exception as e:
            ok = False
            lines.append(f"MISSING {mod}: {e}")
    text = "\n".join(lines)
    print("\n".join("       " + ln for ln in lines))
    try:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(text + ("\nRESULT: OK\n" if ok else "\nRESULT: PROBLEM\n"), encoding="utf-8")
    except Exception:
        pass
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "torch-ok":
        sys.exit(torch_ok(sys.argv[2]))
    if len(sys.argv) >= 3 and sys.argv[1] == "verify":
        sys.exit(verify(sys.argv[2]))
    if len(sys.argv) >= 3 and sys.argv[1] == "freeze":
        sys.exit(freeze(sys.argv[2]))
    print(__doc__)
    sys.exit(2)
