"""Find the graphics card(s) of this PC and pick the matching PyTorch build.

    python tools/detect_gpu.py            human-readable report
    python tools/detect_gpu.py --batch    one line for setup.bat:  FLAVOR|INDEX_URL|MAX_PYTHON|DESCRIPTION|WARNING

Uses only the standard library, so it runs with any Python 3.10+ before anything is installed.

    NVIDIA GeForce / RTX / Quadro      -> CUDA build  (cu130 for RTX 50 or driver 580+, otherwise cu126)
    Intel Arc (A/B series, Core Ultra) -> XPU build
    AMD Radeon RX 7000 / 9000, Radeon 780M/890M/8060S (Ryzen AI) -> ROCm build for Windows (Python <= 3.13)
    anything else                      -> CPU build
"""
from __future__ import annotations

import re
import subprocess
import sys

PYTORCH = "https://download.pytorch.org/whl/"
AMD = "https://repo.amd.com/rocm/whl/"
NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0


def _run(cmd: list[str], timeout: float = 20) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW)
        return r.stdout if r.returncode == 0 else ""
    except Exception:
        return ""


def video_controllers() -> list[str]:
    """Names of all display adapters (Windows: WMI; elsewhere: lspci)."""
    if sys.platform.startswith("win"):
        out = _run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }"])
        return [ln.strip() for ln in out.splitlines() if ln.strip()]
    out = _run(["lspci"])
    return [ln.split(": ", 1)[-1] for ln in out.splitlines() if re.search(r"VGA|3D|Display", ln)]


def nvidia_gpus() -> list[dict]:
    out = _run(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"])
    gpus = []
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 3:
            gpus.append({"name": parts[0], "cc": parts[1], "driver": parts[2]})
    if not gpus:  # older nvidia-smi without compute_cap
        out = _run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
        for ln in out.splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 2:
                gpus.append({"name": parts[0], "cc": "", "driver": parts[1]})
    return gpus


def _num(v: str) -> float:
    try:
        return float(re.findall(r"\d+(?:\.\d+)?", v)[0])
    except Exception:
        return 0.0


def _cc_from_name(name: str) -> float:
    n = name.upper()
    if re.search(r"RTX\s*50\d\d|RTX PRO \d+ BLACKWELL|B\d{3,4}\b", n):
        return 12.0
    if re.search(r"GTX\s*(9\d\d|10\d\d)|TITAN X|QUADRO [MP]\d", n):
        return 6.1
    return 8.6


def choose() -> dict:
    names = video_controllers()
    nv = nvidia_gpus()
    if nv or any("NVIDIA" in n.upper() for n in names):
        g = nv[0] if nv else {"name": next(n for n in names if "NVIDIA" in n.upper()), "cc": "", "driver": ""}
        cc = _num(g["cc"]) if g["cc"] else _cc_from_name(g["name"])
        drv = _num(g["driver"])
        warn = ""
        if cc >= 10.0:            # Blackwell (RTX 50) needs CUDA 12.8+ -> cu130
            flavor = "cu130"
            if drv and drv < 580:
                warn = f"NVIDIA driver {g['driver']} is too old for this card's CUDA build - install driver 580 or newer."
        elif cc and cc < 7.5:     # Maxwell / Pascal / Volta: only cu126
            flavor = "cu126"
        elif drv >= 580:
            flavor = "cu130"
        else:
            flavor = "cu126"
            if drv and drv < 528:
                warn = f"NVIDIA driver {g['driver']} is old - install driver 528 or newer for GPU support."
        desc = f"{g['name']} (compute {cc:g}, driver {g['driver'] or '?'}) -> PyTorch CUDA {flavor[2:4]}.{flavor[4:]}"
        return {"flavor": flavor, "url": PYTORCH + flavor, "pymax": "3.14", "desc": desc, "warn": warn, "all": names}

    amd = [n for n in names if re.search(r"\bAMD\b|RADEON", n.upper())]
    for n in amd:
        u = n.upper()
        target = None
        if re.search(r"RX\s*9\d{3}|AI PRO R9\d{3}", u):
            target = "gfx120X-all"
        elif re.search(r"RX\s*7\d{3}|PRO W7\d{3}|PRO V7\d{2}|RADEON\(TM\)\s*7[4-8]0M|RADEON\s*7[4-8]0M", u):
            target = "gfx110X-all"
        elif re.search(r"8060S|8050S|8040S", u):
            target = "gfx1151"
        elif re.search(r"8[6-9]0M", u):
            target = "gfx1150"
        if target:
            return {"flavor": "rocm-" + target, "url": AMD + target + "/", "pymax": "3.13",
                    "desc": f"{n} -> PyTorch ROCm for Windows ({target})",
                    "warn": "AMD GPU support needs Python 3.10-3.13 and a recent AMD Adrenalin driver.", "all": names}

    for n in names:
        if "INTEL" in n.upper() and "ARC" in n.upper():
            return {"flavor": "xpu", "url": PYTORCH + "xpu", "pymax": "3.14",
                    "desc": f"{n} -> PyTorch XPU (Intel GPU)", "warn": "", "all": names}

    gpu_txt = ", ".join(names) or "no graphics card found"
    warn = ""
    if amd:
        warn = (f"{amd[0]} is not supported by PyTorch on Windows (only Radeon RX 7000/9000 and Ryzen AI "
                "graphics are) - using the CPU.")
    elif any("INTEL" in n.upper() for n in names):
        warn = ""  # Intel UHD / Iris Xe: no PyTorch GPU support, CPU is expected
    return {"flavor": "cpu", "url": PYTORCH + "cpu", "pymax": "3.14",
            "desc": f"{gpu_txt} -> PyTorch CPU", "warn": warn, "all": names}


def main() -> int:
    c = choose()
    if "--batch" in sys.argv:
        print("|".join([c["flavor"], c["url"], c["pymax"], c["desc"].replace("|", "/"), c["warn"].replace("|", "/")]))
        return 0
    print("Graphics cards :", ", ".join(c["all"]) or "none found")
    print("Chosen build   :", c["flavor"])
    print("Details        :", c["desc"])
    print("Package source :", c["url"])
    print("Python allowed : 3.10 -", c["pymax"])
    if c["warn"]:
        print("NOTE           :", c["warn"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
