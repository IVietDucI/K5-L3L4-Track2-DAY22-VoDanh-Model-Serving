"""Shared bits for the four starter steps: paths, metadata stamped into every result file, JSON I/O."""
from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
SUBMISSION = ROOT / "submission"
MODELS = Path(os.environ.get("N22_MODELS", ROOT / "models"))


class _MemoryStatusEx(ctypes.Structure):
    """Win32 MEMORYSTATUSEX buffer for GlobalMemoryStatusEx."""

    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def machine() -> dict:
    """Enough to tell two laptops apart in a results table; nothing personal."""
    info = {"os": f"{platform.system()} {platform.release()}", "arch": platform.machine(), "python": platform.python_version()}
    try:
        if platform.system() == "Darwin":
            info["chip"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
            info["ram_gb"] = round(int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30)
        elif platform.system() == "Linux":
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    info["chip"] = line.split(":", 1)[1].strip()
                    break
            for line in open("/proc/meminfo"):
                if line.startswith("MemTotal"):
                    info["ram_gb"] = round(int(line.split()[1]) / 2**20)
                    break
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
            if gpu.returncode == 0 and gpu.stdout.strip():
                info["gpu"] = gpu.stdout.strip().splitlines()[0]
        elif platform.system() == "Windows":
            info["chip"] = platform.processor()
            mem = _MemoryStatusEx()
            mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                info["ram_gb"] = round(mem.ullTotalPhys / 2**30)
            try:
                gpu = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
                )
                if gpu.returncode == 0 and gpu.stdout.strip():
                    info["gpu"] = gpu.stdout.strip().splitlines()[0]
            except Exception:  # noqa: BLE001 - optional GPU query
                pass
        else:
            info["chip"] = platform.processor()
    except Exception:  # noqa: BLE001 - metadata is best effort
        pass
    return info


def _redact_paths(text: str) -> str:
    """Replace absolute ROOT and home directory strings in JSON output."""
    flags = re.IGNORECASE if os.name == "nt" else 0
    root_prefixes = [json.dumps(ROOT.as_posix())[1:-1] + "/"]
    root_bares = [json.dumps(ROOT.as_posix())[1:-1]]
    home_variants = [json.dumps(Path.home().as_posix())[1:-1]]
    if os.name == "nt":
        root_prefixes.insert(0, json.dumps(str(ROOT))[1:-1] + "\\\\")
        root_bares.insert(0, json.dumps(str(ROOT))[1:-1])
        home_variants.insert(0, json.dumps(str(Path.home()))[1:-1])
    for prefix in root_prefixes:
        text = re.sub(re.escape(prefix), "", text, flags=flags)
    for bare in root_bares:
        text = re.sub(re.escape(bare), ".", text, flags=flags)
    for home in home_variants:
        text = re.sub(re.escape(home), "~", text, flags=flags)
    return text


def stamp(engine: str, **extra) -> dict:
    return {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "engine": engine, "machine": machine(), **extra}


def save(name: str, data: dict) -> Path:
    RESULTS.mkdir(exist_ok=True)
    p = RESULTS / name
    text = _redact_paths(json.dumps(data, ensure_ascii=False, indent=1))
    p.write_text(text, encoding="utf-8")
    print(f"→ {p.relative_to(ROOT)}")
    return p


def find_model(arg: str | None, pattern: str) -> str:
    """--model path, or the first file in models/ matching the pattern (e.g. '*Q4_K_M*.gguf')."""
    if arg:
        if not Path(arg).exists():
            raise SystemExit(f"Không thấy file model: {arg}")
        return arg
    hits = sorted(MODELS.glob(pattern))
    if not hits:
        raise SystemExit(f"Không thấy model khớp {pattern} trong {MODELS}. Tải theo README (mục 0) hoặc truyền --model <file.gguf>.")
    return str(hits[0])


def table(rows: list[list], header: list[str]) -> str:
    cols = [header] + [[("–" if c is None else str(c)) for c in r] for r in rows]
    w = [max(len(r[i]) for r in cols) for i in range(len(header))]
    line = lambda r: "  ".join(c.rjust(w[i]) if i else c.ljust(w[i]) for i, c in enumerate(r))  # noqa: E731
    return "\n".join([line(header), "  ".join("-" * x for x in w)] + [line(r) for r in cols[1:]])
