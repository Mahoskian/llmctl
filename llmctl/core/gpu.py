"""What the GPU and a process are using, read from nvidia-smi and /proc."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .models import GpuInfo, GpuProcess


def _query(*args: str) -> list[list[str]] | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", *args, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return [[cell.strip() for cell in line.split(",")] for line in out.stdout.splitlines() if line]


def _int(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:  # nvidia-smi prints "[N/A]" for what it cannot see
        return None


def info() -> GpuInfo | None:
    """The first GPU's memory and who holds it, or None without an NVIDIA GPU."""
    rows = _query("--query-gpu=name,memory.used,memory.total")
    if not rows or len(rows[0]) < 3:
        return None
    name, used, total = rows[0][:3]
    if _int(used) is None or _int(total) is None:
        return None
    processes = []
    for row in _query("--query-compute-apps=pid,name,used_memory") or []:
        if len(row) >= 3 and _int(row[0]) is not None:
            processes.append(
                GpuProcess(pid=int(row[0]), name=Path(row[1]).name, vram_mib=_int(row[2]) or 0)
            )
    return GpuInfo(name=name, used_mib=int(used), total_mib=int(total), processes=processes)


def rss_mib(pid: int) -> int | None:
    """Resident memory of `pid` in MiB."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None
