"""What the GPU and a process are using, read from nvidia-smi and /proc."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

from .models import GpuCard, GpuInfo, GpuProcess


def _query(*args: str) -> list[list[str]] | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", *args, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            errors="replace",  # an odd byte in a process name is no reason to fail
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
    """Every NVIDIA card's memory and who holds it, or None without one.

    None too when nvidia-smi fails or cannot read a card's memory: a total that left a
    card out would look like the whole machine, and cards without their processes would
    say that nothing else holds VRAM.
    """
    cards = []
    # nvidia-smi lists the cards in the order of their index.
    for index, row in enumerate(_query("--query-gpu=name,memory.used,memory.total") or []):
        if len(row) < 3 or _int(row[1]) is None or _int(row[2]) is None:
            return None
        cards.append(GpuCard(index=index, name=row[0], used_mib=int(row[1]), total_mib=int(row[2])))
    if not cards:
        return None
    if (rows := _query("--query-compute-apps=pid,name,used_memory")) is None:
        return None
    # A process on several cards has a row on each: one entry for it, with their sum.
    processes: dict[int, GpuProcess] = {}
    for row in rows:
        if len(row) < 3 or (pid := _int(row[0])) is None:
            continue
        vram = _int(row[2]) or 0
        if pid in processes:
            processes[pid].vram_mib += vram
        else:
            processes[pid] = GpuProcess(pid=pid, name=Path(row[1]).name, vram_mib=vram)
    return GpuInfo(cards=cards, processes=list(processes.values()))


def rss_mib(pid: int) -> int | None:
    """Resident memory of `pid` in MiB."""
    kib = _rss_kib(pid)
    return None if kib is None else kib // 1024


def total_rss_mib(pids: Iterable[int]) -> int | None:
    """Resident memory of all of `pids` in MiB, or None if none of them has any."""
    sizes = [kib for pid in pids if (kib := _rss_kib(pid)) is not None]
    return sum(sizes) // 1024 if sizes else None


def _rss_kib(pid: int) -> int | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def family(pid: int) -> set[int]:
    """`pid`, the processes it started, the ones they started, and so on."""
    children: dict[int, list[int]] = {}
    try:
        listed = [int(entry.name) for entry in Path("/proc").iterdir() if entry.name.isdigit()]
    except OSError:
        listed = []
    for child in listed:
        if (parent := _parent(child)) is not None:
            children.setdefault(parent, []).append(child)
    found, todo = {pid}, [pid]
    while todo:
        for child in children.get(todo.pop(), []):
            if child not in found:
                found.add(child)
                todo.append(child)
    return found


def _parent(pid: int) -> int | None:
    try:
        # The name in parentheses may hold spaces and parentheses itself: the fields follow
        # its last ")", the parent's pid second among them.
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        return None
