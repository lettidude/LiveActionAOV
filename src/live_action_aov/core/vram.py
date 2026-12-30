# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""VRAM estimation + planning.

v1 is a thin shim: `query_available_gb()` returns the card's free VRAM when
there is one, else a large sentinel so tests and CPU-only smoke runs work
unchanged. Per-pass estimates come from each pass's `vram_estimate_gb_fn`.

`free_memory()` is the one place that says how much of the card is free. On
Windows torch does not count what other programs hold, so the driver
(nvidia-smi) is asked too and the lower figure wins; without nvidia-smi it
is torch's figure alone.

The scheduler pre-flight checks estimated vs available VRAM (Phase 6 wires
this into an auto-downscale path). Phase 0 just defines the shapes.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Any


@dataclass
class VramPlan:
    """Result of pre-flight VRAM planning for a job.

    `fits` is the decision; `per_pass_gb` is the breakdown for logging.
    """

    available_gb: float
    per_pass_gb: dict[str, float]
    fits: bool
    suggestion: str = ""


def _torch_uuid(index: int | None) -> str:
    """The driver's id of torch's card `index` (None = the current card),
    without its "GPU-" prefix."""
    import torch

    card = torch.cuda.current_device() if index is None else index
    return str(torch.cuda.get_device_properties(card).uuid).lower().removeprefix("gpu-")


def card_memory(index: int | None = None) -> tuple[int, int] | None:
    """(free, total) bytes of torch's card `index` (None = the current one)
    as the driver sees it, every program counted; None when it can't be read.

    Asks nvidia-smi. With one card torch is not touched at all; with several,
    the card is matched by its id, because torch and nvidia-smi may number
    them differently."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        out = subprocess.run(
            [exe, "--query-gpu=uuid,memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
            creationflags=flags,
        ).stdout
        rows = [[v.strip() for v in line.split(",")] for line in out.splitlines() if line.strip()]
        if len(rows) > 1:
            want = _torch_uuid(index)
            rows = [r for r in rows if r[0].lower().removeprefix("gpu-") == want]
        _uuid, free, total = rows[0]
        return int(free) * 2**20, int(total) * 2**20
    except Exception:  # no driver, an unknown card, "[N/A]": the caller has torch's figure
        return None


def torch_memory(index: int | None = None) -> tuple[int, int] | None:
    """(free, total) bytes as torch sees them, or None without a CUDA card.
    On Windows other programs are not in it."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        cuda: Any = torch.cuda
        free, total = cuda.mem_get_info() if index is None else cuda.mem_get_info(index)
        return int(free), int(total)
    except Exception:
        return None


def free_memory(index: int | None = None) -> tuple[int, int] | None:
    """(free, total) bytes of torch's card `index`, other programs counted:
    the lower of the driver's and torch's free figures, so a card nobody
    else uses reads as it does in torch. None without a CUDA card."""
    seen = torch_memory(index)
    if seen is None:
        return None
    card = card_memory(index)
    return seen if card is None else (min(card[0], seen[0]), seen[1])


def _own_reserved(index: int | None) -> int:
    """Bytes this process's torch holds on the card. Never initialises CUDA."""
    torch: Any = sys.modules.get("torch")
    try:
        if torch is None or not torch.cuda.is_initialized():
            return 0
        return int(torch.cuda.memory_reserved(index))
    except Exception:
        return 0


def other_programs_memory(index: int | None = None) -> int | None:
    """Bytes other programs (the desktop included) hold on torch's card
    `index`, or None when the driver can't be read."""
    card = card_memory(index)
    return None if card is None else max(0, card[1] - card[0] - _own_reserved(index))


def commit_memory() -> tuple[int, int] | None:
    """(free, limit) bytes of what Windows can still promise to programs: RAM
    plus page file. A program using the card needs room here as well, so a
    run can be refused memory with the card and the RAM half empty. None on
    other systems, or when it can't be read."""
    import ctypes

    windll: Any = getattr(ctypes, "windll", None)
    if windll is None:  # not Windows
        return None
    try:

        class _Status(ctypes.Structure):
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

        st = _Status()
        st.dwLength = ctypes.sizeof(_Status)
        if not windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
        return int(st.ullAvailPageFile), int(st.ullTotalPageFile)
    except Exception:
        return None


def query_available_gb() -> float:
    """Return available CUDA VRAM in GB, other programs counted.

    Returns a very large sentinel (1024 GB) when CUDA isn't available, so
    CPU-only tests and smoke runs don't trip the planner.
    """
    got = free_memory()
    return 1024.0 if got is None else got[0] / (1024**3)


def plan(
    per_pass_gb: dict[str, float],
    available_gb: float | None = None,
    headroom_gb: float = 1.0,
) -> VramPlan:
    """Return a VramPlan for running the given passes concurrently (worst case).

    v1 sums all pass estimates; v2+ can refine for passes that don't coexist
    (e.g. flow runs before depth, they don't both hold VRAM at once).
    """
    avail = query_available_gb() if available_gb is None else available_gb
    required = sum(per_pass_gb.values())
    fits = (required + headroom_gb) <= avail
    suggestion = (
        ""
        if fits
        else (
            f"Estimated {required:.1f} GB needed + {headroom_gb:.1f} GB headroom, "
            f"only {avail:.1f} GB available. Downscale via resize.target or split passes."
        )
    )
    return VramPlan(
        available_gb=avail,
        per_pass_gb=dict(per_pass_gb),
        fits=fits,
        suggestion=suggestion,
    )


__all__ = [
    "VramPlan",
    "card_memory",
    "commit_memory",
    "free_memory",
    "other_programs_memory",
    "plan",
    "query_available_gb",
    "torch_memory",
]
