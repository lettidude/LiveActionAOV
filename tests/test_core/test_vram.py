"""Free GPU memory with other programs counted: the driver's figure against
torch's. nvidia-smi and torch's card are faked, no GPU."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace
from typing import Any

import pytest

from live_action_aov.core import vram

MIB = 2**20
GIB = 2**30


def _smi(monkeypatch: pytest.MonkeyPatch, out: str | Exception, code: int = 0) -> list[list[str]]:
    """nvidia-smi answering `out` (or failing); returns the commands asked."""
    asked: list[list[str]] = []

    def run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        asked.append(list(cmd))
        if isinstance(out, Exception):
            raise out
        if code and kw.get("check"):
            raise subprocess.CalledProcessError(code, cmd)
        return subprocess.CompletedProcess(cmd, code, out, "")

    monkeypatch.setattr(vram.shutil, "which", lambda name: name)
    monkeypatch.setattr(vram.subprocess, "run", run)
    return asked


def _torch(
    monkeypatch: pytest.MonkeyPatch, free: int, total: int, uuids: tuple[str, ...] = ("aaaa",)
) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index=None: (free, total))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: SimpleNamespace(uuid=uuids[i])
    )


def test_memory_held_by_another_program_is_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    _torch(monkeypatch, 30 * GIB, 32 * GIB)
    _smi(monkeypatch, "GPU-aaaa, 20480, 32768\n")
    assert vram.card_memory() == (20 * GIB, 32 * GIB)
    assert vram.free_memory() == (20 * GIB, 32 * GIB)
    assert vram.query_available_gb() == 20.0


def test_a_card_nobody_else_uses_reads_as_in_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    free = 30 * GIB + 12345
    _torch(monkeypatch, free, 32 * GIB)
    _smi(monkeypatch, "GPU-aaaa, 31744, 32768\n")
    assert vram.free_memory() == (free, 32 * GIB)


@pytest.mark.parametrize(
    "answer",
    ["", "GPU-aaaa, [N/A], [N/A]\n", "garbage", OSError("gone"), subprocess.TimeoutExpired("x", 1)],
)
def test_an_unreadable_answer_falls_back_to_torch(
    monkeypatch: pytest.MonkeyPatch, answer: str | Exception
) -> None:
    _torch(monkeypatch, 30 * GIB, 32 * GIB)
    _smi(monkeypatch, answer)
    assert vram.card_memory() is None
    assert vram.free_memory() == (30 * GIB, 32 * GIB)


def test_a_failing_or_missing_nvidia_smi_falls_back_to_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _torch(monkeypatch, 30 * GIB, 32 * GIB)
    _smi(monkeypatch, "GPU-aaaa, 1, 2\n", code=9)
    assert vram.free_memory() == (30 * GIB, 32 * GIB)
    asked = _smi(monkeypatch, "GPU-aaaa, 1, 2\n")
    monkeypatch.setattr(vram.shutil, "which", lambda name: None)
    assert vram.free_memory() == (30 * GIB, 32 * GIB)
    assert asked == []


def test_without_a_cuda_card_nothing_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    asked = _smi(monkeypatch, "GPU-aaaa, 1, 2\n")
    assert vram.free_memory() is None
    assert vram.query_available_gb() == 1024.0  # the CPU sentinel, as before
    assert asked == []


def test_several_cards_are_matched_by_id_not_by_order(monkeypatch: pytest.MonkeyPatch) -> None:
    # torch's card 0 is the driver's second one.
    _torch(monkeypatch, 30 * GIB, 32 * GIB, uuids=("bbbb", "aaaa"))
    _smi(monkeypatch, "GPU-aaaa, 1024, 8192\nGPU-BBBB, 20480, 32768\n")
    assert vram.card_memory(0) == (20 * GIB, 32 * GIB)
    assert vram.card_memory(1) == (1024 * MIB, 8 * GIB)
    assert vram.card_memory() == vram.card_memory(0)


def test_a_card_the_driver_does_not_list_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    _torch(monkeypatch, 30 * GIB, 32 * GIB, uuids=("cccc",))
    _smi(monkeypatch, "GPU-aaaa, 1024, 8192\nGPU-bbbb, 20480, 32768\n")
    assert vram.card_memory(0) is None
    assert vram.free_memory(0) == (30 * GIB, 32 * GIB)


def test_one_card_is_read_without_touching_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_torch(index: int | None) -> str:
        raise AssertionError("torch asked for its card")

    monkeypatch.setattr(vram, "_torch_uuid", no_torch)
    _smi(monkeypatch, "GPU-aaaa, 20480, 32768\n")
    assert vram.card_memory(0) == (20 * GIB, 32 * GIB)


def test_what_other_programs_hold_leaves_our_own_out(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    _smi(monkeypatch, "GPU-aaaa, 20480, 32768\n")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    assert vram.other_programs_memory(0) == 12 * GIB
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda index=None: 5 * GIB)
    assert vram.other_programs_memory(0) == 7 * GIB
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda index=None: 15 * GIB)
    assert vram.other_programs_memory(0) == 0
    _smi(monkeypatch, "garbage")
    assert vram.other_programs_memory(0) is None


def test_commit_memory_is_read_on_windows_only(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes
    import sys

    if sys.platform == "win32":
        got = vram.commit_memory()
        assert got is not None and 0 < got[0] <= got[1]
    monkeypatch.delattr(ctypes, "windll", raising=False)
    assert vram.commit_memory() is None


def test_plan_uses_the_card_wide_figure(monkeypatch: pytest.MonkeyPatch) -> None:
    _torch(monkeypatch, 30 * GIB, 32 * GIB)
    _smi(monkeypatch, "GPU-aaaa, 20480, 32768\n")
    assert vram.plan({"a": 18.0}).fits is True
    assert vram.plan({"a": 25.0}).fits is False
