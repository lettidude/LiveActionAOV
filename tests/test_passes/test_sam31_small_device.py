"""The SAM 3.1 small-objects path holds its worker to the run's card
(LAOV_DEVICE cuda:1 -> CUDA_VISIBLE_DEVICES=1), like `run_sam31`.
Stubbed worker, no model, no GPU."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from live_action_aov.passes.matte import sam31_bridge
from live_action_aov.passes.matte.sam3 import SAM3MattePass

FRAMES = np.full((2, 40, 50, 3), 0.5, np.float32)


class _StopError(Exception):
    pass


def _worker_env(monkeypatch: pytest.MonkeyPatch, **kw: Any) -> tuple[list[str], dict[str, str]]:
    seen: dict[str, Any] = {}

    def fake_run(cmd, **k):  # type: ignore[no-untyped-def]
        seen["cmd"], seen["env"] = list(cmd), k.get("env") or {}
        raise _StopError

    monkeypatch.setattr(sam31_bridge.subprocess, "run", fake_run)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(_StopError):
        sam31_bridge.run_sam31_small(FRAMES, ["person"], [0], "py312", **kw)
    return seen["cmd"], seen["env"]


def test_small_path_worker_runs_on_the_forced_card(monkeypatch: pytest.MonkeyPatch) -> None:
    cmd, env = _worker_env(monkeypatch, device="cuda:1")
    assert env.get("CUDA_VISIBLE_DEVICES") == "1"
    assert cmd[cmd.index("--device") + 1] == "cuda"


def test_small_path_without_a_device_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    cmd, env = _worker_env(monkeypatch)
    assert "CUDA_VISIBLE_DEVICES" not in env and "--device" not in cmd


def test_small_path_refuses_a_non_nvidia_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sam31_bridge.subprocess, "run", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="NVIDIA"):
        sam31_bridge.run_sam31_small(FRAMES, ["person"], [0], "py312", device="cpu")


def test_the_pass_sends_the_forced_device(monkeypatch: pytest.MonkeyPatch) -> None:
    got: list[str] = []

    def fake_small(frames, concepts, seeds, python, **kw):  # type: ignore[no-untyped-def]
        got.append(kw["device"])
        return []

    monkeypatch.setattr(sam31_bridge, "run_sam31_small", fake_small)
    monkeypatch.setattr(sam31_bridge, "find_python", lambda p: "py312")
    monkeypatch.setenv("LAOV_DEVICE", "cuda:1")
    p = SAM3MattePass({"concepts": ["person"]})
    p._instances, p._priority = [], {}
    p._add_sam31_small(np.full((30, 40, 50, 3), 0.5, np.float32), ["person"], 15, 1)
    assert got == ["cuda:1"]
