"""SAM 3.1 out of GPU memory: the no-spill hold (on by default with the
"auto" detector) and the plain fallback reason. Stubbed worker, no model,
no GPU."""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
import pytest

from live_action_aov.passes.matte import sam31_bridge
from live_action_aov.passes.matte.sam3 import SAM3MattePass, sam31_failure, sam31_no_spill


class _StopError(Exception):
    pass


def _cmd_of(monkeypatch: pytest.MonkeyPatch, **kw: Any) -> list[str]:
    seen: dict[str, Any] = {}

    def fake_run(cmd, **_):  # type: ignore[no-untyped-def]
        seen["cmd"] = list(cmd)
        raise _StopError

    monkeypatch.setattr(sam31_bridge.subprocess, "run", fake_run)
    frames = np.full((2, 20, 30, 3), 0.5, np.float32)
    with pytest.raises(_StopError):
        sam31_bridge.run_sam31(frames, ["person"], 0, "py312", **kw)
    return seen["cmd"]


def _load_worker() -> Any:
    spec = importlib.util.spec_from_file_location("laov_sam31_worker", sam31_bridge.WORKER)
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    return worker


def test_no_spill_reaches_the_worker_only_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "--no-spill" not in _cmd_of(monkeypatch)
    assert "--no-spill" in _cmd_of(monkeypatch, no_spill=True)


def test_no_spill_is_on_by_default_with_the_auto_detector() -> None:
    assert SAM3MattePass.DEFAULT_PARAMS["sam31_no_spill"] == "auto"
    assert sam31_no_spill({}) is True
    assert sam31_no_spill({"detector": "auto"}) is True
    # SAM 3.1 asked for by name has no SAM 3 to fall back to: no hold.
    assert sam31_no_spill({"detector": "sam3.1"}) is False
    # The old behaviour stays one setting away, and an explicit yes wins.
    assert sam31_no_spill({"sam31_no_spill": False}) is False
    assert sam31_no_spill({"sam31_no_spill": "false"}) is False
    assert sam31_no_spill({"sam31_no_spill": True, "detector": "sam3.1"}) is True
    assert sam31_no_spill({"sam31_no_spill": "on", "detector": "sam3.1"}) is True


def test_the_pass_passes_its_no_spill_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    got: list[bool] = []

    def fake_run(frames, concepts, seed, python, **kw):  # type: ignore[no-untyped-def]
        got.append(kw["no_spill"])
        return []

    monkeypatch.setattr(sam31_bridge, "run_sam31", fake_run)
    monkeypatch.setattr(sam31_bridge, "find_python", lambda p: "py312")
    frames = np.full((30, 40, 50, 3), 0.5, np.float32)
    for params in ({}, {"sam31_no_spill": False}, {"detector": "sam3.1"}):
        p = SAM3MattePass({"concepts": ["person"], **params})
        p._instances, p._priority = [], {}
        p._add_sam31(frames, ["person"], 15, 1)
    assert got == [True, False, False]


def test_the_driver_free_memory_is_handed_to_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    from live_action_aov.core import vram

    asked: list[int] = []

    def card(index: int = 0) -> tuple[int, int]:
        asked.append(index)
        return 20 * 2**30, 32 * 2**30

    monkeypatch.setattr(vram, "card_memory", card)
    for run in (_cmd_of, _small_cmd_of):
        cmd = run(monkeypatch, no_spill=True)
        assert cmd[cmd.index("--card-free") + 1] == str(20 * 2**30)
        assert "--card-free" not in run(monkeypatch)  # no hold: nothing asked
    assert asked == [0, 0]
    _cmd_of(monkeypatch, no_spill=True, device="cuda:1")
    assert asked[-1] == 1  # the run's own card
    monkeypatch.setattr(vram, "card_memory", lambda index=0: None)
    cmd = _cmd_of(monkeypatch, no_spill=True)
    assert "--no-spill" in cmd and "--card-free" not in cmd


def _hold(**kw: Any) -> tuple[float, str]:
    """The worker's hold on a card where torch reads 20 of 32 GB free."""
    calls: list[float] = []

    class _Cuda:
        @staticmethod
        def mem_get_info() -> tuple[int, int]:
            return 20_000_000_000, 32_000_000_000

        @staticmethod
        def set_per_process_memory_fraction(frac: float) -> None:
            calls.append(frac)

    class _Torch:
        cuda = _Cuda

    line = _load_worker()._hold_to_free_memory(_Torch, **kw)
    assert len(calls) == 1
    return calls[0], line


def test_the_worker_holds_torch_to_the_free_memory() -> None:
    frac, line = _hold()
    assert abs(frac - 19.5 / 32) < 1e-9
    assert "19.5 GB of 32.0 GB" in line


def test_the_worker_counts_other_programs() -> None:
    frac, line = _hold(card_free=12_000_000_000)
    assert abs(frac - 11.5 / 32) < 1e-9
    assert "11.5 GB of 32.0 GB" in line and "other programs" in line


def test_the_hold_is_unchanged_when_nobody_else_uses_the_card() -> None:
    assert _hold(card_free=31_000_000_000) == _hold() == _hold(card_free=0)


def test_out_of_memory_reads_as_a_sentence() -> None:
    oom = (
        "SAM 3.1 worker failed (exit 1): ... torch.OutOfMemoryError: CUDA out of memory. "
        "Tried to allocate 2.00 GiB ... reserved by PyTorch but unallocated. If reserved"
    )
    reason, why = sam31_failure(oom)
    assert reason == "SAM 3.1 ran out of GPU memory on this shot"
    assert "SAM 3 made the mattes instead" in why and "PyTorch" not in why
    other = "SAM 3.1 worker failed (exit 2): no JPEG frames"
    assert sam31_failure(other) == ("SAM 3.1 failed on this shot", other)


def _small_cmd_of(monkeypatch: pytest.MonkeyPatch, **kw: Any) -> list[str]:
    seen: dict[str, Any] = {}

    def fake_run(cmd, **_):  # type: ignore[no-untyped-def]
        seen["cmd"] = list(cmd)
        raise _StopError

    monkeypatch.setattr(sam31_bridge.subprocess, "run", fake_run)
    frames = np.full((2, 20, 30, 3), 0.5, np.float32)
    with pytest.raises(_StopError):
        sam31_bridge.run_sam31_small(frames, ["person"], [0], "py312", **kw)
    return seen["cmd"]


def test_the_small_objects_path_holds_too(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "--no-spill" not in _small_cmd_of(monkeypatch)
    assert "--no-spill" in _small_cmd_of(monkeypatch, no_spill=True)
    got: list[bool] = []

    def fake_small(frames, concepts, seeds, python, **kw):  # type: ignore[no-untyped-def]
        got.append(kw["no_spill"])
        return []

    monkeypatch.setattr(sam31_bridge, "run_sam31_small", fake_small)
    monkeypatch.setattr(sam31_bridge, "find_python", lambda p: "py312")
    frames = np.full((30, 40, 50, 3), 0.5, np.float32)
    for params in ({}, {"sam31_no_spill": False}):
        p = SAM3MattePass({"concepts": ["person"], **params})
        p._instances, p._priority = [], {}
        p._add_sam31_small(frames, ["person"], 15, 1)
    assert got == [True, False]


def test_masks_are_made_a_few_frames_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    cmd = _small_cmd_of(monkeypatch, post_batch=2)
    assert cmd[cmd.index("--post-batch") + 1] == "2"
    assert "--post-batch" not in _small_cmd_of(monkeypatch, post_batch=0)  # the model's own
    got: list[int] = []

    def fake_small(frames, concepts, seeds, python, **kw):  # type: ignore[no-untyped-def]
        got.append(kw["post_batch"])
        return []

    monkeypatch.setattr(sam31_bridge, "run_sam31_small", fake_small)
    monkeypatch.setattr(sam31_bridge, "find_python", lambda p: "py312")
    frames = np.full((30, 40, 50, 3), 0.5, np.float32)
    for params in ({}, {"sam31_post_batch": 0}):
        p = SAM3MattePass({"concepts": ["person"], **params})
        p._instances, p._priority = [], {}
        p._add_sam31_small(frames, ["person"], 15, 1)
    assert got == [2, 0]
