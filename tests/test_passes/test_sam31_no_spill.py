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


def _card(monkeypatch: pytest.MonkeyPatch, free_gb: int | None) -> list[int]:
    """The driver reads `free_gb` of 32 GB free (None = unreadable); returns
    the cards asked for."""
    from live_action_aov.core import vram

    asked: list[int] = []

    def card(index: int = 0) -> tuple[int, int] | None:
        asked.append(index)
        return None if free_gb is None else (free_gb * 2**30, 32 * 2**30)

    monkeypatch.setattr(vram, "card_memory", card)
    monkeypatch.setattr(vram, "_own_reserved", lambda index: 0)
    return asked


def test_other_programs_are_a_warning_not_a_limit(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _card(monkeypatch, 20)
    for run in (_cmd_of, _small_cmd_of):
        caplog.clear()
        cmd = run(monkeypatch, no_spill=True)
        assert "--no-spill" in cmd and "--card-free" not in cmd  # torch's own limit
        assert "other programs hold 12.0 GB" in caplog.text
        assert [r.levelname for r in caplog.records if "other programs" in r.message] == ["WARNING"]


def test_no_warning_on_a_free_card_an_unreadable_one_or_without_the_hold(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for free in (30, None):
        _card(monkeypatch, free)
        assert "--no-spill" in _cmd_of(monkeypatch, no_spill=True)
    asked = _card(monkeypatch, 5)
    _cmd_of(monkeypatch)
    assert asked == []
    assert "other programs" not in caplog.text


def test_strict_hands_the_driver_free_memory_to_the_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _card(monkeypatch, 20)
    for run in (_cmd_of, _small_cmd_of):
        cmd = run(monkeypatch, no_spill=True, strict_memory=True)
        assert cmd[cmd.index("--card-free") + 1] == str(20 * 2**30)
        assert "--card-free" not in run(monkeypatch, strict_memory=True)  # no hold, no limit
    assert set(asked) == {0}
    asked.clear()
    _cmd_of(monkeypatch, no_spill=True, strict_memory=True, device="cuda:1")
    assert set(asked) == {1}  # the run's own card
    _card(monkeypatch, None)
    cmd = _cmd_of(monkeypatch, no_spill=True, strict_memory=True)
    assert "--no-spill" in cmd and "--card-free" not in cmd


def test_strict_is_opt_in_and_reaches_both_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    assert SAM3MattePass.DEFAULT_PARAMS["sam31_strict_memory"] is False
    got: list[bool] = []

    def fake(*a: Any, **kw: Any) -> list[Any]:
        got.append(kw["strict_memory"])
        return []

    monkeypatch.setattr(sam31_bridge, "run_sam31", fake)
    monkeypatch.setattr(sam31_bridge, "run_sam31_small", fake)
    monkeypatch.setattr(sam31_bridge, "find_python", lambda p: "py312")
    frames = np.full((30, 40, 50, 3), 0.5, np.float32)
    for value in (None, True, "true", "false"):
        extra = {} if value is None else {"sam31_strict_memory": value}
        p = SAM3MattePass({"concepts": ["person"], **extra})
        p._instances, p._priority = [], {}
        p._add_sam31(frames, ["person"], 15, 1)
        p._add_sam31_small(frames, ["person"], 15, 1)
    assert got == [False, False, True, True, True, True, False, False]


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


# --- the system's memory, and the worker's real error ---------------------------

_DRIVER_OOM = """Traceback (most recent call last):
  File "sam3_multiplex_tracking.py", line 1124, in _postprocess_output_batched
    "out_binary_masks": torch.zeros(
torch.AcceleratorError: CUDA error: out of memory
Search for `cudaErrorMemoryAllocation' in the docs.

"""
_BARS = "".join(
    f"frame loading (image folder) [rank=0]:  {k}%|####6     | {k}/150 [00:16<00:05, 15.72it/s]\r"
    for k in range(40, 100)
)


def _failing_worker(monkeypatch: pytest.MonkeyPatch, stderr: str) -> str:
    import subprocess

    monkeypatch.setattr(
        sam31_bridge.subprocess,
        "run",
        lambda cmd, **_: subprocess.CompletedProcess(cmd, 1, "", stderr),
    )
    with pytest.raises(RuntimeError) as e:
        sam31_bridge.run_sam31(np.full((2, 20, 30, 3), 0.5, np.float32), ["person"], 0, "py312")
    return str(e.value)


def test_the_real_error_comes_first_and_progress_bars_go(monkeypatch: pytest.MonkeyPatch) -> None:
    message = _failing_worker(monkeypatch, _DRIVER_OOM + _BARS)
    assert message.startswith(
        "SAM 3.1 worker failed (exit 1): torch.AcceleratorError: CUDA error: out of memory"
    )
    assert "it/s" not in message and "_postprocess_output_batched" in message
    # No error line at all: what is left of the output.
    assert sam31_bridge.worker_error(_BARS + "Segmentation fault\n") == "Segmentation fault"
    assert sam31_bridge.worker_error("") == ""


def test_the_report_tells_the_computer_from_the_card(monkeypatch: pytest.MonkeyPatch) -> None:
    reason, why = sam31_failure(_failing_worker(monkeypatch, _DRIVER_OOM + _BARS))
    assert "computer" in reason and "page file" in why and "SAM 3 made the mattes" in why
    torch_oom = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB.\n"
    reason, why = sam31_failure(_failing_worker(monkeypatch, torch_oom))
    assert reason == "SAM 3.1 ran out of GPU memory on this shot" and "page file" not in why


@pytest.mark.parametrize(("free_gb", "warned"), [(20, True), (60, False), (None, False)])
def test_a_warning_when_windows_is_short_of_memory(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    free_gb: int | None,
    warned: bool,
) -> None:
    from live_action_aov.core import vram

    commit = None if free_gb is None else (free_gb * 2**30, 100 * 2**30)
    monkeypatch.setattr(vram, "commit_memory", lambda: commit)
    monkeypatch.setattr(sam31_bridge, "_card_total", lambda index: 32 * 2**30)
    with caplog.at_level("INFO"):
        _failing_worker(monkeypatch, _DRIVER_OOM)
    assert ("Windows has 20.0 GB" in caplog.text) is warned
    assert ("at the lowest point" in caplog.text) is (free_gb is not None)


def test_no_card_figure_no_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from live_action_aov.core import vram

    monkeypatch.setattr(vram, "commit_memory", lambda: (2**30, 2**35))
    monkeypatch.setattr(sam31_bridge, "_card_total", lambda index: None)
    sam31_bridge.warn_if_commit_is_short()
    assert caplog.text == ""
