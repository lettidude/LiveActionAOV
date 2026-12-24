"""The Skip button and the queue: skip a step, skip a shot, do it later, and
unticking a waiting shot while the batch runs."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("psutil")

from PySide6.QtWidgets import QApplication

from live_action_aov.core import cancel
from live_action_aov.core.registry import get_registry
from live_action_aov.gui import main_window
from live_action_aov.gui.run_summary import RunSummaryDialog, ShotOutcome
from live_action_aov.gui.shot_list import _format_item_label, _format_item_tooltip
from live_action_aov.gui.shot_state import ShotState
from live_action_aov.gui.submit_worker import PassIssue, SubmitResult
from live_action_aov.io.oiio_io import HAS_OIIO
from tests.support import hanging_pass as hp

Window = main_window.MainWindow


def _wait(what: Callable[[], object], seconds: float = 30.0) -> None:
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "timed out"
        QApplication.processEvents()
        time.sleep(0.01)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_window, "check_setup", lambda jobs: [])
    monkeypatch.setattr(main_window, "ask_colorspace", lambda *a: "acescg")


def _shot(window: Window, name: str, folder: Path, models: list[str]) -> ShotState:
    s = ShotState(
        name=name,
        folder=folder,
        sequence_pattern="test_plate.####.exr",
        frame_range=(1, 3),
        resolution=(640, 360),
        override="acescg",
        enabled_models=models,
    )
    s.output_mode = "root"
    window._registry.add(s)
    return s


# --- The queue, with a worker that only writes down what it was given --------


@pytest.fixture
def batch(
    window: Window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Window, list[ShotState], list[str]]:
    ran: list[str] = []

    def submit(shot: ShotState, skip: frozenset[str] = frozenset()) -> None:
        ran.append(shot.name)
        window._submit_worker._cancel = cancel.CancelToken()

    monkeypatch.setattr(window._submit_worker, "submit", submit)
    shots = [_shot(window, n, tmp_path, ["flow"]) for n in "abcd"]
    for s in shots:
        s.output_external_root = tmp_path / "out"
    window._on_submit_clicked()
    assert ran == ["a"]
    return window, shots, ran


def _end(window: Window, shot: ShotState, **kw: object) -> None:
    ok = not kw.get("cancelled")
    window._on_submit_finished(SubmitResult(id(shot), ok, None, None, **kw))  # type: ignore[arg-type]


def _tick(window: Window, shot: ShotState, on: bool) -> None:
    shot.queued = on
    window._registry.notify_updated(shot)


def test_the_button_is_only_there_during_a_batch(batch, window: Window) -> None:
    _w, shots, _ran = batch
    assert not window._skip_btn.isHidden() and window._skip_btn.isEnabled()
    for s in shots:
        _end(window, s)
    assert window._skip_btn.isHidden() and not window._alive_timer.isActive()


def test_skip_shot_goes_on(batch) -> None:
    window, (a, *_), ran = batch
    for says in (window._skip_shot_act.toolTip(), window._cancel_btn.toolTip()):
        assert "Only files already written stay" in says and "skip the step" in says
    window._skip_shot_act.trigger()
    assert window._submit_worker._cancel.outcome == "skipped"
    assert not window._skip_btn.isEnabled()
    _end(window, a, cancelled=True, skipped=True)
    assert a.status == "skipped" and ran == ["a", "b"]
    assert "skipped by you" in _format_item_label(a) and "⚠" not in _format_item_label(a)
    assert window._outcomes == [] and window._skip_btn.isEnabled()


def test_do_it_later(batch) -> None:
    window, (a, b, c, d), ran = batch
    window._refresh_skip_menu()
    assert window._later_act.isEnabled() and "again from zero" in window._later_act.toolTip()
    _end(window, a, cancelled=True, skipped=True, later=True)
    assert a.status == "queued" and "later, starts again" in _format_item_label(a)
    for s in (b, c, d):
        _end(window, s)
    assert ran == ["a", "b", "c", "d", "a"] and a.status == "running"
    window._refresh_skip_menu()
    assert not window._later_act.isEnabled()  # nothing else is waiting
    _end(window, a)
    assert a.status == "done" and not window._queue


def test_later_comes_after_a_shot_ticked_meanwhile(batch, tmp_path: Path) -> None:
    window, (a, b, c, d), ran = batch
    e = _shot(window, "e", tmp_path, ["flow"])
    e.output_external_root = tmp_path / "out"
    _end(window, a, cancelled=True, skipped=True, later=True)
    for s in (b, c, d, e):
        _end(window, s)
    assert ran == ["a", "b", "c", "d", "e", "a"]


def test_untick_and_tick_again(batch) -> None:
    window, (a, b, c, d), ran = batch
    _tick(window, b, False)
    assert b.status == "new" and "queued" not in _format_item_label(b)
    assert "(3 shots left" in window.statusBar().currentMessage()
    _tick(window, c, False)
    _tick(window, c, True)
    assert c.status == "queued"
    _end(window, a)
    assert ran == ["a", "c"]  # b is out, c is back in its place
    _tick(window, b, True)  # ticked after its turn: next one
    _end(window, c)
    assert ran == ["a", "c", "b"]
    _end(window, b)
    _end(window, d)
    assert ran == ["a", "c", "b", "d"] and not window._queue


def test_untick_all_that_wait_ends_the_batch(batch) -> None:
    window, (a, *rest), ran = batch
    for s in rest:
        _tick(window, s, False)
    _end(window, a)
    assert ran == ["a"] and not window._queue and window._skip_btn.isHidden()


def test_unticking_the_running_shot_changes_nothing(batch) -> None:
    window, (a, b, *_), ran = batch
    _tick(window, a, False)
    assert a.status == "running"
    _end(window, a)
    assert a.status == "done" and ran == ["a", "b"]


def test_cancel_ends_the_whole_batch(batch) -> None:
    window, (a, b, c, d), ran = batch
    window._on_cancel_clicked()
    assert not window._skip_btn.isEnabled()
    _end(window, a, cancelled=True)
    assert a.status == "cancelled" and ran == ["a"]
    assert {s.status for s in (b, c, d)} == {"queued"} and window._skip_btn.isHidden()


def test_cancel_after_later_does_not_start_it_again(batch) -> None:
    window, (a, *_), ran = batch
    window._later_act.trigger()
    window._on_cancel_clicked()
    _end(window, a, cancelled=True, skipped=True, later=True)
    assert a.status == "skipped" and ran == ["a"]


# --- The step in the menu, and the camera's sign of life ----------------------


def test_the_menu_names_the_step(batch) -> None:
    window, _shots, _ran = batch
    token = window._submit_worker._cancel
    window._refresh_skip_menu()
    assert not window._skip_step_act.isEnabled()
    with token.step("splat_gsplat"):
        window._refresh_skip_menu()
        assert window._skip_step_act.text() == "Skip this step: Gaussian splat (background)"
    with token.step("flow"):  # it moved on while the menu was open
        window._skip_step_act.trigger()
        token.raise_if_stopped()
        assert "nothing skipped" in window.statusBar().currentMessage()
        window._refresh_skip_menu()
        window._skip_step_act.trigger()
        with pytest.raises(cancel.StepStopped):
            token.raise_if_stopped()


def test_the_camera_says_it_is_alive(batch) -> None:
    window, _shots, _ran = batch
    token = window._submit_worker._cancel
    window._on_submit_progress(0.42, "Pass 3/6: camera_pycolmap")
    before = window._progress.format()
    assert before == "42%  —  Pass 3/6: Camera + point cloud"
    with token.step("camera_pycolmap"):
        window._show_alive()
        assert window._progress.format() == before  # a step that says nothing: as today
        token.tell("solving, try 2 of 4", 600.0)
        token._started -= 252
        window._show_alive()
        assert window._progress.format() == before + "  —  4:12, solving, try 2 of 4"
        assert window._slow_hint.isHidden()
        token._started -= 3600
        window._show_alive()
        assert "1:04:12, solving" in window._progress.format()
        assert not window._slow_hint.isHidden()
        assert window._slow_hint.parent() is window.statusBar()
    window._show_alive()
    assert window._slow_hint.isHidden()


def test_plain_names_in_the_progress_bar(batch) -> None:
    window, _shots, _ran = batch
    for label, shown in (
        ("splat_gsplat (whole clip)", "Gaussian splat (background) (whole clip)"),
        ("Window 1/3 (1-40): moge3", "Window 1/3 (1-40): MoGe-3 (depth / normals)"),
        ("Writing sidecars (2/5)", "Writing sidecars (2/5)"),
        ("Analysing plate exposure…", "Analysing plate exposure…"),
    ):
        window._on_submit_progress(0.5, label)
        assert window._progress.format() == f"50%  —  {shown}"


def test_a_skipped_step_is_no_alarm(batch) -> None:
    window, (a, *_), _ran = batch
    mine = PassIssue("camera_pycolmap", "skipped", "skipped by you", by_user=True)
    _end(window, a, issues=(mine,))
    label = _format_item_label(a)
    assert "done, 1 skipped" in label and "⚠" not in label and "failed" not in label
    assert "skipped by you" in _format_item_tooltip(a) and "⚠" not in _format_item_tooltip(a)
    assert not ShotOutcome("a", (mine,)).needs_a_look
    bad = PassIssue("flow", "failed", "failed", "no weights")
    assert main_window.run_mark((mine, bad)) == "failed"


# --- The real worker and executor ---------------------------------------------


@pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")
def test_a_real_batch(
    window: Window, test_plate_1080p: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shot one: the hanging camera is put off, then its step is skipped in a new
    version folder. Shot two runs in between."""
    reg = get_registry()
    reg.list_passes()
    pids = tmp_path / "pids"

    class Camera(hp.HangsInChild):
        name = "camera_pycolmap"

        def __init__(self, params: dict | None = None) -> None:
            super().__init__({"pids": str(pids)})

    monkeypatch.setitem(reg._passes, "camera_pycolmap", Camera)
    monkeypatch.setitem(reg._passes, "flow", hp.Depth)
    summaries: list[object] = []
    monkeypatch.setattr(RunSummaryDialog, "show", lambda self: summaries.append(self))
    one = _shot(window, "one", test_plate_1080p, ["flow", "camera_pycolmap"])
    two = _shot(window, "two", test_plate_1080p, ["flow"])
    for s in (one, two):
        s.output_external_root = tmp_path / "out"
    window._on_submit_clicked()
    _wait(pids.is_file)
    first = hp.pids(pids)
    pids.unlink()
    window._refresh_skip_menu()
    t0 = time.monotonic()
    window._later_act.trigger()
    _wait(lambda: two.status in ("running", "done"))
    assert time.monotonic() - t0 < 3.0 and not hp.alive(first)
    assert one.status == "queued"

    _wait(pids.is_file)
    assert two.status == "done" and one.status == "running"
    window._refresh_skip_menu()
    window._skip_step_act.trigger()
    _wait(lambda: not window._queue)
    assert one.status == "done" and one.last_run_mark == "skipped"
    assert not hp.alive(hp.pids(pids)) and not summaries
    out = tmp_path / "out"
    assert not list((out / "one" / "v001").rglob("*.exr"))
    assert len(list((out / "one" / "v002" / "passes").glob("*.exr"))) == 3
    assert len(list((out / "two" / "v001" / "passes").glob("*.exr"))) == 3
