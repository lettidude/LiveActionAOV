"""Play / Pause: the loop, the frames in memory, and both previews."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from live_action_aov.gui.output_preview import Layer, OutputPreviewDialog, layer_to_display
from live_action_aov.gui.playback import Player
from live_action_aov.gui.shot_state import ShotState
from live_action_aov.io.oiio_io import HAS_OIIO, write_exr

needs_oiio = pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")


@pytest.fixture
def app() -> Any:
    return QApplication.instance() or QApplication([])


def _until(app: Any, ok: Callable[[], bool], seconds: float = 10.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if ok():
            return True
        time.sleep(0.001)
    return False


def _image(frame: int) -> QImage:
    img = QImage(10, 10, QImage.Format.Format_RGB888)
    img.fill(frame)
    return img


class _Rig:
    """A player on a bare widget, with what it read and what it showed."""

    def __init__(self, budget: int = 10**9, bad: tuple[int, ...] = ()) -> None:
        self.owner = QWidget()
        self.player = Player(self.owner, fps=500, budget_bytes=budget)
        self.read: list[int] = []
        self.shown: list[int] = []
        self.bad = bad
        self.player.frame_ready.connect(lambda f, _pm: self.shown.append(f))
        self.source("a")

    def source(self, key: str) -> None:
        def job(frame: int) -> QImage:
            self.read.append(frame)
            if frame in self.bad:
                raise OSError("unreadable")
            return _image(frame)

        self.player.set_source(key, job, QPixmap.fromImage)


def test_loops_in_order_and_reads_each_frame_once(app: Any) -> None:
    rig = _Rig()
    rig.player.play([1, 2, 3, 4], start=3)
    assert _until(app, lambda: len(rig.shown) >= 10)
    rig.player.pause()
    assert rig.shown[:10] == [3, 4, 1, 2, 3, 4, 1, 2, 3, 4]
    assert sorted(rig.read) == [1, 2, 3, 4]
    rig.player.play([1, 2, 3, 4], start=1)  # still in memory
    assert _until(app, lambda: len(rig.shown) >= 20)
    assert len(rig.read) == 4
    rig.player.shutdown()


def test_pause_stops_the_frames(app: Any) -> None:
    rig = _Rig()
    states: list[bool] = []
    rig.player.playing_changed.connect(states.append)
    rig.player.play([1, 2, 3], start=1)
    assert _until(app, lambda: len(rig.shown) >= 3)
    rig.player.pause()
    n = len(rig.shown)
    _until(app, lambda: False, 0.05)
    assert len(rig.shown) == n and states == [True, False]
    rig.player.shutdown()


def test_unreadable_frames_are_skipped(app: Any) -> None:
    rig = _Rig(bad=(2,))
    rig.player.play([1, 2, 3], start=1)
    assert _until(app, lambda: len(rig.shown) >= 6)
    assert 2 not in rig.shown
    rig.player.shutdown()


def test_nothing_readable_stops(app: Any) -> None:
    rig = _Rig(bad=(1, 2))
    rig.player.play([1, 2], start=1)
    assert _until(app, lambda: not rig.player.is_playing())
    assert rig.shown == []
    rig.player.shutdown()


def test_memory_budget_is_kept_and_the_loop_goes_on(app: Any) -> None:
    size = 10 * 10 * 4
    rig = _Rig(budget=3 * size)
    rig.player.play(list(range(1, 11)), start=1)
    most = 0

    def ok() -> bool:
        nonlocal most
        most = max(most, rig.player._bytes)
        return len(rig.shown) >= 25

    assert _until(app, ok)
    assert most <= 3 * size
    assert rig.shown[:25] == [(i % 10) + 1 for i in range(25)]
    rig.player.shutdown()


def test_a_new_look_drops_the_frames_in_memory_the_same_one_keeps_them(app: Any) -> None:
    rig = _Rig()
    rig.player.play([1, 2, 3], start=1)
    assert _until(app, lambda: len(rig.shown) >= 4)
    rig.source("a")
    assert len(rig.player._cache) == 3
    rig.source("b")
    assert rig.player.is_playing() and not rig.player._cache
    assert _until(app, lambda: len(rig.player._cache) == 3)
    assert len(rig.read) == 6
    rig.player.shutdown()


# --- the main viewport ---


def _plate(folder: Path, frames: range) -> ShotState:
    folder.mkdir()
    for f in frames:
        px = np.full((18, 32, 3), 0.1 + 0.1 * (f - frames[0]), np.float32)
        write_exr(folder / f"plate.{f:04d}.exr", px, ["R", "G", "B"])
    return ShotState(
        name="plate",
        folder=folder,
        sequence_pattern="plate.####.exr",
        frame_range=(frames[0], frames[-1]),
        resolution=(32, 18),
        pixel_aspect=1.0,
        current_frame=frames[0],
    )


@needs_oiio
def test_space_plays_and_pauses_the_viewport(window: Any, tmp_path: Path, app: Any) -> None:
    shot = _plate(tmp_path / "plate", range(1001, 1006))
    window._registry.add(shot)
    window._registry.set_current(shot)
    window.show()
    app.processEvents()
    view = window._viewport
    seen: list[int] = []
    view._player.frame_ready.connect(lambda f, _pm: seen.append(f))

    view.setFocus()
    QTest.keyClick(window, Qt.Key.Key_Space)
    assert view._player.is_playing()
    assert _until(app, lambda: len(seen) >= 7)
    assert seen[:7] == [1001, 1002, 1003, 1004, 1005, 1001, 1002]
    assert view._frame_slider.value() == shot.current_frame == seen[-1]

    QTest.keyClick(window, Qt.Key.Key_Space)
    assert not view._player.is_playing()

    # The frames chosen in "This shot" are the loop, when there are any.
    seen.clear()
    shot.work_range = (1002, 1003)
    view.toggle_play()
    assert _until(app, lambda: len(seen) >= 4)
    assert set(seen) == {1002, 1003}

    view._frame_slider.setValue(1005)  # taking the slider pauses
    assert not view._player.is_playing() and shot.current_frame == 1005


@needs_oiio
def test_the_viewport_plays_what_it_shows(window: Any, tmp_path: Path, app: Any) -> None:
    shot = _plate(tmp_path / "plate", range(1, 4))
    window._registry.add(shot)
    window._registry.set_current(shot)
    view = window._viewport
    assert _until(app, lambda: view._last_composed is not None)
    still = view._last_composed.toImage()
    view.toggle_play()
    assert _until(app, lambda: len(view._player._cache) == 3)
    assert view._player._cache[1].toImage() == still

    shot.exposure_ev = 2.0  # the look changes while it plays
    window._registry.notify_updated(shot)
    assert view._player.is_playing()
    assert _until(app, lambda: len(view._player._cache) == 3)
    assert view._player._cache[1].toImage() != still


@needs_oiio
def test_another_shot_stops_the_playback(window: Any, tmp_path: Path, app: Any) -> None:
    a, b = _plate(tmp_path / "a", range(1, 4)), _plate(tmp_path / "b", range(1, 4))
    window._registry.add(a)
    window._registry.add(b)
    window._registry.set_current(a)
    view = window._viewport
    view.toggle_play()
    assert view._player.is_playing()
    window._registry.set_current(b)
    assert not view._player.is_playing() and not view._player._cache


# --- the output preview ---


def _run_with_depth(tmp_path: Path) -> tuple[ShotState, Path]:
    shot = _plate(tmp_path / "plate", range(1, 4))
    run = tmp_path / "out" / "v001"
    (run / "passes").mkdir(parents=True)
    ramp = np.linspace(1, 2, 18, dtype=np.float32)[:, None].repeat(32, 1)
    for f in (1, 2, 3):
        px = np.stack([ramp * f, (ramp > 1.5).astype(np.float32)], axis=-1)
        write_exr(run / "passes" / f"plate.utility.{f:04d}.exr", px, ["depth.Z", "mask.person"])
    return shot, run


@needs_oiio
def test_output_preview_plays_a_layer(tmp_path: Path, app: Any) -> None:
    shot, run = _run_with_depth(tmp_path)
    dlg = OutputPreviewDialog(shot, [run])
    names = [layer.name for layer in dlg._layers]
    dlg._layer_list.setCurrentRow(names.index("depth"))
    seen: list[int] = []
    dlg._player.frame_ready.connect(lambda f, _pm: seen.append(f))
    dlg.show()
    app.processEvents()
    QTest.keyClick(dlg, Qt.Key.Key_Space)
    assert _until(app, lambda: len(seen) >= 4)
    assert seen[:4] == [1, 2, 3, 1] and dlg._slider.value() == dlg._spin.value()

    # Another layer while it plays: goes on, on that layer.
    dlg._layer_list.setCurrentRow(names.index("mask.person"))
    seen.clear()
    assert dlg._player.is_playing()
    assert _until(app, lambda: len(seen) >= 2)

    dlg.reject()
    assert not dlg._player.is_playing()


def test_one_display_range_for_the_layer_in_movement() -> None:
    layer = Layer("depth", None, ["depth.Z"])  # type: ignore[arg-type]
    near = np.linspace(1, 2, 100, dtype=np.float32).reshape(10, 10, 1)
    held: list[tuple[float, float]] = []
    first, _ = layer_to_display(layer, near, held)
    alone, _ = layer_to_display(layer, near)
    np.testing.assert_array_equal(first, alone)
    farther, _ = layer_to_display(layer, near + 0.5, held)
    assert farther.mean() > first.mean()  # it moved away, and it shows
    assert layer_to_display(layer, near + 0.5)[0].mean() == pytest.approx(alone.mean(), abs=1e-3)
