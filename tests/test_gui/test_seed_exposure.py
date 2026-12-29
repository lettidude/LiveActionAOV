"""`seed_exposure`: the one place a shot's starting exposure is set, shared by
"Add folder" and by scripts that build a ShotState themselves."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from live_action_aov.gui import submit_worker
from live_action_aov.gui.inspector import InspectorPanel
from live_action_aov.gui.shot_list import (
    ShotListPanel,
    _seed_auto_exposure,
    choose_colorspace,
    seed_exposure,
)
from live_action_aov.gui.shot_state import ShotRegistry, ShotState
from live_action_aov.io.colorspace_detect import DetectedColorspace
from live_action_aov.io.oiio_io import HAS_OIIO, write_exr


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def _shot(detected: DetectedColorspace | None = None) -> ShotState:
    return ShotState(
        name="sh010",
        folder=Path("A:/plates/sh010"),
        sequence_pattern="sh010.####.exr",
        frame_range=(1001, 1010),
        resolution=(64, 32),
        detected=detected or DetectedColorspace("lin_rec709", "test", True),
    )


def _frame(level: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (level * rng.uniform(0.5, 1.5, size=(32, 64, 3))).astype(np.float32)


def test_seed_fills_every_exposure_field() -> None:
    pixels = _frame(0.02)
    shot = seed_exposure(_shot(), pixels)
    expected = _seed_auto_exposure(pixels, "lin_rec709")
    assert shot.auto_ev == pytest.approx(expected["ev"])
    assert shot.exposure_ev == pytest.approx(expected["ev"])
    assert shot.auto_ev_source == str(expected["source"])
    assert shot.sampled_luma == expected["sampled_luma"]


def test_dark_plate_is_lifted_bright_plate_is_pulled_down() -> None:
    assert seed_exposure(_shot(), _frame(0.02)).exposure_ev > 0.5
    assert seed_exposure(_shot(), _frame(2.0)).exposure_ev < -0.5


def test_unseeded_shot_submits_at_zero_seeded_shot_does_not() -> None:
    bare = _shot()
    assert submit_worker._shot_state_to_core_shot(bare).transform.manual_exposure_ev == 0.0
    seeded = seed_exposure(_shot(), _frame(0.02))
    core = submit_worker._shot_state_to_core_shot(seeded)
    assert core.transform.manual_exposure_ev == pytest.approx(seeded.exposure_ev)
    assert core.transform.manual_exposure_ev != 0.0


@pytest.mark.skipif(not HAS_OIIO, reason="needs OpenImageIO")
def test_add_folder_uses_the_same_seed(qapp: QApplication, tmp_path: Path) -> None:
    pixels = _frame(0.02)
    for f in (1001, 1002):
        write_exr(tmp_path / f"plate.{f}.exr", pixels, ["R", "G", "B"])
    reg = ShotRegistry()
    ShotListPanel(reg)._add_shot_from_folder(tmp_path)
    (added,) = reg.shots()
    reference = seed_exposure(_shot(added.detected), pixels)
    assert added.exposure_ev == pytest.approx(reference.exposure_ev)
    assert added.auto_ev == pytest.approx(reference.auto_ev)
    assert added.auto_ev_source == reference.auto_ev_source
    assert added.exposure_ev != 0.0


def _added(tmp_path: Path) -> tuple[ShotRegistry, ShotState]:
    folder = tmp_path / "sh010"
    folder.mkdir()
    write_exr(folder / "sh010.1001.exr", _frame(0.2), ["R", "G", "B"])
    reg = ShotRegistry()
    ShotListPanel(reg)._add_shot_from_folder(folder)
    (shot,) = reg.shots()
    return reg, shot


@pytest.mark.skipif(not HAS_OIIO, reason="needs OpenImageIO")
def test_a_colourspace_by_hand_measures_the_auto_exposure_again(
    qapp: QApplication, tmp_path: Path
) -> None:
    reg, shot = _added(tmp_path)
    panel = InspectorPanel(reg)
    panel._on_current_changed(shot)
    box = panel._colorspace_box
    first = shot.exposure_ev
    box.setCurrentIndex(box.findData("arri_logc4"))
    logc4 = _seed_auto_exposure(_frame(0.2), "arri_logc4")["ev"]
    assert abs(logc4 - first) > 0.1
    assert shot.exposure_ev == shot.auto_ev == pytest.approx(logc4, abs=1e-3)
    assert panel._exposure_spin.value() == pytest.approx(logc4, abs=0.01)
    box.setCurrentIndex(0)  # back to Auto
    assert shot.exposure_ev == pytest.approx(first)


@pytest.mark.skipif(not HAS_OIIO, reason="needs OpenImageIO")
def test_an_exposure_set_by_hand_is_never_touched(qapp: QApplication, tmp_path: Path) -> None:
    reg, shot = _added(tmp_path)
    panel = InspectorPanel(reg)
    panel._on_current_changed(shot)
    first = float(shot.auto_ev or 0.0)
    panel._exposure_spin.setValue(-1.25)
    choose_colorspace(shot, "arri_logc4")
    assert shot.exposure_ev == -1.25
    assert shot.auto_ev != pytest.approx(first, abs=0.05)
    # Reset goes back to Auto's colourspace AND the exposure measured in it.
    panel._on_reset_clicked()
    assert shot.override is None and shot.exposure_ev == pytest.approx(first)


@pytest.mark.skipif(not HAS_OIIO, reason="needs OpenImageIO")
def test_a_shot_that_inherits_a_colourspace_is_measured_in_it(
    qapp: QApplication, tmp_path: Path
) -> None:
    reg, first = _added(tmp_path)
    choose_colorspace(first, "arri_logc4")
    folder = tmp_path / "sh020"
    folder.mkdir()
    write_exr(folder / "sh020.1001.exr", _frame(0.2), ["R", "G", "B"])
    ShotListPanel(reg)._add_shot_from_folder(folder)
    second = reg.shots()[1]
    assert second.override == "arri_logc4"
    assert second.exposure_ev == pytest.approx(first.exposure_ev)


def test_an_offline_plate_keeps_its_exposure_and_takes_the_choice() -> None:
    shot = seed_exposure(_shot(), _frame(0.2))
    before = shot.exposure_ev
    choose_colorspace(shot, "arri_logc4")  # the folder does not exist
    assert shot.override == "arri_logc4" and shot.exposure_ev == before
