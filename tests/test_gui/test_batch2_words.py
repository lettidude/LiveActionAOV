"""Depth's "Real metres" box, the licence and setup marks, what Auto colourspace
shows, and the question before Run when only the artist can tell."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLabel

from live_action_aov.gui import main_window
from live_action_aov.gui.inspector import InspectorPanel
from live_action_aov.gui.pass_catalog import PASS_CATALOG, pass_label
from live_action_aov.gui.shot_state import ShotRegistry, ShotState
from live_action_aov.gui.submit_worker import _build_pass_configs
from live_action_aov.io.colorspace_detect import DetectedColorspace, detect_colorspace

STAMP = {"oiio:ColorSpace": "lin_rec709"}


@pytest.fixture
def panel() -> InspectorPanel:
    _app = QApplication.instance() or QApplication([])
    return InspectorPanel(ShotRegistry())


def _shot(name: str = "sh010", detected: DetectedColorspace | None = None) -> ShotState:
    return ShotState(
        name=name,
        folder=Path("A:/plates") / name,
        sequence_pattern=f"{name}.####.exr",
        frame_range=(1001, 1010),
        resolution=(1920, 1080),
        detected=detected,
    )


def test_one_video_depth_entry_with_a_metres_box(panel: InspectorPanel) -> None:
    shown = [e for e in PASS_CATALOG["Depth"] if not e.hidden]
    assert [e.key for e in shown if "Video Depth" in e.label] == ["video_depth_steady"]
    shot = _shot()
    panel._registry.add(shot)
    metres = panel._option_checks["video_depth_steady"]
    assert metres.isChecked() and not metres.isEnabled()

    panel._model_radios["video_depth_steady"].click()
    assert shot.enabled_models == ["video_depth_steady"] and metres.isEnabled()
    metres.click()
    assert shot.enabled_models == ["video_depth_anything"]
    assert panel._model_radios["video_depth_steady"].isChecked()
    assert [p.name for p in _build_pass_configs(shot)] == ["video_depth_anything"]
    metres.click()
    assert shot.enabled_models == ["video_depth_steady"]
    panel._model_radios["moge3_depth"].click()
    assert shot.enabled_models == ["moge3_depth"] and not metres.isEnabled()


def test_a_saved_session_with_the_relative_one_still_shows_it(panel: InspectorPanel) -> None:
    old = _shot("old")
    old.enabled_models = ["video_depth_anything"]
    panel._registry.add(old)
    metres = panel._option_checks["video_depth_steady"]
    assert panel._model_radios["video_depth_steady"].isChecked() and not metres.isChecked()
    assert old.enabled_models == ["video_depth_anything"]
    new = _shot("new")
    panel._registry.add(new)
    panel._registry.set_current(new)
    assert metres.isChecked()  # on by default for the next shot
    assert pass_label("video_depth_anything") != pass_label("video_depth_steady")


def test_no_tick_can_be_read_as_installed(panel: InspectorPanel) -> None:
    for row in panel._model_rows.values():
        assert not any("\u2713" in label.text() for label in row.findChildren(QLabel))


def test_the_dropdown_says_what_auto_found(panel: InspectorPanel) -> None:
    box = panel._colorspace_box
    sure = _shot("a", detect_colorspace({"camera_gamma": "LogC4"}))
    named = _shot("b", detect_colorspace(STAMP, names=("b_ACEScg.####.exr",)))
    blank = _shot("c", detect_colorspace(STAMP))
    unclear = _shot("d", detect_colorspace(STAMP, names=("d_ACES.####.exr",)))
    seen = []
    for shot in (sure, named, blank, unclear):
        panel._registry.add(shot)
        panel._registry.set_current(shot)
        seen.append((box.currentText(), bool(box.styleSheet())))
    assert seen == [
        ("auto: arri_logc4 (camera metadata)", False),
        ("auto: acescg? (from the name)", True),
        ("auto: lin_rec709? (the file does not say)", True),
        ("auto: please choose (acescg or aces2065_1?)", True),
    ]
    assert all(s.override is None for s in (sure, named, blank, unclear))
    box.setCurrentIndex(box.findData("aces2065_1"))
    assert unclear.override == "aces2065_1" and unclear.colorspace_choices() == ()
    assert box.currentText() == "aces2065_1" and not box.styleSheet()
    box.setCurrentIndex(0)
    assert unclear.override is None


def test_run_asks_for_the_colourspace_only_the_artist_knows(
    window: main_window.MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    unclear = _shot("d", detect_colorspace(STAMP, names=("d_ACES.####.exr",)))
    guess = _shot("e", detect_colorspace(STAMP))
    asked: list[tuple[list[str], tuple[str, ...]]] = []
    answer = ""

    def ask(_parent: object, shots: list[str], choices: tuple[str, ...]) -> str:
        asked.append((shots, choices))
        return answer

    monkeypatch.setattr(main_window, "ask_colorspace", ask)
    assert not window._check_colorspace([unclear, guess])
    assert unclear.override is None
    answer = "acescg"
    assert window._check_colorspace([unclear, guess])
    assert unclear.override == "acescg" and guess.override is None
    assert window._check_colorspace([unclear, guess])  # answered: not asked again
    assert asked == [(["d"], ("acescg", "aces2065_1"))] * 2
