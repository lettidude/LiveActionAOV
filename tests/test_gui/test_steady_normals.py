"""The "Steady normals" tick box: off by default, only N, needs Motion."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from live_action_aov.gui import main_window
from live_action_aov.gui.session_io import shot_from_dict, shot_to_dict
from live_action_aov.gui.shot_state import ShotState
from live_action_aov.gui.submit_worker import _build_pass_configs


def _shot(**kw: object) -> ShotState:
    base: dict[str, object] = dict(
        name="shot",
        folder=Path("."),
        sequence_pattern="shot.%04d.exr",
        frame_range=(1, 10),
        resolution=(1920, 1080),
    )
    base.update(kw)
    return ShotState(**base)  # type: ignore[arg-type]


def _params(models: list[str], steady: bool) -> dict[str, dict[str, object]]:
    state = _shot(enabled_models=models, steady_normals=steady)
    return {p.name: p.params for p in _build_pass_configs(state)}


def test_off_by_default_and_saved_with_the_session() -> None:
    assert _shot().steady_normals is False
    assert shot_from_dict(shot_to_dict(_shot(steady_normals=True))).steady_normals is True
    old = shot_to_dict(_shot())
    del old["steady_normals"]  # a session saved before this change
    assert shot_from_dict(old).steady_normals is False


def test_the_job_steadies_only_the_per_frame_normals() -> None:
    both = ["moge3_depth", "moge3_normals", "flow"]
    off, on = _params(both, False), _params(both, True)
    assert "stabilise" not in off["moge3"]
    assert on["moge3"] == {
        **off["moge3"],
        "stabilise": "blend",
        "stabilise_window": 5,
        "stabilise_soft_edges": True,
        "stabilise_channels": ["N.x", "N.y", "N.z"],
    }
    assert on["flow"] == off["flow"]
    # Not MoGe-3's depth when the normals come from somewhere else.
    models = ["moge3_depth", "normalcrafter", "flow"]
    assert _params(models, True) == _params(models, False)


def test_the_box_follows_the_normals_and_turns_motion_on(window: main_window.MainWindow) -> None:
    panel = window._inspector
    shot = _shot()
    window._registry.add(shot)
    check, note = panel._steady_normals_check, panel._steady_normals_note
    assert not check.isEnabled() and not check.isChecked()  # normals are off

    panel._model_radios["moge3_normals"].setChecked(True)
    assert check.isEnabled() and not check.isChecked()
    check.setChecked(True)
    assert shot.steady_normals and "flow" in shot.enabled_models
    assert panel._model_radios["flow"].isChecked()

    panel._model_radios["normalcrafter"].setChecked(True)
    assert not check.isEnabled() and not check.isChecked()
    assert "already steady" in note.text()
    panel._model_radios["moge3_normals"].setChecked(True)
    assert check.isEnabled() and check.isChecked()  # the choice comes back

    panel._off_radios["Motion"].setChecked(True)  # it cannot work without
    assert not shot.steady_normals and not check.isChecked()


def test_another_motion_pass_is_kept(window: main_window.MainWindow) -> None:
    shot = _shot(enabled_models=["moge3_normals", "flow_megaflow"])
    window._registry.add(shot)
    window._inspector._steady_normals_check.setChecked(True)
    assert shot.enabled_models == ["moge3_normals", "flow_megaflow"]
