"""The "Start from" row: hidden without an earlier run; picking a version
leaves the artist's ticks alone and runs the 3D background only."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox, QScrollArea, QTabWidget

from live_action_aov.core import earlier_run
from live_action_aov.core.pass_base import DisplayTransformParams
from live_action_aov.core.registry import get_registry
from live_action_aov.gui import main_window
from live_action_aov.gui.session_io import shot_to_dict
from live_action_aov.gui.shot_state import ClickInstance, ShotState
from live_action_aov.gui.start_from import add_problem
from live_action_aov.gui.submit_worker import (
    PassIssue,
    SubmitResult,
    _build_pass_configs,
    _shot_state_to_core_shot,
)
from live_action_aov.gui.theme import apply_theme
from live_action_aov.io.oiio_io import HAS_OIIO
from tests.fixtures.earlier_run import PASSES, H, N, W, first_run, make_older

pytestmark = pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")

TICKS = ["sam3_matte_on", "flow", "splat_gsplat"]


@pytest.fixture(autouse=True)
def _passes(monkeypatch: pytest.MonkeyPatch) -> None:
    reg = get_registry()
    reg.list_passes()
    for name, cls in PASSES.items():
        monkeypatch.setitem(reg._passes, name, cls)


@pytest.fixture
def shot(tmp_path: Path) -> ShotState:
    from tests.fixtures.generate_test_plate import generate

    plate = tmp_path / "plate"
    generate(plate, frame_count=N, width=W, height=H)
    s = ShotState(
        name="sh",
        folder=plate,
        sequence_pattern="test_plate.####.exr",
        frame_range=(1, N),
        resolution=(W, H),
        override="acescg",
        exposure_ev=0.5,
        enabled_models=list(TICKS),
    )
    s.click_instances = [ClickInstance(name="hand", seed_frame=1, points=[(5, 5, 1)])]
    s.click_instances[0].refiner = "ltx"
    return s


def _root(shot: ShotState) -> Path:
    root = shot.resolve_output_dir()
    assert root is not None
    return root


def _earlier(shot: ShotState, label: str = "v001", **over: object) -> None:
    t = DisplayTransformParams(input_colorspace="acescg", manual_exposure_ev=0.5)
    first_run(shot.folder, _root(shot) / label, **{"transform": t, **over})  # type: ignore[arg-type]


def _show(window: main_window.MainWindow, shot: ShotState) -> None:
    window._registry.add(shot)
    window._registry.set_current(shot)


def _pick(window: main_window.MainWindow, label: str) -> None:
    combo = window._inspector._start_from.combo
    i = combo.findData(label)
    combo.setCurrentIndex(i)
    combo.activated.emit(i)


def test_hidden_without_an_earlier_run(window: main_window.MainWindow, shot: ShotState) -> None:
    _show(window, shot)
    assert window._inspector._start_from.isHidden()
    assert not window._inspector._pass_list.isHidden()


def test_pick_run_and_back(
    window: main_window.MainWindow, shot: ShotState, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(window, "_start_next_in_queue", lambda: None)
    _earlier(shot)
    _show(window, shot)
    row = window._inspector._start_from
    assert not row.isHidden() and row.panel.isHidden()
    assert row.combo.currentText() == "Nothing, new run"

    _pick(window, "v001")
    assert shot.add_to == "v001"
    assert shot.enabled_models == TICKS  # untouched
    assert window._inspector._pass_list.isHidden() and not row.panel.isHidden()
    assert "3D background" in row.adds.text() and "Already in v001" in row.already.text()
    assert row.use_btn.isHidden() and row.differs.isHidden()
    assert "adds to v001" in window._inspector._resolved_out_label.text()
    # Only the background, though an object asks for its own matte engine.
    assert [p.name for p in _build_pass_configs(shot)] == ["splat_gsplat"]
    core = _shot_state_to_core_shot(shot)
    assert core.add_to == _root(shot) / "v001"
    assert core.output_dir == _root(shot) / "v002"
    assert add_problem(shot) == ""
    assert shot_to_dict(shot)["enabled_models"] == TICKS and "add_to" not in shot_to_dict(shot)

    failed = (PassIssue("splat_gsplat", "failed", "failed"),)
    window._on_submit_finished(SubmitResult(id(shot), True, None, None, issues=failed))
    assert shot.add_to == "v001"  # it made nothing: still set, to try again
    window._on_submit_finished(SubmitResult(id(shot), True, None, None))
    assert shot.add_to == ""
    assert not window._inspector._pass_list.isHidden()
    assert window._inspector._model_radios["flow"].isChecked()


def test_other_settings_and_the_button(window: main_window.MainWindow, shot: ShotState) -> None:
    _earlier(shot, frame_range=(2, N), proxy_long_edge=48)
    _show(window, shot)
    shot.exposure_ev = 2.0
    shot.override = "lin_rec709"
    _pick(window, "v001")
    row = window._inspector._start_from
    for words in ("frames 2-4", "48 px proxy", "colourspace acescg"):
        assert words in row.differs.text()
    assert add_problem(shot) == row.differs.text()
    row.use_btn.click()
    assert row.differs.isHidden() and row.use_btn.isHidden()
    assert shot.work_range == (2, N) and shot.proxy_long_edge == 48
    assert shot.effective_colorspace() == "acescg" and shot.exposure_ev == 2.0
    assert add_problem(shot) == ""


def test_a_run_of_0_13_0_can_be_picked(window: main_window.MainWindow, shot: ShotState) -> None:
    _earlier(shot)
    make_older(_root(shot) / "v001")
    _show(window, shot)
    _pick(window, "v001")
    assert shot.add_to == "v001" and add_problem(shot) == ""
    row = window._inspector._start_from
    assert "checked by date only" in row.older.text() and not row.older.isHidden()


@pytest.mark.parametrize("older", [False, True], ids=["new report", "0.13.0"])
def test_a_typed_pixel_aspect_is_carried_over(
    window: main_window.MainWindow, shot: ShotState, older: bool
) -> None:
    """The file says square pixels; the artist typed 1.33 for the first run."""
    _earlier(shot, pixel_aspect=1.33)
    if older:
        make_older(_root(shot) / "v001")
    _show(window, shot)
    assert shot.pixel_aspect == 1.0  # the shot loaded again, from the file
    _pick(window, "v001")
    row = window._inspector._start_from
    assert "pixel aspect 1.33; this shot is now set to pixel aspect 1." in row.differs.text()
    assert row.older.isHidden() is not older
    row.use_btn.click()
    assert shot.pixel_aspect == 1.33 and add_problem(shot) == ""
    assert _shot_state_to_core_shot(shot).pixel_aspect == 1.33
    assert window._inspector._pixel_aspect_spin.value() == 1.33


def test_run_stops_with_the_reason(
    window: main_window.MainWindow, shot: ShotState, monkeypatch: pytest.MonkeyPatch
) -> None:
    _earlier(shot)
    _show(window, shot)
    _pick(window, "v001")
    shot.work_range = (1, 2)
    said: list[tuple[str, str]] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, text: said.append((title, text)))
    monkeypatch.setattr(window._submit_worker, "submit", lambda *a, **k: said.append(("ran", "")))
    window._on_submit_clicked()
    assert [t for t, _ in said] == ["Cannot add to v001"]
    assert "frames 1-4; this shot is now set to frames 1-2" in said[0][1]
    assert not window._pick_up_late_shots()


def test_versions_that_cannot_be_picked(window: main_window.MainWindow, shot: ShotState) -> None:
    _earlier(shot)
    _earlier(shot, "v002", apply_display_transform=False)
    _show(window, shot)
    combo = window._inspector._start_from.combo
    item = combo.model().item(combo.findData("v002"))  # type: ignore[attr-defined]
    assert not item.isEnabled()
    assert "command line" in combo.itemData(combo.findData("v002"), Qt.ItemDataRole.ToolTipRole)
    # Another output folder: nothing to start from there any more.
    _pick(window, "v001")
    shot.output_external_name = "somewhere_else"
    window._registry.notify_updated(shot)
    assert shot.add_to == "" and window._inspector._start_from.isHidden()


@pytest.fixture
def themed(window: main_window.MainWindow) -> Iterator[main_window.MainWindow]:
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    if app.platformName() != "windows":
        pytest.skip("text widths only mean something with the app's own Windows font")
    style, palette, sheet = app.style().name(), app.palette(), app.styleSheet()
    apply_theme(app)
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.show()
    yield window
    window.hide()
    app.setStyle(style)
    app.setPalette(palette)
    app.setStyleSheet(sheet)


@pytest.mark.parametrize("picked", ["", "v001"])
def test_fits_the_panel(themed: main_window.MainWindow, shot: ShotState, picked: str) -> None:
    _earlier(shot, frame_range=(2, N), proxy_long_edge=48)
    _show(themed, shot)
    if picked:
        _pick(themed, picked)
    tabs = themed._inspector.findChild(QTabWidget)
    tabs.setCurrentIndex(0)
    for _ in range(5):
        QApplication.processEvents()
    area = tabs.widget(0)
    assert isinstance(area, QScrollArea)
    assert area.widget().minimumSizeHint().width() <= area.viewport().width()
    assert area.horizontalScrollBar().maximum() == 0


@pytest.mark.parametrize("older", [False, True], ids=["new report", "0.13.0"])
def test_another_plate_is_said_when_picked(
    themed: main_window.MainWindow, shot: ShotState, older: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A movie converted again: same shot folder, frames in a new place."""
    _earlier(shot)
    if older:
        make_older(_root(shot) / "v001")
    root = _root(shot)
    again = shot.folder.parent / "A_LONG_FOLDER_NAME_WITHOUT_ANY_SPACE_IN_IT_FOR_THE_PLATE_v002"
    shutil.copytree(shot.folder, again)
    for f in again.iterdir():
        f.write_bytes(f.read_bytes() + b" ")
    shot.folder, shot.output_external_name = again, root.name
    _show(themed, shot)
    calls: list[int] = []
    real = earlier_run.check_plate
    monkeypatch.setattr(earlier_run, "check_plate", lambda *a: (calls.append(1), real(*a))[1])
    _pick(themed, "v001")
    row = themed._inspector._start_from
    shown = row.differs.text().replace("\u200b", "")
    assert not row.differs.isHidden() and row.use_btn.isHidden()
    assert "tart a new run" in shown
    for _ in range(5):  # a slider being moved
        themed._registry.notify_updated(shot)
    assert len(calls) == 1
    assert add_problem(shot) == shown
    QApplication.processEvents()
    area = themed._inspector.findChild(QTabWidget).widget(0)
    assert area.horizontalScrollBar().maximum() == 0
