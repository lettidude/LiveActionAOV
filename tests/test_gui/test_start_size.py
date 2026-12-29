"""Every inspector tab fits the panel at the app's start size: no sideways
scroll bar, no word cut off at the right edge."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QScrollArea, QTabWidget

from live_action_aov.gui import main_window, models_dialog
from live_action_aov.gui.shot_state import ShotState
from live_action_aov.gui.theme import apply_theme
from live_action_aov.models import readiness
from live_action_aov.models.readiness import Readiness

#: Room left for a slightly wider font. Tabs: the ones with rows of buttons / marks.
_SPARE = {"Passes": 10, "Masks": 10}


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


@pytest.mark.parametrize("non_commercial", [False, True])
@pytest.mark.parametrize("state", ["ready", "missing", "download"])
def test_no_tab_scrolls_sideways_at_the_start_size(
    themed: main_window.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
    non_commercial: bool,
) -> None:
    assert (themed.width(), themed.height()) == (1200, 720)
    answer = Readiness() if state == "ready" else Readiness(state, "a reason")
    monkeypatch.setattr(readiness, "pass_readiness", lambda *_a, **_k: answer)
    monkeypatch.setattr(models_dialog, "show_noncommercial", lambda: non_commercial)
    panel = themed._inspector
    panel.refresh_pass_setup()
    panel.apply_noncommercial_visibility()
    tabs = panel.findChild(QTabWidget)
    for i in range(tabs.count()):
        tabs.setCurrentIndex(i)
        for _ in range(5):
            QApplication.processEvents()
        area = tabs.widget(i)
        assert isinstance(area, QScrollArea)
        name = tabs.tabText(i)
        needs = area.widget().minimumSizeHint().width() + _SPARE.get(name, 0)
        assert needs <= area.viewport().width(), name
        assert area.horizontalScrollBar().maximum() == 0, name


def test_a_hidden_pass_hides_its_note_too(
    window: main_window.MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    panel = window._inspector
    for show in (False, True):
        monkeypatch.setattr(models_dialog, "show_noncommercial", lambda show=show: show)
        panel.apply_noncommercial_visibility()
        assert panel._model_rows["depthpro"].isHidden() is not show
        assert panel._model_notes["depthpro"].isHidden() is not show
        assert not panel._model_notes["camera_pycolmap"].isHidden()


def test_a_row_shows_its_licence_or_what_is_missing_never_both(
    window: main_window.MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    panel = window._inspector

    def shown(key: str) -> tuple[bool, bool]:
        return not panel._setup_markers[key].isHidden(), not panel._license_markers[key].isHidden()

    monkeypatch.setattr(readiness, "pass_readiness", lambda *_a, **_k: Readiness("missing", "why"))
    panel.refresh_pass_setup()
    assert shown("flow") == (True, False)
    tip = panel._setup_markers["flow"].toolTip()
    assert "why" in tip and "commercial use OK" in tip
    assert shown("depthcrafter") == (True, True)  # "research only" never hides
    monkeypatch.setattr(readiness, "pass_readiness", lambda *_a, **_k: Readiness())
    panel.refresh_pass_setup()
    assert shown("flow") == (False, True)


@pytest.mark.parametrize("mode", ["plate", "root"])
def test_a_long_output_path_wraps(
    themed: main_window.MainWindow, tmp_path: Path, mode: str
) -> None:
    folder = Path(
        "D:/SHOWS/A_LONG_SHOW_NAME/SEQUENCES/SQ_0100/SH_0100_a_long_shot_name/a_long_plate_name"
    )
    shot = ShotState(folder.name, folder, "p.####.exr", (1001, 1010), (1920, 1080))
    shot.output_mode, shot.output_external_root = mode, folder
    themed._registry.add(shot)
    themed._registry.set_current(shot)
    tabs = themed._inspector.findChild(QTabWidget)
    tabs.setCurrentIndex([tabs.tabText(i) for i in range(tabs.count())].index("Output"))
    for _ in range(5):
        QApplication.processEvents()
    assert tabs.currentWidget().horizontalScrollBar().maximum() == 0
    shown = themed._inspector._resolved_out_label.text().replace("\u200b", "")
    assert shown.endswith(str(shot.resolve_output_dir() / "v001"))
