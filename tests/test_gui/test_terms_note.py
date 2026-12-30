"""NormalCrafter: in the list by default, a note the first time, no question
before a run. The research-only models keep theirs."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QLabel, QMessageBox

from live_action_aov.gui import main_window, models_dialog, session_io, terms_note
from live_action_aov.gui.shot_state import ShotState
from live_action_aov.licences import MEGAFLOW, STABILITY


@pytest.fixture
def noted(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What the user already said "Got it" to (never the real settings)."""
    seen: list[str] = []
    monkeypatch.setattr(terms_note, "is_seen", lambda t: t.folder in seen)
    monkeypatch.setattr(terms_note, "mark_seen", lambda t: seen.append(t.folder))
    return seen


@pytest.fixture
def boxes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The note's text each time it opens; "Got it" is pressed."""
    shown: list[str] = []

    def exec_(box: QMessageBox) -> int:
        shown.append(box.text())
        box.buttons()[0].click()
        return 0

    monkeypatch.setattr(QMessageBox, "exec", exec_)
    return shown


@pytest.fixture
def submitted(window: main_window.MainWindow, monkeypatch: pytest.MonkeyPatch) -> list[ShotState]:
    out: list[ShotState] = []
    monkeypatch.setattr(main_window, "check_setup", lambda jobs: [])
    monkeypatch.setattr(window._submit_worker, "submit", lambda s, skip: out.append(s))
    return out


def _shot(tmp_path: Path, *models: str) -> ShotState:
    shot = ShotState(
        name="sh010",
        folder=tmp_path,
        sequence_pattern="sh010.####.exr",
        frame_range=(1001, 1010),
        resolution=(1920, 1080),
    )
    shot.enabled_models = list(models)
    return shot


def test_new_install_shows_normalcrafter_and_its_line(
    window: main_window.MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(models_dialog, "show_noncommercial", lambda: False)
    panel = window._inspector
    panel.apply_noncommercial_visibility()
    assert not panel._model_rows["normalcrafter"].isHidden()
    line = panel._model_notes["normalcrafter"].findChild(QLabel)
    assert STABILITY.line in line.text() and STABILITY.url in line.text()
    assert STABILITY.attribution in line.text()
    assert "big card" in line.text()
    for key in ("dsine", "depthcrafter", "depthpro"):
        assert panel._model_rows[key].isHidden(), key


def test_an_old_session_runs_without_a_question_and_the_note_comes_once(
    window: main_window.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    noted: list[str],
    boxes: list[str],
    submitted: list[ShotState],
) -> None:
    monkeypatch.setattr(main_window, "_confirm_nc_consent", lambda *_a: pytest.fail("asked"))
    saved = tmp_path / "old.laov.json"
    session_io.save_session(saved, [_shot(tmp_path, "normalcrafter")])
    shots, _warnings = session_io.load_session(saved)
    assert shots[0].enabled_models == ["normalcrafter"]
    window._registry.add(shots[0])
    window._on_submit_clicked()
    assert submitted == shots
    assert len(boxes) == 1 and STABILITY.url in boxes[0] and "LICENSE.txt" in boxes[0]
    assert noted == [STABILITY.folder]

    shots[0].status = "done"
    window._on_submit_clicked()
    assert len(submitted) == 2 and len(boxes) == 1


def test_an_old_session_with_megaflow_keeps_working(
    window: main_window.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    noted: list[str],
    boxes: list[str],
    submitted: list[ShotState],
) -> None:
    monkeypatch.setattr(models_dialog, "show_noncommercial", lambda: False)
    monkeypatch.setattr(main_window, "_confirm_nc_consent", lambda *_a: pytest.fail("asked"))
    panel = window._inspector
    panel.apply_noncommercial_visibility()
    assert not panel._model_rows["flow_megaflow"].isHidden()
    assert panel._license_markers["flow_megaflow"].text() == "terms"
    assert "Apache-2.0" in panel._license_markers["flow_megaflow"].toolTip()
    assert MEGAFLOW.line in panel._model_notes["flow_megaflow"].findChild(QLabel).text()

    saved = tmp_path / "old.laov.json"
    session_io.save_session(saved, [_shot(tmp_path, "flow_megaflow")])
    shots, _warnings = session_io.load_session(saved)
    assert shots[0].enabled_models == ["flow_megaflow"]
    window._registry.add(shots[0])
    window._on_submit_clicked()
    assert submitted == shots
    assert len(boxes) == 1 and MEGAFLOW.url in boxes[0] and "Register" not in boxes[0]
    assert noted == [MEGAFLOW.folder]


def test_research_only_models_still_ask_before_every_run(
    window: main_window.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    noted: list[str],
    boxes: list[str],
    submitted: list[ShotState],
) -> None:
    asked: list[object] = []

    def no(_parent: object, entries: object) -> bool:
        asked.append(entries)
        return False

    monkeypatch.setattr(main_window, "_confirm_nc_consent", no)
    window._registry.add(_shot(tmp_path, "dsine"))
    window._on_submit_clicked()
    window._on_submit_clicked()
    assert len(asked) == 2 and submitted == [] and boxes == []


def test_other_models_show_no_note(tmp_path: Path, noted: list[str], boxes: list[str]) -> None:
    keys = ["moge3_normals", "flow", "sam3_matte_on", "dsine"]
    terms_note.show_once(None, terms_note.entries_with_terms(keys))
    assert boxes == [] and noted == []


def test_a_late_shot_with_normalcrafter_is_picked_up_without_a_window(
    window: main_window.MainWindow, tmp_path: Path, noted: list[str], boxes: list[str]
) -> None:
    late = _shot(tmp_path, "normalcrafter")
    late.queued = True
    window._registry.add(late)
    window._batch_seen = set()
    assert window._pick_up_late_shots() == [late]
    assert boxes == [] and noted == []


def test_got_it_is_remembered(monkeypatch: pytest.MonkeyPatch) -> None:
    store: dict[str, object] = {}

    class Settings:
        def __init__(self, *_a: str) -> None: ...
        def value(self, key: str, default: object = None) -> object:
            return store.get(key, default)

        def setValue(self, key: str, value: object) -> None:
            store[key] = value

    monkeypatch.setattr(terms_note, "QSettings", Settings)
    assert not terms_note.is_seen(STABILITY)
    terms_note.mark_seen(STABILITY)
    assert terms_note.is_seen(STABILITY)


def test_no_note_when_the_run_only_adds_the_background(
    window: main_window.MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    noted: list[str],
    boxes: list[str],
    submitted: list[ShotState],
) -> None:
    """Start from: v001 with NormalCrafter ticked: it does not run."""
    monkeypatch.setattr(main_window, "add_problem", lambda _s: "")
    shot = _shot(tmp_path, "normalcrafter")
    window._registry.add(shot)
    shot.add_to = "v001"
    window._on_submit_clicked()
    assert submitted == [shot] and boxes == [] and noted == []
