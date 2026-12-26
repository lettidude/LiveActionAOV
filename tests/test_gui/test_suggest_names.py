"""Masks tab, "Suggest names": nothing without a click, the artist's names stay,
the names field is what a run reads."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QTabWidget

from live_action_aov.core import suggest_names as sn
from live_action_aov.gui import main_window
from live_action_aov.gui.inspector import InspectorPanel
from live_action_aov.gui.shot_state import ShotRegistry, ShotState
from live_action_aov.gui.submit_worker import _build_pass_configs
from live_action_aov.gui.suggest_names import SuggestNames, plate_of

FRAME = np.zeros((36, 64, 3), np.uint8)
NAMES = ["person", "donkey", "ghost"]


@pytest.fixture(autouse=True)
def _no_plates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sn, "pick_frames", lambda *a, **k: [FRAME] * 5)
    monkeypatch.setattr(sn, "free_commit_gb", lambda: 64.0)


class FakeNamer:
    why = ""
    log: list[str] = []
    hold: threading.Event | None = None

    def problem(self) -> str:
        return self.why

    def names(self, frame: np.ndarray, stop: threading.Event) -> list[str]:
        self.log.append("name")
        while self.hold is not None and not self.hold.wait(0.02):
            if stop.is_set():
                raise sn.StoppedError
        return NAMES

    def unload(self) -> None:
        self.log.append("unload")


class FakeSam:
    """Finds the person on every frame, the donkey on 4 of 5, no ghost."""

    def __init__(self) -> None:
        self.go = threading.Semaphore(0)
        self.wait = False
        self.why = ""

    def __call__(self, jobs: Any, stop: threading.Event, tell: Any) -> None:
        FakeNamer.log.append("sam")
        if self.why:
            raise sn.CannotCheckError(self.why)
        for j, (frames, _names) in enumerate(jobs):
            for i in range(len(frames)):
                while self.wait and not self.go.acquire(timeout=0.02):
                    if stop.is_set():
                        raise sn.StoppedError
                tell(j, i + 1, frozenset({"person", "donkey"} if i else {"person"}))


def _shot(name: str = "SH010", names: str = "") -> ShotState:
    return ShotState(
        name=name,
        folder=Path("."),
        sequence_pattern=f"{name}.%04d.exr",
        frame_range=(1001, 1040),
        resolution=(1920, 1080),
        sam3_concepts=names,
    )


def until(done: Callable[[], bool], seconds: float = 5.0) -> None:
    end = time.time() + seconds
    while not done():
        QApplication.processEvents()
        assert time.time() < end, "waited too long"
        time.sleep(0.005)


class Setup:
    def __init__(self) -> None:
        self.reg = ShotRegistry()
        self.panel = InspectorPanel(self.reg)
        self.box: SuggestNames = self.panel.suggest_names
        self.sam = FakeSam()
        self.box.check = self.sam
        self.box.make_namer = FakeNamer
        self.box._on_probed("")

    def rows(self) -> list[tuple[str, bool, str]]:
        return [
            (b.text(), b.isChecked(), c.text())
            for b, c in zip(self.box.boxes, self.box.counts, strict=True)
            if not b.isHidden()
        ]

    def finish(self) -> None:
        until(lambda: self.box._job is None)


@pytest.fixture
def gui(monkeypatch: pytest.MonkeyPatch) -> Any:
    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(FakeNamer, "log", [])
    monkeypatch.setattr(FakeNamer, "hold", None)
    s = Setup()
    yield s
    s.box.release()


def test_nothing_happens_without_the_click(gui: Setup) -> None:
    shot = _shot()
    gui.reg.add(shot)
    gui.reg.add(_shot("SH020"))
    QApplication.processEvents()
    assert FakeNamer.log == [] and shot.sam3_concepts == "" and gui.rows() == []


def test_names_first_then_the_counts_then_the_field(gui: Setup) -> None:
    gui.sam.wait = True
    shot = _shot(names="Red Car,  my dog")
    gui.reg.add(shot)
    gui.box.one_btn.click()
    until(lambda: len(gui.rows()) == 3)
    assert [r[0] for r in gui.rows()] == NAMES
    assert all(not on and text == "checking…" for _n, on, text in gui.rows())
    assert shot.sam3_concepts == "Red Car,  my dog"  # nothing goes in before the check
    gui.sam.go.release()
    until(lambda: gui.rows()[0][2] == "checking… found on 1 of 1")
    gui.sam.go.release(4)
    gui.finish()
    assert gui.rows() == [
        ("person", True, "found on 5 of 5 frames"),
        ("donkey", True, "found on 4 of 5 frames"),
        ("ghost", False, "found on 0 of 5 frames"),
    ]
    assert shot.sam3_concepts == "Red Car,  my dog, person, donkey"
    assert gui.panel._sam3_concepts_edit.text() == shot.sam3_concepts
    assert "color" in gui.box.boxes[2].styleSheet() and gui.box.boxes[2].isEnabled()
    # The naming model is gone before SAM starts.
    assert FakeNamer.log == ["name"] * 5 + ["unload", "sam"]


def test_a_tick_is_the_field_and_the_field_is_the_tick(gui: Setup) -> None:
    shot = _shot()
    gui.reg.add(shot)
    gui.box.one_btn.click()
    gui.finish()
    gui.box.boxes[2].click()  # SAM found no ghost; the artist wants to try
    assert shot.sam3_concepts == "person, donkey, ghost"
    gui.box.boxes[0].click()
    assert shot.sam3_concepts == "donkey, ghost"
    gui.panel._sam3_concepts_edit.setText("ghost, tree")
    gui.panel._on_sam3_concepts_edited("ghost, tree")
    assert [on for _n, on, _t in gui.rows()] == [False, False, True]
    # Again: the person was unticked by hand and stays out.
    gui.box.one_btn.click()
    gui.finish()
    assert shot.sam3_concepts == "ghost, tree, donkey"


def test_a_name_typed_under_another_word_is_not_added_twice(gui: Setup) -> None:
    shot = _shot(names="people, Donkeys")
    gui.reg.add(shot)
    gui.box.one_btn.click()
    gui.finish()
    assert shot.sam3_concepts == "people, Donkeys"


def test_no_check_gives_the_names_and_one_sentence(gui: Setup) -> None:
    gui.sam.why = "The graphics card is too full to check the names."
    shot = _shot()
    gui.reg.add(shot)
    gui.box.one_btn.click()
    gui.finish()
    assert shot.sam3_concepts == "person, donkey, ghost"
    assert gui.rows()[2] == ("ghost", True, "not checked")
    assert gui.box.status.text().startswith("The graphics card is too full")


@pytest.mark.parametrize("when", ["naming", "checking"])
def test_stop_changes_nothing(gui: Setup, monkeypatch: pytest.MonkeyPatch, when: str) -> None:
    if when == "naming":
        monkeypatch.setattr(FakeNamer, "hold", threading.Event())
    gui.sam.wait = True
    shot = _shot(names="hero")
    gui.reg.add(shot)
    gui.box.one_btn.click()
    until(lambda: gui.box._lists[id(shot)].state == when)
    assert not gui.box.stop_btn.isHidden() and not gui.box.one_btn.isEnabled()
    gui.box.stop_btn.click()
    gui.finish()
    assert shot.sam3_concepts == "hero" and "unload" in FakeNamer.log
    assert [r[1:] for r in gui.rows()] == ([] if when == "naming" else [(False, "not checked")] * 3)
    assert gui.box.one_btn.isEnabled() and gui.box.stop_btn.isHidden()


def test_all_shots_get_their_own_list(gui: Setup) -> None:
    a, b = _shot("A", "hero"), _shot("B")
    gui.reg.add(a)
    assert gui.box.all_btn.isHidden()  # one shot: nothing to choose
    gui.reg.add(b)
    assert not gui.box.all_btn.isHidden()
    gui.box.all_btn.click()
    gui.finish()
    assert (a.sam3_concepts, b.sam3_concepts) == ("hero, person, donkey", "person, donkey")
    assert FakeNamer.log == ["name"] * 10 + ["unload", "sam"]
    gui.reg.set_current(b)
    assert [on for _n, on, _t in gui.rows()] == [True, True, False]


def test_a_shot_removed_meanwhile_is_no_trouble(gui: Setup) -> None:
    gui.sam.wait = True
    a, b = _shot("A"), _shot("B")
    gui.reg.add(a)
    gui.reg.add(b)
    gui.box.all_btn.click()
    until(lambda: len(gui.rows()) == 3)
    gui.reg.remove(a)
    gui.sam.go.release(10)
    gui.finish()
    assert a.sam3_concepts == "" and b.sam3_concepts == "person, donkey"


def test_why_it_cannot_be_used_and_not_during_a_run(gui: Setup) -> None:
    shot = _shot()
    gui.reg.add(shot)
    gui.box._on_probed("Suggest names needs Ollama, and it is not running on this machine.")
    assert not gui.box.one_btn.isEnabled() and "not running" in gui.box.status.text()
    gui.box._on_probed("")
    assert gui.box.one_btn.isEnabled() and gui.box.status.text() == ""
    shot.status = "running"
    gui.reg.notify_updated(shot)
    assert not gui.box.one_btn.isEnabled() and "run to finish" in gui.box.status.text()
    gui.box.start([shot])
    assert gui.box._job is None


def test_ollama_that_stops_answering_is_said(gui: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    def fails(self: Any, frame: Any, stop: Any) -> list[str]:
        raise sn.CannotNameError("Ollama stopped answering. Restart it and try again.")

    monkeypatch.setattr(FakeNamer, "names", fails)
    shot = _shot(names="hero")
    gui.reg.add(shot)
    gui.box.one_btn.click()
    gui.finish()
    assert "stopped answering" in gui.box.status.text() and shot.sam3_concepts == "hero"


def test_the_shot_is_read_as_a_run_reads_it() -> None:
    shot = _shot()
    shot.override, shot.exposure_ev = "arri_logc4", 1.5
    shot.crop, shot.work_range = (10, 20, 300, 200), (1010, 1020)
    shot.pixel_aspect, shot.desqueeze = 2.0, False
    p = plate_of(shot)
    assert (p.colorspace, p.exposure_ev, p.crop, p.frames) == (
        "arri_logc4",
        1.5,
        (10, 20, 300, 200),
        (1010, 1020),
    )
    assert (p.pixel_aspect, p.desqueeze) == (2.0, False)


def test_a_run_gets_the_field_and_nothing_else(gui: Setup) -> None:
    """Untouched, a run is what it was; with a list open, only ticked names count."""
    untouched, shot = _shot(), _shot()
    untouched.enabled_models = shot.enabled_models = ["sam3_matte_on"]
    gui.reg.add(shot)
    assert _build_pass_configs(shot) == _build_pass_configs(untouched)
    gui.box.one_btn.click()
    gui.finish()
    untouched.sam3_concepts = "person, donkey"
    assert _build_pass_configs(shot) == _build_pass_configs(untouched)


def test_run_stops_a_suggestion_first(
    window: main_window.MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FakeNamer, "hold", threading.Event())
    monkeypatch.setattr(FakeNamer, "log", [])
    box = window._inspector.suggest_names
    box.make_namer, box.check = FakeNamer, FakeSam()
    freed: list[int] = []
    box.starting.connect(lambda: freed.append(1))
    shot = _shot()
    window._registry.add(shot)
    box._on_probed("")
    box.one_btn.click()
    assert freed == [1]
    until(lambda: "name" in FakeNamer.log)
    shot.enabled_models, shot.queued = ["sam3_matte_on"], True
    monkeypatch.setattr(window, "_check_colorspace", lambda queue: False)  # go no further
    window._on_submit_clicked()
    assert box._job is None and FakeNamer.log[-1] == "unload"


def test_the_tab_asks_when_it_is_opened(window: main_window.MainWindow) -> None:
    box = window._inspector.suggest_names
    box.make_namer = FakeNamer
    assert box._problem is None
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.show()
    tabs = window._inspector.findChild(QTabWidget)
    tabs.setCurrentIndex([tabs.tabText(i) for i in range(tabs.count())].index("Masks"))
    until(lambda: box._problem == "")
    window.hide()


def test_eight_long_names_fit_the_panel(window: main_window.MainWindow) -> None:
    from live_action_aov.gui.theme import apply_theme

    app = QApplication.instance()
    assert isinstance(app, QApplication)
    if app.platformName() != "windows":
        pytest.skip("text widths only mean something with the app's own Windows font")
    style, palette, sheet = app.style().name(), app.palette(), app.styleSheet()
    apply_theme(app)
    try:
        box = window._inspector.suggest_names
        box.make_namer = FakeNamer
        shot = _shot()
        window._registry.add(shot)
        window._registry.add(_shot("B"))
        from live_action_aov.gui.suggest_names import _Row, _ShotList

        rows = [_Row(f"christmas tree light {i}", 5, 5) for i in range(8)]
        box._lists[id(shot)] = _ShotList(shot, "checked", rows, 5)
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.show()
        tabs = window._inspector.findChild(QTabWidget)
        i = [tabs.tabText(i) for i in range(tabs.count())].index("Masks")
        tabs.setCurrentIndex(i)
        box._on_probed("")
        for _ in range(5):
            QApplication.processEvents()
        assert tabs.widget(i).horizontalScrollBar().maximum() == 0
        window.hide()
    finally:
        app.setStyle(style)
        app.setPalette(palette)
        app.setStyleSheet(sheet)


def test_the_models_window_says_how_to_get_it(tmp_path: Path) -> None:
    from live_action_aov.gui.models_dialog import ModelsDialog
    from live_action_aov.models import manager as mm

    _app = QApplication.instance() or QApplication([])
    dlg = ModelsDialog(dirs=mm.CacheDirs(tmp_path / "hf", tmp_path / "torch"))
    text = dlg.suggest_note.text()
    assert f"ollama pull {sn.OllamaNamer.model}" in text and "Apache-2.0" in text
    install = Path(__file__).parents[2] / "docs" / "install.md"
    assert f"ollama pull {sn.OllamaNamer.model}" in install.read_text(encoding="utf-8")
    dlg.deleteLater()
