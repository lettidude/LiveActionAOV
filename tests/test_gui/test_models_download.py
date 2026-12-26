"""Models window: a download a person can follow (slow server on this machine)."""

from __future__ import annotations

import gc
import time
import weakref
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMessageBox

from live_action_aov.gui import models_dialog as md
from live_action_aov.models import manager as mm
from tests.support.slow_hub import SlowHub, slow_hub

MB = 1024 * 1024


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> Iterator[SlowHub]:
    with slow_hub(monkeypatch) as h:
        yield h


@pytest.fixture
def window(
    qapp: QApplication, hub: SlowHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[..., md.ModelsDialog]]:
    made: list[md.ModelsDialog] = []

    def make(*specs: mm.ModelSpec) -> md.ModelsDialog:
        manifest = mm.Manifest(specs, {}, {}, "")
        monkeypatch.setattr(mm, "load_manifest", lambda *a, **k: manifest)
        dlg = md.ModelsDialog(dirs=mm.CacheDirs.from_root(tmp_path))
        dlg.set_selected([s.id for s in specs])
        monkeypatch.setattr(dlg, "_licence_ok", lambda specs, what: [])
        dlg.show()
        made.append(dlg)
        return dlg

    yield make
    for dlg in made:
        if dlg._working() and dlg._download is not None:
            dlg._download.follow.cancel()
            _until(lambda d=dlg: not d._working())
        dlg.close()


def _until(ready: Callable[[], bool], seconds: float = 20.0) -> None:
    end = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < end, "took too long"
        QApplication.processEvents()
        time.sleep(0.005)


def _state(dlg: md.ModelsDialog, mid: str) -> str:
    item = dlg._table.item(dlg._row(mid), len(dlg.COLS) - 1)
    assert item is not None
    return item.text()


def test_it_moves_at_once_and_says_where_it_is(
    hub: SlowHub, window: Callable[..., md.ModelsDialog]
) -> None:
    hub.pause = 0.02
    dlg = window(hub.spec("alpha", 6 * MB), hub.spec("beta", 2 * MB))
    dlg._on_download()
    assert dlg._panel.isVisible() and dlg._line.text() == "Connecting..."
    assert dlg._bar.maximum() == 0  # the busy look, moves by itself
    assert _state(dlg, "beta") == "waiting" and not dlg._btn_download.isEnabled()
    lines: list[str] = []
    rows: list[str] = []

    def watch() -> bool:
        lines.append(dlg._line.text())
        rows.append(_state(dlg, "alpha"))
        if "Model 2 of 2" in lines[-1]:
            assert rows[-1] == "installed"  # at once, not at the end
        return not dlg._working() and dlg._btn_download.isEnabled()

    _until(watch)
    assert any(x.startswith("Model 1 of 2: Alpha, ") and " of 6.3 MB" in x for x in lines)
    assert any("MB/s" in x and "left" in x for x in lines)
    assert any(x.startswith("downloading ") for x in rows)
    assert _state(dlg, "beta") == "installed"
    assert dlg._line.text() == "Finished: 2 installed."
    assert not dlg._btn_again.isVisible() and not dlg._bar.isVisible()


def test_one_failure_among_three_and_try_again(
    hub: SlowHub, window: Callable[..., md.ModelsDialog]
) -> None:
    dlg = window(hub.spec("alpha", MB), hub.spec("beta", MB, plain=True), hub.spec("gamma", MB))
    hub.refuse = {"beta"}
    dlg._on_download()
    _until(lambda: not dlg._working() and dlg._btn_again.isVisible())
    assert dlg._line.text().startswith("Finished: 2 installed, 1 failed.\n-  Beta: ")
    assert [_state(dlg, m) for m in ("alpha", "beta", "gamma")] == [
        "installed",
        "failed",
        "installed",
    ]
    hub.refuse = set()
    dlg._btn_again.click()
    _until(lambda: not dlg._working() and dlg._btn_download.isEnabled())
    assert dlg._line.text() == "Finished: 1 installed." and _state(dlg, "beta") == "installed"


def test_cancel_then_go_on(hub: SlowHub, window: Callable[..., md.ModelsDialog]) -> None:
    hub.pause = 0.02
    dlg = window(hub.spec("alpha", MB), hub.spec("beta", 8 * MB), hub.spec("gamma", MB))
    dlg._on_download()
    _until(lambda: _state(dlg, "beta").startswith("downloading"))
    t = time.monotonic()
    dlg._btn_cancel.click()
    assert dlg._line.text() == "Stopping..."
    _until(lambda: not dlg._working() and dlg._btn_again.isVisible())
    assert time.monotonic() - t < 5
    assert dlg._line.text().startswith("Stopped: 1 installed, 2 not finished.")
    assert [_state(dlg, m) for m in ("alpha", "beta", "gamma")] == [
        "installed",
        "missing",
        "missing",
    ]
    assert dlg._btn_again.text() == "Go on"
    hub.pause = 0.0
    dlg._btn_again.click()
    _until(lambda: not dlg._working() and dlg._btn_download.isEnabled())
    assert dlg._line.text() == "Finished: 2 installed." and hub.ranges


@pytest.mark.parametrize("how", ["close", "reject"])
def test_closing_asks_first(
    hub: SlowHub, window: Callable[..., md.ModelsDialog], monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    hub.pause = 0.02
    dlg = window(hub.spec("alpha", 8 * MB))
    answers = [QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes]
    monkeypatch.setattr(md.QMessageBox, "question", lambda *a, **k: answers.pop(0))
    dlg._on_download()
    _until(lambda: _state(dlg, "alpha").startswith("downloading"))
    getattr(dlg, how)()
    assert dlg.isVisible() and dlg._download is not None and not dlg._download.follow.cancelled
    getattr(dlg, how)()
    _until(lambda: not dlg.isVisible())
    assert not answers and not dlg._working()


def test_a_silent_server_is_said(hub: SlowHub, window: Callable[..., md.ModelsDialog]) -> None:
    hub.pause = 0.01
    hub.silent_after = 3 * MB
    dlg = window(hub.spec("alpha", 6 * MB))
    dlg._on_download()
    _until(lambda: dlg._download is not None and dlg._download.done > MB)
    _until(lambda: "waiting for the server" in dlg._line.text())
    dlg._btn_cancel.click()
    _until(lambda: not dlg._working() and dlg._btn_again.isVisible())


def test_a_finished_download_leaves_no_cycle(
    hub: SlowHub, window: Callable[..., md.ModelsDialog]
) -> None:
    """Gone with its last reference, in this thread, and not at some later clean up
    in the thread of the next download."""
    dlg = window(hub.spec("alpha", MB))
    dlg._on_download()
    _until(lambda: not dlg._working() and dlg._btn_download.isEnabled())
    old = weakref.ref(dlg._download)
    gc.disable()
    try:
        dlg._download = dlg._worker = None
        assert old() is None
    finally:
        gc.enable()


def test_the_part_already_here_is_no_speed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr(md.time, "monotonic", lambda: now[0])
    d = md._Download([], [], mm.CacheDirs.from_root(tmp_path))
    d.start_model("alpha")
    d.follow.resumed_at = 500 * MB  # set in the other thread, before the window hears of it
    for done in (0, 500 * MB, 501 * MB, 502 * MB):
        d.note(done, 1000 * MB)
        now[0] += 1.0
    assert d.speed() == pytest.approx(MB)


def test_time_left_in_words() -> None:
    assert md._time_left(20) == "less than a minute left"
    assert md._time_left(170) == "about 3 min left"
    assert md._time_left(4800) == "about 1 h 20 min left"
    assert md._of(1_230_000_000, 3_744_990_496) == "1.2 of 3.7 GB"
