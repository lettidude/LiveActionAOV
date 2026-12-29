"""ComfyUI in the GUI: the light, the launch banner, the question before Run,
the notice at the end and the mark in the shot list."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication, QRadioButton, QScrollBar, QWidget

from live_action_aov.gui import comfy_dialog, comfy_status, main_window
from live_action_aov.gui.comfy_status import DOWN, INCOMPLETE, READY, STARTING, ComfyMonitor
from live_action_aov.gui.main_window import MainWindow, run_mark
from live_action_aov.gui.run_summary import ShotOutcome, headline, summary_html
from live_action_aov.gui.shot_list import _format_item_label, _format_item_tooltip
from live_action_aov.gui.shot_state import ClickInstance, ShotState
from live_action_aov.gui.submit_worker import PassIssue, SubmitResult


def _shot(name: str = "sh010", **kw: object) -> ShotState:
    base: dict[str, object] = dict(
        name=name,
        folder=Path("A:/plates") / name,
        sequence_pattern=f"{name}.####.exr",
        frame_range=(1001, 1010),
        resolution=(1920, 1080),
        enabled_models=["sam3_matte_on"],
    )
    base.update(kw)
    return ShotState(**base)  # type: ignore[arg-type]


@pytest.fixture
def server() -> Iterator[str]:
    """Something that answers like a ComfyUI, on a spare port."""

    class H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *_a: object) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


# --- who needs it ----------------------------------------------------------


def test_who_asks_for_ltx() -> None:
    assert comfy_status.wants_ltx(_shot())
    assert not comfy_status.wants_ltx(_shot(default_engine="vitmatte"))
    assert not comfy_status.wants_ltx(_shot(enabled_models=["flow"]))
    pinned = ClickInstance(name="arm", seed_frame=1001, refiner="ltx")
    assert comfy_status.wants_ltx(_shot(default_engine="vitmatte", click_instances=[pinned]))
    # At launch: no shot yet, the default engine decides.
    assert comfy_status.ltx_is_the_choice([], "ltx_whole")
    assert not comfy_status.ltx_is_the_choice([], "vitmatte")
    assert comfy_status.ltx_is_the_choice([_shot(enabled_models=[])], "ltx_whole")
    assert not comfy_status.ltx_is_the_choice([_shot(enabled_models=["flow"])], "ltx_whole")


def test_this_machine() -> None:
    for url in ("http://127.0.0.1:8188", "http://localhost:9000", "127.0.0.1:8188"):
        assert comfy_status.is_this_machine(url)
    assert not comfy_status.is_this_machine("http://render01:8188")


def test_ping(server: str, dead_url: str) -> None:
    assert comfy_status.ping(server) == (True, "")
    ok, why = comfy_status.ping(dead_url)
    assert not ok and dead_url in why


# --- the monitor -----------------------------------------------------------


def test_monitor_states(window: MainWindow, server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    mon = ComfyMonitor()
    assert not mon.check_now() and mon.state == DOWN and "nothing is running" in mon.message
    monkeypatch.setattr(comfy_dialog, "comfy_url", lambda: server)
    monkeypatch.setattr(comfy_dialog, "check", lambda url=None: (False, "missing: a LoRA"))
    assert not mon.check_now() and mon.state == INCOMPLETE
    monkeypatch.setattr(comfy_dialog, "check", lambda url=None: (True, "ready"))
    assert mon.check_now() and mon.state == READY
    # One missed answer of a busy server does not turn the light red.
    mon._on_answer(server, False, False, "timed out")
    assert mon.state == READY
    mon._on_answer(server, False, False, "timed out")
    assert mon.state == DOWN


def test_start_uses_only_the_artists_launcher(
    window: MainWindow, server: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[Path] = []
    monkeypatch.setattr(comfy_status, "start_comfyui", ran.append)
    monkeypatch.setattr(ComfyMonitor, "poll", lambda self: None)
    mon = ComfyMonitor()
    assert "Choose the file" in mon.start() and ran == []
    bat = tmp_path / "run_comfy.bat"
    bat.touch()
    monkeypatch.setattr(comfy_dialog, "start_file", lambda: bat)
    assert mon.start() == "" and ran == [bat] and mon.state == STARTING
    # Not up yet: still starting, not "off".
    mon._on_answer(comfy_dialog.comfy_url(), False, False, "refused")
    assert mon.state == STARTING
    # Already running, or on another machine: never started from here.
    monkeypatch.setattr(comfy_dialog, "comfy_url", lambda: server)
    assert mon.start() == "" and ran == [bat]
    monkeypatch.setattr(comfy_dialog, "comfy_url", lambda: "http://render01:8188")
    assert "another machine" in mon.start() and ran == [bat]


# --- light + banner --------------------------------------------------------


def test_banner_at_launch_and_use_vitmatte(window: MainWindow) -> None:
    assert window._comfy_banner.isHidden()  # not asked yet: say nothing
    window._comfy.check_now()
    assert not window._comfy_banner.isHidden()
    assert "ComfyUI off" in window._comfy_light.text()
    assert not window._comfy_start_btn.isHidden()

    pinned = ClickInstance(name="arm", seed_frame=1001, refiner="ltx")
    shot = _shot(click_instances=[pinned])
    window._registry.add(shot)
    window._use_vitmatte()
    assert shot.default_engine == "vitmatte" and pinned.refiner == "vitmatte"
    assert window._comfy_banner.isHidden()
    late = _shot("sh020")
    window._registry.add(late)  # added later: the same choice
    assert late.default_engine == "vitmatte"
    window._adopt_loaded_shots([_shot("sh030")], [], "x")  # a session keeps its own
    assert window._registry.shots()[-1].default_engine == "ltx_whole"
    assert not window._comfy_banner.isHidden()


def test_banner_hidden_until_it_goes_away_again(window: MainWindow) -> None:
    window._comfy.check_now()
    window._dismiss_comfy_banner()
    assert window._comfy_banner.isHidden()
    window._comfy._set(READY, "ready")
    assert "ComfyUI ready" in window._comfy_light.text()
    window._comfy._set(DOWN, "gone")
    assert not window._comfy_banner.isHidden()


@pytest.mark.parametrize("size", [(900, 560), (1200, 720)])
def test_banner_moves_no_control(window: MainWindow, size: tuple[int, int]) -> None:
    """It hides when a pass is picked: the next click must land where it was aimed."""
    window._registry.add(_shot())
    window.resize(*size)
    window.show()
    window._comfy.check_now()
    app = QApplication.instance()
    assert app is not None
    app.processEvents()
    bars = [s for s in window._inspector.findChildren(QScrollBar) if s.isVisible()]
    for bar in bars:  # scrolled to the end is where a taller list would jump
        bar.setValue(bar.maximum())
    app.processEvents()

    def places() -> dict[QWidget, tuple[int, int]]:
        found: dict[QWidget, tuple[int, int]] = {}
        for w in window.findChildren(QWidget):
            kept = w is not window._viewport._canvas and not window._comfy_banner.isAncestorOf(w)
            if kept and w is not window._comfy_banner and w.isVisible():
                at = w.mapTo(window, QPoint(0, 0))
                found[w] = (at.x(), at.y())
        return found

    assert window._comfy_banner.isVisible()
    shown = places()
    assert any(isinstance(w, QRadioButton) and w.text() == "RAFT" for w in shown)
    window._dismiss_comfy_banner()
    app.processEvents()
    assert not window._comfy_banner.isVisible()
    assert places() == shown


# --- before Run ------------------------------------------------------------


def test_question_before_run(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[tuple[str, list[str], bool]] = []
    answers = ["cancel"]

    def ask(_p: object, why: str, shots: list[str], can_start: bool) -> str:
        asked.append((why, shots, can_start))
        return answers.pop(0)

    submitted: list[ShotState] = []
    monkeypatch.setattr(main_window, "ask_ltx", ask)
    monkeypatch.setattr(main_window, "check_setup", lambda jobs: [])
    monkeypatch.setattr(window._submit_worker, "submit", lambda s, skip: submitted.append(s))
    ltx, other = _shot(), _shot("sh020", default_engine="vitmatte")
    window._registry.add(ltx)
    window._registry.add(other)
    window._on_submit_clicked()
    assert submitted == [] and ltx.status == "new"
    assert asked[0][1:] == (["sh010"], True) and "not reachable" in asked[0][0]

    answers[:] = ["continue"]
    window._on_submit_clicked()
    assert submitted == [ltx]
    assert ltx.default_engine == "ltx_whole"  # the choice of the shot is untouched


def test_start_then_run(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_window, "ask_ltx", lambda *_a: "start")
    monkeypatch.setattr(window, "_start_comfy", lambda: True)
    ready = [False]
    monkeypatch.setattr(main_window, "wait_for_comfy", lambda *_a: ready.__setitem__(0, True))
    monkeypatch.setattr(window._comfy, "check_now", lambda: ready[0])
    assert window._check_ltx([_shot()])


def test_no_question_without_ltx(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_window, "ask_ltx", lambda *_a: pytest.fail("asked"))
    assert window._check_ltx([_shot(default_engine="vitmatte")])


# --- after the run ---------------------------------------------------------

_FELL = PassIssue("ltx_alpha_refiner", "fell_back", "used vitmatte, not ltx", "ComfyUI <off>")
_FAILED = PassIssue("marigold_v2_albedo", "failed", "failed", "no weights")
_ROUTE = PassIssue("camera_pycolmap", "fell_back", "used nodal, not sfm", "pan", expected=True)


def test_run_mark_and_row() -> None:
    assert run_mark(()) == run_mark((_ROUTE,)) == ""
    assert run_mark((_FELL,)) == "fallback" and run_mark((_FELL, _FAILED)) == "failed"
    s = _shot()
    s.status = "done"
    assert _format_item_label(s) == f"✓ {s.name}   (10 fr)   done"
    s.last_run_mark, s.last_pass_issues = "fallback", [_FELL.line()]
    label = _format_item_label(s)
    assert label.startswith(f"⚠ {s.name}") and label.endswith("done, fallback used")
    assert "LTX Alpha mattes: used vitmatte, not ltx - ComfyUI &lt;off&gt;" in (
        _format_item_tooltip(s)
    )


def test_summary_text() -> None:
    out = [
        ShotOutcome("sh010", (_FELL, _ROUTE)),
        ShotOutcome("sh020", (_ROUTE,)),
        ShotOutcome("sh030", (), "ValueError: x"),
    ]
    assert [o.needs_a_look for o in out] == [True, False, True]
    assert headline(out) == "1 shot failed, 1 pass used another engine"
    text = summary_html(out)
    assert "sh010" in text and "sh020" not in text and "ValueError" in text
    assert "&lt;off&gt;" in text and "used nodal" in text


def test_end_of_batch_notice(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    shown: list[list[ShotOutcome]] = []

    class Dlg:
        def __init__(self, outcomes: list[ShotOutcome], _parent: object) -> None:
            shown.append(outcomes)

        def show(self) -> None:
            pass

    monkeypatch.setattr(main_window, "RunSummaryDialog", Dlg)
    monkeypatch.setattr(window._submit_worker, "submit", lambda s, skip: None)
    a, b = _shot("a"), _shot("b")
    for s in (a, b):
        window._registry.add(s)

    def batch(first: tuple[PassIssue, ...]) -> None:
        window._outcomes = []
        window._batch_seen = {id(a), id(b)}
        window._queue = [a, b]
        window._start_next_in_queue()
        for s, issues in ((a, first), (b, ())):
            window._on_submit_finished(SubmitResult(id(s), True, None, None, issues=issues))

    batch((_FELL,))
    assert len(shown) == 1 and [o.shot for o in shown[0]] == ["a", "b"]
    assert a.last_run_mark == "fallback" and b.last_run_mark == ""
    batch(())  # nothing to say: no window, and the old mark is gone
    assert len(shown) == 1 and a.last_run_mark == ""
