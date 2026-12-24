"""Suggest names, without a real model: the list, the names field, the frames,
Ollama over HTTP and the order of the two models."""

from __future__ import annotations

import http.server
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from live_action_aov.core import suggest_names as sn


@pytest.fixture(autouse=True)
def _plenty_of_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sn, "free_commit_gb", lambda: 64.0)


# --- the list ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("said", "shown"),
    [
        ("Cactus", "cactus"),
        ("the white shirts", "shirt"),
        ("People", "person"),
        ("string lights", "string light"),
        ("Lights", "light"),
        ("green screen", "green screen"),
        ("green car", "car"),
        ("knives", "knife"),
        ("glasses", "glasses"),
        ("123", ""),
    ],
)
def test_clean(said: str, shown: str) -> None:
    assert sn.clean(said) == shown


def test_merge_puts_things_first_and_keeps_few_clothes() -> None:
    got = sn.merge(
        [["person", "shirt", "vest", "pants", "ring", "arm", "hair", "logo", "log", "sky"]]
    )
    assert got == ["person", "log", "sky", "shirt", "vest", "arm", "logo"]
    # Nobody in the picture: the shirt or the ring can be the product.
    assert sn.merge([["ring", "shirt", "bottle"]]) == ["ring", "shirt", "bottle"]
    assert sn.merge([["light"], ["string lights"]]) == ["string light"]
    assert sn.merge([["a rod"], ["fishing rod"]]) == ["rod"]
    assert sn.merge([[f"thing{c}" for c in "abcdefghij"]]) == [f"thing{c}" for c in "abcdefgh"]
    assert sn.merge([[], []]) == []


def test_the_same_thing_is_suggested_once() -> None:
    assert sn.merge([["person", "tree", "trunk"], ["branch", "tree"]]) == ["tree", "person"]
    assert sn.merge([["person", "trunk"]]) == ["person", "trunk"]


def test_the_field_keeps_what_the_artist_typed() -> None:
    typed = "Red Car,  my dog , "
    assert sn.add_name(typed, "donkey") == "Red Car,  my dog, donkey"
    assert sn.add_name("People, Donkeys", "donkey") == "People, Donkeys"
    assert sn.add_name("", "donkey") == "donkey"
    assert sn.remove_name("Red Car,  my dog, donkey", "donkey") == "Red Car,  my dog"
    assert sn.remove_name("donkey", "donkey") == ""
    assert sn.is_listed("Red Cars", "red car") and not sn.is_listed("red car", "car")
    assert sn.means_the_same("people, dog", "person") and not sn.is_listed("people", "person")
    assert not sn.means_the_same("", "person")


# --- the frames ---------------------------------------------------------------


def _plate(folder: Path, n: int, size: tuple[int, int] = (64, 36), bright: int = -1) -> sn.Plate:
    from live_action_aov.io.oiio_io import write_exr

    w, h = size
    for i in range(n):
        px = np.full((h, w, 3), 0.18, np.float32)
        px[:, : w // 2] = 0.02
        if i == bright:
            px[:] = 4.0
        write_exr(folder / f"p.{1001 + i}.exr", px, channel_names=["R", "G", "B"])
    return sn.Plate("p", folder, "p.####.exr", (1001, 1000 + n), "lin_rec709", 0.0)


def test_frames_first_middle_last_and_the_odd_one(tmp_path: Path) -> None:
    got = sn.pick_frames(_plate(tmp_path, 12, bright=3))
    assert len(got) == sn.N_FRAMES
    assert got[0].shape == (36, 64, 3) and got[0].dtype == np.uint8
    assert sorted(int(f.mean()) for f in got)[-1] > got[0].mean() + 40  # the bright one is in


def test_short_shots_and_crop_and_squeeze(tmp_path: Path) -> None:
    plate = _plate(tmp_path, 2)
    assert len(sn.pick_frames(plate)) == 2
    one = sn.Plate("p", tmp_path, "p.####.exr", (1002, 1002), "lin_rec709", 0.0, (32, 0, 32, 20))
    (frame,) = sn.pick_frames(one)
    assert frame.shape == (20, 32, 3)
    assert int(frame.min()) == int(frame.max())  # only the bright half
    wide = sn.Plate("p", tmp_path, "p.####.exr", (1001, 1001), "lin_rec709", 0.0, None, 2.0)
    assert sn.pick_frames(wide)[0].shape == (18, 64, 3)


# --- Ollama --------------------------------------------------------------------


class _Ollama(http.server.BaseHTTPRequestHandler):
    tags: list[dict[str, Any]] = []
    answer: Any = '{"names": ["donkey"]}'
    wait = 0.0
    loaded: list[str] = []
    asked: list[tuple[str, dict[str, Any]]] = []

    def log_message(self, *_a: object) -> None: ...

    def _send(self, body: object, code: int = 200) -> None:
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/api/ps":
            self._send({"models": [{"name": n} for n in self.loaded]})
        else:
            self._send({"models": self.tags})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.asked.append((self.path, body))
        if self.path == "/api/generate":
            self.loaded.clear()
            return self._send({})
        time.sleep(self.wait)
        try:
            self._send({"message": {"content": self.answer}})
        except OSError:
            pass


@pytest.fixture
def ollama() -> Iterator[type[_Ollama]]:
    class Handler(_Ollama):
        tags = [{"name": sn.OllamaNamer.model}]
        loaded = [sn.OllamaNamer.model]
        asked: list[tuple[str, dict[str, Any]]] = []

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    Handler.port = srv.server_port  # type: ignore[attr-defined]
    yield Handler
    srv.shutdown()
    srv.server_close()


FRAME = np.zeros((36, 64, 3), np.uint8)


def test_ollama_names_and_unloads(ollama: Any) -> None:
    namer = sn.OllamaNamer(ollama.port)
    assert namer.problem() == ""
    assert namer.names(FRAME, threading.Event()) == ["donkey"]
    namer.unload()
    assert ollama.asked[-1] == ("/api/generate", {"model": namer.model, "keep_alive": 0})
    assert ollama.loaded == []


@pytest.mark.parametrize(
    "answer", ["not json", "{}", '{"names": "x"}', '{"names": [1, null]}', "[]"]
)
def test_a_bad_answer_is_no_names(ollama: Any, answer: str) -> None:
    ollama.answer = answer
    got = sn.OllamaNamer(ollama.port).names(FRAME, threading.Event())
    assert got in ([], ["x"])


def test_no_ollama_no_model_or_a_model_elsewhere(ollama: Any) -> None:
    ollama.tags = [{"name": "other:latest"}]
    assert "not on this machine" in sn.OllamaNamer(ollama.port).problem()
    # A cloud model under the same name would send the plate away.
    ollama.tags = [{"name": sn.OllamaNamer.model, "remote_host": "https://example.com"}]
    assert "not on this machine" in sn.OllamaNamer(ollama.port).problem()
    dead = sn.OllamaNamer(1)
    assert "not running" in dead.problem()
    dead.unload()  # nothing to unload, no error
    with pytest.raises(sn.CannotNameError):
        dead.names(FRAME, threading.Event())


def test_ollama_host_only_gives_the_port(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    class Conn:
        def __init__(self, host: str, port: int, timeout: float) -> None:
            seen.append(f"{host}:{port}")
            raise OSError

    monkeypatch.setenv("OLLAMA_HOST", "http://render-box:12345")
    monkeypatch.setattr(sn.http.client, "HTTPConnection", Conn)
    sn.OllamaNamer().problem()
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0")
    sn.OllamaNamer().problem()
    assert seen == ["127.0.0.1:12345", "127.0.0.1:11434"]


def test_stop_does_not_wait_for_the_answer(ollama: Any) -> None:
    ollama.wait = 5.0
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    t = time.time()
    with pytest.raises(sn.StoppedError):
        sn.OllamaNamer(ollama.port).names(FRAME, stop)
    assert time.time() - t < 2.5


# --- the flow --------------------------------------------------------------------


class FakeNamer:
    def __init__(self, log: list[str], answers: list[list[str]], why: str = "") -> None:
        self.log, self.answers, self.why = log, answers, why

    def problem(self) -> str:
        return self.why

    def names(self, frame: np.ndarray, stop: threading.Event) -> list[str]:
        self.log.append("name")
        return self.answers[min(self.log.count("name") - 1, len(self.answers) - 1)]

    def unload(self) -> None:
        self.log.append("unload")


@pytest.fixture
def no_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    def frames(plate: sn.Plate, stop: Any = None, lock: Any = None) -> list[np.ndarray]:
        if plate.name == "broken":
            raise OSError("no such file")
        return [FRAME, FRAME]

    monkeypatch.setattr(sn, "pick_frames", frames)


def _p(name: str) -> sn.Plate:
    return sn.Plate(name, Path("."), "p.####.exr", (1, 2), "acescg")


def test_each_model_loads_once_and_never_together(no_reading: None) -> None:
    log: list[str] = []
    states: list[tuple[int, str]] = []

    def check(jobs: Any, stop: Any, tell: Any) -> None:
        log.append("sam")
        assert [names for _f, names in jobs] == [["person", "ghost"]] * 2
        for j in range(2):
            tell(j, 1, frozenset({"person"}))
            tell(j, 2, frozenset({"person"}))

    out = sn.suggest(
        [_p("a"), _p("broken"), _p("b")],
        FakeNamer(log, [["person", "ghost"]]),
        check,
        threading.Event(),
        lambda i, r: states.append((i, r.state)),
    )
    assert log == ["name"] * 4 + ["unload", "sam"]
    assert [r.state for r in out] == ["checked", "failed", "checked"]
    assert [(s.name, s.found, s.seen) for s in out[0].names] == [("person", 2, 2), ("ghost", 0, 2)]
    # The names are shown before the check starts.
    assert states.index((0, "checking")) < states.index((0, "checked"))
    assert "no such file" in out[1].note


def test_no_check_leaves_the_names_and_says_why(no_reading: None) -> None:
    def check(jobs: Any, stop: Any, tell: Any) -> None:
        tell(0, 1, frozenset({"person"}))
        raise sn.CannotCheckError("The graphics card is too full to check the names.")

    (got,) = sn.suggest(
        [_p("a")], FakeNamer([], [["person"]]), check, threading.Event(), lambda *_: None
    )
    assert got.state == "unchecked" and "too full" in got.note
    assert [(s.name, s.seen) for s in got.names] == [("person", 0)]  # no half count


def test_nothing_seen_never_starts_sam(no_reading: None) -> None:
    def check(*_a: Any) -> None:
        raise AssertionError("SAM must not start")

    (got,) = sn.suggest(
        [_p("a")], FakeNamer([], [["background"], []]), check, threading.Event(), lambda *_: None
    )
    assert got.state == "failed" and got.names == []


def test_not_ready_or_short_of_memory(no_reading: None, monkeypatch: pytest.MonkeyPatch) -> None:
    log: list[str] = []
    with pytest.raises(sn.CannotNameError, match="not running"):
        sn.suggest([_p("a")], FakeNamer(log, [[]], "not running"), None, threading.Event(), print)  # type: ignore[arg-type]
    monkeypatch.setattr(sn, "free_commit_gb", lambda: 3.0)
    with pytest.raises(sn.CannotNameError, match="free memory"):
        sn.suggest([_p("a")], sn_namer_needing(20.0, log), None, threading.Event(), print)  # type: ignore[arg-type]
    assert log == []


def sn_namer_needing(gb: float, log: list[str]) -> FakeNamer:
    namer = FakeNamer(log, [[]])
    namer.need_commit_gb = gb  # type: ignore[attr-defined]
    return namer


def test_stop_while_naming_still_unloads(no_reading: None) -> None:
    log: list[str] = []
    stop = threading.Event()

    class Stops(FakeNamer):
        def names(self, frame: np.ndarray, stop: threading.Event) -> list[str]:
            raise sn.StoppedError

    with pytest.raises(sn.StoppedError):
        sn.suggest([_p("a")], Stops(log, []), None, stop, lambda *_: None)  # type: ignore[arg-type]
    assert log == ["unload"]
