"""LTX gives nothing for the main subject of a window: that window is run once
more with another seed, only that subject takes the new matte, and when it does
not help the run report says so. ComfyUI is a fake that misses who it is told."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

import live_action_aov
from live_action_aov.core.cancel import CancelledError, CancelToken, StepStopped, running
from live_action_aov.core.job import Job, PassConfig, Shot
from live_action_aov.core.pass_base import License, PassType, TemporalMode, UtilityPass
from live_action_aov.core.registry import get_registry
from live_action_aov.core.run_report import RunReport, load_report
from live_action_aov.gui.submit_worker import read_run_report
from live_action_aov.io.oiio_io import HAS_OIIO
from live_action_aov.passes.matte.ltx_alpha import LTXAlphaRefinerPass

N, H, W = 12, 120, 240
#: (y0, y1, x0, x1) in the plate. Track ids: main 1, extra 2, car 3.
BOX = {"main": (20, 100, 30, 110), "extra": (40, 80, 150, 176), "car": (10, 110, 30, 140)}
SEED = int(LTXAlphaRefinerPass.DEFAULT_PARAMS["seed"])

Missed = Callable[[int, int], set[str]]  # (seed, first frame of the window) -> who


def _tracks(**who: str) -> dict[str, dict[int, Any]]:
    """SAM's artifacts for the whole shot: `main="person"` ..., each mask 3 px small."""
    hard, heroes = {}, []
    for tid, (key, label) in enumerate(who.items(), start=1):
        y0, y1, x0, x1 = BOX[key]
        st = np.zeros((N, H, W), np.uint8)
        st[:, y0 + 3 : y1 - 3, x0 + 3 : x1 - 3] = 1
        frames = list(range(1, N + 1))
        hard[tid] = {"label": label, "frames": frames, "stack": st}
        heroes.append(
            {"track_id": tid, "slot": "rgba"[tid - 1], "label": label, "score": 0.9}
            | {"frames": frames}
        )
    return {"sam3_hard_masks": {0: hard}, "sam3_instances": {0: heroes}}


PEOPLE = {"main": "person", "extra": "person"}


class _Vit:
    """The fallback: half of SAM's mask, so a test sees who took it."""

    calls: ClassVar[int] = 0

    def _refine_instance(self, plate_stack: np.ndarray, hard_stack: np.ndarray) -> np.ndarray:
        type(self).calls += 1
        return (hard_stack > 0).astype(np.float32) * 0.5


class _Ltx(LTXAlphaRefinerPass):
    name = "t_ltx"
    calls: ClassVar[list[tuple[int, int]]] = []  # (seed, first frame)
    missed: ClassVar[Missed] = staticmethod(lambda _seed, _first: set())
    who: ClassVar[tuple[str, ...]] = ("main", "extra")
    error: ClassVar[BaseException | None] = None  # raised by a second try

    def _comfy_ready(self) -> bool:
        self._comfy_ok = True
        return True

    def _free(self) -> None:
        pass

    def _vitmatte(self) -> Any:
        return _Vit()

    def _run_ltx(self, folder: Path, ww: int, wh: int, nf: int) -> np.ndarray:
        cls, seed = type(self), int(self.params["seed"])
        cls.calls.append((seed, self._first))
        if cls.error is not None and seed != SEED:
            raise cls.error
        out = np.full((nf, wh, ww), 0.1, np.float32)
        out[:, int(wh * 0.9) :, int(ww * 0.9) :] = 0.9  # a prop nobody tracks
        for key in cls.who:
            if key not in cls.missed(seed, self._first):
                y0, y1, x0, x1 = BOX[key]
                # Another seed is never the same matte to the pixel.
                level = 0.9 if seed == SEED else 0.88
                out[
                    :,
                    round(y0 * wh / H) : round(y1 * wh / H),
                    round(x0 * ww / W) : round(x1 * ww / W),
                ] = level
        return out


@pytest.fixture(autouse=True)
def _clean() -> None:
    _Ltx.calls, _Vit.calls = [], 0
    _Ltx.missed = staticmethod(lambda _seed, _first: set())
    _Ltx.who, _Ltx.error = ("main", "extra"), None


def _miss(fn: Missed) -> None:
    _Ltx.missed = staticmethod(fn)


class _Reader:
    def read_frame(self, idx: int) -> tuple[np.ndarray, dict]:
        return np.full((H, W, 3), 0.2, np.float32), {}


SMALL = {"whole_long_edge": 256, "whole_chunk": 17, "overlap": 8}


def _window(
    art: dict[str, Any],
    span: tuple[int, int] = (1, N),
    core: tuple[int, int] | None = None,
    notes: dict[str, Any] | None = None,
    **params: Any,
) -> tuple[_Ltx, dict[int, dict[str, np.ndarray]]]:
    p = _Ltx({**SMALL, **params})
    p.run_notes = {} if notes is None else notes
    p.core_range = core
    p.ingest_artifacts(art)
    return p, p.run_shot(_Reader(), frame_range=span)


def _simpler(p: _Ltx) -> list[tuple[str, tuple[int, int]]]:
    return [
        (e["object"], tuple(e["frames"])) for e in p.report_fields()["extra"].get("simpler", [])
    ]


def test_the_main_subject_gets_a_second_try_and_nobody_else_changes() -> None:
    art = _tracks(**PEOPLE)
    _miss(lambda seed, _first: {"main"} if seed == SEED else set())
    p, out = _window(art)
    seeds = [s for s, _ in _Ltx.calls]
    assert len(seeds) == 2 and seeds[0] == SEED and seeds[1] != SEED
    assert _Vit.calls == 0
    a = out[5]["matte.r"]
    assert a[60, 60] > 0.9 and a[60, 31] > 0.9  # LTX's outline, past SAM's edge
    assert out[5]["foreground.a"][60, 60] > 0.9  # and in the foreground layer
    assert out[5]["foreground.a"][115, 230] > 0.9  # with what was there before
    assert _simpler(p) == [] and p.unseen == []
    # The other person keeps the first result, to the bit.
    _, off = _window(art, whole_second_try=False)
    for f in out:
        assert np.array_equal(out[f]["matte.g"], off[f]["matte.g"])
    assert p.params["seed"] == SEED


def test_no_help_from_the_second_try_is_today_s_result_plus_a_line() -> None:
    art = _tracks(**PEOPLE)
    _miss(lambda _seed, _first: {"main"})
    p, out = _window(art, span=(3, 10), core=(5, 8))
    assert len(_Ltx.calls) == 2 and _Vit.calls == 1
    assert _simpler(p) == [("person", (5, 8))]  # the frames that are written
    _, off = _window(art, span=(3, 10), core=(5, 8), whole_second_try=False)
    for f in out:
        assert all(np.array_equal(out[f][c], off[f][c]) for c in off[f]) and out[f].keys() == (
            off[f].keys()
        )


def test_small_people_behind_get_no_second_try() -> None:
    _miss(lambda _seed, _first: {"extra"})
    p, _ = _window(_tracks(**PEOPLE))
    assert len(_Ltx.calls) == 1 and _Vit.calls == 1
    assert _simpler(p) == [] and p.unseen == ["person"]


def test_nothing_missed_nothing_changes() -> None:
    p, out = _window(_tracks(**PEOPLE))
    assert len(_Ltx.calls) == 1
    assert "simpler" not in p.report_fields()["extra"]
    assert "second_tries" not in p.report_fields()["extra"]
    _, off = _window(_tracks(**PEOPLE), whole_second_try=False)
    assert all(np.array_equal(out[f][c], off[f][c]) for f in out for c in out[f])


def test_someone_seen_in_an_earlier_window_gets_a_second_try() -> None:
    notes: dict[str, Any] = {}
    art = _tracks(**PEOPLE)
    _miss(lambda seed, first: {"extra"} if first == 5 and seed == SEED else set())
    _window(art, span=(1, 6), core=(1, 4), notes=notes)
    p, out = _window(art, span=(5, 12), core=(7, 12), notes=notes)
    assert [f for _, f in _Ltx.calls] == [1, 5, 5]
    assert out[9]["matte.g"][60, 163] > 0.9 and _Vit.calls == 0 and _simpler(p) == []


def test_a_bad_first_window_of_someone_found_later_is_said() -> None:
    """The first window cannot know that the small one is found later, and it
    is written by then: no second try, but the report gets its line."""
    notes: dict[str, Any] = {}
    art = _tracks(**PEOPLE)
    _miss(lambda _seed, first: {"extra"} if first == 1 else set())
    p1, _ = _window(art, span=(1, 6), core=(1, 4), notes=notes)
    assert len(_Ltx.calls) == 1 and _simpler(p1) == []
    p2, _ = _window(art, span=(3, 12), core=(5, 12), notes=notes)
    assert len(_Ltx.calls) == 2 and _simpler(p2) == [("person", (1, 4))]


def test_a_car_ltx_never_sees_costs_one_second_try_per_run() -> None:
    notes: dict[str, Any] = {}
    art = _tracks(car="car", extra="person")
    _Ltx.who = ("extra",)
    for span in ((1, 4), (5, 8), (9, 12)):
        p, _ = _window(art, span=span, core=span, notes=notes)
    assert [f for _, f in _Ltx.calls] == [1, 1, 5, 9]
    assert _simpler(p) == [("car", (1, 4)), ("car", (5, 8)), ("car", (9, 12))]


def test_absent_from_the_frames_of_the_window_is_not_a_problem() -> None:
    """Only in the frames of context: nothing of it is written here."""
    art = _tracks(**PEOPLE)
    art["sam3_hard_masks"][0][1]["stack"][4:] = 0  # the main one: frames 1-4
    _miss(lambda _seed, _first: {"main"})
    p, _ = _window(art, span=(3, 12), core=(5, 12))
    assert len(_Ltx.calls) == 1 and _simpler(p) == []


def test_a_second_try_that_breaks_falls_back(caplog: pytest.LogCaptureFixture) -> None:
    _miss(lambda _seed, _first: {"main"})
    _Ltx.error = RuntimeError("out of memory")
    p, out = _window(_tracks(**PEOPLE))
    assert out[5]["matte.r"][60, 60] == pytest.approx(0.5, abs=0.02)
    assert _simpler(p) == [("person", (1, N))] and "out of memory" in caplog.text
    assert out[5]["matte.g"][60, 163] > 0.9 and p.params["seed"] == SEED
    _Ltx.error = CancelledError("cancelled")
    with pytest.raises(CancelledError):
        _window(_tracks(**PEOPLE))


# --- Skip and Cancel during the second try --------------------------------------


class _Comfy(BaseHTTPRequestHandler):
    """Answers the first prompt with a matte without the main person, and never
    finishes the second one. Somebody else's job waits behind it."""

    prompts: ClassVar[int] = 0
    posts: ClassVar[list[tuple[str, Any]]] = []
    polled: ClassVar[threading.Event] = threading.Event()
    broken: ClassVar[threading.Event | None] = None  # drop the poll once it is set

    def log_message(self, *a: object) -> None:
        pass

    def _send(self, body: bytes) -> None:
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        import cv2

        cls = type(self)
        if self.path.startswith("/view"):
            img = np.full((128, 256, 3), 25, np.uint8)
            y0, y1, x0, x1 = BOX["extra"]
            img[y0 * 128 // H : y1 * 128 // H, x0 * 256 // W : x1 * 256 // W] = 230
            self._send(cv2.imencode(".png", img)[1].tobytes())
        elif self.path == "/history/p1":
            im = {"filename": "a.png", "subfolder": "", "type": "temp"}
            outputs = {"21": {"images": [im] * 17}}
            self._send(
                json.dumps({"p1": {"status": {"completed": True}, "outputs": outputs}}).encode()
            )
        elif self.path == "/queue":
            queue = {"queue_running": [[0, "p2"]], "queue_pending": [[1, "theirs"]]}
            self._send(json.dumps(queue).encode())
        else:
            cls.polled.set()
            if cls.broken is not None:
                cls.broken.wait(10)
                self.connection.close()  # ComfyUI goes away in the same moment
                return
            self._send(b"{}")

    def do_POST(self) -> None:
        cls = type(self)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cls.posts.append((self.path, body))
        if self.path == "/prompt":
            cls.prompts += 1
        self._send(json.dumps({"prompt_id": f"p{cls.prompts}"}).encode())


class _Http(_Ltx):
    """The real calls to ComfyUI, against `_Comfy`."""

    _run_ltx = LTXAlphaRefinerPass._run_ltx


@pytest.fixture
def comfy() -> Iterator[str]:
    _Comfy.prompts, _Comfy.posts, _Comfy.broken = 0, [], None
    _Comfy.polled = threading.Event()
    srv = HTTPServer(("127.0.0.1", 0), _Comfy)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()
    srv.server_close()


@pytest.mark.parametrize("connection", ["fine", "breaks"])
@pytest.mark.parametrize("stop", ["skip_step", "skip_shot", "cancel"])
def test_a_stop_in_the_second_try_ends_the_step(
    comfy: str, caplog: pytest.LogCaptureFixture, stop: str, connection: str
) -> None:
    """At once, without the ViTMatte fallback, and never as "the second try did
    not work" - also when the connection breaks in the same moment. In ComfyUI
    only our own second job is ended."""
    token = CancelToken()
    asked = threading.Event()
    if connection == "breaks":
        _Comfy.broken = asked
    p = _Http({**SMALL, "comfy_url": comfy, "send_frames": "path"})
    p.run_notes = {}
    p.ingest_artifacts(_tracks(**PEOPLE))
    at: list[float] = []

    def artist() -> None:
        assert _Comfy.polled.wait(20)
        at.append(time.monotonic())
        getattr(token, stop)()
        asked.set()

    t = threading.Thread(target=artist)
    t.start()
    with pytest.raises(StepStopped), running(token), token.step("t_ltx"):
        p.run_shot(_Reader(), frame_range=(1, N))
    t.join()
    assert time.monotonic() - at[0] < 3.0
    assert _Comfy.prompts == 2 and _Vit.calls == 0
    assert p.run_notes["tries"] == [] and "did not work" not in caplog.text
    assert p.params["seed"] == SEED
    if connection == "fine":
        ends = [b for path, b in _Comfy.posts if path in ("/interrupt", "/queue")]
        assert ends == [{"delete": ["p2"]}, {"prompt_id": "p2"}]


def test_skip_during_the_second_try_stops_the_step() -> None:
    """Not the ViTMatte fallback: the artist asked for the step to end."""
    _miss(lambda _seed, _first: {"main"})
    _Ltx.error = StepStopped("t_ltx")
    with pytest.raises(StepStopped):
        _window(_tracks(**PEOPLE))
    assert _Vit.calls == 0


# --- Through the executor: windows, the report, the flag ------------------------


class _Sam(UtilityPass):
    name = "t_sam"
    version = "0.0.1"
    license = License(spdx="MIT", commercial_use=True, notes="Test-only")
    pass_type = PassType.SEMANTIC
    temporal_mode = TemporalMode.VIDEO_CLIP
    provides_artifacts = ["sam3_hard_masks", "sam3_instances"]

    def preprocess(self, frames: np.ndarray) -> np.ndarray:
        return frames

    def infer(self, tensor: np.ndarray) -> np.ndarray:
        return tensor

    def postprocess(self, tensor: np.ndarray) -> dict[str, np.ndarray]:
        return {}

    def run_shot(self, reader: Any, frame_range: tuple[int, int]) -> dict:
        return {}

    def emit_artifacts(self) -> dict[str, dict[int, Any]]:
        return _tracks(**PEOPLE)


@pytest.fixture(scope="module")
def plate(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.fixtures.generate_test_plate import generate

    folder = tmp_path_factory.mktemp("second_try_plate")
    generate(folder, frame_count=N, width=W, height=H)
    return folder


def _run(plate: Path, out: Path, window: int | None, **params: Any) -> tuple[Job, RunReport]:
    for cls in (_Sam, _Ltx):
        get_registry().register_pass(cls.name, cls)
    shot = Shot(
        name="sh",
        folder=plate,
        output_dir=out,
        sequence_pattern="test_plate.####.exr",
        frame_range=(1, N),
        resolution=(W, H),
        pixel_aspect=1.0,
        colorspace="acescg",
        passes_enabled=["t_sam", "t_ltx"],
        window_frames=window,
        window_overlap=2,
    )
    passes = [PassConfig(name="t_sam"), PassConfig(name="t_ltx", params={**SMALL, **params})]
    job = Job(shot=shot, passes=passes)
    live_action_aov.run(job)
    return job, load_report(Path(job.shot.sidecars["run_report"]))


@pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")
def test_one_plain_line_in_the_report_and_on_the_shot(plate: Path, tmp_path: Path) -> None:
    """Windows 1-4, 5-8, 9-12: the middle one stays empty, as on a real shot."""
    _miss(lambda _seed, first: {"main"} if first == 3 else set())
    job, rep = _run(plate, tmp_path, 4)
    assert [f for _, f in _Ltx.calls] == [1, 3, 3, 7]
    line = "frames 5-8: simpler matte for person"
    assert [n.reason for n in rep.needs_human] == [line]
    assert rep.needs_human[0].kind == "simpler_matte"
    assert read_run_report(job.shot)[1] == (line,)  # the flag and the tooltip of the shot
    assert [p.status for p in rep.passes] == ["ran", "ran"]


@pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")
def test_neighbouring_windows_are_one_line(plate: Path, tmp_path: Path) -> None:
    _miss(lambda _seed, first: {"main"} if first in (1, 3) else set())
    _, rep = _run(plate, tmp_path, 4)
    assert [n.reason for n in rep.needs_human] == ["frames 1-8: simpler matte for person"]


@pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")
def test_a_second_try_that_helps_leaves_no_flag(plate: Path, tmp_path: Path) -> None:
    _miss(lambda seed, first: {"main"} if first == 3 and seed == SEED else set())
    _, rep = _run(plate, tmp_path, 4)
    assert rep.needs_human == []
    ltx = next(p for p in rep.passes if p.name == "t_ltx")
    assert ltx.extra["second_tries"] == [{"frames": [5, 8], "object": "person", "helped": True}]


@pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")
def test_a_clip_in_one_go_works_the_same(plate: Path, tmp_path: Path) -> None:
    _miss(lambda _seed, _first: {"main"})
    _, rep = _run(plate, tmp_path, None)
    assert len(_Ltx.calls) == 2
    assert [n.reason for n in rep.needs_human] == ["frames 1-12: simpler matte for person"]
    _Ltx.calls = []
    _, off = _run(plate, tmp_path, None, whole_second_try=False)
    assert len(_Ltx.calls) == 1
    assert [n.reason for n in off.needs_human] == ["frames 1-12: simpler matte for person"]
