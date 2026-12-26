"""Skip inside the real passes: COLMAP and SAM 3.1 end with their children and
no fallback starts, LTX ends our own ComfyUI job and no other, and a pass in
this process stops at its next frame."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("psutil")

from live_action_aov.core import cancel
from live_action_aov.passes.camera import pycolmap_track as cam
from live_action_aov.passes.matte import sam31_bridge
from live_action_aov.passes.matte.ltx_alpha import LTXAlphaRefinerPass
from tests.support import hanging_pass as hp


class _Reader:
    def read_frame(self, f: int) -> tuple[np.ndarray, dict[str, Any]]:
        return np.random.default_rng(f).random((48, 64, 3), np.float32), {}


def _stopped(work: Callable[[], object], when: Callable[[], object], skip: str) -> float:
    """Run `work` as a step, skip it once `when()` returns; seconds to the end."""
    token, out = cancel.CancelToken(), {}

    def go() -> None:
        with cancel.running(token):
            try:
                with token.step("x"):
                    work()
            except BaseException as e:
                out["raised"] = e

    t = threading.Thread(target=go)
    t.start()
    when()
    t0 = time.monotonic()
    getattr(token, skip)()
    t.join(20)
    assert isinstance(out.get("raised"), cancel.StepStopped), out
    return time.monotonic() - t0


@pytest.mark.parametrize("skip", ["skip_step", "skip_shot", "cancel"])
def test_the_camera_ends_and_no_fallback_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skip: str
) -> None:
    pytest.importorskip("pycolmap")
    pids = tmp_path / "pids"
    real = subprocess.Popen

    def hang(cmd: list[str], **kw: Any) -> subprocess.Popen:
        return real([sys.executable, "-c", hp._CHILD, str(pids)], **kw)

    monkeypatch.setattr(cam.subprocess, "Popen", hang)
    p = cam.PyColmapCameraPass()
    tried: list[str] = []
    for name in ("_solve_nodal", "_solve_pnp"):
        monkeypatch.setattr(p, name, lambda *a, _n=name, **k: tried.append(_n))
    found: list[int] = []
    took = _stopped(
        lambda: p.run_shot(_Reader(), (1, 4)), lambda: found.extend(hp.pids(pids)), skip
    )
    assert took < 2.0 and not hp.alive(found) and not tried
    assert p._workdir is None  # its frames are gone


def test_what_the_camera_says() -> None:
    four = {"mapping_attempts": 4}
    say = cam.colmap_stage
    assert say("Camera solve: extracting features on 9 frames at 8x8, 2 threads", four) == (
        "finding points"
    )
    assert say("Camera solve: matching (sequential)", four) == "matching frames"
    assert say("Camera solve: mapping", four) == "solving, try 1 of 4"
    line = "Camera solve: mapping seed 0 covered 3/90 frames, retrying"
    assert say(line, four) == "solving, try 2 of 4"
    locked = {**four, "focal_fixed": True}
    assert say("Camera solve: mapping (focal locked to the lens)", locked) == (
        "solving, try 1 of 4, lens locked"
    )
    assert say("Camera solve: 80/90 frames registered", four) == ""


def test_when_the_camera_is_called_slow() -> None:
    assert cam._SLOW_BASE_S + 96 * cam._SLOW_PER_FRAME_S == 780.0  # 13 min


def test_sam31_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pids = tmp_path / "pids"
    worker = tmp_path / "worker.py"
    worker.write_text(f"import sys\nsys.argv = ['x', {str(pids)!r}]\n{hp._CHILD}", "utf-8")
    monkeypatch.setattr(sam31_bridge, "WORKER", worker)
    frames = np.zeros((2, 8, 8, 3), np.float32)
    found: list[int] = []
    took = _stopped(
        lambda: sam31_bridge.run_sam31(frames, ["person"], 0, sys.executable),
        lambda: found.extend(hp.pids(pids)),
        "skip_step",
    )
    assert took < 2.0 and not hp.alive(found)


# --- LTX in ComfyUI -----------------------------------------------------------


class _Comfy(BaseHTTPRequestHandler):
    """A ComfyUI that never finishes. `running` / `waiting`: prompt ids."""

    running: list[str] = []
    waiting: list[str] = []
    asked: list[tuple[str, Any]] = []

    def log_message(self, *a: object) -> None:
        pass

    def _send(self, body: object) -> None:
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self) -> None:
        cls = type(self)
        cls.asked.append((self.path, None))
        if self.path == "/queue":
            jobs = [[[0, p, {}, {}, []] for p in q] for q in (cls.running, cls.waiting)]
            self._send({"queue_running": jobs[0], "queue_pending": jobs[1]})
        else:
            self._send({})

    def do_POST(self) -> None:
        cls = type(self)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cls.asked.append((self.path, body))
        if self.path == "/queue":
            cls.waiting = [p for p in cls.waiting if p not in body["delete"]]
        self._send({"prompt_id": "ours"})


@pytest.fixture
def comfy() -> Iterator[str]:
    _Comfy.running, _Comfy.waiting, _Comfy.asked = [], [], []
    srv = HTTPServer(("127.0.0.1", 0), _Comfy)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()
    srv.server_close()


def _polled() -> None:
    end = time.monotonic() + 10
    while not any(p.startswith("/history") for p, _ in _Comfy.asked):
        assert time.monotonic() < end
        time.sleep(0.01)


@pytest.mark.parametrize("stop", ["skip_step", "skip_shot", "cancel"])
@pytest.mark.parametrize("ours", ["running", "waiting"])
def test_ltx_ends_our_job_only(
    comfy: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ours: str, stop: str
) -> None:
    if ours == "running":
        _Comfy.running, _Comfy.waiting = ["ours"], ["theirs"]
    else:
        _Comfy.running, _Comfy.waiting = ["theirs"], ["ours", "theirs2"]
    p = LTXAlphaRefinerPass({"comfy_url": comfy})
    monkeypatch.setattr(p, "_graph", lambda *a: {})
    took = _stopped(lambda: p._run_ltx(tmp_path, 8, 8, 1), _polled, stop)
    assert took < 2.0
    stops = [b for path, b in _Comfy.asked if path == "/interrupt"]
    assert stops == ([{"prompt_id": "ours"}] if ours == "running" else [])
    assert "ours" not in _Comfy.waiting
    assert _Comfy.waiting == (["theirs"] if ours == "running" else ["theirs2"])


# --- In this process ------------------------------------------------------------


def test_a_pass_stops_at_the_next_frame() -> None:
    seen: list[int] = []
    inside = threading.Event()

    class Slow(hp.Depth):
        def infer(self, tensor: np.ndarray) -> np.ndarray:
            seen.append(1)
            inside.set()
            time.sleep(0.2)
            return tensor

    took = _stopped(lambda: Slow({}).run_shot(_Reader(), (1, 100)), inside.wait, "skip_shot")
    assert took < 1.0 and len(seen) <= 3


def test_a_model_that_takes_the_whole_clip_stops_too() -> None:
    torch = pytest.importorskip("torch")
    net = torch.nn.Linear(2, 2)
    before = net(torch.ones(1, 2))
    cancel.stops_in(net)
    assert torch.equal(net(torch.ones(1, 2)), before)  # outside a run: as it was
    inside = threading.Event()

    def windows() -> None:
        for _ in range(500):
            net(torch.ones(1, 2))
            inside.set()
            time.sleep(0.01)

    assert _stopped(windows, inside.wait, "skip_step") < 1.0
