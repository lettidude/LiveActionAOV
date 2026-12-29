"""`core.child`: a child process of a pass ends at once, with its own
children, when the artist skips or cancels - and nothing else does."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("psutil")

from live_action_aov.core import cancel, child
from tests.support.hanging_pass import _CHILD, alive, pids

HANG = [sys.executable, "-c", _CHILD]


def _in_thread(
    token: cancel.CancelToken, cmd: list[str], out: dict, **kw: object
) -> threading.Thread:
    def go() -> None:
        with cancel.running(token), token.step("camera"):
            try:
                out["done"] = child.run(cmd, **kw)  # type: ignore[arg-type]
            except BaseException as e:
                out["raised"] = e

    t = threading.Thread(target=go)
    t.start()
    return t


@pytest.mark.parametrize("how", ["skip_step", "skip_shot", "cancel"])
def test_the_whole_tree_ends_within_two_seconds(tmp_path: Path, how: str) -> None:
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        token, out = cancel.CancelToken(), {}
        t = _in_thread(token, [*HANG, str(tmp_path / "p")], out)
        found = pids(tmp_path / "p")
        assert len(alive(found)) == 2
        t0 = time.monotonic()
        getattr(token, how)()
        t.join(10)
        assert time.monotonic() - t0 < 2.0
        assert isinstance(out["raised"], cancel.StepStopped)
        assert not alive(found)
        assert other.poll() is None  # not ours to end
    finally:
        other.kill()
        other.wait()


def test_a_stop_is_not_an_error_a_fallback_could_catch() -> None:
    assert not issubclass(cancel.StepStopped, Exception)


def test_without_a_token_it_is_subprocess_run(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: calls.append((a, k)) or "same")
    assert child.run(["x"], capture_output=True, text=True, timeout=3, check=False) == "same"
    assert calls == [((["x"],), dict(capture_output=True, text=True, timeout=3, check=False))]


def test_with_a_token_the_result_is_the_same() -> None:
    cmd = [sys.executable, "-c", "import sys; print('a'); print('b', file=sys.stderr); sys.exit(3)"]
    want = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out: dict = {}
    _in_thread(cancel.CancelToken(), cmd, out, capture_output=True, text=True).join(30)
    got = out["done"]
    assert (got.returncode, got.stdout, got.stderr) == (3, want.stdout, want.stderr)
    _in_thread(cancel.CancelToken(), cmd, out, capture_output=True, check=True).join(30)
    assert isinstance(out["raised"], subprocess.CalledProcessError)


def test_the_time_limit_ends_the_tree_too(tmp_path: Path) -> None:
    out: dict = {}
    t = _in_thread(cancel.CancelToken(), [*HANG, str(tmp_path / "p")], out, timeout=3.0)
    found = pids(tmp_path / "p")
    t.join(15)
    assert isinstance(out["raised"], subprocess.TimeoutExpired)
    assert not alive(found)
