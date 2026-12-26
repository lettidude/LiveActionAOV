"""The SAM 3.1 check of suggested names, with a stand-in for SAM 3.1."""

from __future__ import annotations

import inspect
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from live_action_aov.core.suggest_names import CannotCheckError, StoppedError
from live_action_aov.passes.matte import sam31_bridge, sam31_names, sam31_names_worker

FRAME = np.zeros((36, 64, 3), np.uint8)
JOBS = [([FRAME, FRAME], ["person", "ghost"]), ([FRAME], ["fan"])]

_WORKER = """
import json, sys, time, pathlib
jobs = json.loads(pathlib.Path(sys.argv[1]).read_text())
print("loading", flush=True)
for j, job in enumerate(jobs):
    for i, d in enumerate(job["frames"]):
        assert (pathlib.Path(d) / "00000.jpg").is_file()
        print("@@" + json.dumps({"job": j, "seen": i + 1, "found": job["names"][:1]}), flush=True)
"""


@pytest.fixture
def ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sam31_bridge, "available", lambda params=None: (True, sys.executable))
    monkeypatch.setattr(sam31_names, "free_commit_gb", lambda: 64.0)
    monkeypatch.setenv("LAOV_WORK_ROOT", str(tmp_path / "work"))
    monkeypatch.delenv("LAOV_DEVICE", raising=False)

    def worker(code: str) -> None:
        f = tmp_path / "worker.py"
        f.write_text(code, encoding="utf-8")
        monkeypatch.setattr(sam31_names, "WORKER", f)

    worker(_WORKER)
    return worker


def _left(tmp_path: Path) -> list[Path]:
    return list((tmp_path / "work").glob("*"))


def test_counts_come_frame_by_frame(ready: Any, tmp_path: Path) -> None:
    got: list[Any] = []
    sam31_names.check_names(JOBS, threading.Event(), lambda *a: got.append(a))
    person, fan = frozenset({"person"}), frozenset({"fan"})
    assert got == [(0, 1, person), (0, 2, person), (1, 1, fan)]
    assert _left(tmp_path) == []


@pytest.mark.parametrize(
    ("code", "says"),
    [
        ("import sys; sys.exit(3)", "NVIDIA"),
        ("import sys; sys.exit(4)", "card is too full"),
        ("raise SystemError('x')", "log says why"),
    ],
)
def test_a_worker_that_cannot(ready: Any, tmp_path: Path, code: str, says: str) -> None:
    ready(code)
    with pytest.raises(CannotCheckError, match=says):
        sam31_names.check_names(JOBS, threading.Event(), lambda *a: None)
    assert _left(tmp_path) == []


def test_stop_ends_the_worker(ready: Any, tmp_path: Path) -> None:
    ready("import time; time.sleep(30)")
    stop = threading.Event()
    threading.Timer(0.5, stop.set).start()
    t = time.time()
    with pytest.raises(StoppedError):
        sam31_names.check_names(JOBS, stop, lambda *a: None)
    assert time.time() - t < 8 and _left(tmp_path) == []


def test_low_memory_before_and_during(ready: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sam31_names, "free_commit_gb", lambda: 10.0)
    with pytest.raises(CannotCheckError, match="Not enough free memory"):
        sam31_names.check_names(JOBS, threading.Event(), lambda *a: None)
    ready("import time; time.sleep(30)")
    left = iter([64.0, 30.0])
    monkeypatch.setattr(sam31_names, "free_commit_gb", lambda: next(left, 1.0))
    with pytest.raises(CannotCheckError, match="ran low on memory"):
        sam31_names.check_names(JOBS, threading.Event(), lambda *a: None)


def test_not_installed_or_no_card(ready: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAOV_DEVICE", "cpu")
    with pytest.raises(CannotCheckError, match="NVIDIA"):
        sam31_names.check_names(JOBS, threading.Event(), lambda *a: None)
    monkeypatch.setattr(sam31_bridge, "available", lambda params=None: (False, "no"))
    with pytest.raises(CannotCheckError, match="not installed"):
        sam31_names.check_names(JOBS, threading.Event(), lambda *a: None)


def test_the_worker_asks_every_name_on_every_frame() -> None:
    asked: list[Any] = []

    class Pred:
        def handle_request(self, r: dict[str, Any]) -> dict[str, Any]:
            asked.append((r["type"], r.get("text")))
            if r["type"] == "start_session":
                return {"session_id": "s"}
            hit = r.get("text") == "person"
            return {"outputs": {"out_binary_masks": np.zeros((int(hit), 4, 4))}}

    lines: list[str] = []
    sam31_names_worker.look(
        Pred(),
        [{"frames": ["a", "b"], "names": ["person", "ghost"]}],
        lambda line, flush: lines.append(line),
    )
    assert lines == [
        '@@{"job": 0, "seen": 1, "found": ["person"]}',
        '@@{"job": 0, "seen": 2, "found": ["person"]}',
    ]
    assert [t for t, _ in asked].count("close_session") == 2
    assert [n for t, n in asked if t == "add_prompt"] == ["person", "ghost"] * 2


def test_the_worker_ends_when_the_app_is_gone(tmp_path: Path) -> None:
    folder = tmp_path / "w"
    folder.mkdir()
    src = Path(sam31_names_worker.__file__).read_text(encoding="utf-8")
    (folder / "sam31_names_worker.py").write_text(src, encoding="utf-8")
    code = (
        "import sys, time, threading; sys.path.insert(0, sys.argv[1]);"
        "import sam31_names_worker as w;"
        "threading.Thread(target=w._stop_with, args=(int(sys.argv[2]),), daemon=True).start();"
        "time.sleep(30)"
    )
    app = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    worker = subprocess.Popen([sys.executable, "-c", code, str(folder), str(app.pid)])
    time.sleep(1.5)
    assert worker.poll() is None
    app.kill()
    app.wait()  # on Linux a killed program keeps its number until its parent collects it
    assert worker.wait(timeout=15) == 1


def test_the_worker_does_not_wait_on_stdin() -> None:
    """A thread reading stdin blocks torch's DLLs on Windows for good."""
    assert "stdin" not in inspect.getsource(sam31_names_worker.main)
    assert "stdin=subprocess.DEVNULL" in inspect.getsource(sam31_names._run)
