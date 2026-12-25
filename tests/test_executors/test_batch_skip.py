"""Skip this step / Skip this shot in the executor: the step's processes end
within 2 seconds, what needs it is skipped with the reason, everything else is
written, and the report says "skipped by you", not "failed"."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("psutil")

from live_action_aov.core.cancel import CancelledError, CancelToken
from live_action_aov.core.job import Job, PassConfig, Shot
from live_action_aov.core.registry import get_registry
from live_action_aov.executors.local import LocalExecutor
from live_action_aov.gui.submit_worker import read_pass_issues, read_run_report
from live_action_aov.io.oiio_io import HAS_OIIO, read_exr
from tests.support import hanging_pass as hp

pytestmark = pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")


@pytest.fixture(autouse=True)
def _register(monkeypatch: pytest.MonkeyPatch) -> None:
    reg = get_registry()
    reg.list_passes()
    for cls in hp.ALL:
        monkeypatch.setitem(reg._passes, cls.name, cls)


def _job(plate: Path, out: Path, names: list[str], **shot: Any) -> Job:
    return Job(
        shot=Shot(
            name="bs",
            folder=plate,
            output_dir=out,
            sequence_pattern="test_plate.####.exr",
            frame_range=(1, 5),
            resolution=(640, 360),
            pixel_aspect=1.0,
            colorspace="acescg",
            passes_enabled=names,
            **shot,
        ),
        passes=[
            PassConfig(name=n, params={"pids": str(out.parent / "pids")})
            if n in ("bs_child", "bs_here")
            else PassConfig(name=n)
            for n in names
        ],
        keep_going=True,
    )


def _run_and(job: Job, pids: Path, act: Callable[[CancelToken], object]) -> dict[str, Any]:
    """Run `job`, `act` once the hanging pass is inside; what came out."""
    token = CancelToken()
    out: dict[str, Any] = {}

    def go() -> None:
        try:
            LocalExecutor().submit(job, cancel=token)
        except BaseException as e:
            out["raised"] = e
        out["ended"] = time.monotonic()

    t = threading.Thread(target=go)
    t.start()
    out["pids"] = hp.pids(pids)
    out["t0"] = time.monotonic()
    act(token)
    t.join(60)
    assert not t.is_alive()
    return out


def _report(job: Job) -> dict[str, Any]:
    data = json.loads(Path(job.shot.sidecars["run_report"]).read_text(encoding="utf-8"))
    return {**data, "by": {p["name"]: p for p in data["passes"]}}


def _files(out: Path) -> list[str]:
    return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())


NAMES = ["bs_child", "bs_needs", "bs_needs_that", "bs_depth"]


@pytest.mark.parametrize("hangs", ["bs_child", "bs_here"])
def test_skip_step(test_plate_1080p: Path, tmp_path: Path, hangs: str) -> None:
    job = _job(test_plate_1080p, tmp_path / "v001", [hangs, *NAMES[1:]])
    ended: dict[str, float] = {}

    def act(token: CancelToken) -> None:
        assert token.skip_step(hangs)
        while (i := token.step_info()) is not None and i.name == hangs:
            time.sleep(0.01)
        ended["step"] = time.monotonic()

    got = _run_and(job, tmp_path / "pids", act)
    assert "raised" not in got
    assert ended["step"] - got["t0"] < 2.0
    assert not hp.alive(got["pids"])
    assert not (tmp_path / "pids.fallback").exists()  # not taken for a failure
    assert job.shot.status == "done"
    assert len(list((tmp_path / "v001" / "passes").glob("*.exr"))) == 5  # the others

    rep = _report(job)
    by = rep["by"]
    assert by["bs_depth"]["status"] == "ran"
    assert {by[n]["status"] for n in NAMES[1:3]} | {by[hangs]["status"]} == {"skipped"}
    assert by[hangs]["reason"] == "skipped by you"
    assert by["bs_needs"]["reason"] == f"needs {hangs}, skipped by you"
    assert by["bs_needs_that"]["reason"] == "needs bs_needs, skipped by you"
    assert rep["needs_human"] == []
    assert "failed" not in rep["summary"]
    assert f"3 skipped by you ({hangs}, bs_needs, bs_needs_that)" in rep["summary"]

    issues = read_pass_issues(job.shot)
    assert len(issues) == 3 and all(i.by_user and i.status == "skipped" for i in issues)
    assert issues[0].line() == f"{hangs}: skipped by you"
    assert read_run_report(job.shot)[1] == ()
    comp = Path(job.shot.sidecars["comp"]).read_text(encoding="utf-8")
    assert "Skipped by you: " + hangs in comp and "failed" not in comp.lower()


def test_a_real_failure_is_still_a_failure(test_plate_1080p: Path, tmp_path: Path) -> None:
    class Broken(hp.NeedsIt):
        name = "bs_broken"
        requires_artifacts: list[str] = []

        def run_shot(self, reader: Any, frame_range: tuple[int, int]) -> dict:
            raise RuntimeError("no weights")

    get_registry()._passes["bs_broken"] = Broken
    try:
        names = ["bs_child", "bs_broken", "bs_needs_that", "bs_depth"]
        job = _job(test_plate_1080p, tmp_path / "v001", names)
        _run_and(job, tmp_path / "pids", lambda t: t.skip_step())
    finally:
        del get_registry()._passes["bs_broken"]
    rep = _report(job)
    assert rep["by"]["bs_broken"]["status"] == "failed"
    assert rep["by"]["bs_needs_that"]["reason"] == "needs bs_art2 (bs_broken failed)"
    assert len(rep["needs_human"]) == 2
    marks = {i.name: i.by_user for i in read_pass_issues(job.shot)}
    assert marks == {"bs_child": True, "bs_broken": False, "bs_needs_that": False}


def test_skipping_the_only_step_is_a_skipped_shot(test_plate_1080p: Path, tmp_path: Path) -> None:
    job = _job(test_plate_1080p, tmp_path / "v001", ["bs_child"])
    got = _run_and(job, tmp_path / "pids", lambda t: t.skip_step())
    assert isinstance(got["raised"], CancelledError)
    assert job.shot.status == "skipped" and _report(job)["status"] == "skipped"


@pytest.mark.parametrize("hangs", ["bs_child", "bs_here"])
def test_skip_shot(test_plate_1080p: Path, tmp_path: Path, hangs: str) -> None:
    names = ["bs_depth", hangs]
    job = _job(test_plate_1080p, tmp_path / "v001", names)
    got = _run_and(job, tmp_path / "pids", lambda t: t.skip_shot())
    assert isinstance(got["raised"], CancelledError)
    assert got["ended"] - got["t0"] < 2.0 + 1.0  # + the report
    assert not hp.alive(got["pids"])
    assert job.shot.status == "skipped"
    rep = _report(job)
    assert rep["status"] == "skipped" and rep["needs_human"] == []
    assert rep["nothing_written"] and " skipped, nothing written (1 step had" in rep["summary"]
    assert not [f for f in _files(tmp_path / "v001") if f.endswith((".tmp", ".part"))]


def test_skip_shot_while_writing_leaves_whole_files(test_plate_1080p: Path, tmp_path: Path) -> None:
    job = _job(test_plate_1080p, tmp_path / "v001", ["bs_depth"])
    token = CancelToken()

    def progress(_f: float, label: str) -> None:
        if label.startswith("Writing sidecars (2/"):
            token.skip_shot()

    with pytest.raises(CancelledError):
        LocalExecutor().submit(job, progress_callback=progress, cancel=token)
    done = sorted((tmp_path / "v001" / "passes").glob("*.exr"))
    assert len(done) == 3 and all(read_exr(p)[0].shape[0] == 360 for p in done)
    assert job.shot.status == "skipped"
    rep = _report(job)
    assert not rep["nothing_written"] and " skipped: 1 ran" in rep["summary"]


@pytest.mark.parametrize("hangs", ["bs_child", "bs_here"])
def test_cancel_ends_the_running_pass(test_plate_1080p: Path, tmp_path: Path, hangs: str) -> None:
    job = _job(test_plate_1080p, tmp_path / "v001", [hangs, "bs_depth"])
    got = _run_and(job, tmp_path / "pids", lambda t: t.cancel("Cancelled by you"))
    assert isinstance(got["raised"], CancelledError) and str(got["raised"]) == "Cancelled by you"
    assert got["ended"] - got["t0"] < 2.0 + 1.0
    assert not hp.alive(got["pids"])
    assert job.shot.status == "cancelled" and _report(job)["status"] == "cancelled"


@pytest.mark.parametrize(
    ("names", "says"),
    [
        (["bs_depth", "bs_here"], "nothing written (1 step had finished); 1 not run (bs_here); "),
        (["bs_here"], "nothing written; 1 not run (bs_here); "),
    ],
)
def test_cancel_says_that_nothing_was_written(
    test_plate_1080p: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    names: list[str],
    says: str,
) -> None:
    job = _job(test_plate_1080p, tmp_path / "v001", names)
    with caplog.at_level("INFO", logger="live_action_aov"):
        _run_and(job, tmp_path / "pids", lambda t: t.cancel("Cancelled by you"))
    rep = _report(job)
    assert all(f.startswith("logs/") for f in _files(tmp_path / "v001"))
    assert rep["nothing_written"] and f" cancelled, {says}" in rep["summary"]
    assert "Cancelled by you." in caplog.messages
    assert "checkpoint" not in caplog.text and "by user" not in caplog.text


def test_a_long_clip_in_windows(test_plate_1080p: Path, tmp_path: Path) -> None:
    """Skipped in the first window: not tried again in the next ones."""
    names = ["bs_here", "bs_depth"]
    job = _job(test_plate_1080p, tmp_path / "v001", names, window_frames=2, window_overlap=1)
    for cls in (hp.HangsHere, hp.Depth):
        cls.window_safe = True
    try:
        _run_and(job, tmp_path / "pids", lambda t: t.skip_step())
    finally:
        for cls in (hp.HangsHere, hp.Depth):
            del cls.window_safe
    assert job.shot.status == "done"
    assert len(list((tmp_path / "v001" / "passes").glob("*.exr"))) == 5
    assert _report(job)["by"]["bs_here"]["reason"] == "skipped by you"


def test_without_a_skip_nothing_changes(test_plate_1080p: Path, tmp_path: Path) -> None:
    """Same files, same report keys, same comp script with and without a token."""
    seen = []
    for sub, token in (("a", None), ("b", CancelToken())):
        out = tmp_path / sub / "v001"
        job = _job(test_plate_1080p, out, ["bs_depth"])
        LocalExecutor().submit(job, cancel=token)
        rep = _report(job)
        comp = Path(job.shot.sidecars["comp"]).read_text(encoding="utf-8")
        seen.append((_files(out), sorted(rep["passes"][0]), rep["passes"][0]["extra"], comp))
    names = [[f for f in s[0] if not f.endswith(".log")] for s in seen]
    assert names[0] == names[1] and len([f for f in names[0] if f.endswith(".exr")]) == 5
    assert seen[0][1:] == seen[1][1:]
    assert "by_user" not in json.dumps(seen[0][1:3]) and "Skipped by you" not in seen[0][3]
