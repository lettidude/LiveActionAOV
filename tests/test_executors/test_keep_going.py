"""`Job.keep_going` (what the GUI submits): one pass that fails is reported,
the others still run and are written. Off, the first failure stops the run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import live_action_aov
from live_action_aov.core.job import Job, PassConfig, Shot
from live_action_aov.core.pass_base import ChannelSpec, License, PassType, TemporalMode, UtilityPass
from live_action_aov.core.registry import get_registry
from live_action_aov.gui.submit_worker import read_pass_issues
from live_action_aov.io.channels import CH_Z
from live_action_aov.io.oiio_io import HAS_OIIO, read_exr

pytestmark = pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")


class _Base(UtilityPass):
    version = "0.0.1"
    license = License(spdx="MIT", commercial_use=True, notes="Test-only")
    pass_type = PassType.GEOMETRIC
    temporal_mode = TemporalMode.PER_FRAME

    def preprocess(self, frames: np.ndarray) -> np.ndarray:
        return frames

    def infer(self, tensor: np.ndarray) -> np.ndarray:
        return tensor

    def postprocess(self, tensor: np.ndarray) -> dict[str, np.ndarray]:
        return {}


class _Depth(_Base):
    name = "kg_depth"
    window_safe = True
    produces_channels = [ChannelSpec(name=CH_Z)]

    def postprocess(self, tensor: np.ndarray) -> dict[str, np.ndarray]:
        h, w = tensor.shape[1:3]
        return {CH_Z: np.full((h, w), 0.5, dtype=np.float32)}


class _Broken(_Base):
    name = "kg_broken"
    provides_artifacts = ["kg_art"]

    def run_shot(self, reader: Any, frame_range: tuple[int, int]) -> dict:
        raise FileNotFoundError("weights not found")


class _BadProbe(_Depth):
    name = "kg_probe"
    produces_channels = []

    def probe_clip(self, reader: Any, frame_range: tuple[int, int]) -> dict[str, Any]:
        raise RuntimeError("probe broke")


class _NeedsBroken(_Base):
    name = "kg_needs"
    requires_artifacts = ["kg_art"]


class _Empty(_Base):
    """A detector that finds nothing."""

    name = "kg_empty"
    provides_artifacts = ["kg_none"]


class _NeedsEmpty(_Base):
    name = "kg_needs_empty"
    requires_artifacts = ["kg_none"]


@pytest.fixture(autouse=True)
def _register() -> None:
    for cls in (_Depth, _Broken, _BadProbe, _NeedsBroken, _Empty, _NeedsEmpty):
        get_registry().register_pass(cls.name, cls)


def _job(plate: Path, out: Path, names: list[str], keep: bool = True, **shot: Any) -> Job:
    return Job(
        shot=Shot(
            name="kg",
            folder=plate,
            output_dir=out,
            sequence_pattern="test_plate.####.exr",
            frame_range=(1, 4),
            resolution=(640, 360),
            pixel_aspect=1.0,
            colorspace="acescg",
            passes_enabled=names,
            **shot,
        ),
        passes=[PassConfig(name=n) for n in names],
        keep_going=keep,
    )


def _statuses(job: Job) -> dict[str, str]:
    data = json.loads(Path(job.shot.sidecars["run_report"]).read_text(encoding="utf-8"))
    return {p["name"]: p["status"] for p in data["passes"]}


def _pixels(out: Path) -> list[np.ndarray]:
    return [read_exr(p)[0] for p in sorted((out / "passes").glob("*.exr"))]


def test_the_other_passes_are_kept(test_plate_1080p: Path, tmp_path: Path) -> None:
    job = _job(test_plate_1080p, tmp_path / "a", ["kg_broken", "kg_needs", "kg_depth"])
    live_action_aov.run(job)
    assert job.shot.status == "done"
    assert _statuses(job) == {"kg_broken": "failed", "kg_needs": "skipped", "kg_depth": "ran"}
    issues = {i.name: i for i in read_pass_issues(job.shot)}
    assert set(issues) == {"kg_broken", "kg_needs"}
    assert "weights not found" in issues["kg_broken"].line()
    assert "kg_broken" in issues["kg_needs"].reason
    # What is written is what a run without the broken pass writes.
    alone = _job(test_plate_1080p, tmp_path / "b", ["kg_depth"], keep=False)
    live_action_aov.run(alone)
    ours, theirs = _pixels(tmp_path / "a"), _pixels(tmp_path / "b")
    assert len(ours) == len(theirs) == 4
    assert all(np.array_equal(x, y) for x, y in zip(ours, theirs, strict=True))


def test_off_stops_at_the_first_failure(test_plate_1080p: Path, tmp_path: Path) -> None:
    assert Job.model_fields["keep_going"].default is False
    job = _job(test_plate_1080p, tmp_path, ["kg_broken", "kg_depth"], keep=False)
    with pytest.raises(FileNotFoundError):
        live_action_aov.run(job)
    assert job.shot.status == "failed" and _statuses(job)["kg_depth"] == "not_run"


def test_no_pass_worked_is_a_failed_run(test_plate_1080p: Path, tmp_path: Path) -> None:
    job = _job(test_plate_1080p, tmp_path, ["kg_broken", "kg_needs"])
    with pytest.raises(RuntimeError, match="weights not found"):
        live_action_aov.run(job)
    assert job.shot.status == "failed"


def test_an_unrelated_failure_does_not_skip_a_pass(test_plate_1080p: Path, tmp_path: Path) -> None:
    names = ["kg_broken", "kg_empty", "kg_needs_empty", "kg_depth"]
    job = _job(test_plate_1080p, tmp_path, names)
    live_action_aov.run(job)
    assert _statuses(job)["kg_needs_empty"] == "ran"


def test_windows_survive_a_failed_probe(test_plate_1080p: Path, tmp_path: Path) -> None:
    job = _job(
        test_plate_1080p, tmp_path, ["kg_probe", "kg_depth"], window_frames=2, window_overlap=1
    )
    live_action_aov.run(job)
    assert _statuses(job) == {"kg_probe": "failed", "kg_depth": "ran"}
    assert len(_pixels(tmp_path)) == 4
