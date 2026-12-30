"""AO is not made by itself any more. Asked for by name it works on relative
depth, and is refused before anything runs on depth in metres."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import live_action_aov
from live_action_aov.core.job import Job, PassConfig, PostConfig, Shot
from live_action_aov.core.pass_base import ChannelSpec, License, PassType, TemporalMode, UtilityPass
from live_action_aov.core.registry import get_registry
from live_action_aov.gui.output_preview import _channel_names
from live_action_aov.io.channels import CH_AO, CH_N_X, CH_N_Y, CH_N_Z, CH_Z
from live_action_aov.io.oiio_io import HAS_OIIO, read_exr
from live_action_aov.post.ssao import SSAOPost

needs_oiio = pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")
RAN: list[str] = []


class _Relative(UtilityPass):
    """Depth (0 to 1) and normals, like the relative depth models."""

    name = "ao_relative"
    version = "0.0.1"
    license = License(spdx="MIT", commercial_use=True, notes="Test-only")
    pass_type = PassType.GEOMETRIC
    temporal_mode = TemporalMode.PER_FRAME
    produces_channels = [ChannelSpec(name=c) for c in (CH_Z, CH_N_X, CH_N_Y, CH_N_Z)]

    def preprocess(self, frames: np.ndarray) -> np.ndarray:
        RAN.append(self.name)
        return frames

    def infer(self, tensor: np.ndarray) -> np.ndarray:
        return tensor

    def postprocess(self, tensor: np.ndarray) -> dict[str, np.ndarray]:
        h, w = tensor.shape[1:3]
        z = np.full((h, w), 0.2, np.float32)
        z[:, w // 2 :] = 0.8
        flat = np.zeros((h, w), np.float32)
        return {CH_Z: z, CH_N_X: flat, CH_N_Y: flat.copy(), CH_N_Z: flat + 1.0}


class _Metres(_Relative):
    """Says so up front, like the default depth."""

    name = "ao_metres"
    provides_artifacts = ["depth_metric"]

    def emit_artifacts(self) -> dict[str, dict[int, Any]]:
        return {"depth_metric": {1: np.asarray([1.0], np.float32)}}


class _LateMetres(_Metres):
    """Only says so once it has run."""

    name = "ao_late_metres"
    provides_artifacts: list[str] = []


@pytest.fixture(autouse=True)
def _register() -> None:
    RAN.clear()
    for cls in (_Relative, _Metres, _LateMetres):
        get_registry().register_pass(cls.name, cls)


def _run(plate: Path, out: Path, name: str, post: list[str]) -> dict[str, np.ndarray]:
    job = Job(
        shot=Shot(
            name="ao",
            folder=plate,
            output_dir=out,
            sequence_pattern="test_plate.####.exr",
            frame_range=(1, 1),
            resolution=(640, 360),
            pixel_aspect=1.0,
            colorspace="acescg",
            passes_enabled=[name],
        ),
        passes=[PassConfig(name=name)],
        post=[PostConfig(name=p) for p in post],
    )
    live_action_aov.run(job)
    found: dict[str, np.ndarray] = {}
    for p in sorted((out / "passes").rglob("*.exr")):
        px = read_exr(p)[0]
        found |= {n: px[..., i] for i, n in enumerate(_channel_names(p))}
    comp = next(out.glob("*.nk")).read_text(encoding="utf-8")
    assert ("{ao " in comp) == (CH_AO in found)
    return found


@needs_oiio
def test_not_made_by_itself_and_the_rest_is_the_same(
    test_plate_1080p: Path, tmp_path: Path
) -> None:
    plain = _run(test_plate_1080p, tmp_path / "plain", "ao_relative", [])
    asked = _run(test_plate_1080p, tmp_path / "asked", "ao_relative", ["ssao"])
    assert CH_AO not in plain
    assert CH_AO in asked and asked[CH_AO].min() < 1.0
    assert set(asked) - set(plain) == {CH_AO}
    assert {CH_Z, CH_N_X, "P.x"} <= set(plain)
    for name, px in plain.items():
        np.testing.assert_array_equal(px, asked[name])


@needs_oiio
def test_metres_are_refused_before_anything_runs(test_plate_1080p: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"AO .* metres"):
        _run(test_plate_1080p, tmp_path / "m", "ao_metres", ["ssao"])
    assert RAN == []
    assert not list(tmp_path.rglob("*.exr"))


@needs_oiio
def test_a_pass_that_says_metres_late_is_refused_too(
    test_plate_1080p: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match=r"AO .* metres"):
        _run(test_plate_1080p, tmp_path / "l", "ao_late_metres", ["ssao"])
    assert not list(tmp_path.rglob("*.exr"))


def test_which_of_our_depths_are_in_metres() -> None:
    def metres(name: str, **params: Any) -> bool:
        return get_registry().get_pass(name).depth_in_metres(params)

    assert metres("video_depth_steady") and metres("depthpro")
    assert metres("da3_metric") and metres("moge3") and not metres("moge3", emit_depth=False)
    assert metres("video_depth_anything", metric=True) and not metres("video_depth_anything")
    assert not metres("depth_anything_v2")


def test_the_calculation_itself_refuses_metres() -> None:
    post = SSAOPost({})
    post.ingest_artifacts({"depth_norm_min": {1: 0.0}})  # relative: fine
    with pytest.raises(ValueError, match=r"AO .* metres"):
        post.ingest_artifacts({"depth_metric": {1: np.asarray([1.0])}})
