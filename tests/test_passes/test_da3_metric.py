"""Depth Anything 3 in metres with LiteCalib's lens: the shot logic is the
MoGe-3 pass's own (tests/test_passes/test_moge3.py), here with fake networks;
plus the lens fit, the normals for the camera world, and who says what."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from live_action_aov.core.registry import get_registry  # noqa: E402
from live_action_aov.io.channels import (  # noqa: E402
    CH_DEPTH_CONFIDENCE,
    CH_N_X,
    CH_Z,
    CH_Z_RAW,
)
from live_action_aov.passes.depth import da3_metric as da3  # noqa: E402
from live_action_aov.vendored.litecalib import pinhole  # noqa: E402

H, W = 56, 112


class _FakeNet:
    """Raw output 3 everywhere, sky on the top quarter."""

    def __init__(self) -> None:
        self.sizes: list[tuple[int, int]] = []

    def __call__(self, x):
        self.sizes.append(tuple(x.shape[-2:]))
        raw, sky = torch.full(x[:, 0].shape, 3.0), torch.zeros(x[:, 0].shape)
        sky[:, : x.shape[-2] // 4] = 1.0
        return raw, sky


class _FakePass(da3.DA3MetricPass):
    fovs = (40.0, 50.0, 60.0)

    def _load_model(self) -> None:
        if self._model is None:
            self._model, self._device = _FakeNet(), torch.device("cpu")
            self.lens_calls = 0

    def estimate_fov(self, tensor) -> float:
        self.lens_calls += 1
        return self.fovs[(self.lens_calls - 1) % 3]


class _Reader:
    def read_frame(self, f: int):
        return np.full((H, W, 3), 0.5, np.float32), {}


def test_metres_come_from_the_focal_and_one_lens_for_the_shot() -> None:
    p = _FakePass({"input_long_edge": 56, "fov_samples": 3})
    out = p.run_shot(_Reader(), (1, 5))
    assert p.lens_calls == 3  # the sample frames only
    assert p._model.sizes and set(p._model.sizes) == {(28, 56)}
    focal = 56 / (2 * math.tan(math.radians(50.0) / 2))  # of the picture the network sees
    assert np.allclose(out[3][CH_Z_RAW][H // 2 :], focal * 3.0 / 300.0, rtol=1e-5)
    assert (out[3][CH_DEPTH_CONFIDENCE][:8] == 0).all() and out[3][CH_DEPTH_CONFIDENCE][-1, 0] == 1
    assert out[3][CH_Z][0, 0] == p.params["sky_depth_m"]
    assert CH_N_X not in out[3]
    assert "LiteCalib median of 3 frames" in p.fov_source
    assert p.emit_artifacts()["depth_intrinsics"]


def test_a_typed_fov_is_used_and_the_lens_network_is_left_alone() -> None:
    p = _FakePass({"input_long_edge": 56, "fov_x_deg": 30.0})
    out = p.run_shot(_Reader(), (1, 2))
    assert p.lens_calls == 0
    focal = 56 / (2 * math.tan(math.radians(30.0) / 2))
    assert np.allclose(out[1][CH_Z_RAW][-1], focal * 3.0 / 300.0, rtol=1e-5)


def test_nothing_that_uses_it_is_under_the_moge_licence() -> None:
    reg = get_registry()
    for name in ("da3_metric", "video_depth_steady", "camera_pycolmap", "marigold_v2_normals"):
        lic = reg.get_pass(name).declared_license()
        assert lic.level == "free" and "MoGe" not in lic.notes, name


def test_the_exr_and_the_report_name_the_models_that_run() -> None:
    from live_action_aov.core.run_report import RunReportBuilder

    reg = get_registry()
    report = RunReportBuilder.__new__(RunReportBuilder)
    report.passes = {}
    for name, model in (
        ("da3_metric", "DA3METRIC-LARGE"),
        ("video_depth_steady", "DA3METRIC-LARGE"),
        ("marigold_v2_normals", "Marigold V2"),
    ):
        report.declare(name, reg.get_pass(name))
        said = report.passes[name].extra["models"]
        assert model in said and "MoGe" not in said
    report.declare("flow", reg.get_pass("flow"))
    assert report.passes["flow"].extra == {}


def test_the_revisions_are_the_ones_of_the_manifest() -> None:
    from live_action_aov.models.manager import load_manifest

    m = load_manifest()
    for spec_id, repo, rev in (
        ("da3metric_large", da3.REPO, da3.REVISION),
        ("litecalib_vitl", da3.LENS_REPO, da3.LENS_REVISION),
    ):
        src = m.get(spec_id).source
        assert (src["repo"], src["revision"]) == (repo, rev)


@pytest.mark.parametrize("f", [180.0, 500.0, 2400.0])
def test_the_lens_fit_finds_the_focal(f: float) -> None:
    """A perfect field gives the focal back, at the size of the plate; noise stays small."""
    ht, wt, k, sx = 266, 378, 5, 378 / 2048
    v = np.linspace(-1.0, 1.0, k)
    y, x = np.meshgrid(0.5 * ht * v, 0.5 * wt * v, indexing="ij")
    field = np.concatenate([np.arctan(x / f).ravel(), np.arctan(y / f).ravel()])
    got = pinhole.focal_from_field(field, k, ht, wt, sx, ht / 1441)
    assert got == pytest.approx(f / sx, rel=1e-6)
    noisy = field + np.random.default_rng(1).normal(0, 0.002, field.shape)
    assert pinhole.focal_from_field(noisy, k, ht, wt, sx, 1.0) == pytest.approx(f / sx, rel=0.05)


def test_the_lens_picture_keeps_square_pixels() -> None:
    for h, w in ((1080, 2048), (2048, 858), (1080, 1920), (900, 4096)):
        ht, wt = pinhole.target_size(h, w)
        assert ht % 14 == wt % 14 == 0
        (top, left, ch, cw), sx, sy = pinhole.crop_plan(h, w, ht, wt)
        assert abs(sx / sy - 1) < 0.01
        assert top + ch <= h and left + cw <= w


def test_normals_of_a_floor_and_a_wall() -> None:
    """Camera axes x right, y down, z away: a floor looks up, a wall looks back."""
    h, w, fov = 180, 320, 60.0
    f = w / (2 * math.tan(math.radians(fov) / 2))
    v = (np.arange(h) + 0.5 - h / 2) / f
    floor = np.where(v > 0.05, 1.5 / np.maximum(v, 0.05), 0.0)[:, None].repeat(w, 1)
    n = da3.normals_from_depth(floor.astype(np.float32), fov)
    assert np.allclose(n[-20, w // 2], (0, -1, 0), atol=0.02)
    assert np.allclose(n[5, w // 2], (0, 0, -1))  # no depth there
    wall = da3.normals_from_depth(np.full((h, w), 4.0, np.float32), fov)
    assert np.allclose(wall, (0, 0, -1), atol=1e-4)
