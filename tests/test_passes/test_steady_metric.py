"""Steady metric depth: VDA's shape fitted to DA3's metres, with both
models faked (synthetic scene with known depth)."""

from __future__ import annotations

import numpy as np
import pytest

from live_action_aov.io.channels import CH_DEPTH_CONFIDENCE, CH_P_Z, CH_Z, CH_Z_DA3, CH_Z_RAW
from live_action_aov.passes.depth import steady_metric as sm
from live_action_aov.passes.depth.da3_metric import REFERENCE_EDGE, DA3MetricPass
from live_action_aov.passes.depth.video_depth_anything import VideoDepthAnythingPass
from live_action_aov.post.position_from_depth import PositionFromDepth

H, W = 24, 32
N = 20

# Ground truth: a ramp from 2 m (bottom) to 8 m (top), the same every frame.
TRUE_Z = np.linspace(8.0, 2.0, H, dtype=np.float32)[:, None].repeat(W, axis=1)


class _Reader:
    def read_frame(self, f: int):
        return np.full((H, W, 3), 0.5, np.float32), {}


def _fake_vda(metric: bool):
    """VDA: steady over time; relative = an affine of disparity, metric =
    depth at the wrong scale."""

    def infer(self, frames_u8):
        n = frames_u8.shape[0]
        if metric:
            one = TRUE_Z * 0.5
        else:
            one = 3.0 * (1.0 / TRUE_Z) + 0.2
        return np.repeat(one[None], n, axis=0).astype(np.float32)

    return infer


def _fake_depth_at(jitter: list[float], letterbox=None):
    """DA3: true depth x a per-frame scale jitter, a moving 'person' that
    is wrong, sky on the top rows."""

    def depth_at(self, reader, frame_range, frames):
        self._intrinsics = (0.8, 1.2, 0.5, 0.5)
        self.letterbox = letterbox
        out = {}
        for f in frames:  # per frame number: the same frame always gives the same depth
            z = TRUE_Z * jitter[f % len(jitter)]
            z = z.copy()
            z[10:16, 4 + f % 8 : 10 + f % 8] = 0.7  # outlier blob
            mask = np.ones((H, W), bool)
            mask[:2] = False
            out[f] = (z.astype(np.float32), mask)
        return out

    return depth_at


@pytest.fixture
def fakes(monkeypatch):
    def install(metric: bool, jitter=(1.0, 1.08, 0.93, 1.04, 0.95), letterbox=None):
        monkeypatch.setattr(VideoDepthAnythingPass, "_load_model", lambda self: None)
        monkeypatch.setattr(VideoDepthAnythingPass, "_infer_clip", _fake_vda(metric))
        monkeypatch.setattr(DA3MetricPass, "depth_at", _fake_depth_at(list(jitter), letterbox))

    return install


def test_only_the_small_vda_weights_are_accepted() -> None:
    with pytest.raises(ValueError):
        sm.SteadyMetricDepthPass({"vda_source": "large"})


def test_reference_frames_include_the_last() -> None:
    assert sm.reference_frames(list(range(10, 20)), 4) == [10, 14, 18, 19]
    assert sm.reference_frames([5], 8) == [5]
    assert sm.reference_frames(list(range(3)), 1) == [0, 1, 2]


def test_robust_fit_recovers_disparity_affine_despite_outliers() -> None:
    rng = np.random.default_rng(0)
    z = rng.uniform(1.0, 20.0, 5000)
    x = (1.0 / z - 0.05) / 2.0  # so 1/z = 2 x + 0.05
    y = 1.0 / z
    y[:500] *= 3.0  # 10 % gross outliers
    a, b = sm.robust_fit(x, y, metric_src=False, keep=0.8)
    assert a == pytest.approx(2.0, rel=1e-3)
    assert b == pytest.approx(0.05, abs=1e-3)


def test_robust_fit_never_sends_far_surfaces_to_infinity() -> None:
    """A best fit with a negative shift would map small disparities to
    'beyond infinity'; the shift is held at zero instead."""
    x = np.array([0.02, 0.05, 0.5, 1.0, 2.0])
    y = 0.9 * x - 0.01  # true shift < 0
    y[:2] = [0.01, 0.03]
    a, b = sm.robust_fit(x, y, metric_src=False, keep=1.0)
    assert b >= 0.0 and a > 0.0
    z, valid = sm.apply_fit(np.array([[0.001, 0.02]]), a, b, metric_src=False, far=1e9)
    assert valid.all() and np.isfinite(z).all()


def test_robust_fit_metric_is_one_scale() -> None:
    x = np.log(np.array([1.0, 2.0, 4.0, 8.0]))
    s, b = sm.robust_fit(x, x + np.log(2.5), metric_src=True, keep=0.8)
    assert (s, b) == (pytest.approx(2.5), 0.0)


def test_window_fits_clip_is_constant_window_follows_a_drift() -> None:
    frames = list(range(0, 41))
    x = np.linspace(0.1, 1.0, 200)
    samples = {r: (x, 2.0 * (1 + r / 40) * x) for r in range(0, 41, 8)}
    clip = sm.window_fits(samples, frames, 0, metric_src=False, keep=1.0)
    assert len({clip[f] for f in frames}) == 1
    win = sm.window_fits(samples, frames, 1, metric_src=False, keep=1.0)
    assert win[0][0] == pytest.approx(2.0, rel=1e-6)
    assert win[40][0] == pytest.approx(4.0, rel=1e-6)
    assert win[4][0] == pytest.approx(2.2, rel=1e-6)  # linear between references


def test_apply_fit_marks_far_and_negative_as_invalid() -> None:
    d = np.array([[0.5, 0.0, -1.0]], np.float32)
    z, valid = sm.apply_fit(d, 1.0, 0.0, metric_src=False, far=100.0)
    assert valid.tolist() == [[True, False, False]]
    assert z[0, 0] == pytest.approx(2.0)


@pytest.mark.parametrize("source", ["relative", "metric"])
def test_run_shot_gives_steady_metres(fakes, source) -> None:
    fakes(metric=source == "metric")
    p = sm.SteadyMetricDepthPass({"vda_source": source, "ref_every": 4})
    out = p.run_shot(_Reader(), (1, N))
    assert sorted(out) == list(range(1, N + 1))
    zs = np.stack([out[f][CH_Z] for f in out])
    # Metres: the robust pooled fit lands on the truth (DA3's jitter
    # averages out, its outlier blob is dropped)...
    assert np.median(zs[0] / TRUE_Z) == pytest.approx(1.0, abs=0.03)
    # ...and nothing moves from frame to frame (VDA is steady).
    assert np.abs(zs - zs[0]).max() < 1e-5
    assert out[1][CH_DEPTH_CONFIDENCE].min() == 1.0
    assert CH_Z_RAW not in out[1]
    art = p.emit_artifacts()
    assert art["depth_intrinsics"][1].tolist() == pytest.approx([0.8, 1.2, 0.5, 0.5])
    assert "depth_metric" in art


def test_letterbox_bars_stay_invalid_on_every_frame(fakes) -> None:
    """VDA gives values on the bars too; the output keeps DA3's letterbox."""
    fakes(metric=False, letterbox=(0, 3, W, H - 6))
    out = sm.SteadyMetricDepthPass({"ref_every": 4}).run_shot(_Reader(), (1, 6))
    for f in out:
        conf = out[f][CH_DEPTH_CONFIDENCE]
        assert conf[:3].max() == 0.0 and conf[-3:].max() == 0.0
        assert conf[3:-3].min() == 1.0
        assert (out[f][CH_Z][:3] == 10000.0).all()


def test_mono_fit_follows_a_curve_and_never_turns_over() -> None:
    rng = np.random.default_rng(1)
    x = rng.uniform(0.05, 1.0, 20000)
    y = 0.02 + 0.5 * x**2  # curved: a straight line squashes one end
    fit = sm.mono_fit(x, y)
    assert fit is not None
    xs, ys, s_lo, s_hi = fit
    assert np.all(np.diff(xs) > 0) and np.all(np.diff(ys) > 0)
    mid = np.linspace(0.1, 0.95, 50)
    assert (
        np.max(np.abs(sm.mono_eval(mid, fit) - (0.02 + 0.5 * mid**2)) / (0.02 + 0.5 * mid**2))
        < 0.06
    )
    a, b = sm.robust_fit(x, y, metric_src=False, keep=1.0)
    far = np.array([0.06])
    assert abs(sm.mono_eval(far, fit)[0] - (0.02 + 0.5 * 0.06**2)) < abs(
        a * 0.06 + b - (0.02 + 0.5 * 0.06**2)
    )
    # Tails: non-decreasing past both ends, and >= 0 down to zero disparity.
    d = np.array([0.0, 0.001, 0.01, 1.5, 3.0])
    v = sm.mono_eval(d, fit)
    assert np.all(np.diff(v) >= 0) and v[0] >= 0.0
    assert s_lo >= 0 and s_hi > 0


def test_mono_fit_refuses_a_flat_or_inverted_relation() -> None:
    x = np.linspace(0.1, 1.0, 5000)
    assert sm.mono_fit(x, np.full_like(x, 0.3)) is None
    assert sm.mono_fit(x, 1.0 - 0.5 * x) is None


@pytest.mark.parametrize("fit", ["affine", "mono"])
def test_fit_modes_give_steady_metres(fakes, fit) -> None:
    fakes(metric=False)
    out = sm.SteadyMetricDepthPass({"fit": fit, "ref_every": 4}).run_shot(_Reader(), (1, N))
    zs = np.stack([out[f][CH_Z] for f in out])
    assert np.median(zs[0] / TRUE_Z) == pytest.approx(1.0, abs=0.05)
    assert np.abs(zs - zs[0]).max() < 1e-5


def test_mono_is_the_default_and_falls_back_to_affine_where_it_cannot_run(fakes) -> None:
    assert sm.SteadyMetricDepthPass.DEFAULT_PARAMS["fit"] == "mono"
    with pytest.raises(ValueError):
        sm.SteadyMetricDepthPass({"fit": "spline"})
    fakes(metric=True)
    p = sm.SteadyMetricDepthPass({"vda_source": "metric", "ref_every": 4})
    p.run_shot(_Reader(), (1, 6))
    rep = p.report_fields()
    assert rep["engine"].endswith("affine")
    assert any("ran affine" in w for w in rep["warnings"])


def test_the_per_frame_z_is_kept_as_its_own_layer_and_z_is_unchanged(fakes) -> None:
    fakes(metric=False)
    on = sm.SteadyMetricDepthPass({"ref_every": 4}).run_shot(_Reader(), (1, 8))
    off = sm.SteadyMetricDepthPass({"ref_every": 4, "keep_metric_z": False}).run_shot(
        _Reader(), (1, 8)
    )
    assert CH_Z_DA3 in on[3] and CH_Z_DA3 not in off[3]
    assert np.array_equal(on[3][CH_Z], off[3][CH_Z])
    # DA3's own (jittered) metres, sky value on its invalid rows.
    assert on[2][CH_Z_DA3][5, 0] == pytest.approx(TRUE_Z[5, 0] * 0.93, rel=1e-5)
    assert (on[2][CH_Z_DA3][:2] == 10000.0).all()


def test_inverted_fit_ships_relative_depth_flagged(monkeypatch) -> None:
    """DA3 says the opposite of VDA (dense smoke, say): no metres, a warning,
    and a relative depth that keeps VDA's order (never inverted)."""
    monkeypatch.setattr(VideoDepthAnythingPass, "_load_model", lambda self: None)
    monkeypatch.setattr(VideoDepthAnythingPass, "_infer_clip", _fake_vda(metric=False))

    def depth_at(self, reader, frame_range, frames):
        self._intrinsics = (0.8, 1.2, 0.5, 0.5)
        self.letterbox = None
        inverted = (10.0 / TRUE_Z).astype(np.float32)  # near <-> far swapped
        return {f: (inverted, np.ones((H, W), bool)) for f in frames}

    monkeypatch.setattr(DA3MetricPass, "depth_at", depth_at)
    p = sm.SteadyMetricDepthPass({"ref_every": 4})
    out = p.run_shot(_Reader(), (1, 6))
    z = out[3][CH_Z]
    assert np.median(z) == pytest.approx(1.0, rel=0.05)
    # Same order as the truth: the bottom rows (near) stay nearer than the top.
    assert z[-1].mean() < z[0].mean()
    assert np.array_equal(out[1][CH_Z], out[6][CH_Z])
    art = p.emit_artifacts()
    assert "depth_metric" not in art and "depth_intrinsics" in art
    rep = p.report_fields()
    assert rep["engine"].endswith("relative")
    assert any("RELATIVE" in w for w in rep["warnings"])


def test_too_little_usable_picture_ships_relative(fakes) -> None:
    fakes(metric=False)
    p = sm.SteadyMetricDepthPass({"ref_every": 4, "min_fit_fraction": 0.99})
    p.run_shot(_Reader(), (1, 6))
    assert "depth_metric" not in p.emit_artifacts()
    assert p.fit_report["fit"] == "relative"


def test_the_metric_scale_drift_is_reported(fakes) -> None:
    fakes(metric=False, jitter=(0.6, 1.0, 1.4, 1.8))
    p = sm.SteadyMetricDepthPass({"ref_every": 1})
    p.run_shot(_Reader(), (1, 8))
    rep = p.report_fields()
    assert rep["metrics"]["metric_scale_variation"] > 0.15
    assert any("wanders" in w for w in rep["warnings"])
    fakes(metric=False)
    q = sm.SteadyMetricDepthPass({"ref_every": 1})
    q.run_shot(_Reader(), (1, 8))
    assert not q.report_fields()["warnings"]


def test_p_follows_the_delivered_z(fakes) -> None:
    fakes(metric=False)
    p = sm.SteadyMetricDepthPass({"ref_every": 5})
    out = p.run_shot(_Reader(), (1, 6))
    post = PositionFromDepth()
    post.ingest_artifacts(p.emit_artifacts())
    res = post.apply(out, flow_cache=None, shot_id="s")  # type: ignore[arg-type]
    assert np.array_equal(res[3][CH_P_Z], out[3][CH_Z])
    assert post.intrinsics_source == "depth_pass"


def test_vda_metric_weights_give_metres(monkeypatch) -> None:
    monkeypatch.setattr(VideoDepthAnythingPass, "_load_model", lambda self: None)
    monkeypatch.setattr(VideoDepthAnythingPass, "_infer_clip", _fake_vda(metric=True))
    p = VideoDepthAnythingPass({"metric": True})
    out = p.run_shot(_Reader(), (1, 3))
    assert np.allclose(out[2][CH_Z], TRUE_Z * 0.5)
    assert set(p.emit_artifacts()) == {"depth_metric"}


def test_vda_relative_output_is_unchanged(monkeypatch) -> None:
    """The metric switch off: per-clip normalised disparity, as before."""
    monkeypatch.setattr(VideoDepthAnythingPass, "_load_model", lambda self: None)
    monkeypatch.setattr(VideoDepthAnythingPass, "_infer_clip", _fake_vda(metric=False))
    p = VideoDepthAnythingPass({})
    out = p.run_shot(_Reader(), (1, 3))
    raw = 3.0 / TRUE_Z + 0.2
    assert np.allclose(out[1][CH_Z], (raw - raw.min()) / (raw.max() - raw.min()), atol=1e-6)
    assert set(p.emit_artifacts()) == {"depth_norm_min", "depth_norm_max"}


def test_the_recommended_set_is_free_for_paid_work(monkeypatch) -> None:
    from live_action_aov.gui import pass_catalog as pc

    keys = [e.key for e in pc.PASS_CATALOG["Depth"]]
    assert keys[:2] == ["video_depth_steady", "da3_metric"] and "moge3_depth" in keys
    monkeypatch.setattr(pc, "normals_unavailable", lambda: "")
    rec = pc.recommended_models()
    assert rec[:4] == ["sam3_matte_on", "cryptomatte", "video_depth_steady", "marigold_v2_normals"]
    assert pc.has_noncommercial(rec) == [] and not [k for k in rec if "moge" in k]
    sharp = pc.recommended_models(steady_depth=False)
    assert sharp == [k if k != "video_depth_steady" else "da3_metric" for k in rec]
    # A card that cannot run them, or not installed: no normals, never another model.
    monkeypatch.setattr(pc, "normals_unavailable", lambda: "this one has 12 GB")
    assert pc.recommended_models() == [k for k in rec if k != "marigold_v2_normals"]


def test_cli_depth_default_is_steady_and_moge_can_write_only_normals() -> None:
    import inspect

    from live_action_aov.cli import app as cli

    default = inspect.signature(cli.run_shot).parameters["depth_backend"].default
    assert default == "video_depth_steady"
    names = cli._resolve_semantic_passes(
        ["depth", "normals"], depth_backend=default, normals_backend="moge3"
    )
    assert names == ["video_depth_steady", "moge3"]
    outs = cli._moge3_outputs(["depth", "normals"], depth_backend=default, normals_backend="moge3")
    assert outs == {"emit_depth": False, "emit_normals": True}


def test_a_refused_camera_reaches_the_steady_report(fakes, monkeypatch) -> None:
    """DA3 inside the steady pass ignores a FAILED camera: its note and the
    FOV source land in the steady pass's run-report entry."""
    fakes(metric=False)
    real = DA3MetricPass.depth_at

    def depth_at(self, reader, frame_range, frames):
        out = real(self, reader, frame_range, frames)
        self.fov_source = "LiteCalib median of 8 frames; camera track ignored (FAILED)"
        self._warnings.append(
            "Depth Anything 3: the camera track is FAILED, so its lens is not used"
        )
        return out

    monkeypatch.setattr(DA3MetricPass, "depth_at", depth_at)
    p = sm.SteadyMetricDepthPass({"ref_every": 4})
    p.run_shot(_Reader(), (1, N))
    rf = p.report_fields()
    assert "FAILED" in rf["extra"]["fov_source"]
    assert any("camera track is FAILED" in w for w in rf["warnings"])


def test_only_the_metres_are_asked_for_at_the_small_size(fakes, monkeypatch) -> None:
    fakes(metric=False)
    real, seen = DA3MetricPass.depth_at, []

    def depth_at(self, reader, frame_range, frames):
        seen.append(self.params["input_long_edge"])
        return real(self, reader, frame_range, frames)

    monkeypatch.setattr(DA3MetricPass, "depth_at", depth_at)
    sm.SteadyMetricDepthPass({"ref_every": 4}).run_shot(_Reader(), (1, N))
    assert seen == [REFERENCE_EDGE]


def test_the_default_depth_is_free_for_paid_work_and_never_loads_moge(fakes, monkeypatch) -> None:
    from live_action_aov.passes.normals.moge3 import MoGe3Pass

    def no(*_a, **_k):
        raise AssertionError("MoGe-3 is not part of the default depth")

    fakes(metric=False)
    monkeypatch.setattr(MoGe3Pass, "_load_model", no)
    p = sm.SteadyMetricDepthPass({"ref_every": 4})
    p.run_shot(_Reader(), (1, N))
    lic = p.declared_license()
    assert lic.level == "free" and "MoGe" not in lic.notes
