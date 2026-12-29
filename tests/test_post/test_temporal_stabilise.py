"""TemporalStabiliser: flow-warped symmetric window (median / mean / blend)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

from live_action_aov.post.temporal_stabilise import (
    TemporalStabiliser,
    channel_kind,
    default_stabilisable,
)
from live_action_aov.shared.optical_flow.cache import FlowCache

H, W = 12, 16


def _cache(frames: list[int], dx: float = 0.0) -> FlowCache:
    """Constant translation by `dx` px per frame (content moves right)."""
    c = FlowCache()
    fwd = np.zeros((2, H, W), np.float32)
    fwd[0] = dx
    for f in frames:
        c.put("s", f, "forward", fwd)
        c.put("s", f, "backward", -fwd)
    return c


def _run(per_frame, cache, **params):
    p = {"device": "cpu", **params}
    return TemporalStabiliser(p).apply(per_frame, cache, "s")


def test_empty_applied_to_is_identity() -> None:
    per_frame = {1: {"Z": np.ones((H, W), np.float32)}}
    out = TemporalStabiliser().apply(per_frame, FlowCache(), "s")
    assert out is per_frame


def test_median_kills_a_single_frame_pop() -> None:
    frames = list(range(1, 8))
    per_frame = {f: {"Z": np.full((H, W), 4.0, np.float32)} for f in frames}
    per_frame[4]["Z"] = np.full((H, W), 9.0, np.float32)  # one-frame pop
    out = _run(per_frame, _cache(frames), applied_to=["Z"], window=5, mode="median")
    assert np.allclose(out[4]["Z"], 4.0, atol=1e-4)
    # Neighbours are not dragged towards the pop (it is outside the spread).
    assert np.allclose(out[3]["Z"], 4.0, atol=1e-4)
    # Input untouched.
    assert np.allclose(per_frame[4]["Z"], 9.0)


def test_mean_reduces_noise_and_is_not_recursive() -> None:
    rng = np.random.default_rng(0)
    frames = list(range(1, 12))
    per_frame = {
        f: {"matte.a": (0.5 + 0.02 * rng.standard_normal((H, W))).astype(np.float32)}
        for f in frames
    }
    out = _run(per_frame, _cache(frames), applied_to=["matte.*"], window=7, mode="mean")
    raw_std = np.std([per_frame[f]["matte.a"] for f in frames], axis=0).mean()
    new_std = np.std([out[f]["matte.a"] for f in frames[3:-3]], axis=0).mean()
    assert new_std < raw_std * 0.6


def test_translation_is_followed_by_the_warp() -> None:
    """A ramp moving 1 px/frame: warped neighbours line up, so a stable ramp
    comes out unchanged (no smearing across the motion)."""
    frames = list(range(1, 8))
    xs = np.arange(W, dtype=np.float32)
    per_frame = {f: {"Z": np.tile(1.0 + 0.1 * (xs - f), (H, 1)) + 5.0} for f in frames}
    out = _run(per_frame, _cache(frames, dx=1.0), applied_to=["Z"], window=5, mode="mean")
    core = (slice(None), slice(4, W - 4))
    assert np.allclose(out[4]["Z"][core], per_frame[4]["Z"][core], rtol=1e-4)


def test_inconsistent_flow_keeps_raw() -> None:
    frames = list(range(1, 6))
    per_frame = {f: {"Z": np.full((H, W), float(f), np.float32)} for f in frames}
    c = FlowCache()
    bad = np.full((2, H, W), 3.0, np.float32)  # fwd and bwd both +3: no round trip
    for f in frames:
        c.put("s", f, "forward", bad)
        c.put("s", f, "backward", bad)
    out = _run(per_frame, c, applied_to=["Z"], window=3, mode="mean")
    for f in frames:
        assert np.allclose(out[f]["Z"], per_frame[f]["Z"])


def test_one_sided_disagreement_never_overrides_the_frame() -> None:
    """Only the future side disagrees (as after a cut or a wrong flow on one
    side): the frame keeps its own value."""
    frames = list(range(1, 8))
    per_frame = {f: {"Z": np.full((H, W), 2.0 if f <= 4 else 8.0, np.float32)} for f in frames}
    out = _run(per_frame, _cache(frames), applied_to=["Z"], window=7, mode="median")
    assert np.allclose(out[4]["Z"], 2.0)
    assert np.allclose(out[5]["Z"], 8.0)


def test_normals_stay_unit_length() -> None:
    frames = [1, 2, 3]
    rng = np.random.default_rng(1)
    per_frame = {}
    for f in frames:
        n = np.stack([np.zeros((H, W)), np.zeros((H, W)), np.ones((H, W))]).astype(np.float32)
        n[:2] += 0.1 * rng.standard_normal((2, H, W)).astype(np.float32)
        n /= np.linalg.norm(n, axis=0, keepdims=True)
        per_frame[f] = {"N.x": n[0], "N.y": n[1], "N.z": n[2]}
    out = _run(per_frame, _cache(frames), applied_to=["N.x", "N.y", "N.z"], window=3)
    mag = np.sqrt(out[2]["N.x"] ** 2 + out[2]["N.y"] ** 2 + out[2]["N.z"] ** 2)
    assert np.allclose(mag, 1.0, atol=1e-5)
    assert not np.allclose(out[2]["N.x"], per_frame[2]["N.x"])


def test_matte_clamped_and_depth_holes_pass_through() -> None:
    frames = [1, 2, 3]
    per_frame = {
        f: {
            "matte.a": np.full((H, W), 1.0, np.float32),
            "Z": np.full((H, W), 3.0, np.float32),
        }
        for f in frames
    }
    per_frame[2]["Z"][0, 0] = 0.0  # hole
    per_frame[2]["Z"][0, 1] = np.nan
    out = _run(per_frame, _cache(frames), applied_to=["matte.a", "Z"], window=3, mode="blend")
    assert out[2]["matte.a"].max() <= 1.0
    assert out[2]["Z"][0, 0] == 0.0
    assert np.isnan(out[2]["Z"][0, 1])


def test_bad_params_raise() -> None:
    per_frame = {1: {"Z": np.ones((H, W), np.float32)}}
    with pytest.raises(ValueError):
        _run(per_frame, FlowCache(), applied_to=["Z"], window=4)
    with pytest.raises(ValueError):
        _run(per_frame, FlowCache(), applied_to=["Z"], mode="max")


def test_channel_kinds_and_defaults() -> None:
    assert channel_kind("Z") == "depth"
    assert channel_kind("splat.Z") == "depth"
    assert channel_kind("N.y") == "normal"
    assert channel_kind("mask.person") == "matte"
    assert channel_kind("ao.a") == "other"
    assert default_stabilisable(["Z", "Z_raw", "depth.confidence", "N.x", "motion.x"]) == [
        "Z",
        "N.x",
    ]


def test_glob_never_touches_confidence_channels() -> None:
    frames = list(range(1, 8))
    per_frame = {
        f: {
            "Z": np.full((H, W), 4.0, np.float32),
            "depth.confidence": np.full((H, W), 0.5, np.float32),
        }
        for f in frames
    }
    per_frame[4]["Z"] = np.full((H, W), 9.0, np.float32)
    per_frame[4]["depth.confidence"] = np.full((H, W), 0.9, np.float32)
    out = _run(per_frame, _cache(frames), applied_to=["*"], window=5, mode="median")
    assert np.allclose(out[4]["Z"], 4.0, atol=1e-4)
    assert np.array_equal(out[4]["depth.confidence"], per_frame[4]["depth.confidence"])


# ---------------------------------------------------------------- median_mean


class _Plate:
    """Fake plate reader: read_frame(f) -> ((H, W, 3) float, {})."""

    def __init__(self, lum: dict[int, np.ndarray]) -> None:
        self.lum = lum

    def read_frame(self, f: int):
        return np.repeat(self.lum[f][..., None], 3, axis=-1).astype(np.float32), {}


def test_median_mean_fills_a_one_frame_hole_solid() -> None:
    frames = list(range(1, 10))
    per_frame = {f: {"matte.a": np.ones((H, W), np.float32)} for f in frames}
    per_frame[5]["matte.a"] = per_frame[5]["matte.a"].copy()
    per_frame[5]["matte.a"][4:8, 5:9] = 0.0  # one-frame hole
    out = _run(per_frame, _cache(frames), applied_to=["matte.*"], mode="median_mean")
    # Solid, not a grey ghost (a mean alone would leave ~0.6 here).
    assert np.allclose(out[5]["matte.a"], 1.0, atol=1e-5)


def test_median_mean_removes_a_one_frame_blob() -> None:
    frames = list(range(1, 10))
    per_frame = {f: {"matte.a": np.zeros((H, W), np.float32)} for f in frames}
    per_frame[5]["matte.a"] = per_frame[5]["matte.a"].copy()
    per_frame[5]["matte.a"][2:5, 2:5] = 1.0
    out = _run(per_frame, _cache(frames), applied_to=["matte.a"], mode="median_mean")
    assert out[5]["matte.a"].max() < 1e-5


def test_median_mean_photometric_check_keeps_the_frame_where_the_plate_changes() -> None:
    frames = list(range(1, 10))
    lum = {f: np.full((H, W), 0.2, np.float32) for f in frames}
    lum[5] = lum[5].copy()
    lum[5][4:8, 5:9] = 0.9  # something really there in frame 5 only
    per_frame = {f: {"matte.a": np.zeros((H, W), np.float32)} for f in frames}
    per_frame[5]["matte.a"] = per_frame[5]["matte.a"].copy()
    per_frame[5]["matte.a"][4:8, 5:9] = 0.6  # soft: the guard does not apply
    plate = _Plate(lum)
    p = {"device": "cpu", "applied_to": ["matte.a"], "mode": "median_mean"}
    out = TemporalStabiliser(p).apply(per_frame, _cache(frames), "s", plate_reader=plate)
    assert np.allclose(out[5]["matte.a"][5:7, 6:8], 0.6, atol=1e-5)
    # Without the plate, the neighbours outvote it.
    out2 = TemporalStabiliser(p).apply(per_frame, _cache(frames), "s")
    assert out2[5]["matte.a"][5:7, 6:8].max() < 1e-5


def _thin_part_case():
    """A thin bar seen clearly in frame 5 only. The plate shows it from frame 5
    on, so the past side is refused by the photometric check while the future
    side is accepted (the matte simply lost it there)."""
    frames = list(range(1, 10))
    lum = {f: np.full((H, W), 0.2, np.float32) for f in frames}
    per_frame = {f: {"matte.a": np.zeros((H, W), np.float32)} for f in frames}
    for f in frames:
        if f >= 5:
            lum[f] = lum[f].copy()
            lum[f][2:10, 7:9] = 0.9
    per_frame[5]["matte.a"] = per_frame[5]["matte.a"].copy()
    per_frame[5]["matte.a"][2:10, 7:9] = 1.0
    return frames, per_frame, _Plate(lum)


def test_thin_part_guard_keeps_a_part_seen_in_one_frame() -> None:
    frames, per_frame, plate = _thin_part_case()
    base = {"device": "cpu", "applied_to": ["matte.a"], "mode": "median_mean"}
    on = TemporalStabiliser(base).apply(per_frame, _cache(frames), "s", plate_reader=plate)
    off = TemporalStabiliser({**base, "thin_guard": False}).apply(
        per_frame, _cache(frames), "s", plate_reader=plate
    )
    bar = (slice(3, 9), slice(7, 9))
    assert np.allclose(on[5]["matte.a"][bar], 1.0)
    assert off[5]["matte.a"][bar].max() < 0.7  # outvoted without the guard
    # The guard only keeps the raw matte: nothing new appears elsewhere.
    assert np.array_equal(on[4]["matte.a"], off[4]["matte.a"])


def test_thin_part_guard_does_not_stop_hole_filling() -> None:
    frames = list(range(1, 10))
    per_frame = {f: {"matte.a": np.ones((H, W), np.float32)} for f in frames}
    per_frame[5]["matte.a"] = per_frame[5]["matte.a"].copy()
    per_frame[5]["matte.a"][4:8, 5:9] = 0.0
    lum = {f: np.full((H, W), 0.5, np.float32) for f in frames}
    p = {"device": "cpu", "applied_to": ["matte.a"], "mode": "median_mean"}
    out = TemporalStabiliser(p).apply(per_frame, _cache(frames), "s", plate_reader=_Plate(lum))
    assert np.allclose(out[5]["matte.a"], 1.0, atol=1e-5)


def test_median_mean_follows_motion_and_needs_plate_flag() -> None:
    frames = list(range(1, 8))
    per_frame = {}
    for f in frames:
        a = np.zeros((H, W), np.float32)
        a[3:9, 2 + f : 5 + f] = 1.0  # moves 1 px right per frame
        per_frame[f] = {"matte.a": a}
    out = _run(per_frame, _cache(frames, dx=1.0), applied_to=["matte.a"], mode="median_mean")
    assert np.allclose(out[4]["matte.a"][4:8, 7:9], 1.0, atol=1e-4)
    assert TemporalStabiliser({"applied_to": ["matte.a"], "mode": "median_mean"}).needs_plate
    assert not TemporalStabiliser({"applied_to": ["matte.a"], "mode": "median"}).needs_plate
    assert not TemporalStabiliser({"mode": "median_mean"}).needs_plate  # off


def test_refiners_stabilise_their_soft_masks_too() -> None:
    from live_action_aov.core.registry import get_registry

    cls = get_registry().get_pass("birefnet_refiner")
    assert "mask.*" not in cls.stabilisable_for({})
    chans = cls.stabilisable_for({"refine_all_masks": True})
    assert "mask.*" in chans and "matte.a" in chans


# --- soft_edges: fade a neighbour out instead of switching it off ---------


def _tilted(angle_deg: np.ndarray) -> dict[str, np.ndarray]:
    a = np.radians(np.broadcast_to(angle_deg, (H, W))).astype(np.float32)
    return {"N.x": np.sin(a), "N.y": np.zeros_like(a), "N.z": np.cos(a)}


def _tilt(channels: dict[str, np.ndarray]) -> np.ndarray:
    return np.degrees(np.arctan2(channels["N.x"], channels["N.z"]))


def test_soft_edges_leave_no_step_where_the_hard_switch_tears() -> None:
    """Neighbours drift away from the frame along x: the hard switch drops
    them between two touching pixels, the soft one fades them out."""
    frames = [1, 2, 3, 4, 5]
    ramp = np.linspace(0.0, 45.0, W, dtype=np.float32)
    per_frame = {f: _tilted(np.zeros(W) if f == 3 else ramp) for f in frames}
    kw = {"applied_to": ["N.*"], "window": 5, "mode": "blend"}
    # One side only, so the hard filter keeps the frame as its reference.
    for f in (1, 2):
        per_frame[f] = _tilted(np.zeros(W))
    hard = _tilt(_run(per_frame, _cache(frames), **kw)[3])[H // 2]
    soft = _tilt(_run(per_frame, _cache(frames), soft_edges=True, **kw)[3])[H // 2]
    assert np.abs(np.diff(soft)).max() < 0.6 * np.abs(np.diff(hard)).max()
    assert np.allclose(soft[-1], 0.0, atol=1e-3)  # far away: the frame's own value


def test_soft_edges_still_calm_noise_and_keep_unit_length() -> None:
    rng = np.random.default_rng(3)
    frames = list(range(1, 8))
    per_frame = {f: _tilted(4.0 * rng.standard_normal((H, W))) for f in frames}
    out = _run(
        per_frame, _cache(frames), applied_to=["N.*"], window=5, mode="blend", soft_edges=True
    )
    core = (slice(5, -5), slice(5, -5))  # it fades towards the frame border
    raw_std = np.std([_tilt(per_frame[f])[core] for f in frames])
    assert np.std([_tilt(out[f])[core] for f in frames[2:-2]]) < 0.7 * raw_std
    n = np.stack([out[4][c] for c in ("N.x", "N.y", "N.z")])
    assert np.allclose(np.linalg.norm(n, axis=0), 1.0, atol=1e-5)


def test_soft_edges_keep_the_frame_where_the_motion_is_wrong() -> None:
    frames = list(range(1, 6))
    per_frame = {f: {"Z": np.full((H, W), 1.0 + 0.01 * f, np.float32)} for f in frames}
    per_frame[3]["Z"][0, 0] = 0.0  # a hole passes through
    c = FlowCache()
    bad = np.full((2, H, W), 3.0, np.float32)
    for f in frames:
        c.put("s", f, "forward", bad)
        c.put("s", f, "backward", bad)
    out = _run(per_frame, c, applied_to=["Z"], window=5, mode="blend", soft_edges=True)
    for f in frames:
        assert np.allclose(out[f]["Z"], per_frame[f]["Z"], atol=1e-6)


def test_soft_edges_only_change_blend() -> None:
    rng = np.random.default_rng(5)
    frames = list(range(1, 8))
    per_frame = {f: {"Z": (4 + rng.random((H, W))).astype(np.float32)} for f in frames}
    for mode in ("median", "mean", "blend"):
        kw = {"applied_to": ["Z"], "window": 5, "mode": mode}
        a = _run(per_frame, _cache(frames), **kw)
        b = _run(per_frame, _cache(frames), soft_edges=True, **kw)
        same = all(np.array_equal(a[f]["Z"], b[f]["Z"]) for f in frames)
        assert same == (mode != "blend")
