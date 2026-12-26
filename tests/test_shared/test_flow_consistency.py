"""Forward-backward flow consistency helper (absolute + relative modes)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from live_action_aov.passes.flow.raft import RAFTPass, _fb_consistency  # noqa: E402
from live_action_aov.post.temporal_smooth import TemporalSmoother, _fb_occlusion  # noqa: E402
from live_action_aov.shared.optical_flow.consistency import (  # noqa: E402
    fb_confidence,
    inference_scale,
)

# ----------------------------------------------------------------------
# Legacy reference implementations (verbatim maths of the code before the
# shared helper). Absolute mode must stay bit-identical to these.
# ----------------------------------------------------------------------


def _legacy_raft_conf(fwd, bwd, threshold_px):
    b, _, h, w = fwd.shape
    y_coords = torch.arange(h, dtype=fwd.dtype, device=fwd.device)
    x_coords = torch.arange(w, dtype=fwd.dtype, device=fwd.device)
    yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")
    warped_x = xx + fwd[:, 0]
    warped_y = yy + fwd[:, 1]
    grid = torch.stack([warped_x / max(w - 1, 1) * 2 - 1, warped_y / max(h - 1, 1) * 2 - 1], dim=-1)
    bwd_sampled = torch.nn.functional.grid_sample(
        bwd, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    err = fwd + bwd_sampled
    err_mag = torch.sqrt(err[:, 0] ** 2 + err[:, 1] ** 2)
    return torch.exp(-(err_mag**2) / (threshold_px**2 + 1e-6))


def _legacy_smooth_occ(fwd_prev, bwd_cur, threshold_px):
    _, h, w = fwd_prev.shape
    fp = torch.from_numpy(fwd_prev.astype(np.float32, copy=False))[None]
    bc = torch.from_numpy(bwd_cur.astype(np.float32, copy=False))[None]
    y_coords = torch.arange(h, dtype=torch.float32)
    x_coords = torch.arange(w, dtype=torch.float32)
    yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")
    src_x = xx + bc[0, 0]
    src_y = yy + bc[0, 1]
    grid = torch.stack([src_x / max(w - 1, 1) * 2 - 1, src_y / max(h - 1, 1) * 2 - 1], dim=-1)[None]
    fwd_at_src = torch.nn.functional.grid_sample(
        fp, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    residual = bc + fwd_at_src
    err = torch.sqrt(residual[0, 0] ** 2 + residual[0, 1] ** 2)
    occlusion = torch.clamp(err / max(threshold_px, 1e-6), 0.0, 1.0)
    return occlusion.numpy().astype(np.float32, copy=False)


def _random_flows(seed: int, h: int = 37, w: int = 53, amp: float = 6.0):
    rng = np.random.default_rng(seed)
    fwd = (rng.standard_normal((1, 2, h, w)) * amp).astype(np.float32)
    bwd = (-fwd + rng.standard_normal((1, 2, h, w)).astype(np.float32) * 1.5).astype(np.float32)
    return torch.from_numpy(fwd), torch.from_numpy(bwd)


def _translation(h: int, w: int, dx: float, noise_px: float, seed: int = 0):
    """Uniform translation by dx px/frame with Gaussian noise on both flows.

    `noise_px` is the RMS length of the round-trip error |fwd + bwd|.
    """
    rng = np.random.default_rng(seed)
    fwd = np.zeros((1, 2, h, w), dtype=np.float32)
    fwd[:, 0] = dx
    bwd = -fwd.copy()
    fwd += (rng.standard_normal(fwd.shape) * noise_px / 2.0).astype(np.float32)
    bwd += (rng.standard_normal(bwd.shape) * noise_px / 2.0).astype(np.float32)
    return torch.from_numpy(fwd), torch.from_numpy(bwd)


# ----------------------------------------------------------------------
# Absolute mode: bit-identical to the legacy maths
# ----------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("threshold", [1.0, 2.0, 0.5])
def test_absolute_raft_conf_bit_identical(seed: int, threshold: float) -> None:
    fwd, bwd = _random_flows(seed)
    old = _legacy_raft_conf(fwd, bwd, threshold)
    new = _fb_consistency(fwd, bwd, threshold_px=threshold)
    assert torch.equal(old, new)
    assert torch.equal(old, fb_confidence(fwd, bwd, mode="absolute", threshold_px=threshold))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_absolute_smoother_occlusion_bit_identical(seed: int) -> None:
    fwd, bwd = _random_flows(seed)
    fwd_prev = fwd[0].numpy()
    bwd_cur = bwd[0].numpy()
    old = _legacy_smooth_occ(fwd_prev, bwd_cur, 1.0)
    new = _fb_occlusion(fwd_prev, bwd_cur, threshold_px=1.0)
    assert np.array_equal(old, new)


def test_defaults_stay_absolute() -> None:
    assert RAFTPass().params["fb_mode"] == "absolute"
    assert TemporalSmoother().params["fb_mode"] == "absolute"


def test_bad_mode_rejected() -> None:
    with pytest.raises(ValueError):
        RAFTPass({"fb_mode": "loose"})


# ----------------------------------------------------------------------
# Relative mode
# ----------------------------------------------------------------------


def test_relative_keeps_fast_translation_confident() -> None:
    """20 px/frame translation with ~1.5 px round-trip noise: relative mode
    keeps the interior confident, absolute (1 px) collapses it."""
    h, w = 64, 96
    fwd, bwd = _translation(h, w, dx=20.0, noise_px=1.5)
    interior = (slice(None), slice(4, h - 4), slice(4, w - 30))  # targets stay in frame

    rel = fb_confidence(fwd, bwd, mode="relative")[interior]
    absolute = fb_confidence(fwd, bwd, mode="absolute", threshold_px=1.0)[interior]
    assert float((rel > 0.5).float().mean()) > 0.85
    assert float((absolute > 0.5).float().mean()) < 0.5
    assert float(rel.mean()) > float(absolute.mean())


def test_relative_out_of_frame_is_zero() -> None:
    h, w = 32, 48
    fwd, bwd = _translation(h, w, dx=20.0, noise_px=0.0)
    conf = fb_confidence(fwd, bwd, mode="relative")[0]
    # Pixels with x + 20 > w - 1 land outside the frame.
    assert torch.all(conf[:, w - 19 :] == 0.0)
    # Clean interior is fully confident.
    assert torch.all(conf[:, : w - 21] > 0.99)


def test_relative_still_flags_inconsistent_flow() -> None:
    h, w = 32, 32
    fwd = torch.full((1, 2, h, w), 3.0)
    bwd = torch.full((1, 2, h, w), 3.0)  # same direction: round trip 6 px off
    conf = fb_confidence(fwd, bwd, mode="relative")[0, 4:-8, 4:-8]
    assert float(conf.max()) < 0.01


def test_relative_scale_raises_pixel_floor() -> None:
    fwd = torch.zeros((1, 2, 16, 16))
    bwd = torch.full((1, 2, 16, 16), 0.8)  # 1.13 px round trip on static pixels
    c1 = fb_confidence(fwd, bwd, mode="relative", scale=1.0)
    c4 = fb_confidence(fwd, bwd, mode="relative", scale=4.0)
    assert float(c4.mean()) > float(c1.mean())


def test_inference_scale() -> None:
    assert inference_scale((2160, 3840), (288, 520)) == pytest.approx(max(3840 / 520, 2160 / 288))


def test_raft_postprocess_relative_mode_runs_without_model() -> None:
    """postprocess only needs flows + shapes; relative mode marks the moving
    edge out of frame and keeps the rest confident."""
    h, w = 40, 64
    fwd, bwd = _translation(h, w, dx=10.0, noise_px=0.0)
    p = RAFTPass({"fb_mode": "relative"})
    out = p.postprocess({"fwd": fwd, "bwd": bwd, "plate_shape": (h, w), "inf_shape": (h, w)})
    conf = out["flow.confidence"]
    assert conf.shape == (h, w)
    assert np.all(conf[:, w - 9 :] == 0.0)
    assert np.all(conf[:, : w - 11] > 0.99)
    assert np.allclose(out["flow.occlusion"], 1.0 - conf)


def test_smoother_relative_mode_keeps_fast_motion_smoothed() -> None:
    """A 20 px/frame pan with noisy flow: absolute rejects the warp, relative
    keeps smoothing in the interior and leaves out-of-frame pixels raw."""
    h, w = 32, 96
    fwd, bwd = _translation(h, w, dx=20.0, noise_px=1.5, seed=3)
    cache_fwd = fwd[0].numpy()
    # Backward flow at t (t -> t-1) for the same pan.
    cache_bwd = bwd[0].numpy()
    occ_abs = _fb_occlusion(cache_fwd, cache_bwd, threshold_px=1.0)
    occ_rel = _fb_occlusion(cache_fwd, cache_bwd, threshold_px=1.0, mode="relative")
    inner = (slice(4, h - 4), slice(30, w - 4))  # bwd targets (x - 20) stay in frame
    assert float(np.median(occ_rel[inner])) < 0.5
    assert float(occ_rel[inner].mean()) < 0.6 * float(occ_abs[inner].mean())
    # bwd moves -20 px: the first 19 columns leave the frame -> occluded.
    assert np.all(occ_rel[:, :19] == 1.0)


def test_a_plate_smaller_than_the_flow_size_keeps_the_normal_tolerance() -> None:
    """The flow ran at the plate's own size, so there is no upscale to allow for."""
    fwd = np.zeros((2, 32, 48), np.float32)
    bwd = np.full((2, 32, 48), 0.2, np.float32)
    at = {
        r: _fb_occlusion(fwd, bwd, threshold_px=1.0, mode="relative", inference_resolution=r)
        for r in (24, 48, 1024)
    }
    assert np.array_equal(at[1024], at[48])
    assert at[24].mean() < at[48].mean()
