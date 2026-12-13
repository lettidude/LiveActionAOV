# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Forward-backward flow consistency, shared by the flow passes and the
temporal smoother.

Two modes (param `fb_mode`):

- ``"absolute"`` (default): the round-trip error is compared with a fixed
  tolerance in plate pixels (`fb_threshold_px`). This is the historical
  behaviour and stays bit-identical.
- ``"relative"``: the tolerance grows with the motion, the classic
  forward-backward test (Sundaram, Brox & Keutzer 2010; Meister, Hur & Roth
  2018)::

      tol = alpha1 * (|fwd|^2 + |bwd_w|^2) + (alpha2_px * scale)^2

  where ``bwd_w`` is the backward flow sampled where the forward flow lands
  and ``scale`` = plate size / inference size (the flow is estimated at a
  smaller size, so its pixel error grows on upscale). Pixels whose forward
  vector leaves the frame have no backward flow to check against and get
  confidence 0.

The callers keep their own response curve: the flow passes write
``exp(-err^2 / tol)``, the smoother a linear ramp ``err / sqrt(tol)``.
"""

from __future__ import annotations

from typing import Any

FB_MODES = ("absolute", "relative")

# Generic literature defaults (Sundaram 2010 / UnFlow 2018).
DEFAULT_FB_ALPHA1 = 0.01
DEFAULT_FB_ALPHA2_PX = 0.5


def check_fb_mode(mode: Any) -> str:
    m = str(mode).strip().lower()
    if m not in FB_MODES:
        raise ValueError(f"fb_mode must be one of {FB_MODES}, got {mode!r}")
    return m


def inference_scale(plate_hw: tuple[int, int], inference_hw: tuple[int, int]) -> float:
    """Plate size / inference size (the larger of the two axis ratios)."""
    ph, pw = plate_hw
    ih, iw = inference_hw
    return max(pw / max(iw, 1), ph / max(ih, 1), 1e-6)


def fb_residual(fwd: Any, bwd: Any, padding_mode: str = "border") -> tuple[Any, Any, Any]:
    """Round trip p -> p + fwd[p] -> back with `bwd` sampled there.

    `fwd`, `bwd`: torch tensors (B, 2, H, W) in pixels at the same size.
    Returns ``(residual, bwd_sampled, inside)``: residual = fwd + bwd_sampled
    (B, 2, H, W), the sampled backward flow, and `inside` (B, H, W) bool, True
    where p + fwd[p] lands inside the frame.
    """
    import torch

    _, _, h, w = fwd.shape
    y_coords = torch.arange(h, dtype=fwd.dtype, device=fwd.device)
    x_coords = torch.arange(w, dtype=fwd.dtype, device=fwd.device)
    yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")
    warped_x = xx + fwd[:, 0]
    warped_y = yy + fwd[:, 1]
    grid = torch.stack(
        [warped_x / max(w - 1, 1) * 2 - 1, warped_y / max(h - 1, 1) * 2 - 1],
        dim=-1,
    )  # (B, H, W, 2)
    bwd_sampled = torch.nn.functional.grid_sample(
        bwd, grid, mode="bilinear", padding_mode=padding_mode, align_corners=True
    )
    residual = fwd + bwd_sampled
    inside = (warped_x >= 0) & (warped_x <= w - 1) & (warped_y >= 0) & (warped_y <= h - 1)
    return residual, bwd_sampled, inside


def relative_tolerance(
    fwd: Any,
    bwd_sampled: Any,
    alpha1: float = DEFAULT_FB_ALPHA1,
    alpha2_px: float = DEFAULT_FB_ALPHA2_PX,
    scale: float = 1.0,
) -> Any:
    """Squared tolerance (B, H, W): alpha1*(|fwd|^2+|bwd_w|^2) + (alpha2_px*scale)^2."""
    mag2 = fwd[:, 0] ** 2 + fwd[:, 1] ** 2 + bwd_sampled[:, 0] ** 2 + bwd_sampled[:, 1] ** 2
    floor = (float(alpha2_px) * float(scale)) ** 2
    return float(alpha1) * mag2 + max(floor, 1e-12)


def fb_confidence(
    fwd: Any,
    bwd: Any,
    *,
    mode: str = "absolute",
    threshold_px: float = 1.0,
    alpha1: float = DEFAULT_FB_ALPHA1,
    alpha2_px: float = DEFAULT_FB_ALPHA2_PX,
    scale: float = 1.0,
) -> Any:
    """Forward-backward consistency -> confidence in [0, 1], (B, H, W).

    absolute: exp(-|err|^2 / threshold_px^2)  (historical maths, unchanged)
    relative: exp(-|err|^2 / tol), 0 where the forward target leaves the frame.
    """
    import torch

    mode = check_fb_mode(mode)
    if mode == "absolute":
        residual, _, _ = fb_residual(fwd, bwd, padding_mode="border")
        err_mag = torch.sqrt(residual[:, 0] ** 2 + residual[:, 1] ** 2)
        return torch.exp(-(err_mag**2) / (threshold_px**2 + 1e-6))

    residual, bwd_sampled, inside = fb_residual(fwd, bwd, padding_mode="zeros")
    err2 = residual[:, 0] ** 2 + residual[:, 1] ** 2
    tol = relative_tolerance(fwd, bwd_sampled, alpha1, alpha2_px, scale)
    conf = torch.exp(-err2 / tol)
    return torch.where(inside, conf, torch.zeros_like(conf))


def fb_occlusion_ramp(
    fwd: Any,
    bwd: Any,
    *,
    mode: str = "absolute",
    threshold_px: float = 1.0,
    alpha1: float = DEFAULT_FB_ALPHA1,
    alpha2_px: float = DEFAULT_FB_ALPHA2_PX,
    scale: float = 1.0,
) -> Any:
    """Soft occlusion in [0, 1], (B, H, W): 0 at err 0, 1 at the tolerance.

    absolute: clamp(|err| / threshold_px)  (historical maths, unchanged)
    relative: clamp(|err| / sqrt(tol)), 1 where the target leaves the frame.
    """
    import torch

    mode = check_fb_mode(mode)
    if mode == "absolute":
        residual, _, _ = fb_residual(fwd, bwd, padding_mode="border")
        err = torch.sqrt(residual[:, 0] ** 2 + residual[:, 1] ** 2)
        return torch.clamp(err / max(threshold_px, 1e-6), 0.0, 1.0)

    residual, bwd_sampled, inside = fb_residual(fwd, bwd, padding_mode="zeros")
    err = torch.sqrt(residual[:, 0] ** 2 + residual[:, 1] ** 2)
    tol = relative_tolerance(fwd, bwd_sampled, alpha1, alpha2_px, scale)
    occ = torch.clamp(err / torch.sqrt(tol), 0.0, 1.0)
    return torch.where(inside, occ, torch.ones_like(occ))


__all__ = [
    "DEFAULT_FB_ALPHA1",
    "DEFAULT_FB_ALPHA2_PX",
    "FB_MODES",
    "check_fb_mode",
    "fb_confidence",
    "fb_occlusion_ramp",
    "fb_residual",
    "inference_scale",
    "relative_tolerance",
]
