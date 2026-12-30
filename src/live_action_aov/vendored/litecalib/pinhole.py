"""From the predicted field to the horizontal field of view (LiteCalib's predictor.py and
calibrator_cpu.py, for a centred pinhole with square pixels)."""

import math

import numpy as np

RESOLUTION = 102_400
AR_RANGE = (0.5, 2.0)
#: Rays further than this from the axis do not enter the linear start.
TAN_HALF_FOV = math.tan(0.5 * math.radians(170.0))


def target_size(h: int, w: int, div: int = 14) -> tuple[int, int]:
    """The network input size for an ``h x w`` image: ~`RESOLUTION` pixels, sides divisible by `div`,
    aspect ratio clamped to `AR_RANGE`."""
    ar = max(AR_RANGE[0], min(h / w, AR_RANGE[1]))
    wt = (RESOLUTION / ar) ** 0.5
    ht = ar * wt
    return round(ht / div) * div, round(wt / div) * div


def crop_plan(h: int, w: int, ht: int, wt: int) -> tuple[tuple[int, int, int, int], float, float]:
    """Center crop to the target aspect ratio, then resize: ``(top, left, crop_h, crop_w), sx, sy``."""
    if w * ht > h * wt:
        crop_h, crop_w = h, round(h * wt / ht)
    else:
        crop_h, crop_w = round(w * ht / wt), w
    crop_h, crop_w = min(crop_h, h), min(crop_w, w)
    top, left = (h - crop_h) // 2, (w - crop_w) // 2
    return (top, left, crop_h, crop_w), wt / crop_w, ht / crop_h


def field_rays(values: np.ndarray) -> np.ndarray:
    """(2 K^2,) FoV field ``(atan2(X, Z), atan2(Y, Z))`` -> (K^2, 3) unit rays."""
    n = values.shape[-1] // 2
    px, py = values[:n].astype(np.float64), values[n:].astype(np.float64)
    sx, cx, sy, cy = np.sin(px), np.cos(px), np.sin(py), np.cos(py)
    rays = np.stack((sx * cy, cx * sy, cx * cy), axis=-1)
    rays *= np.where(cx + cy < 0, -1.0, 1.0)[..., None]
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def _model_rays(f: float, xc: np.ndarray) -> np.ndarray:
    m = np.concatenate((xc / f, np.ones((len(xc), 1))), axis=-1)
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


def _angles(f: float, xc: np.ndarray, rays: np.ndarray) -> np.ndarray:
    """Angle between the camera's ray and the predicted one, per point, as the two components of the
    log map in the tangent plane of the camera's ray. (2 N,)"""
    q = _model_rays(f, xc)
    e0 = np.stack((q[:, 2], np.zeros(len(q)), -q[:, 0]), axis=-1)
    e0 /= np.linalg.norm(e0, axis=-1, keepdims=True)
    e1 = np.cross(q, e0)
    t = 2.0 * np.arcsin(np.clip(0.5 * np.linalg.norm(q - rays, axis=-1), 0.0, 1.0))
    s = np.where(t > 1e-6, t / np.maximum(np.sin(t), 1e-12), 1.0)
    return np.concatenate((s * (e0 * rays).sum(-1), s * (e1 * rays).sum(-1)))


def fit_focal(rays: np.ndarray, xc: np.ndarray, iters: int = 2) -> float:
    """One focal length (pixels) for unit `rays` (N, 3) seen at the pixels `xc` (N, 2) from the centre:
    a linear start, then `iters` Gauss-Newton steps on the angles, kept if they fit better."""
    ok = np.hypot(rays[:, 0], rays[:, 1]) < rays[:, 2] * TAN_HALF_FOV
    if not ok.any():
        return float("nan")
    a, b = xc[ok].ravel(), (rays[ok, :2] / rays[ok, 2:3]).ravel()
    inv = float(a @ b) / float(a @ a)
    if not np.isfinite(inv) or inv <= 0.0:
        return float("nan")
    start = f = 1.0 / inv
    for _ in range(iters):
        r = _angles(f, xc, rays)
        eps = 1e-6 * f
        j = (_angles(f + eps, xc, rays) - _angles(f - eps, xc, rays)) / (2.0 * eps)
        step = float(j @ r) / max(float(j @ j), 1e-300)
        f -= step if np.isfinite(step) else 0.0
    if not f > 0.0:
        return start
    better = (_angles(f, xc, rays) ** 2).sum() < (_angles(start, xc, rays) ** 2).sum()
    return f if better else start


def focal_from_field(values: np.ndarray, k: int, ht: int, wt: int, sx: float, sy: float) -> float:
    """The focal length in pixels of the original image, along x, from the field at the ``K x K`` grid."""
    v = np.linspace(-1.0, 1.0, k)
    yy, xx = np.meshgrid(0.5 * ht * v, 0.5 * wt * v, indexing="ij")
    f = fit_focal(field_rays(values), np.stack((xx, yy), axis=-1).reshape(-1, 2))
    return f / sx
