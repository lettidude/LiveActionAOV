# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Which SAM objects move on their own (for the camera solve's masks).

SfM needs the static world. A moving object (a car driving through, a
person, water) gives matches that fit no single camera and can break the
solve; a static one (a parked car, a building) is good texture to keep.

Per frame pair (`step` frames apart) on the solve images: dense optical flow
(OpenCV DIS, CPU) and the motion the camera alone can give, fitted with RANSAC
to the flow of the pixels outside every object: a homography when it explains
that background (pan, tilt, a far set), else the background's fundamental
matrix - a static object at any depth stays on its epipolar line, so parallax
is not read as motion. Per object, the median distance of its flow from that
model. An object "moves" on a pair when this is above `threshold` (fraction of
the long edge) and well above the background's own; it is moving when it moves
on at least `min_fraction` of the pairs it is in.

Limits: an object moving exactly along the epipolar lines (the camera's own
direction of travel) on every pair looks static; with a homography-only
background, a static object much nearer than that background can read as
moving, which only costs its features (what masking every object costs).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class ObjectMotion:
    track_id: int
    label: str
    pairs: int = 0  # frame pairs it was measured on
    moving_pairs: int = 0
    residuals: list[float] = field(default_factory=list)  # fraction of the long edge

    @property
    def fraction(self) -> float:
        return self.moving_pairs / self.pairs if self.pairs else 0.0


def _resize_mask(m: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    import cv2

    m = np.asarray(m) > 0
    if m.shape != (wh[1], wh[0]):
        m = cv2.resize(m.astype(np.uint8), wh, interpolation=cv2.INTER_NEAREST) > 0
    return m


def measure_object_motion(
    image_dir: Path,
    frame_list: list[tuple[int, str]],
    tracks: dict[int, dict[str, Any]],
    *,
    analysis_long_edge: int = 640,
    step: int = 2,
    max_pairs: int = 60,
    threshold: float = 0.004,
    background_factor: float = 2.0,
    min_area_px: int = 64,
) -> dict[int, ObjectMotion]:
    """Motion of every SAM track over the solve images; see the module doc.
    `tracks` = `sam3_hard_masks` ({track_id: {"label", "frames", "stack"}})."""
    import cv2

    out = {int(tid): ObjectMotion(int(tid), str(t.get("label", ""))) for tid, t in tracks.items()}
    n = len(frame_list)
    if n < 2 or not tracks:
        return out
    step = max(1, min(int(step), n - 1))
    starts = list(range(0, n - step))
    if len(starts) > max_pairs:  # spread the pairs over the whole shot
        starts = sorted({int(round(x)) for x in np.linspace(0, n - step - 1, max_pairs)})
    first: np.ndarray | None = cv2.imread(str(image_dir / frame_list[0][1]), cv2.IMREAD_GRAYSCALE)
    if first is None:
        return out
    h0, w0 = first.shape
    s = min(1.0, analysis_long_edge / max(h0, w0))
    aw, ah = max(8, round(w0 * s)), max(8, round(h0 * s))
    long_edge = float(max(aw, ah))
    thr_px = float(threshold) * long_edge
    index = {
        int(tid): {fr: i for i, fr in enumerate(t.get("frames") or [])} for tid, t in tracks.items()
    }
    cv: Any = cv2  # DIS is missing from OpenCV's type stubs
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ys, xs = np.mgrid[0:ah, 0:aw].astype(np.float32)
    grid = np.stack([xs, ys], axis=-1)
    erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    cache: dict[int, np.ndarray] = {}

    def grey(k: int) -> np.ndarray | None:
        if k in cache:
            return cache[k]
        img: np.ndarray | None = cv2.imread(str(image_dir / frame_list[k][1]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        small = cv2.resize(img, (aw, ah), interpolation=cv2.INTER_AREA)
        cache[k] = small
        if len(cache) > 4:  # the pairs walk forward: drop the oldest frame
            cache.pop(min(cache))
        return small

    for k in starts:
        a, b = grey(k), grey(k + step)
        if a is None or b is None:
            continue
        frame = frame_list[k][0]
        masks: dict[int, np.ndarray] = {}
        for tid, t in tracks.items():
            i = index[int(tid)].get(frame)
            if i is None:
                continue
            m = _resize_mask(t["stack"][i], (aw, ah))
            if m.any():
                masks[int(tid)] = m
        if not masks:
            continue
        union = np.zeros((ah, aw), np.uint8)
        for m in masks.values():
            union |= m.astype(np.uint8)
        background = cv2.dilate(union, dilate) == 0
        if background.sum() < 200:
            continue  # objects cover the frame: nothing tells the camera's motion
        flow = dis.calc(a, b, None)
        residual = camera_residual(flow, grid, background, thr_px)
        if residual is None:
            continue
        bg_res = float(np.median(residual[background]))
        limit = max(thr_px, float(background_factor) * bg_res)
        for tid, m in masks.items():
            core = cv2.erode(m.astype(np.uint8), erode) > 0
            if core.sum() < min_area_px:
                continue
            r = float(np.median(residual[core]))
            om = out[tid]
            om.pairs += 1
            om.residuals.append(r / long_edge)
            if r > limit:
                om.moving_pairs += 1
    return out


def camera_residual(
    flow: np.ndarray, grid: np.ndarray, background: np.ndarray, thr_px: float
) -> np.ndarray | None:
    """Per pixel, how far the flow is from any motion the camera alone could
    give there (px). A homography when it explains the background (pan,
    tilt, zoom, a far set); else the epipolar (Sampson) distance to the
    background's fundamental matrix, which a static object at any depth
    satisfies - parallax is not motion."""
    import cv2

    n = int(background.sum())
    sub = max(1, n // 4000)
    pts = grid[background][::sub].astype(np.float32)
    dst = (pts + flow[background][::sub]).astype(np.float32)
    if len(pts) < 16:
        return None
    H, _ = cv2.findHomography(pts, dst, cv2.RANSAC, max(1.0, 0.25 * thr_px))
    if H is not None:
        h, w = flow.shape[:2]
        pred = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), H).reshape(h, w, 2) - grid
        res_h = np.linalg.norm(flow - pred, axis=-1)
        if float(np.percentile(res_h[background], 90)) <= thr_px:
            return res_h  # one homography explains the camera
    F, _ = cv2.findFundamentalMat(pts, dst, cv2.FM_RANSAC, max(0.5, 0.25 * thr_px), 0.999)
    if F is None or F.shape != (3, 3):
        return res_h if H is not None else None
    x1 = np.concatenate([grid, np.ones((*grid.shape[:2], 1), np.float32)], axis=-1)
    x2 = np.concatenate([grid + flow, np.ones((*grid.shape[:2], 1), np.float32)], axis=-1)
    fx1 = x1 @ F.T  # F x1 per pixel
    ftx2 = x2 @ F  # F^T x2 per pixel
    num = np.sum(x2 * fx1, axis=-1) ** 2
    den = fx1[..., 0] ** 2 + fx1[..., 1] ** 2 + ftx2[..., 0] ** 2 + ftx2[..., 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-12))


def is_moving(m: ObjectMotion, min_fraction: float = 0.2) -> bool | None:
    """True / False, or None when the object was never measured (too small,
    or every frame it is in has too little background): the caller masks it."""
    if m.pairs == 0:
        return None
    return m.fraction >= float(min_fraction)
