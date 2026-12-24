# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Which frames of a head track to check by eye.

Per frame: did the landmark model see the face at all, how sure was it, and
does the fitted mesh move with the picture (the plate's own optical flow,
which knows nothing of the head model). A flagged frame still gets its head
passes; the run report says not to trust it blindly.

Reasons:
- `fast_motion`  the face was lost or slides while the picture moves fast
  (a whip pan, motion blur);
- `occluded`     the face was lost with no such motion: something is in front
  of it, or it turned away;
- `unsteady`     the face is followed, but the mesh does not move with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np

FAST, OCCLUDED, UNSTEADY = "fast_motion", "occluded", "unsteady"
REASONS = {
    FAST: "head track unreliable: the face is blurred or moving fast",
    OCCLUDED: "head track unreliable: the face is hidden or turned away",
    UNSTEADY: "head track: the head slides against the picture",
}


@dataclass(frozen=True)
class Limits:
    """All as a share of the face's size in the picture, or frames."""

    fast: float = 0.08  # the picture moves this much per frame
    slide: float = 0.015  # the mesh misses the picture's motion by this much
    island: int = 12  # followed again for this many frames between two losses


@dataclass
class FrameState:
    seen: np.ndarray  # (F,) bool: the landmark model saw the face
    confidence: np.ndarray  # (F,) 0..1
    face_px: np.ndarray  # (F,) size of the face in the picture
    slide: np.ndarray  # (F,) px, NaN = not measured
    motion: np.ndarray  # (F,) px per frame, NaN = not measured
    reason: list[str] = field(default_factory=list)  # "" = fine


def confidence(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(seen, confidence) from the landmark weights (F, L). A frame's weight
    is judged against the clip's own usual level."""
    w = np.asarray(weights, np.float64)
    seen = (w > 0).any(1)
    level = np.median(w, 1)
    usual = float(np.median(level[seen])) if seen.any() else 0.0
    conf = np.clip(level / usual, 0.0, 1.0) if usual > 0 else seen.astype(np.float64)
    return seen, np.where(seen, conf, 0.0)


def face_size(points: np.ndarray) -> np.ndarray:
    """The longer side of the box around the fitted landmarks, (F,) px."""
    p = np.asarray(points, np.float64)
    return np.maximum((p.max(1) - p.min(1)).max(1), 1.0)


def pair_motion(
    gray0: np.ndarray, gray1: np.ndarray, p0: np.ndarray, p1: np.ndarray, visible: np.ndarray
) -> tuple[float, float]:
    """(slide, motion) in px from one frame to the next: how far the mesh's
    own motion is from the picture's at its visible points, and how far the
    picture moves there. NaN when nothing is visible."""
    import cv2

    h, w = gray0.shape
    x, y = np.round(p0[:, 0] - 0.5), np.round(p0[:, 1] - 0.5)
    ok = visible & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    if int(ok.sum()) < 20:
        return float("nan"), float("nan")
    cv: Any = cv2  # the stubs do not know DIS
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(gray0, gray1, None)
    f = flow[y[ok].astype(int), x[ok].astype(int)]
    slide = np.linalg.norm((p1 - p0)[ok] - f, axis=1)
    return float(np.median(slide)), float(np.median(np.linalg.norm(f, axis=1)))


def per_frame(pairs: np.ndarray, usable: np.ndarray, worst: bool) -> np.ndarray:
    """(F-1,) values between frames -> (F,) values of frames. `worst`: the
    larger neighbour (motion); else the smaller (a slide shows on both sides
    of a bad frame, and only on one side of its good neighbour)."""
    n = len(pairs) + 1
    out = np.full(n, np.nan)
    for i in range(n):
        near = [pairs[j] for j in (i - 1, i) if 0 <= j < n - 1 and usable[j]]
        near = [v for v in near if np.isfinite(v)]
        if near:
            out[i] = max(near) if worst else min(near)
    return out


def judge(state: FrameState, limits: Limits = Limits()) -> list[str]:
    """A reason per frame, "" = fine."""
    n = len(state.seen)
    fast = np.nan_to_num(state.motion / state.face_px) >= limits.fast
    slide = np.nan_to_num(state.slide / state.face_px) >= limits.slide
    lost = ~np.asarray(state.seen, bool)
    out = [""] * n
    for a, b in runs(lost):
        # One event, one reason: a whip pan or something in the way.
        why = FAST if fast[a : b + 1].mean() >= 0.5 else OCCLUDED
        out[a : b + 1] = [why] * (b - a + 1)
    gaps = runs(lost)
    for (_, b), (a, _) in pairwise(gaps):
        if a - b - 1 <= limits.island:
            why = out[b] if out[b] == out[a] else OCCLUDED
            out[b + 1 : a] = [why] * (a - b - 1)
    for i in np.flatnonzero(slide):
        if not out[i]:
            out[i] = FAST if fast[i] else UNSTEADY
    return out


def runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive index spans where `flags` is True."""
    f = np.concatenate([[False], np.asarray(flags, bool), [False]]).astype(np.int8)
    d = np.diff(f)
    return [
        (int(a), int(b) - 1)
        for a, b in zip(*(np.flatnonzero(d == s) for s in (1, -1)), strict=True)
    ]


def spans(frames: list[int], reasons: list[str]) -> list[tuple[str, int, int]]:
    """[(reason, first frame, last frame)] in frame order."""
    out: list[tuple[str, int, int]] = []
    for f, r in zip(frames, reasons, strict=True):
        if r and out and out[-1][0] == r and out[-1][2] == f - 1:
            out[-1] = (r, out[-1][1], f)
        elif r:
            out.append((r, f, f))
    return out


__all__ = [
    "FAST",
    "OCCLUDED",
    "REASONS",
    "UNSTEADY",
    "FrameState",
    "Limits",
    "confidence",
    "face_size",
    "judge",
    "pair_motion",
    "per_frame",
    "runs",
    "spans",
]
