# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)
"""Put a solved camera in a real-world frame, the way a matchmove vendor does.

Off by default (`world_frame: off`). When on, the camera pass moves its
solve (camera path and points) into one world shared by every shot:

- **metric scale**: the depth pass's metric estimate (Depth Anything 3) against the
  solved distance of the static solve points, frame by frame, the median
  over the sampled frames; or an artist's known distance, which wins;
- **up and ground**: the biggest horizontal plane under the camera is the
  floor (ground at Y = 0, +Y up); a ceiling gives the up direction only;
  with no plane, the camera's own mean up. With no floor in view the
  camera height is assumed (`world_camera_height_m`) and flagged ASSUMED;
- **origin and heading**: on the ground under the camera at the reference
  frame, the camera looking down -Z there;
- **people** (`world_person`, off by default): standing people seen whole are
  measured in the world as a check; with "ground", their feet set the ground
  when no floor is in view (instead of the assumed camera height).

The move is one similarity (scale, rotation, translation), so every
reprojection is unchanged; it is stored in the camera JSON (`world`
block, `from_solve_4x4`) with where each part came from and a confidence.

Pure numpy: the pass gives the sampled depth maps and static masks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from live_action_aov.io.camera_schema import CameraSolve, WorldFrame

#: Horizontal-plane candidates: normal within this of the camera's mean up.
PLANE_MAX_TILT_DEG = 25.0
#: Plane inlier band, as a fraction of the median scene distance.
PLANE_BAND_FRAC = 0.01
#: A plane needs at least this many points and this share of the cloud.
PLANE_MIN_POINTS = 500
PLANE_MIN_SHARE = 0.03
#: Confidence limits (the pre-registered referee of the pilot).
SCALE_GOOD, SCALE_WEAK = 0.05, 0.15
UP_GOOD_DEG, UP_WEAK_DEG = 2.0, 5.0
GROUND_GOOD, GROUND_WEAK = 0.02, 0.05
#: People: a standing person seen whole (not touching the frame edge, taller
#: than wide, big enough to measure); the feet need this many measures to
#: set the ground; spread of their ground estimates (share of the camera height).
PERSON_MIN_ASPECT = 1.6
PERSON_MIN_PX, PERSON_MIN_FRAC = 40, 0.04
PERSON_MIN_MEASURES = 5
PERSON_GOOD, PERSON_WEAK = 0.05, 0.10
PERSON_MODES = ("off", "check", "ground")
#: A person hidden at the head or the feet is not measured: something in front
#: of them (depth below this share of theirs) or another person just outside
#: the top or bottom edge. A measure outside a plausible standing height never votes.
PERSON_OCCLUDER_FRAC = 0.85
PERSON_HEIGHT_RANGE_M = (1.0, 2.4)
_RANK = {"LOCKED": 0, "GOOD": 0, "WEAK": 1, "LOW": 2, "ASSUMED": 2}
#: The world is measured through the camera, so it is never more trusted than
#: the camera's own verdict: the best label it can carry, and why.
_CAMERA_LIMIT = {
    "GOOD": ("GOOD", ""),
    "WEAK": ("WEAK", "The camera solve is only WEAK: check these metres before you use them."),
    "FAILED": ("LOW", "The camera solve failed: do not trust these metres."),
}
_CAMERA_UNCHECKED = (
    "WEAK",
    "The camera solve was not checked: check these metres before you use them.",
)


@dataclass
class DepthSample:
    """One sampled frame: metric depth (planar Z, 0 = invalid) at any
    resolution, optional camera-space normals (OpenCV: x right, y down,
    z forward), a static mask (True = not a tracked object) and, for
    `world_person`, one mask per person seen in the frame."""

    frame: int
    depth: np.ndarray
    normal: np.ndarray | None = None
    static: np.ndarray | None = None
    people: list[np.ndarray] = field(default_factory=list)


@dataclass
class WorldResult:
    matrix: np.ndarray  # 4x4: world (units) = M @ [x_solve, 1]
    block: WorldFrame
    per_frame_scale: dict[int, float] = field(default_factory=dict)


def _ext(solve: CameraSolve) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    return {
        e.frame: (np.asarray(e.rotation_matrix, np.float64), np.asarray(e.translation, np.float64))
        for e in solve.extrinsics
    }


def _k_at(solve: CameraSolve, w: int, h: int) -> tuple[float, float, float, float]:
    i = solve.intrinsics
    sx, sy = w / float(i.width_px), h / float(i.height_px)
    return float(i.fx_px) * sx, float(i.fy_px) * sy, float(i.cx_px) * sx, float(i.cy_px) * sy


def _project(
    xyz: np.ndarray, rot: np.ndarray, trans: np.ndarray, k: tuple[float, float, float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World points -> (u, v, distance along the view) for a GL camera."""
    fx, fy, cx, cy = k
    cam = (xyz - trans) @ rot
    z = -cam[:, 2]
    safe = np.maximum(z, 1e-9)
    return cx + fx * cam[:, 0] / safe, cy - fy * cam[:, 1] / safe, z


def solve_points(solve: CameraSolve) -> np.ndarray:
    """The solve's points without outliers (same filter as the display cloud)."""
    if not solve.points:
        return np.zeros((0, 3))
    pts = np.array([p.xyz for p in solve.points], np.float64)
    err = np.array([p.reprojection_error_px for p in solve.points], np.float64)
    seen = np.array([p.track_length for p in solve.points], np.int64)
    cams = np.array([e.translation for e in solve.extrinsics], np.float64)
    near = cams[:: max(1, len(cams) // 8)]
    dist = np.linalg.norm(pts[:, None] - near[None], axis=2).min(1)
    ok = (err <= max(2.0, 3.0 * float(np.median(err)))) & (dist <= np.percentile(dist, 98))
    if int((seen >= 3).sum()) >= 50:
        ok &= seen >= 3
    return pts[ok] if int(ok.sum()) >= 50 else pts


def reliable_ref_frame(solve: CameraSolve, wanted: int | None = None) -> int:
    """`wanted` when it is solved, else the first registered frame whose
    reprojection error is within 2x the shot median."""
    frames = sorted(e.frame for e in solve.extrinsics)
    if wanted is not None and int(wanted) in frames:
        return int(wanted)
    err = solve.quality.per_frame_reprojection_error_px
    if err:
        med = float(np.median([err[f] for f in frames if f in err] or [0.0]))
        for f in frames:
            if f in err and err[f] <= 2.0 * med:
                return f
    return frames[0]


def _fit(mask: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """A bool mask resampled (nearest) to `shape`."""
    m = np.asarray(mask, bool)
    if m.shape == shape[:2]:
        return m
    yy = (np.arange(shape[0]) * m.shape[0] // shape[0]).clip(0, m.shape[0] - 1)
    xx = (np.arange(shape[1]) * m.shape[1] // shape[1]).clip(0, m.shape[1] - 1)
    return m[yy][:, xx]


def _usable(sample: DepthSample) -> np.ndarray:
    d = np.asarray(sample.depth, np.float64)
    gy, gx = np.gradient(d)
    keep = (d > 1e-4) & (np.hypot(gx, gy) / np.maximum(d, 1e-4) < 0.03)
    if sample.static is not None:
        keep &= _fit(sample.static, d.shape)
    return keep


def scale_from_depth(
    solve: CameraSolve, samples: list[DepthSample], min_points: int = 30
) -> tuple[float | None, float | None, dict[int, float]]:
    """(metres per solve unit, frame-to-frame spread MAD/median, per frame)."""
    ext = _ext(solve)
    pts = solve_points(solve)
    per: dict[int, float] = {}
    for s in samples:
        if s.frame not in ext or len(pts) == 0:
            continue
        h, w = s.depth.shape[:2]
        k = _k_at(solve, w, h)
        keep = _usable(s)
        u, v, z = _project(pts, *ext[s.frame], k)
        m = (z > 0) & (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
        ui, vi = u[m].astype(np.int64), v[m].astype(np.int64)
        good = keep[vi, ui]
        if int(good.sum()) < min_points:
            continue
        per[s.frame] = float(np.median(s.depth[vi[good], ui[good]] / z[m][good]))
    if not per:
        return None, None, per
    vals = np.array(list(per.values()))
    scale = float(np.median(vals))
    return scale, float(np.median(np.abs(vals / scale - 1.0))), per


def lift_static(
    solve: CameraSolve,
    samples: list[DepthSample],
    per_frame: dict[int, float],
    stride: int = 6,
    max_points: int = 100_000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Static pixels of the sampled frames in the solve's world (solve units),
    each frame tied to the solve by its own scale, and their normals (world,
    zero where the sample has none)."""
    ext = _ext(solve)
    xs: list[np.ndarray] = []
    ns: list[np.ndarray] = []
    for s in samples:
        if s.frame not in per_frame:
            continue
        h, w = s.depth.shape[:2]
        k = _k_at(solve, w, h)
        keep = _usable(s)
        vv, uu = np.nonzero(keep[::stride, ::stride])
        vv, uu = vv * stride, uu * stride
        zs = s.depth[vv, uu].astype(np.float64) / per_frame[s.frame]
        pu, pv = uu + 0.5, vv + 0.5  # pixel centres (cx = W / 2 convention)
        cam = np.stack([(pu - k[2]) / k[0] * zs, -(pv - k[3]) / k[1] * zs, -zs], -1)
        rot, trans = ext[s.frame]
        xs.append(cam @ rot.T + trans)
        if s.normal is not None and s.normal.shape[:2] == (h, w):
            n_gl = np.asarray(s.normal[vv, uu], np.float64) * np.array([1.0, -1.0, -1.0])
            ns.append(n_gl @ rot.T)
        else:
            ns.append(np.zeros((len(vv), 3)))
    if not xs:
        return np.zeros((0, 3)), np.zeros((0, 3))
    x, n = np.concatenate(xs), np.concatenate(ns)
    if len(x) > max_points:
        pick = np.sort(np.random.default_rng(seed).choice(len(x), max_points, replace=False))
        x, n = x[pick], n[pick]
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return x, np.where(ln > 1e-9, n / np.maximum(ln, 1e-9), 0.0)


@dataclass
class Plane:
    normal: np.ndarray  # unit, pointing up (towards the camera's mean up)
    centre: np.ndarray
    kind: str  # "floor" | "ceiling" | "mixed"
    inliers: np.ndarray  # bool over the cloud
    residual: float  # median |distance| of the inliers
    normals_up: np.ndarray | None  # median depth-pass normal of the inliers, as an up vector


def horizontal_planes(
    x: np.ndarray,
    n: np.ndarray,
    cams: np.ndarray,
    up_prior: np.ndarray,
    *,
    max_planes: int = 3,
    iters: int = 3000,
    seed: int = 0,
) -> list[Plane]:
    """Up to `max_planes` near-horizontal planes (RANSAC + least squares)."""
    rng = np.random.default_rng(seed)
    if len(x) < PLANE_MIN_POINTS:
        return []
    band = PLANE_BAND_FRAC * float(np.median(np.linalg.norm(x - cams.mean(0), axis=1)))
    cos_tilt = math.cos(math.radians(PLANE_MAX_TILT_DEG))
    # A point belongs to a plane only if its depth-pass normal agrees with it
    # (when the depth pass gave normals): the foot of a wall sits inside the
    # distance band of the floor but faces sideways.
    has_n = np.linalg.norm(n, axis=1) > 0.5 if len(n) == len(x) else np.zeros(len(x), bool)

    def facing(pp_n: np.ndarray, pp_has: np.ndarray, nn: np.ndarray) -> np.ndarray:
        return ~pp_has | (np.abs(pp_n @ nn) >= cos_tilt)

    out: list[Plane] = []
    rest = np.ones(len(x), bool)
    for _ in range(max_planes):
        idx = np.nonzero(rest)[0]
        if len(idx) < PLANE_MIN_POINTS:
            break
        p, pn, ph = x[idx], n[idx] if len(n) == len(x) else np.zeros_like(x[idx]), has_n[idx]
        best_n, best_a, best = None, None, 0
        for _ in range(iters):
            a, b, c = p[rng.choice(len(p), 3, replace=False)]
            nn = np.cross(b - a, c - a)
            ln = float(np.linalg.norm(nn))
            if ln < 1e-12:
                continue
            nn /= ln
            if abs(float(nn @ up_prior)) < cos_tilt:
                continue
            cnt = int(((np.abs((p - a) @ nn) < band) & facing(pn, ph, nn)).sum())
            if cnt > best:
                best_n, best_a, best = nn, a, cnt
        if best_n is None or best_a is None:
            break
        # Least-squares refits on a narrowing band: one refit keeps a plane
        # that leans onto the foot of the walls; a few walk it onto the floor.
        nn, centre = best_n, best_a
        for k in range(4):
            q = p[(np.abs((p - centre) @ nn) < band / (1.0 + k)) & facing(pn, ph, nn)]
            if len(q) < 3:
                break
            centre = q.mean(0)
            nn = np.linalg.svd(q - centre, full_matrices=False)[2][-1]
        if float(nn @ up_prior) < 0:
            nn = -nn
        inl_local = (np.abs((p - centre) @ nn) < band) & facing(pn, ph, nn)
        mask = np.zeros(len(x), bool)
        mask[idx[inl_local]] = True
        if int(mask.sum()) < max(PLANE_MIN_POINTS, PLANE_MIN_SHARE * len(x)):
            break
        side = (cams - centre) @ nn
        kind = "floor" if np.all(side > 0) else "ceiling" if np.all(side < 0) else "mixed"
        nrm = n[mask]
        nrm = nrm[np.linalg.norm(nrm, axis=1) > 0.5]
        normals_up = None
        if len(nrm) >= 50:
            # Depth-pass normals face the camera: up on a floor, down on a ceiling.
            u2 = np.median(-nrm if kind == "ceiling" else nrm, axis=0)
            if np.linalg.norm(u2) > 1e-9:
                normals_up = u2 / np.linalg.norm(u2)
        out.append(
            Plane(
                normal=nn,
                centre=centre,
                kind=kind,
                inliers=mask,
                residual=float(np.median(np.abs((x[mask] - centre) @ nn))),
                normals_up=normals_up,
            )
        )
        rest &= ~mask
    return out


def _erode(mask: np.ndarray, r: int) -> np.ndarray:
    """Binary erosion by a (2r+1) square, numpy only."""
    if r <= 0:
        return mask
    pad = np.pad(mask, r, constant_values=False)
    h, w = mask.shape
    out = np.ones_like(mask)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out &= pad[dy : dy + h, dx : dx + w]
    return out


@dataclass
class PersonMeasure:
    frame: int
    height: float  # world units before the unit knob (metres)
    ground: float  # height of the feet along up, in the scaled solve frame (metres)
    px: int  # height in pixels


def measure_people(
    solve: CameraSolve,
    samples: list[DepthSample],
    up: np.ndarray,
    scale: float,
    per_frame: dict[int, float],
    stats: dict[str, int] | None = None,
) -> list[PersonMeasure]:
    """Standing people seen whole, measured in the scaled solve frame
    (metres): height along `up` and where their feet are along `up`.
    Depth = median depth pass over the eroded mask, each frame tied to the
    solve by its own scale (as the lifted cloud); head and feet = the top
    and bottom edges of the mask at that depth. People hidden at the head or
    the feet, and implausible heights, are left out (counted in `stats`)."""
    ext = _ext(solve)
    out: list[PersonMeasure] = []
    count = stats if stats is not None else {}
    count.setdefault("rejected_occluded", 0)
    count.setdefault("rejected_height", 0)
    for s in samples:
        if not s.people or s.frame not in ext:
            continue
        d = np.asarray(s.depth, np.float64)
        h, w = d.shape[:2]
        fx, fy, cx, cy = _k_at(solve, w, h)
        to_m = scale / per_frame[s.frame] if s.frame in per_frame else 1.0
        rot, trans = ext[s.frame]
        fitted = [_fit(mask, d.shape) for mask in s.people]
        for i, m in enumerate(fitted):
            ys, xs = np.nonzero(m)
            if len(ys) == 0:
                continue
            top, bot, left, right = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
            hp, wp = bot - top + 1, right - left + 1
            mv, mh = max(1, round(0.01 * h)), max(1, round(0.01 * w))
            whole = top >= mv and bot <= h - 1 - mv and left >= mh and right <= w - 1 - mh
            if not whole or hp < max(PERSON_MIN_PX, PERSON_MIN_FRAC * h):
                continue
            if hp < PERSON_MIN_ASPECT * wp:
                continue
            core = _erode(m, max(1, round(0.05 * wp))) & (d > 1e-4)
            vals = d[core] if int(core.sum()) >= 20 else d[m & (d > 1e-4)]
            if len(vals) == 0:
                continue
            z_raw = float(np.median(vals))
            others = np.zeros_like(m)
            for j, o in enumerate(fitted):
                if j != i:
                    others |= o
            if _hidden_edge(d, m, others, ys, xs, top, bot, hp, z_raw):
                count["rejected_occluded"] += 1
                continue
            z = z_raw * to_m
            band = max(1, round(0.03 * hp))
            u_head = float(np.median(xs[ys < top + band])) + 0.5
            u_foot = float(np.median(xs[ys > bot - band])) + 0.5
            ph = np.array([(u_head - cx) / fx * z, -(top - cy) / fy * z, -z])
            pf = np.array([(u_foot - cx) / fx * z, -(bot + 1 - cy) / fy * z, -z])
            height = float((rot @ (ph - pf)) @ up)
            if not PERSON_HEIGHT_RANGE_M[0] <= height <= PERSON_HEIGHT_RANGE_M[1]:
                count["rejected_height"] += 1
                continue
            out.append(
                PersonMeasure(
                    frame=s.frame,
                    height=height,
                    ground=float((trans * scale + rot @ pf) @ up),
                    px=hp,
                )
            )
    return out


def _hidden_edge(
    d: np.ndarray,
    m: np.ndarray,
    others: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    top: int,
    bot: int,
    hp: int,
    z: float,
) -> bool:
    """True when something is in front of the person just above the head or
    just below the feet (nearer in depth, or another person's mask)."""
    h = d.shape[0]
    b = max(2, round(0.03 * hp))
    for rows, edge in (
        (slice(max(0, top - b), top), ys < top + b),
        (slice(bot + 1, min(h, bot + 1 + b)), ys > bot - b),
    ):
        cols = slice(int(xs[edge].min()), int(xs[edge].max()) + 1)
        zone_d, zone_o = d[rows, cols], others[rows, cols]
        if zone_d.size == 0:
            continue
        if bool(zone_o.any()):
            return True
        valid = zone_d[zone_d > 1e-4]
        if len(valid) and float(np.median(valid)) < PERSON_OCCLUDER_FRAC * z:
            return True
    return False


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(math.degrees(math.acos(min(1.0, abs(float(a @ b))))))


def _grade(value: float | None, good: float, weak: float) -> str:
    if value is None:
        return "LOW"
    return "GOOD" if value <= good else "WEAK" if value <= weak else "LOW"


def camera_limit(solve: CameraSolve) -> tuple[str, str]:
    """The best confidence a world on this camera can carry, and one sentence
    why ("" for a GOOD camera). A camera nobody checked is treated as WEAK."""
    return _CAMERA_LIMIT.get(str(solve.quality.verdict or ""), _CAMERA_UNCHECKED)


def _limited(label: str, best: str) -> str:
    """`label`, never above `best`. LOCKED (typed by the artist) and ASSUMED
    say where a part comes from: they stay."""
    if label in ("LOCKED", "ASSUMED"):
        return label
    return max(label, best, key=lambda c: _RANK.get(c, 2))


def compute_world(
    solve: CameraSolve,
    samples: list[DepthSample],
    *,
    units: str = "m",
    ref_frame: int | None = None,
    camera_height_m: float = 1.6,
    known_distance: dict[str, Any] | None = None,
    scale_override: float | None = None,
    person: str = "off",
    seed: int = 0,
) -> WorldResult | None:
    """The world transform for `solve`, or None when no scale can be found."""
    if units not in ("m", "cm"):
        raise ValueError(f"world_units must be 'm' or 'cm', got {units!r}")
    if person not in PERSON_MODES:
        raise ValueError(f"world_person must be one of {PERSON_MODES}, got {person!r}")
    ext = _ext(solve)
    frames = sorted(ext)
    if not frames:
        return None
    notes: list[str] = []
    s, spread, per = scale_from_depth(solve, samples)
    scale_frames = len(per)
    if scale_override is not None:
        s_used, scale_src, scale_conf = float(scale_override), "world_scale (artist)", "LOCKED"
    elif s is not None:
        s_used, scale_src, scale_conf = (
            s,
            "depth pass on static points",
            _grade(spread, SCALE_GOOD, SCALE_WEAK),
        )
    elif solve.conventions.units == "metres":
        s_used, scale_src, scale_conf = 1.0, "the solve's own metres (one depth frame)", "LOW"
        notes.append("no sampled frame had enough static points to measure the scale")
    else:
        return None

    cams = np.array([ext[f][1] for f in frames])
    up_prior = np.mean([ext[f][0][:, 1] for f in frames], axis=0)
    up_prior /= np.linalg.norm(up_prior)
    per_for_cloud = per or {f.frame: s_used for f in samples if f.frame in ext}
    x, n = lift_static(solve, samples, per_for_cloud, seed=seed)
    xm, cm = x * s_used, cams * s_used
    planes = horizontal_planes(xm, n, cm, up_prior, seed=seed)
    floor = max(
        (p for p in planes if p.kind == "floor"), key=lambda p: p.inliers.sum(), default=None
    )
    ceil = max(
        (p for p in planes if p.kind == "ceiling"), key=lambda p: p.inliers.sum(), default=None
    )
    chosen = floor or ceil
    if chosen is not None:
        up = chosen.normal
        up_src = f"{chosen.kind} plane"
        up_vs_n = angle_deg(up, chosen.normals_up) if chosen.normals_up is not None else None
        up_conf = _grade(up_vs_n, UP_GOOD_DEG, UP_WEAK_DEG)
    else:
        up, up_src, up_vs_n, up_conf = up_prior, "mean camera up", None, "LOW"

    ref = reliable_ref_frame(solve, ref_frame)
    c_ref = ext[ref][1] * s_used
    people_stats: dict[str, int] = {}
    people = (
        measure_people(solve, samples, up, s_used, per, people_stats) if person != "off" else []
    )
    feet_h = feet_spread = None
    if len(people) >= PERSON_MIN_MEASURES:
        g = np.array([pm.ground for pm in people])
        g_med = float(np.median(g))
        feet_h = float(c_ref @ up) - g_med
        feet_spread = float(np.median(np.abs(g - g_med))) / max(abs(feet_h), 1e-6)
    resid: float | None
    if floor is not None:
        ground = float(floor.centre @ up)
        ground_src = "floor plane"
        cam_h = float(c_ref @ up) - ground
        resid = floor.residual / max(cam_h, 1e-6)
        ground_conf = _grade(resid, GROUND_GOOD, GROUND_WEAK)
    elif person == "ground" and feet_h is not None and feet_h > 0:
        cam_h = feet_h
        ground = float(c_ref @ up) - cam_h
        ground_src = f"person feet ({len(people)} measures)"
        resid = feet_spread
        ground_conf = _grade(resid, PERSON_GOOD, PERSON_WEAK)
    else:
        ground = float(c_ref @ up) - float(camera_height_m)
        ground_src = f"ASSUMED camera height {float(camera_height_m):.2f} m (no floor in view)"
        cam_h, resid, ground_conf = float(camera_height_m), None, "ASSUMED"

    fwd = -ext[ref][0][:, 2]
    fh = fwd - float(fwd @ up) * up
    if float(np.linalg.norm(fh)) < 0.2:  # looking straight down / up: use image up
        img_up = ext[ref][0][:, 1]
        fh = img_up - float(img_up @ up) * up
        notes.append("camera near vertical at the reference frame: heading from its image up")
    fh /= np.linalg.norm(fh)
    z_ax = -fh
    x_ax = np.cross(up, z_ax)
    x_ax /= np.linalg.norm(x_ax)
    rot = np.stack([x_ax, up, z_ax])  # rows: world axes in the solve's orientation
    origin = c_ref - (float(c_ref @ up) - ground) * up

    plane_rows: list[dict[str, float | int | str]] = [
        {
            "kind": p.kind,
            "points": int(p.inliers.sum()),
            "height_m": float((p.centre - origin) @ up),
            "residual_m": p.residual,
            "tilt_vs_up_deg": angle_deg(p.normal, up),
        }
        for p in planes
    ]
    # Artist lock: a distance read in THIS camera's world output (same settings).
    if known_distance and scale_override is None:
        a = np.asarray(known_distance["points"][0], np.float64)
        b = np.asarray(known_distance["points"][1], np.float64)
        unit_m = 0.01 if units == "cm" else 1.0
        measured_m = float(np.linalg.norm(a - b)) * unit_m
        if measured_m <= 0:
            raise ValueError("world_known_distance: the two points are the same")
        factor = float(known_distance["metres"]) / measured_m
        s_used *= factor
        origin = origin * factor
        cam_h *= factor
        for row in plane_rows:
            row["height_m"] = float(row["height_m"]) * factor
            row["residual_m"] = float(row["residual_m"]) * factor
        for pm in people:
            pm.height *= factor
        if feet_h is not None:
            feet_h *= factor
        scale_src, scale_conf = f"known distance (artist), x{factor:.4f} on {scale_src}", "LOCKED"

    u_mul = 100.0 if units == "cm" else 1.0
    m = np.eye(4)
    m[:3, :3] = rot * s_used * u_mul
    m[:3, 3] = -(rot @ origin) * u_mul

    people_row: dict[str, float | int | str] | None = None
    if person != "off":
        hs = np.array([pm.height for pm in people])
        people_row = {"mode": person, "measures": len(people), **people_stats}
        if len(people):
            h_med = float(np.median(hs))
            people_row["height_m"] = h_med
            people_row["height_spread"] = float(np.median(np.abs(hs / h_med - 1.0)))
            people_row["frames"] = len({pm.frame for pm in people})
        if feet_h is not None and feet_spread is not None:
            people_row["camera_height_from_feet_m"] = feet_h
            people_row["feet_spread"] = feet_spread
        if len(people) < PERSON_MIN_MEASURES:
            notes.append(
                f"world_person: {len(people)} standing people seen whole on the sampled frames "
                f"(needs {PERSON_MIN_MEASURES})"
            )

    # Labels only: the numbers and the matrix above do not depend on the verdict.
    best, why = camera_limit(solve)
    scale_conf, up_conf, ground_conf = (
        _limited(c, best) for c in (scale_conf, up_conf, ground_conf)
    )
    if why:
        notes.insert(0, why)
    worst = max((scale_conf, up_conf, ground_conf, best), key=lambda c: _RANK.get(c, 2))
    overall = "GOOD" if _RANK.get(worst, 2) == 0 else "WEAK" if _RANK[worst] == 1 else "LOW"
    block = WorldFrame(
        units=units,
        scale_m_per_solve_unit=s_used,
        scale_source=scale_src,
        scale_spread=spread,
        scale_frames=scale_frames,
        scale_confidence=scale_conf,
        up_source=up_src,
        up_vs_normals_deg=up_vs_n,
        up_confidence=up_conf,
        ground_source=ground_src,
        ground_residual_frac=resid,
        ground_confidence=ground_conf,
        camera_height_m=cam_h,
        ref_frame=ref,
        from_solve_4x4=m.tolist(),
        confidence=overall,
        planes=plane_rows,
        notes=notes,
        people=people_row,
    )
    return WorldResult(matrix=m, block=block, per_frame_scale=per)


def apply_world(solve: CameraSolve, result: WorldResult) -> CameraSolve:
    """A copy of `solve` moved into the world: camera path, rotations, Euler
    angles and points. Intrinsics are untouched (a similarity keeps every
    projection)."""
    from live_action_aov.passes.camera.pycolmap_track import rotation_matrix_to_euler_zxy_deg

    m = result.matrix
    lin = m[:3, :3]
    s = float(np.cbrt(np.linalg.det(lin)))
    rot = lin / s
    out = solve.model_copy(deep=True)
    for e in out.extrinsics:
        r = rot @ np.asarray(e.rotation_matrix, np.float64)
        e.rotation_matrix = tuple(tuple(row) for row in r.tolist())  # type: ignore[assignment]
        e.translation = tuple((lin @ np.asarray(e.translation, np.float64) + m[:3, 3]).tolist())
        e.rotation_euler_zxy_deg = rotation_matrix_to_euler_zxy_deg(r)
    for p in out.points:
        p.xyz = tuple((lin @ np.asarray(p.xyz, np.float64) + m[:3, 3]).tolist())
    b = result.block
    why = camera_limit(solve)[1]
    out.schema_version = "1.1"
    out.conventions.units = "metres" if b.units == "m" else "centimetres"
    out.conventions.unit_note = (
        f"World: Y up, ground at Y = 0 ({b.ground_source}), origin under the camera at frame "
        f"{b.ref_frame}, looking down -Z there. Scale from {b.scale_source} "
        f"({b.scale_confidence}); overall {b.confidence}. {why + ' ' if why else ''}"
        "An estimate, not a survey."
    )
    out.world = b
    return out


__all__ = [
    "DepthSample",
    "PersonMeasure",
    "Plane",
    "WorldResult",
    "angle_deg",
    "apply_world",
    "camera_limit",
    "compute_world",
    "horizontal_planes",
    "lift_static",
    "measure_people",
    "reliable_ref_frame",
    "scale_from_depth",
    "solve_points",
]
