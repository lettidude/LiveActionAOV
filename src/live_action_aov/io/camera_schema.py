"""Camera-track JSON sidecar schema (spec §20.5).

This is the permanent record for every camera-track pass. `.nk` / `.abc` /
`.fbx` exports all derive from it, so once this shape is pinned it's cheap
to add new exporters later.

Axis convention:
- World is Y-up right-handed (matches Maya / Houdini / Nuke / Blender
  import interpretation).
- Camera local frame is OpenGL (+X right, +Y up, +Z back from look).
  `rotation_matrix` is `world_from_camera` in that convention.
- `rotation_euler_zxy_deg` is the Euler decomposition for Nuke's default
  `rot_order ZXY` (degrees). The matrix is the source of truth; if a
  downstream tool prefers a different rot_order the importer can
  re-decompose from the matrix without a re-solve.

Units: arbitrary in v2a — pycolmap's incremental SfM doesn't recover
metric scale. `conventions.units == "unitless"` flags this. Scale
recovery (from Depth Pro or user-hint) is a v2b task (spec §20.4).
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    model_serializer,
)

#: Horizontal FOV (degrees) a real rectilinear lens can have. 5 deg is a
#: ~285 mm lens on a Super 35 film back (~410 mm on full frame); 130 deg is
#: past the widest rectilinear cine primes (an 8 mm on Super 35 is ~115 deg).
#: A pinhole camera nearer to 0 or 180 deg is a solver that went wrong, not
#: a lens: its focal must never reach a camera or a geometry pass.
PLAUSIBLE_FOV_X_DEG: tuple[float, float] = (5.0, 130.0)


def fov_x_deg(fx_px: float, width_px: float) -> float | None:
    """Horizontal FOV (degrees) of a pinhole camera, None without a focal."""
    if fx_px <= 0 or width_px <= 0:
        return None
    return math.degrees(2.0 * math.atan(width_px / (2.0 * fx_px)))


def plausible_fov_x(
    fov: float | None, bounds: tuple[float, float] | None = PLAUSIBLE_FOV_X_DEG
) -> bool:
    """True when `fov` (degrees) is a lens a camera can have; `bounds` None
    turns the check off (any finite FOV passes)."""
    if fov is None or not math.isfinite(fov):
        return False
    if bounds is None:
        return True
    return float(bounds[0]) <= fov <= float(bounds[1])


class ShotRef(BaseModel):
    """Enough of the Shot to identify what was solved, without dragging
    the full Shot schema into the sidecar."""

    model_config = ConfigDict(extra="forbid")

    name: str = ""
    plate_source: str = ""
    frame_range: tuple[int, int] = (0, 0)
    resolution: tuple[int, int] = (0, 0)
    pixel_aspect: float = 1.0


class BackendInfo(BaseModel):
    """Which solver produced the result + knobs it was given."""

    model_config = ConfigDict(extra="forbid")

    name: str
    version: str
    matcher: str = "sequential"
    sequential_overlap: int = 10
    camera_model: str = "PINHOLE"
    sift_max_features: int = 4096
    max_image_size: int = 1920
    mapper: str = "incremental"
    # SAM 3 object labels whose (dilated) masks were excluded from features.
    masked_labels: list[str] = Field(default_factory=list)


class Conventions(BaseModel):
    """Coordinate / unit declarations so importers can't silently mis-read."""

    model_config = ConfigDict(extra="forbid")

    axis_system: str = "y_up_rh"
    camera_convention: str = "opengl"
    rot_order: str = "ZXY"
    angle_unit: str = "degrees"
    units: str = "unitless"
    unit_note: str = (
        "Structure-from-motion has no absolute scale: the camera and the point "
        "cloud are consistent with each other but not in metres. Scale the rig "
        "to a known distance in the comp if you need world units."
    )


class Intrinsics(BaseModel):
    """Shared intrinsics for the clip (v2a assumes single camera = SINGLE mode)."""

    model_config = ConfigDict(extra="forbid")

    mode: str = "shared"
    fx_px: float
    fy_px: float
    cx_px: float
    cy_px: float
    width_px: int
    height_px: int
    haperture_mm_hint: float = 24.892
    vaperture_mm_hint: float = 18.669
    focal_mm_hint: float | None = None
    distortion_model: str = "pinhole"
    distortion_params: list[float] = Field(default_factory=list)
    source: str = "colmap_solver"


class Extrinsic(BaseModel):
    """One per registered frame. Frames that failed to register are omitted;
    `CameraSolve.unregistered_frames` lists them so importers can interpolate
    or leave keyframes blank."""

    model_config = ConfigDict(extra="forbid")

    frame: int
    translation: tuple[float, float, float]
    rotation_euler_zxy_deg: tuple[float, float, float]
    rotation_matrix: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]


class ScenePoint(BaseModel):
    """One 3D feature point. Sparse set — SfM typically resolves a few
    thousand per clip. Consumers use these as survey points in viewports."""

    model_config = ConfigDict(extra="forbid")

    xyz: tuple[float, float, float]
    color_rgb: tuple[int, int, int] = (255, 255, 255)
    reprojection_error_px: float = 0.0
    track_length: int = 0


class RefereeFrame(BaseModel):
    """The held-out referee's result on one frame (`Quality.frames`).

    `heldout_median_px`: median reprojection error, at plate resolution, of
    the referee's points on this frame, measured with points the camera was
    not fitted to; None when the frame could not be tested. `n_points`: how
    many points that median is over. `ok`: the camera has a pose on this
    frame and the referee could test it with enough points; a tested frame
    with a large error stays `ok` (its error says how far off it is). The
    names match `pnp_report.json` and the `frames` block of the camera-check
    sidecar, so their readers take this block as it is."""

    model_config = ConfigDict(extra="forbid")

    heldout_median_px: float | None = None
    n_points: int = 0
    ok: bool = False


class Quality(BaseModel):
    """Metrics that let a compositor decide whether to trust the solve
    without rendering. `solve_confidence` aggregates the per-frame errors
    into a 0..1 score for traffic-light UI."""

    model_config = ConfigDict(extra="forbid")

    per_frame_reprojection_error_px: dict[int, float] = Field(default_factory=dict)
    aggregate_reprojection_error_px: float = 0.0
    tracked_points_count: dict[int, int] = Field(default_factory=dict)
    registered_frame_count: int = 0
    total_frame_count: int = 0
    solve_confidence: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    # Independent held-out check of the camera: GOOD / WEAK / FAILED and the
    # median held-out error at plate resolution. Points kept out of the fit
    # (depth-anchored PnP) or KLT tracks held out frame by frame against
    # the fixed poses (SfM, nodal). Every camera the pass writes has one;
    # "" / None only in a JSON written before the referee existed.
    verdict: str = ""
    heldout_error_px: float | None = None
    # The referee's parallax call: True = the camera travels less than 2 % of
    # the scene depth (a pan, or a plate with no parallax), so depth, scale
    # and a splat are off the table whatever `backend.mapper` says. None =
    # no referee ran.
    nodal: bool | None = None
    # The referee frame by frame, every frame of the solve (plate frame
    # numbers): a shot median can hide a few bad frames, this shows them.
    # Empty in a JSON written before it existed.
    frames: dict[int, RefereeFrame] = Field(default_factory=dict)


class WorldFrame(BaseModel):
    """Where the camera was put by the `world_frame` option (absent when off).

    The solve is moved into a vendor-style world: metric scale, ground at
    Y = 0, +Y up, origin on the ground under the camera at `ref_frame`, the
    camera looking down -Z there. `from_solve_4x4` maps a raw-solve point
    (column vector, homogeneous) into this world, so the raw solve and the
    COLMAP model next to the camera stay usable. Every part says where it
    came from and how far to trust it (GOOD / WEAK / LOW, or LOCKED / ASSUMED),
    never more than the camera itself (`quality.verdict`)."""

    model_config = ConfigDict(extra="forbid")

    units: str = "m"  # "m" | "cm"
    scale_m_per_solve_unit: float = 1.0
    scale_source: str = ""
    scale_spread: float | None = None
    scale_frames: int = 0
    scale_confidence: str = ""
    up_source: str = ""
    up_vs_normals_deg: float | None = None
    up_confidence: str = ""
    ground_source: str = ""
    ground_residual_frac: float | None = None
    ground_confidence: str = ""
    camera_height_m: float = 0.0
    ref_frame: int = 0
    from_solve_4x4: list[list[float]] = Field(default_factory=list)
    confidence: str = ""
    planes: list[dict[str, float | int | str]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    # Only with `world_person` on: standing people measured in the world
    # (median height, how many, spread, camera height implied by their feet).
    # Left out of the JSON when None, so a world written without it is unchanged.
    people: dict[str, float | int | str] | None = None

    @model_serializer(mode="wrap")
    def _drop_empty_people(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        out: dict[str, Any] = handler(self)
        if out.get("people", 0) is None:
            out.pop("people")
        return out


class CameraSolve(BaseModel):
    """Top-level container written verbatim to `<shot>.camera.json`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    shot: ShotRef = Field(default_factory=ShotRef)
    backend: BackendInfo
    conventions: Conventions = Field(default_factory=Conventions)
    intrinsics: Intrinsics
    extrinsics: list[Extrinsic] = Field(default_factory=list)
    unregistered_frames: list[int] = Field(default_factory=list)
    points: list[ScenePoint] = Field(default_factory=list)
    quality: Quality = Field(default_factory=Quality)
    # Only with the `world_frame` option: the JSON leaves the key out when None,
    # so a camera written without it is unchanged.
    world: WorldFrame | None = None
    # The lens range the solver judged this camera with (None = check off),
    # so a pass that takes its focal (the metric depth) agrees with it. Not written to
    # the JSON: a solve read back from disk gets the default range.
    _lens_fov_x_deg_range: tuple[float, float] | None = PrivateAttr(default=PLAUSIBLE_FOV_X_DEG)


__all__ = [
    "BackendInfo",
    "CameraSolve",
    "Conventions",
    "Extrinsic",
    "Intrinsics",
    "Quality",
    "RefereeFrame",
    "ScenePoint",
    "ShotRef",
    "WorldFrame",
]
