# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Classical SfM camera track via pycolmap (BSD-3-Clause, commercial-safe).

pycolmap ships Windows/Linux/macOS wheels from PyPI — no C++ build, no CUDA
toolkit, no conda env; SIFT runs on CPU. That is why it is the v2a backend
(see the camera-backend decision notes): it installs everywhere.

Pipeline:
  1. Write each display-referred frame as a contrast-normalised (CLAHE)
     greyscale PNG at the solve resolution. CLAHE matters: on a dark,
     low-texture interior (ACTIONVFX PF0081) plain SIFT registered 2/32
     frames; with CLAHE + a lower peak threshold, 32/32 at <1 px.
  2. Optional exclusion masks: when a SAM 3 matte pass ran in the same job,
     every tracked object (people, cars, ... = things that move) is
     dilated and masked OUT of feature extraction — the matchmove
     "garbage matte" step, for free.
  3. SIFT extraction -> sequential matching (video) -> incremental (or
     global) mapping; the largest reconstruction is the solve.
  4. COLMAP's OpenCV cameras -> Y-up OpenGL world_from_camera, Nuke ZXY
     Eulers; intrinsics rescaled from the solve resolution to the plate.
  5. Sidecars in `<output>/camera/`: `<shot>.camera.json` (record),
     `<shot>.camera.nk` (Nuke Camera2), `<shot>.points.ply` (sparse cloud),
     `<shot>_colmap/` (COLMAP sparse model — what Gaussian-splat trainers
     and other SfM tools read).

Honest limits:
- Scale is arbitrary (no metric recovery).
- Default model is SIMPLE_PINHOLE (one focal, centred principal point);
  SIMPLE_RADIAL also solves k1, recorded in the JSON but NOT applied to
  the Nuke camera — undistort the plate if k1 matters.
- One focal for the whole clip (no zooms).
- Needs parallax: a locked-off or pure-pan shot cannot be triangulated.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.metadata
import importlib.util
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from live_action_aov.core import cancel, child
from live_action_aov.core.output_layout import CAMERA_DIR, file_name, run_stem, sub_dir
from live_action_aov.core.pass_base import (
    DeviceSupport,
    License,
    MacSupport,
    PassType,
    SidecarSpec,
    TemporalMode,
    UtilityPass,
)
from live_action_aov.core.work_dir import make_work_dir
from live_action_aov.io.camera_schema import (
    PLAUSIBLE_FOV_X_DEG,
    BackendInfo,
    CameraSolve,
    Conventions,
    Extrinsic,
    Intrinsics,
    Quality,
    RefereeFrame,
    ScenePoint,
    ShotRef,
    fov_x_deg,
    plausible_fov_x,
)
from live_action_aov.io.writers.nuke_script import render_nuke_camera_script
from live_action_aov.io.writers.usd import write_usd
from live_action_aov.passes.camera.lens_prior import LensPrior, focal_range_mm, lens_prior
from live_action_aov.passes.camera.moving_objects import (
    ObjectMotion,
    is_moving,
    measure_object_motion,
)
from live_action_aov.passes.matte.rank import kept_in_background

_log = logging.getLogger(__name__)

# OpenCV (+X right, +Y down, +Z forward) -> OpenGL (+X right, +Y up, +Z back):
# a 180 deg rotation about X (det = +1).
_OPENCV_TO_OPENGL_FLIP = np.diag([1.0, -1.0, -1.0])

_SUPPORTED_MODELS = ("SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL")


class PyColmapCameraPass(UtilityPass):
    """Classical SfM camera solve via pycolmap (VIDEO_CLIP, drives its own
    pipeline in `run_shot`; produces sidecars, no EXR channels)."""

    name = "camera_pycolmap"
    version = "0.2.0"
    license = License(
        spdx="BSD-3-Clause",
        commercial_use=True,
        commercial_tool_resale=True,
        notes=(
            "pycolmap / COLMAP are BSD-3-Clause (SIFT patent expired 2020). The depth fallback "
            "(`pnp_fallback`) and `world_frame` use Depth Anything 3 metric and LiteCalib, both "
            "Apache-2.0."
        ),
    )
    device_support = DeviceSupport(
        devices=("cpu",),
        mac=MacSupport.CPU,
        mac_notes="The COLMAP solve runs on the CPU. The PnP fallback is not tried on a Mac yet.",
    )
    pass_type = PassType.CAMERA
    temporal_mode = TemporalMode.VIDEO_CLIP
    needs_full_frame = True
    # SIFT wants display-referred contrast; scene-linear would crush shadows.
    input_colorspace = "srgb_display"

    produces_channels: list = []
    produces_sidecars = [
        SidecarSpec(name="camera", format="json"),
        SidecarSpec(name="camera_nk", format="nk"),
        SidecarSpec(name="camera_points", format="ply"),
    ]
    # Soft dep: SAM 3 masks exclude moving objects when SAM 3 is in the job.
    optional_artifacts = ["sam3_hard_masks", "forward_flow", "backward_flow"]
    # The solve itself, for downstream passes (Gaussian splat).
    provides_artifacts = ["camera_solve"]
    # No parallax (locked-off, pure pan) is a property of the shot, not a bug:
    # the run keeps its mattes / depth when the solve fails.
    footage_dependent = True

    DEFAULT_PARAMS: dict[str, Any] = {
        "matcher": "sequential",  # "sequential" (video) | "exhaustive" (short / unordered)
        "sequential_overlap": 10,
        "mapper": "incremental",  # "incremental" | "global" (GLOMAP-style, pycolmap 4)
        # Fewer solved frames than this = no camera (the run keeps the rest).
        "min_registered_fraction": 0.5,
        # The incremental mapper's initial pair is random, so the same plate
        # can register every frame on one run and lose the track on the next.
        # A short model is re-mapped with the next fixed seed (only the
        # mapping re-runs), which keeps most frames registered where a single
        # plain solve lost the track.
        "mapping_attempts": 4,
        # COLMAP starts from two frames that see the scene from different
        # places. When it finds no such pair, and the camera does not just
        # turn either: map the same matches once more, content with this
        # angle (degrees) between them. The camera is judged like any other
        # and has to beat the depth-anchored one. 0 = off.
        "small_start_angle_deg": 0.0,
        "camera_model": "SIMPLE_PINHOLE",
        # Long edge of the images SIFT sees. PF0081 (2048 wide): 2048 ->
        # 0.86 px / 62 s per 32 frames, 1024 -> 0.6 px@1K / 21 s. Handheld
        # tests: 1920 gives the same cameras as 2816 at a third of SIFT's RAM.
        # Above the proxy size the frames are read from the full-res plate.
        "max_image_size": 1920,
        # SIFT extraction threads. 0 = as many as fit in free RAM (each
        # thread holds ~0.25 GB per megapixel; all 32 threads at 2816 px
        # took +42 GB for ~10 s and could crash a long shot).
        "sift_num_threads": 0,
        "sift_max_features": 8192,
        # COLMAP default 0.0067 starves dark / low-contrast plates.
        "sift_peak_threshold": 0.002,
        "contrast_normalize": True,  # CLAHE before SIFT
        # SAM 3 exclusion: [] = every tracked object; or a list of labels.
        "mask_objects": True,
        "mask_labels": [],
        # Tracked objects that are NOT excluded: [] = none; "auto" = scenery
        # that stands still (tree, building, door: `matte.rank.STILL_WORDS`);
        # or a list of labels. A label in `mask_labels` is always excluded.
        "keep_labels": [],
        "mask_dilate_frac": 0.01,  # of the long edge, per side
        # Mask the SAM objects that MOVE (their flow against the motion the
        # camera predicts around them), whatever their label, plus every
        # label in `mask_labels` and `mask_always_labels` (masked moving or
        # not): a car driving through is masked, a parked car or a building
        # stays as texture for the solve. People and animals are never rigid
        # texture, and one walking along the camera's own path looks still
        # to the motion test, so they stay masked. An object too small to
        # measure is masked. Off = `mask_labels` alone (empty = every object).
        "mask_moving_objects": False,
        "mask_always_labels": ["person", "animal"],
        "moving_threshold": 0.004,  # residual motion, fraction of the long edge
        "moving_min_fraction": 0.2,  # of the frame pairs the object is in
        # Focal prior from the plate's lens metadata (focal length + sensor
        # size; without a sensor size in the header, the film back typed in
        # `haperture_mm`): COLMAP starts from the lens, the Nuke camera gets
        # the real film back, and a solved focal outside lens / (1 + t) ..
        # lens x (1 + t) is solved again with the focal locked to the lens -
        # the referee keeps the better of the two cameras. No metadata =
        # unchanged.
        "focal_from_metadata": False,
        "focal_tolerance": 0.25,
        # COLMAP runs on the CPU: release the GPU memory torch still caches
        # before it starts, and log what this run holds while it runs.
        "release_gpu_before_sfm": False,
        # Camera in two runs, so the CPU solve does not hold the GPU:
        # "masks" = the run with SAM saves the solve's masks next to the
        # camera (`camera/<shot>_sfm_masks/`) and stops before COLMAP; a
        # later camera-only run with `masks_dir` set to that folder solves.
        # That run stays on the CPU unless SfM and the nodal solve both fail:
        # the depth-anchored PnP fallback loads DA3 (`pnp_fallback: False`
        # keeps it CPU-only).
        "split_step": "off",
        "masks_dir": None,
        # Nuke film back (mm). Focal in mm is derived from this; the
        # vertical aperture follows the plate aspect.
        "haperture_mm": 24.892,
        # Horizontal FOV range (degrees) of a real lens. A focal outside it
        # (a solver that went wrong) is rejected: SfM's goes to the
        # fallbacks, a partial solve's is not handed to PnP (LiteCalib's FOV
        # instead), a camera that still has one is marked FAILED. None = off.
        "lens_fov_x_deg_range": PLAUSIBLE_FOV_X_DEG,
        # No parallax (tripod pan / tilt, or a locked-off camera): COLMAP's
        # mapper gives up, so solve rotation only from its verified matches
        # (passes/camera/nodal.py). Accepted only if it fits that well.
        "nodal_fallback": True,
        "nodal_max_error_px": 1.5,  # median, at solve resolution
        # Image motion below this fraction of the long edge cannot measure
        # the focal: use the lens metadata (ARRI FocalLength), else a guess.
        "nodal_min_motion": 0.03,
        # Neither fits (fast handheld action: COLMAP registers a handful of
        # frames, the camera translates): depth-anchored PnP
        # (passes/camera/pnp.py) - DA3 depth of the middle frame + its
        # corners tracked through the shot. Judged on held-out points
        # (every `pnp_holdout_every`-th one never enters the solve): GOOD /
        # WEAK limits are fractions of the image width. A FAILED camera is
        # still written when `pnp_keep_failed`, labelled "do not use".
        # The same limits judge COLMAP's camera (`_referee_sfm`) and the nodal
        # one (`_referee_nodal`): KLT corners tracked through the shot, held
        # out frame by frame against the fixed poses.
        "pnp_fallback": True,
        "pnp_holdout_every": 5,
        "pnp_good_frac": 0.0011,
        "pnp_weak_frac": 0.0027,
        "pnp_keep_failed": True,
        # Per-frame referee in the camera json (`quality.frames`): a frame is
        # `ok` when the referee tested it with at least this many points.
        "referee_min_points": 20,
        "pnp_fov_x_deg": None,  # horizontal FOV of the plate; None = LiteCalib's estimate
        "pnp_max_corners": 6000,
        # FOV sweep x0.85..x1.15 scored on held-out points (skipped when
        # pnp_fov_x_deg pins the FOV); depth gate on the anchor points and
        # an extra margin around tracked objects (of the long edge).
        "pnp_fov_sweep": True,
        "pnp_depth_range_m": (0.2, 60.0),
        "pnp_mask_grow_frac": 0.005,
        # "auto": LK, then LK guided by the job's flow pass (MegaFlow / RAFT)
        # when LK's camera is not GOOD; "klt" / "flow" force one of them.
        "pnp_tracker": "auto",
        # COLMAP (SIFT, matching, mapping) runs in its own process: a native
        # crash in pycolmap then loses the camera only, not every pass of the
        # run, and the fallbacks still get their turn. 0 = no time limit.
        "colmap_subprocess": True,
        "colmap_timeout_s": 0,
        # This process never loads pycolmap: everything that needs it runs
        # in the COLMAP child, which hands the result back as plain data
        # (passes/camera/colmap_plain.py). "auto" = on a Mac only, where
        # pycolmap and PyTorch cannot share a process; True / False force it.
        "colmap_isolate": "auto",
        "keep_workdir": False,
        # Vendor-style world (passes/camera/world_frame.py): "off" (default,
        # the camera stays in the solve's own frame) | "auto": metric scale
        # from DA3 on `world_samples` frames, ground at Y = 0, +Y up,
        # origin under the camera at the reference frame, looking down -Z.
        "world_frame": "off",
        "world_units": "m",  # "m" | "cm"
        "world_ref_frame": None,  # None = first reliable frame
        "world_camera_height_m": 1.6,  # used only when no floor is in view (ASSUMED)
        # Artist lock: {"points": [[x, y, z], [x, y, z]], "metres": d}, two
        # points read in this camera's world output (same settings).
        "world_known_distance": None,
        "world_scale": None,  # metres per solve unit, typed by the artist (LOCKED)
        "world_samples": 24,
        # People seen whole (SAM "person" masks in the same job): "off"
        # (default) | "check" = measured and reported in the world block |
        # "ground" = also set the ground from their feet when no floor is in view.
        "world_person": "off",
    }

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params)
        # A film back the artist typed (not the Nuke default) counts as a
        # sensor size for the lens prior.
        self._user_haperture = (params or {}).get("haperture_mm")
        for k, v in self.DEFAULT_PARAMS.items():
            self.params.setdefault(k, v)
        self._solve: CameraSolve | None = None
        self._first_attrs: dict[str, Any] = {}
        self._lens_prior: LensPrior | None = None
        self._motion: dict[int, ObjectMotion] = {}
        self._split_masks: Path | None = None
        self._split = False
        self._static_labels: list[str] = []
        self._hard_masks: dict[int, dict[str, Any]] = {}
        self._workdir: Path | None = None
        self._sparse_dir: Path | None = None
        # (solve frames' size, passes' size): the COLMAP model is in the
        # solve frames' pixels, written next to it as a scale sidecar.
        self._sizes: tuple[tuple[int, int], tuple[int, int]] | None = None
        self._masked_labels: list[str] = []
        self._lens_mm: float | None = None
        self._pnp_fov_source = ""
        self._pnp_fov_hint: float | None = None
        # Horizontal FOV of a partial solve rejected as no real lens, or None.
        self._pnp_fov_rejected: float | None = None
        # Why the solve left plain SfM for the nodal / PnP route (run report).
        self._route_why = ""
        # world_frame: the exported frames and COLMAP masks, and why it was not applied.
        self._frame_list: list[tuple[int, str]] = []
        self._mask_dir: Path | None = None
        self._world_skipped = ""

    # --- per-frame hooks unused (VIDEO_CLIP) ---
    def preprocess(self, frames: np.ndarray) -> Any:  # pragma: no cover
        raise NotImplementedError("camera_pycolmap is VIDEO_CLIP; use run_shot().")

    def infer(self, tensor: Any) -> Any:  # pragma: no cover
        raise NotImplementedError("camera_pycolmap is VIDEO_CLIP; use run_shot().")

    def postprocess(self, tensor: Any) -> dict[str, np.ndarray]:  # pragma: no cover
        raise NotImplementedError("camera_pycolmap is VIDEO_CLIP; use run_shot().")

    def ingest_artifacts(self, artifacts: dict[str, dict[int, Any]]) -> None:
        hard = artifacts.get("sam3_hard_masks") or {}
        self._hard_masks = next(iter(hard.values())) if hard else {}
        # A flow pass in the job (MegaFlow / RAFT): PnP tracks on its vectors.
        self._fwd_flow = dict(artifacts.get("forward_flow") or {})
        self._bwd_flow = dict(artifacts.get("backward_flow") or {})

    # --- shot entry point ---
    def run_shot(
        self, reader: Any, frame_range: tuple[int, int]
    ) -> dict[int, dict[str, np.ndarray]]:
        try:
            out = self._run_shot(reader, frame_range)
            self._apply_world_frame(reader)
            return out
        except BaseException:
            # The workdir holds plate frames: gone on any failure, whoever
            # the caller is (emit_sidecars only runs after a success).
            self._drop_workdir()
            raise

    def _run_shot(
        self, reader: Any, frame_range: tuple[int, int]
    ) -> dict[int, dict[str, np.ndarray]]:
        try:
            if pycolmap_isolated(self.params):
                if importlib.util.find_spec("pycolmap") is None:
                    raise ImportError("pycolmap")
            else:
                import pycolmap  # noqa: F401
        except ImportError as e:  # pragma: no cover — optional extra
            raise ImportError(
                "pycolmap is required for the camera track. "
                "Close the app and run update.bat (update.sh on Linux): it installs what is missing."
            ) from e
        model = str(self.params["camera_model"]).upper()
        if model not in _SUPPORTED_MODELS:
            raise ValueError(f"camera_model must be one of {_SUPPORTED_MODELS}, got {model!r}")

        n = int(frame_range[1]) - int(frame_range[0]) + 1
        cancel.tell("reading the frames", _SLOW_BASE_S + _SLOW_PER_FRAME_S * n)
        self._workdir = make_work_dir("laaov_colmap_")
        image_dir = self._workdir / "images"
        image_dir.mkdir(parents=True)
        frame_list, plate_wh, solve_wh = self._export_frames(reader, frame_range, image_dir)
        self._sizes = (solve_wh, plate_wh)
        if len(frame_list) < 3:
            raise RuntimeError(f"Camera track needs at least 3 frames; got {len(frame_list)}.")
        if self.params.get("focal_from_metadata"):
            self._setup_lens_prior(plate_wh)
        mask_dir = self._export_masks(frame_list, solve_wh)
        self._frame_list, self._mask_dir = frame_list, mask_dir
        if str(self.params.get("split_step", "off")).lower() == "masks":
            # First half of a split camera: the masks go next to the camera
            # (emit_sidecars), the CPU solve runs later in its own run.
            self._split, self._split_masks = True, mask_dir
            self._route_why = "split step: masks saved for a camera-only run (masks_dir)"
            _log.info(
                "Camera solve: split step - %s, COLMAP not run here. Solve in a camera-only "
                "run with masks_dir set to this shot's camera/<shot>_sfm_masks folder.",
                f"masks of {', '.join(self._masked_labels)} saved"
                if mask_dir is not None
                else "no SAM object to mask",
            )
            return {}
        if self.params.get("release_gpu_before_sfm"):
            release_gpu_for_cpu_step("COLMAP")
        min_frac = float(self.params.get("min_registered_fraction", 0.5))
        failure: RuntimeError | None = None
        prior_extra: dict[str, Any] | None = None
        try:
            solve_args = (self._workdir, image_dir, mask_dir, frame_list)
            prior_extra = self._colmap_lens_params(solve_wh, locked=False)
            rec = (
                self._solve_colmap(*solve_args, prior_extra)
                if prior_extra
                else self._solve_colmap(*solve_args)
            )
            self._solve = build_solve_from_reconstruction(
                rec,
                frame_list=frame_list,
                plate_wh=plate_wh,
                params=self.params,
                masked_labels=self._masked_labels,
                verdict=self._referee_sfm(rec, frame_list, solve_wh, image_dir, mask_dir),
            )
            if self._lens_prior is not None:
                self._solve = self._check_lens(
                    self._solve, frame_list, plate_wh, solve_wh, image_dir, mask_dir
                )
        except RuntimeError as e:
            failure, self._solve = e, None
        short = (
            self._solve is not None
            and self._solve.quality.registered_frame_count
            < min_frac * self._solve.quality.total_frame_count
        )
        sfm_fov = _fov_x_deg(self._solve) if self._solve is not None else None
        bad_lens = self._solve is not None and not self._lens_ok(sfm_fov)
        if bad_lens:
            _log.warning(
                "Camera solve: COLMAP's focal (horizontal FOV %s) is not a real lens - "
                "rejected, trying the fallbacks.",
                _fov_text(sfm_fov),
            )
            short = True
        if self._solve is None or short:
            self._route_why = (
                f"SfM failed: {failure}"
                if self._solve is None
                else f"SfM focal is not a real lens (horizontal FOV {_fov_text(sfm_fov)})"
                if bad_lens
                else f"SfM registered {self._solve.quality.registered_frame_count}/"
                f"{self._solve.quality.total_frame_count} frames"
            )
        if (self._solve is None or short) and self.params.get("nodal_fallback", True):
            cancel.tell("next try: a camera that only turns")
            nodal = self._solve_nodal(
                self._workdir / "database.db", frame_list, plate_wh, solve_wh, image_dir, mask_dir
            )
            if nodal is not None:
                self._solve, self._sparse_dir = nodal, None
                return {}
        second = self._solve_small_start(
            failure, prior_extra, frame_list, plate_wh, solve_wh, image_dir, mask_dir
        )
        if (self._solve is None or short) and self.params.get("pnp_fallback", True):
            # COLMAP's focal from a partial solve beats an estimate from a single
            # frame - when it is a lens.
            self._pnp_fov_hint, self._pnp_fov_rejected = sfm_fov, None
            if self._lens_prior is not None:  # the lens itself beats both
                self._pnp_fov_hint = self._lens_prior.fov_x_deg()
                self._pnp_fov_hint_from = "the lens metadata"
            elif bad_lens:
                self._pnp_fov_hint, self._pnp_fov_rejected = None, sfm_fov
                _log.warning(
                    "Camera solve: the partial solve's focal is not handed to PnP; "
                    "PnP uses LiteCalib's FOV estimate."
                )
            cancel.tell("next try: from the depth")
            pnp_solve = self._solve_pnp(reader, frame_list, plate_wh, solve_wh, image_dir, mask_dir)
            if pnp_solve is not None and (second is None or _beats(pnp_solve, second[0])):
                self._solve, self._sparse_dir = pnp_solve, None
                return {}
        if second is not None:
            self._solve, self._sparse_dir = second
        if self._solve is None:
            raise failure or RuntimeError("Camera track: no reconstruction.")
        self._flag_impossible_lens(self._solve)
        q = self._solve.quality
        _log.info(
            "Camera solve: %d/%d frames registered, mean reprojection %.3f px (plate res), "
            "focal %.1f px; masked: %s",
            q.registered_frame_count,
            q.total_frame_count,
            q.aggregate_reprojection_error_px,
            self._solve.intrinsics.fx_px,
            ", ".join(self._masked_labels) or "none",
        )
        for w in q.warnings:
            _log.warning("Camera solve: %s", w)
        if q.registered_frame_count < min_frac * q.total_frame_count:
            # A solve covering a few frames is not a camera for the shot
            # (no parallax over most of it: a pan or a locked-off camera).
            self._solve = None
            raise RuntimeError(
                f"Camera track: only {q.registered_frame_count}/{q.total_frame_count} frames "
                "could be solved - most of the shot has no parallax (pure pan, locked-off "
                "or very slow camera). No camera written."
            )
        return {}

    def emit_artifacts(self) -> dict[str, dict[int, Any]]:
        if self._solve is None or not self._solve.extrinsics:
            return {}
        # The camera's lens range goes with it: the depth pass judges its focal alike.
        self._solve._lens_fov_x_deg_range = self._lens_bounds()
        # Shot-level artifact, stored under the first solved frame.
        return {"camera_solve": {self._solve.extrinsics[0].frame: self._solve}}

    def emit_sidecars(self, shot: Any) -> dict[str, Path]:
        if self._solve is None:
            if self._split:
                return self._emit_split_masks(shot)
            return {}
        self._solve.shot = ShotRef(
            name=shot.name,
            plate_source=str(shot.folder),
            frame_range=tuple(shot.frame_range),
            resolution=tuple(shot.resolution),
            pixel_aspect=float(shot.pixel_aspect),
        )
        out_dir = sub_dir(shot, CAMERA_DIR)
        stem = run_stem(shot)
        json_path = out_dir / file_name(shot, "camera", "json")
        nk_path = out_dir / file_name(shot, "camera", "nk")
        ply_path = out_dir / file_name(shot, "points", "ply")
        obj_path = out_dir / file_name(shot, "points", "obj")
        # No `world` key at all without the option: the file stays as before.
        exclude = {"world"} if self._solve.world is None else None
        json_path.write_text(
            self._solve.model_dump_json(indent=2, exclude=exclude), encoding="utf-8"
        )
        nk_path.write_text(render_nuke_camera_script(self._solve), encoding="utf-8")
        write_points_ply(self._solve, ply_path)
        write_points_obj(self._solve, obj_path)
        # The same camera for Houdini, Maya, Blender, Unreal: plain-text USD.
        # The run rewrites it at the end with the cloud made for looking at.
        usd_path = write_usd(out_dir / file_name(shot, "camera", "usda"), self._solve)
        paths: dict[str, Path] = {
            "camera": json_path,
            "camera_nk": nk_path,
            "camera_usd": usd_path,
            "camera_points": ply_path,
            "camera_points_obj": obj_path,
        }
        if self._sparse_dir is not None and self._sparse_dir.exists():
            model_dir = out_dir / f"{stem}_colmap"
            shutil.rmtree(model_dir, ignore_errors=True)
            shutil.copytree(self._sparse_dir, model_dir)
            paths["camera_colmap"] = model_dir
            if self._sizes is not None:
                # Its 2D points are in the solve frames' pixels (at most
                # `max_image_size`), not the passes': say the scale.
                from live_action_aov.io.image_scale import write_scale_sidecar

                solve_wh, plate_wh = self._sizes
                paths["camera_colmap_scale"] = Path(
                    write_scale_sidecar(model_dir, solve_wh, plate_wh, what="colmap_model")
                )
        self._drop_workdir()
        return paths

    def unload(self) -> None:
        # Safety net when emit_sidecars never ran (failed shot, COLMAP crash).
        self._drop_workdir()

    def report_fields(self) -> dict[str, Any]:
        """Run report: solver route, verdict, held-out / reprojection error at
        plate resolution, frames without a pose."""
        s = self._solve
        if s is None:
            return {"extra": {"route_reason": self._route_why}} if self._route_why else {}
        from live_action_aov.core.verdicts import spans

        q = s.quality
        asked = str(self.params.get("mapper", "incremental"))
        used = str(s.backend.mapper)
        engine = f"{s.backend.name}/{used}"
        frames = sorted(e.frame for e in s.extrinsics)
        gaps = spans(list(s.unregistered_frames))
        metrics: dict[str, Any] = {
            "camera.reprojection_error_px": round(float(q.aggregate_reprojection_error_px), 3),
            "camera.registered_frames": int(q.registered_frame_count),
            "camera.total_frames": int(q.total_frame_count),
        }
        if q.heldout_error_px is not None:
            metrics["camera.heldout_error_px"] = round(float(q.heldout_error_px), 3)
        out: dict[str, Any] = {
            "engine": engine,
            "metrics": metrics,
            "verdict": q.verdict,
            "verdict_reason": q.warnings[0] if q.verdict and q.warnings else "",
            "warnings": [w for w in q.warnings if not (q.verdict and w == q.warnings[0])],
            "section": "camera",
            "summary": {
                "solver": engine,
                "verdict": q.verdict,
                "heldout_error_px": metrics.get("camera.heldout_error_px"),
                "reprojection_error_px": metrics["camera.reprojection_error_px"],
                "at_resolution": [int(s.intrinsics.width_px), int(s.intrinsics.height_px)],
                "frames": [frames[0], frames[-1]] if frames else None,
                "registered": int(q.registered_frame_count),
                "total": int(q.total_frame_count),
                "no_pose_frames": [list(g) for g in gaps],
                "focal_px": round(float(s.intrinsics.fx_px), 2),
                "masked_labels": list(s.backend.masked_labels),
                **self._option_summary(s),
            },
            "needs_human": [
                {
                    "source": "",
                    "kind": "camera_gap",
                    "reason": "camera has no pose on these frames (Nuke interpolates over a gap)",
                    "frames": list(g),
                }
                for g in gaps
            ],
        }
        if used != asked:
            # The designed chain (SfM -> nodal -> depth-anchored PnP), judged
            # by its own verdict: no human needed for the route itself.
            out["fallbacks"] = [
                {
                    "wanted": f"{s.backend.name}/{asked}",
                    "used": engine,
                    "reason": self._route_why,
                    "expected": True,
                }
            ]
        return out

    def _option_summary(self, s: CameraSolve) -> dict[str, Any]:
        """Run-report lines of the opt-in options (nothing when they are off)."""
        out: dict[str, Any] = {}
        if self._lens_prior is not None:
            p = self._lens_prior
            out["lens_focal_mm"] = p.focal_mm
            out["solved_focal_mm"] = round(
                s.intrinsics.fx_px / max(s.intrinsics.width_px, 1) * p.sensor_width_mm, 2
            )
        if self.params.get("mask_moving_objects") and self._hard_masks:
            out["static_unmasked_labels"] = list(self._static_labels)
        if s.world is not None:
            w = s.world
            out["world"] = {
                "confidence": w.confidence,
                "units": w.units,
                "scale_m_per_solve_unit": round(w.scale_m_per_solve_unit, 6),
                "scale": f"{w.scale_source} ({w.scale_confidence})",
                "up": f"{w.up_source} ({w.up_confidence})",
                "ground": f"{w.ground_source} ({w.ground_confidence})",
                "camera_height_m": round(w.camera_height_m, 3),
                "ref_frame": w.ref_frame,
            }
            from live_action_aov.passes.camera.world_frame import camera_limit

            if why := camera_limit(s)[1]:
                out["world"]["note"] = why
            if w.people is not None:
                out["world"]["people"] = dict(w.people)
        elif self._world_skipped:
            out["world"] = {"applied": False, "reason": self._world_skipped}
        return out

    # --- world_frame ---
    def _apply_world_frame(self, reader: Any) -> None:
        """Move the solve into the vendor-style world (option `world_frame`).
        A failure here never loses the camera: it stays in the solve's frame."""
        mode = str(self.params.get("world_frame") or "off").lower()
        if mode == "off" or self._solve is None or not self._solve.extrinsics:
            return
        if mode != "auto":
            raise ValueError(f"world_frame must be 'off' or 'auto', got {mode!r}")
        units = str(self.params.get("world_units") or "m").lower()
        if units not in ("m", "cm"):
            raise ValueError(f"world_units must be 'm' or 'cm', got {units!r}")
        person = str(self.params.get("world_person") or "off").lower()
        from live_action_aov.passes.camera.world_frame import (
            PERSON_MODES,
            apply_world,
            camera_limit,
            compute_world,
        )

        if person not in PERSON_MODES:
            raise ValueError(f"world_person must be one of {PERSON_MODES}, got {person!r}")

        try:
            samples = self._world_samples(reader, people=person != "off")
            ref = self.params.get("world_ref_frame")
            scale = self.params.get("world_scale")
            res = compute_world(
                self._solve,
                samples,
                units=units,
                ref_frame=int(ref) if ref is not None else None,
                camera_height_m=float(self.params.get("world_camera_height_m") or 1.6),
                known_distance=self.params.get("world_known_distance"),
                scale_override=float(scale) if scale is not None else None,
                person=person,
            )
        except Exception as e:  # the camera itself is fine: keep it
            self._world_skipped = f"{type(e).__name__}: {e}"
            _log.warning(
                "Camera world: not applied (%s); the camera stays in the solve's own frame.",
                self._world_skipped,
            )
            return
        if res is None:
            self._world_skipped = "no scale: too few static solve points under the depth samples"
            _log.warning("Camera world: not applied (%s).", self._world_skipped)
            return
        self._solve = apply_world(self._solve, res)
        w = res.block
        _log.info(
            "Camera world: %s - scale %.4f m per solve unit (%s, %s, spread %s over %d frames); "
            "up from the %s (%s); ground: %s (%s); camera %.2f m above the ground at frame %d%s",
            w.confidence,
            w.scale_m_per_solve_unit,
            w.scale_source,
            w.scale_confidence,
            f"{w.scale_spread * 100:.1f} %" if w.scale_spread is not None else "-",
            w.scale_frames,
            w.up_source,
            w.up_confidence,
            w.ground_source,
            w.ground_confidence,
            w.camera_height_m,
            w.ref_frame,
            f". {why}" if (why := camera_limit(self._solve)[1]) else "",
        )
        if w.people is not None:
            pp = w.people
            _log.info(
                "Camera world people (%s): %s measures, median height %s m, camera height from "
                "their feet %s m",
                pp.get("mode"),
                pp.get("measures"),
                f"{float(pp['height_m']):.2f}" if "height_m" in pp else "-",
                f"{float(pp['camera_height_from_feet_m']):.2f}"
                if "camera_height_from_feet_m" in pp
                else "-",
            )

    def _world_samples(self, reader: Any, people: bool = False) -> list[Any]:
        """DA3 depth, and normals made from it, on `world_samples` solved frames
        (model loaded once, FOV pinned to the solve), with COLMAP's static masks
        and, with `people`, the SAM "person" masks of each sampled frame."""
        import cv2

        from live_action_aov.passes.camera.world_frame import DepthSample
        from live_action_aov.passes.depth.da3_metric import (
            REFERENCE_EDGE,
            DA3MetricPass,
            normals_from_depth,
        )

        assert self._solve is not None
        solved = sorted(e.frame for e in self._solve.extrinsics)
        n = max(1, int(self.params.get("world_samples") or 24))
        pick = sorted(
            {solved[int(round(i))] for i in np.linspace(0, len(solved) - 1, min(n, len(solved)))}
        )
        names = dict(self._frame_list)
        fov = _fov_x_deg(self._solve)
        da3 = DA3MetricPass({"input_long_edge": REFERENCE_EDGE})
        out = []
        try:
            for f in pick:
                img, _ = reader.read_frame(f)
                r = da3.infer(da3.preprocess(np.asarray(img)[None]), fov)
                depth = r["depth"]
                static = None
                if self._mask_dir is not None and f in names:
                    png = self._mask_dir / f"{names[f]}.png"
                    m = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE) if png.is_file() else None
                    static = m > 0 if m is not None else None
                persons = self._person_masks(f) if people else []
                out.append(
                    DepthSample(f, depth, normals_from_depth(depth, r["fov_x"]), static, persons)
                )
        finally:
            da3.unload()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:  # pragma: no cover
                pass
        return out

    def _person_masks(self, frame: int) -> list[np.ndarray]:
        """One bool mask per SAM "person" track present on `frame`."""
        out = []
        for t in self._hard_masks.values():
            if str(t.get("label", "")).lower() != "person":
                continue
            frames = list(t.get("frames") or [])
            if frame in frames:
                out.append(np.asarray(t["stack"][frames.index(frame)]) > 0)
        return out

    def _drop_workdir(self) -> None:
        if self._workdir is None:
            return
        if self.params.get("keep_workdir"):
            # It holds frames exported from the plate: outside the project
            # tree, so say where it is.
            _log.warning("COLMAP workdir kept (contains plate frames): %s", self._workdir)
        else:
            shutil.rmtree(self._workdir, ignore_errors=True)
        self._workdir = None

    # --- internals ---
    def _export_frames(
        self, reader: Any, frame_range: tuple[int, int], image_dir: Path
    ) -> tuple[list[tuple[int, str]], tuple[int, int], tuple[int, int]]:
        import cv2

        max_size = int(self.params["max_image_size"])
        clahe = (
            cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            if self.params.get("contrast_normalize", True)
            else None
        )
        out: list[tuple[int, str]] = []
        plate_wh = solve_wh = (0, 0)
        read = reader.read_frame
        full_read = getattr(reader, "read_frame_full_res", None)
        full_wh = getattr(reader, "full_res_resolution", None)
        if callable(full_read) and callable(full_wh):
            proxy_long, plate_long = max(reader.resolution()), max(full_wh())
            if proxy_long < min(max_size, plate_long):
                # The proxy would cap `max_image_size`: read the plate itself.
                read = full_read
        for f in range(frame_range[0], frame_range[1] + 1):
            arr, attrs = read(f)
            if f == frame_range[0]:
                self._lens_mm = lens_focal_mm(attrs)
                self._first_attrs = dict(attrs or {})
            arr = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
            if arr.ndim == 3 and arr.shape[-1] >= 3:
                grey = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
            else:
                grey = arr.reshape(arr.shape[0], arr.shape[1])
            g8 = (np.clip(grey, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            h, w = g8.shape
            plate_wh = (w, h)
            s = min(1.0, max_size / max(h, w))
            sw, sh = max(1, round(w * s)), max(1, round(h * s))
            if (sw, sh) != (w, h):
                g8 = cv2.resize(g8, (sw, sh), interpolation=cv2.INTER_AREA)
            solve_wh = (sw, sh)
            if clahe is not None:
                g8 = clahe.apply(g8)
            name = f"frame_{f:06d}.png"
            cv2.imwrite(str(image_dir / name), g8)
            out.append((f, name))
        # Behind a proxy the frames are smaller than the plate: px reported
        # "at plate res" (errors, intrinsics) must use the plate's own size.
        full = getattr(reader, "full_res_resolution", None)
        if callable(full):
            plate_wh = tuple(full())
        return out, plate_wh, solve_wh

    def _export_masks(
        self, frame_list: list[tuple[int, str]], solve_wh: tuple[int, int]
    ) -> Path | None:
        """Union of SAM 3 object masks per frame -> COLMAP masks (0 = ignore)."""
        self._masked_labels = []
        if self.params.get("masks_dir"):
            return self._import_split_masks(frame_list, solve_wh)
        if not self.params.get("mask_objects", True) or not self._hard_masks:
            return None
        import cv2

        wanted = {str(x).lower() for x in (self.params.get("mask_labels") or [])}
        if self.params.get("mask_moving_objects"):
            always = {str(x).lower() for x in (self.params.get("mask_always_labels") or [])}
            tracks = self._moving_tracks(frame_list, wanted | always)
        else:
            tracks = [
                t
                for t in self._hard_masks.values()
                if not wanted or str(t.get("label", "")).lower() in wanted
            ]
        kept = kept_in_background(self._hard_masks, self.params.get("keep_labels"))
        kept = {i for i in kept if str(self._hard_masks[i].get("label", "")).lower() not in wanted}
        if kept:
            stays = {id(self._hard_masks[i]) for i in kept}
            tracks = [t for t in tracks if id(t) not in stays]
            _log.info(
                "Camera solve: scenery kept for the solve: %s",
                ", ".join(sorted({str(self._hard_masks[i].get("label", "")) for i in kept})),
            )
        if not tracks:
            return None
        self._masked_labels = sorted({str(t.get("label", "")) for t in tracks})
        sw, sh = solve_wh
        r = max(1, round(float(self.params.get("mask_dilate_frac", 0.01)) * max(sw, sh)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        index = [{fr: i for i, fr in enumerate(t.get("frames") or [])} for t in tracks]
        assert self._workdir is not None
        mask_dir = self._workdir / "masks"
        mask_dir.mkdir(exist_ok=True)
        for f, name in frame_list:
            union = np.zeros((sh, sw), np.uint8)
            for t, idx in zip(tracks, index, strict=True):
                i = idx.get(f)
                if i is None:
                    continue
                m = np.asarray(t["stack"][i]) > 0
                if m.shape != (sh, sw):
                    m = (
                        cv2.resize(m.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
                        > 0
                    )
                union |= m.astype(np.uint8)
            excluded = cv2.dilate(union, kernel) if union.any() else union
            keep = np.where(excluded > 0, 0, 255).astype(np.uint8)
            # COLMAP looks up `<mask_path>/<image name>.png`.
            cv2.imwrite(str(mask_dir / f"{name}.png"), keep)
        return mask_dir

    def _solve_colmap(
        self,
        workdir: Path,
        image_dir: Path,
        mask_dir: Path | None,
        frame_list: list[tuple[int, str]],
        extra: dict[str, Any] | None = None,
    ) -> Any:
        """COLMAP reconstruction (pycolmap `Reconstruction`); sets
        `_sparse_dir`. In a child process unless `colmap_subprocess` is off.
        With `colmap_isolate` it is always the child, and what comes back
        is the reconstruction as plain data (`colmap_plain`).
        `extra` = COLMAP-only params on top of the pass's (lens prior)."""
        names = [n for _, n in frame_list]
        params = {**self.params, **extra} if extra else self.params
        isolated = pycolmap_isolated(self.params)
        if not isolated and not self.params.get("colmap_subprocess", True):
            rec, self._sparse_dir = run_colmap(workdir, image_dir, mask_dir, names, params)
            return rec
        snapshot = workdir / "colmap_model.npz" if isolated else None
        model_dir = run_colmap_subprocess(
            workdir,
            image_dir,
            mask_dir,
            names,
            params,
            timeout_s=float(self.params.get("colmap_timeout_s", 0) or 0),
            snapshot=snapshot,
        )
        if snapshot is not None:
            from live_action_aov.passes.camera.colmap_plain import read_snapshot

            self._sparse_dir = model_dir
            return read_snapshot(snapshot)
        pycolmap: Any = importlib.import_module("pycolmap")
        self._sparse_dir = model_dir
        return pycolmap.Reconstruction(str(model_dir))

    # --- moving-object masks, lens prior, split step (all opt-in) ---
    def _moving_tracks(
        self, frame_list: list[tuple[int, str]], wanted: set[str]
    ) -> list[dict[str, Any]]:
        """SAM tracks to mask: every listed label, every object that moves,
        every object too small to measure. Static ones stay as texture."""
        assert self._workdir is not None
        self._motion = measure_object_motion(
            self._workdir / "images",
            frame_list,
            self._hard_masks,
            threshold=float(self.params.get("moving_threshold", 0.004)),
        )
        min_frac = float(self.params.get("moving_min_fraction", 0.2))
        masked: list[dict[str, Any]] = []
        shown: list[str] = []
        static: list[str] = []
        for tid, t in self._hard_masks.items():
            label = str(t.get("label", ""))
            m = self._motion.get(int(tid))
            moving = is_moving(m, min_frac) if m is not None else None
            listed = label.lower() in wanted
            if listed or moving is None or moving:
                masked.append(t)
                why = (
                    "listed"
                    if listed
                    else "too small to measure"
                    if moving is None or m is None
                    else f"moves on {m.fraction:.0%} of the frames"
                )
                shown.append(f"{label} #{tid} ({why})")
            else:
                static.append(f"{label} #{tid}")
        self._static_labels = sorted({s.split(" #")[0] for s in static})
        _log.info(
            "Camera solve: moving-object masks - masked: %s; static, kept for the solve: %s",
            ", ".join(shown) or "none",
            ", ".join(static) or "none",
        )
        return masked

    def _import_split_masks(
        self, frame_list: list[tuple[int, str]], solve_wh: tuple[int, int]
    ) -> Path | None:
        """Second half of a split camera: the masks a first run saved
        (`split_step: masks`), resized to this run's solve images."""
        import cv2

        src = Path(str(self.params["masks_dir"]))
        if not src.is_dir():
            raise RuntimeError(f"Camera track: masks_dir {src} is not a folder.")
        info_path = src / "masks.json"
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
        assert self._workdir is not None
        mask_dir = self._workdir / "masks"
        mask_dir.mkdir(exist_ok=True)
        sw, sh = solve_wh
        found = 0
        for _f, name in frame_list:
            p = src / f"{name}.png"
            m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.is_file() else None
            if m is None:
                m = np.full((sh, sw), 255, np.uint8)  # nothing saved: keep the whole frame
            else:
                found += 1
                if m.shape != (sh, sw):
                    m = cv2.resize(m, (sw, sh), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(mask_dir / f"{name}.png"), m)
        if not found:
            _log.warning("Camera solve: masks_dir %s has no mask for these frames.", src)
            return None
        self._masked_labels = [str(x) for x in info.get("masked_labels", [])]
        _log.info(
            "Camera solve: masks from the split step %s (%d/%d frames; %s)",
            src,
            found,
            len(frame_list),
            ", ".join(self._masked_labels) or "labels not recorded",
        )
        return mask_dir

    def _emit_split_masks(self, shot: Any) -> dict[str, Path]:
        dst = sub_dir(shot, CAMERA_DIR) / f"{run_stem(shot)}_sfm_masks"
        dst.mkdir(parents=True, exist_ok=True)
        names: list[str] = []
        if self._split_masks is not None and self._split_masks.is_dir():
            for p in sorted(self._split_masks.glob("*.png")):
                shutil.copy2(p, dst / p.name)
                names.append(p.name)
        (dst / "masks.json").write_text(
            json.dumps({"masked_labels": self._masked_labels, "frames": names}, indent=1),
            encoding="utf-8",
        )
        self._drop_workdir()
        return {"camera_sfm_masks": dst}

    def _setup_lens_prior(self, plate_wh: tuple[int, int]) -> None:
        prior, why = lens_prior(self._first_attrs, plate_wh, self._user_haperture)
        if prior is None:
            _log.info("Camera solve: no focal prior (%s); the focal is solved freely.", why)
            return
        self._lens_prior = prior
        lo, hi = focal_range_mm(prior.focal_mm, float(self.params.get("focal_tolerance", 0.25)))
        _log.info(
            "Camera solve: focal prior from metadata: %.1f mm (clamp %.1f..%.1f mm), "
            "sensor %.2f mm wide from %s",
            prior.focal_mm,
            lo,
            hi,
            prior.sensor_width_mm,
            prior.source,
        )
        if self._user_haperture is None:
            # The Nuke camera gets the real film back: its focal reads in lens mm.
            self.params["haperture_mm"] = prior.sensor_width_mm

    def _colmap_lens_params(self, solve_wh: tuple[int, int], locked: bool) -> dict[str, Any] | None:
        if self._lens_prior is None:
            return None
        return {
            "focal_prior_px": self._lens_prior.focal_px(solve_wh[0]),
            "focal_fixed": bool(locked),
            "sparse_name": "sparse_lens" if locked else "sparse",
        }

    def _check_lens(
        self,
        solve: CameraSolve,
        frame_list: list[tuple[int, str]],
        plate_wh: tuple[int, int],
        solve_wh: tuple[int, int],
        image_dir: Path,
        mask_dir: Path | None,
    ) -> CameraSolve:
        """A solved focal outside the lens range: solve again with the focal
        locked to the lens; the referee's verdict picks the camera."""
        prior = self._lens_prior
        assert prior is not None and self._workdir is not None
        lo, hi = focal_range_mm(prior.focal_mm, float(self.params.get("focal_tolerance", 0.25)))
        solved_mm = (
            solve.intrinsics.fx_px / max(solve.intrinsics.width_px, 1) * prior.sensor_width_mm
        )
        if lo <= solved_mm <= hi:
            _log.info(
                "Camera solve: solved focal %.1f mm agrees with the lens (%.1f mm).",
                solved_mm,
                prior.focal_mm,
            )
            return solve
        q = solve.quality
        if q.registered_frame_count < float(self.params.get("min_registered_fraction", 0.5)) * max(
            q.total_frame_count, 1
        ):
            # Too few frames for a camera anyway: the nodal / PnP fallbacks
            # come next and start from the lens themselves.
            _log.info(
                "Camera solve: %d/%d frames, focal %.1f mm vs lens %.1f mm - not solved again; "
                "the fallbacks use the lens.",
                q.registered_frame_count,
                q.total_frame_count,
                solved_mm,
                prior.focal_mm,
            )
            return solve
        _log.warning(
            "Camera solve: registered %d/%d frames, held-out %s, but focal %.1f mm vs nominal "
            "%.1f mm (outside %.1f..%.1f): solving again with the focal locked to the lens.",
            q.registered_frame_count,
            q.total_frame_count,
            f"{q.heldout_error_px:.2f} px ({q.verdict})"
            if q.heldout_error_px is not None
            else "n/a",
            solved_mm,
            prior.focal_mm,
            lo,
            hi,
        )
        free_sparse = self._sparse_dir
        locked: CameraSolve | None = None
        try:
            rec = self._solve_colmap(
                self._workdir,
                image_dir,
                mask_dir,
                frame_list,
                self._colmap_lens_params(solve_wh, locked=True),
            )
            locked = build_solve_from_reconstruction(
                rec,
                frame_list=frame_list,
                plate_wh=plate_wh,
                params=self.params,
                masked_labels=self._masked_labels,
                verdict=self._referee_sfm(rec, frame_list, solve_wh, image_dir, mask_dir),
            )
        except RuntimeError as e:
            _log.info("Camera solve: the lens-locked solve did not work either (%s).", e)
        gap = (
            f"the free solve's focal was {solved_mm:.0f} mm against a {prior.focal_mm:g} mm lens "
            f"(outside {lo:.0f}-{hi:.0f} mm)"
        )
        if locked is not None and _solve_rank(locked) < _solve_rank(solve):
            lq = locked.quality
            _log.info(
                "Camera solve: lens-locked camera kept: %d/%d frames, held-out %s (free: %s).",
                lq.registered_frame_count,
                lq.total_frame_count,
                f"{lq.heldout_error_px:.2f} px" if lq.heldout_error_px is not None else "n/a",
                q.verdict or "no verdict",
            )
            lq.warnings.insert(
                1 if lq.verdict and lq.warnings else 0,
                f"Focal locked to the lens metadata ({prior.focal_mm:g} mm): {gap}.",
            )
            return locked
        self._sparse_dir = free_sparse
        q.warnings.insert(
            1 if q.verdict and q.warnings else 0,
            f"Check the focal: {gap}"
            + ("; locking it to the lens did not check better." if locked is not None else "."),
        )
        return solve

    def _solve_nodal(
        self,
        db_path: Path,
        frame_list: list[tuple[int, str]],
        plate_wh: tuple[int, int],
        solve_wh: tuple[int, int],
        image_dir: Path,
        mask_dir: Path | None,
    ) -> CameraSolve | None:
        """Rotation-only solve from COLMAP's verified matches, or None when
        it does not fit (the camera really translates, or too few matches).
        The camera it writes carries the KLT referee's verdict
        (`_referee_nodal`) like every other camera."""
        from live_action_aov.passes.camera import nodal

        if not db_path.is_file():  # COLMAP crashed before writing its database
            return None
        read = (
            read_verified_pairs_subprocess
            if pycolmap_isolated(self.params)
            else read_verified_pairs
        )
        try:
            pairs = read(db_path, frame_list)
        except RuntimeError as e:  # a database left half-written by a crash
            _log.info("Camera solve: nodal fallback cannot read COLMAP's matches (%s).", e)
            return None
        if not pairs:
            return None
        w, h = solve_wh
        c = (w / 2.0, h / 2.0)
        long_edge = float(max(w, h))
        hap = float(self.params.get("haperture_mm", 24.892))
        prior = self._lens_mm / hap * w if self._lens_mm else 0.8 * long_edge
        frames = sorted({p[0] for p in pairs} | {p[1] for p in pairs})
        R0 = nodal.chain_rotations(pairs, prior, c, frames)
        angle = max(float(np.linalg.norm(nodal.matrix_to_rotvec(R))) for R in R0.values())
        measured = angle * prior >= float(self.params.get("nodal_min_motion", 0.03)) * long_edge
        f0 = prior
        if measured:
            f0 = nodal.estimate_focal(pairs, solve_wh)
            R0 = nodal.chain_rotations(pairs, f0, c, frames)
        sol = nodal.refine(pairs, f0, R0, solve_wh, fix_focal=not measured)
        errs = list(sol.frame_error_px.values())
        med = float(np.median(errs)) if errs else 1e9
        need = float(self.params.get("min_registered_fraction", 0.5)) * len(frame_list)
        if med > float(self.params.get("nodal_max_error_px", 1.5)) or len(sol.rotations) < need:
            _log.info(
                "Camera solve: rotation-only fallback does not fit (median %.2f px, %d/%d "
                "frames) - the camera translates or the plate has too little detail.",
                med,
                len(sol.rotations),
                len(frame_list),
            )
            return None
        nodal_fov = fov_x_deg(float(sol.focal_px), float(w))
        if not self._lens_ok(nodal_fov):
            _log.warning(
                "Camera solve: rotation-only fallback rejected - its focal (horizontal FOV %s) "
                "is not a real lens.",
                _fov_text(nodal_fov),
            )
            return None
        if measured:
            focal_note = f"focal measured from the pan ({sol.focal_px * plate_wh[0] / w:.0f} px)"
        elif self._lens_mm:
            focal_note = (
                f"the camera barely moves, so the focal comes from the lens metadata "
                f"({self._lens_mm:g} mm on a {hap:g} mm film back - set the real film back in Nuke)"
            )
        else:
            focal_note = (
                "the camera barely moves and the plate has no lens metadata: the focal is a "
                "GUESS (0.8 x long edge) - set it from the camera report"
            )
        solve = build_solve_from_nodal(
            sol,
            frame_list=frame_list,
            plate_wh=plate_wh,
            solve_wh=solve_wh,
            params=self.params,
            masked_labels=self._masked_labels,
            pairs=pairs,
            lens_mm=None if measured else self._lens_mm,
            focal_source="nodal_pan"
            if measured
            else ("lens_metadata" if self._lens_mm else "guess"),
            verdict=self._referee_nodal(sol, frame_list, solve_wh, image_dir, mask_dir),
        )
        # The verdict line stays first (GUI light, Nuke label); the nodal note follows.
        solve.quality.warnings.insert(
            1, f"No parallax: rotation-only (nodal) camera, translation fixed at 0; {focal_note}."
        )
        q = solve.quality
        _log.info(
            "Camera solve (nodal, rotation only): %d/%d frames, %.3f px (plate res), "
            "focal %.1f px; masked: %s",
            q.registered_frame_count,
            q.total_frame_count,
            q.aggregate_reprojection_error_px,
            solve.intrinsics.fx_px,
            ", ".join(self._masked_labels) or "none",
        )
        for warn in q.warnings:
            _log.warning("Camera solve: %s", warn)
        return solve

    def _solve_small_start(
        self,
        failure: RuntimeError | None,
        prior_extra: dict[str, Any] | None,
        frame_list: list[tuple[int, str]],
        plate_wh: tuple[int, int],
        solve_wh: tuple[int, int],
        image_dir: Path,
        mask_dir: Path | None,
    ) -> tuple[CameraSolve, Path | None] | None:
        """`small_start_angle_deg`: COLMAP again on the matches it has, with a
        smaller angle between its first two frames. Only when it found no
        start at all; the camera that only turns is ruled out before (the
        nodal solve). None = off, not that case, or no camera for the shot."""
        angle = float(self.params.get("small_start_angle_deg", 0.0) or 0.0)
        if angle <= 0 or not str(failure or "").startswith(_NO_RECONSTRUCTION):
            return None
        if str(self.params.get("mapper", "incremental")) != "incremental":
            return None
        assert self._workdir is not None
        _log.info("Camera solve: no start found; trying again with a smaller move to start from")
        extra = {
            **(prior_extra or {}),
            "map_only": True,
            "start_angle_deg": angle,
            "sparse_name": "sparse_small_start",
        }
        try:
            rec = self._solve_colmap(self._workdir, image_dir, mask_dir, frame_list, extra)
            sparse, self._sparse_dir = self._sparse_dir, None
            solve = build_solve_from_reconstruction(
                rec,
                frame_list=frame_list,
                plate_wh=plate_wh,
                params=self.params,
                masked_labels=self._masked_labels,
                verdict=self._referee_sfm(rec, frame_list, solve_wh, image_dir, mask_dir),
            )
        except RuntimeError as e:
            _log.info("Camera solve: the second try found no camera either (%s)", e)
            return None
        q = solve.quality
        need = float(self.params.get("min_registered_fraction", 0.5)) * q.total_frame_count
        fov = _fov_x_deg(solve)
        if q.registered_frame_count < need or not self._lens_ok(fov) or q.verdict == "FAILED":
            _log.info(
                "Camera solve: the second try is not a camera for the shot (%d/%d frames, "
                "horizontal FOV %s, %s)",
                q.registered_frame_count,
                q.total_frame_count,
                _fov_text(fov),
                q.verdict,
            )
            return None
        q.warnings.insert(1, "Solved on the second try, from two frames close to each other.")
        return solve, sparse

    def _solve_pnp(
        self,
        reader: Any,
        frame_list: list[tuple[int, str]],
        plate_wh: tuple[int, int],
        solve_wh: tuple[int, int],
        image_dir: Path,
        mask_dir: Path | None,
    ) -> CameraSolve | None:
        """Depth-anchored PnP (passes/camera/pnp.py), or None when it does
        not fit or its models are not there."""
        import cv2

        from live_action_aov.passes.camera import pnp

        sw, sh = solve_wh
        anchor = len(frame_list) // 2
        try:
            img = np.asarray(reader.read_frame(frame_list[anchor][0])[0], dtype=np.float32)[..., :3]
            depth, fov = self._anchor_depth(img)
        except (ImportError, RuntimeError) as e:
            _log.info("Camera solve: PnP fallback unavailable (%s).", e)
            return None
        depth = cv2.resize(depth, (sw, sh), interpolation=cv2.INTER_NEAREST)
        f = pnp.focal_from_fov(sw, fov)
        K = np.array([[f, 0.0, sw / 2.0], [0.0, f, sh / 2.0], [0.0, 0.0, 1.0]])
        gray, static = self._load_solve_frames(frame_list, solve_wh, image_dir, mask_dir)
        usable = ~pnp.near_depth_edges(depth, radius=11)  # = the LK window (21 px)
        # Sky / far background: the depth error there is huge.
        z_lo, z_hi = self.params.get("pnp_depth_range_m", (0.2, 60.0))
        usable &= (depth > float(z_lo)) & (depth < float(z_hi))
        anchor_static = static[anchor]
        if anchor_static is not None:
            usable &= anchor_static
        uv = pnp.anchor_corners(
            gray[anchor], usable, int(self.params.get("pnp_max_corners", 6000)), max(4, sw // 400)
        )
        if len(uv) < 50:
            _log.info("Camera solve: PnP fallback found only %d static corners.", len(uv))
            return None
        rgb = cv2.resize(np.clip(img, 0.0, 1.0), (sw, sh), interpolation=cv2.INTER_AREA)
        xi = np.clip(np.round(uv[:, 0]).astype(int), 0, sw - 1)
        yi = np.clip(np.round(uv[:, 1]).astype(int), 0, sh - 1)
        sol = pnp.PnPSolve(
            K=K,
            anchor=anchor,
            points=pnp.back_project(uv, depth, K),
            colors=(rgb[yi, xi] * 255.0 + 0.5).astype(np.uint8),
        )
        held = pnp.holdout_mask(len(uv), int(self.params.get("pnp_holdout_every", 5)))
        min_frac = float(self.params.get("min_registered_fraction", 0.5))
        good_frac = float(self.params.get("pnp_good_frac", 0.0011))
        weak_frac = float(self.params.get("pnp_weak_frac", 0.0027))
        rank = {"GOOD": 2, "WEAK": 1, "FAILED": 0}

        def attempt(
            Kt: np.ndarray, tracks: np.ndarray, sub: list[int] | None = None
        ) -> tuple[pnp.PnPSolve, pnp.PnPVerdict | None]:
            tr, anc, n = (tracks, anchor, len(frame_list))
            if sub is not None:
                tr, anc, n = tracks[sub], sub.index(anchor), len(sub)
            trial = pnp.PnPSolve(
                K=Kt, anchor=anc, points=pnp.back_project(uv, depth, Kt), colors=sol.colors
            )
            pnp.solve_poses(trial, tr, held=held)
            if len(trial.poses) < min_frac * n:
                return trial, None
            return trial, pnp.assess(trial, sw, n, good_frac=good_frac, weak_frac=weak_frac)

        def score(v: pnp.PnPVerdict | None) -> tuple[float, ...]:
            return (-1.0,) if v is None else (rank[v.verdict], len(v.reliable), -v.heldout_px)

        best: tuple[tuple[float, ...], pnp.PnPSolve, pnp.PnPVerdict | None, np.ndarray] | None
        best = None
        for guide in self._pnp_guides(frame_list, sw):
            tracks = self._track_pnp(gray, anchor, uv, static, guide)
            trial, v = attempt(K, tracks)
            if best is None or score(v) > best[0]:
                best = (score(v), trial, v, tracks)
            if v is not None and v.verdict == "GOOD":
                break
        assert best is not None
        if (
            best[2] is not None
            and self.params.get("pnp_fov_x_deg") is None
            and self.params.get("pnp_fov_sweep", True)
        ):
            fac = self._fov_sweep(attempt, best[3], K, fov, sw, weak_frac)
            if fac != 1.0:
                Kw = K.copy()
                Kw[0, 0] = Kw[1, 1] = pnp.focal_from_fov(sw, fov * fac)
                trial, v = attempt(Kw, best[3])
                if score(v) >= best[0]:
                    best = (score(v), trial, v, best[3])
                    self._pnp_fov_source = (
                        f"FOV {fov * fac:.1f} deg = x{fac:.2f} of {self._pnp_fov_source} "
                        "(held-out sweep)"
                    )
        assert best is not None
        sol, verdict = best[1], best[2]
        if verdict is None:
            _log.warning(
                "Camera solve: depth-anchored PnP FAILED - point tracks lost, only %d/%d frames "
                "solved (fast motion or blur).",
                len(sol.poses),
                len(frame_list),
            )
            return None
        if verdict.verdict == "FAILED" and not self.params.get("pnp_keep_failed", True):
            _log.info(
                "Camera solve: depth-anchored PnP FAILED (held-out %.2f px at solve res).",
                verdict.heldout_px,
            )
            return None
        if verdict.verdict != "FAILED":
            # Unreliable frames would make the camera jump: leave them out
            # (Nuke interpolates over the gap).
            keep = set(verdict.reliable)
            sol.poses = {k: v for k, v in sol.poses.items() if k in keep}
        rejected = self._pnp_fov_rejected
        if rejected is not None and verdict.verdict == "GOOD":
            # The focal is a guess from a single frame, not a measured one.
            verdict = dataclasses.replace(verdict, verdict="WEAK")
        solve = build_solve_from_pnp(
            sol,
            frame_list=frame_list,
            plate_wh=plate_wh,
            solve_wh=solve_wh,
            params=self.params,
            masked_labels=self._masked_labels,
            fov_note=self._pnp_fov_source,
            verdict=verdict,
        )
        if rejected is not None:
            # The verdict line stays first (GUI light, Nuke label).
            solve.quality.warnings.insert(
                1,
                f"COLMAP's partial solve gave an impossible lens (horizontal FOV "
                f"{_fov_text(rejected)}): rejected, the FOV is LiteCalib's estimate - "
                "check the focal against the camera report.",
            )
        self._flag_impossible_lens(solve)
        q = solve.quality
        _log.info(
            "Camera solve (depth-anchored PnP): %d/%d frames, %.3f px (plate res), focal %.1f px "
            "(%s); masked: %s",
            q.registered_frame_count,
            q.total_frame_count,
            q.aggregate_reprojection_error_px,
            solve.intrinsics.fx_px,
            self._pnp_fov_source,
            ", ".join(self._masked_labels) or "none",
        )
        for warn in q.warnings:
            _log.warning("Camera solve: %s", warn)
        return solve

    def _lens_bounds(self) -> tuple[float, float] | None:
        """`lens_fov_x_deg_range` as a (min, max) pair, None = no check."""
        b = self.params.get("lens_fov_x_deg_range", PLAUSIBLE_FOV_X_DEG)
        return None if b is None else (float(b[0]), float(b[1]))

    def _lens_ok(self, fov: float | None) -> bool:
        """True when `fov` (horizontal, degrees) is a real lens for
        `lens_fov_x_deg_range`."""
        return plausible_fov_x(fov, self._lens_bounds())

    def _flag_impossible_lens(self, solve: CameraSolve) -> None:
        """A camera whose focal is no real lens is FAILED, whatever its
        held-out error: its verdict line goes first, "DO NOT USE"."""
        fov = _fov_x_deg(solve)
        if self._lens_ok(fov):
            return
        line = (
            f"FAILED CANDIDATE - impossible lens: horizontal FOV {_fov_text(fov)} is no real "
            "lens, the solve went wrong - DO NOT USE"
        )
        _log.warning("Camera solve: %s", line)
        solve.quality.warnings.insert(0, line)
        solve.quality.verdict = "FAILED"

    def _load_solve_frames(
        self,
        frame_list: list[tuple[int, str]],
        solve_wh: tuple[int, int],
        image_dir: Path,
        mask_dir: Path | None,
    ) -> tuple[list[np.ndarray], list[np.ndarray | None]]:
        """The exported solve-resolution frames (uint8 grey) and, per frame,
        the static mask (True = not a tracked object) or None. Matte edges
        (motion blur, hair) poison a track: the mask keeps a margin around
        the objects on top of the COLMAP mask dilation."""
        import cv2

        sw, sh = solve_wh
        gray = [cv2.imread(str(image_dir / name), cv2.IMREAD_GRAYSCALE) for _, name in frame_list]
        static: list[np.ndarray | None] = [
            cv2.imread(str(mask_dir / f"{name}.png"), cv2.IMREAD_GRAYSCALE) > 0
            if mask_dir is not None and (mask_dir / f"{name}.png").is_file()
            else None
            for _, name in frame_list
        ]
        grow = round(float(self.params.get("pnp_mask_grow_frac", 0.005)) * max(sw, sh))
        if grow > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
            static = [
                cv2.erode(m.astype(np.uint8), kernel) > 0 if m is not None else None for m in static
            ]
        return gray, static

    def _referee_sfm(
        self,
        reconstruction: Any,
        frame_list: list[tuple[int, str]],
        solve_wh: tuple[int, int],
        image_dir: Path,
        mask_dir: Path | None,
    ) -> Any:
        """Held-out verdict (`pnp.PnPVerdict`) of COLMAP's camera, so an SfM
        solve is judged like the depth-anchored one: its registered poses and
        the intrinsics of its main camera go to `_referee_poses`."""
        from live_action_aov.passes.camera import pnp

        sw, _sh = solve_wh
        idx = {name: k for k, (_f, name) in enumerate(frame_list)}
        poses: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        cam_counts: dict[int, int] = {}
        for im in reconstruction.images.values():
            k = idx.get(im.name)
            if k is None or not _is_registered(im):
                continue
            pose = _pose(im)
            poses[k] = (
                np.asarray(pose.rotation.matrix(), dtype=np.float64),
                np.asarray(pose.translation, dtype=np.float64).reshape(3),
            )
            cam_counts[im.camera_id] = cam_counts.get(im.camera_id, 0) + 1
        if len(poses) < 2:
            # Nothing to referee: `assess` on an empty solve says FAILED.
            empty = pnp.PnPSolve(
                K=np.eye(3), anchor=0, points=np.zeros((0, 3)), colors=np.zeros((0, 3), np.uint8)
            )
            return pnp.assess(
                empty,
                sw,
                len(frame_list),
                good_frac=float(self.params.get("pnp_good_frac", 0.0011)),
                weak_frac=float(self.params.get("pnp_weak_frac", 0.0027)),
            )
        camera = reconstruction.cameras[max(cam_counts, key=lambda c: cam_counts[c])]
        intr = _intrinsics(camera, (0, 0), self.params)  # solve resolution; k1 not applied
        K = np.array(
            [[intr.fx_px, 0.0, intr.cx_px], [0.0, intr.fy_px, intr.cy_px], [0.0, 0.0, 1.0]]
        )
        return self._referee_poses(K, poses, frame_list, solve_wh, image_dir, mask_dir, "SfM")

    def _referee_nodal(
        self,
        sol: Any,
        frame_list: list[tuple[int, str]],
        solve_wh: tuple[int, int],
        image_dir: Path,
        mask_dir: Path | None,
    ) -> Any:
        """Held-out verdict (`pnp.PnPVerdict`) of a rotation-only camera
        (`nodal.NodalSolve`): its rotations with zero translation and its
        focal go to `_referee_poses`. Every track triangulates to a point at
        infinity under a camera that only turns, so a pan that fits comes
        back GOOD and NODAL; a rotation the plate disagrees with shows up as
        a held-out error the fit error alone would not."""
        sw, sh = solve_wh
        f = float(sol.focal_px)
        K = np.array([[f, 0.0, sw / 2.0], [0.0, f, sh / 2.0], [0.0, 0.0, 1.0]])
        poses = {
            int(k): (np.asarray(R, dtype=np.float64), np.zeros(3)) for k, R in sol.rotations.items()
        }
        return self._referee_poses(K, poses, frame_list, solve_wh, image_dir, mask_dir, "nodal")

    def _referee_poses(
        self,
        K: np.ndarray,
        poses: dict[int, tuple[np.ndarray, np.ndarray]],
        frame_list: list[tuple[int, str]],
        solve_wh: tuple[int, int],
        image_dir: Path,
        mask_dir: Path | None,
        what: str,
    ) -> Any:
        """Held-out verdict of FIXED poses `{local frame index: (R_cw, t_cw)}`
        (OpenCV, solve resolution) with intrinsics `K`: KLT corners of the
        middle posed frame tracked through the shot (tracked objects masked
        out), each one triangulated with the poses from every frame but the
        one under test and reprojected into it (`pnp.heldout_from_poses`).
        Trackers as the PnP path tries them (`pnp_tracker`); the best verdict
        wins, GOOD stops the search. `what` names the camera in the log."""
        from live_action_aov.passes.camera import pnp

        sw, _sh = solve_wh
        n = len(frame_list)
        good_frac = float(self.params.get("pnp_good_frac", 0.0011))
        weak_frac = float(self.params.get("pnp_weak_frac", 0.0027))
        anchor = min(poses, key=lambda k: (abs(k - n // 2), k))
        gray, static = self._load_solve_frames(frame_list, solve_wh, image_dir, mask_dir)
        anchor_static = static[anchor]
        usable = anchor_static if anchor_static is not None else np.ones(gray[anchor].shape, bool)
        uv = pnp.anchor_corners(
            gray[anchor], usable, int(self.params.get("pnp_max_corners", 6000)), max(4, sw // 400)
        )
        rank = {"GOOD": 2, "WEAK": 1, "FAILED": 0}
        best: pnp.PnPVerdict | None = None
        for guide in self._pnp_guides(frame_list, sw):
            tracks = self._track_pnp(gray, anchor, uv, static, guide)
            v = pnp.assess_poses(
                K, poses, tracks, anchor, sw, n, good_frac=good_frac, weak_frac=weak_frac
            )
            if best is None or (rank[v.verdict], len(v.reliable), -v.heldout_px) > (
                rank[best.verdict],
                len(best.reliable),
                -best.heldout_px,
            ):
                best = v
            if v.verdict == "GOOD":
                break
        assert best is not None
        _log.info(
            "Camera solve: KLT referee on the %s camera - %s, held-out %.2f px (solve res), "
            "%d/%d reliable frames, %d corners",
            what,
            best.verdict,
            best.heldout_px,
            len(best.reliable),
            n,
            len(uv),
        )
        return best

    def _fov_sweep(
        self,
        attempt: Any,
        tracks: np.ndarray,
        K: np.ndarray,
        fov: float,
        sw: int,
        weak_frac: float,
    ) -> float:
        """FOV factor that fits the tracks better than the estimate, or 1.0.

        A lens read from a single frame can be well off. Each factor
        is solved on every 3rd frame; another one wins only if it cuts the
        held-out error by >= 15 %, is not at the edge of the sweep, solves at
        least as many frames and is itself within the WEAK limit (on a
        failed solve the sweep is noise)."""
        from live_action_aov.passes.camera import pnp

        T = tracks.shape[0]
        anchor = T // 2
        sub = sorted(set(range(anchor % 3, T, 3)) | {anchor})
        factors = (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15)
        res: dict[float, tuple[float, int]] = {}
        for fac in factors:
            Kf = K.copy()
            Kf[0, 0] = Kf[1, 1] = pnp.focal_from_fov(sw, fov * fac)
            trial, v = attempt(Kf, tracks, sub)
            if v is not None:
                res[fac] = (v.heldout_px, len(trial.poses))
        if 1.0 not in res:
            return 1.0
        win = min(res, key=lambda k: res[k][0])
        held, n = res[win]
        base_held, base_n = res[1.0]
        ok = (
            win not in (factors[0], factors[-1], 1.0)
            and held <= 0.85 * base_held
            and n >= base_n
            and held <= weak_frac * sw
        )
        _log.info(
            "Camera solve: PnP FOV sweep (every 3rd frame): %s -> %s",
            ", ".join(f"x{k:.2f} {h:.2f}px" for k, (h, _n) in sorted(res.items())),
            f"x{win:.2f}" if ok else "kept the estimate",
        )
        return win if ok else 1.0

    def _pnp_guides(self, frame_list: list[tuple[int, str]], sw: int) -> list[Any]:
        """Trackers to try, in order: None = plain LK, else a flow guide.

        `pnp_tracker: auto` tries LK first and, when the job has a flow pass
        (MegaFlow / RAFT) and LK's camera is not GOOD, LK guided by the flow
        vectors: it follows fast handheld motion that LK loses, but on slow
        shots its extra points are noisier, so it never replaces a GOOD LK."""
        from live_action_aov.passes.camera import pnp

        frames = [f for f, _ in frame_list]
        mode = str(self.params.get("pnp_tracker", "auto"))
        fwd = getattr(self, "_fwd_flow", {})
        bwd = getattr(self, "_bwd_flow", {})
        if mode == "klt" or not all(f in fwd and f in bwd for f in frames):
            if mode == "flow":
                _log.warning("Camera solve: pnp_tracker 'flow' but the job has no flow pass.")
            return [None]
        scale = sw / max(int(fwd[frames[0]].shape[-1]), 1)
        guide = pnp.flow_guide(fwd, bwd, frames, scale=scale)
        return [guide] if mode == "flow" else [None, guide]

    def _track_pnp(
        self,
        gray: list[np.ndarray],
        anchor: int,
        uv: np.ndarray,
        static: list[np.ndarray | None],
        guide: Any,
    ) -> np.ndarray:
        from live_action_aov.passes.camera import pnp

        tracks = pnp.track_klt(gray, anchor, uv, static, guide=guide)
        alive = np.isfinite(tracks[..., 0]).sum(axis=1)
        _log.info(
            "Camera solve: PnP tracks (%s), %d points; alive at the ends %d / %d",
            "LK guided by the flow pass" if guide is not None else "LK",
            len(uv),
            int(alive[0]),
            int(alive[-1]),
        )
        return tracks

    def _anchor_depth(self, img: np.ndarray) -> tuple[np.ndarray, float]:
        """DA3 metric depth (H, W, 0 = invalid) of one display-referred
        frame and the horizontal FOV used. Unloaded right after."""
        from live_action_aov.passes.depth.da3_metric import REFERENCE_EDGE, DA3MetricPass

        fov_param = self.params.get("pnp_fov_x_deg")
        hint = getattr(self, "_pnp_fov_hint", None)
        fov_in = fov_param if fov_param is not None else hint
        da3 = DA3MetricPass({"input_long_edge": REFERENCE_EDGE})
        try:
            r = da3.infer(da3.preprocess(img[None]), float(fov_in) if fov_in is not None else None)
        finally:
            da3.unload()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:  # pragma: no cover
                pass
        self._pnp_fov_source = f"FOV {float(r['fov_x']):.1f} deg " + (
            "from pnp_fov_x_deg"
            if fov_param is not None
            else "from " + getattr(self, "_pnp_fov_hint_from", "COLMAP's partial solve")
            if hint is not None
            else "estimated by LiteCalib"
        )
        return r["depth"], float(r["fov_x"])


# ---------------------------------------------------------------------------
# COLMAP pipeline (in this process, or in a child via colmap_worker)
# ---------------------------------------------------------------------------

_NO_RECONSTRUCTION = "Camera track: no reconstruction."


def _beats(a: CameraSolve, b: CameraSolve) -> bool:
    """Is camera `a` better than `b`? The referee's verdict, then how many
    frames it trusts, then the held-out error."""

    def key(s: CameraSolve) -> tuple[int, int, float]:
        q = s.quality
        err = q.heldout_error_px
        return (
            {"GOOD": 2, "WEAK": 1}.get(q.verdict, 0),
            sum(f.ok for f in q.frames.values()),
            -(err if err is not None else math.inf),
        )

    return key(a) > key(b)


_COLMAP_PARAMS = (
    "camera_model",
    "focal_prior_px",
    "focal_fixed",
    "sparse_name",
    "sift_num_threads",
    "sift_max_features",
    "sift_peak_threshold",
    "matcher",
    "sequential_overlap",
    "mapper",
    "min_registered_fraction",
    "mapping_attempts",
    "map_only",
    "start_angle_deg",
)


def run_colmap(
    workdir: Path,
    image_dir: Path,
    mask_dir: Path | None,
    image_names: list[str],
    params: dict[str, Any],
) -> tuple[Any, Path]:
    """SIFT -> matching -> mapping; (largest reconstruction, its folder).
    Raises RuntimeError when nothing reconstructs. `map_only`: mapping alone,
    on the matches an earlier call left in `workdir`."""
    pycolmap: Any = importlib.import_module("pycolmap")  # no usable type stubs

    db = workdir / "database.db"
    prior = params.get("focal_prior_px")
    if not params.get("map_only"):
        _extract_and_match(pycolmap, db, image_dir, mask_dir, image_names, params)
    return _map(pycolmap, db, workdir, image_dir, image_names, params, prior)


def _extract_and_match(
    pycolmap: Any,
    db: Path,
    image_dir: Path,
    mask_dir: Path | None,
    image_names: list[str],
    params: dict[str, Any],
) -> None:
    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = str(params["camera_model"]).upper()
    if mask_dir is not None:
        reader_opts.mask_path = str(mask_dir)
    w, h = _image_size(image_dir / image_names[0])
    prior = params.get("focal_prior_px")
    if prior:
        # Lens metadata: COLMAP starts from this focal (and knows it has one).
        reader_opts.camera_params = colmap_camera_params(reader_opts.camera_model, prior, w, h)
    ext = pycolmap.FeatureExtractionOptions()
    ext.sift.max_num_features = int(params["sift_max_features"])
    ext.sift.peak_threshold = float(params["sift_peak_threshold"])
    threads = int(params.get("sift_num_threads", 0) or 0)
    if threads <= 0:
        threads = sift_threads_for_ram(w, h, _free_ram_gb(), os.cpu_count() or 1)
    ext.num_threads = threads
    _log.info(
        "Camera solve: extracting features on %d frames at %dx%d, %d threads",
        len(image_names),
        w,
        h,
        threads,
    )
    pycolmap.extract_features(
        database_path=db,
        image_path=image_dir,
        image_names=list(image_names),
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader_opts,
        extraction_options=ext,
    )
    _log.info("Camera solve: matching (%s)", params["matcher"])
    if params["matcher"] == "exhaustive":
        pycolmap.match_exhaustive(db)
    else:
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = int(params["sequential_overlap"])
        pycolmap.match_sequential(db, pairing_options=pairing)


def _map(
    pycolmap: Any,
    db: Path,
    workdir: Path,
    image_dir: Path,
    image_names: list[str],
    params: dict[str, Any],
    prior: Any,
) -> tuple[Any, Path]:
    sparse = workdir / str(params.get("sparse_name") or "sparse")
    sparse.mkdir(exist_ok=True)
    fixed = bool(prior and params.get("focal_fixed"))
    _log.info("Camera solve: mapping%s", " (focal locked to the lens)" if fixed else "")
    if params.get("mapper") == "global":
        recs = pycolmap.global_mapping(database_path=db, image_path=image_dir, output_path=sparse)
        return _pick_model(recs, sparse)
    need = float(params.get("min_registered_fraction", 0.5)) * len(image_names)
    attempts = max(1, int(params.get("mapping_attempts", 1)))
    best: tuple[Any, Path] | None = None
    for seed in range(attempts):
        out = sparse / f"seed{seed}"
        out.mkdir(exist_ok=True)
        opts = pycolmap.IncrementalPipelineOptions()
        opts.random_seed = seed
        if fixed:
            opts.ba_refine_focal_length = False
        if params.get("start_angle_deg"):
            opts.mapper.init_min_tri_angle = float(params["start_angle_deg"])
        recs = pycolmap.incremental_mapping(
            database_path=db, image_path=image_dir, output_path=out, options=opts
        )
        if recs:
            rec, model_dir = _pick_model(recs, out)
            if best is None or rec.num_reg_images() > best[0].num_reg_images():
                best = (rec, model_dir)
            if rec.num_reg_images() >= need:
                break
        got = best[0].num_reg_images() if best else 0
        if seed + 1 < attempts:
            _log.info(
                "Camera solve: mapping seed %d covered %d/%d frames, retrying",
                seed,
                got,
                len(image_names),
            )
    if best is None:
        _no_reconstruction()
    return best


#: When the artist gets the hint that this camera is slow and can be skipped.
#: Nothing stops by itself.
_SLOW_BASE_S = 300.0
_SLOW_PER_FRAME_S = 5.0


def colmap_stage(line: str, params: dict[str, Any]) -> str:
    """What a log line of the COLMAP child means for the artist ("" = nothing
    new): the step it is on, and which try."""
    tries = max(1, int(params.get("mapping_attempts", 1)))
    locked = ", lens locked" if params.get("focal_fixed") else ""
    if "extracting features" in line:
        return "finding points" + locked
    if "matching (" in line:
        return "matching frames" + locked
    if "mapping seed" in line:
        seed = int(line.split("mapping seed", 1)[1].split()[0])
        return f"solving, try {seed + 2} of {tries}{locked}"
    if "Camera solve: mapping" in line:
        return f"solving, try 1 of {tries}{locked}"
    return ""


def run_colmap_subprocess(
    workdir: Path,
    image_dir: Path,
    mask_dir: Path | None,
    image_names: list[str],
    params: dict[str, Any],
    timeout_s: float = 0.0,
    snapshot: Path | None = None,
) -> Path:
    """`run_colmap` in a child Python (`colmap_worker`): a native crash
    (pycolmap can segfault in SIFT extraction on long shots) becomes a
    RuntimeError here instead of killing the whole run. Returns the model
    folder. With `snapshot` the child also saves the reconstruction there
    as plain data (`colmap_plain.read_snapshot`)."""
    job = workdir / "colmap_job.json"
    result = workdir / "colmap_result.json"
    result.unlink(missing_ok=True)
    spec: dict[str, Any] = {
        "workdir": str(workdir),
        "image_dir": str(image_dir),
        "mask_dir": str(mask_dir) if mask_dir is not None else None,
        "image_names": list(image_names),
        "params": {k: params[k] for k in _COLMAP_PARAMS if k in params},
        "result": str(result),
    }
    if snapshot is not None:
        spec["snapshot"] = str(snapshot)
    job.write_text(json.dumps(spec), encoding="utf-8")
    cmd = [sys.executable, "-m", "live_action_aov.passes.camera.colmap_worker", str(job)]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        creationflags=flags,
    )
    # Line by line, so a 30-minute SIFT run shows its progress live.
    killed = threading.Event()

    def _kill() -> None:
        killed.set()
        child.end_tree(proc)

    timer = threading.Timer(timeout_s, _kill) if timeout_s else None
    if timer is not None:
        timer.start()
    tail: list[str] = []
    try:
        assert proc.stdout is not None
        with child.guarded(proc):
            for raw in proc.stdout:
                line = raw.rstrip()
                if line.startswith("Camera solve:"):
                    _log.info("%s", line)
                    if stage := colmap_stage(line, params):
                        cancel.tell(stage)
                elif line:
                    tail = [*tail[-2:], line]
            code = proc.wait()
    finally:
        if timer is not None:
            timer.cancel()
    if killed.is_set() and not result.is_file():
        raise RuntimeError(f"Camera track: COLMAP did not finish in {timeout_s:.0f} s.")
    if code != 0 or not result.is_file():
        # Windows reports an access violation as 0xC0000005, POSIX as -signal.
        shown = f"signal {-code}" if code < 0 else f"0x{code:08X}" if code > 255 else str(code)
        raise RuntimeError(
            f"Camera track: COLMAP crashed (exit code {shown}); the other passes are not "
            f"affected. {' | '.join(tail)}".strip()
        )
    out = json.loads(result.read_text(encoding="utf-8"))
    if "error" in out:
        raise RuntimeError(out["error"])
    return Path(out["model_dir"])


def pycolmap_isolated(params: dict[str, Any]) -> bool:
    """True when this process must not load pycolmap (`colmap_isolate`):
    by default on a Mac only."""
    v = params.get("colmap_isolate", "auto")
    if isinstance(v, str):
        low = v.strip().lower()
        if low in ("", "auto"):
            return sys.platform == "darwin"
        return low in ("1", "true", "yes", "on")
    return bool(v)


def read_verified_pairs_subprocess(
    db_path: Path, frame_list: list[tuple[int, str]], min_inliers: int = 30
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """`read_verified_pairs` in a child Python (`colmap_worker`), for a
    process that must not load pycolmap. Same result; any failure of the
    child is a RuntimeError."""
    from live_action_aov.passes.camera.colmap_plain import load_pairs

    work = db_path.parent
    job, result, out = (
        work / "colmap_pairs_job.json",
        work / "colmap_pairs_result.json",
        work / "colmap_pairs.npz",
    )
    result.unlink(missing_ok=True)
    job.write_text(
        json.dumps(
            {
                "mode": "pairs",
                "db": str(db_path),
                "frame_list": [[int(f), str(name)] for f, name in frame_list],
                "min_inliers": int(min_inliers),
                "pairs": str(out),
                "result": str(result),
            }
        ),
        encoding="utf-8",
    )
    cmd = [sys.executable, "-m", "live_action_aov.passes.camera.colmap_worker", str(job)]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    proc = child.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        creationflags=flags,
    )
    if proc.returncode != 0 or not result.is_file():
        tail = " | ".join((proc.stdout or "").strip().splitlines()[-2:])
        raise RuntimeError(f"COLMAP's matches could not be read (exit {proc.returncode}). {tail}")
    res = json.loads(result.read_text(encoding="utf-8"))
    if "error" in res:
        raise RuntimeError(res["error"])
    return load_pairs(out)


#: SIFT extraction RAM per thread, GB per megapixel of the solve image
#: (measured: ~0.45 GB at 1920, ~1.3 at 2816, ~1.65 at 3840 px wide).
_SIFT_GB_PER_MPIX = 0.3
#: Without psutil: a cap that fits a 16-32 GB box at ~2K, not every core.
_SIFT_THREADS_UNKNOWN_RAM = 8


def colmap_camera_params(model: str, focal_px: float, w: int, h: int) -> str:
    """COLMAP `camera_params` string: `focal_px` and a centred principal
    point for a `w` x `h` image."""
    f, cx, cy = float(focal_px), w / 2.0, h / 2.0
    model = str(model).upper()
    if model == "PINHOLE":
        return f"{f},{f},{cx},{cy}"
    if model == "SIMPLE_RADIAL":
        return f"{f},{cx},{cy},0"
    return f"{f},{cx},{cy}"


_VERDICT_RANK = {"GOOD": 0, "WEAK": 1, "FAILED": 2}


def _solve_rank(solve: CameraSolve) -> tuple[int, int, float]:
    """Sort key, lower = better camera: referee verdict, then more frames,
    then lower held-out error."""
    q = solve.quality
    held = float(q.heldout_error_px) if q.heldout_error_px is not None else float("inf")
    return (_VERDICT_RANK.get(str(q.verdict or ""), 3), -int(q.registered_frame_count), held)


def release_gpu_for_cpu_step(step: str) -> None:
    """Give torch's cached GPU memory back before a CPU-only step and log
    what this run still holds. Never initialises CUDA itself."""
    import gc

    gc.collect()
    torch: Any = sys.modules.get("torch")
    try:
        ready = torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized()
    except Exception:  # pragma: no cover - a broken CUDA install
        ready = False
    if not ready:
        _log.info("Camera solve: %s runs on the CPU; this run holds no GPU memory.", step)
        return
    before = torch.cuda.memory_reserved() / 2**30
    torch.cuda.empty_cache()
    after = torch.cuda.memory_reserved() / 2**30
    free_b, total_b = torch.cuda.mem_get_info()
    _log.info(
        "Camera solve: GPU released before %s (CPU only): torch cache %.2f -> %.2f GB "
        "(%.2f GB still in use by tensors); card %.1f / %.1f GB used, other programs included.",
        step,
        before,
        after,
        torch.cuda.memory_allocated() / 2**30,
        (total_b - free_b) / 2**30,
        total_b / 2**30,
    )


def _fov_x_deg(solve: CameraSolve) -> float | None:
    """Horizontal FOV of a solve's camera, None when it has no usable focal."""
    intr = solve.intrinsics
    if intr.fx_px <= 0 or intr.width_px <= 0:
        return None
    return float(np.degrees(2.0 * np.arctan(intr.width_px / (2.0 * intr.fx_px))))


def _fov_text(fov: float | None) -> str:
    return "undefined" if fov is None else f"{fov:.1f} deg"


def sift_threads_for_ram(w: int, h: int, free_gb: float | None, cpus: int) -> int:
    """SIFT threads that fit in `free_gb` (keeping 20 % headroom); at most
    `_SIFT_THREADS_UNKNOWN_RAM` when the free RAM cannot be read."""
    if free_gb is None:
        return max(1, min(cpus, _SIFT_THREADS_UNKNOWN_RAM))
    per_thread = 0.1 + _SIFT_GB_PER_MPIX * w * h / 1e6
    return max(1, min(cpus, int(0.8 * free_gb / per_thread)))


def _free_ram_gb() -> float | None:
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil is in the camera extra
        return None
    return float(psutil.virtual_memory().available) / 1e9


def _image_size(path: Path) -> tuple[int, int]:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return (int(img.shape[1]), int(img.shape[0])) if img is not None else (0, 0)


def _pick_model(recs: dict[int, Any], out: Path) -> tuple[Any, Path]:
    """Largest of the mapper's models and its folder."""
    if not recs:
        _no_reconstruction()
    key, rec = max(recs.items(), key=lambda kv: kv[1].num_reg_images())
    model_dir = out / str(key)
    if not model_dir.exists():  # some pycolmap builds write only the best model
        model_dir.mkdir(parents=True, exist_ok=True)
        rec.write(str(model_dir))
    return rec, model_dir


def _no_reconstruction() -> NoReturn:
    raise RuntimeError(
        f"{_NO_RECONSTRUCTION} Likely causes: no parallax "
        "(locked-off / pure pan), heavy motion blur, or a textureless plate."
    )


# ---------------------------------------------------------------------------
# Pure helpers (unit-testable without pycolmap)
# ---------------------------------------------------------------------------


def opencv_to_opengl_world_from_camera(
    R_cw: np.ndarray, t_cw: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """COLMAP `cam_from_world` (OpenCV camera) -> OpenGL `world_from_camera`.

    Both frames are flipped: the camera-local frame (OpenCV -> OpenGL) AND
    the world. COLMAP's world is the first camera's OpenCV frame (Y down,
    Z forward); rotating it 180 deg about X makes it Y-up with the camera
    looking down -Z, so the scene is upright in Nuke. Points get the same
    world flip (`world_point_to_gl`), so cameras and cloud stay consistent.

    Returns `(R_wc_gl, camera_world_position)`.
    """
    R_cw = np.asarray(R_cw, dtype=np.float64).reshape(3, 3)
    t_cw = np.asarray(t_cw, dtype=np.float64).reshape(3)
    F = _OPENCV_TO_OPENGL_FLIP
    R_wc_cv = R_cw.T
    return F @ R_wc_cv @ F, F @ (-R_wc_cv @ t_cw)


def rotation_matrix_to_euler_zxy_deg(R: np.ndarray) -> tuple[float, float, float]:
    """Decompose `R = Ry(b) @ Rx(a) @ Rz(c)` into `(a, b, c)` degrees —
    Nuke's `rot_order ZXY` (Rz applied first to local vectors)."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    alpha = math.asin(max(-1.0, min(1.0, float(-R[1, 2]))))
    if abs(math.cos(alpha)) > 1e-6:
        beta = math.atan2(float(R[0, 2]), float(R[2, 2]))
        gamma = math.atan2(float(R[1, 0]), float(R[1, 1]))
    else:  # gimbal lock: pin gamma
        gamma = 0.0
        beta = math.atan2(-float(R[2, 0]), float(R[0, 0]))
    return math.degrees(alpha), math.degrees(beta), math.degrees(gamma)


def _pose(img: Any) -> Any:
    """`cam_from_world` is a property in pycolmap 3.x, a method in 4.x."""
    cfw = img.cam_from_world
    return cfw() if callable(cfw) else cfw


def _is_registered(img: Any) -> bool:
    has = getattr(img, "has_pose", None)
    if has is None:
        return True
    return bool(has() if callable(has) else has)


def _intrinsics(camera: Any, plate_wh: tuple[int, int], params: dict[str, Any]) -> Intrinsics:
    """Read a pycolmap camera and rescale it from solve to plate resolution."""
    model = str(getattr(camera, "model_name", None) or getattr(camera, "model", "")).upper()
    model = model.split(".")[-1]
    p = [float(x) for x in camera.params]
    dist: list[float] = []
    if model == "SIMPLE_PINHOLE":
        fx = fy = p[0]
        cx, cy = p[1], p[2]
    elif model == "PINHOLE":
        fx, fy, cx, cy = p[:4]
    elif model == "SIMPLE_RADIAL":
        fx = fy = p[0]
        cx, cy = p[1], p[2]
        dist = [p[3]]
    else:
        raise ValueError(
            f"Unsupported COLMAP camera model {model}; use one of {_SUPPORTED_MODELS}."
        )
    sw, sh = int(camera.width), int(camera.height)
    pw, ph = plate_wh if plate_wh[0] > 0 else (sw, sh)
    sx, sy = pw / max(sw, 1), ph / max(sh, 1)
    fx, cx, fy, cy = fx * sx, cx * sx, fy * sy, cy * sy
    hap = float(params.get("haperture_mm", 24.892))
    return Intrinsics(
        fx_px=fx,
        fy_px=fy,
        cx_px=cx,
        cy_px=cy,
        width_px=pw,
        height_px=ph,
        haperture_mm_hint=hap,
        vaperture_mm_hint=hap * ph / max(pw, 1),
        focal_mm_hint=fx * hap / max(pw, 1),
        distortion_model="simple_radial" if dist else "pinhole",
        distortion_params=dist,
    )


def build_solve_from_reconstruction(
    reconstruction: Any,
    *,
    frame_list: list[tuple[int, str]],
    plate_wh: tuple[int, int] = (0, 0),
    params: dict[str, Any],
    masked_labels: list[str] | None = None,
    verdict: Any,
) -> CameraSolve:
    """pycolmap `Reconstruction` -> `CameraSolve` (OpenGL poses, Nuke Eulers,
    plate-resolution intrinsics, per-frame reprojection error in plate px).

    `verdict` (`pnp.PnPVerdict`, from `PyColmapCameraPass._referee_sfm`) is
    not optional: COLMAP's reprojection error is measured on the features
    it fitted, so every SfM camera carries the independent held-out verdict
    that leads its warnings and the Nuke label, like the PnP camera."""
    if verdict is None:
        raise TypeError("build_solve_from_reconstruction needs the referee's verdict.")
    name_to_frame = {name: frame for frame, name in frame_list}
    images = [
        im
        for im in reconstruction.images.values()
        if _is_registered(im) and im.name in name_to_frame
    ]
    cam_counts: dict[int, int] = {}
    for im in images:
        cam_counts[im.camera_id] = cam_counts.get(im.camera_id, 0) + 1
    if not cam_counts:
        raise RuntimeError("Camera track: reconstruction has no registered frames.")
    camera = reconstruction.cameras[max(cam_counts, key=lambda k: cam_counts[k])]
    intr = _intrinsics(camera, plate_wh, params)
    px_scale = intr.width_px / max(int(camera.width), 1)

    extrinsics: list[Extrinsic] = []
    per_frame_err: dict[int, float] = {}
    per_frame_count: dict[int, int] = {}
    for im in images:
        frame = name_to_frame[im.name]
        pose = _pose(im)
        R_cw = np.asarray(pose.rotation.matrix(), dtype=np.float64)
        t_cw = np.asarray(pose.translation, dtype=np.float64)
        R_gl, t_gl = opencv_to_opengl_world_from_camera(R_cw, t_cw)
        extrinsics.append(
            Extrinsic(
                frame=frame,
                translation=(float(t_gl[0]), float(t_gl[1]), float(t_gl[2])),
                rotation_euler_zxy_deg=rotation_matrix_to_euler_zxy_deg(R_gl),
                rotation_matrix=tuple(tuple(float(v) for v in row) for row in R_gl),  # type: ignore[arg-type]
            )
        )
        errs = _image_reprojection_errors(reconstruction, im)
        if errs.size:
            per_frame_err[frame] = float(errs.mean() * px_scale)
            per_frame_count[frame] = int(errs.size)
    extrinsics.sort(key=lambda e: e.frame)

    points: list[ScenePoint] = []
    for pt in reconstruction.points3D.values():
        xyz = np.asarray(pt.xyz, dtype=np.float64)
        rgb = getattr(pt, "color", None)
        color = (255, 255, 255) if rgb is None else (int(rgb[0]), int(rgb[1]), int(rgb[2]))
        track = getattr(pt, "track", None)
        points.append(
            ScenePoint(
                xyz=world_point_to_gl((float(xyz[0]), float(xyz[1]), float(xyz[2]))),
                color_rgb=color,
                reprojection_error_px=float(getattr(pt, "error", 0.0)) * px_scale,
                track_length=int(track.length())
                if track is not None and hasattr(track, "length")
                else 0,
            )
        )

    registered = {e.frame for e in extrinsics}
    total = len(frame_list)
    quality = _quality(per_frame_err, per_frame_count, len(registered), total, intr, extrinsics)
    _apply_verdict(quality, verdict, px_scale, total, metric=False)
    quality.frames = referee_frames(verdict, frame_list, registered, px_scale, params)
    return CameraSolve(
        shot=ShotRef(),
        backend=BackendInfo(
            name="pycolmap",
            version=_pycolmap_version(),
            matcher=str(params.get("matcher", "sequential")),
            sequential_overlap=int(params.get("sequential_overlap", 10)),
            camera_model=str(params.get("camera_model", "SIMPLE_PINHOLE")),
            sift_max_features=int(params.get("sift_max_features", 8192)),
            max_image_size=int(params.get("max_image_size", 1920)),
            mapper=str(params.get("mapper", "incremental")),
            masked_labels=list(masked_labels or []),
        ),
        conventions=Conventions(),
        intrinsics=intr,
        extrinsics=extrinsics,
        unregistered_frames=sorted(f for f, _ in frame_list if f not in registered),
        points=points,
        quality=quality,
    )


def lens_focal_mm(attrs: dict[str, Any]) -> float | None:
    """Lens focal length (mm) from plate metadata (ARRI `.../FocalLength`)."""
    for k, v in (attrs or {}).items():
        if str(k).lower().endswith("focallength"):
            try:
                mm = float(v)
            except (TypeError, ValueError):
                continue
            if 1.0 < mm < 2000.0:
                return mm
    return None


def read_verified_pairs(
    db_path: Path, frame_list: list[tuple[int, str]], min_inliers: int = 30
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """(i, j, xi, xj) per verified COLMAP pair: indices into `frame_list`,
    inlier keypoint pixels at solve resolution."""
    pycolmap: Any = importlib.import_module("pycolmap")
    name_to_idx = {name: k for k, (_f, name) in enumerate(frame_list)}
    db = pycolmap.Database.open(str(db_path))
    try:
        ids = {im.image_id: name_to_idx.get(im.name) for im in db.read_all_images()}
        kp: dict[int, np.ndarray] = {}
        pair_ids, geoms = db.read_two_view_geometries()
        out = []
        for pid, g in zip(pair_ids, geoms, strict=False):
            a, b = int(pid) // 2147483647, int(pid) % 2147483647  # COLMAP pair id
            m = np.asarray(g.inlier_matches)
            i, j = ids.get(a), ids.get(b)
            if len(m) < min_inliers or i is None or j is None:
                continue
            for iid in (a, b):
                if iid not in kp:
                    kp[iid] = np.asarray(db.read_keypoints(iid))[:, :2].astype(np.float64)
            xi, xj = kp[a][m[:, 0]], kp[b][m[:, 1]]
            out.append((i, j, xi, xj) if i < j else (j, i, xj, xi))
        return out
    finally:
        db.close()


def build_solve_from_nodal(
    sol: Any,
    *,
    frame_list: list[tuple[int, str]],
    plate_wh: tuple[int, int],
    solve_wh: tuple[int, int],
    params: dict[str, Any],
    masked_labels: list[str] | None = None,
    pairs: list[tuple[int, int, np.ndarray, np.ndarray]] | None = None,
    lens_mm: float | None = None,
    focal_source: str = "nodal_pan",
    point_distance: float = 100.0,
    max_points: int = 4000,
    verdict: Any,
) -> CameraSolve:
    """`nodal.NodalSolve` -> `CameraSolve`: rotation-only poses (camera at
    the origin), plate-resolution intrinsics, and the matched features as
    points on a sphere `point_distance` away (to check the pan in Nuke).

    `verdict` (`pnp.PnPVerdict`, from `PyColmapCameraPass._referee_nodal`)
    is not optional: the fit error is measured on the matches the
    rotations were fitted to, so every nodal camera carries the
    independent held-out verdict that leads its warnings and the Nuke
    label, like the SfM and PnP cameras."""
    if verdict is None:
        raise TypeError("build_solve_from_nodal needs the referee's verdict.")
    sw, sh = solve_wh
    pw, ph = plate_wh if plate_wh[0] > 0 else solve_wh
    scale = pw / max(sw, 1)
    f = float(sol.focal_px) * scale
    hap = float(params.get("haperture_mm", 24.892))
    intr = Intrinsics(
        fx_px=f,
        fy_px=f,
        cx_px=pw / 2.0,
        cy_px=ph / 2.0,
        width_px=pw,
        height_px=ph,
        haperture_mm_hint=hap,
        vaperture_mm_hint=hap * ph / max(pw, 1),
        focal_mm_hint=float(lens_mm) if lens_mm else f * hap / max(pw, 1),
        distortion_model="pinhole",
        distortion_params=[],
        source=focal_source,
    )
    extrinsics: list[Extrinsic] = []
    per_err: dict[int, float] = {}
    per_count: dict[int, int] = {}
    for k, R_cw in sol.rotations.items():
        frame = frame_list[k][0]
        R_gl, t_gl = opencv_to_opengl_world_from_camera(R_cw, np.zeros(3))
        extrinsics.append(
            Extrinsic(
                frame=frame,
                translation=(float(t_gl[0]), float(t_gl[1]), float(t_gl[2])),
                rotation_euler_zxy_deg=rotation_matrix_to_euler_zxy_deg(R_gl),
                rotation_matrix=tuple(tuple(float(v) for v in row) for row in R_gl),  # type: ignore[arg-type]
            )
        )
        if k in sol.frame_error_px:
            per_err[frame] = float(sol.frame_error_px[k]) * scale
            per_count[frame] = int(sol.frame_match_count.get(k, 0))
    extrinsics.sort(key=lambda e: e.frame)
    points: list[ScenePoint] = []
    if pairs:
        from live_action_aov.passes.camera.nodal import bearings

        rng = np.random.default_rng(0)
        per_pair = max(1, max_points // len(pairs))
        for i, _j, xi, _xj in pairs:
            if i not in sol.rotations:
                continue
            sel = rng.choice(len(xi), min(per_pair, len(xi)), replace=False)
            dirs = bearings(xi[sel], float(sol.focal_px), (sw / 2.0, sh / 2.0)) @ sol.rotations[i]
            for d in dirs * point_distance:
                points.append(
                    ScenePoint(
                        xyz=world_point_to_gl((float(d[0]), float(d[1]), float(d[2]))),
                        color_rgb=(255, 255, 255),
                        reprojection_error_px=0.0,
                        track_length=2,
                    )
                )
    registered = {e.frame for e in extrinsics}
    quality = _quality(per_err, per_count, len(registered), len(frame_list), intr, extrinsics)
    _apply_verdict(quality, verdict, scale, len(frame_list), metric=False)
    quality.frames = referee_frames(verdict, frame_list, registered, scale, params)
    return CameraSolve(
        shot=ShotRef(),
        backend=BackendInfo(
            name="pycolmap",
            version=_pycolmap_version(),
            matcher=str(params.get("matcher", "sequential")),
            sequential_overlap=int(params.get("sequential_overlap", 10)),
            camera_model="SIMPLE_PINHOLE",
            sift_max_features=int(params.get("sift_max_features", 8192)),
            max_image_size=int(params.get("max_image_size", 1920)),
            mapper="nodal",
            masked_labels=list(masked_labels or []),
        ),
        conventions=Conventions(),
        intrinsics=intr,
        extrinsics=extrinsics,
        unregistered_frames=sorted(fr for fr, _ in frame_list if fr not in registered),
        points=points,
        quality=quality,
    )


def build_solve_from_pnp(
    sol: Any,
    *,
    frame_list: list[tuple[int, str]],
    plate_wh: tuple[int, int],
    solve_wh: tuple[int, int],
    params: dict[str, Any],
    masked_labels: list[str] | None = None,
    fov_note: str = "",
    max_points: int = 30000,
    verdict: Any = None,
) -> CameraSolve:
    """`pnp.PnPSolve` -> `CameraSolve`: world = the anchor camera (OpenCV),
    flipped to Y-up like every other solve; metres from DA3. `verdict`
    (`pnp.PnPVerdict`) leads the warnings, hence the Nuke camera label."""
    sw, _sh = solve_wh
    pw, ph = plate_wh if plate_wh[0] > 0 else solve_wh
    scale = pw / max(sw, 1)
    f = float(sol.K[0, 0]) * scale
    hap = float(params.get("haperture_mm", 24.892))
    intr = Intrinsics(
        fx_px=f,
        fy_px=f,
        cx_px=pw / 2.0,
        cy_px=ph / 2.0,
        width_px=pw,
        height_px=ph,
        haperture_mm_hint=hap,
        vaperture_mm_hint=hap * ph / max(pw, 1),
        focal_mm_hint=f * hap / max(pw, 1),
        distortion_model="pinhole",
        distortion_params=[],
        source="da3_depth_pnp",
    )
    extrinsics: list[Extrinsic] = []
    per_err: dict[int, float] = {}
    per_count: dict[int, int] = {}
    for k, (R_cw, t_cw) in sorted(sol.poses.items()):
        frame = frame_list[k][0]
        R_gl, t_gl = opencv_to_opengl_world_from_camera(R_cw, t_cw)
        extrinsics.append(
            Extrinsic(
                frame=frame,
                translation=(float(t_gl[0]), float(t_gl[1]), float(t_gl[2])),
                rotation_euler_zxy_deg=rotation_matrix_to_euler_zxy_deg(R_gl),
                rotation_matrix=tuple(tuple(float(v) for v in row) for row in R_gl),  # type: ignore[arg-type]
            )
        )
        per_err[frame] = float(sol.frame_error_px.get(k, 0.0)) * scale
        per_count[frame] = int(sol.frame_inliers.get(k, 0))
    step = max(1, len(sol.points) // max_points)
    points = [
        ScenePoint(
            xyz=world_point_to_gl((float(p[0]), float(p[1]), float(p[2]))),
            color_rgb=(int(c[0]), int(c[1]), int(c[2])),
            reprojection_error_px=0.0,
            track_length=1,
        )
        for p, c in zip(sol.points[::step], sol.colors[::step], strict=True)
    ]
    registered = {e.frame for e in extrinsics}
    quality = _quality(per_err, per_count, len(registered), len(frame_list), intr, extrinsics)
    quality.warnings.insert(
        0,
        "Depth-anchored PnP camera (SfM found too little parallax): 3D from Depth Anything 3 "
        f"depth of frame {frame_list[sol.anchor][0]}, "
        f"{fov_note or 'FOV estimated by LiteCalib'}; "
        "scale in metres is Depth Anything 3's estimate.",
    )
    if verdict is not None:
        _apply_verdict(quality, verdict, scale, len(frame_list), metric=True)
        quality.frames = referee_frames(verdict, frame_list, registered, scale, params)
    return CameraSolve(
        shot=ShotRef(),
        backend=BackendInfo(
            name="pycolmap",
            version=_pycolmap_version(),
            matcher=str(params.get("matcher", "sequential")),
            sequential_overlap=int(params.get("sequential_overlap", 10)),
            camera_model="PINHOLE",
            sift_max_features=int(params.get("sift_max_features", 8192)),
            max_image_size=int(params.get("max_image_size", 1920)),
            mapper="depth_pnp",
            masked_labels=list(masked_labels or []),
        ),
        conventions=Conventions(
            units="metres",
            unit_note="Metric scale from Depth Anything 3 on one frame: an estimate, not a survey.",
        ),
        intrinsics=intr,
        extrinsics=extrinsics,
        unregistered_frames=sorted(fr for fr, _ in frame_list if fr not in registered),
        points=points,
        quality=quality,
    )


def _image_reprojection_errors(reconstruction: Any, im: Any) -> np.ndarray:
    """Pixel residuals (solve res) of every triangulated observation in `im`."""
    saved = getattr(im, "reprojection_errors", None)
    if saved is not None:  # computed next to COLMAP (`colmap_plain`)
        return np.asarray(saved, dtype=np.float64)
    errs: list[float] = []
    for p2d in im.points2D:
        has = p2d.has_point3D
        if not (has() if callable(has) else has):
            continue
        pt = reconstruction.points3D[p2d.point3D_id]
        proj = im.project_point(pt.xyz)
        if proj is None:
            continue
        errs.append(
            float(
                np.hypot(
                    *(np.asarray(proj, dtype=np.float64) - np.asarray(p2d.xy, dtype=np.float64))
                )
            )
        )
    return np.asarray(errs, dtype=np.float64)


def _apply_verdict(
    quality: Quality, verdict: Any, scale: float, n_frames: int, *, metric: bool
) -> None:
    """Write a `pnp.PnPVerdict` into `quality`: the verdict line leads the
    warnings (hence the Nuke label), `verdict`, `heldout_error_px` (plate
    px = solve px x `scale`) and `nodal` feed the GUI light, `liveaov qc`
    and the splat gate. `metric`
    solves (PnP, metres from DA3) state the travel in metres; an SfM
    solve has no scale, so only the parallax (travel over depth) is said."""
    held_plate: float | None = float(verdict.heldout_px) * scale
    assert held_plate is not None
    if math.isfinite(held_plate):
        held = f"held-out error {held_plate:.1f} px (plate res)"
    else:
        # The referee could not test the camera (its tracks were lost): no
        # number to report, and `assess` has already said FAILED.
        held, held_plate = "held-out error not measurable (tracks lost)", None
    line = (
        f"{verdict.verdict} CANDIDATE - {'NODAL' if verdict.nodal else 'translated'}: "
        f"{held}, {len(verdict.reliable)}/{n_frames} reliable frames, "
    )
    if metric:
        line += (
            f"travel {verdict.travel_m:.2f} m = {100 * verdict.parallax:.1f} % of the "
            f"{verdict.depth_m:.1f} m median depth"
        )
    else:
        line += (
            f"travel {100 * verdict.parallax:.1f} % of the median scene depth "
            "(KLT referee, held out frame by frame)"
        )
    if verdict.verdict == "FAILED":
        line += " - DO NOT USE"
    quality.warnings.insert(0, line)
    quality.verdict = verdict.verdict
    quality.heldout_error_px = held_plate
    quality.nodal = bool(verdict.nodal)


def referee_frames(
    verdict: Any,
    frame_list: list[tuple[int, str]],
    posed: set[int],
    scale: float,
    params: dict[str, Any],
) -> dict[int, RefereeFrame]:
    """`Quality.frames`: the referee's per-frame result (`verdict`, a
    `pnp.PnPVerdict` keyed by local frame index at solve resolution) for
    every frame of `frame_list`, keyed by plate frame, in plate px (solve px
    x `scale`). `posed`: the plate frames the written camera has a pose on;
    a frame the referee measured but the camera left out (an unreliable PnP
    frame) keeps its number and is not `ok`. A frame is `ok` with a pose, a
    finite error and at least `referee_min_points` points."""
    min_points = int(params.get("referee_min_points", 20))
    errs = getattr(verdict, "frame_heldout_px", {}) or {}
    counts = getattr(verdict, "frame_points", {}) or {}
    out: dict[int, RefereeFrame] = {}
    for k, (frame, _name) in enumerate(frame_list):
        e = errs.get(k)
        n = int(counts.get(k, 0))
        px = round(float(e) * scale, 3) if e is not None and math.isfinite(e) else None
        out[int(frame)] = RefereeFrame(
            heldout_median_px=px,
            n_points=n,
            ok=bool(frame in posed and px is not None and n >= min_points),
        )
    return out


def _quality(
    per_frame_err: dict[int, float],
    per_frame_count: dict[int, int],
    registered: int,
    total: int,
    intr: Intrinsics,
    extrinsics: list[Extrinsic],
) -> Quality:
    aggregate = float(np.mean(list(per_frame_err.values()))) if per_frame_err else 0.0
    err_score = max(0.0, min(1.0, (2.0 - aggregate) / 1.5)) if per_frame_err else 0.0
    reg_ratio = registered / max(total, 1)
    warnings: list[str] = []
    if reg_ratio < 0.9:
        warnings.append(
            f"Only {registered}/{total} frames registered - the solve may have split "
            "(cut, whip pan, frames with no parallax)."
        )
    if aggregate > 1.5:
        warnings.append(
            f"Mean reprojection error {aggregate:.2f} px at plate resolution (>1.5 px): "
            "check for moving objects (run a SAM 3 matte in the same job to mask them) "
            "or lens distortion (camera_model SIMPLE_RADIAL)."
        )
    if per_frame_count and min(per_frame_count.values()) < 50:
        weakest = min(per_frame_count, key=lambda k: per_frame_count[k])
        warnings.append(f"Frame {weakest} has only {per_frame_count[weakest]} tracked points.")
    if len(extrinsics) >= 2:
        pos = np.array([e.translation for e in extrinsics])
        if np.linalg.norm(pos.max(0) - pos.min(0)) < 1e-6:
            warnings.append("Camera does not translate - nodal pan; depth/scale unreliable.")
    return Quality(
        per_frame_reprojection_error_px=per_frame_err,
        aggregate_reprojection_error_px=aggregate,
        tracked_points_count=per_frame_count,
        registered_frame_count=registered,
        total_frame_count=total,
        solve_confidence=round(0.7 * err_score + 0.3 * reg_ratio, 4),
        warnings=warnings,
    )


def write_points_ply(solve: CameraSolve, path: Path) -> None:
    """ASCII PLY of the sparse cloud, in the same Y-up world as the camera."""
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(solve.points)}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "end_header",
    ]
    for p in solve.points:
        x, y, z = p.xyz  # already in the Y-up GL world
        r, g, b = p.color_rgb
        lines.append(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_points_obj(solve: CameraSolve, path: Path) -> None:
    """The sparse cloud as an OBJ point cloud, for Nuke's ReadGeo2 (Nuke reads
    neither PLY nor USD points in the classic 3D system; verified on Nuke 16).
    The `p` elements matter: without them ReadGeo2 loads the vertices as
    nothing at all. Vertex colours ride along as `v x y z r g b`."""
    lines = ["# LiveActionAOV camera track point cloud (Y-up, same world as the camera)"]
    for p in solve.points:
        x, y, z = p.xyz
        r, g, b = p.color_rgb
        lines.append(f"v {x:.6f} {y:.6f} {z:.6f} {r / 255:.4f} {g / 255:.4f} {b / 255:.4f}")
    n = len(solve.points)
    for i in range(0, n, 64):
        lines.append("p " + " ".join(str(k + 1) for k in range(i, min(i + 64, n))))
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def world_point_to_gl(xyz: tuple[float, float, float]) -> tuple[float, float, float]:
    """Same 180 deg X rotation of the world as the cameras get."""
    return float(xyz[0]), -float(xyz[1]), -float(xyz[2])


def _pycolmap_version() -> str:
    """pycolmap's version, without loading it just to ask."""
    loaded: Any = sys.modules.get("pycolmap")
    if loaded is not None:
        return str(getattr(loaded, "__version__", "unknown"))
    try:
        return importlib.metadata.version("pycolmap")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover
        return "unknown"


__all__ = [
    "PyColmapCameraPass",
    "build_solve_from_reconstruction",
    "opencv_to_opengl_world_from_camera",
    "rotation_matrix_to_euler_zxy_deg",
    "write_points_ply",
]
