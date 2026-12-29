# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""`head_track`: a 3D head that follows the actor, as passes and as geometry.

Google's GNM head (Apache-2.0) is fitted to one face through the shot. Off by
default. It writes, in the utility EXR:

- `head.alpha`   the head's matte. With a person matte in the same run it is
  held inside it (`post.head_matte`), so hair, hands and props in front stay
  out of it;
- `head_N.x/y/z` normals in camera space, the same convention as `N`
  (+X right, +Y up, +Z toward the camera, unit length);
- `head.Z`       distance along the lens axis, metres, 0 off the head;
- `head_uv.x/y`  the head's texture coordinates (UDIM 1001-1007), 0 off it;

and next to it in `head/`: the animated mesh as USD and as an OBJ sequence,
the Nuke camera it lines up with, and a JSON with the per-frame confidence.
All geometry is in camera space.

The fit runs on the CPU in its own environment (`liveaov setup-head`), so the
graphics card stays free. Frames the fit is unsure of are listed in the run
report; their passes are written all the same.

One head per shot: the face the landmark model finds first. Crop the shot to
choose another.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from live_action_aov.core import cancel
from live_action_aov.core.output_layout import HEAD_DIR, file_name, sub_dir
from live_action_aov.core.pass_base import (
    ChannelSpec,
    DeviceSupport,
    License,
    MacSupport,
    PassType,
    TemporalMode,
    UtilityPass,
)
from live_action_aov.core.work_dir import make_work_dir
from live_action_aov.io.channels import (
    CH_HEAD_ALPHA,
    CH_HEAD_N_X,
    CH_HEAD_N_Y,
    CH_HEAD_N_Z,
    CH_HEAD_UV_X,
    CH_HEAD_UV_Y,
    CH_HEAD_Z,
)
from live_action_aov.io.writers import head_geo
from live_action_aov.passes.head import flags, gnm_bridge, raster
from live_action_aov.post.head_matte import is_person_label

_log = logging.getLogger(__name__)

#: A time code is a frame number. A whole number of codes per second, as in
#: the camera track's USD: Nuke's GeoImport reads the time code at
#: `frame * codes per second / 24`, so only 24 lands on the frame.
USD_FPS = 24
_GL = np.array([1.0, -1.0, -1.0])  # OpenCV camera axes -> Y up, -Z forward


class HeadTrackPass(UtilityPass):
    """GNM head fit, drawn into passes and exported as geometry."""

    name = "head_track"
    version = "1.0.0"
    license = License(
        spdx="Apache-2.0",
        commercial_use=True,
        commercial_tool_resale=True,
        notes="Google GNM / GMR / GLR v4: code and weights Apache-2.0. Downloaded by the user.",
    )
    pass_type = PassType.GEOMETRIC
    temporal_mode = TemporalMode.VIDEO_CLIP
    input_colorspace = "srgb_display"
    # No face in the shot is a property of the footage, not an error.
    footage_dependent = True
    # Runs after SAM when it is in the job: it knows then whether a person
    # matte will hold the head matte in.
    optional_artifacts = ["sam3_hard_masks"]
    # Which landmark model was asked for and which one made the head: goes
    # into the header of every EXR.
    provides_artifacts = ["head_track_info"]
    device_support = DeviceSupport(devices=("cpu",), mac=MacSupport.CPU)

    produces_channels = [
        ChannelSpec(name=CH_HEAD_ALPHA, description="Head matte, held inside the person matte"),
        ChannelSpec(name=CH_HEAD_Z, description="Head depth, metres (0 = no head)"),
        ChannelSpec(name=CH_HEAD_N_X, description="Head normal X, camera space, + right"),
        ChannelSpec(name=CH_HEAD_N_Y, description="Head normal Y, camera space, + up"),
        ChannelSpec(name=CH_HEAD_N_Z, description="Head normal Z, camera space, + to camera"),
        ChannelSpec(name=CH_HEAD_UV_X, description="Head texture U (UDIM tiles)"),
        ChannelSpec(name=CH_HEAD_UV_Y, description="Head texture V"),
    ]
    #: Never blended when a proxy run is scaled back to the plate: a mix of
    #: "head" and "no head" is a depth / normal / UV that is on neither.
    id_channels = (
        CH_HEAD_Z,
        CH_HEAD_N_X,
        CH_HEAD_N_Y,
        CH_HEAD_N_Z,
        CH_HEAD_UV_X,
        CH_HEAD_UV_Y,
    )

    DEFAULT_PARAMS: dict[str, Any] = {
        # "small", or "large" for a hard shot (motion blur, a face often
        # hidden): steadier there, slower everywhere.
        "landmark_model": "small",
        # Longest side of the frames the fit sees; 0 = as they are.
        "work_long_edge": 2048,
        "export_obj": True,
        "export_usd": True,
        # "" = LAOV_HEAD_PYTHON, else where `liveaov setup-head` installs.
        "head_python": "",
        # "" = the Models window's cache; else a folder holding huggingface/hub.
        "models_dir": "",
        "timeout_s": 0.0,  # 0 = no limit
        "proxy_upscale": "nearest",
    }

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__({**self.DEFAULT_PARAMS, **(params or {})})
        self._worker = gnm_bridge.Worker()
        self._workdir: Path | None = None
        self._labels: list[str] = []
        self._fit: dict[str, np.ndarray] = {}
        self._frames: list[int] = []
        self._state: flags.FrameState | None = None
        self._size = (0, 0)  # (w, h) the passes see
        self._used = str(self.params["landmark_model"])
        self._fallback: dict[str, Any] | None = None

    # --- setup ---
    @classmethod
    def missing_setup(cls, params: dict[str, Any] | None = None) -> str:
        p = {**cls.DEFAULT_PARAMS, **(params or {})}
        try:
            gnm_bridge.find_python(p)
            absent = gnm_bridge.absent_models(p)
        except (RuntimeError, ValueError) as e:
            return str(e)
        return gnm_bridge.missing_text(absent) if absent else ""

    @classmethod
    def wanted_model_ids(cls, params: dict[str, Any] | None = None) -> list[str] | None:
        return gnm_bridge.model_ids({**cls.DEFAULT_PARAMS, **(params or {})})

    def ingest_artifacts(self, artifacts: dict[str, dict[int, Any]]) -> None:
        hard = artifacts.get("sam3_hard_masks") or {}
        tracks = next(iter(hard.values())) if hard else {}
        self._labels = sorted({str(t.get("label") or "") for t in (tracks or {}).values()})

    # --- not a per-frame pass ---
    def preprocess(self, frames: np.ndarray) -> Any:
        raise NotImplementedError("head_track is VIDEO_CLIP; use run_shot().")

    def infer(self, tensor: Any) -> Any:
        raise NotImplementedError("head_track is VIDEO_CLIP; use run_shot().")

    def postprocess(self, tensor: Any) -> dict[str, np.ndarray]:
        raise NotImplementedError("head_track is VIDEO_CLIP; use run_shot().")

    # --- shot ---
    def run_shot(
        self, reader: Any, frame_range: tuple[int, int]
    ) -> dict[int, dict[str, np.ndarray]]:
        self._workdir = make_work_dir("laov_head_")
        try:
            images, grays = self._export_frames(reader, frame_range)
            self._fit = self._run_fit(images)
            return self._draw(grays)
        except BaseException:
            # The folder holds plate frames: gone on any failure.
            self._drop_workdir()
            raise

    def _export_frames(
        self, reader: Any, frame_range: tuple[int, int]
    ) -> tuple[list[Path], list[np.ndarray]]:
        import cv2

        assert self._workdir is not None
        folder = self._workdir / "frames"
        folder.mkdir()
        limit = int(self.params["work_long_edge"] or 0)
        self._frames = list(range(frame_range[0], frame_range[1] + 1))
        images: list[Path] = []
        grays: list[np.ndarray] = []
        for f in self._frames:
            cancel.stop_point()
            px = np.asarray(reader.read_frame(f)[0], np.float32)[..., :3]
            h, w = px.shape[:2]
            self._size = (w, h)
            if limit > 0 and max(h, w) > limit:
                s = limit / max(h, w)
                small = cv2.resize(px, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                px = np.asarray(small, np.float32)
            img = (np.clip(px, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            path = folder / f"{f:07d}.png"
            ok, data = cv2.imencode(
                ".png", np.ascontiguousarray(img[..., ::-1]), [cv2.IMWRITE_PNG_COMPRESSION, 1]
            )
            if not ok:
                raise RuntimeError(f"could not encode frame {f}")
            path.write_bytes(data.tobytes())
            images.append(path)
            grays.append(cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY))
        return images, grays

    def _run_fit(self, images: list[Path]) -> dict[str, np.ndarray]:
        python = gnm_bridge.find_python(self.params)
        wanted = gnm_bridge.landmark_choice(self.params)
        tries = [wanted] if wanted == "small" else [wanted, "small"]
        for i, choice in enumerate(tries):
            try:
                fit = self._fit_with(python, choice, images)
            except gnm_bridge.NoFaceError:
                raise
            except RuntimeError as e:
                if i == len(tries) - 1:
                    raise
                _log.warning("Head track: the large landmark model failed (%s); using small.", e)
                self._fallback = {
                    "wanted": wanted,
                    "used": tries[i + 1],
                    "reason": _short_reason(e),
                }
                continue
            self._used = choice
            return fit
        raise AssertionError("unreachable")

    def _fit_with(self, python: str, choice: str, images: list[Path]) -> dict[str, np.ndarray]:
        assert self._workdir is not None
        out = self._workdir / f"fit_{choice}"
        out.mkdir()
        job = gnm_bridge.write_job(
            out / "job.json",
            {
                "images": [str(p) for p in images],
                "out": str(out),
                "models": gnm_bridge.model_paths({**self.params, "landmark_model": choice}),
            },
        )
        _log.info("Head track: %d frames, %s landmark model, CPU", len(images), choice)
        self._worker.run(python, "fit", job, float(self.params["timeout_s"] or 0))
        with np.load(out / "fit.npz") as z:
            return {k: z[k] for k in z.files}

    # --- passes ---
    def _draw(self, grays: list[np.ndarray]) -> dict[int, dict[str, np.ndarray]]:
        fit = self._fit
        quads = fit["quads"]
        tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        uv4 = fit["quad_uvs"]
        tri_uv = np.concatenate([uv4[:, [0, 1, 2]], uv4[:, [0, 2, 3]]])
        w, h = self._size
        scale = np.array([w / float(fit["size"][0]), h / float(fit["size"][1])])
        n = len(self._frames)
        slide, motion = np.full(max(n - 1, 0), np.nan), np.full(max(n - 1, 0), np.nan)
        out: dict[int, dict[str, np.ndarray]] = {}
        before: tuple[np.ndarray, np.ndarray] | None = None
        for i, frame in enumerate(self._frames):
            cancel.stop_point()
            v = fit["vertices"][i].astype(np.float64)
            pts = _project(v, fit["K"][i])
            chans, seen = _draw_head(v, pts * scale, tris, tri_uv, h, w)
            out[frame] = chans
            if before is not None:
                slide[i - 1], motion[i - 1] = flags.pair_motion(
                    grays[i - 1], grays[i], before[0], pts, before[1]
                )
            before = (pts, seen)
        self._state = _judge(fit, slide, motion)
        return out

    # --- files ---
    def emit_sidecars(self, shot: Any) -> dict[str, Path]:
        if not self._fit:
            return {}
        try:
            return self._write_geometry(shot)
        finally:
            self._drop_workdir()

    def _write_geometry(self, shot: Any) -> dict[str, Path]:
        folder = sub_dir(shot, HEAD_DIR)
        fit = self._fit
        cam = self._camera(shot)
        points = [(v.astype(np.float64) * _GL).astype(np.float32) for v in fit["vertices"]]
        uv, uv_idx = head_geo.shared_uvs(fit["quad_uvs"])
        paths: dict[str, Path] = {}
        nk = folder / file_name(shot, "head_camera", "nk")
        nk.write_text(head_geo.nuke_camera(cam), encoding="utf-8", newline="\n")
        paths["head_camera_nk"] = nk
        if self.params["export_obj"]:
            seq = head_geo.ObjSequence(fit["quads"], uv, uv_idx)
            obj_dir = folder / "obj"
            obj_dir.mkdir(exist_ok=True)
            for f, p in zip(self._frames, points, strict=True):
                seq.write(obj_dir / file_name(shot, "head", "obj", frame=f), p)
            paths["head_obj"] = obj_dir / file_name(shot, "head", "obj", frame=self._frames[0])
        if self.params["export_usd"]:
            usd = folder / file_name(shot, "head", "usdc")
            try:
                self._write_usd(usd, shot, cam, np.stack(points), uv, uv_idx)
                paths["head_usd"] = usd
            except RuntimeError as e:
                _log.warning("Head track: no USD (%s); the OBJ sequence is there.", e)
        info = folder / file_name(shot, "head", "json")
        info.write_text(json.dumps(self._details(cam), indent=1), encoding="utf-8")
        paths["head_json"] = info
        return paths

    def _camera(self, shot: Any) -> head_geo.PlateCamera:
        """The fitted lens on the full plate, de-squeezed: undo the fit's
        downscale, the proxy and the crop."""
        k, (fw, fh) = self._fit["K"][0], self._fit["size"]
        crop = getattr(shot, "crop", None)
        full_w, full_h = shot.resolution
        x0, y0, cw, ch = crop if crop is not None else (0, 0, full_w, full_h)
        # Passes that need square pixels got a de-squeezed plate: only then
        # does the picture's shape differ from the crop's.
        w, h = self._size
        squeeze = (w / h) / (cw / ch)
        aspect = float(getattr(shot, "pixel_aspect", 1.0) or 1.0)
        aspect = aspect if abs(squeeze - 1.0) > 0.02 else 1.0
        sx, sy = cw * aspect / float(fw), ch / float(fh)
        return head_geo.plate_camera(
            fx=k[0, 0] * sx,
            fy=k[1, 1] * sy,
            centre=(k[0, 2] * sx + x0 * aspect, k[1, 2] * sy + y0),
            size=(full_w * aspect, full_h),
        )

    def _write_usd(
        self,
        path: Path,
        shot: Any,
        cam: head_geo.PlateCamera,
        points: np.ndarray,
        uv: np.ndarray,
        uv_idx: np.ndarray,
    ) -> None:
        work = self._workdir or make_work_dir("laov_head_")
        self._workdir = work
        np.savez(work / "mesh.npz", points=points, quads=self._fit["quads"], uv=uv, uv_idx=uv_idx)
        job = gnm_bridge.write_job(
            work / "usd.json",
            {
                "mesh": str(work / "mesh.npz"),
                "out": str(path),
                "frames": self._frames,
                "fps": USD_FPS,
                "camera": {
                    "focal_mm": cam.focal_mm,
                    "haperture_mm": cam.haperture_mm,
                    "vaperture_mm": cam.vaperture_mm,
                    "offset_x_mm": cam.offset_x_mm,
                    "offset_y_mm": cam.offset_y_mm,
                },
                "doc": f"LiveActionAOV head track of {shot.name}: camera space, metres.",
            },
        )
        self._worker.run(gnm_bridge.find_python(self.params), "usd", job, 600.0)

    def emit_artifacts(self) -> dict[str, dict[int, Any]]:
        if not self._frames:
            return {}
        info = {"used": self._used, "asked": gnm_bridge.landmark_choice(self.params)}
        return {"head_track_info": dict.fromkeys(self._frames, info)}

    # --- report ---
    def _details(self, cam: head_geo.PlateCamera) -> dict[str, Any]:
        s = self._state
        assert s is not None
        return {
            "format": "laov.head_track/1",
            "space": "camera space, metres, Y up, the camera looks down -Z",
            "landmark_model": self._used,
            "landmark_model_asked": gnm_bridge.landmark_choice(self.params),
            "fallback_reason": self._fallback["reason"] if self._fallback else "",
            "camera": {
                "focal_mm": round(cam.focal_mm, 6),
                "haperture_mm": round(cam.haperture_mm, 6),
                "vaperture_mm": round(cam.vaperture_mm, 6),
                "win_translate": [round(v + 0.0, 6) for v in cam.win_translate],
            },
            "frames": {
                str(f): {
                    "confidence": round(float(s.confidence[i]), 3),
                    "slide_px": _num(s.slide[i]),
                    "motion_px": _num(s.motion[i]),
                    "check": s.reason[i],
                }
                for i, f in enumerate(self._frames)
            },
        }

    def report_fields(self) -> dict[str, Any]:
        s = self._state
        out: dict[str, Any] = {"engine": f"GNM v4 ({self._used} landmarks), CPU"}
        if self._fallback is not None:
            out["fallbacks"] = [self._fallback]
        if s is None:
            return out
        n = len(self._frames)
        spans = flags.spans(self._frames, s.reason)
        lost = int((~s.seen).sum())
        flagged = sum(1 for r in s.reason if r)
        held = [x for x in self._labels if is_person_label(x)]
        out["metrics"] = {
            "head.confidence_median": round(float(np.median(s.confidence)), 3),
            "head.slide_px_median": _num(np.nanmedian(s.slide)) if _any(s.slide) else 0.0,
            "head.frames_lost": lost,
            "head.frames_to_check": flagged,
        }
        out["verdict"] = "GOOD" if flagged <= 0.05 * n else "WEAK" if lost <= 0.5 * n else "FAILED"
        if flagged:
            out["verdict_reason"] = f"{flagged} of {n} frames to check by eye"
        if not held:
            out["warnings"] = [
                "no person matte in this run: head.alpha is the whole head shape, "
                "hair and anything in front of the face included"
            ]
        out["needs_human"] = [
            {"source": "", "kind": f"head_{why}", "reason": flags.REASONS[why], "frames": [a, b]}
            for why, a, b in spans
        ]
        out["section"] = "head_track"
        out["summary"] = {
            "landmark_model": self._used,
            "verdict": out["verdict"],
            "frames": [self._frames[0], self._frames[-1]],
            **{why: [[a, b] for w_, a, b in spans if w_ == why] for why in flags.REASONS},
            "person_matte": held,
        }
        return out

    # --- cleanup ---
    def _drop_workdir(self) -> None:
        work, self._workdir = self._workdir, None
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)

    def unload(self) -> None:
        self._worker.stop()
        self._drop_workdir()
        self._fit = {}


def _any(a: np.ndarray) -> bool:
    return bool(np.isfinite(a).any())


def _short_reason(e: BaseException) -> str:
    """The line that says what went wrong, not the whole traceback."""
    lines = [x.strip() for x in str(e).splitlines() if x.strip()]
    said = [x for x in lines if "Error" in x or "error" in x.split(":")[0]]
    return (said or lines or [type(e).__name__])[-1][:300]


def _num(v: Any) -> float | None:
    return round(float(v), 3) if np.isfinite(v) else None


def _project(v: np.ndarray, k: np.ndarray) -> np.ndarray:
    z = np.maximum(v[:, 2:3], 1e-6)
    return v[:, :2] / z * k[[0, 1], [0, 1]] + k[:2, 2]


def _draw_head(
    v: np.ndarray, pts: np.ndarray, tris: np.ndarray, tri_uv: np.ndarray, h: int, w: int
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The head's channels at (h, w) and which vertices the camera sees well
    (in front, away from the outline). `v`: OpenCV camera space."""
    import cv2

    z = v[:, 2]
    hits = raster.rasterise(pts, z, tris, h, w)
    normals = raster.vertex_normals(v * _GL, tris)
    corner = tris[hits.tri]
    nrm = np.einsum("nc,nca->na", hits.bary, normals[corner])
    # Seen from the back (inside of the neck opening): turned to the camera.
    face = np.cross((v[tris[:, 1]] - v[tris[:, 0]]) * _GL, (v[tris[:, 2]] - v[tris[:, 0]]) * _GL)[
        hits.tri
    ]
    ray = np.einsum("nc,nca->na", hits.bary, (v * _GL)[corner])
    nrm = np.where((face * ray).sum(1, keepdims=True) > 0, -nrm, nrm)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    tex = np.einsum("nc,nca->na", hits.bary, tri_uv[hits.tri])

    def plane(values: np.ndarray) -> np.ndarray:
        a = np.zeros(h * w, np.float32)
        a[hits.pixel] = values
        return a.reshape(h, w)

    chans = {
        CH_HEAD_ALPHA: raster.coverage(pts, z, tris, hits, h, w),
        CH_HEAD_Z: plane(hits.depth),
        CH_HEAD_N_X: plane(nrm[:, 0]),
        CH_HEAD_N_Y: plane(nrm[:, 1]),
        CH_HEAD_N_Z: plane(nrm[:, 2]),
        CH_HEAD_UV_X: plane(tex[:, 0]),
        CH_HEAD_UV_Y: plane(tex[:, 1]),
    }
    inner = cv2.erode((chans[CH_HEAD_ALPHA] > 0.99).astype(np.uint8), np.ones((15, 15), np.uint8))
    x, y = np.floor(pts[:, 0]).astype(int), np.floor(pts[:, 1]).astype(int)
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    seen = ok & (inner[y, x] > 0) & (np.abs(chans[CH_HEAD_Z][y, x] - z) < 0.004)
    return chans, seen


def _judge(fit: dict[str, np.ndarray], slide: np.ndarray, motion: np.ndarray) -> flags.FrameState:
    seen, conf = flags.confidence(fit["weights"])
    both = seen[:-1] & seen[1:]
    state = flags.FrameState(
        seen=seen,
        confidence=conf,
        face_px=flags.face_size(fit["fitted"]),
        slide=flags.per_frame(slide, both, worst=False),
        motion=flags.per_frame(motion, np.ones(len(motion), bool), worst=True),
    )
    state.reason = flags.judge(state)
    return state


__all__ = ["HeadTrackPass"]
