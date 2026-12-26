# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Runs Google's GNM head fit; started by `gnm_bridge`, in GNM's own
environment (Python 3.12, JAX + LiteRT), never in LiveActionAOV's.

    python -I gnm_worker.py fit <job.json>
    python -I gnm_worker.py usd <job.json>

`fit` reads numbered PNGs and writes `fit.npz` + `summary.json`: the head's
vertices per frame in camera space (metres, OpenCV axes), the lens, and the
landmark weights the pass turns into per-frame confidence. `usd` writes the
animated mesh and its camera as a binary USD.

Everything runs on the CPU and only from local files: a missing model is an
error here, never a download. The GNM calls are at the pinned commit of
`core.head_setup`; only public GNM classes are used.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

NO_FACE = 3  # exit code: the footage has no face the landmark model can find
NO_MEMORY = 4  # exit code: the machine ran out of memory (RAM), also after waiting
MEMORY_WAITS = (30, 90)  # seconds before each new try


def _say(msg: str) -> None:
    print(msg, flush=True)


def _need(path: str) -> Path:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"model file not found: {p}")
    return p


def _is_out_of_memory(e: BaseException) -> bool:
    return isinstance(e, MemoryError) or "RESOURCE_EXHAUSTED" in str(e)


def _patient(step: Any, name: str, waits: tuple[int, ...] = MEMORY_WAITS) -> Any:
    """Run a step; when the machine is out of memory, wait and try it again,
    so a passing shortage does not throw away the steps already done."""
    for wait in waits:
        try:
            return step()
        except Exception as e:
            if not _is_out_of_memory(e):
                raise
        gc.collect()
        _say(f"{name}: not enough memory, trying again in {wait} s")
        time.sleep(wait)
    return step()


def fit(job: dict[str, Any]) -> int:
    import numpy as np
    from gnm.prediction import gnm_loader
    from gnm.prediction.fitter import collection as collection_module
    from gnm.prediction.fitter import first_order_fitter, forward
    from gnm.prediction.fitter import parameters as parameters_module
    from gnm.prediction.fitter.losses import face_losses
    from gnm.prediction.fitter.processors import box as box_processor
    from gnm.prediction.fitter.processors import gmr as gmr_processor
    from gnm.prediction.fitter.processors import (
        image_io,
        intrinsics,
        landmark_weights,
        pnp_initializer,
    )
    from gnm.prediction.fitter.processors import landmarks as landmarks_processor
    from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
    from gnm.prediction.predictors import gmr, landmarks
    from gnm.prediction.predictors.detectors import sliding_window_detector
    from gnm.prediction.predictors.trackers import landmark_tracker
    from gnm.shape import gnm_jax, gnm_numpy
    from PIL import Image

    models = {k: _need(v) for k, v in job["models"].items()}
    _need(str(models["landmarks"] / "metadata.json"))
    _need(str(models["gmr"] / "metadata.json"))
    shape_file = _need(str(models["shape_root"] / "v4_0" / "gnm_head.npz"))
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    files = [Path(f) for f in job["images"]]
    images = [np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8) for f in files]
    h, w = images[0].shape[:2]
    _say(f"{len(images)} frames {w}x{h}")

    t = time.time()
    landmark_model = landmarks.LandmarkModel.from_custom_dir(
        models["landmarks"], signature="serving_default"
    )
    gmr_model = gmr.GMRModel.from_custom_dir(
        models["gmr"], signature="inference_with_camera_to_image"
    )
    # The file is there (checked above), so GNM's loader reads it from this
    # "cache" folder and never goes online.
    gnm_np = gnm_loader.load_gnm_from_remote(
        gnm_numpy.GNM,
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        cache_dir=str(shape_file.parent.parent),
    )
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
    timings["load_models"] = time.time() - t

    detector = sliding_window_detector.SlidingWindowDetector(model=landmark_model)
    tracker = landmark_tracker.LandmarkTracker(model=landmark_model, detector=detector)
    builder = collection_builder.CollectionBuilder.from_scenario(
        scenario.Scenario.SINGLE_PERSON_VIDEO,
        gnm_np=gnm_np,
        image_processor=image_io.ImageProcessor.from_images(images),
    )
    fitter = first_order_fitter.FirstOrderFitter(
        stages=presets.video_preset(),
        forward_fn=lambda p, c: forward.landmark_fitting_forward(
            gnm_jnp=gnm_jnp, parameters=p, collection=c
        ),
        losses=face_losses.build_face_loss(gnm_np=gnm_np),
    )
    stages: list[tuple[str, Any]] = [
        ("frames", builder.processors[0]),
        ("find and follow the face", box_processor.DetectorTrackerBoxProcessor(tracker=tracker)),
        (
            "landmarks",
            landmarks_processor.DenseLandmarksProcessor(model=landmark_model, refinement_steps=1),
        ),
        *[(f"setup {i}", p) for i, p in enumerate(builder.processors[1:])],
        ("out-of-frame weights", landmark_weights.OutOfFrameWeightsProcessor()),
        ("lens guess", intrinsics.IntrinsicsFromImageSizeProcessor()),
        ("first head", gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np)),
        ("first pose", pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np)),
        ("fit", fitter),
    ]
    # Each step's model goes as soon as the step is done: the fit needs none.
    del landmark_model, gmr_model, detector, tracker, fitter
    col, params = collection_module.Collection(), parameters_module.FittingParameters()
    while stages:
        name, stage = stages.pop(0)
        t = time.time()
        try:
            col, params = _patient(lambda s=stage, c=col, p=params: s.process(c, p), name)
        except Exception as e:
            if not _is_out_of_memory(e):
                raise
            print(f"not enough memory in step: {name}", file=sys.stderr, flush=True)
            return NO_MEMORY
        del stage
        gc.collect()
        timings[name] = time.time() - t
        _say(f"{name}: {timings[name]:.1f} s")
        if name == "landmarks" and not np.any(np.asarray(col.landmarks.weights) > 0):
            print("no face found in these frames", file=sys.stderr, flush=True)
            return NO_FACE

    res = forward.landmark_fitting_forward(gnm_jnp=gnm_jnp, parameters=params, collection=col)
    verts = np.asarray(res.vertices)[0, :, 0]  # (F, V, 3), world
    w2c, k = res.camera.get_opencv_matrices()
    w2c = np.asarray(w2c, np.float64).reshape(-1, 4, 4)
    k = np.asarray(k, np.float64).reshape(-1, 3, 3)
    n = len(images)
    w2c = np.repeat(w2c, n, 0) if len(w2c) == 1 else w2c
    k = np.repeat(k, n, 0) if len(k) == 1 else k
    cam = np.einsum("fvc,fdc->fvd", verts, w2c[:, :3, :3]) + w2c[:, None, :3, 3]
    np.savez(
        out / "fit.npz",
        vertices=cam.astype(np.float32),
        K=k,
        size=np.array([w, h]),
        quads=np.asarray(gnm_np.quads, np.int32),
        quad_uvs=np.asarray(gnm_np.quad_uvs_udim, np.float32),
        landmarks=np.asarray(col.landmarks.points)[0, :, 0].astype(np.float32),
        weights=np.asarray(col.landmarks.weights)[0, :, 0].astype(np.float32),
        fitted=np.asarray(res.landmarks_2d)[0, :, 0].astype(np.float32),
    )
    (out / "summary.json").write_text(
        json.dumps({"frames": n, "size": [w, h], "seconds": timings}, indent=2), encoding="utf-8"
    )
    return 0


def usd(job: dict[str, Any]) -> int:
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt

    with np.load(job["mesh"]) as z:
        points, quads, uv, uv_idx = z["points"], z["quads"], z["uv"], z["uv_idx"]
    frames = [int(f) for f in job["frames"]]
    cam = job["camera"]
    stage = Usd.Stage.CreateNew(str(job["out"]))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(frames[0])
    stage.SetEndTimeCode(frames[-1])
    stage.SetTimeCodesPerSecond(float(job["fps"]))
    stage.SetFramesPerSecond(float(job["fps"]))
    root = UsdGeom.Xform.Define(stage, "/LiveActionAOV")
    stage.SetDefaultPrim(root.GetPrim())
    stage.GetRootLayer().documentation = str(job.get("doc", ""))

    c = UsdGeom.Camera.Define(stage, "/LiveActionAOV/plate_camera")
    c.CreateFocalLengthAttr(float(cam["focal_mm"]))
    c.CreateHorizontalApertureAttr(float(cam["haperture_mm"]))
    c.CreateVerticalApertureAttr(float(cam["vaperture_mm"]))
    c.CreateHorizontalApertureOffsetAttr(float(cam["offset_x_mm"]))
    c.CreateVerticalApertureOffsetAttr(float(cam["offset_y_mm"]))
    c.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000.0))

    m = UsdGeom.Mesh.Define(stage, "/LiveActionAOV/head")
    m.CreateFaceVertexCountsAttr(Vt.IntArray([4] * len(quads)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.reshape(-1).astype(np.int32)))
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    pts, ext = m.CreatePointsAttr(), m.CreateExtentAttr()
    for f, p in zip(frames, points, strict=True):
        pts.Set(Vt.Vec3fArray.FromNumpy(p.astype(np.float32)), f)
        lo, hi = p.min(0).tolist(), p.max(0).tolist()
        ext.Set(Vt.Vec3fArray([Gf.Vec3f(*lo), Gf.Vec3f(*hi)]), f)
    st = UsdGeom.PrimvarsAPI(m).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    st.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
    st.SetIndices(Vt.IntArray.FromNumpy(uv_idx.reshape(-1).astype(np.int32)))
    stage.GetRootLayer().Save()
    return 0


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] not in ("fit", "usd"):
        print("usage: gnm_worker.py fit|usd <job.json>", file=sys.stderr)
        return 2
    job = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    return fit(job) if argv[0] == "fit" else usd(job)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
