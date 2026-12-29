"""Opt-in camera options: moving-object masks, focal prior from lens
metadata, GPU release / split step before COLMAP.

Each option is off by default and, off, leaves the camera exactly as before.
COLMAP itself is faked (as in test_pycolmap_camera.py)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from live_action_aov.core import vram
from live_action_aov.core.job import Shot
from live_action_aov.passes.camera import pycolmap_track as mod
from live_action_aov.passes.camera.lens_prior import (
    focal_range_mm,
    lens_focal_from_attrs,
    lens_prior,
    sensor_width_mm,
)
from live_action_aov.passes.camera.moving_objects import is_moving, measure_object_motion
from live_action_aov.passes.camera.pycolmap_track import (
    PyColmapCameraPass,
    colmap_camera_params,
)

from .test_pycolmap_camera import _FRAMES, _Reader, _Rec, _verdict

# An ALEXA 65 plate as a Nuke conversion writes it: open gate 6560 px scaled
# to the EXR, 50 mm lens. Source height chosen for the tests' 192 x 108 plate.
_ARRI = {
    "nuke/arri/camera/CameraModel": "ALEXA65",
    "nuke/arri/camera/FocalLength": 50.0,
    "nuke/input/width": 6560,
    "nuke/input/height": 3690,
}
_SENSOR = 6560 * 8.25 / 1000.0  # 54.12 mm


@pytest.fixture(autouse=True)
def _no_moge(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(self: Any, img: np.ndarray) -> tuple[np.ndarray, float]:
        raise RuntimeError("MoGe-3 not used in these tests")

    monkeypatch.setattr(PyColmapCameraPass, "_anchor_depth", unavailable)


def _shot(tmp_path: Path, name: str = "S") -> Shot:
    return Shot(
        name=name,
        folder=tmp_path / "plate",
        output_dir=tmp_path / name,
        sequence_pattern=f"{name}.####.exr",
        frame_range=(1001, 1004),
        resolution=(192, 108),
    )


class _MetaReader(_Reader):
    def __init__(self, n: int, attrs: dict[str, Any]) -> None:
        super().__init__(n, static=True)
        self.attrs = attrs

    def read_frame(self, f: int):
        img, _ = super().read_frame(f)
        return img, dict(self.attrs)


# ---------------------------------------------------------------------------
# Lens prior helpers
# ---------------------------------------------------------------------------


def test_arri_sensor_from_camera_model_and_source_width():
    w, src = sensor_width_mm(_ARRI, (192, 108))
    assert w == pytest.approx(_SENSOR) and "ALEXA65" in src
    prior, why = lens_prior(_ARRI, (192, 108))
    assert prior is not None and why == ""
    assert prior.focal_mm == 50.0
    assert prior.focal_px(192) == pytest.approx(50.0 / _SENSOR * 192)
    # A crop (aspect differs from the source) is not the whole sensor: no guess.
    assert sensor_width_mm(_ARRI, (192, 192))[0] is None


def test_openexr_camera_attributes_and_artist_film_back():
    std = {
        "nominalFocalLength": 35.0,
        "sensorPhotositePitch": 5.0,  # um
        "sensorAcquisitionRectangle": (0, 0, 3999, 2249),
    }
    assert lens_focal_from_attrs(std) == 35.0
    assert sensor_width_mm(std, (4000, 2250))[0] == pytest.approx(20.0)
    assert sensor_width_mm({"sensorOverallDimensions": (36.0, 24.0)}, (10, 10))[0] == 36.0
    # Focal but no sensor size: only a film back the artist typed makes a prior.
    focal_only = {"nuke/arri/camera/FocalLength": 135.0}
    assert lens_prior(focal_only, (100, 50))[0] is None
    assert "haperture_mm" in lens_prior(focal_only, (100, 50))[1]
    prior, _ = lens_prior(focal_only, (100, 50), user_haperture_mm=24.0)
    assert prior is not None and prior.sensor_width_mm == 24.0
    assert lens_prior({}, (100, 50))[0] is None


def test_focal_clamp_and_colmap_camera_strings():
    lo, hi = focal_range_mm(100.0, 0.25)
    assert lo == pytest.approx(80.0) and hi == pytest.approx(125.0)
    assert colmap_camera_params("SIMPLE_PINHOLE", 500.0, 200, 100) == "500.0,100.0,50.0"
    assert colmap_camera_params("PINHOLE", 500.0, 200, 100) == "500.0,500.0,100.0,50.0"
    assert colmap_camera_params("SIMPLE_RADIAL", 500.0, 200, 100) == "500.0,100.0,50.0,0"


# ---------------------------------------------------------------------------
# Off = unchanged
# ---------------------------------------------------------------------------


def _fake_solve(calls: list[tuple[Any, ...]], locked_focal: float | None = None):
    def fake(self, workdir, image_dir, mask_dir, frame_list, *extra):
        calls.append(extra)
        n = len(calls)
        self._sparse_dir = workdir / f"sparse{n}" / "0"
        self._sparse_dir.mkdir(parents=True)
        (self._sparse_dir / "cameras.bin").write_bytes(b"x")
        rec = _Rec([nm for _, nm in frame_list[:3]], cam_w=192, cam_h=108)
        if extra and extra[0] and extra[0].get("focal_fixed") and locked_focal is not None:
            rec.cameras[1].params[0] = locked_focal
        return rec

    return fake


def test_options_off_leave_the_camera_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Lens metadata in the header but the options off: the same camera JSON
    and .nk as a plate without metadata, COLMAP called exactly as before."""
    pytest.importorskip("pycolmap")
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(PyColmapCameraPass, "_solve_colmap", _fake_solve(calls))
    out = {}
    for name, reader, params in (
        ("plain", _Reader(4, static=True), {}),
        (
            "meta",
            _MetaReader(4, _ARRI),
            {
                "focal_from_metadata": False,
                "mask_moving_objects": False,
                "release_gpu_before_sfm": False,
                "split_step": "off",
                "masks_dir": None,
            },
        ),
    ):
        p = PyColmapCameraPass(params)
        p.run_shot(reader, (1001, 1004))
        paths = p.emit_sidecars(_shot(tmp_path, "S"))
        out[name] = (
            paths["camera"].read_text(encoding="utf-8"),
            paths["camera_nk"].read_text(encoding="utf-8"),
            p.report_fields()["summary"],
        )
        (tmp_path / "S").rename(tmp_path / f"S_{name}")
    assert calls == [(), ()]  # no extra COLMAP params
    assert out["plain"] == out["meta"]
    assert "lens_focal_mm" not in out["meta"][2]


# ---------------------------------------------------------------------------
# Focal prior from metadata
# ---------------------------------------------------------------------------


def test_lens_prior_seeds_colmap_and_keeps_an_agreeing_focal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    pytest.importorskip("pycolmap")
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(PyColmapCameraPass, "_solve_colmap", _fake_solve(calls))
    # _Rec solves 980 px at 192 wide; a lens that agrees with it:
    mm = 980.0 / 192.0 * _SENSOR
    p = PyColmapCameraPass({"focal_from_metadata": True})
    with caplog.at_level(logging.INFO):
        p.run_shot(_MetaReader(4, {**_ARRI, "nuke/arri/camera/FocalLength": mm}), (1001, 1004))
    assert len(calls) == 1 and calls[0][0]["focal_fixed"] is False
    assert calls[0][0]["focal_prior_px"] == pytest.approx(980.0)
    assert f"focal prior from metadata: {mm:.1f} mm (clamp" in caplog.text
    assert "agrees with the lens" in caplog.text
    assert p.params["haperture_mm"] == pytest.approx(_SENSOR)  # the real film back
    assert p._solve is not None
    assert p._solve.intrinsics.focal_mm_hint == pytest.approx(mm, rel=1e-6)
    assert p.report_fields()["summary"]["lens_focal_mm"] == pytest.approx(mm)


def test_focal_far_from_the_lens_is_solved_again_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """The free solve lands far from the lens and the referee fails it; the
    lens-locked solve checks better and is the camera, with a warning."""
    pytest.importorskip("pycolmap")
    calls: list[tuple[Any, ...]] = []
    prior_px = 50.0 / _SENSOR * 192
    monkeypatch.setattr(
        PyColmapCameraPass, "_solve_colmap", _fake_solve(calls, locked_focal=prior_px)
    )
    verdicts = iter([_verdict("FAILED", 12.0), _verdict("GOOD", 0.3)])
    monkeypatch.setattr(PyColmapCameraPass, "_referee_sfm", lambda self, *a: next(verdicts))
    p = PyColmapCameraPass({"focal_from_metadata": True})
    with caplog.at_level(logging.INFO):
        p.run_shot(_MetaReader(4, _ARRI), (1001, 1004))
    assert [c[0]["focal_fixed"] for c in calls] == [False, True]
    assert calls[1][0]["focal_prior_px"] == pytest.approx(prior_px)
    assert "vs nominal 50.0 mm" in caplog.text and "locked to the lens" in caplog.text
    s = p._solve
    assert s is not None and s.quality.verdict == "GOOD"
    assert s.intrinsics.focal_mm_hint == pytest.approx(50.0, rel=1e-6)
    assert s.quality.warnings[0].startswith("GOOD")
    assert s.quality.warnings[1].startswith("Focal locked to the lens metadata (50 mm)")
    assert p._sparse_dir is not None and p._sparse_dir.parent.name == "sparse2"


def test_locked_solve_not_better_keeps_the_free_one_flagged(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("pycolmap")
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(PyColmapCameraPass, "_solve_colmap", _fake_solve(calls, locked_focal=50))
    verdicts = iter([_verdict("WEAK", 1.0), _verdict("FAILED", 9.0)])
    monkeypatch.setattr(PyColmapCameraPass, "_referee_sfm", lambda self, *a: next(verdicts))
    p = PyColmapCameraPass({"focal_from_metadata": True})
    p.run_shot(_MetaReader(4, _ARRI), (1001, 1004))
    s = p._solve
    assert s is not None and s.quality.verdict == "WEAK" and len(calls) == 2
    assert s.quality.warnings[1].startswith("Check the focal: the free solve's focal was")
    assert p._sparse_dir is not None and p._sparse_dir.parent.name == "sparse1"


def test_a_short_free_solve_is_not_solved_again(monkeypatch: pytest.MonkeyPatch):
    """Too few frames for a camera: no locked re-solve (the fallbacks come next)."""
    pytest.importorskip("pycolmap")
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(PyColmapCameraPass, "_solve_colmap", _fake_solve(calls, locked_focal=50))
    p = PyColmapCameraPass(
        {"focal_from_metadata": True, "min_registered_fraction": 0.9, "nodal_fallback": False}
    )
    with pytest.raises(RuntimeError, match="3/4 frames could be solved"):
        p.run_shot(_MetaReader(4, _ARRI), (1001, 1004))
    assert len(calls) == 1


def test_no_metadata_with_the_option_on_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    pytest.importorskip("pycolmap")
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(PyColmapCameraPass, "_solve_colmap", _fake_solve(calls))
    p = PyColmapCameraPass({"focal_from_metadata": True})
    with caplog.at_level(logging.INFO):
        p.run_shot(_Reader(4, static=True), (1001, 1004))
    assert calls == [()] and p.params["haperture_mm"] == 24.892
    assert "no focal prior (no lens focal length" in caplog.text


# ---------------------------------------------------------------------------
# Moving-object masks
# ---------------------------------------------------------------------------


def _write_moving_scene(d: Path, n: int = 8) -> dict[int, dict[str, Any]]:
    """A panning textured background (2 px / frame), a patch that moves with
    it (static object) and a square that moves on its own (3 px / frame)."""
    import cv2

    h, w, size = 180, 320, 40
    rng = np.random.default_rng(1)

    def texture(hh: int, ww: int) -> np.ndarray:
        t = cv2.GaussianBlur(rng.random((hh, ww)).astype(np.float32), (0, 0), 3.0)
        return ((t - t.min()) / np.ptp(t) * 255).astype(np.uint8)

    world, obj_tex = texture(h + 40, w + 40 * n), texture(size, size)
    still, mover = np.zeros((n, h, w), np.uint8), np.zeros((n, h, w), np.uint8)
    for k in range(n):
        img = world[10 : 10 + h, 2 * k : 2 * k + w].copy()
        sx = 200 - 2 * k  # a world-fixed patch: drifts with the pan
        still[k, 36 : 36 + size, sx : sx + size] = 1
        mx = 40 + 3 * k  # moves against the pan
        img[90 : 90 + size, mx : mx + size] = obj_tex
        mover[k, 90 : 90 + size, mx : mx + size] = 1
        cv2.imwrite(str(d / f"frame_{1001 + k:06d}.png"), img)
    frames = list(range(1001, 1001 + n))
    return {
        3: {"label": "building", "frames": frames, "stack": still},
        5: {"label": "vehicle", "frames": frames, "stack": mover},
    }


def test_object_motion_against_the_camera(tmp_path: Path):
    tracks = _write_moving_scene(tmp_path)
    frame_list = [(1001 + k, f"frame_{1001 + k:06d}.png") for k in range(8)]
    m = measure_object_motion(tmp_path, frame_list, tracks)
    assert m[5].pairs > 0 and is_moving(m[5]) is True
    assert m[3].pairs > 0 and is_moving(m[3]) is False
    assert max(m[5].residuals) > 5 * max(m[3].residuals)


def test_parallax_is_not_motion(tmp_path: Path):
    """A dolly: the far set slides 2 px / frame, a near band 5 px. A static
    object on the near band moves with it (parallax); a person moves across
    the camera's direction of travel. Only the person moves."""
    import cv2

    n, h, w, size = 8, 180, 320, 40
    rng = np.random.default_rng(2)

    def texture(hh: int, ww: int) -> np.ndarray:
        t = cv2.GaussianBlur(rng.random((hh, ww)).astype(np.float32), (0, 0), 3.0)
        return ((t - t.min()) / np.ptp(t) * 255).astype(np.uint8)

    far, near, person = texture(h, w + 20 * n), texture(80, w + 50 * n), texture(size, size)
    still, mover = np.zeros((n, h, w), np.uint8), np.zeros((n, h, w), np.uint8)
    for k in range(n):
        img = far[:, 2 * k : 2 * k + w].copy()
        img[100:180] = near[:, 5 * k : 5 * k + w]
        still[k, 120:160, 200:240] = 1  # a parked car on the near band
        y = 50 - 2 * k
        img[y : y + size, 60 : 60 + size] = person
        mover[k, y : y + size, 60 : 60 + size] = 1
        cv2.imwrite(str(tmp_path / f"frame_{1001 + k:06d}.png"), img)
    frames = list(range(1001, 1001 + n))
    tracks = {
        3: {"label": "vehicle", "frames": frames, "stack": still},
        5: {"label": "person", "frames": frames, "stack": mover},
    }
    m = measure_object_motion(tmp_path, [(f, f"frame_{f:06d}.png") for f in frames], tracks)
    assert is_moving(m[3]) is False and is_moving(m[5]) is True


def test_mask_moving_objects_keeps_static_ones_and_listed_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    import cv2

    (tmp_path / "images").mkdir()
    tracks = _write_moving_scene(tmp_path / "images")
    tiny = np.zeros((8, 180, 320), np.uint8)
    tiny[:, 5:7, 5:7] = 1  # too small to measure: masked like before
    tracks[9] = {"label": "bird", "frames": list(range(1001, 1009)), "stack": tiny}
    frame_list = [(1001 + k, f"frame_{1001 + k:06d}.png") for k in range(8)]

    def masked(**params: Any) -> tuple[list[str], np.ndarray]:
        p = PyColmapCameraPass(params)
        p.ingest_artifacts({"sam3_hard_masks": {1001: tracks}})
        p._workdir = tmp_path
        d = p._export_masks(frame_list, (320, 180))
        assert d is not None
        return p._masked_labels, cv2.imread(str(d / "frame_001001.png.png"), 0)

    with caplog.at_level(logging.INFO):
        labels, m = masked(mask_moving_objects=True)
    assert labels == ["bird", "vehicle"]
    assert m[56, 220] == 255 and m[110, 60] == 0  # building kept, vehicle masked
    assert "static, kept for the solve: building #3" in caplog.text
    labels, _ = masked(mask_moving_objects=True, mask_labels=["building"])
    assert labels == ["bird", "building", "vehicle"]
    # People are masked whether they move or not (default mask_always_labels).
    tracks[3]["label"] = "person"
    labels, _ = masked(mask_moving_objects=True)
    assert labels == ["bird", "person", "vehicle"]
    tracks[3]["label"] = "building"
    # Off: every object, as before.
    labels, m = masked()
    assert labels == ["bird", "building", "vehicle"] and m[56, 220] == 0
    # Scenery stays in the solve, unless it is asked for by name.
    tracks[3]["from_click"] = False
    assert masked()[0] == ["bird", "building", "vehicle"]
    labels, m = masked(keep_labels="auto")
    assert labels == ["bird", "vehicle"] and m[56, 220] == 255 and m[110, 60] == 0
    assert masked(keep_labels="auto", mask_labels=["building"])[0] == ["building"]


# ---------------------------------------------------------------------------
# GPU before COLMAP: release, split step
# ---------------------------------------------------------------------------


def test_release_gpu_never_starts_cuda(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    class _Cuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def is_initialized() -> bool:
            return False

        @staticmethod
        def empty_cache() -> None:  # pragma: no cover - must not be reached
            raise AssertionError("CUDA touched")

    class _Torch:
        cuda = _Cuda

    monkeypatch.setitem(__import__("sys").modules, "torch", _Torch)
    with caplog.at_level(logging.INFO):
        mod.release_gpu_for_cpu_step("COLMAP")
    assert "holds no GPU memory" in caplog.text


def test_release_gpu_frees_the_cache(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    state = {"reserved": 3 * 2**30}

    class _Cuda:
        is_available = staticmethod(lambda: True)
        is_initialized = staticmethod(lambda: True)
        memory_reserved = staticmethod(lambda: state["reserved"])
        memory_allocated = staticmethod(lambda: 0)
        mem_get_info = staticmethod(lambda: (30 * 2**30, 32 * 2**30))

        @staticmethod
        def empty_cache() -> None:
            state["reserved"] = 0

    class _Torch:
        cuda = _Cuda

    monkeypatch.setitem(__import__("sys").modules, "torch", _Torch)
    monkeypatch.setattr(vram, "card_memory", lambda index=None: (20 * 2**30, 32 * 2**30))
    with caplog.at_level(logging.INFO):
        mod.release_gpu_for_cpu_step("COLMAP")
    assert "torch cache 3.00 -> 0.00 GB" in caplog.text
    assert "card 12.0 / 32.0 GB used" in caplog.text  # other programs counted


def test_release_gpu_runs_before_colmap_only_when_asked(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("pycolmap")
    order: list[str] = []
    monkeypatch.setattr(mod, "release_gpu_for_cpu_step", lambda step: order.append("release"))

    def fake(self, workdir, image_dir, mask_dir, frame_list):
        order.append("colmap")
        return _Rec([nm for _, nm in frame_list[:3]], cam_w=192, cam_h=108)

    monkeypatch.setattr(PyColmapCameraPass, "_solve_colmap", fake)
    PyColmapCameraPass().run_shot(_Reader(4, static=True), (1001, 1004))
    assert order == ["colmap"]
    order.clear()
    PyColmapCameraPass({"release_gpu_before_sfm": True}).run_shot(
        _Reader(4, static=True), (1001, 1004)
    )
    assert order == ["release", "colmap"]


def test_split_step_saves_masks_then_a_camera_only_run_solves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest.importorskip("pycolmap")
    import cv2

    seen: list[Path | None] = []

    def fake(self, workdir, image_dir, mask_dir, frame_list):
        seen.append(mask_dir)
        return _Rec([nm for _, nm in frame_list[:3]], cam_w=192, cam_h=108)

    monkeypatch.setattr(PyColmapCameraPass, "_solve_colmap", fake)
    stack = np.zeros((4, 54, 96), np.uint8)
    stack[:, 10:30, 20:40] = 1
    first = PyColmapCameraPass({"split_step": "masks"})
    first.ingest_artifacts(
        {
            "sam3_hard_masks": {
                1001: {7: {"label": "person", "frames": [1001, 1002, 1003, 1004], "stack": stack}}
            }
        }
    )
    assert first.run_shot(_Reader(4, static=True), (1001, 1004)) == {}
    assert seen == [] and first._solve is None  # COLMAP not run in the GPU run
    paths = first.emit_sidecars(_shot(tmp_path, "S"))
    saved = paths["camera_sfm_masks"]
    assert saved == tmp_path / "S" / "camera" / "S_sfm_masks"
    assert sorted(x.name for x in saved.glob("*.png")) == [f"{n}.png" for _, n in _FRAMES]
    assert json.loads((saved / "masks.json").read_text())["masked_labels"] == ["person"]
    assert "split step" in first.report_fields()["extra"]["route_reason"]

    second = PyColmapCameraPass({"masks_dir": str(saved)})
    second.ingest_artifacts({})  # a camera-only run: no SAM in the job
    second.run_shot(_Reader(4, static=True), (1001, 1004))
    assert seen and seen[0] is not None
    m = cv2.imread(str(seen[0] / "frame_001001.png.png"), 0)
    assert m.shape == (108, 192) and m[40, 60] == 0 and m[100, 180] == 255
    assert second._solve is not None and second._solve.backend.masked_labels == ["person"]


def test_masks_dir_must_exist(tmp_path: Path):
    pytest.importorskip("pycolmap")
    with pytest.raises(RuntimeError, match="masks_dir"):
        PyColmapCameraPass({"masks_dir": str(tmp_path / "nope")}).run_shot(
            _Reader(4, static=True), (1001, 1004)
        )
