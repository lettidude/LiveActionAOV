"""Unit + integration tests for `PyColmapCameraPass`.

Strategy: run pycolmap *never* in CI — it's expensive and needs real
image features. Instead:

* The pure helpers (`opencv_to_opengl_world_from_camera`,
  `rotation_matrix_to_euler_zxy_deg`, `build_solve_from_reconstruction`)
  are covered with explicit matrices and a hand-built fake
  `Reconstruction`. These are where the coordinate-system correctness
  lives — if they drift, downstream Nuke import breaks silently, which
  is the worst failure mode for VFX tooling. So we over-test them.
* The end-to-end `run_shot` -> `emit_sidecars` path is covered with the
  COLMAP solve monkeypatched to return a fake reconstruction.
* The export itself was validated once against real Nuke 16 (`nuke -t`:
  paste the .nk, project solved points with Nuke's own world_matrix)
  on ACTIONVFX PF0081: 1.01 px mean, identical to the solve.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from live_action_aov.core.job import Shot
from live_action_aov.io.camera_schema import CameraSolve
from live_action_aov.io.writers.nuke_script import render_nuke_camera_script
from live_action_aov.passes.camera import pnp
from live_action_aov.passes.camera import pycolmap_track as mod
from live_action_aov.passes.camera.pycolmap_track import (
    PyColmapCameraPass,
    build_solve_from_reconstruction,
    opencv_to_opengl_world_from_camera,
    rotation_matrix_to_euler_zxy_deg,
    world_point_to_gl,
)


@pytest.fixture(autouse=True)
def _no_depth_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests cover COLMAP and the nodal fallback: the depth-anchored
    PnP fallback (tests/test_passes/test_camera_pnp.py) behaves as it does
    without its models installed, instead of loading the real model."""

    def unavailable(self: Any, img: np.ndarray) -> tuple[np.ndarray, float]:
        raise RuntimeError("no depth model in these tests")

    monkeypatch.setattr(PyColmapCameraPass, "_anchor_depth", unavailable)


# ---------------------------------------------------------------------------
# Coordinate conversion helpers
# ---------------------------------------------------------------------------


def test_identity_cam_from_world_yields_upright_origin_camera():
    # COLMAP's world IS the first camera's OpenCV frame. Flipping both the
    # camera-local frame and the world makes that camera an identity
    # OpenGL camera: at the origin, Y up, looking down -Z (Nuke default).
    R_gl, t_gl = opencv_to_opengl_world_from_camera(np.eye(3), np.zeros(3))
    assert np.allclose(t_gl, [0.0, 0.0, 0.0])
    assert np.allclose(R_gl, np.eye(3))


def test_translated_camera_recovers_world_position():
    # In COLMAP, `cam_from_world.translation` is NOT the camera position;
    # it's the translation that takes world-origin into camera frame.
    # With identity rotation and t_cw = (0, 0, 5), the world origin lands
    # 5 units in front of the camera, i.e. the camera sits at (0, 0, -5).
    R_cw = np.eye(3)
    t_cw = np.array([0.0, 0.0, 5.0])
    _R_gl, t_gl = opencv_to_opengl_world_from_camera(R_cw, t_cw)
    # ...and (0, 0, 5) once the world is flipped Y-up / Z-back.
    assert np.allclose(t_gl, [0.0, 0.0, 5.0])


def test_rotated_camera_world_position_is_inverse_transform():
    # Camera rotated 90° about world Y in OpenCV, with cam_from_world
    # translation (0, 0, 1). world_from_cam.translation = -R_cw.T @ t_cw;
    # R_cw.T (which is Ry(-90°)) applied to (0, 0, 1) gives (-1, 0, 0);
    # negating yields (1, 0, 0); the world flip leaves X untouched.
    theta = math.pi / 2
    Ry = np.array(
        [
            [math.cos(theta), 0.0, math.sin(theta)],
            [0.0, 1.0, 0.0],
            [-math.sin(theta), 0.0, math.cos(theta)],
        ]
    )
    t_cw = np.array([0.0, 0.0, 1.0])
    _, t_gl = opencv_to_opengl_world_from_camera(Ry, t_cw)
    assert np.allclose(t_gl, [1.0, 0.0, 0.0], atol=1e-12)


# ---------------------------------------------------------------------------
# Euler decomposition
# ---------------------------------------------------------------------------


def _euler_zxy_to_matrix(alpha_deg: float, beta_deg: float, gamma_deg: float) -> np.ndarray:
    """Reference implementation: R = Ry(β) · Rx(α) · Rz(γ)."""
    a = math.radians(alpha_deg)
    b = math.radians(beta_deg)
    g = math.radians(gamma_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(g), -math.sin(g), 0], [math.sin(g), math.cos(g), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def test_euler_zxy_identity():
    alpha, beta, gamma = rotation_matrix_to_euler_zxy_deg(np.eye(3))
    assert abs(alpha) < 1e-9
    assert abs(beta) < 1e-9
    assert abs(gamma) < 1e-9


@pytest.mark.parametrize(
    "alpha,beta,gamma",
    [
        (0.0, 0.0, 0.0),
        (30.0, 0.0, 0.0),
        (0.0, 45.0, 0.0),
        (0.0, 0.0, 60.0),
        (10.0, 20.0, 30.0),
        (-15.0, 75.0, -40.0),
    ],
)
def test_euler_zxy_roundtrip(alpha, beta, gamma):
    R = _euler_zxy_to_matrix(alpha, beta, gamma)
    a_out, b_out, g_out = rotation_matrix_to_euler_zxy_deg(R)
    R_round = _euler_zxy_to_matrix(a_out, b_out, g_out)
    # Matrix round-trip is what matters (Euler angles can have multiple
    # equivalent representations, especially near gimbal lock).
    assert np.allclose(R, R_round, atol=1e-9)


def test_euler_zxy_gimbal_lock_pins_gamma_to_zero():
    # α = 90° makes R[1,2] = -1 → cos α = 0 (gimbal lock). Our
    # decomposition pins γ = 0 and pushes the combined roll into β.
    R = _euler_zxy_to_matrix(90.0, 30.0, 0.0)
    alpha, _beta, gamma = rotation_matrix_to_euler_zxy_deg(R)
    assert abs(alpha - 90.0) < 1e-6
    assert abs(gamma) < 1e-6


# ---------------------------------------------------------------------------
# Fake pycolmap objects (pycolmap 4.x shapes)
# ---------------------------------------------------------------------------


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


class _Rot:
    def __init__(self, R: np.ndarray) -> None:
        self._R = R

    def matrix(self) -> np.ndarray:
        return self._R


class _Pose:
    def __init__(self, R: np.ndarray, t: np.ndarray) -> None:
        self.rotation = _Rot(R)
        self.translation = t


class _P2D:
    def __init__(self, xy: np.ndarray, pid: int) -> None:
        self.xy = xy
        self.point3D_id = pid

    def has_point3D(self) -> bool:
        return True


class _Camera:
    model_name = "SIMPLE_PINHOLE"

    def __init__(self, f: float, w: int, h: int) -> None:
        self.params = [f, w / 2, h / 2]
        self.width, self.height = w, h


class _Track:
    def __init__(self, n: int) -> None:
        self.n = n

    def length(self) -> int:
        return self.n


class _Point3D:
    def __init__(self, xyz: np.ndarray) -> None:
        self.xyz = xyz
        self.color = (10, 20, 30)
        self.error = 0.25
        self.track = _Track(7)


class _Image:
    def __init__(self, name: str, R: np.ndarray, t: np.ndarray, cam: _Camera) -> None:
        self.name, self.camera_id = name, 1
        self._pose = _Pose(R, t)
        self._cam = cam
        self.points2D: list[_P2D] = []

    def has_pose(self) -> bool:
        return True

    def cam_from_world(self) -> _Pose:  # a METHOD in pycolmap 4.x
        return self._pose

    def project_point(self, xyz: np.ndarray) -> np.ndarray:
        c = self._pose.rotation.matrix() @ xyz + self._pose.translation
        f, cx, cy = self._cam.params
        return np.array([cx + f * c[0] / c[2], cy + f * c[1] / c[2]])


class _Rec:
    """Cameras dollying along +X (OpenCV world), panning a little, looking at a cloud."""

    def __init__(
        self, names: list[str], cam_w: int = 1024, cam_h: int = 540, noise_px: float = 0.5
    ) -> None:
        self.cameras = {1: _Camera(980.0, cam_w, cam_h)}
        rng = np.random.default_rng(0)
        self.points3D = {i + 1: _Point3D(rng.uniform([-2, -1, 4], [2, 1, 8])) for i in range(40)}
        self.images = {}
        for k, n in enumerate(names):
            R = _rot_y(2.0 * k)
            t = -R @ np.array([0.3 * k, 0.0, 0.0])
            im = _Image(n, R, t, self.cameras[1])
            for pid, pt in self.points3D.items():
                im.points2D.append(_P2D(im.project_point(pt.xyz) + np.array([noise_px, 0.0]), pid))
            self.images[k + 1] = im


_NAMES = ["frame_001001.png", "frame_001002.png", "frame_001003.png"]
_FRAMES = [(1001, _NAMES[0]), (1002, _NAMES[1]), (1003, _NAMES[2]), (1004, "frame_001004.png")]


def _verdict(verdict: str = "GOOD", heldout_px: float = 0.3) -> pnp.PnPVerdict:
    """What the KLT referee says about `_Rec` (solve res): stands in for it."""
    return pnp.PnPVerdict(
        verdict=verdict,
        heldout_px=heldout_px,
        reliable=[0, 1, 2],
        travel_m=0.6,
        depth_m=6.0,
        nodal=False,
    )


def _build(verdict: pnp.PnPVerdict | None = None, **kw: Any) -> CameraSolve:
    return build_solve_from_reconstruction(
        _Rec(_NAMES, **kw),
        frame_list=_FRAMES,
        plate_wh=(2048, 1080),
        params=dict(PyColmapCameraPass.DEFAULT_PARAMS),
        verdict=_verdict() if verdict is None else verdict,
    )


def test_build_solve_rescales_intrinsics_and_errors_to_plate_resolution():
    s = _build()
    # Solved at 1024 wide, plate is 2048: focal and principal point double.
    assert s.intrinsics.width_px == 2048 and s.intrinsics.height_px == 1080
    assert s.intrinsics.fx_px == pytest.approx(1960.0)
    assert s.intrinsics.cx_px == pytest.approx(1024.0)
    assert s.intrinsics.vaperture_mm_hint == pytest.approx(24.892 * 1080 / 2048)
    assert s.intrinsics.focal_mm_hint == pytest.approx(1960.0 * 24.892 / 2048)
    # 0.5 px residual at solve res = 1.0 px at plate res.
    assert s.quality.aggregate_reprojection_error_px == pytest.approx(1.0, abs=1e-6)
    assert all(
        v == pytest.approx(1.0, abs=1e-6)
        for v in s.quality.per_frame_reprojection_error_px.values()
    )


def test_build_solve_flags_unregistered_frames_and_counts():
    s = _build()
    assert [e.frame for e in s.extrinsics] == [1001, 1002, 1003]
    assert s.unregistered_frames == [1004]
    assert s.quality.registered_frame_count == 3 and s.quality.total_frame_count == 4
    assert any("3/4 frames registered" in w for w in s.quality.warnings)


def test_gl_export_projects_exactly_like_colmap():
    """The contract that matters for Nuke: projecting a GL-world point
    through the GL camera (looking down -Z, Y up) lands on the same pixel
    COLMAP observed. The same check passed inside Nuke 16 on a real solve."""
    rec = _Rec(_NAMES, noise_px=0.0)
    s = build_solve_from_reconstruction(
        rec, frame_list=_FRAMES[:3], plate_wh=(1024, 540), params={}, verdict=_verdict()
    )
    f, cx, cy = s.intrinsics.fx_px, s.intrinsics.cx_px, s.intrinsics.cy_px
    for e, im in zip(s.extrinsics, rec.images.values(), strict=True):
        R, t = np.array(e.rotation_matrix), np.array(e.translation)
        for p2d in im.points2D[:10]:
            X = np.array(world_point_to_gl(tuple(rec.points3D[p2d.point3D_id].xyz)))
            c = R.T @ (X - t)
            xy = np.array([cx + f * c[0] / -c[2], cy - f * c[1] / -c[2]])
            assert np.allclose(xy, p2d.xy, atol=1e-6)


def test_points_are_in_the_same_flipped_world():
    s = _build()
    assert len(s.points) == 40
    p0 = s.points[0]
    assert p0.color_rgb == (10, 20, 30) and p0.track_length == 7
    assert p0.reprojection_error_px == pytest.approx(0.5)  # 0.25 px at half res
    assert p0.xyz[2] < 0  # in front of the first camera = -Z in GL


def test_first_camera_is_upright_identity():
    s = _build()
    assert np.allclose(np.array(s.extrinsics[0].rotation_matrix), np.eye(3))
    assert np.allclose(s.extrinsics[0].rotation_euler_zxy_deg, (0.0, 0.0, 0.0))


# ---------------------------------------------------------------------------
# The SfM camera carries the referee's verdict, like the PnP camera
# ---------------------------------------------------------------------------


def test_an_sfm_solve_without_a_verdict_is_impossible():
    """COLMAP's own reprojection error says nothing about a drifted or split
    solve: the builder refuses to make a camera the referee has not judged."""
    kw: dict[str, Any] = dict(
        frame_list=_FRAMES, plate_wh=(2048, 1080), params=dict(PyColmapCameraPass.DEFAULT_PARAMS)
    )
    with pytest.raises(TypeError):
        build_solve_from_reconstruction(_Rec(_NAMES), **kw)
    with pytest.raises(TypeError, match="verdict"):
        build_solve_from_reconstruction(_Rec(_NAMES), verdict=None, **kw)


def test_sfm_verdict_leads_the_warnings_in_plate_pixels():
    s = _build(_verdict("GOOD", heldout_px=0.3))
    q = s.quality
    assert q.verdict == "GOOD" and q.nodal is False
    assert q.heldout_error_px == pytest.approx(0.6)  # solve 1024 wide -> plate 2048
    assert q.warnings[0].startswith("GOOD CANDIDATE - translated: held-out error 0.6 px")
    assert "3/4 reliable frames" in q.warnings[0] and " m " not in q.warnings[0]  # no scale in SfM
    assert "KLT referee" in q.warnings[0]
    failed = _build(_verdict("FAILED", heldout_px=12.0))
    assert failed.quality.verdict == "FAILED" and failed.quality.warnings[0].endswith("DO NOT USE")
    assert render_nuke_camera_script(failed).count("FAILED CANDIDATE") >= 1
    # Tracks lost: FAILED with nothing to measure, and no "inf" in the JSON.
    lost = _build(_verdict("FAILED", heldout_px=float("inf"))).quality
    assert lost.heldout_error_px is None and "not measurable" in lost.warnings[0]
    assert "Infinity" not in lost.model_dump_json()


# ---------------------------------------------------------------------------
# SAM 3 exclusion masks
# ---------------------------------------------------------------------------


def _pass_with_masks(tmp_path: Path, **params: Any) -> PyColmapCameraPass:
    p = PyColmapCameraPass(params)
    stack = np.zeros((2, 54, 102), np.uint8)
    stack[0, 20:30, 40:50] = 1  # frame 1001: a person in the middle
    car = np.zeros((1, 54, 102), np.uint8)
    car[0, 0:5, 0:5] = 1
    p.ingest_artifacts(
        {
            "sam3_hard_masks": {
                1001: {
                    7: {"label": "person", "frames": [1001, 1002], "stack": stack},
                    9: {"label": "car", "frames": [1002], "stack": car},
                }
            }
        }
    )
    p._workdir = tmp_path
    return p


def test_masks_exclude_dilated_objects_with_colmap_naming(tmp_path: Path):
    import cv2

    p = _pass_with_masks(tmp_path)
    d = p._export_masks(_FRAMES[:3], (204, 108))  # 2x the SAM resolution
    assert d is not None and p._masked_labels == ["car", "person"]
    m1 = cv2.imread(str(d / "frame_001001.png.png"), cv2.IMREAD_GRAYSCALE)
    assert m1.shape == (108, 204)
    assert m1[50, 90] == 0  # inside the (upscaled) person -> ignored
    assert m1[39, 79] == 0  # just outside it: dilation (1% of 204 = 2 px)
    assert m1[5, 200] == 255  # background kept
    m2 = cv2.imread(str(d / "frame_001002.png.png"), cv2.IMREAD_GRAYSCALE)
    assert m2[2, 2] == 0  # the car, only present on 1002
    m3 = cv2.imread(str(d / "frame_001003.png.png"), cv2.IMREAD_GRAYSCALE)
    assert (m3 == 255).all()  # no object tracked on 1003


def test_mask_labels_filter_and_switch(tmp_path: Path):
    p = _pass_with_masks(tmp_path, mask_labels=["Car"])
    p._export_masks(_FRAMES[:3], (102, 54))
    assert p._masked_labels == ["car"]
    off = _pass_with_masks(tmp_path, mask_objects=False)
    assert off._export_masks(_FRAMES[:3], (102, 54)) is None


def test_no_sam3_in_job_means_no_masks(tmp_path: Path):
    p = PyColmapCameraPass()
    p.ingest_artifacts({})
    p._workdir = tmp_path
    assert p._export_masks(_FRAMES[:3], (102, 54)) is None and p._masked_labels == []


# ---------------------------------------------------------------------------
# run_shot -> emit_sidecars wiring
# ---------------------------------------------------------------------------


class _Reader:
    def __init__(self, n: int, h: int = 108, w: int = 192, static: bool = False) -> None:
        self.n, self.h, self.w, self.static = n, h, w, static

    def read_frame(self, f: int):
        # `static`: the same trackable texture every frame (a locked-off plate).
        rng = np.random.default_rng(0 if self.static else f)
        img = rng.random((self.h, self.w, 3), dtype=np.float32)
        if self.static:
            import cv2

            img = cv2.GaussianBlur(img, (0, 0), 1.5)
            img = (img - img.min()) / (img.max() - img.min())
        return img, {}


def test_run_shot_then_emit_sidecars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("pycolmap")
    seen: dict[str, Any] = {}

    def fake_solve(self, workdir, image_dir, mask_dir, frame_list):
        seen["pngs"] = sorted(x.name for x in image_dir.glob("*.png"))
        seen["mask_dir"] = mask_dir
        self._sparse_dir = workdir / "sparse" / "0"
        self._sparse_dir.mkdir(parents=True)
        (self._sparse_dir / "cameras.bin").write_bytes(b"x")
        return _Rec([n for _, n in frame_list[:3]], cam_w=192, cam_h=108)

    monkeypatch.setattr(PyColmapCameraPass, "_solve_colmap", fake_solve)
    p = PyColmapCameraPass()
    assert p.run_shot(_Reader(4, static=True), (1001, 1004)) == {}
    assert seen["pngs"] == [n for _, n in _FRAMES] and seen["mask_dir"] is None
    shot = Shot(
        name="PF0081-03",
        folder=tmp_path / "plate",
        output_dir=tmp_path / "out",
        sequence_pattern="PF0081-03.####.exr",
        frame_range=(1001, 1004),
        resolution=(192, 108),
    )
    workdir = p._workdir
    paths = p.emit_sidecars(shot)
    cam_dir = tmp_path / "out" / "camera"
    assert paths["camera"] == cam_dir / "PF0081-03.camera.json"
    assert paths["camera_nk"].read_text(encoding="utf-8").count("Camera2 {") == 1
    assert "element vertex 40" in paths["camera_points"].read_text(encoding="ascii")
    # OBJ point cloud for Nuke's ReadGeo2: 40 vertices, every one in a `p` element.
    obj = paths["camera_points_obj"].read_text(encoding="ascii").splitlines()
    assert sum(ln.startswith("v ") for ln in obj) == 40
    idx = [int(t) for ln in obj if ln.startswith("p ") for t in ln.split()[1:]]
    assert sorted(idx) == list(range(1, 41))
    assert (paths["camera_colmap"] / "cameras.bin").exists()
    solve = CameraSolve.model_validate_json(paths["camera"].read_text(encoding="utf-8"))
    assert solve.shot.name == "PF0081-03" and solve.unregistered_frames == [1004]
    assert workdir is not None and not workdir.exists()  # temp cleaned (keep_workdir False)
    # The referee judged COLMAP's camera on the plate's own KLT tracks: the
    # verdict, with a measured held-out error, is in the JSON and leads the
    # Nuke label - whatever it says (this fake dolly-and-pan is an arc that a
    # locked-off plate ~8.6 units away explains nearly exactly).
    q = solve.quality
    assert q.verdict in {"GOOD", "WEAK", "FAILED"}
    assert q.heldout_error_px is not None and math.isfinite(q.heldout_error_px)
    assert q.warnings[0].startswith(f"{q.verdict} CANDIDATE")
    assert f"{q.verdict} CANDIDATE" in paths["camera_nk"].read_text(encoding="utf-8")
    # The referee frame by frame, every frame of the shot: 1004 has no pose.
    assert sorted(q.frames) == [1001, 1002, 1003, 1004]
    assert not q.frames[1004].ok
    assert any(fr.heldout_median_px is not None for fr in q.frames.values())
    # The COLMAP model's pixels vs the passes': a scale sidecar next to it.
    from live_action_aov.io.image_scale import read_scale_sidecar, scale_to_passes

    doc = read_scale_sidecar(paths["camera_colmap"])
    assert doc is not None and doc["what"] == "colmap_model"
    assert doc["image_size"] == [192, 108] and doc["passes_size"] == [192, 108]
    assert scale_to_passes(paths["camera_colmap"]) == (1.0, 1.0)


def test_colmap_model_solved_smaller_than_the_plate_says_its_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Solve frames capped by `max_image_size`: the model is in half-size
    pixels, and the sidecar says x2 to the passes (which are at plate size)."""
    pytest.importorskip("pycolmap")
    from live_action_aov.io.image_scale import scale_to_passes, sidecar_path

    sizes: dict[str, Any] = {}

    def fake_solve(self, workdir, image_dir, mask_dir, frame_list):
        import cv2

        sizes["png"] = cv2.imread(str(next(image_dir.glob("*.png")))).shape[:2]
        self._sparse_dir = workdir / "sparse" / "0"
        self._sparse_dir.mkdir(parents=True)
        (self._sparse_dir / "cameras.bin").write_bytes(b"x")
        return _Rec([n for _, n in frame_list[:3]], cam_w=96, cam_h=54)

    monkeypatch.setattr(PyColmapCameraPass, "_solve_colmap", fake_solve)
    p = PyColmapCameraPass({"max_image_size": 96})
    p.run_shot(_Reader(4, static=True), (1001, 1004))
    assert sizes["png"] == (54, 96)
    shot = Shot(
        name="half",
        folder=tmp_path / "plate",
        output_dir=tmp_path / "out",
        sequence_pattern="half.####.exr",
        frame_range=(1001, 1004),
        resolution=(192, 108),
    )
    paths = p.emit_sidecars(shot)
    model = paths["camera_colmap"]
    assert Path(sidecar_path(model)) == paths["camera_colmap_scale"]
    assert scale_to_passes(model) == (2.0, 2.0)
    # A reader of an older run (no sidecar) falls back on the two sizes.
    paths["camera_colmap_scale"].unlink()
    assert scale_to_passes(model, image_size=(96, 54), passes_size=(192, 108)) == (2.0, 2.0)
    assert scale_to_passes(model) == (1.0, 1.0)


def test_run_shot_rejects_under_three_frames():
    pytest.importorskip("pycolmap")
    with pytest.raises(RuntimeError, match="at least 3 frames"):
        PyColmapCameraPass().run_shot(_Reader(2), (1, 2))


def test_unsupported_camera_model_is_rejected():
    pytest.importorskip("pycolmap")
    with pytest.raises(ValueError, match="camera_model"):
        PyColmapCameraPass({"camera_model": "OPENCV_FISHEYE"}).run_shot(_Reader(3), (1, 3))


def test_declared_contract():
    assert PyColmapCameraPass.license.commercial_use is True
    assert PyColmapCameraPass.license.spdx == "BSD-3-Clause"
    assert PyColmapCameraPass.temporal_mode.value == "video_clip"
    assert PyColmapCameraPass.pass_type.value == "camera"
    assert PyColmapCameraPass.produces_channels == []
    assert {s.name for s in PyColmapCameraPass.produces_sidecars} == {
        "camera",
        "camera_nk",
        "camera_points",
    }
    # SAM 3 and a flow pass are SOFT dependencies: the camera runs with or without them.
    assert PyColmapCameraPass.requires_artifacts == []
    assert PyColmapCameraPass.optional_artifacts == [
        "sam3_hard_masks",
        "forward_flow",
        "backward_flow",
    ]
    assert mod._SUPPORTED_MODELS == ("SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL")


def test_split_solve_is_a_failure_not_a_camera(monkeypatch: pytest.MonkeyPatch):
    """A pan: SfM solves a handful of frames. That is no camera for the shot -
    the pass raises (footage_dependent, so the run keeps its other passes)."""
    pytest.importorskip("pycolmap")

    def fake_solve(self, workdir, image_dir, mask_dir, frame_list):
        return _Rec([n for _, n in frame_list[:3]], cam_w=192, cam_h=108)

    monkeypatch.setattr(PyColmapCameraPass, "_solve_colmap", fake_solve)
    assert PyColmapCameraPass.footage_dependent
    p = PyColmapCameraPass({"min_registered_fraction": 0.9})  # 3/4 solved < 90%
    with pytest.raises(RuntimeError, match="3/4 frames could be solved"):
        p.run_shot(_Reader(4), (1001, 1004))
    assert p._solve is None and p.emit_sidecars(None) == {}


def test_every_sfm_camera_run_shot_writes_has_a_verdict(monkeypatch: pytest.MonkeyPatch):
    """Random-noise frames: the referee tracks nothing, or garbage. The
    camera still carries a verdict (FAILED) - never ""."""
    pytest.importorskip("pycolmap")

    def fake_solve(self, workdir, image_dir, mask_dir, frame_list):
        return _Rec([n for _, n in frame_list], cam_w=192, cam_h=108)

    monkeypatch.setattr(PyColmapCameraPass, "_solve_colmap", fake_solve)
    p = PyColmapCameraPass()
    assert p.run_shot(_Reader(4), (1001, 1004)) == {}
    assert p._solve is not None and p._solve.backend.mapper == "incremental"
    q = p._solve.quality
    assert q.verdict in {"GOOD", "WEAK", "FAILED"} and q.warnings[0].startswith(q.verdict)
    assert q.verdict == "FAILED" and q.warnings[0].endswith("DO NOT USE")


class _FakeModel:
    def __init__(self, n: int) -> None:
        self.n = n

    def num_reg_images(self) -> int:
        return self.n

    def write(self, path: str) -> None:
        pass


def test_mapping_retries_another_seed_when_it_covers_too_little(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The incremental mapper's initial pair is random, so a plate can keep or
    lose the track from run to run. A short model -> re-map with the next seed."""
    import types

    seeds: list[int] = []
    covered = {0: 3, 1: 100}

    class _Opts:
        random_seed = -1

    def incremental_mapping(database_path, image_path, output_path, options):
        seeds.append(options.random_seed)
        return {0: _FakeModel(covered.get(options.random_seed, 0))}

    fake = types.SimpleNamespace(
        ImageReaderOptions=lambda: types.SimpleNamespace(),
        FeatureExtractionOptions=lambda: types.SimpleNamespace(sift=types.SimpleNamespace()),
        CameraMode=types.SimpleNamespace(SINGLE=0),
        SequentialPairingOptions=lambda: types.SimpleNamespace(),
        IncrementalPipelineOptions=_Opts,
        extract_features=lambda **kw: None,
        match_sequential=lambda db, pairing_options: None,
        incremental_mapping=incremental_mapping,
    )
    monkeypatch.setattr(mod.importlib, "import_module", lambda name: fake)
    frames = [(1000 + i, f"f{i}.png") for i in range(100)]
    names = [n for _, n in frames]
    rec, model_dir = mod.run_colmap(tmp_path, tmp_path, None, names, PyColmapCameraPass().params)
    assert rec.num_reg_images() == 100 and seeds == [0, 1]
    assert model_dir == tmp_path / "sparse" / "seed1" / "0"

    seeds.clear()
    covered.clear()  # never enough: every attempt runs, the best one is kept
    covered[2] = 20
    rec, _ = mod.run_colmap(
        tmp_path, tmp_path, None, names, PyColmapCameraPass({"mapping_attempts": 3}).params
    )
    assert seeds == [0, 1, 2] and rec.num_reg_images() == 20


class _FakeChild:
    """Stands in for the COLMAP child: prints `lines`, exits with `code`."""

    def __init__(self, cmd, lines: list[str], code: int):
        assert cmd[1:3] == ["-m", "live_action_aov.passes.camera.colmap_worker"]
        self.stdout = iter(f"{line}\n" for line in lines)
        self.code = code

    def wait(self) -> int:
        return self.code

    def kill(self) -> None:
        pass


def test_a_colmap_crash_is_a_camera_failure_not_a_run_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """pycolmap can segfault natively. In the child process that is an
    exit code, reported as an ordinary camera failure."""
    lines = ["Camera solve: extracting features on 1 frames", "SIFT extraction"]
    monkeypatch.setattr(
        mod.subprocess, "Popen", lambda cmd, **kw: _FakeChild(cmd, lines, 0xC0000005)
    )
    with (
        caplog.at_level(logging.INFO, logger=mod._log.name),
        pytest.raises(
            RuntimeError, match=r"COLMAP crashed \(exit code 0xC0000005\).*SIFT extraction"
        ),
    ):
        mod.run_colmap_subprocess(tmp_path, tmp_path, None, ["a.png"], {})
    # The child's progress lines reach the log.
    assert "extracting features on 1 frames" in caplog.text
    # The nodal fallback then finds no database and declines instead of failing.
    assert (
        PyColmapCameraPass()._solve_nodal(
            tmp_path / "database.db", [], (8, 8), (8, 8), tmp_path, None
        )
        is None
    )


def test_the_workdir_goes_when_the_camera_fails(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    """It holds plate frames: a failed shot removes it too, a kept one is
    a warning with its path."""
    p = PyColmapCameraPass()
    p._workdir = tmp_path / "w"
    p._workdir.mkdir()
    p.unload()
    assert not (tmp_path / "w").exists()
    kept = PyColmapCameraPass({"keep_workdir": True})
    kept._workdir = tmp_path / "k"
    kept._workdir.mkdir()
    with caplog.at_level(logging.WARNING, logger=mod._log.name):
        kept.unload()
    assert (tmp_path / "k").exists()
    assert "contains plate frames" in caplog.text


def test_colmap_timeout(tmp_path: Path):
    """A child that outlives `colmap_timeout_s` is killed and reported."""
    script = tmp_path / "slow.py"
    script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    real = mod.subprocess.Popen

    def slow(cmd, **kw):
        return real([cmd[0], str(script)], **kw)

    mp = pytest.MonkeyPatch()
    mp.setattr(mod.subprocess, "Popen", slow)
    try:
        with pytest.raises(RuntimeError, match="did not finish in 1 s"):
            mod.run_colmap_subprocess(tmp_path, tmp_path, None, ["a.png"], {}, timeout_s=1.0)
    finally:
        mp.undo()


def test_colmap_worker_round_trip(tmp_path: Path):
    """The real child process: noise images reconstruct nothing, which comes
    back as the usual 'no reconstruction' error."""
    pytest.importorskip("pycolmap")
    import cv2

    rng = np.random.default_rng(0)
    names = []
    for i in range(3):
        names.append(f"f{i}.png")
        cv2.imwrite(str(tmp_path / names[-1]), (rng.random((64, 96)) * 255).astype(np.uint8))
    with pytest.raises(RuntimeError, match="no reconstruction"):
        mod.run_colmap_subprocess(tmp_path, tmp_path, None, names, PyColmapCameraPass().params)


def test_sift_threads_fit_the_free_ram():
    """SIFT holds ~0.3 GB per megapixel per thread: fewer threads when RAM is short."""
    assert mod.sift_threads_for_ram(1920, 1080, None, 32) == 8  # RAM unknown: capped
    assert mod.sift_threads_for_ram(1920, 1080, None, 4) == 4
    assert mod.sift_threads_for_ram(1920, 1080, 200.0, 32) == 32
    few = mod.sift_threads_for_ram(2816, 1584, 10.0, 32)
    assert 1 <= few < 32
    assert mod.sift_threads_for_ram(2816, 1584, 0.1, 32) == 1  # never zero


def test_frames_come_from_the_plate_when_the_proxy_is_smaller(tmp_path: Path):
    """max_image_size above the proxy size: SIFT reads the full-res plate."""
    small, big = np.zeros((20, 40, 3), np.float32), np.zeros((80, 160, 3), np.float32)

    class _Proxied:
        def resolution(self):
            return (40, 20)

        def full_res_resolution(self):
            return (160, 80)

        def read_frame(self, f):
            return small, {}

        def read_frame_full_res(self, f):
            return big, {}

    p = PyColmapCameraPass({"max_image_size": 100})
    _out, plate_wh, solve_wh = p._export_frames(_Proxied(), (1, 3), tmp_path)
    assert plate_wh == (160, 80) and solve_wh == (100, 50)
    # At or under the proxy size, the proxy frames are enough.
    p = PyColmapCameraPass({"max_image_size": 40})
    _out, _plate, solve_wh = p._export_frames(_Proxied(), (1, 3), tmp_path)
    assert solve_wh == (40, 20)


def test_fov_from_a_partial_colmap_solve():
    from live_action_aov.io.camera_schema import Intrinsics

    def solve_with(fx: float) -> CameraSolve:
        intr = Intrinsics(fx_px=fx, fy_px=fx, cx_px=960, cy_px=540, width_px=1920, height_px=1080)
        return CameraSolve(backend={"name": "t", "version": "0"}, intrinsics=intr)

    assert mod._fov_x_deg(solve_with(960.0)) == pytest.approx(90.0)
    assert mod._fov_x_deg(solve_with(0.0)) is None


def _tiny_focal_rec(names: list[str]) -> _Rec:
    """A partial solve that went wrong: 1.7 px focal at 192 wide = a ~178 deg
    horizontal FOV, no lens a camera has."""
    rec = _Rec(names, cam_w=192, cam_h=108)
    rec.cameras[1].params[0] = 1.7
    return rec


def test_partial_solve_with_an_impossible_lens_is_not_handed_on(monkeypatch: pytest.MonkeyPatch):
    """A partial SfM solve with an absurd focal: PnP must not take its FOV
    (it falls back to LiteCalib's estimate)."""
    pytest.importorskip("pycolmap")
    seen: dict[str, Any] = {}

    def fake_solve(self, workdir, image_dir, mask_dir, frame_list, *lens):
        return _tiny_focal_rec([n for _, n in frame_list[:3]])

    def fake_pnp(self, *a: Any) -> None:
        seen["hint"], seen["rejected"] = self._pnp_fov_hint, self._pnp_fov_rejected
        return None

    monkeypatch.setattr(PyColmapCameraPass, "_solve_colmap", fake_solve)
    monkeypatch.setattr(PyColmapCameraPass, "_solve_pnp", fake_pnp)
    p = PyColmapCameraPass({"min_registered_fraction": 0.9, "nodal_fallback": False})
    with pytest.raises(RuntimeError, match="3/4 frames could be solved"):
        p.run_shot(_Reader(4), (1001, 1004))
    assert seen["hint"] is None
    assert seen["rejected"] == pytest.approx(178.0, abs=0.5)
    # The bound turned off: the old behaviour, the partial solve's FOV goes on.
    p = PyColmapCameraPass(
        {"min_registered_fraction": 0.9, "nodal_fallback": False, "lens_fov_x_deg_range": None}
    )
    with pytest.raises(RuntimeError):
        p.run_shot(_Reader(4), (1001, 1004))
    assert seen["hint"] == pytest.approx(178.0, abs=0.5) and seen["rejected"] is None
    # Lens metadata on the plate: the real lens goes to PnP, nothing is "rejected".
    from types import SimpleNamespace

    def fake_prior(self, plate_wh):
        self._lens_prior = SimpleNamespace(fov_x_deg=lambda: 40.0, focal_px=lambda w: 1.37 * w)

    monkeypatch.setattr(PyColmapCameraPass, "_setup_lens_prior", fake_prior)
    monkeypatch.setattr(PyColmapCameraPass, "_check_lens", lambda self, solve, *a: solve)
    p = PyColmapCameraPass(
        {"min_registered_fraction": 0.9, "nodal_fallback": False, "focal_from_metadata": True}
    )
    with pytest.raises(RuntimeError):
        p.run_shot(_Reader(4), (1001, 1004))
    assert seen["hint"] == 40.0 and seen["rejected"] is None


def test_a_full_solve_with_an_impossible_lens_is_failed(monkeypatch: pytest.MonkeyPatch):
    """Every frame registered, but no real lens: the fallbacks get their turn
    and, when none fits, the camera written is FAILED - DO NOT USE."""
    pytest.importorskip("pycolmap")

    def fake_solve(self, workdir, image_dir, mask_dir, frame_list):
        return _tiny_focal_rec([n for _, n in frame_list])

    tried: list[str] = []
    monkeypatch.setattr(PyColmapCameraPass, "_solve_colmap", fake_solve)
    monkeypatch.setattr(PyColmapCameraPass, "_solve_nodal", lambda *a: tried.append("nodal"))
    monkeypatch.setattr(PyColmapCameraPass, "_solve_pnp", lambda *a: tried.append("pnp"))
    p = PyColmapCameraPass()
    assert p.run_shot(_Reader(4), (1001, 1004)) == {}
    assert tried == ["nodal", "pnp"]
    assert p._solve is not None and "not a real lens" in p._route_why
    q = p._solve.quality
    assert q.verdict == "FAILED"
    assert q.warnings[0].startswith("FAILED CANDIDATE - impossible lens")
    assert q.warnings[0].endswith("DO NOT USE")


def test_a_normal_lens_passes_the_bound_untouched():
    s = _build()  # 980 px at 1024 wide: ~55 deg
    before = list(s.quality.warnings), s.quality.verdict
    PyColmapCameraPass()._flag_impossible_lens(s)
    assert (s.quality.warnings, s.quality.verdict) == before


def test_plausible_lens_bounds():
    from live_action_aov.io.camera_schema import PLAUSIBLE_FOV_X_DEG, fov_x_deg, plausible_fov_x

    lo, hi = PLAUSIBLE_FOV_X_DEG
    assert lo <= 10.0 and hi >= 120.0  # long lenses and wide primes are real
    assert plausible_fov_x(fov_x_deg(1800.0, 2048.0))  # a ~59 deg lens
    assert not plausible_fov_x(fov_x_deg(10.0, 2048.0))  # ~179 deg: a broken solve
    assert not plausible_fov_x(fov_x_deg(1e6, 2048.0))  # ~0 deg
    assert not plausible_fov_x(None) and not plausible_fov_x(float("nan"))
    assert plausible_fov_x(178.0, None)  # bound off


def test_the_metric_depth_follows_the_camera_pass_lens_range(monkeypatch: pytest.MonkeyPatch):
    """With the camera's lens check off, the camera it hands on keeps its lens
    downstream too: the metric depth takes the same FOV the camera was written with."""
    pytest.importorskip("pycolmap")
    from live_action_aov.passes.normals.moge3 import camera_fov

    def fake_solve(self, workdir, image_dir, mask_dir, frame_list):
        return _tiny_focal_rec([n for _, n in frame_list])

    monkeypatch.setattr(PyColmapCameraPass, "_solve_colmap", fake_solve)
    for bounds, expect_kept in ((None, True), (mod.PLAUSIBLE_FOV_X_DEG, False)):
        p = PyColmapCameraPass(
            {"lens_fov_x_deg_range": bounds, "nodal_fallback": False, "pnp_fallback": False}
        )
        p.run_shot(_Reader(4), (1001, 1004))
        solve = next(iter(p.emit_artifacts()["camera_solve"].values()))
        # trust="any": these noise frames are FAILED by the camera check; the lens
        # range alone decides here.
        assert (camera_fov(solve, "any") is not None) is expect_kept
        # The range rides along in memory only: the JSON is unchanged.
        assert "lens_fov" not in solve.model_dump_json()


# ---------------------------------------------------------------------------
# pycolmap kept out of this process (`colmap_isolate`, the default on a Mac)
# ---------------------------------------------------------------------------


def test_colmap_isolate_is_on_by_default_on_a_mac_only(monkeypatch: pytest.MonkeyPatch):
    for platform, want in (("darwin", True), ("win32", False), ("linux", False)):
        monkeypatch.setattr(mod.sys, "platform", platform)
        assert mod.pycolmap_isolated(dict(PyColmapCameraPass.DEFAULT_PARAMS)) is want
        assert mod.pycolmap_isolated({}) is want
        assert mod.pycolmap_isolated({"colmap_isolate": True}) is True
        assert mod.pycolmap_isolated({"colmap_isolate": "on"}) is True
        assert mod.pycolmap_isolated({"colmap_isolate": False}) is False
        assert mod.pycolmap_isolated({"colmap_isolate": "false"}) is False


def test_a_reconstruction_as_plain_data_builds_the_same_camera(tmp_path: Path):
    """What the COLMAP child hands back gives the same camera, number for
    number, as the pycolmap objects it was saved from."""
    from live_action_aov.passes.camera import colmap_plain

    rec = _Rec([n for _, n in _FRAMES])
    rec.images[4].has_pose = lambda: False  # type: ignore[method-assign]  # one frame without a pose
    # pycolmap's matrices are column-major: the layout has to make the trip
    # too, or numpy rounds the camera positions differently in the last digit.
    rot = rec.images[2]._pose.rotation
    rot._R = np.asfortranarray(rot._R)
    colmap_plain.write_snapshot(rec, tmp_path / "model.npz")
    plain = colmap_plain.read_snapshot(tmp_path / "model.npz")
    assert plain.num_reg_images() == 3 and not plain.images[4].has_pose
    assert plain.images[2].cam_from_world.rotation.matrix().flags.f_contiguous
    assert plain.images[1].cam_from_world.rotation.matrix().flags.c_contiguous
    kw: dict[str, Any] = {
        "frame_list": _FRAMES,
        "plate_wh": (2048, 1080),
        "params": dict(PyColmapCameraPass.DEFAULT_PARAMS),
        "verdict": _verdict(),
    }
    a = build_solve_from_reconstruction(rec, **kw)
    b = build_solve_from_reconstruction(plain, **kw)
    assert a.model_dump_json() == b.model_dump_json()
    assert b.unregistered_frames == [1004] and len(b.points) == 40


def _no_pycolmap_here(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loading pycolmap in this process is an error (on a Mac it is a crash)."""
    real_import = mod.importlib.import_module
    real_find = mod.importlib.util.find_spec

    def guarded(name: str, *a: Any, **kw: Any) -> Any:
        assert name != "pycolmap", "pycolmap loaded in the pass's own process"
        return real_import(name, *a, **kw)

    def installed(name: str, *a: Any, **kw: Any) -> Any:
        return object() if name == "pycolmap" else real_find(name, *a, **kw)

    monkeypatch.setattr(mod.importlib, "import_module", guarded)
    monkeypatch.setattr(mod.importlib.util, "find_spec", installed)


def test_the_isolated_camera_gets_its_solve_from_the_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from live_action_aov.passes.camera import colmap_plain

    _no_pycolmap_here(monkeypatch)
    seen: dict[str, Any] = {}

    def fake_child(workdir, image_dir, mask_dir, names, params, timeout_s=0.0, snapshot=None):
        seen["snapshot"] = snapshot
        model_dir = workdir / "sparse" / "0"
        model_dir.mkdir(parents=True)
        colmap_plain.write_snapshot(_Rec(names[:3], cam_w=192, cam_h=108), snapshot)
        return model_dir

    monkeypatch.setattr(mod, "run_colmap_subprocess", fake_child)
    # `colmap_subprocess: False` does not bring COLMAP back into this process.
    p = PyColmapCameraPass({"colmap_isolate": True, "colmap_subprocess": False})
    assert p.run_shot(_Reader(4, static=True), (1001, 1004)) == {}
    assert seen["snapshot"] is not None and seen["snapshot"].is_file()
    assert p._solve is not None and p._sparse_dir is not None
    q = p._solve.quality
    assert q.registered_frame_count == 3 and q.total_frame_count == 4
    assert q.verdict in {"GOOD", "WEAK", "FAILED"}
    p.unload()


def test_the_isolated_camera_reads_the_matches_through_the_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    import json
    import types

    from live_action_aov.passes.camera import colmap_plain

    _no_pycolmap_here(monkeypatch)
    rng = np.random.default_rng(1)
    pairs = [
        (0, 1, rng.random((40, 2)), rng.random((40, 2))),
        (1, 3, rng.random((31, 2)), rng.random((31, 2))),
    ]
    colmap_plain.save_pairs(tmp_path / "none.npz", [])
    assert colmap_plain.load_pairs(tmp_path / "none.npz") == []
    db = tmp_path / "database.db"
    db.write_bytes(b"")
    answer: dict[str, Any] = {"code": 0}

    def fake_run(cmd, **kw):
        assert cmd[1:3] == ["-m", "live_action_aov.passes.camera.colmap_worker"]
        job = json.loads(Path(cmd[3]).read_text(encoding="utf-8"))
        assert job["mode"] == "pairs" and job["frame_list"] == [[f, n] for f, n in _FRAMES]
        if answer["code"] == 0:
            out = {"error": answer["error"]} if "error" in answer else {"pairs": job["pairs"]}
            colmap_plain.save_pairs(Path(job["pairs"]), pairs)
            Path(job["result"]).write_text(json.dumps(out), encoding="utf-8")
        return types.SimpleNamespace(returncode=answer["code"], stdout="a\nb\nlast line\n")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    back = mod.read_verified_pairs_subprocess(db, _FRAMES)
    assert [(i, j) for i, j, _a, _b in back] == [(0, 1), (1, 3)]
    for (_i, _j, xi, xj), (_k, _l, yi, yj) in zip(pairs, back, strict=True):
        assert np.array_equal(xi, yi) and np.array_equal(xj, yj)
    # A child that says why, or dies: an ordinary error, and the rotation-only
    # fallback declines instead of failing the camera.
    answer["error"] = "database is not readable"
    with pytest.raises(RuntimeError, match="not readable"):
        mod.read_verified_pairs_subprocess(db, _FRAMES)
    answer["code"] = 0xC0000005
    with pytest.raises(RuntimeError, match=r"could not be read.*last line"):
        mod.read_verified_pairs_subprocess(db, _FRAMES)
    p = PyColmapCameraPass({"colmap_isolate": True})
    with caplog.at_level(logging.INFO, logger=mod._log.name):
        assert p._solve_nodal(db, _FRAMES, (8, 8), (8, 8), tmp_path, None) is None
    assert "cannot read COLMAP's matches" in caplog.text


def test_the_colmap_child_loads_neither_torch_nor_pycolmap_up_front():
    """The child exists to keep pycolmap away from PyTorch: importing the
    camera modules must bring in neither."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import live_action_aov.passes.camera.colmap_worker\n"
        "import live_action_aov.passes.camera.colmap_plain\n"
        "import live_action_aov.passes.camera.pycolmap_track\n"
        "sys.exit(1 if 'torch' in sys.modules or 'pycolmap' in sys.modules else 0)\n"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


# ---------------------------------------------------------------------------
# small_start_angle_deg: COLMAP again when it found no two frames to start from
# ---------------------------------------------------------------------------


def _second_try(
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    *,
    first: str = "none",
    second: str = "GOOD",
    pnp_solve: CameraSolve | None = None,
    nodal: CameraSolve | None = None,
) -> tuple[PyColmapCameraPass, list[str]]:
    """The pass with COLMAP, its referee and both fallbacks replaced; the
    order in which they were asked."""
    pytest.importorskip("pycolmap")
    asked: list[str] = []

    def solve(self, workdir, image_dir, mask_dir, frame_list, extra=None):
        again = bool(extra and extra.get("map_only"))
        asked.append(f"second {extra['start_angle_deg']:g}" if again else "colmap")
        if not again and first == "none":
            mod._no_reconstruction()
        if not again and first == "crash":
            raise RuntimeError("Camera track: COLMAP crashed (exit code 5)")
        if again and second == "none":
            mod._no_reconstruction()
        names = [n for _, n in frame_list]
        return _Rec(names[:1] if again and second == "short" else names, cam_w=192, cam_h=108)

    def referee(self, *a: Any) -> pnp.PnPVerdict:
        return _verdict(second if second in ("GOOD", "WEAK", "FAILED") else "GOOD")

    def ask(name: str, out: CameraSolve | None) -> Any:
        return lambda self, *a: (asked.append(name), out)[1]

    monkeypatch.setattr(PyColmapCameraPass, "_solve_colmap", solve)
    monkeypatch.setattr(PyColmapCameraPass, "_referee_sfm", referee)
    monkeypatch.setattr(PyColmapCameraPass, "_solve_nodal", ask("nodal", nodal))
    monkeypatch.setattr(PyColmapCameraPass, "_solve_pnp", ask("pnp", pnp_solve))
    return PyColmapCameraPass(params), asked


_SMALL = {"small_start_angle_deg": 4.0}


def test_second_try_is_off_by_default(monkeypatch: pytest.MonkeyPatch):
    p, asked = _second_try(monkeypatch, {})
    with pytest.raises(RuntimeError, match="no reconstruction"):
        p.run_shot(_Reader(4), (1001, 1004))
    assert asked == ["colmap", "nodal", "pnp"]


def test_second_try_gives_the_camera_when_colmap_found_no_start(monkeypatch: pytest.MonkeyPatch):
    p, asked = _second_try(monkeypatch, _SMALL)
    assert p.run_shot(_Reader(4), (1001, 1004)) == {}
    assert asked == ["colmap", "nodal", "second 4", "pnp"]
    assert p._solve is not None and p._solve.backend.mapper == "incremental"
    q = p._solve.quality
    assert q.verdict == "GOOD" and q.warnings[0].startswith("GOOD CANDIDATE")
    assert "second try" in q.warnings[1]


@pytest.mark.parametrize("first", ["solves", "crash"])
def test_second_try_only_when_no_start_was_found(monkeypatch: pytest.MonkeyPatch, first: str):
    p, asked = _second_try(monkeypatch, _SMALL, first=first)
    if first == "solves":
        assert p.run_shot(_Reader(4), (1001, 1004)) == {}
    else:
        with pytest.raises(RuntimeError, match="crashed"):
            p.run_shot(_Reader(4), (1001, 1004))
    assert not any(a.startswith("second") for a in asked)


def test_a_camera_that_only_turns_never_gets_the_second_try(monkeypatch: pytest.MonkeyPatch):
    """The nodal solve comes first: its camera stands, nothing that moves
    can take its place."""
    turning = _build()
    p, asked = _second_try(monkeypatch, _SMALL, nodal=turning)
    p.run_shot(_Reader(4), (1001, 1004))
    assert p._solve is turning and asked == ["colmap", "nodal"]


@pytest.mark.parametrize("second", ["none", "short", "FAILED"])
def test_a_second_try_that_is_no_camera_is_dropped(monkeypatch: pytest.MonkeyPatch, second: str):
    anchored = _build(_verdict("WEAK", 3.0))
    p, asked = _second_try(monkeypatch, _SMALL, second=second, pnp_solve=anchored)
    p.run_shot(_Reader(4), (1001, 1004))
    assert p._solve is anchored and asked[-2:] == ["second 4", "pnp"]


def test_the_better_camera_wins_not_the_first(monkeypatch: pytest.MonkeyPatch):
    weak, good = _build(_verdict("WEAK", 3.0)), _build(_verdict("GOOD", 0.1))
    p, _ = _second_try(monkeypatch, _SMALL, second="GOOD", pnp_solve=weak)
    p.run_shot(_Reader(4), (1001, 1004))
    assert p._solve is not weak and p._solve is not None and p._solve.quality.verdict == "GOOD"
    p, _ = _second_try(monkeypatch, _SMALL, second="WEAK", pnp_solve=good)
    p.run_shot(_Reader(4), (1001, 1004))
    assert p._solve is good


def test_map_only_reuses_the_matches_and_sets_the_start_angle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import types

    calls: list[Any] = []

    class _Opts:
        def __init__(self) -> None:
            self.random_seed = -1
            self.mapper = types.SimpleNamespace(init_min_tri_angle=16.0)

    def incremental_mapping(database_path, image_path, output_path, options):
        calls.append((options.random_seed, options.mapper.init_min_tri_angle, output_path))
        return {0: _FakeModel(4)}

    # No feature or matching functions at all: calling one would raise.
    fake = types.SimpleNamespace(
        IncrementalPipelineOptions=_Opts, incremental_mapping=incremental_mapping
    )
    monkeypatch.setattr(mod.importlib, "import_module", lambda name: fake)
    params = {
        **PyColmapCameraPass().params,
        "map_only": True,
        "start_angle_deg": 4.0,
        "sparse_name": "sparse_small_start",
    }
    mod.run_colmap(tmp_path, tmp_path, None, ["a.png"] * 4, params)
    assert calls == [(0, 4.0, tmp_path / "sparse_small_start" / "seed0")]
    assert {"map_only", "start_angle_deg"} <= set(mod._COLMAP_PARAMS)  # they reach the child
