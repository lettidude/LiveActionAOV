"""The head track with GNM's worker replaced by a sphere "head": what the
pass draws, writes, flags and reports. No model, no external environment."""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import live_action_aov
from live_action_aov.core import cancel
from live_action_aov.core.job import Job, PassConfig, Shot
from live_action_aov.core.registry import get_registry
from live_action_aov.io.channels import HEAD_CHANNELS
from live_action_aov.io.oiio_io import HAS_OIIO
from live_action_aov.io.writers import head_geo
from live_action_aov.passes.head import flags, gnm_bridge, raster
from live_action_aov.passes.head.head_track import USD_FPS, HeadTrackPass
from tests.support import hanging_pass as hp

W, H, FX = 640, 360, 700.0
R, DEPTH = 0.1, 1.0


def _sphere(n: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(vertices around the origin, quads wound outwards, per-corner UVs)."""
    t, p = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, n), indexing="ij")
    v = np.stack([np.sin(t) * np.cos(p), np.cos(t), np.sin(t) * np.sin(p)], -1).reshape(-1, 3) * R
    i = np.arange(n * n).reshape(n, n)
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    uv = np.stack([p / (2 * np.pi), t / np.pi], -1).reshape(-1, 2)
    return v, q, uv[q]


def _fit(n: int, size: tuple[int, int], lost: tuple[int, ...] = (), step: float = 0.0) -> dict:
    v, quads, uv = _sphere()
    w, h = size
    k = np.array([[FX * w / W, 0, w / 2], [0, FX * w / W, h / 2], [0, 0, 1.0]])
    verts = np.stack([v + np.array([step * i, 0.0, DEPTH]) for i in range(n)]).astype(np.float32)
    marks = verts[:, ::40]
    pts = marks[..., :2] / marks[..., 2:] * k[[0, 1], [0, 1]] + k[:2, 2]
    weights = np.full((n, marks.shape[1]), 0.05, np.float32)
    weights[list(lost)] = 0.0
    return {
        "vertices": verts,
        "K": np.repeat(k[None], n, 0),
        "size": np.array(size),
        "quads": quads,
        "quad_uvs": uv.astype(np.float32),
        "landmarks": pts,
        "fitted": pts,
        "weights": weights,
    }


class _Fake:
    """Stands in for `gnm_bridge.Worker.run`."""

    def __init__(self, **fit: Any) -> None:
        self.fit, self.jobs, self.fail_large = fit, [], False

    def __call__(self, worker: Any, python: str, task: str, job_file: Path, timeout: float) -> None:
        job = json.loads(Path(job_file).read_text(encoding="utf-8"))
        self.jobs.append((task, job))
        if task == "usd":
            with np.load(job["mesh"]) as z:
                assert z["points"].shape[0] == len(job["frames"])
            Path(job["out"]).write_bytes(b"PXR-USDC")
            return
        if self.fail_large and job["models"]["landmarks"] == "large":
            raise RuntimeError("out of memory")
        import cv2

        h, w = cv2.imread(job["images"][0]).shape[:2]
        np.savez(Path(job["out"]) / "fit.npz", **_fit(len(job["images"]), (w, h), **self.fit))


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> _Fake:
    f = _Fake()
    monkeypatch.setattr(gnm_bridge.Worker, "run", lambda self, *a: f(self, *a))
    monkeypatch.setattr(gnm_bridge, "find_python", lambda params: "python")
    monkeypatch.setattr(
        gnm_bridge, "model_paths", lambda p: {"landmarks": gnm_bridge.landmark_choice(p)}
    )
    return f


class _Plate:
    """A textured plate that slides `step` px per frame, with cuts in it."""

    def __init__(self, step: float = 0.0, w: int = W, h: int = H) -> None:
        import cv2

        rng = np.random.default_rng(0)
        big = cv2.resize(rng.random((h // 6, w // 3), np.float32), (w * 2, h))
        self._big, self._step, self._w = np.repeat(big[..., None], 3, -1), step, w

    def read_frame(self, f: int) -> tuple[np.ndarray, dict]:
        x = self._w // 2 - round(self._step * f)
        return self._big[:, x : x + self._w].copy(), {}


def _run(fake: _Fake, n: int = 1, plate: Any = None, **params: Any) -> tuple[HeadTrackPass, dict]:
    p = HeadTrackPass(params)
    return p, p.run_shot(plate or _Plate(), (0, n - 1))


# --- the renderer -----------------------------------------------------------


def test_renderer_area_depth_and_antialiasing() -> None:
    v, q, _ = _sphere(120)
    v = v + np.array([0, 0, DEPTH])
    tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    pts = v[:, :2] / v[:, 2:] * FX + [W / 2, H / 2]
    hits = raster.rasterise(pts, v[:, 2], tris, H, W)
    matte = raster.coverage(pts, v[:, 2], tris, hits, H, W)
    true_area = np.pi * (FX * np.tan(np.arcsin(R / DEPTH))) ** 2
    assert matte.sum() == pytest.approx(true_area, rel=0.005)
    assert hits.depth.min() == pytest.approx(DEPTH - R, abs=1e-3)  # the near side won
    assert np.unique(hits.pixel).size == hits.pixel.size
    edge = (matte > 0) & (matte < 1)
    assert 0 < edge.sum() < 0.05 * (matte > 0).sum()
    # Centred on the lens axis, half a pixel each side: symmetric.
    np.testing.assert_allclose(matte, matte[:, ::-1], atol=0.13)


def test_renderer_head_cut_by_the_frame_and_behind_the_lens() -> None:
    v, q, _ = _sphere()
    tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    v = v + np.array([0, 0, DEPTH])
    pts = v[:, :2] / v[:, 2:] * FX + [0.0, H / 2]  # half of it is off to the left
    hits = raster.rasterise(pts, v[:, 2], tris, H, W)
    matte = raster.coverage(pts, v[:, 2], tris, hits, H, W)
    assert matte[H // 2, 0] == 1.0  # full up to the frame's edge
    assert raster.rasterise(pts, -v[:, 2], tris, H, W).pixel.size == 0


# --- the passes -------------------------------------------------------------


def test_channels_follow_the_plate_and_the_normals_convention(fake: _Fake) -> None:
    _, out = _run(fake)
    ch = out[0]
    assert set(ch) == set(HEAD_CHANNELS)
    assert all(a.shape == (H, W) and a.dtype == np.float32 for a in ch.values())
    cy, cx, off = H // 2, W // 2, 50
    n = np.stack([ch[f"head_N.{a}"] for a in "xyz"], -1)
    assert n[cy, cx, 2] > 0.99  # facing the camera: +Z
    assert n[cy, cx + off, 0] > 0.5 and n[cy, cx - off, 0] < -0.5  # +X right
    assert n[cy - off, cx, 1] > 0.5 and n[cy + off, cx, 1] < -0.5  # +Y up
    on = ch["head.Z"] > 0
    np.testing.assert_allclose(np.linalg.norm(n[on], axis=1), 1.0, atol=1e-5)
    assert ch["head.Z"][cy, cx] == pytest.approx(DEPTH - R, abs=2e-3)
    for c in ("head.Z", "head_N.z", "head_uv.x", "head_uv.y"):
        assert not ch[c][~on].any()
    assert ch["head.alpha"][cy, cx] == 1.0 and ch["head.alpha"][0, 0] == 0.0


def test_a_big_plate_is_fitted_small_and_drawn_full_size(fake: _Fake) -> None:
    _, small = _run(fake)
    _, big = _run(fake, plate=_Plate(w=2 * W, h=2 * H), work_long_edge=W)
    assert fake.jobs[-1][0] == "fit"
    a, b = small[0]["head.alpha"], big[0]["head.alpha"]
    assert b.shape == (2 * H, 2 * W)
    assert b.sum() == pytest.approx(4 * a.sum(), rel=0.01)


def test_large_falls_back_to_small_and_says_so(fake: _Fake) -> None:
    fake.fail_large = True
    p, _ = _run(fake, landmark_model="large")
    rep = p.report_fields()
    assert rep["fallbacks"][0]["wanted"] == "large" and rep["fallbacks"][0]["used"] == "small"
    assert "out of memory" in rep["fallbacks"][0]["reason"]
    assert rep["summary"]["landmark_model"] == "small"
    info = next(iter(p.emit_artifacts()["head_track_info"].values()))
    assert info == {"used": "small", "asked": "large"}


@pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")
def test_a_fallback_is_never_quiet(fake: _Fake, test_plate_1080p: Path, tmp_path: Path) -> None:
    """Asked for large, got small: the report, the EXR, the head's own file
    and the comp script all say so."""
    import OpenImageIO as oiio

    fake.fail_large = True
    job = _job(test_plate_1080p, tmp_path, ["head_track"])
    job.passes[0].params["landmark_model"] = "large"
    live_action_aov.run(job)
    run = Path(job.shot.output_dir or "")
    rep = json.loads(next((run / "logs").glob("*report*.json")).read_text(encoding="utf-8"))
    entry = next(p for p in rep["passes"] if p["name"] == "head_track")
    assert entry["status"] == "fell_back" and "small" in entry["engine"]
    note = next(h for h in rep["needs_human"] if h["kind"] == "fallback")
    assert "small" in note["reason"] and "out of memory" in note["reason"]
    assert "head_track -> small" in rep["summary"]
    spec = oiio.ImageInput.open(str(run / "passes" / "head_v001.utility.0002.exr")).spec()
    assert spec.getattribute("liveaov/head_track/landmark_model") == "small"
    assert spec.getattribute("liveaov/head_track/landmark_model_asked") == "large"
    info = json.loads((run / "head" / "head_v001.head.json").read_text(encoding="utf-8"))
    assert info["landmark_model"] == "small" and info["landmark_model_asked"] == "large"
    assert "out of memory" in info["fallback_reason"]
    comp = (run / "head_v001.comp.nk").read_text(encoding="utf-8")
    assert "small model, NOT the large one asked for" in comp


def test_the_reason_is_the_error_not_the_traceback() -> None:
    from live_action_aov.passes.head.head_track import _short_reason

    e = RuntimeError(
        "Head track worker failed (exit 1): x\n  File a.py, line 3\nValueError: bad K\nINFO: bye"
    )
    assert _short_reason(e) == "ValueError: bad K"


def test_the_plate_frames_do_not_outlive_a_failure(
    fake: _Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(self: Any, *a: Any) -> None:
        raise gnm_bridge.NoFaceError("no face")

    monkeypatch.setattr(gnm_bridge.Worker, "run", boom)
    p = HeadTrackPass()
    made: list[Path] = []
    from live_action_aov.passes.head import head_track

    real = head_track.make_work_dir
    monkeypatch.setattr(head_track, "make_work_dir", lambda x: made.append(real(x)) or made[-1])
    with pytest.raises(gnm_bridge.NoFaceError):
        p.run_shot(_Plate(), (0, 1))
    assert made and not made[0].exists()


# --- frames to check --------------------------------------------------------


def _state(seen: list[int], motion: float, slide: float = 0.0) -> flags.FrameState:
    n = len(seen)
    return flags.FrameState(
        seen=np.array(seen, bool),
        confidence=np.array(seen, float),
        face_px=np.full(n, 100.0),
        slide=np.full(n, slide),
        motion=np.full(n, motion),
    )


def test_a_lost_face_is_fast_motion_or_occluded() -> None:
    seen = [1, 1, 0, 0, 1]
    assert flags.judge(_state(seen, motion=30.0)) == ["", "", flags.FAST, flags.FAST, ""]
    assert flags.judge(_state(seen, motion=1.0)) == ["", "", flags.OCCLUDED, flags.OCCLUDED, ""]


def test_a_face_seen_for_a_moment_between_two_losses_is_not_trusted() -> None:
    assert flags.judge(_state([1, 0, 1, 1, 0, 1], motion=1.0)) == [
        "",
        *[flags.OCCLUDED] * 4,
        "",
    ]


def test_a_sliding_head_is_flagged() -> None:
    assert flags.judge(_state([1, 1], motion=1.0, slide=10.0)) == [flags.UNSTEADY] * 2
    assert flags.judge(_state([1, 1], motion=40.0, slide=10.0)) == [flags.FAST] * 2


def test_confidence_comes_from_the_landmark_weights() -> None:
    w = np.full((4, 10), 0.06)
    w[1] = 0.0
    w[2] = 0.03
    seen, conf = flags.confidence(w)
    assert seen.tolist() == [True, False, True, True]
    assert conf.tolist() == pytest.approx([1.0, 0.0, 0.5, 1.0])


def test_spans_join_neighbours_of_one_reason() -> None:
    assert flags.spans([1, 2, 3, 4, 5], ["", "a", "a", "b", ""]) == [("a", 2, 3), ("b", 4, 4)]


def test_slide_is_the_mesh_against_the_picture(fake: _Fake) -> None:
    """A still head on a plate that moves slides; one moving with it does not."""
    px = 6.0
    p, _ = _run(fake, 3, _Plate(step=px))
    assert p._state is not None
    assert np.median(p._state.slide) == pytest.approx(px, abs=0.6)
    fake.fit["step"] = px / FX * DEPTH
    p, _ = _run(fake, 3, _Plate(step=px))
    assert p._state is not None and np.median(p._state.slide) < 1.0


# --- the run report ---------------------------------------------------------


def test_report_lists_the_frames_to_check(fake: _Fake) -> None:
    fake.fit["lost"] = (3, 4)
    p, _ = _run(fake, 8)
    p._frames = list(range(1001, 1009))
    rep = p.report_fields()
    assert rep["needs_human"] == [
        {
            "source": "",
            "kind": "head_occluded",
            "reason": flags.REASONS[flags.OCCLUDED],
            "frames": [1004, 1005],
        }
    ]
    assert rep["summary"]["occluded"] == [[1004, 1005]] and rep["summary"]["fast_motion"] == []
    assert rep["metrics"]["head.frames_lost"] == 2
    assert rep["verdict"] == "WEAK"
    assert "no person matte" in rep["warnings"][0]
    from live_action_aov.core.run_report import PassContribution

    PassContribution(**rep)  # the report's schema takes it as it is


def test_report_knows_a_person_matte_was_there(fake: _Fake) -> None:
    p = HeadTrackPass()
    p.ingest_artifacts({"sam3_hard_masks": {1: {0: {"label": "person"}, 1: {"label": "sword"}}}})
    p.run_shot(_Plate(), (0, 0))
    rep = p.report_fields()
    assert "warnings" not in rep and rep["summary"]["person_matte"] == ["person"]
    assert rep["verdict"] == "GOOD" and rep["needs_human"] == []


# --- geometry ---------------------------------------------------------------


def test_plate_camera_keeps_the_lens_through_a_crop() -> None:
    whole = head_geo.plate_camera(2000.0, 2000.0, (1024.0, 540.0), (2048.0, 1080.0))
    assert whole.focal_mm == pytest.approx(2000.0 / 2048.0 * head_geo.HAPERTURE_MM)
    assert whole.win_translate == (0.0, 0.0)
    off = head_geo.plate_camera(2000.0, 2000.0, (1024.0 + 512.0, 540.0 - 128.0), (2048.0, 1080.0))
    # The lens axis is right of the picture's centre, and above it.
    assert off.offset_x_mm < 0 < -off.offset_y_mm
    assert off.win_translate[0] == pytest.approx(-0.5)
    assert off.win_translate[1] == pytest.approx(-0.125)


def test_obj_shares_uvs_and_reads_back(tmp_path: Path) -> None:
    v, q, uv4 = _sphere(8)
    uv, idx = head_geo.shared_uvs(uv4)
    np.testing.assert_allclose(uv[idx], uv4, atol=1e-6)
    assert len(uv) < uv4.reshape(-1, 2).shape[0]
    path = head_geo.ObjSequence(q, uv, idx).write(tmp_path / "a.obj", v)
    text = path.read_text(encoding="ascii")
    assert text.count("\nv ") == len(v) and text.count("\nf ") == len(q)
    corners = re.findall(r"(\d+)/(\d+)", text.split("\nf ", 1)[1])
    assert max(int(a) for a, _ in corners) == len(v)
    assert min(int(b) for _, b in corners) == 1


def test_usd_time_codes_are_whole_per_second() -> None:
    assert isinstance(USD_FPS, int)  # a fraction makes Nuke read a frame early


# --- setup ------------------------------------------------------------------


def test_not_installed_says_what_to_do(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(gnm_bridge.ENV_PYTHON, raising=False)
    monkeypatch.setattr(gnm_bridge, "default_dir", lambda: tmp_path / "none")
    assert "setup-head" in HeadTrackPass.missing_setup()
    exe = tmp_path / "python.exe"
    exe.write_bytes(b"")
    p = {"head_python": str(exe), "models_dir": str(tmp_path)}
    why = HeadTrackPass.missing_setup(p)
    assert "small" in why and "Models window" in why and "large" not in why
    assert "large" in HeadTrackPass.missing_setup({**p, "landmark_model": "large"})
    assert "small or large" in HeadTrackPass.missing_setup({**p, "landmark_model": "huge"})


def test_the_command_line_stops_before_any_work_when_not_installed(
    test_plate_1080p: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from live_action_aov.cli.app import app

    monkeypatch.delenv("LAOV_HEAD_PYTHON", raising=False)
    monkeypatch.setattr(gnm_bridge, "default_dir", lambda: tmp_path / "nothing")
    out = tmp_path / "out"
    args = ["run-shot", str(test_plate_1080p), "--passes", "head_track", "--out", str(out)]
    res = CliRunner().invoke(app, args)
    assert res.exit_code == 2 and "setup-head" in res.output
    assert not list(out.rglob("*.exr"))


def test_ready_with_small_even_when_large_is_not_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from live_action_aov.models import manager as mm
    from live_action_aov.models.readiness import pass_readiness

    dirs = mm.CacheDirs.from_root(tmp_path)
    monkeypatch.setattr(mm.CacheDirs, "default", classmethod(lambda cls: dirs))
    for mid in gnm_bridge.model_ids({}):
        spec = mm.load_manifest().get(mid)
        for f in spec.files:
            path = mm.local_path(spec, f, dirs)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as fh:
                fh.truncate(f.bytes)  # the size is all a quick check reads
    exe = tmp_path / "python.exe"
    exe.write_bytes(b"")
    monkeypatch.setenv(gnm_bridge.ENV_PYTHON, str(exe))
    assert pass_readiness("head_track", {"landmark_model": "small"}).ready
    large = pass_readiness("head_track", {"landmark_model": "large"})
    assert large.state == "missing" and "large" in large.reason
    paths = gnm_bridge.model_paths({})
    assert (Path(paths["shape_root"]) / "v4_0" / "gnm_head.npz").is_file()
    assert (Path(paths["landmarks"]) / "model.tflite").is_file()


def test_the_models_are_opt_in_downloads_with_size_and_licence() -> None:
    from live_action_aov.models import manager as mm

    specs = mm.load_manifest().for_pass("head_track")
    assert {s.id for s in specs} == {"gnm_v4_head", "gmr_v4_head", "glr_v4_small", "glr_v4_large"}
    for s in specs:
        assert s.downloadable and not s.default_set and s.licence.id == "Apache-2.0"
        assert s.total_bytes > 0 and all(f.sha256 for f in s.files)


def test_a_passing_memory_shortage_does_not_lose_the_steps_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from live_action_aov.passes.head import gnm_worker

    waited: list[int] = []
    monkeypatch.setattr(gnm_worker.time, "sleep", waited.append)
    tries = iter([RuntimeError("RESOURCE_EXHAUSTED: Out of memory"), MemoryError()])

    def step() -> str:
        for e in tries:
            raise e
        return "done"

    assert gnm_worker._patient(step, "fit") == "done" and waited == [30, 90]

    def broken() -> None:
        raise ValueError("something else")

    with pytest.raises(ValueError):  # any other error is not waited for
        gnm_worker._patient(broken, "fit")
    assert waited == [30, 90]


def test_out_of_memory_is_said_in_plain_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    script = tmp_path / "worker.py"
    script.write_text(f"raise SystemExit({gnm_bridge.NO_MEMORY})", encoding="utf-8")
    monkeypatch.setattr(gnm_bridge, "WORKER", script)
    with pytest.raises(RuntimeError, match="not enough memory"):
        gnm_bridge.Worker().run(sys.executable, "fit", tmp_path / "job.json", 60)


def test_the_worker_gets_no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONPATH", "x")
    env = gnm_bridge.worker_env()
    assert env["CUDA_VISIBLE_DEVICES"] == "-1" and env["JAX_PLATFORMS"] == "cpu"
    assert "PYTHONPATH" not in env


def test_setup_head_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from live_action_aov.core import head_setup, sam31_setup

    monkeypatch.setattr(head_setup, "missing_tools", lambda: [])
    monkeypatch.setattr(sam31_setup, "certificate_refused", lambda tool: False)
    ran: list[list[str]] = []
    head_setup.setup(tmp_path, echo=lambda s: None, runner=lambda c: ran.append(c) or 0)
    assert any(head_setup.GNM_COMMIT in c for c in ran)
    assert not any("torch" in a or "cuda" in a for c in ran for a in c)
    with pytest.raises(RuntimeError, match=r"(?s)Python 3.12.*setup-head"):
        head_setup.setup(tmp_path, echo=lambda s: None, runner=lambda c: 1)


def test_setup_head_tries_the_certificates_of_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from live_action_aov.core import head_setup, sam31_setup

    monkeypatch.delenv("UV_SYSTEM_CERTS", raising=False)
    monkeypatch.setattr(head_setup, "missing_tools", lambda: [])
    monkeypatch.setattr(sam31_setup, "_on_windows", lambda: True)
    monkeypatch.setattr(sam31_setup, "certificate_refused", lambda tool: tool == "uv")

    def behind_a_proxy(cmd: list[str]) -> int:
        return int(cmd[0] == "uv" and "UV_SYSTEM_CERTS" not in os.environ)

    python = head_setup.setup(tmp_path, echo=lambda s: None, runner=behind_a_proxy)
    assert python == gnm_bridge.env_python(tmp_path)
    assert "UV_SYSTEM_CERTS" not in os.environ


# --- the GUI's two entries --------------------------------------------------


def test_gui_entries_set_the_landmark_model() -> None:
    from live_action_aov.gui.pass_catalog import (
        entry_params,
        expand_models,
        recommended_models,
    )

    assert expand_models(["head_track"]) == expand_models(["head_track_large"]) == ["head_track"]
    assert entry_params(["flow", "head_track"], "head_track") == {"landmark_model": "small"}
    assert entry_params(["head_track_large"], "head_track") == {"landmark_model": "large"}
    assert entry_params(["head_track"], "flow") == {}
    assert not {"head_track", "head_track_large"} & set(recommended_models())


# --- through the executor ---------------------------------------------------


def _job(plate: Path, out: Path, passes: list[str], **kw: Any) -> Job:
    shot = Shot(
        name="head",
        folder=plate,
        output_dir=out / "head" / "v001",
        sequence_pattern="test_plate.####.exr",
        frame_range=(1, 3),
        resolution=(640, 360),
        colorspace="acescg",
        passes_enabled=passes,
        **kw,
    )
    return Job(shot=shot, passes=[PassConfig(name=p) for p in passes])


@pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")
def test_run_writes_exr_geometry_comp_and_report(
    fake: _Fake, test_plate_1080p: Path, tmp_path: Path
) -> None:
    import OpenImageIO as oiio

    job = _job(test_plate_1080p, tmp_path, ["head_track"])
    live_action_aov.run(job)
    run = Path(job.shot.output_dir or "")
    img = oiio.ImageInput.open(str(run / "passes" / "head_v001.utility.0002.exr"))
    names = list(img.spec().channelnames)
    assert set(HEAD_CHANNELS) <= set(names)
    # One dot at most: Nuke drops an EXR channel with two.
    assert all(n.count(".") <= 1 for n in names if n.startswith("head"))
    px = img.read_image("float")
    assert px[180, 320, names.index("head.Z")] == pytest.approx(DEPTH - R, abs=2e-3)
    head = run / "head"
    assert (head / "head_v001.head.usdc").is_file()
    assert len(list((head / "obj").glob("head_v001.head.????.obj"))) == 3
    info = json.loads((head / "head_v001.head.json").read_text(encoding="utf-8"))
    assert list(info["frames"]) == ["1", "2", "3"]
    usd_job = next(j for t, j in fake.jobs if t == "usd")
    assert usd_job["frames"] == [1, 2, 3] and usd_job["fps"] == USD_FPS

    comp = (run / "head_v001.comp.nk").read_text(encoding="utf-8")
    assert '/head/obj/head_v001.head.####.obj"' in comp and "name Head_mesh" in comp
    assert "in1 head_N" in comp and "in2 head\n" in comp
    assert "<b>head_track 3D</b>" in comp and comp.count("{") == comp.count("}")

    rep = json.loads(next((run / "logs").glob("*report*.json")).read_text(encoding="utf-8"))
    entry = next(p for p in rep["passes"] if p["name"] == "head_track")
    assert entry["status"] == "ran" and entry["engine"].startswith("GNM v4")
    assert any("person matte" in w for w in entry["warnings"])


@pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")
def test_no_face_fails_the_pass_and_keeps_the_run(
    fake: _Fake, test_plate_1080p: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(self: Any, *a: Any) -> None:
        raise gnm_bridge.NoFaceError("Head track: no face found in these frames.")

    monkeypatch.setattr(gnm_bridge.Worker, "run", boom)
    job = _job(test_plate_1080p, tmp_path, ["noop", "head_track"])
    live_action_aov.run(job)
    assert job.shot.status == "done" and "no face" in job.shot.notes
    comp = (Path(job.shot.output_dir or "") / "head_v001.comp.nk").read_text(encoding="utf-8")
    assert "Head_mesh" not in comp


@pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")
def test_a_run_without_it_knows_nothing_of_it(test_plate_1080p: Path, tmp_path: Path) -> None:
    job = _job(test_plate_1080p, tmp_path, ["noop"])
    live_action_aov.run(job)
    run = Path(job.shot.output_dir or "")
    assert not (run / "head").exists()
    assert "head_" not in (run / "head_v001.comp.nk").read_text(encoding="utf-8").replace(
        "head_v001", ""
    )
    assert "head_track" in get_registry().list_passes()


@pytest.mark.parametrize("skip", ["skip_step", "cancel"])
def test_skip_and_cancel_end_the_fit_at_once_and_no_fallback_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skip: str
) -> None:
    pytest.importorskip("psutil")
    pids = tmp_path / "pids"
    worker = tmp_path / "worker.py"
    worker.write_text(f"import sys\nsys.argv = ['x', {str(pids)!r}]\n{hp._CHILD}", "utf-8")
    monkeypatch.setattr(gnm_bridge, "WORKER", worker)
    monkeypatch.setattr(gnm_bridge, "find_python", lambda params: sys.executable)
    tried: list[str] = []
    monkeypatch.setattr(
        gnm_bridge, "model_paths", lambda p: tried.append(p["landmark_model"]) or {}
    )
    p = HeadTrackPass({"landmark_model": "large"})
    token, out = cancel.CancelToken(), {}

    def go() -> None:
        with cancel.running(token):
            try:
                with token.step("head_track"):
                    p.run_shot(_Plate(), (0, 1))
            except BaseException as e:
                out["raised"] = e

    t = threading.Thread(target=go)
    t.start()
    found = hp.pids(pids)
    t0 = time.monotonic()
    getattr(token, skip)()
    t.join(20)
    assert isinstance(out.get("raised"), cancel.StepStopped), out
    assert time.monotonic() - t0 < 3.0 and not hp.alive(found)
    assert tried == ["large"] and p._workdir is None  # no small model, no frames left
