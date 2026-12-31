"""world_frame: put a solve in a metric, Y-up, ground-at-zero world.

A synthetic room (floor y=0, ceiling y=3, walls) seen by a camera 1.5 m above
the floor; the "solve" is that scene in an arbitrary frame (rotated, scaled
0.37, shifted), as SfM would give it. The depth samples are the true metric
depth, so the world step must find metres, up, the floor and the origin.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from live_action_aov.io.camera_schema import (
    BackendInfo,
    CameraSolve,
    Extrinsic,
    Intrinsics,
    Quality,
    ScenePoint,
)
from live_action_aov.io.writers.nuke_script import render_nuke_camera_script
from live_action_aov.io.writers.usd import render_usd
from live_action_aov.passes.camera.world_frame import (
    DepthSample,
    apply_world,
    compute_world,
    reliable_ref_frame,
)

W, H = 1920, 1080
FX = 1600.0
DW, DH = 192, 108  # depth samples at a tenth of the plate
CAM_H = 1.5
# planes (normal, offset): n . x = d, normal pointing into the room
ROOM = [
    (np.array([0.0, 1.0, 0.0]), 0.0),  # floor
    (np.array([0.0, -1.0, 0.0]), -3.0),  # ceiling at y = 3
    (np.array([1.0, 0.0, 0.0]), -4.0),  # wall x = -4
    (np.array([-1.0, 0.0, 0.0]), -4.0),  # wall x = 4
    (np.array([0.0, 0.0, 1.0]), -12.0),  # back wall z = -12
]


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def _true_cameras(n: int = 12, tilt: float = -8.0) -> list[tuple[np.ndarray, np.ndarray]]:
    """world_from_camera (GL) and position, true metres."""
    out = []
    for i in range(n):
        c = np.array([-1.0 + 2.0 * i / (n - 1), CAM_H, 2.0])
        out.append((_rot_y(10.0 - 20.0 * i / (n - 1)) @ _rot_x(tilt), c))
    return out


def _render(
    rot: np.ndarray, c: np.ndarray, room: list, people: list | None = None
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Planar depth (DH, DW), OpenCV camera-space normals of the room and one
    mask per person (a flat upright card (x0, z0, width, height) standing on y=0)."""
    fx = FX * DW / W
    v, u = np.mgrid[0:DH, 0:DW] + 0.5
    d_cam = np.stack([(u - DW / 2) / fx, -(v - DH / 2) / fx, -np.ones_like(u)], -1)
    d_w = d_cam @ rot.T
    best = np.full((DH, DW), np.inf)
    nrm = np.zeros((DH, DW, 3))
    for n, off in room:
        den = d_w @ n
        t = (off - c @ n) / np.where(np.abs(den) > 1e-9, den, np.nan)
        hit = (t > 0) & (t < best)
        best = np.where(hit, t, best)
        nrm[hit] = n
    masks = []
    for x0, z0, pw, ph in people or []:
        den = d_w[..., 2]
        t = (z0 - c[2]) / np.where(np.abs(den) > 1e-9, den, np.nan)
        px, py = c[0] + t * d_w[..., 0], c[1] + t * d_w[..., 1]
        hit = (t > 0) & (t < best) & (np.abs(px - x0) <= pw / 2) & (py >= 0) & (py <= ph)
        best = np.where(hit, t, best)
        nrm[hit] = np.array([0.0, 0.0, 1.0])
        masks.append(hit)
    depth = np.where(np.isfinite(best), best, 0.0)  # along -Z of the camera = planar depth
    n_cam = nrm @ rot  # world -> camera (GL)
    normal = (n_cam * np.array([1.0, -1.0, -1.0])).astype(np.float32)
    return depth.astype(np.float32), normal, masks


def _make(
    scale: float = 0.37, room: list | None = None, tilt: float = -8.0, people: list | None = None
):
    room = ROOM if room is None else room
    rng = np.random.default_rng(1)
    rr = _rot_y(37.0) @ _rot_x(21.0)  # arbitrary solve orientation
    shift = np.array([3.0, -2.0, 5.0])
    cams = _true_cameras(tilt=tilt)
    ext, samples = [], []
    for i, (rot, c) in enumerate(cams):
        f = 1001 + i
        r_s = rr @ rot
        ext.append(
            Extrinsic(
                frame=f,
                translation=tuple(scale * rr @ c + shift),
                rotation_euler_zxy_deg=(0.0, 0.0, 0.0),
                rotation_matrix=tuple(tuple(r) for r in r_s),
            )
        )
        depth, normal, masks = _render(rot, c, room, people)
        static = ~np.any(masks, axis=0) if masks else None
        samples.append(DepthSample(f, depth, normal, static, masks))
    # solve points: room surface points seen by the middle camera
    rot, c = cams[len(cams) // 2]
    depth, _, _ = _render(rot, c, room)
    fx = FX * DW / W
    pts = []
    for _ in range(3000):
        v, u = rng.integers(0, DH), rng.integers(0, DW)
        z = depth[v, u]
        if z <= 0:
            continue
        cam = np.array([(u + 0.5 - DW / 2) / fx * z, -(v + 0.5 - DH / 2) / fx * z, -z])
        x = rot @ cam + c
        pts.append(
            ScenePoint(xyz=tuple(scale * rr @ x + shift), reprojection_error_px=0.5, track_length=5)
        )
    solve = CameraSolve(
        backend=BackendInfo(name="test", version="0", mapper="incremental"),
        intrinsics=Intrinsics(
            fx_px=FX, fy_px=FX, cx_px=W / 2, cy_px=H / 2, width_px=W, height_px=H
        ),
        extrinsics=ext,
        points=pts,
        quality=Quality(
            per_frame_reprojection_error_px={e.frame: 0.5 for e in ext},
            registered_frame_count=len(ext),
            total_frame_count=len(ext),
            verdict="GOOD",
        ),
    )
    return solve, samples


def _uv(solve: CameraSolve) -> np.ndarray:
    p = np.array([q.xyz for q in solve.points])
    out = []
    for e in solve.extrinsics:
        r, t = np.array(e.rotation_matrix), np.array(e.translation)
        c = (p - t) @ r
        out.append(np.stack([c[:, 0] / -c[:, 2], c[:, 1] / -c[:, 2]], 1) * FX)
    return np.concatenate(out)


def test_recovers_metres_floor_origin_and_heading() -> None:
    solve, samples = _make(tilt=0.0)  # level: floor and ceiling both well in view
    res = compute_world(solve, samples)
    assert res is not None
    w = res.block
    assert w.scale_m_per_solve_unit == pytest.approx(1 / 0.37, rel=0.01)
    assert w.up_source == "floor plane"
    assert w.ground_source == "floor plane"
    assert w.camera_height_m == pytest.approx(CAM_H, abs=0.02)
    assert w.confidence == "GOOD"
    ceiling = [p for p in w.planes if p["kind"] == "ceiling"]
    assert ceiling and ceiling[0]["height_m"] == pytest.approx(3.0, abs=0.05)
    out = apply_world(solve, res)
    ref = next(e for e in out.extrinsics if e.frame == w.ref_frame)
    assert ref.translation[0] == pytest.approx(0.0, abs=1e-6)
    assert ref.translation[1] == pytest.approx(CAM_H, abs=0.02)
    assert ref.translation[2] == pytest.approx(0.0, abs=1e-6)
    fwd = -np.array(ref.rotation_matrix)[:, 2]
    assert fwd[0] == pytest.approx(0.0, abs=1e-6) and fwd[2] < 0  # looks down -Z
    assert np.allclose(_uv(solve), _uv(out), atol=1e-6)  # every projection kept
    assert out.conventions.units == "metres" and out.schema_version == "1.1"


def test_centimetres_and_usd_units() -> None:
    solve, samples = _make()
    res = compute_world(solve, samples, units="cm")
    assert res is not None
    out = apply_world(solve, res)
    ref = next(e for e in out.extrinsics if e.frame == res.block.ref_frame)
    assert ref.translation[1] == pytest.approx(CAM_H * 100, abs=2.0)
    assert "metersPerUnit = 0.01" in render_usd(out)
    assert "metersPerUnit = 1\n" in render_usd(solve)


def test_no_floor_assumes_camera_height() -> None:
    no_floor = [p for p in ROOM if p[0][1] != 1.0]
    solve, samples = _make(room=no_floor, tilt=12.0)
    res = compute_world(solve, samples, camera_height_m=1.6)
    assert res is not None
    w = res.block
    assert w.up_source == "ceiling plane"
    assert w.ground_source.startswith("ASSUMED")
    assert w.camera_height_m == pytest.approx(1.6)
    assert w.confidence == "LOW"


def test_known_distance_lock_rescales_everything() -> None:
    solve, samples = _make()
    first = compute_world(solve, samples)
    assert first is not None
    out = apply_world(solve, first)
    a, b = out.points[0].xyz, out.points[1].xyz
    true = float(np.linalg.norm(np.subtract(a, b)))
    locked = compute_world(solve, samples, known_distance={"points": [a, b], "metres": 2 * true})
    assert locked is not None
    assert locked.block.scale_confidence == "LOCKED"
    assert locked.block.scale_m_per_solve_unit == pytest.approx(
        2 * first.block.scale_m_per_solve_unit
    )
    assert locked.block.camera_height_m == pytest.approx(2 * first.block.camera_height_m)


def test_world_scale_override_and_ref_frame_knob() -> None:
    solve, samples = _make()
    res = compute_world(solve, samples, scale_override=1.0, ref_frame=1005)
    assert res is not None
    assert res.block.scale_confidence == "LOCKED"
    assert res.block.ref_frame == 1005
    assert reliable_ref_frame(solve, 9999) == 1001  # not solved -> first reliable


def test_no_depth_no_scale() -> None:
    solve, _ = _make()
    assert compute_world(solve, []) is None


def test_bad_units_refused() -> None:
    solve, samples = _make()
    with pytest.raises(ValueError):
        compute_world(solve, samples, units="ft")


def test_off_leaves_outputs_alone() -> None:
    solve, _ = _make()
    assert solve.world is None
    text = solve.model_dump_json(indent=2, exclude={"world"})
    assert '"world"' not in text
    assert "World (" not in render_nuke_camera_script(solve)


def test_nuke_label_names_the_world() -> None:
    solve, samples = _make()
    res = compute_world(solve, samples)
    assert res is not None
    assert "World (GOOD): m, Y up, ground Y=0 (floor plane)" in render_nuke_camera_script(
        apply_world(solve, res)
    )


_LINES = ("scale_confidence", "up_confidence", "ground_confidence", "confidence")


@pytest.mark.parametrize(
    ("verdict", "labels", "why"),
    [
        ("GOOD", ("GOOD", "GOOD", "GOOD", "GOOD"), ""),
        ("WEAK", ("WEAK", "WEAK", "WEAK", "WEAK"), "only WEAK"),
        ("FAILED", ("LOW", "LOW", "LOW", "LOW"), "do not trust these metres"),
        ("", ("WEAK", "WEAK", "WEAK", "WEAK"), "was not checked"),
    ],
)
@pytest.mark.parametrize("typed", [None, 2.5])
def test_world_is_never_more_trusted_than_the_camera(
    verdict: str, labels: tuple[str, ...], why: str, typed: float | None
) -> None:
    solve, samples = _make(tilt=0.0)
    samples = samples[::2]  # labels only: a few frames are enough
    good = compute_world(solve, samples, scale_override=typed)
    solve.quality.verdict = verdict
    res = compute_world(solve, samples, scale_override=typed)
    assert good is not None and res is not None
    scale = "LOCKED" if typed else labels[0]  # a typed scale stays the artist's
    assert tuple(getattr(res.block, k) for k in _LINES) == (scale, *labels[1:])
    # Only the labels move: same matrix, same numbers, bit for bit.
    np.testing.assert_array_equal(res.matrix, good.matrix)
    drop = {*_LINES, "notes"}
    assert res.block.model_dump(exclude=drop) == good.block.model_dump(exclude=drop)
    out = apply_world(solve, res)
    text = render_nuke_camera_script(out)
    if why:
        assert why in res.block.notes[0] and why in out.conventions.unit_note and why in text
    else:
        assert res.block == good.block and "The camera solve" not in text


def test_a_weak_world_stays_as_low_as_it_was() -> None:
    no_floor = [p for p in ROOM if p[0][1] != 1.0]
    solve, samples = _make(room=no_floor, tilt=12.0)
    solve.quality.verdict = "WEAK"
    res = compute_world(solve, samples[::2])
    assert res is not None
    assert res.block.ground_confidence == "ASSUMED" and res.block.confidence == "LOW"


def test_log_and_run_report_follow_the_camera(caplog: pytest.LogCaptureFixture) -> None:
    from live_action_aov.passes.camera.pycolmap_track import PyColmapCameraPass

    def run(verdict: str) -> tuple[dict, str]:
        solve, samples = _make(tilt=0.0)
        samples = samples[::2]
        solve.quality.verdict = verdict
        p = PyColmapCameraPass({"world_frame": "auto"})
        p._solve = solve
        p._world_samples = lambda *a, **k: samples  # type: ignore[method-assign]
        caplog.clear()
        with caplog.at_level("INFO"):
            p._apply_world_frame(None)
        return p.report_fields()["summary"]["world"], caplog.text

    world, log = run("FAILED")
    assert world["confidence"] == "LOW" and "do not trust these metres" in world["note"]
    assert not any("(GOOD)" in str(world[k]) for k in ("scale", "up", "ground"))
    assert "Camera world: LOW" in log and "do not trust these metres" in log
    world, log = run("GOOD")
    assert world["confidence"] == "GOOD" and "note" not in world
    assert "Camera world: GOOD" in log and "The camera solve" not in log


PERSON = [(0.0, -4.0, 0.45, 1.8)]  # 1.8 m tall, 6 m in front of the cameras


def test_person_check_measures_height_and_leaves_the_world() -> None:
    solve, samples = _make(tilt=0.0, people=PERSON)
    off = compute_world(solve, samples)
    chk = compute_world(solve, samples, person="check")
    assert off is not None and chk is not None
    assert off.block.people is None
    np.testing.assert_allclose(chk.matrix, off.matrix)  # check never moves the world
    pp = chk.block.people
    assert pp is not None and pp["mode"] == "check"
    assert int(pp["measures"]) == len(samples)
    assert float(pp["height_m"]) == pytest.approx(1.8, rel=0.04)
    assert float(pp["camera_height_from_feet_m"]) == pytest.approx(CAM_H, rel=0.04)
    assert chk.block.ground_source == "floor plane"  # the floor wins


def test_person_ground_replaces_the_assumed_height() -> None:
    no_floor = [p for p in ROOM if p[0][1] != 1.0]
    solve, samples = _make(room=no_floor, tilt=0.0, people=PERSON)
    res = compute_world(solve, samples, person="ground", camera_height_m=1.6)
    assert res is not None
    w = res.block
    assert w.ground_source.startswith("person feet")
    assert w.ground_confidence == "GOOD"
    assert w.camera_height_m == pytest.approx(CAM_H, rel=0.04)
    out = apply_world(solve, res)
    ref = next(e for e in out.extrinsics if e.frame == w.ref_frame)
    assert ref.translation[1] == pytest.approx(w.camera_height_m, abs=1e-6)
    # too few people: the assumed height stays, with a note
    res2 = compute_world(solve, samples[:3], person="ground", camera_height_m=1.6)
    assert res2 is not None and res2.block.ground_confidence == "ASSUMED"
    assert any("world_person" in n for n in res2.block.notes)


def test_person_off_json_has_no_people_key() -> None:
    solve, samples = _make(people=PERSON)
    res = compute_world(solve, samples)
    assert res is not None
    assert '"people"' not in apply_world(solve, res).model_dump_json()
    res_chk = compute_world(solve, samples, person="check")
    assert res_chk is not None
    assert '"people"' in apply_world(solve, res_chk).model_dump_json()
    with pytest.raises(ValueError):
        compute_world(solve, samples, person="maybe")


def test_person_hidden_at_the_feet_is_not_measured() -> None:
    # A low card 2 m in front of the person hides their feet: occluded, not measured.
    solve, samples = _make(tilt=0.0, people=[*PERSON, (0.0, -2.0, 1.2, 0.5)])
    for s in samples:
        s.people = s.people[:1]  # only the person is a person; the card is just in front
    res = compute_world(solve, samples, person="check")
    assert res is not None and res.block.people is not None
    assert int(res.block.people["measures"]) == 0
    assert int(res.block.people["rejected_occluded"]) == len(samples)


def test_implausible_height_never_votes() -> None:
    solve, samples = _make(tilt=0.0, people=[(0.0, -4.0, 0.45, 2.9)])  # a 2.9 m "person"
    res = compute_world(solve, samples, person="check")
    assert res is not None and res.block.people is not None
    assert int(res.block.people["measures"]) == 0
    assert int(res.block.people["rejected_height"]) > 0
