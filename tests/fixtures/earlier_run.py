"""Three small CPU passes that write what the real ones write (object masks +
Cryptomatte, a solved camera, a 3D background), to run a shot and then add a
pass to it. The fake background paints the masks it was given into
`splat.R`, so a test can compare what a pass read from disk with what it read
in memory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

import live_action_aov
from live_action_aov.core.job import Job, PassConfig, Shot
from live_action_aov.core.output_layout import file_name, sub_dir
from live_action_aov.core.pass_base import ChannelSpec
from live_action_aov.io.camera_schema import (
    BackendInfo,
    CameraSolve,
    Extrinsic,
    Intrinsics,
    Quality,
    ShotRef,
)
from live_action_aov.io.channels import CRYPTOMATTE_TYPENAME
from live_action_aov.io.cryptomatte import encode, header_metadata, name_to_id
from live_action_aov.passes.matte.cryptomatte import CryptomattePass
from live_action_aov.passes.scene.gsplat_splat import GsplatSplatPass, _frame_mask, _object_masks

W, H, N = 96, 54, 4


def _objects(frame: int, h: int, w: int) -> dict[str, np.ndarray]:
    """A person, their hand (a part, inside the person) and a bag."""
    yy, xx = np.mgrid[0:h, 0:w]
    cx = w * (0.3 + 0.02 * frame)
    person = ((xx - cx) / (0.12 * w)) ** 2 + ((yy - h * 0.5) / (0.4 * h)) ** 2 < 1
    hand = ((xx - cx) / (0.05 * w)) ** 2 + ((yy - h * 0.6) / (0.1 * h)) ** 2 < 1
    bag = (xx > w * 0.7) & (xx < w * 0.8) & (yy > h * 0.6)
    return {"person": person, "person_hand": hand, "bag": bag}


def _set_dressing(h: int, w: int) -> dict[str, np.ndarray]:
    """A tree SAM found and a wall the user drew by hand."""
    _yy, xx = np.mgrid[0:h, 0:w]
    return {"tree": xx > w * 0.85, "wall": (xx > w * 0.55) & (xx < w * 0.65)}


class FakeMatte(CryptomattePass):
    """Masks + Cryptomatte. Param `crypto` False: `mask.<name>` instead;
    `scenery` True: a tree and a hand-drawn wall too, and the report says so."""

    name = "t_matte"
    requires_artifacts: list[str] = []
    provides_artifacts = ["sam3_hard_masks", "cryptomatte_header"]
    DEFAULT_PARAMS: dict[str, Any] = {}

    def ingest_artifacts(self, artifacts: dict[str, dict[int, Any]]) -> None:
        pass

    def run_shot(self, reader: Any, frame_range: tuple[int, int]) -> dict[int, dict[str, Any]]:
        h, w = reader.read_frame(frame_range[0])[0].shape[:2]
        frames = list(range(frame_range[0], frame_range[1] + 1))
        extra = _set_dressing(h, w) if self.params.get("scenery") else {}
        objs = {f: {**_objects(f, h, w), **extra} for f in frames}
        self._hard = {
            i: {
                "label": name,
                "frames": frames,
                "stack": np.stack([objs[f][name] for f in frames]).astype(np.uint8),
                "from_click": name == "wall",
            }
            for i, name in enumerate(objs[frames[0]], start=1)
        }
        self._first = frames[0]
        self._manifest: dict[str, str] = {}
        out: dict[int, dict[str, Any]] = {}
        for f in frames:
            layers = {n: m.astype(np.float32) for n, m in objs[f].items()}
            if self.params.get("crypto", True):
                out[f], self._manifest = encode(list(layers.items()), typename=CRYPTOMATTE_TYPENAME)
            else:
                out[f] = {f"mask.{n}": m for n, m in layers.items()}
        return out

    def emit_artifacts(self) -> dict[str, dict[int, Any]]:
        out: dict[str, dict[int, Any]] = {"sam3_hard_masks": {self._first: self._hard}}
        if self._manifest:
            out["cryptomatte_header"] = {0: header_metadata(CRYPTOMATTE_TYPENAME, self._manifest)}
        return out

    def report_fields(self) -> dict[str, Any]:
        if not self.params.get("scenery"):
            return {}
        return {
            "objects": [
                {
                    "id": i,
                    "name": t["label"],
                    "crypto_id": name_to_id(t["label"])[1],
                    "from_click": t["label"] == "wall",
                    "parent": None,
                }
                for i, t in self._hard.items()
            ]
        }


class FakeCamera(CryptomattePass):
    """Params `mapper`, `verdict`, `skip` (frames without a pose)."""

    name = "t_camera"
    requires_artifacts: list[str] = []
    provides_artifacts = ["camera_solve"]
    produces_channels: list[ChannelSpec] = []

    def ingest_artifacts(self, artifacts: dict[str, dict[int, Any]]) -> None:
        pass

    def run_shot(self, reader: Any, frame_range: tuple[int, int]) -> dict[int, dict[str, Any]]:
        h, w = reader.read_frame(frame_range[0])[0].shape[:2]
        skip = self.params.get("skip", [])
        frames = [f for f in range(frame_range[0], frame_range[1] + 1) if f not in skip]
        self._solve = CameraSolve(
            backend=BackendInfo(
                name="t", version="1", mapper=self.params.get("mapper", "incremental")
            ),
            intrinsics=Intrinsics(
                fx_px=100.1, fy_px=100.1, cx_px=w / 2, cy_px=h / 2, width_px=w, height_px=h
            ),
            extrinsics=[
                Extrinsic(
                    frame=f,
                    translation=(0.1 * f, 1 / 3, 0.0),
                    rotation_euler_zxy_deg=(0.0, 0.0, 0.0),
                    rotation_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                )
                for f in frames
            ],
            quality=Quality(verdict=self.params.get("verdict", "GOOD")),
        )
        return {}

    def emit_artifacts(self) -> dict[str, dict[int, Any]]:
        return {"camera_solve": {self._solve.extrinsics[0].frame: self._solve}}

    def emit_sidecars(self, shot: Any) -> dict[str, Any]:
        out = sub_dir(shot, "camera")
        js, nk = out / file_name(shot, "camera", "json"), out / file_name(shot, "camera", "nk")
        obj = out / file_name(shot, "points", "obj")
        self._solve.shot = ShotRef(name=shot.name, pixel_aspect=float(shot.pixel_aspect))
        js.write_text(self._solve.model_dump_json(indent=2), encoding="utf-8")
        nk.write_text("Camera2 {\n inputs 0\n name Camera_t\n}\n", encoding="utf-8")
        obj.write_text("v 0 0 0\n", encoding="utf-8")
        return {"camera": js, "camera_nk": nk, "camera_points_obj": obj}


class FakeSplat(GsplatSplatPass):
    """The background pass with the training taken out."""

    seen: dict[str, Any] = {}

    @classmethod
    def missing_setup(cls, params: dict[str, Any] | None = None) -> str:
        return ""

    def run_shot(self, reader: Any, frame_range: tuple[int, int]) -> dict[int, dict[str, Any]]:
        h, w = reader.read_frame(frame_range[0])[0].shape[:2]
        tracks = _object_masks(self._hard_masks, self.params)
        type(self).seen = {"solve": self._solve.model_dump_json(), "tracks": len(tracks)}
        out: dict[int, dict[str, Any]] = {}
        for e in self._solve.extrinsics:
            keep = _frame_mask(tracks, e.frame, (h, w), self.params).astype(np.float32)
            plate = reader.read_frame(e.frame)[0][..., 1].astype(np.float32)
            one = np.ones((h, w), np.float32)
            out[e.frame] = {
                "splat.R": 1.0 - keep,
                "splat.G": plate,
                "splat.B": one * e.translation[0],
                "splat.A": one,
                "splat.Z": one,
            }
        return out

    def emit_sidecars(self, shot: Any) -> dict[str, Any]:
        return {}

    def emit_artifacts(self) -> dict[str, dict[int, Any]]:
        return {}

    def report_fields(self) -> dict[str, Any]:
        return {}


class FakeWindowed(FakeMatte):
    """A pass that may run in windows, so a long clip does."""

    name = "t_windowed"
    provides_artifacts: list[str] = []
    window_safe = True

    def run_shot(self, reader: Any, frame_range: tuple[int, int]) -> dict[int, dict[str, Any]]:
        h, w = reader.read_frame(frame_range[0])[0].shape[:2]
        return {
            f: {"Z": np.full((h, w), float(f), np.float32)}
            for f in range(frame_range[0], frame_range[1] + 1)
        }

    def emit_artifacts(self) -> dict[str, dict[int, Any]]:
        return {}


PASSES: dict[str, type] = {
    "t_windowed": FakeWindowed,
    "t_matte": FakeMatte,
    "t_camera": FakeCamera,
    "splat_gsplat": FakeSplat,
}


def make_shot(plate: Path, version: Path, **over: Any) -> Shot:
    kw: dict[str, Any] = {
        "name": "sh",
        "folder": plate,
        "output_dir": version,
        "sequence_pattern": "test_plate.####.exr",
        "frame_range": (1, N),
        "resolution": (W, H),
        "colorspace": "acescg",
        "apply_display_transform": True,
        **over,
    }
    return Shot(**kw)


def first_run(
    plate: Path,
    version: Path,
    passes: tuple[str, ...] = ("t_matte", "t_camera"),
    params: dict[str, dict[str, Any]] | None = None,
    **over: Any,
) -> Shot:
    """A run of its own."""
    shot = make_shot(plate, version, **over)
    configs = [PassConfig(name=p, params=dict((params or {}).get(p, {}))) for p in passes]
    live_action_aov.run(Job(shot=shot, passes=configs))
    return shot


def make_older(version: Path) -> None:
    """Turn a run into one of 0.13.0: the same files, a report without the
    blocks that came later."""
    import json

    path = next((version / "logs").glob("*.run_report.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("input", "files", "adds_to"):
        data.pop(key)
    path.write_text(json.dumps(data), encoding="utf-8")


def add_run(
    plate: Path, version: Path, to: Path, params: dict[str, Any] | None = None, **over: Any
) -> Shot:
    """The 3D background added to the run in `to`."""
    shot = make_shot(plate, version, add_to=to, **{"colorspace": "auto", **over})
    live_action_aov.run(
        Job(shot=shot, passes=[PassConfig(name="splat_gsplat", params=params or {})])
    )
    return shot
