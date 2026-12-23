# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""The head track's geometry files: OBJ sequence, Nuke camera, and the mesh
hand-over for the USD the worker writes.

Everything is in camera space, metres, Y up, the camera looking down -Z from
the origin: load the mesh with the plate camera written next to it and it
sits on the plate, no camera solve needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

HAPERTURE_MM = 24.576  # Nuke's default film back: only the ratio matters


@dataclass(frozen=True)
class PlateCamera:
    """The fitted lens on the full plate (square pixels)."""

    focal_mm: float
    haperture_mm: float
    vaperture_mm: float
    offset_x_mm: float  # film-back offset, + = right
    offset_y_mm: float  # + = up

    @property
    def win_translate(self) -> tuple[float, float]:
        """Nuke's window translate, in halves of the film back's width."""
        half = self.haperture_mm / 2.0
        return -self.offset_x_mm / half, -self.offset_y_mm / half


def plate_camera(
    fx: float,
    fy: float,
    centre: tuple[float, float],
    size: tuple[float, float],
    haperture_mm: float = HAPERTURE_MM,
) -> PlateCamera:
    """`fx`, `fy` and the optical centre in pixels of a full plate of `size`."""
    w, h = size
    mm = haperture_mm / w
    return PlateCamera(
        focal_mm=fx * mm,
        haperture_mm=haperture_mm,
        # One focal for both axes: a lens with fy != fx goes into the film back.
        vaperture_mm=h * mm * fx / fy,
        # The film's centre seen from the optical axis: where the picture's
        # centre is, x right and y up.
        offset_x_mm=(w / 2.0 - centre[0]) * mm,
        offset_y_mm=(centre[1] - h / 2.0) * mm * fx / fy,
    )


def nuke_camera(cam: PlateCamera, name: str = "head_camera", x: int = 0, y: int = 0) -> str:
    tx, ty = cam.win_translate
    return (
        "Camera2 {\n inputs 0\n"
        f" focal {cam.focal_mm:.6f}\n haperture {cam.haperture_mm:.6f}\n"
        f" vaperture {cam.vaperture_mm:.6f}\n near 0.01\n far 1000\n"
        f" win_translate {{{tx + 0.0:.6f} {ty + 0.0:.6f}}}\n name {name}\n"
        f" xpos {x}\n ypos {y}\n}}\n"
    )


def shared_uvs(quad_uvs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-corner UVs (Q, 4, 2) as (unique (N, 2), index (Q, 4))."""
    flat = np.asarray(quad_uvs, np.float32).reshape(-1, 2)
    uv, idx = np.unique(np.round(flat, 6), axis=0, return_inverse=True)
    return uv, np.asarray(idx).reshape(-1, 4).astype(np.int32)


class ObjSequence:
    """One OBJ per frame; the topology text is built once."""

    def __init__(self, quads: np.ndarray, uv: np.ndarray, uv_idx: np.ndarray) -> None:
        self._vt = "".join(f"vt {u:.6f} {v:.6f}\n" for u, v in uv.tolist())
        corners = np.stack([quads + 1, uv_idx + 1], -1).reshape(-1, 8).tolist()
        self._f = "".join(
            "f " + " ".join(f"{a}/{b}" for a, b in zip(c[::2], c[1::2], strict=True)) + "\n"
            for c in corners
        )

    def write(self, path: Path, points: np.ndarray) -> Path:
        v = "".join(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in points.tolist())
        path.write_text(
            "# LiveActionAOV head track: camera space, Y up, -Z forward, metres\n"
            + v
            + self._vt
            + self._f,
            encoding="ascii",
            newline="\n",
        )
        return path


__all__ = [
    "HAPERTURE_MM",
    "ObjSequence",
    "PlateCamera",
    "nuke_camera",
    "plate_camera",
    "shared_uvs",
]
