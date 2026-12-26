# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""What a run read and which files it wrote, for the run report.

Two blocks of `RunReport`: `input` (how the plate was read, and the plate's
files) and `files` (the run's own files, as paths inside its version folder).
With them a later run can be added to this one (`core.earlier_run`).

No absolute path is written here: a shot folder can be moved.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class EarlierRunError(ValueError):
    """A pass cannot be added to that run; the message says why."""


class PlateFiles(BaseModel):
    """The plate's files for the run's frames, by name, size and date."""

    first: str = ""
    last: str = ""
    count: int = 0
    total_bytes: int = 0
    #: Date of the most recent file (ISO, UTC).
    newest: str = ""
    #: Checksum of the file names and sizes (not of the pixels).
    listing: str = ""


class RunInput(BaseModel):
    """How the passes read the plate."""

    display_transform: bool = False
    #: The colourspace the plate was read in ("" = pixels used as they are).
    colorspace_used: str = ""
    exposure_ev: float | None = None
    pixel_aspect: float | None = None
    desqueezed: bool = False
    plate_files: PlateFiles | None = None


class PassFiles(BaseModel):
    """One EXR sequence of the run."""

    label: str = ""
    pattern: str = ""  # inside the version folder: passes/<shot>_v001.utility.####.exr
    channels: list[str] = Field(default_factory=list)


class HeadFiles(BaseModel):
    """The head track's mesh and the camera it lines up with."""

    camera_nuke: str
    mesh: str  # the OBJ sequence: head/obj/<shot>_v001.head.####.obj
    made_by: str = ""


class RunFiles(BaseModel):
    """The run's files, as paths inside its version folder ("" = none)."""

    passes: list[PassFiles] = Field(default_factory=list)
    cryptomatte: str = ""
    camera: str = ""
    camera_nuke: str = ""
    points: str = ""
    points_colours: str = ""
    head: HeadFiles | None = None
    #: Who made the mattes and the masks, as the comp script says it.
    matte_engine: str = ""
    mask_detector: str = ""
    soft_masks: bool = False


def frame_file(pattern: str, frame: int) -> str:
    """`sh010.####.exr` / `sh010.%04d.exr` at a frame."""
    if "#" in pattern:
        return re.sub(r"#+", lambda m: f"{frame:0{len(m.group(0))}d}", pattern, count=1)
    m = re.search(r"%0?(\d*)d", pattern)
    if m:
        width = int(m.group(1)) if m.group(1) else 4
        return pattern[: m.start()] + f"{frame:0{width}d}" + pattern[m.end() :]
    return pattern


def plate_files(folder: Path, pattern: str, frame_range: tuple[int, int]) -> PlateFiles | None:
    """The plate's files on disk for these frames; None when one is missing."""
    first, last = int(frame_range[0]), int(frame_range[1])
    digest = hashlib.sha256()
    total, newest = 0, 0.0
    names = [frame_file(pattern, f) for f in range(first, last + 1)]
    for name in names:
        try:
            st = (Path(folder) / name).stat()
        except OSError:
            return None
        digest.update(f"{name}|{st.st_size}\n".encode())
        total += int(st.st_size)
        newest = max(newest, float(st.st_mtime))
    if not names:
        return None
    return PlateFiles(
        first=names[0],
        last=names[-1],
        count=len(names),
        total_bytes=total,
        newest=_dt.datetime.fromtimestamp(newest, _dt.UTC).isoformat(timespec="seconds"),
        listing=digest.hexdigest()[:16],
    )


def same_plate_files(a: PlateFiles, b: PlateFiles) -> bool:
    """Same names, sizes and date (2 s apart at most: file systems round it)."""
    if (a.listing, a.count, a.total_bytes) != (b.listing, b.count, b.total_bytes):
        return False
    try:
        da, db = _dt.datetime.fromisoformat(a.newest), _dt.datetime.fromisoformat(b.newest)
    except ValueError:
        return False
    return abs((da - db).total_seconds()) <= 2


def record_input(shot: Any, reader: Any, desqueezed: bool) -> RunInput:
    """The `input` block, once the reader is set up and the plate analysed."""
    transform = bool(shot.apply_display_transform)
    used = ""
    if transform:
        resolve = getattr(reader, "_resolve_colorspace", None)
        used = str(resolve()) if callable(resolve) else str(shot.colorspace)
    ev = shot.transform.computed_exposure_ev if transform else None
    return RunInput(
        display_transform=transform,
        colorspace_used=used,
        exposure_ev=None if ev is None else float(ev),
        pixel_aspect=float(shot.pixel_aspect),
        desqueezed=bool(desqueezed),
        plate_files=plate_files(Path(shot.folder), shot.sequence_pattern, shot.frame_range),
    )


__all__ = [
    "EarlierRunError",
    "PassFiles",
    "PlateFiles",
    "RunFiles",
    "RunInput",
    "frame_file",
    "plate_files",
    "record_input",
    "same_plate_files",
]
