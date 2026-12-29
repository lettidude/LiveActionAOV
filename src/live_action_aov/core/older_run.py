# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Runs made before the run report had its `input` and `files` blocks.

What is not in the report is read from the run's other files: its log says
whether the display transform was on, the EXR headers say which channels are
where, the camera file has the pixel aspect. A fact that is not there is
named in the refusal, never guessed.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path, PureWindowsPath
from typing import Any

from live_action_aov.core.output_layout import LOGS_DIR, frame_padding
from live_action_aov.core.run_record import (
    EarlierRunError,
    PassFiles,
    RunFiles,
    RunInput,
    frame_file,
)

_NEW_RUN = "Start a new run instead."
_PASSES = "passes"


def read_input(folder: Path, rep: Any) -> RunInput:
    """How an older run read its plate. `plate_files` stays None: see
    `check_plate_dates`."""
    used = str(rep.shot.colorspace or "auto")
    on = _display_transform(folder)
    if on is None:
        raise EarlierRunError(
            f"The log of {folder.name} is missing, so it cannot be told whether the display "
            f"transform was on. {_NEW_RUN}"
        )
    if on and used == "auto":  # off: the pixels are used as they are
        raise EarlierRunError(
            f"{folder.name} was made with the colourspace on auto, and its report does not say "
            f"which one was used. {_NEW_RUN}"
        )
    return RunInput(
        display_transform=on,
        colorspace_used=used if on else "",
        pixel_aspect=_pixel_aspect(folder, rep),
    )


def _display_transform(folder: Path) -> bool | None:
    """From the run's log, whole from start to end: with or without the step
    that measures the plate for the display transform. None = no such log."""
    found: set[bool] = set()
    for log in sorted((folder / LOGS_DIR).glob("submit_*.log")):
        try:
            text = log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "Resolving passes" in text and "Submit done" in text:  # a whole log
            found.add("Analysing plate exposure" in text)
    return found.pop() if len(found) == 1 else None


def _pixel_aspect(folder: Path, rep: Any) -> float | None:
    """From the camera file; None when there is none."""
    import json

    name = _inside(rep, "camera")
    if not name:
        return None
    try:
        data = json.loads((folder / name).read_text(encoding="utf-8"))
        return float(data["shot"]["pixel_aspect"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def check_plate_dates(folder: Path, rep: Any, shot: Any) -> None:
    """Without the plate's file list: the same plate folder, and no file in it
    newer than the run."""
    name = folder.name
    if Path(rep.shot.plate) != Path(shot.folder):
        raise EarlierRunError(
            f"{name} was made from the plate in {rep.shot.plate}, and this shot reads "
            f"{shot.folder}: it cannot be told if they are the same. {_NEW_RUN}"
        )
    try:
        started = _dt.datetime.fromisoformat(rep.started).timestamp()
    except ValueError:
        raise EarlierRunError(
            f"The report of {name} does not say when it ran. {_NEW_RUN}"
        ) from None
    a, b = rep.shot.frame_range
    for f in range(int(a), int(b) + 1):
        path = Path(shot.folder) / frame_file(shot.sequence_pattern, f)
        if path.stat().st_mtime >= started + 1:  # the report has whole seconds
            raise EarlierRunError(
                f"The plate has files newer than {name} ({path.name}), so it cannot be told if "
                f"they are the ones it used. {_NEW_RUN}"
            )


# ----------------------------------------------------------------------
# The run's files
# ----------------------------------------------------------------------


def find_files(folder: Path, rep: Any) -> RunFiles:
    """The `files` block of an older run: its EXR sequences from their names
    and headers, the rest from the report's list."""
    out = RunFiles(
        camera=_inside(rep, "camera"),
        camera_nuke=_inside(rep, "camera_nk"),
        points=_inside(rep, "camera_cloud_obj") or _inside(rep, "camera_points_obj"),
    )
    if _inside(rep, "camera_cloud_obj"):
        out.points_colours = _inside(rep, "camera_cloud_tex")
    crypto_only = False
    for path in _first_frames(folder, rep):
        names = _channels(path)
        inside = path.relative_to(folder)
        pattern = _pattern(folder, inside, rep)
        crypto = [c for c in names if c.lower().startswith("crypto")]
        rest = [c for c in names if c not in crypto]
        if crypto and not crypto_only:  # its own file wins over a shared one
            out.cryptomatte, crypto_only = pattern, not rest
        if rest:
            label = inside.parts[1] if len(inside.parts) > 2 else "all passes"
            out.passes.append(PassFiles(label=label, pattern=pattern, channels=rest))
    # What the report says was written has to be there: masks that are gone
    # must not read as "this shot has no objects".
    wrote = {c for p in rep.passes if p.status in ("ran", "fell_back") for c in p.channels}
    have = {c for p in out.passes for c in p.channels}
    masks_gone = any(c.startswith("mask") for c in wrote) and not (
        out.cryptomatte or any(c.startswith("mask") for c in have)
    )
    crypto_gone = any(c.lower().startswith("crypto") for c in wrote) and not out.cryptomatte
    if masks_gone or crypto_gone or (wrote and not have and not out.cryptomatte):
        raise EarlierRunError(
            f"{folder.name} is not complete: some of its EXRs are gone. {_NEW_RUN}"
        )
    _matte_labels(rep, out)
    return out


def _inside(rep: Any, key: str) -> str:
    """A file of the report's list as a path inside the version folder (the
    report has it as it was on the day, the folder may have moved since)."""
    path = rep.sidecars.get(key, "")
    if not path:
        return ""
    try:
        return PureWindowsPath(path).relative_to(PureWindowsPath(rep.shot.output_dir)).as_posix()
    except ValueError:
        return ""


def _number(rep: Any, frame: int) -> str:
    return f"{int(frame):0{frame_padding(rep.shot.pattern)}d}"


def _first_frames(folder: Path, rep: Any) -> list[Path]:
    """One file per EXR sequence. The trackers' small copy is left out."""
    number = _number(rep, rep.shot.frame_range[0])
    return [
        p
        for p in sorted((folder / _PASSES).rglob("*.exr"))
        if number in p.name
        and p.relative_to(folder).parts[1] != "tracker"
        and _pattern(folder, p.relative_to(folder), rep)
    ]


def _pattern(folder: Path, inside: Path, rep: Any) -> str:
    """`passes/sh_v001.utility.####.exr` from its first frame's file: the
    frame number is the one that also leads to the last frame's file."""
    first, last = (_number(rep, f) for f in rep.shot.frame_range)
    name, at = inside.name, inside.name.rfind(first)
    while at >= 0:
        head, tail = name[:at], name[at + len(first) :]
        if not (head[-1:].isdigit() or tail[:1].isdigit()):
            if (folder / inside.parent / f"{head}{last}{tail}").is_file():
                return (inside.parent / f"{head}{'#' * len(first)}{tail}").as_posix()
        at = name.rfind(first, 0, at)
    return ""


def _channels(path: Path) -> list[str]:
    import OpenImageIO as oiio

    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        oiio.geterror()
        raise EarlierRunError(f"{path.name} cannot be read. {_NEW_RUN}")
    try:
        return list(inp.spec().channelnames)
    finally:
        inp.close()


def _matte_labels(rep: Any, out: RunFiles) -> None:
    """Who made the mattes, for the comp script's labels."""
    from live_action_aov.core.registry import get_registry
    from live_action_aov.io.writers.nuke_comp import engine_name, matte_engine_label

    for p in rep.passes:
        if p.status not in ("ran", "fell_back"):
            continue
        try:
            provides = set(get_registry().get_pass(p.name).provides_artifacts or ())
        except KeyError:
            continue
        if "matte_heroes" in provides and "matte.r" in p.channels:
            out.matte_engine = matte_engine_label(
                p.name,
                p.engine,
                str(p.extra.get("mode", "")),
                partial=any(f.partial for f in p.fallbacks),
            )
            out.soft_masks = any(c.startswith("mask.") for c in p.channels)
        if "sam3_hard_masks" in provides:
            out.mask_detector = engine_name(p.engine or p.name)


__all__ = ["check_plate_dates", "find_files", "read_input"]
