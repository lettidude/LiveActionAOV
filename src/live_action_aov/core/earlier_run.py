# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Add a pass to a run that already exists.

`Shot.add_to` names an earlier version folder of the shot. The new run gets
its own `v###` with only the new pass; what that pass needs from others (the
camera, the object masks) is read back from the earlier run's files, and the
comp script reads both versions. The earlier run is only ever read.

A run made on top of another says so in its report (`adds_to`), so versions
chain: v005 on v004 on v003. For every channel the newest version wins.

Everything here refuses with an `EarlierRunError`, one or two sentences an
artist can act on, before any model loads. An older run whose report lacks
the `input` and `files` blocks gets them from its other files
(`core.older_run`); a fact that is nowhere is named, never guessed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from live_action_aov.core import older_run
from live_action_aov.core.output_layout import LOGS_DIR, version_dirs
from live_action_aov.core.run_record import (
    EarlierRunError,
    HeadFiles,
    PassFiles,
    frame_file,
    plate_files,
    same_plate_files,
)
from live_action_aov.core.run_report import REPORT_SUFFIX, RunReport, load_report

#: Passes that can be added to an earlier run, and how the artist calls them.
ADDABLE: dict[str, str] = {"splat_gsplat": "3D background"}

_NEW_RUN = "Start a new run instead."


@dataclass
class EarlierRun:
    """One version folder with its report, and the versions it was added to."""

    folder: Path
    report: RunReport
    base: EarlierRun | None = None

    @property
    def label(self) -> str:
        return self.folder.name

    def chain(self) -> list[EarlierRun]:
        """This run, then the ones under it (newest first)."""
        out: list[EarlierRun] = []
        run: EarlierRun | None = self
        while run is not None:
            out.append(run)
            run = run.base
        return out

    def path(self, inside: str) -> Path:
        return self.folder / PurePosixPath(inside)


# ----------------------------------------------------------------------
# Find and open
# ----------------------------------------------------------------------


def report_file(folder: Path) -> Path | None:
    """The run report of a version folder, or None."""
    found = sorted((Path(folder) / LOGS_DIR).glob(f"*{REPORT_SUFFIX}"))
    return found[0] if found else None


def open_run(folder: Path, _seen: tuple[Path, ...] = ()) -> EarlierRun:
    """The run in `folder`, with every run it adds to. Refuses one that did
    not finish or does not say what it was made from."""
    folder = Path(folder)
    name = folder.name
    if not folder.is_dir():
        if _seen:
            raise EarlierRunError(
                f"{_seen[-1].name} adds to {name}, and {name} is not next to it any more. "
                f"Put it back, or start a new run."
            )
        raise EarlierRunError(f"There is no {name} for this shot.")
    if folder in _seen:
        raise EarlierRunError(f"{name} adds to itself: its run report is damaged. {_NEW_RUN}")
    path = report_file(folder)
    if path is None:
        raise EarlierRunError(f"{name} has no run report, so it cannot be checked. {_NEW_RUN}")
    try:
        rep = load_report(path)
    except Exception:
        raise EarlierRunError(f"The run report of {name} cannot be read. {_NEW_RUN}") from None
    if rep.status != "done":
        raise EarlierRunError(f"{name} did not finish. {_NEW_RUN}")
    if rep.input is None:
        rep.input = older_run.read_input(folder, rep)
    if rep.files is None:
        rep.files = older_run.find_files(folder, rep)
    base = open_run(folder.parent / rep.adds_to, (*_seen, folder)) if rep.adds_to else None
    return EarlierRun(folder, rep, base)


@dataclass(frozen=True)
class RunChoice:
    """One line of the "Start from" menu."""

    label: str  # v003
    when: str  # local time, "24 Dec, 14:10"
    problem: str = ""  # why it cannot be added to ("" = it can)
    run: EarlierRun | None = field(default=None, compare=False)


def run_choices(shot_root: Path | None) -> list[RunChoice]:
    """The shot's finished runs, newest first. Runs that did not finish or
    have no report are left out; one that cannot be added to is listed with
    the reason."""
    out: list[RunChoice] = []
    for d in version_dirs(Path(shot_root)) if shot_root is not None else []:
        path = report_file(d)
        if path is None:
            continue
        try:
            rep = load_report(path)
        except Exception:
            continue
        if rep.status != "done":
            continue
        try:
            out.append(RunChoice(d.name, _local_time(rep.finished), run=open_run(d)))
        except EarlierRunError as e:
            out.append(RunChoice(d.name, _local_time(rep.finished), problem=str(e)))
    return out


def done_passes(run: EarlierRun) -> tuple[str, ...]:
    """Plugin names of the passes that worked in this run and its bases."""
    out: list[str] = []
    for r in run.chain():
        for p in r.report.passes:
            if p.status in ("ran", "fell_back") and p.name not in out:
                out.append(p.name)
    return tuple(out)


def _local_time(iso: str) -> str:
    import datetime as dt

    try:
        t = dt.datetime.fromisoformat(iso).astimezone()
    except ValueError:
        return ""
    return f"{t.day} {t:%b}, {t:%H:%M}"


# ----------------------------------------------------------------------
# Compare
# ----------------------------------------------------------------------


def _frames(r: tuple[int, int]) -> str:
    return f"frames {r[0]}-{r[1]}"


def _proxy(v: int | None) -> str:
    return f"a {v} px proxy" if v else "the full plate"


def _crop(v: tuple[int, int, int, int] | None) -> str:
    return "the whole frame" if v is None else f"a {v[2]} x {v[3]} crop at ({v[0]}, {v[1]})"


def _transform(on: bool) -> str:
    return "with the display transform" if on else "without the display transform"


def differences(run: EarlierRun, shot: Any) -> list[tuple[str, str]]:
    """[(what the run was made with, what the shot is set to)] for every
    setting that differs and that the 3D background depends on: exposure does
    not reach it. An `auto` colourspace is not compared: `take_settings`
    fills it in."""
    s, inp = run.report.shot, run.report.input
    assert inp is not None
    out: list[tuple[str, str]] = []
    if tuple(s.frame_range) != tuple(shot.frame_range):
        out.append((_frames(s.frame_range), _frames(shot.frame_range)))
    if s.crop != shot.crop:
        out.append((_crop(s.crop), _crop(shot.crop)))
    if (s.proxy_long_edge or None) != (shot.proxy_long_edge or None):
        out.append((_proxy(s.proxy_long_edge), _proxy(shot.proxy_long_edge)))
    if inp.display_transform != bool(shot.apply_display_transform):
        out.append((_transform(inp.display_transform), _transform(shot.apply_display_transform)))
    elif inp.display_transform:
        cs = str(shot.colorspace or "auto")
        if cs != "auto" and cs != inp.colorspace_used:
            out.append((f"colourspace {inp.colorspace_used}", f"colourspace {cs}"))
    if inp.pixel_aspect is not None and abs(inp.pixel_aspect - float(shot.pixel_aspect)) > 1e-4:
        out.append(
            (f"pixel aspect {inp.pixel_aspect:g}", f"pixel aspect {float(shot.pixel_aspect):g}")
        )
    return out


def difference_message(run: EarlierRun, shot: Any) -> str:
    """One sentence for the artist, "" when the settings are the same."""
    diff = differences(run, shot)
    if not diff:
        return ""
    was, now = ", ".join(d[0] for d in diff), ", ".join(d[1] for d in diff)
    return (
        f"{run.label} was made with {was}; this shot is now set to {now}. "
        f"Go back to {run.label}'s settings, or start a new run."
    )


def check_plate(run: EarlierRun, shot: Any) -> None:
    """The plate on disk is the one the earlier run read."""
    s, inp = run.report.shot, run.report.input
    assert inp is not None
    if s.pattern != shot.sequence_pattern or tuple(s.resolution) != tuple(shot.resolution):
        raise EarlierRunError(
            f"{run.label} was made from another plate ({s.pattern}, "
            f"{s.resolution[0]}x{s.resolution[1]}). {_NEW_RUN}"
        )
    now = plate_files(Path(shot.folder), shot.sequence_pattern, s.frame_range)
    if now is None:
        raise EarlierRunError(f"Some plate frames that {run.label} used are missing.")
    if inp.plate_files is None:
        older_run.check_plate_dates(run.folder, run.report, shot)
    elif not same_plate_files(now, inp.plate_files):
        raise EarlierRunError(f"The plate files have changed since {run.label}. {_NEW_RUN}")


def weaker_plate_check(run: EarlierRun) -> str:
    """One line for the artist when the plate can only be checked by date."""
    assert run.report.input is not None
    if run.report.input.plate_files is not None:
        return ""
    return f"{run.label} is an older run: its plate files are checked by date only."


def take_settings(run: EarlierRun, shot: Any) -> None:
    """Fill what the shot leaves on auto with what the earlier run used."""
    inp = run.report.input
    assert inp is not None
    if not inp.display_transform:
        return
    if str(shot.colorspace or "auto") == "auto":
        shot.colorspace = inp.colorspace_used
    if shot.transform.manual_exposure_ev is None and inp.exposure_ev is not None:
        shot.transform.manual_exposure_ev = inp.exposure_ev


# ----------------------------------------------------------------------
# Read back
# ----------------------------------------------------------------------


class DiskMasks:
    """An earlier run's object masks, all objects together, read one frame at
    a time: `stack[i]` is frame `frames[i]` (H, W uint8). A pixel is masked
    when the objects cover at least half of it."""

    def __init__(
        self,
        run: EarlierRun,
        pattern: str,
        channels: list[str],
        frames: list[int],
        add_up: bool,
        leave_out: Sequence[int] = (),
    ) -> None:
        self.run, self.pattern, self.frames = run, pattern, frames
        # Cryptomatte ids of objects that are not masked: then the id channels
        # are read too, in the order of their coverage.
        self.leave_out = np.array(list(leave_out), np.uint32)
        self.n = len(channels)
        self.channels = channels + ([_id_channel(c) for c in channels] if leave_out else [])
        # Cryptomatte shares a pixel out between its objects; masks do not.
        self.add_up = add_up

    def __len__(self) -> int:
        return len(self.frames)

    def file(self, frame: int) -> Path:
        return self.run.path(frame_file(self.pattern, frame))

    def __getitem__(self, i: int) -> np.ndarray:
        cover = read_channels(self.file(self.frames[i]), self.channels)
        if len(self.leave_out):
            ids = [np.ascontiguousarray(c).view(np.uint32) for c in cover[self.n :]]
            cover = [
                np.where(np.isin(i, self.leave_out), 0.0, c)
                for i, c in zip(ids, cover[: self.n], strict=True)
            ]
        total = np.sum(cover, axis=0) if self.add_up else np.max(cover, axis=0)
        # Half covered, with room for the rounding of a sum.
        return np.asarray(total >= 0.5 - 1e-4, np.uint8)


def read_channels(path: Path, names: list[str]) -> list[np.ndarray]:
    """These channels of one EXR, float32. Refuses a file that lacks one."""
    import OpenImageIO as oiio

    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        oiio.geterror()
        raise EarlierRunError(f"{path.name} cannot be read. {_NEW_RUN}")
    try:
        spec = inp.spec()
        have = list(spec.channelnames)
        missing = [n for n in names if n not in have]
        if missing:
            raise EarlierRunError(f"{path.name} has no {', '.join(missing)}. {_NEW_RUN}")
        idx = [have.index(n) for n in names]
        a, b = min(idx), max(idx) + 1
        px = inp.read_image(0, 0, a, b, oiio.FLOAT)
        if px is None:
            raise EarlierRunError(f"{path.name} cannot be read. {_NEW_RUN}")
        arr = np.asarray(px, np.float32).reshape(spec.height, spec.width, b - a)
        return [arr[..., i - a] for i in idx]
    finally:
        inp.close()


def _crypto_coverage() -> list[str]:
    """The coverage channels of our Cryptomatte, every rank."""
    from live_action_aov.io.channels import CRYPTOMATTE_CHANNELS, CRYPTOMATTE_TYPENAME

    return [
        c
        for c in CRYPTOMATTE_CHANNELS
        if c.rsplit(".", 1)[-1] in ("G", "A") and not c.startswith(f"{CRYPTOMATTE_TYPENAME}.")
    ]


def _id_channel(coverage: str) -> str:
    """`CryptoObject00.G` -> `CryptoObject00.R`, `.A` -> `.B`."""
    return coverage[:-1] + {"G": "R", "A": "B"}[coverage[-1]]


def _scenery(run: EarlierRun, keep: Any) -> tuple[list[Any], list[Any]] | None:
    """The objects of `run` that stay in the background and the others, from
    its report. None: the report does not say what the objects are."""
    from live_action_aov.passes.matte.rank import kept_in_background

    found = [o for p in run.report.passes if p.status in ("ran", "fell_back") for o in p.objects]
    objects = {int(o.id): o for o in found if getattr(o, "crypto_id", "")}
    if not objects:
        return None
    facts = {
        i: {
            "label": o.name,
            "from_click": getattr(o, "from_click", None),
            "parent": getattr(o, "parent", None),
        }
        for i, o in objects.items()
    }
    kept = kept_in_background(facts, keep)
    return [objects[i] for i in kept], [o for i, o in objects.items() if i not in kept]


def load_masks(run: EarlierRun, keep: Any = None) -> tuple[dict[int, dict[str, Any]], str]:
    """(the object masks as the passes take them, a note for the artist).

    From the newest version that has any: its Cryptomatte, else its
    `mask.<name>` channels. No objects at all: ({}, ""). `keep` = the pass's
    `keep_labels`: these objects stay in the background."""
    from live_action_aov.io.channels import mask_channel

    for r in run.chain():
        files = r.report.files
        assert files is not None
        a, b = r.report.shot.frame_range
        frames = list(range(int(a), int(b) + 1))
        note = ""
        split = _scenery(r, keep) if keep else ([], [])
        stay, cut = split or ([], [])
        if files.cryptomatte:
            ids = [int(o.crypto_id, 16) for o in stay]
            stack = DiskMasks(r, files.cryptomatte, _crypto_coverage(), frames, True, ids)
        else:
            found = next(
                (
                    (p, m)
                    for p in files.passes
                    if (m := [c for c in p.channels if c.startswith("mask.")])
                ),
                None,
            )
            if found is None:
                continue
            gone = {mask_channel(o.name) for o in stay} - {mask_channel(o.name) for o in cut}
            channels = [c for c in found[1] if c not in gone]
            if not channels:
                return {}, f"{r.label} has masks of scenery only: nothing is cut out."
            stack = DiskMasks(r, found[0].pattern, channels, frames, add_up=False)
            if files.soft_masks:
                note = (
                    f"{r.label} has soft masks and no Cryptomatte: the objects are cut out "
                    "at half their edge."
                )
        if split is None:
            old = (
                f"{r.label} does not say which objects are scenery: trees and buildings that "
                "have a mask are cut out of the 3D background too."
            )
            note = f"{note} {old}".strip()
        missing = [f for f in frames if not stack.file(f).is_file()]
        if missing:
            raise EarlierRunError(
                f"{r.label} is not complete: the masks of frame {missing[0]} are missing. {_NEW_RUN}"
            )
        read_channels(stack.file(frames[0]), stack.channels)  # fails now, not mid-run
        return {1: {"label": "objects", "frames": frames, "stack": stack}}, note
    return {}, ""


def load_camera(run: EarlierRun) -> Any:
    """The camera solve of the newest version that has one, or None."""
    from live_action_aov.io.camera_schema import CameraSolve

    for r in run.chain():
        assert r.report.files is not None
        if not r.report.files.camera:
            continue
        path = r.path(r.report.files.camera)
        if not path.is_file():
            raise EarlierRunError(f"The camera file of {r.label} is missing. {_NEW_RUN}")
        try:
            return CameraSolve.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError:
            raise EarlierRunError(f"The camera of {r.label} cannot be read. {_NEW_RUN}") from None
    return None


def _check_camera(run: EarlierRun, solve: Any, notes: list[str]) -> None:
    """Can a 3D background be made with this camera?"""
    if solve is None or not solve.extrinsics:
        raise EarlierRunError(
            f"The 3D background needs the camera, and {run.label} has none. {_NEW_RUN}"
        )
    if solve.backend.mapper == "nodal" or solve.quality.nodal is True:
        raise EarlierRunError(
            f"The camera in {run.label} only turns on the spot, so there is no 3D background to "
            "build from it."
        )
    if solve.quality.verdict == "FAILED":
        raise EarlierRunError(
            f"The camera in {run.label} failed its check, so it cannot make a 3D background."
        )
    if solve.quality.verdict != "GOOD":
        notes.append(f"The camera in {run.label} is {solve.quality.verdict or 'not checked'}.")


@dataclass
class Borrowed:
    """What a new run takes from an earlier one."""

    run: EarlierRun
    artifacts: dict[str, dict[int, Any]]
    notes: list[str]


def prepare(shot: Any, passes: list[Any]) -> Borrowed:
    """Open `shot.add_to`, compare, and read back what `passes` (the job's
    `PassConfig`s) need. Raises `EarlierRunError` before anything is computed."""
    folder = Path(shot.add_to)
    out = Path(shot.output_dir) if shot.output_dir is not None else None
    if out is None or out.parent != folder.parent or out == folder:
        raise EarlierRunError(
            f"The new version has to be next to {folder.name}, in the same shot folder."
        )
    wrong = [p.name for p in passes if p.name not in ADDABLE]
    if wrong or not passes:
        can = ", ".join(ADDABLE.values())
        raise EarlierRunError(
            f"{', '.join(wrong) or 'Nothing'} cannot be added to an earlier run yet "
            f"(only: {can}). {_NEW_RUN}"
        )
    if any(p.params.get("mask_labels") for p in passes):
        raise EarlierRunError(
            f"`mask_labels` needs the objects one by one, and an earlier run gives them all "
            f"together. Leave it out, or {_NEW_RUN[0].lower()}{_NEW_RUN[1:]}"
        )
    run = open_run(folder)
    check_plate(run, shot)
    message = difference_message(run, shot)
    if message:
        raise EarlierRunError(message)
    take_settings(run, shot)
    notes: list[str] = []
    solve = load_camera(run)
    _check_camera(run, solve, notes)
    assert run.report.input is not None
    if run.report.input.pixel_aspect is None:
        raise EarlierRunError(
            f"The camera file of {run.label} does not say the pixel aspect of the plate. {_NEW_RUN}"
        )
    if weaker_plate_check(run):
        notes.append(weaker_plate_check(run))
    masks, note = load_masks(
        run, next((k for p in passes if (k := p.params.get("keep_labels"))), None)
    )
    if note:
        notes.append(note)
    elif not masks:
        notes.append(f"{run.label} has no object masks: people stay in the 3D background.")
    if run.report.shot.proxy_long_edge:
        notes.append(f"{run.label} ran on a proxy: the edge of its masks can be a pixel off.")
    first = int(shot.frame_range[0])
    artifacts: dict[str, dict[int, Any]] = {"camera_solve": {solve.extrinsics[0].frame: solve}}
    if masks:
        artifacts["sam3_hard_masks"] = {first: masks}
    return Borrowed(run, artifacts, notes)


def fill_empty_frames(
    per_frame: dict[int, dict[str, np.ndarray]], frame_range: tuple[int, int]
) -> list[int]:
    """Frames the new pass left out (no camera there) get its channels at 0,
    so the sequence has no hole. Returns those frames."""
    sample = next((c for c in per_frame.values() if c), None)
    if sample is None:
        return []
    empty = [f for f in range(frame_range[0], frame_range[1] + 1) if not per_frame.get(f)]
    for f in empty:
        per_frame[f] = {n: np.zeros_like(a) for n, a in sample.items()}
    return empty


# ----------------------------------------------------------------------
# The comp
# ----------------------------------------------------------------------


@dataclass
class CompParts:
    """The earlier versions' files for the comp script: paths from the new
    version folder (`../v003/...`)."""

    passes: list[PassFiles] = field(default_factory=list)
    cryptomatte: str = ""
    camera_nuke: Path | None = None
    points: str = ""
    points_colours: str = ""
    head_camera: Path | None = None
    head: HeadFiles | None = None
    matte_engine: str = ""
    mask_detector: str = ""
    soft_masks: bool = False


def _wrong_ao(run: EarlierRun, files: PassFiles) -> set[str]:
    """The AO channels of these files when their header says the depth was in
    metres: that AO is wrong. The files stay, a new comp does not read them."""
    from live_action_aov.io.channels import AO_CHANNELS

    found = set(AO_CHANNELS) & set(files.channels)
    if not found:
        return set()
    import OpenImageIO as oiio

    first, last = run.report.shot.frame_range
    paths = (run.path(frame_file(files.pattern, f)) for f in range(int(first), int(last) + 1))
    path = next((p for p in paths if p.is_file()), None)
    inp = oiio.ImageInput.open(str(path)) if path is not None else None
    if inp is None:
        oiio.geterror()
        return set()
    try:
        return found if inp.spec().getattribute("liveaov/depth/space") == "metric" else set()
    finally:
        inp.close()


def comp_parts(run: EarlierRun, new_channels: set[str]) -> CompParts:
    """Everything the chain holds that the new run did not make again, but
    for an AO made from depth in metres. For each channel the newest version
    wins."""
    out = CompParts()
    taken = set(new_channels)
    for r in run.chain():
        files = r.report.files
        assert files is not None

        def up(inside: str, label: str = r.label) -> str:
            return f"../{label}/{inside}"

        for p in files.passes:
            skip = taken | _wrong_ao(r, p)
            left = [c for c in p.channels if c not in skip]
            if left:
                out.passes.append(
                    PassFiles(label=f"{p.label} {r.label}", pattern=up(p.pattern), channels=left)
                )
        taken.update(c for p in files.passes for c in p.channels)
        if files.cryptomatte and not out.cryptomatte:
            out.cryptomatte = up(files.cryptomatte)
        if files.camera_nuke and out.camera_nuke is None:
            out.camera_nuke = r.path(files.camera_nuke)
            out.points = up(files.points) if files.points else ""
            out.points_colours = up(files.points_colours) if files.points_colours else ""
        if files.head is not None and out.head is None:
            out.head_camera = r.path(files.head.camera_nuke)
            out.head = files.head.model_copy(update={"mesh": up(files.head.mesh)})
        if files.matte_engine and not out.matte_engine:
            out.matte_engine, out.soft_masks = files.matte_engine, files.soft_masks
        out.mask_detector = out.mask_detector or files.mask_detector
    return out


__all__ = [
    "ADDABLE",
    "Borrowed",
    "CompParts",
    "DiskMasks",
    "EarlierRun",
    "EarlierRunError",
    "RunChoice",
    "check_plate",
    "comp_parts",
    "difference_message",
    "differences",
    "done_passes",
    "fill_empty_frames",
    "load_camera",
    "load_masks",
    "open_run",
    "prepare",
    "run_choices",
    "take_settings",
    "weaker_plate_check",
]
