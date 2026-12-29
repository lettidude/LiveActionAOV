# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""SAM 3.1 Object Multiplex as the matte pass's detector + tracker.

SAM 3.1 (`facebook/sam3.1`, gated) tracks every instance of a concept
jointly in one session, so it keeps identities apart where SAM 3 can swap
two similar objects. It ships as Meta's
`sam3` package for Python 3.12, not through transformers, so it runs in
its own environment: this module writes the frames as JPEGs, runs
`sam31_worker.py` with that environment's interpreter, and reads back one
(T, H, W) uint8 mask stack per object. LiveActionAOV's own post-processing
(one owner per pixel, seams, depth layer order, hero ranking) is unchanged.

The interpreter: the `sam31_python` param, else the `LAOV_SAM31_PYTHON`
environment variable, else the folder `liveaov setup-sam31` installs into
(`default_dir()`). Setup: docs/install.md, "SAM 3.1".

The device: SAM 3.1 runs on an NVIDIA card only. When `LAOV_DEVICE` names a
device, the worker is told (`worker_device`): `cuda:1` runs it on that card,
`cpu` / `mps` are refused before anything is started.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from live_action_aov.core import child
from live_action_aov.core.runtime_env import load_local_first
from live_action_aov.core.work_dir import make_work_dir

_log = logging.getLogger(__name__)

WORKER = Path(__file__).with_name("sam31_worker.py")
ENV_PYTHON = "LAOV_SAM31_PYTHON"


@dataclass
class Sam31Object:
    label: str
    obj_id: int
    stack: np.ndarray  # (T, H, W) uint8


def default_dir() -> Path:
    """Where `liveaov setup-sam31` puts the environment when no folder is
    given: per user, outside the install, so an update never removes it."""
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "LiveActionAOV" / "sam31"


def env_python(root: Path) -> Path:
    """The interpreter of the environment inside a SAM 3.1 folder."""
    sub = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    return Path(root, "env", *sub)


def find_python(params: dict[str, Any]) -> str:
    """The SAM 3.1 environment's interpreter, or a RuntimeError saying how
    to set it up."""
    exe = str(params.get("sam31_python") or os.environ.get(ENV_PYTHON, "") or "")
    if exe and Path(exe).is_file():
        return exe
    if not exe and env_python(default_dir()).is_file():
        return str(env_python(default_dir()))
    where = f"'{exe}' does not exist" if exe else "it is not installed"
    raise RuntimeError(
        f"SAM 3.1 detector: {where}. Run `liveaov setup-sam31` (it builds the Python 3.12 "
        f"environment, see docs/install.md 'SAM 3.1'), or point the `sam31_python` param / "
        f"the {ENV_PYTHON} environment variable at an existing one."
    )


def available(params: dict[str, Any] | None = None) -> tuple[bool, str]:
    """(usable, the interpreter or the reason it is not)."""
    try:
        return True, find_python(params or {})
    except RuntimeError as e:
        return False, str(e)


def worker_device(
    device: str, env: dict[str, str] | None = None
) -> tuple[list[str], dict[str, str]]:
    """Worker arguments and environment changes that hold SAM 3.1 to
    `device` (`cuda`, `cuda:1`, ...). "" = nothing: the worker's default.

    SAM 3.1 puts its model on the first card it can see, so a card number
    becomes `CUDA_VISIBLE_DEVICES` for the worker (counted inside a list
    the user already set). Another kind of device raises: SAM 3.1 has no
    CPU or Apple GPU path."""
    if not device:
        return [], {}
    kind, _, idx = device.partition(":")
    if kind != "cuda":
        raise RuntimeError(
            f"SAM 3.1 runs on an NVIDIA card only, and this run is on {device} "
            "(LAOV_DEVICE). Use the SAM 3 detector, or unset LAOV_DEVICE."
        )
    if not idx:
        return ["--device", "cuda"], {}
    listed = (env or {}).get("CUDA_VISIBLE_DEVICES", "")
    visible = [v.strip() for v in listed.split(",") if v.strip()]
    card = visible[int(idx)] if idx.isdigit() and int(idx) < len(visible) else idx
    return ["--device", "cuda"], {"CUDA_VISIBLE_DEVICES": card}


# Less than this is a normal desktop: no warning.
OTHER_PROGRAMS_WARN_GB = 3.0


def no_spill_args(device: str = "", strict: bool = False) -> list[str]:
    """Worker arguments that hold it to the free GPU memory, with a warning
    when other programs hold a good part of the card.

    The limit is torch's own figure. On Windows that leaves other programs
    out: their memory can be moved away while they are idle, so a big shot
    may still fit. `strict`: the driver's figure instead (other programs
    counted), read here because the worker's environment has torch only.
    Unreadable = no warning, torch's figure."""
    from live_action_aov.core.device import cuda_index, empty_cache
    from live_action_aov.core.vram import card_memory, other_programs_memory

    empty_cache()  # this process's own unused cache is not worth holding
    index = cuda_index(device) or 0
    others = other_programs_memory(index)
    if others is not None and others / 2**30 >= OTHER_PROGRAMS_WARN_GB:
        _log.warning(
            "SAM 3.1: other programs hold %.1f GB of the GPU's memory. A heavy shot may run "
            "slowly or not fit: close them if you can.",
            others / 2**30,
        )
    card = card_memory(index) if strict else None
    return ["--no-spill"] + ([] if card is None else ["--card-free", str(card[0])])


# A progress bar ("47%|####6     | 70/150 [00:16<00:05, 15.72it/s]"): the frame
# loader writes them to the end of the output, after the error.
_PROGRESS = re.compile(r"\d+%\|.*\|\s*\d+/\d+|\bit/s\]|\bs/it\]")
_ERROR_LINE = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception|Interrupt)\b(?::|$)")


def worker_error(stderr: str) -> str:
    """The worker's own error first, then the end of its output without the
    progress bars."""
    lines = [ln.rstrip() for ln in stderr.replace("\r", "\n").splitlines()]
    lines = [ln for ln in lines if ln.strip() and not _PROGRESS.search(ln)]
    found = [ln for ln in lines if _ERROR_LINE.match(ln)]
    tail = "\n".join(lines)[-1500:]
    return f"{found[-1][:500]}\n{tail}" if found else tail


class _LowestCommit:
    """The least room Windows had left (RAM + page file) while the worker ran."""

    def __init__(self, every_s: float = 0.5) -> None:
        self.low: int | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, args=(every_s,), daemon=True)

    def _watch(self, every_s: float) -> None:
        from live_action_aov.core import vram

        while True:
            got = vram.commit_memory()
            if got is None:
                return
            self.low = got[0] if self.low is None else min(self.low, got[0])
            if self._stop.wait(every_s):
                return

    def __enter__(self) -> _LowestCommit:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join()


def _card_total(index: int) -> int | None:
    try:
        import torch

        return int(torch.cuda.get_device_properties(index).total_memory)
    except Exception:
        return None


def warn_if_commit_is_short(device: str = "") -> None:
    """Windows has to back what a program puts on the card with RAM + page
    file. Less room there than the card is big: a long shot may be refused."""
    from live_action_aov.core import vram
    from live_action_aov.core.device import cuda_index

    commit = vram.commit_memory()
    card = None if commit is None else _card_total(cuda_index(device) or 0)
    if commit is None or card is None or commit[0] >= card:
        return
    _log.warning(
        "SAM 3.1: Windows has %.1f GB of memory left to give (RAM + page file), less than the "
        "card's %.1f GB. A long shot may fail: close programs you don't need, or let Windows "
        "manage the page file size.",
        commit[0] / 2**30,
        card / 2**30,
    )


def _run_worker(cmd: list[str], env: dict[str, str], timeout_s: float, device: str) -> None:
    """Run the worker, its output in the log; a RuntimeError that starts with
    the worker's own error when it fails."""
    warn_if_commit_is_short(device)
    with _LowestCommit() as commit:
        try:
            proc = child.run(
                cmd, capture_output=True, text=True, timeout=timeout_s, env=env, check=False
            )
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"SAM 3.1 took over {timeout_s:.0f} s") from e
    for line in (proc.stdout or "").splitlines():
        _log.info("SAM 3.1: %s", line)
    if proc.returncode != 0:
        if commit.low is not None:
            _log.info(
                "SAM 3.1: Windows had %.1f GB of memory left to give at the lowest point "
                "(RAM + page file).",
                commit.low / 2**30,
            )
        raise RuntimeError(
            f"SAM 3.1 worker failed (exit {proc.returncode}): {worker_error(proc.stderr or '')}"
        )


def checkpoint_file(given: str = "") -> str:
    """The SAM 3.1 weights: the file asked for, else the one in the cache, else
    downloaded here. The worker's own environment has no say in certificates
    and cannot name the reason when a download fails."""
    if given:
        return given
    from huggingface_hub import hf_hub_download

    return str(load_local_first(hf_hub_download, "facebook/sam3.1", "sam3.1_multiplex.pt"))


def run_sam31(
    frames: np.ndarray,
    concepts: list[str],
    seed_local: int,
    python: str,
    timeout_s: float = 3600.0,
    checkpoint: str = "",
    device: str = "",
    no_spill: bool = False,
    strict_memory: bool = False,
) -> list[Sam31Object]:
    """Track `concepts` through `frames` ((T, H, W, 3) display-referred
    0..1) with SAM 3.1. Masks come back at the frames' resolution.
    `device`: the device the run was asked to use ("" = the default).
    `no_spill`: hold the worker to the GPU memory free when it starts;
    `strict_memory`: with other programs' memory taken off (`no_spill_args`)."""
    from PIL import Image

    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV"))}
    env["PYTHONUTF8"] = "1"
    device_args, device_env = worker_device(device, env)  # refuses before any work
    checkpoint = checkpoint_file(checkpoint)
    env.update(device_env)
    work = make_work_dir("laov_sam31_")
    try:
        fdir, odir = work / "frames", work / "out"
        fdir.mkdir()
        for i, f in enumerate(frames):
            Image.fromarray(
                (np.clip(f[..., :3], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), "RGB"
            ).save(fdir / f"{i:05d}.jpg", quality=95)
        cmd = [
            python,
            "-I",  # isolated: no LiveActionAOV env vars / user site in the 3.12 env
            str(WORKER),
            "--frames",
            str(fdir),
            "--out",
            str(odir),
            "--concepts",
            json.dumps([str(c) for c in concepts]),
            "--seed",
            str(int(seed_local)),
        ]
        if checkpoint:
            cmd += ["--checkpoint", checkpoint]
        cmd += device_args
        if no_spill:
            cmd += no_spill_args(device, strict_memory)
        _log.info(
            "SAM 3.1: %d frames, concepts %s, seed frame %d%s",
            len(frames),
            concepts,
            seed_local,
            f", device {device}" if device else "",
        )
        _run_worker(cmd, env, timeout_s, device)
        return read_results(odir)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def read_results(out_dir: Path) -> list[Sam31Object]:
    res = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    out = []
    for o in res["objects"]:
        with np.load(out_dir / o["file"]) as z:
            out.append(Sam31Object(str(o["concept"]), int(o["obj_id"]), z["mask"].astype(np.uint8)))
    return out


def keep_object(stack: np.ndarray, min_peak_coverage: float, min_frames: int) -> bool:
    """Drop SAM 3.1's false hits: an object must cover `min_peak_coverage`
    of the frame on its biggest frame (shelf items, posters: under 0.2 %)
    and be present on at least `min_frames` frames."""
    cov = stack.reshape(stack.shape[0], -1).mean(1)
    return bool(cov.max() >= min_peak_coverage and (cov > 0).sum() >= min_frames)


# --- small objects (the matte pass's `small_objects` on) ---------------------


@dataclass
class Sam31Track:
    """One SAM 3.1 object of the small-objects run, on the pass's frames:
    `masks[k]` is frame k as a BoxMask of (h, w)."""

    label: str
    obj_id: int
    src: int  # 0 = the whole frame, 1.. = tile number
    seed: int  # local seed frame of its session
    masks: list[Any]
    session: int = 0  # 0 = the primary session (the plate on the first seed)

    def present(self) -> list[int]:
        return [k for k, m in enumerate(self.masks) if m.crop.size]


def tile_windows(h: int, w: int, grid: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """(y0, x0, y1, x1) of `grid` x `grid` overlapping tiles: SAM 3's tiled
    detection layout, with the last row / column reaching the plate edge."""
    if grid <= 1:
        return []
    th, tw = h / (grid - (grid - 1) * overlap), w / (grid - (grid - 1) * overlap)
    out = []
    for iy in range(grid):
        for ix in range(grid):
            y0, x0 = int(iy * th * (1 - overlap)), int(ix * tw * (1 - overlap))
            y1 = h if iy == grid - 1 else min(h, int(y0 + th))
            x1 = w if ix == grid - 1 else min(w, int(x0 + tw))
            out.append((y0, x0, y1, x1))
    return out


def _fit(img: np.ndarray, long_side: int, above: int = 0) -> np.ndarray:
    """`img` shrunk to `long_side` px on its long side when that side is
    over `above` (and over `long_side`); as is otherwise, or with 0."""
    h, w = int(img.shape[0]), int(img.shape[1])
    if long_side <= 0 or max(h, w) <= max(long_side, above):
        return img
    import cv2

    s = long_side / max(h, w)
    size = (max(1, round(w * s)), max(1, round(h * s)))
    return cv2.resize(
        np.ascontiguousarray(img[..., :3], np.float32), size, interpolation=cv2.INTER_AREA
    )


def _save_jpg(img: np.ndarray, path: Path) -> None:
    from PIL import Image

    Image.fromarray((np.clip(img[..., :3], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), "RGB").save(
        path, quality=95
    )


def run_sam31_small(
    frames: np.ndarray,
    concepts: list[str],
    seeds: list[int],
    python: str,
    *,
    max_objects: int = 0,
    post_batch: int = 0,
    tiles: list[tuple[int, int, int, int]] | None = None,
    plate_frame: Any = None,
    plate_hw: tuple[int, int] | None = None,
    work_size: int = 0,
    work_above: int = 0,
    timeout_s: float = 3600.0,
    checkpoint: str = "",
    tile_max_objects: int = 0,
    tile_work_size: int = 0,
    free_between: bool = False,
    split_dense: bool = False,
    device: str = "",
    no_spill: bool = False,
    strict_memory: bool = False,
    info: dict[str, Any] | None = None,
) -> list[Sam31Track]:
    """`run_sam31` for small subjects: every seed frame in `seeds` is its own
    session, `max_objects` lifts the model's object cap, and each window of
    `tiles` ((y0, x0, y1, x1) on the plate, `plate_hw`) is tracked as its
    own zoomed-in clip. Tile frames come from `plate_frame(k)` (the original
    plate in proxy mode) else from `frames`. `work_size` > 0: every clip
    SAM 3.1 sees (the frames, each tile) whose long side is over
    `work_above` is shrunk to that long side first; its memory grows with
    objects x frames x clip size. Masks come back as
    box crops on the frames' (h, w), never as whole-clip stacks. `seeds[0]`
    is the primary seed: its session on the frames must work, any other
    session SAM 3.1 fails on is logged and skipped.

    Crowd mode (all off by default = the run above): `tile_max_objects` > 0
    is the tile sessions' own object cap; `tile_work_size` > 0 shrinks every
    tile clip to that long side (SAM 3.1 reads about 1008 px and answers
    from low-res masks, so a bigger tile mostly costs memory);
    `device` holds the worker to the run's card and `no_spill` to the GPU
    memory free when it starts (`strict_memory` too), as in `run_sam31`;
    `free_between` gives the GPU cache back after every session;
    `split_dense`: a tile whose session hit its object cap is tracked again
    as 2x2 smaller tiles (a second worker run, dense tiles only). `info`
    (a dict) receives the sessions, the tile windows actually used (the
    tracks' `src` indexes them, sub-tiles appended) and the worker's time
    and peak memory."""
    n, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    tiles = list(tiles or [])
    ph, pw = plate_hw or (h, w)
    tile_fit = (tile_work_size, 0) if tile_work_size > 0 else (work_size, work_above)
    common: dict[str, Any] = {
        "concepts": concepts,
        "seeds": seeds,
        "python": python,
        "max_objects": max_objects,
        "post_batch": post_batch,
        "timeout_s": timeout_s,
        "checkpoint": checkpoint_file(checkpoint),
        "tile_max_objects": tile_max_objects,
        "free_between": free_between,
        "device": device,
        "no_spill": no_spill,
        "strict_memory": strict_memory,
    }
    _log.info(
        "SAM 3.1 (small objects): %d frames, concepts %s, seed frames %s, %d tile(s), "
        "up to %s objects per session%s",
        n,
        concepts,
        seeds,
        len(tiles),
        max_objects or "the model's default",
        f" ({tile_max_objects} per tile session)" if tiles and tile_max_objects > 0 else "",
    )
    work = make_work_dir("laov_sam31_")
    try:
        fdir = work / "frames"
        fdir.mkdir()
        tdirs = [work / f"tile{i:02d}" for i in range(len(tiles))]
        for d in tdirs:
            d.mkdir()
        for i, f in enumerate(frames):
            _save_jpg(_fit(f, work_size, work_above), fdir / f"{i:05d}.jpg")
            if tiles:
                src = np.asarray(plate_frame(i), np.float32) if plate_frame is not None else f
                for d, (y0, x0, y1, x1) in zip(tdirs, tiles, strict=True):
                    _save_jpg(_fit(src[y0:y1, x0:x1], *tile_fit), d / f"{i:05d}.jpg")
        res = _call_worker(work / "out", fdir, tdirs, primary=True, **common)
        out = _read_tracks(res, work / "out", tiles, 0, (n, h, w), (ph, pw))
        sessions = list(res.get("sessions", []))
        seconds = float(res.get("seconds") or 0)
        peak = float(res.get("peak_vram_gb") or 0)
        used = list(tiles)
        dense = sorted({int(s["src"]) for s in sessions if s.get("cap_hit") and int(s["src"]) > 0})
        if split_dense and dense:
            subs: list[tuple[int, int, int, int]] = []
            for src_i in dense:
                y0, x0, y1, x1 = tiles[src_i - 1]
                for sy0, sx0, sy1, sx1 in tile_windows(y1 - y0, x1 - x0, 2, 0.2):
                    subs.append((y0 + sy0, x0 + sx0, y0 + sy1, x0 + sx1))
            _log.info(
                "SAM 3.1 crowd: %d tile(s) hit the object cap (%s): tracked again as %d "
                "smaller tiles.",
                len(dense),
                ", ".join(str(d) for d in dense),
                len(subs),
            )
            sdirs = [work / f"sub{i:02d}" for i in range(len(subs))]
            for d in sdirs:
                d.mkdir()
            for i, f in enumerate(frames):
                src = np.asarray(plate_frame(i), np.float32) if plate_frame is not None else f
                for d, (y0, x0, y1, x1) in zip(sdirs, subs, strict=True):
                    _save_jpg(_fit(src[y0:y1, x0:x1], *tile_fit), d / f"{i:05d}.jpg")
            try:
                res2 = _call_worker(work / "out2", sdirs[0], sdirs[1:], primary=False, **common)
            except RuntimeError as e:
                _log.warning("SAM 3.1 crowd: the smaller tiles failed (%s); kept the first run.", e)
            else:
                # src numbering: the sub-tiles follow the tiles (1 + len(tiles) ...)
                off = len(tiles)
                for s in res2.get("sessions", []):
                    sessions.append({**s, "src": int(s["src"]) + off + 1, "split": True})
                used = tiles + subs
                out += _read_tracks(res2, work / "out2", used, off + 1, (n, h, w), (ph, pw))
                seconds += float(res2.get("seconds") or 0)
                peak = max(peak, float(res2.get("peak_vram_gb") or 0))
        if info is not None:
            info.update(
                {"sessions": sessions, "tiles": used, "seconds": seconds, "peak_vram_gb": peak}
            )
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _call_worker(
    odir: Path,
    fdir: Path,
    tdirs: list[Path],
    *,
    primary: bool,
    concepts: list[str],
    seeds: list[int],
    python: str,
    max_objects: int,
    post_batch: int,
    timeout_s: float,
    checkpoint: str,
    tile_max_objects: int,
    free_between: bool,
    device: str = "",
    no_spill: bool = False,
    strict_memory: bool = False,
) -> dict[str, Any]:
    """One worker run on `fdir` + the tile folders; its result.json."""
    n = len(list(fdir.glob("*.jpg")))
    cmd = [
        python,
        "-I",
        str(WORKER),
        "--frames",
        str(fdir),
        "--out",
        str(odir),
        "--concepts",
        json.dumps([str(c) for c in concepts]),
        "--seed",
        str(int(seeds[0]) if seeds else n // 2),
        "--seeds",
        json.dumps([int(s) for s in seeds]),
        "--crops",
    ]
    if max_objects > 0:
        cmd += ["--max-objects", str(int(max_objects))]
    if post_batch > 0:
        cmd += ["--post-batch", str(int(post_batch))]
    if tdirs:
        cmd += ["--tiles", json.dumps([str(d) for d in tdirs])]
    if checkpoint:
        cmd += ["--checkpoint", checkpoint]
    if tile_max_objects > 0 and max_objects > 0:
        cmd += ["--tile-max-objects", str(int(tile_max_objects))]
    if free_between:
        cmd += ["--free-between"]
    if no_spill:
        cmd += no_spill_args(device, strict_memory)
    if not primary:
        cmd += ["--no-primary"]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV"))}
    env["PYTHONUTF8"] = "1"
    device_args, device_env = worker_device(device, env)  # same card rule as run_sam31
    cmd += device_args
    env.update(device_env)
    _run_worker(cmd, env, timeout_s, device)
    res: dict[str, Any] = json.loads((odir / "result.json").read_text(encoding="utf-8"))
    _log.info(
        "SAM 3.1: worker %s s, peak VRAM %s GB (torch allocated).",
        res.get("seconds"),
        res.get("peak_vram_gb"),
    )
    for ss in res.get("sessions", []):
        if "skipped" in ss:
            _log.warning(
                "SAM 3.1: '%s' session (src %s, seed frame %s) skipped (SAM 3.1 error: %s); "
                "the other sessions are used.",
                ss.get("concept"),
                ss.get("src"),
                ss.get("seed"),
                str(ss["skipped"])[-300:],
            )
    return res


def _read_tracks(
    res: dict[str, Any],
    odir: Path,
    tiles: list[tuple[int, int, int, int]],
    src_off: int,
    nhw: tuple[int, int, int],
    plate_hw: tuple[int, int],
) -> list[Sam31Track]:
    """The worker's objects as tracks on the frames. `src_off`: the first
    folder of this run is tile number `src_off` (0 = the plate)."""
    from live_action_aov.passes.matte.boxmask import BoxMask

    n, h, w = nhw
    ph, pw = plate_hw
    out: list[Sam31Track] = []
    for o in res["objects"]:
        src = int(o.get("src", 0)) + src_off
        win = tiles[src - 1] if src > 0 else None
        with np.load(odir / o["file"]) as z:
            boxes, data, hw = z["boxes"], z["data"], (int(z["hw"][0]), int(z["hw"][1]))
        masks, pos = [], 0
        for k in range(n):
            y0, x0, y1, x1 = (int(v) for v in boxes[k])
            if y1 <= y0 or x1 <= x0:
                masks.append(BoxMask((h, w)))
                continue
            crop = data[pos : pos + (y1 - y0) * (x1 - x0)].reshape(y1 - y0, x1 - x0)
            pos += crop.size
            if win is None:  # whole frame: SAM 3.1 answers at the JPEG size = (h, w)
                m = BoxMask.from_crop(hw, y0, x0, crop)
                masks.append(m if hw == (h, w) else m.resized((h, w)))
            else:  # a tile of the plate: back to its window, placed, plate -> frames
                wh = (win[2] - win[0], win[3] - win[1])
                t = BoxMask.from_crop(hw, y0, x0, crop)
                t = t if hw == wh else t.resized(wh)
                m = BoxMask.from_crop((ph, pw), win[0] + t.y0, win[1] + t.x0, t.crop)
                masks.append(m if (ph, pw) == (h, w) else m.resized((h, w)))
        out.append(
            Sam31Track(
                str(o["concept"]),
                int(o["obj_id"]),
                src,
                int(o["seed"]),
                masks,
                # the second run's sessions numbered after the first run's
                int(o.get("session", 0)) + (10_000 if src_off else 0),
            )
        )
    return out


def keep_small(
    t: Sam31Track,
    min_height_px: float,
    min_peak_coverage: float,
    min_frames: int,
    seen_area: float = 0.0,
) -> bool:
    """The small-objects floor: present on `min_frames` frames, at least
    `min_height_px` tall (box height) and `min_peak_coverage` of the clip
    SAM 3.1 saw on its biggest frame. `seen_area`: that clip's area in
    frame px (a tile's window; 0 = the whole frame). A relative floor, not
    0.5 %: that one drops anyone shorter than ~1/5 of the frame."""
    pres = t.present()
    if len(pres) < min_frames:
        return False
    hw = t.masks[0].shape
    area = seen_area if seen_area > 0 else float(hw[0] * hw[1])
    peak = max(int(t.masks[k].sum()) for k in pres) / area
    tall = max(t.masks[k].height for k in pres)
    return bool(peak >= min_peak_coverage and tall >= min_height_px)


def _dup_of(
    a: Sam31Track, b: Sam31Track, contain: float, frames_frac: float, size_ratio: float
) -> bool:
    """`a` and `b` are the same object tracked twice: on at least
    `frames_frac` of the frames both are present, the smaller lies at least
    `contain` inside the other, and over those shared frames the smaller is
    on median at least `size_ratio` of the bigger (a person inside a "group"
    mask of four is contained but four times smaller: not a duplicate)."""
    from live_action_aov.passes.matte.boxmask import boxes_touch, inter_area

    shared = [k for k in range(len(a.masks)) if a.masks[k].crop.size and b.masks[k].crop.size]
    if not shared:
        return False
    hits, ratios = 0, []
    for k in shared:
        ma, mb = a.masks[k], b.masks[k]
        sa, sb = int(ma.sum()), int(mb.sum())
        lo, hi = min(sa, sb), max(sa, sb)
        ratios.append(lo / hi if hi else 0.0)
        if lo and boxes_touch(ma, mb) and inter_area(ma, mb) / lo >= contain:
            hits += 1
    return hits >= frames_frac * len(shared) and float(np.median(ratios)) >= size_ratio


def merge_duplicates(
    tracks: list[Sam31Track],
    contain: float = 0.6,
    frames_frac: float = 0.6,
    size_ratio: float = 0.5,
) -> tuple[list[Sam31Track], list[tuple[int, int]]]:
    """One track per object across seed sessions and tiles (same label only).

    Longest track first; each later track is compared with the kept ones
    on their ORIGINAL masks, never on a merged union, so merges cannot chain
    through a tight group. A duplicate only lends the kept track the frames
    where that one is empty (someone lost and found again by another seed).
    Returns (kept tracks, [(dropped index, kept index)])."""
    order = sorted(
        range(len(tracks)),
        key=lambda i: (-len(tracks[i].present()), -sum(int(m.sum()) for m in tracks[i].masks), i),
    )
    keep: list[int] = []
    merged: list[tuple[int, int]] = []
    lent: dict[int, list[Any]] = {}
    for i in order:
        t = tracks[i]
        hit = next(
            (
                k
                for k in keep
                if tracks[k].label == t.label
                and _dup_of(t, tracks[k], contain, frames_frac, size_ratio)
            ),
            None,
        )
        if hit is None:
            keep.append(i)
            continue
        merged.append((i, hit))
        cur = lent.setdefault(hit, list(tracks[hit].masks))
        for k, m in enumerate(t.masks):
            if m.crop.size and not cur[k].crop.size:
                cur[k] = m
    out = []
    for i in sorted(keep):
        t = tracks[i]
        out.append(Sam31Track(t.label, t.obj_id, t.src, t.seed, lent.get(i, t.masks)))
    return out, merged


def merge_sessions(
    tracks: list[Sam31Track], cfg: Any
) -> tuple[list[Sam31Track], Any, list[tuple[int, int, int]]]:
    """The tracks of several sessions (seed frames, tiles) merged into one
    track per object by `sam31_merge` (link across sessions, stitch
    fragments, duplicates of comparable size, glitch frames dropped), on
    box crops. Returns (merged tracks in output order, the merge report,
    per merged track (frames its members saw, glitch frames among them,
    frames it holds))."""
    from live_action_aov.passes.matte import sam31_merge
    from live_action_aov.passes.matte.boxmask import BoxMask

    raw: list[Any] = []
    keep: list[int] = []
    for i, t in enumerate(tracks):
        r = _raw_track(t, cfg)
        if r is not None:
            raw.append(r)
            keep.append(i)
    if not raw:
        return [], sam31_merge.MergeReport(raw_tracks=len(tracks)), []
    clusters, rep = sam31_merge.merge_tracks(raw, cfg)
    out: list[Sam31Track] = []
    frames: list[tuple[int, int, int]] = []
    for members in clusters:
        src = [tracks[keep[m]] for m in members]
        first = src[0]
        n = len(first.masks)
        masks: list[Any] = []
        for f in range(n):
            own = [m for m in members if f in raw[m].small]
            if not own:
                masks.append(BoxMask(first.masks[0].shape))
                continue
            best = sam31_merge.best_member(raw, own, f, cfg)
            parts = [tracks[keep[m]].masks[f] for m in own if raw[m].session == raw[best].session]
            masks.append(_union(parts))
        seen = set().union(*(set(t.present()) for t in src))
        bad = set().union(*(set(raw[m].glitches) for m in members))
        held = sum(1 for m in masks if m.crop.size)
        frames.append((len(seen), len(bad), held))
        out.append(
            Sam31Track(
                first.label,
                first.obj_id,
                min(t.src for t in src),
                first.seed,
                masks,
                first.session,
            )
        )
    return out, rep, frames


def _raw_track(t: Sam31Track, cfg: Any) -> Any:
    """`sam31_merge.make_track` for a track kept as box crops: glitch frames
    out, the comparison copy at `cfg.work_width` (a mask too thin for it
    keeps the pixels it touches)."""
    from live_action_aov.passes.matte import sam31_merge

    h, w = t.masks[0].shape
    cov = np.array([float(m.sum()) for m in t.masks]) / float(h * w)
    bad = sam31_merge.glitch_frames(cov, cfg.glitch_factor, cfg.glitch_min_jump, cfg.glitch_window)
    s = min(1.0, cfg.work_width / float(w)) if cfg.work_width > 0 else 1.0
    shape = (max(1, round(h * s)), max(1, round(w * s)))
    small = {}
    for k in t.present():
        if k in bad:
            continue
        m = t.masks[k] if s >= 1.0 else t.masks[k].resized(shape)
        if m.crop.size and m.crop.any():
            y0, x0, _, _ = m.box
            small[k] = sam31_merge.Crop(y0, x0, m.crop > 0)
    if not small:
        return None
    return sam31_merge.RawTrack(t.label, t.session, t.seed, t.obj_id, None, small, bad)


def _union(masks: list[Any]) -> Any:
    """One BoxMask holding every mask of `masks` (same plate)."""
    from live_action_aov.passes.matte.boxmask import BoxMask, union_box

    if len(masks) == 1:
        return masks[0]
    shape = masks[0].shape
    box = union_box(masks, 0, shape)
    if box is None:
        return BoxMask(shape)
    y0, x0, y1, x1 = box
    out = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for m in masks:
        if m.crop.size:
            my0, mx0, my1, mx1 = m.box
            np.maximum(
                out[my0 - y0 : my1 - y0, mx0 - x0 : mx1 - x0],
                m.crop.astype(np.uint8),
                out=out[my0 - y0 : my1 - y0, mx0 - x0 : mx1 - x0],
            )
    return BoxMask.from_crop(shape, y0, x0, out)


__all__ = [
    "Sam31Object",
    "Sam31Track",
    "find_python",
    "keep_object",
    "keep_small",
    "merge_duplicates",
    "merge_sessions",
    "read_results",
    "run_sam31",
    "run_sam31_small",
    "tile_windows",
    "worker_device",
]
