# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""The check behind "Suggest names": asks SAM 3.1 for each suggested name on
the same few frames, in its own environment (`sam31_names_worker`)."""

from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np

from live_action_aov.core.suggest_names import (
    CannotCheckError,
    OnFrame,
    StoppedError,
    free_commit_gb,
)
from live_action_aov.core.work_dir import make_work_dir
from live_action_aov.passes.matte import sam31_bridge
from live_action_aov.passes.matte.sam31_names_worker import CARD_FULL, NO_CARD

_log = logging.getLogger(__name__)

WORKER = Path(__file__).with_name("sam31_names_worker.py")
NEED_COMMIT_GB = 24.0  # to load SAM 3.1
FLOOR_COMMIT_GB = 4.0  # under this while it runs: stop it before Windows runs out
NEED_CARD_GB = 6.5
_NO_CARD = "SAM 3.1 needs an NVIDIA card, so the names were not checked."


def check_names(
    jobs: list[tuple[list[np.ndarray], list[str]]], stop: threading.Event, tell: OnFrame
) -> None:
    """`core.suggest_names.Check` with SAM 3.1."""
    ok, python = sam31_bridge.available()
    if not ok:
        raise CannotCheckError("SAM 3.1 is not installed, so the names were not checked.")
    free = free_commit_gb()
    if free is not None and free < NEED_COMMIT_GB:
        raise CannotCheckError(
            f"Not enough free memory to check the names ({free:.0f} GB, it needs about "
            f"{NEED_COMMIT_GB:.0f})."
        )
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV"))}
    env["PYTHONUTF8"] = "1"
    try:
        device_args, device_env = sam31_bridge.worker_device(os.environ.get("LAOV_DEVICE", ""), env)
    except RuntimeError as e:
        raise CannotCheckError(_NO_CARD) from e
    env.update(device_env)
    work = make_work_dir("laov_names_")
    try:
        spec = []
        for j, (frames, names) in enumerate(jobs):
            dirs = []
            for i, f in enumerate(frames):
                d = work / f"p{j:03d}_{i}"
                d.mkdir()
                _save_jpg(f, d / "00000.jpg")
                dirs.append(str(d))
            spec.append({"frames": dirs, "names": names})
        jobs_file = work / "jobs.json"
        jobs_file.write_text(json.dumps(spec), encoding="utf-8")
        cmd = [python, "-I", str(WORKER), str(jobs_file)]
        cmd += ["--need-gb", str(NEED_CARD_GB), "--parent", str(os.getpid())]
        code = _run(cmd + device_args, env, work / "stderr.txt", stop, tell)
        if code == NO_CARD:
            raise CannotCheckError(_NO_CARD)
        if code == CARD_FULL:
            raise CannotCheckError("The graphics card is too full to check the names.")
        if code != 0:
            tail = (work / "stderr.txt").read_text(encoding="utf-8", errors="replace")[-1500:]
            _log.warning("SAM 3.1 could not check the names (exit %s): %s", code, tail)
            raise CannotCheckError("SAM 3.1 could not check the names (the log says why).")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _save_jpg(frame: np.ndarray, path: Path) -> None:
    from PIL import Image

    Image.fromarray(frame, "RGB").save(path, quality=95)


def _run(
    cmd: list[str], env: dict[str, str], err: Path, stop: threading.Event, tell: OnFrame
) -> int:
    lines: queue.Queue[str | None] = queue.Queue()
    with err.open("wb") as err_file:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=err_file,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        def read() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                lines.put(line)
            lines.put(None)

        threading.Thread(target=read, daemon=True).start()
        try:
            while True:
                if stop.is_set():
                    raise StoppedError
                free = free_commit_gb()
                if free is not None and free < FLOOR_COMMIT_GB:
                    raise CannotCheckError(
                        "The computer ran low on memory, so the check was stopped."
                    )
                try:
                    line = lines.get(timeout=0.25)
                except queue.Empty:
                    continue
                if line is None:
                    return proc.wait()
                if line.startswith("@@"):
                    d = json.loads(line[2:])
                    tell(int(d["job"]), int(d["seen"]), frozenset(d["found"]))
                else:
                    _log.info("SAM 3.1: %s", line.rstrip())
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


__all__ = ["check_names"]
