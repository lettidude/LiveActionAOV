# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Google GNM (head model + fitter, Apache-2.0) as a subprocess.

GNM needs Python 3.12 with JAX and LiteRT, which never go into
LiveActionAOV's own environment: this module finds the interpreter of the
environment `liveaov setup-head` builds, finds the model files the Models
window downloaded, and runs `gnm_worker.py` there. The worker gets no GPU:
the fit runs on the CPU, so the card stays free.

The interpreter: the `head_python` param, else the `LAOV_HEAD_PYTHON`
environment variable, else the folder `liveaov setup-head` installs into
(`default_dir()`).

The models: the Hugging Face cache the Models window writes to, or the
`models_dir` param. Nothing is downloaded from here.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

from live_action_aov.core import child

_log = logging.getLogger(__name__)

WORKER = Path(__file__).with_name("gnm_worker.py")
ENV_PYTHON = "LAOV_HEAD_PYTHON"
NO_FACE = 3  # the worker's exit code when no frame has a face
NO_MEMORY = 4  # ... and when the machine is out of memory (RAM)

SHAPE_MODEL = "gnm_v4_head"
GMR_MODEL = "gmr_v4_head"
#: `landmark_model` param -> manifest id.
LANDMARK_MODELS = {"small": "glr_v4_small", "large": "glr_v4_large"}


class NoFaceError(RuntimeError):
    """The footage has no face the landmark model can find."""


def default_dir() -> Path:
    """Where `liveaov setup-head` puts the environment when no folder is
    given: per user, outside the install, so an update never removes it."""
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "LiveActionAOV" / "head"


def env_python(root: Path) -> Path:
    """The interpreter of the environment inside a head-track folder."""
    sub = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    return Path(root, "env", *sub)


def find_python(params: dict[str, Any]) -> str:
    """GNM's interpreter, or a RuntimeError saying how to set it up."""
    exe = str(params.get("head_python") or os.environ.get(ENV_PYTHON, "") or "")
    if exe and Path(exe).is_file():
        return exe
    if not exe and env_python(default_dir()).is_file():
        return str(env_python(default_dir()))
    where = f"'{exe}' does not exist" if exe else "its environment is not installed"
    raise RuntimeError(
        f"Head track: {where}. Run `liveaov setup-head`, or point the `head_python` param / "
        f"the {ENV_PYTHON} environment variable at an existing one."
    )


def landmark_choice(params: dict[str, Any]) -> str:
    """`small` or `large`; ValueError on anything else."""
    choice = str(params.get("landmark_model") or "small").lower()
    if choice not in LANDMARK_MODELS:
        raise ValueError(f"landmark_model must be small or large, got {choice!r}")
    return choice


def model_ids(params: dict[str, Any]) -> list[str]:
    """Manifest ids this configuration loads."""
    return [SHAPE_MODEL, GMR_MODEL, LANDMARK_MODELS[landmark_choice(params)]]


def absent_models(params: dict[str, Any]) -> list[Any]:
    """The `ModelSpec`s of this configuration with a file missing."""
    from live_action_aov.models import manager as mm

    dirs = _dirs(params)
    manifest = mm.load_manifest()
    return [
        s
        for s in (manifest.get(i) for i in model_ids(params))
        if any(not mm.local_path(s, f, dirs).is_file() for f in s.files)
    ]


def model_paths(params: dict[str, Any]) -> dict[str, str]:
    """The worker's `models` entry. RuntimeError when one is not downloaded."""
    from live_action_aov.models import manager as mm

    absent = absent_models(params)
    if absent:
        raise RuntimeError(missing_text(absent))
    dirs, manifest = _dirs(params), mm.load_manifest()

    def first(model_id: str) -> Path:
        s = manifest.get(model_id)
        return mm.local_path(s, s.files[0], dirs)

    return {
        "shape_root": str(first(SHAPE_MODEL).parent.parent),
        "gmr": str(first(GMR_MODEL).parent),
        "landmarks": str(first(LANDMARK_MODELS[landmark_choice(params)]).parent),
    }


def missing_text(absent: list[Any]) -> str:
    from live_action_aov.models import manager as mm

    size = mm.human_bytes(sum(s.total_bytes for s in absent))
    return (
        f"Head track: {', '.join(s.label for s in absent)} not downloaded ({size}). "
        "Get it in the Models window; this pass never downloads by itself."
    )


def _dirs(params: dict[str, Any]) -> Any:
    from live_action_aov.models import manager as mm

    root = str(params.get("models_dir") or "")
    return mm.CacheDirs.from_root(root) if root else mm.CacheDirs.default()


def worker_env() -> dict[str, str]:
    """The child's environment: nothing of LiveActionAOV's Python, no GPU."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV"))}
    env.update(
        PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="-1", JAX_PLATFORMS="cpu", TF_CPP_MIN_LOG_LEVEL="2"
    )
    return env


class Worker:
    """One worker process at a time, stoppable from `UtilityPass.unload`."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None

    def run(self, python: str, task: str, job_file: Path, timeout_s: float) -> None:
        cmd = [python, "-I", str(WORKER), task, str(job_file)]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        errors: list[str] = []
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=worker_env(),
            creationflags=flags,
        )
        self._proc = proc
        # Both pipes are drained while it runs, so it can never block on one.
        readers = [
            threading.Thread(target=_drain, args=(proc.stdout, _log.info, None), daemon=True),
            threading.Thread(target=_drain, args=(proc.stderr, _log.debug, errors), daemon=True),
        ]
        for r in readers:
            r.start()
        try:
            with child.guarded(proc):  # Skip and Cancel end it at once
                code = proc.wait(timeout=timeout_s if timeout_s > 0 else None)
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"Head track took over {timeout_s:.0f} s") from e
        finally:
            self.stop()
            for r in readers:
                r.join(timeout=5.0)
        if code == NO_FACE:
            raise NoFaceError("Head track: no face found in these frames.")
        if code == NO_MEMORY:
            raise RuntimeError(
                "not enough memory (RAM): close other programs, or run fewer frames at a time"
            )
        if code != 0:
            raise RuntimeError(f"Head track worker failed (exit {code}): {''.join(errors)[-1500:]}")

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)


def _drain(pipe: Any, log: Any, keep: list[str] | None) -> None:
    for line in pipe:
        if keep is not None:
            keep.append(line)
            del keep[:-200]
        log("Head track: %s", line.rstrip())


def write_job(path: Path, job: dict[str, Any]) -> Path:
    path.write_text(json.dumps(job), encoding="utf-8")
    return path


__all__ = [
    "ENV_PYTHON",
    "LANDMARK_MODELS",
    "NoFaceError",
    "Worker",
    "absent_models",
    "default_dir",
    "env_python",
    "find_python",
    "landmark_choice",
    "missing_text",
    "model_ids",
    "model_paths",
    "worker_env",
    "write_job",
]
