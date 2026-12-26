"""Passes for the "Skip" tests: one that hangs in a child process which has a
child of its own (like COLMAP), one that hangs in this process at safe points,
and what depends on them."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from live_action_aov.core import cancel, child
from live_action_aov.core.pass_base import ChannelSpec, License, PassType, TemporalMode, UtilityPass
from live_action_aov.io.channels import CH_Z

#: Writes its own pid and its child's to the file it is given, then hangs.
_CHILD = """
import os, subprocess, sys, time
kid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
tmp = sys.argv[1] + ".tmp"
open(tmp, "w").write(f"{os.getpid()} {kid.pid}")
os.replace(tmp, sys.argv[1])
time.sleep(120)
"""


class _Base(UtilityPass):
    version = "0.0.1"
    license = License(spdx="MIT", commercial_use=True, notes="Test-only")
    pass_type = PassType.GEOMETRIC
    temporal_mode = TemporalMode.PER_FRAME

    def preprocess(self, frames: np.ndarray) -> np.ndarray:
        return frames

    def infer(self, tensor: np.ndarray) -> np.ndarray:
        return tensor

    def postprocess(self, tensor: np.ndarray) -> dict[str, np.ndarray]:
        return {}


class HangsInChild(_Base):
    """Param `pids`: the file with the pids of the child and its own child."""

    name = "bs_child"
    provides_artifacts = ["bs_art"]

    def run_shot(self, reader: Any, frame_range: tuple[int, int]) -> dict:
        try:
            child.run([sys.executable, "-c", _CHILD, str(self.params["pids"])])
        except RuntimeError as e:  # a real pass goes on with its fallback here
            Path(str(self.params["pids"]) + ".fallback").write_text(str(e))
        return {}


class HangsHere(_Base):
    """In this process; `at` is written when it is inside."""

    name = "bs_here"
    provides_artifacts = ["bs_art"]

    def run_shot(self, reader: Any, frame_range: tuple[int, int]) -> dict:
        Path(self.params["pids"]).write_text("0 0")
        for _ in range(1200):
            cancel.stop_point()
            time.sleep(0.05)
        return {}


class NeedsIt(_Base):
    name = "bs_needs"
    requires_artifacts = ["bs_art"]
    provides_artifacts = ["bs_art2"]


class NeedsThat(_Base):
    name = "bs_needs_that"
    requires_artifacts = ["bs_art2"]


class Depth(_Base):
    name = "bs_depth"
    produces_channels = [ChannelSpec(name=CH_Z)]

    def postprocess(self, tensor: np.ndarray) -> dict[str, np.ndarray]:
        h, w = tensor.shape[1:3]
        return {CH_Z: np.full((h, w), 0.5, dtype=np.float32)}


ALL = (HangsInChild, HangsHere, NeedsIt, NeedsThat, Depth)


def pids(path: Path, timeout: float = 15.0) -> list[int]:
    """Wait until the pass is inside its hang."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if path.is_file():
            return [int(p) for p in path.read_text().split()]
        time.sleep(0.02)
    raise AssertionError("the hanging pass never started")


def alive(found: list[int]) -> list[int]:
    import psutil

    return [p for p in found if p and psutil.pid_exists(p)]
