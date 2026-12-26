# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""The child processes a pass starts (COLMAP, SAM 3.1, Marigold), so that
"Skip" and "Cancel" end them at once instead of waiting for them.

Only the process that was started here and its own children are ended, never
one found by name. Outside a run (`core.cancel.current()` is None), `run` is
`subprocess.run`, unchanged."""

from __future__ import annotations

import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from live_action_aov.core import cancel

_POLL_S = 0.05
#: How long an ended process may take to be gone (its files are free then).
_GONE_S = 3.0


def end_tree(proc: subprocess.Popen[Any]) -> None:
    """End `proc` and every process it started. Never raises."""
    if proc.poll() is not None:
        return
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil comes with the camera
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        if proc.poll() is None:
            proc.kill()
        return
    family: list[Any] = []
    try:
        root = psutil.Process(proc.pid)
        family = [root]
        root.suspend()  # so that it starts no new one while we look
        family += root.children(recursive=True)
    except psutil.Error:
        pass
    for p in family:
        try:
            p.kill()
        except psutil.Error:
            pass
    if proc.poll() is None:
        proc.kill()
    psutil.wait_procs(family[1:], timeout=_GONE_S)


@contextmanager
def guarded(proc: subprocess.Popen[Any]) -> Iterator[None]:
    """While inside, a skip or a cancel ends `proc` and its children, and the
    block then ends with `StepStopped` whatever it made of the dead process."""
    token = cancel.current()
    if token is None:
        yield
        return
    over = threading.Event()

    def watch() -> None:
        while not over.wait(_POLL_S):
            if token.is_stopping():
                end_tree(proc)
                return

    watcher = threading.Thread(target=watch, name="laov-child", daemon=True)
    watcher.start()
    try:
        yield
    except Exception:
        if not token.is_stopping():
            raise
    finally:
        over.set()
        watcher.join(_GONE_S + 1.0)
        if token.is_stopping():
            end_tree(proc)
    if token.is_stopping():
        raise cancel.StepStopped(token.reason())


def run(
    cmd: list[str],
    *,
    capture_output: bool = False,
    timeout: float | None = None,
    check: bool = False,
    **kw: Any,
) -> subprocess.CompletedProcess[Any]:
    """`subprocess.run`, for a pass."""
    if cancel.current() is None:
        if capture_output:
            kw["capture_output"] = True
        if timeout is not None:
            kw["timeout"] = timeout
        return subprocess.run(cmd, check=check, **kw)
    if capture_output:
        kw["stdout"] = kw["stderr"] = subprocess.PIPE
    with subprocess.Popen(cmd, **kw) as proc, guarded(proc):
        try:
            out, err = proc.communicate(timeout=timeout)
        except BaseException:  # the time limit, Ctrl-C: nothing is left behind
            end_tree(proc)
            raise
    done = subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    if check:
        done.check_returncode()
    return done


__all__ = ["end_tree", "guarded", "run"]
