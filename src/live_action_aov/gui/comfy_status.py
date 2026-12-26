# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Is the artist's ComfyUI there? A small monitor the main window listens to.

It asks the server a light question every few seconds from a background
thread, and only when the answer changes from "off" to "on" does it run the
full LTX check (nodes + model files). It never stops a ComfyUI, and it starts
one only when the artist presses Start: the launcher they chose themselves in
Models > ComfyUI for LTX Alpha.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from PySide6.QtCore import QObject, QTimer, Signal

from live_action_aov.gui import comfy_dialog
from live_action_aov.gui.shot_state import ShotState

#: What the light shows.
UNKNOWN = "unknown"  # not asked yet
DOWN = "down"  # nothing answers
STARTING = "starting"  # Start was pressed, not up yet
INCOMPLETE = "incomplete"  # it answers, a node or a model file is missing
READY = "ready"

_POLL_MS = 10_000
_POLL_STARTING_MS = 2_000
_PING_TIMEOUT_S = 3.0
_START_LIMIT_S = 300.0
_RECHECK_S = 60.0


def ping(url: str, timeout: float = _PING_TIMEOUT_S) -> tuple[bool, str]:
    """Does a ComfyUI answer at `url`? (yes, the reason when not)."""
    from live_action_aov.passes.matte.ltx_alpha import _why_unreachable

    try:
        with urllib.request.urlopen(url.rstrip("/") + "/system_stats", timeout=timeout) as r:
            r.read(1)
        return True, ""
    except (urllib.error.URLError, OSError, ValueError) as e:
        return False, f"ComfyUI not reachable at {url}: {_why_unreachable(e)}"


def is_this_machine(url: str) -> bool:
    host = (urlparse(url if "://" in url else f"http://{url}").hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")


def start_comfyui(launcher: Path) -> None:
    """Run the artist's own launcher in its own console, from its folder."""
    suffix = launcher.suffix.lower()
    cmd = ["cmd", "/c", str(launcher)] if suffix in (".bat", ".cmd") else [str(launcher)]
    if suffix == ".sh":
        cmd = ["bash", str(launcher)]
    # Its own Python: ours must not leak into it.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV"))}
    subprocess.Popen(
        cmd,
        cwd=str(launcher.parent),
        env=env,
        creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
        start_new_session=os.name != "nt",
    )


def wants_ltx(shot: ShotState) -> bool:
    """Will this shot's run send something to ComfyUI?"""
    if shot.add_to:
        return False
    if "sam3_matte_on" in shot.enabled_models and shot.default_engine == "ltx_whole":
        return True
    return any(ci.refiner == "ltx" and ci.name for ci in shot.click_instances)


def ltx_is_the_choice(shots: list[ShotState], default_engine: str) -> bool:
    """Is LTX the matte engine right now: of a shot, or, before any shot has
    its passes ticked, the default one?"""
    undecided = [s for s in shots if not s.enabled_models]
    if not shots:
        return default_engine == "ltx_whole"
    return any(wants_ltx(s) for s in shots) or any(
        s.default_engine == "ltx_whole" for s in undecided
    )


class ComfyMonitor(QObject):
    #: The state or its message changed.
    changed = Signal()
    _answer = Signal(str, bool, bool, str)  # url, reachable, ready, message

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.state = UNKNOWN
        self.message = "Not checked yet."
        self._url = ""
        self._asking = False
        self._misses = 0
        self._full_at = 0.0
        self._started_at: float | None = None
        self._answer.connect(self._on_answer)
        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self.poll)

    @property
    def ready(self) -> bool:
        return self.state == READY

    def begin(self) -> None:
        self._timer.start()
        self.poll()

    def stop(self) -> None:
        self._timer.stop()

    def poll(self) -> None:
        """Ask in the background; `changed` follows if the answer is new."""
        if self._asking:
            return
        self._asking = True
        url = comfy_dialog.comfy_url()
        # The full check is heavy for the server: when it comes up, and now
        # and then while something is missing (the artist may be adding it).
        full = url != self._url or self.state not in (READY, INCOMPLETE)
        if self.state == INCOMPLETE and time.monotonic() - self._full_at > _RECHECK_S:
            full = True
        if full:
            self._full_at = time.monotonic()
        threading.Thread(target=self._ask, args=(url, full), name="laov-comfy", daemon=True).start()

    def _ask(self, url: str, full: bool) -> None:
        up, msg = ping(url)
        ready = self.state == READY
        if up and full:
            ready, msg = comfy_dialog.check(url)
        try:
            self._answer.emit(url, up, ready, msg)
        except RuntimeError:
            pass  # the window closed meanwhile

    def _on_answer(self, url: str, up: bool, ready: bool, msg: str) -> None:
        self._asking = False
        if url != comfy_dialog.comfy_url():
            self.poll()  # the address changed while we asked
            return
        if not up and self.state == READY and url == self._url and self._misses < 1:
            self._misses += 1  # a busy server can miss one answer
            return
        self._misses = 0
        self._url = url
        if up:
            self._started_at = None
            self._set(READY if ready else INCOMPLETE, msg or self.message)
        elif self._started_at is not None and time.monotonic() - self._started_at < _START_LIMIT_S:
            self._set(STARTING, "ComfyUI is starting...")
        else:
            self._started_at = None
            comfy_dialog.remember(url, False, msg)
            self._set(DOWN, msg)

    def _set(self, state: str, message: str) -> None:
        self._timer.setInterval(_POLL_STARTING_MS if state == STARTING else _POLL_MS)
        if (state, message) != (self.state, self.message):
            self.state, self.message = state, message
            self.changed.emit()

    def check_now(self) -> bool:
        """The full check, right now (Run was pressed). Blocks a few seconds
        at most when nothing answers. True = LTX can run."""
        url = comfy_dialog.comfy_url()
        up, msg = ping(url)
        ready = False
        if up:
            ready, msg = comfy_dialog.check(url)
            self._full_at = time.monotonic()
        self._misses, self._url = 0, url
        if self.state == STARTING and not up:
            return False
        if not up:
            comfy_dialog.remember(url, False, msg)
        self._set(READY if ready else INCOMPLETE if up else DOWN, msg)
        return ready

    def start(self) -> str:
        """Start the artist's ComfyUI. "" = launched, else why it was not."""
        url = comfy_dialog.comfy_url()
        if not is_this_machine(url):
            return f"ComfyUI is set to run on another machine ({url}): start it there."
        if ping(url)[0]:
            self.poll()
            return ""  # already up: never a second one
        launcher = comfy_dialog.start_file()
        if launcher is None:
            return "Choose the file that starts your ComfyUI first."
        try:
            start_comfyui(launcher)
        except OSError as e:
            return f"Could not start {launcher}: {e}"
        self._started_at = time.monotonic()
        self._set(STARTING, "ComfyUI is starting...")
        return ""


__all__ = [
    "DOWN",
    "INCOMPLETE",
    "READY",
    "STARTING",
    "UNKNOWN",
    "ComfyMonitor",
    "is_this_machine",
    "ltx_is_the_choice",
    "ping",
    "start_comfyui",
    "wants_ltx",
]
