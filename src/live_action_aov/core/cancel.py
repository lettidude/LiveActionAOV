# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Cooperative cancellation token shared across executor + UI threads.

The token is a thin `threading.Event` wrapper. Producers (the GUI's
Cancel button, the CLI's SIGINT handler) flip the event; consumers
(the executor between passes, the sidecar-write loop, future per-pass
inner loops) call `raise_if_cancelled()` at safe checkpoints.

Why an explicit token instead of `KeyboardInterrupt` everywhere:

- The executor runs off the UI thread in the GUI, so a Qt signal
  needs *something* threadsafe to flip. `threading.Event` is exactly
  that.
- `KeyboardInterrupt` is a process-wide signal; cancelling one shot
  in a multi-shot batch is not a process-wide concern.
- Tests can construct a token and trigger it deterministically
  without poking at signal handlers.

What this token cannot do: interrupt a torch inference call mid-step.
A `DepthCrafter.infer()` that's halfway through a 50-frame window has
the GIL in C++ land — the executor can only re-check the token *after*
the call returns. That's why we check between passes and between
sidecar writes.

Skip (one step, or the whole shot) goes further: a pass offers safe points
in its own loops (`stop_point()`, `pause()`), and the child processes it
starts through `core.child` end at once. Those calls find the run's token
by themselves (`running()`); outside a run they do nothing. A plain
`cancel()` also ends a running child process, but does not use the safe
points inside a pass.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final


class CancelledError(RuntimeError):
    """Raised by `CancelToken.raise_if_cancelled()` when the token is set.

    Distinct from `concurrent.futures.CancelledError` /
    `asyncio.CancelledError` so the executor's broad `except Exception`
    can still observe it without needing to import either of those
    modules. We re-raise it from the executor's outer try/except so
    callers (GUI worker, CLI handler) can branch on it explicitly.
    """


class StepStopped(BaseException):
    """Raised INSIDE a pass when the artist stops it. Not an `Exception` on
    purpose: passes catch those to go on with a fallback (COLMAP -> PnP,
    SAM 3.1 -> SAM 3), and a stop must not start one. Only the executor
    catches it: a skipped step, or `CancelledError` for the whole run."""


@dataclass(frozen=True)
class StepInfo:
    """The step that is running, for the GUI."""

    name: str
    seconds: float
    #: What the pass says it is doing ("try 2 of 4"); "" when it says nothing.
    stage: str = ""
    #: It takes longer than the pass itself calls normal.
    slow: bool = False


_DEFAULT_REASON: Final[str] = "Cancelled"


class CancelToken:
    """Threadsafe one-shot cancellation flag.

    Construct one per submit() call. Producers flip it via `cancel()`;
    consumers poll via `is_cancelled()` or `raise_if_cancelled()`.

    A token cannot be reset — a single submit either runs to completion
    or gets cancelled; cancelled tokens stay cancelled. Construct a new
    token for a new run.
    """

    __slots__ = (
        "_event",
        "_lock",
        "_now",
        "_open",
        "_outcome",
        "_reason",
        "_slow_after",
        "_stage",
        "_started",
        "_step",
    )

    def __init__(self) -> None:
        self._event = threading.Event()
        self._reason: str = _DEFAULT_REASON
        self._outcome = "cancelled"
        self._lock = threading.RLock()
        # Set when a safe point INSIDE a pass has to stop (skip step / shot).
        self._now = threading.Event()
        # The running step; `_open` until its results are taken.
        self._step = ""
        self._open = False
        self._started = 0.0
        self._stage = ""
        self._slow_after: float | None = None

    def cancel(self, reason: str = _DEFAULT_REASON) -> None:
        """Flip the token. Idempotent; second call keeps the first reason."""
        with self._lock:
            if not self._event.is_set():
                self._reason = reason
                self._event.set()

    def skip_shot(self, reason: str = "skipped by you") -> None:
        """Stop this run and nothing else: the shot ends as "skipped"."""
        with self._lock:
            if not self._event.is_set():
                self._outcome = "skipped"
                self.cancel(reason)
                self._now.set()

    def skip_step(self, step: str | None = None) -> bool:
        """Drop the running step only. `step`: the one the artist saw when they
        asked. False when it is over already (nothing is skipped then)."""
        with self._lock:
            if not self._open or (step is not None and step != self._step):
                return False
            self._now.set()
            return True

    @property
    def outcome(self) -> str:
        """What a stopped run is called: "cancelled" or "skipped"."""
        return self._outcome

    # --- the running step (executor and passes) -------------------------

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        with self._lock:
            self._step, self._open = name, True
            self._started, self._stage, self._slow_after = time.monotonic(), "", None
            if not self._event.is_set():
                self._now.clear()
        try:
            yield
        except Exception as e:
            if self._now.is_set():  # it broke while it was being stopped
                raise StepStopped("skipped by you") from e
            raise
        finally:
            with self._lock:
                self._step, self._open = "", False
                if not self._event.is_set():
                    self._now.clear()

    def close_step(self) -> None:
        """The step's work is done and its results are about to be taken: a
        skip that came before drops them, a later one finds nothing to skip."""
        with self._lock:
            self.raise_if_stopped()
            self._open = False

    def stops_child(self) -> bool:
        """A child process of the running step has to end now."""
        return self._event.is_set() or self._now.is_set()

    def raise_if_stopped(self) -> None:
        """`StepStopped` when the artist skipped this step or this shot."""
        if self._now.is_set():
            raise StepStopped(self._reason if self._event.is_set() else "skipped by you")

    def wait(self, seconds: float) -> None:
        """`time.sleep` that ends with a skip."""
        self._now.wait(seconds)
        self.raise_if_stopped()

    def tell(self, stage: str, slow_after_s: float | None = None) -> None:
        with self._lock:
            self._stage = stage
            if slow_after_s is not None:
                self._slow_after = slow_after_s

    def step_info(self) -> StepInfo | None:
        with self._lock:
            if not self._open:
                return None
            sec = time.monotonic() - self._started
            slow = self._slow_after is not None and sec >= self._slow_after
            return StepInfo(self._step, sec, self._stage, slow)

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def reason(self) -> str:
        return self._reason

    def raise_if_cancelled(self) -> None:
        """Raise `CancelledError` iff the token is set.

        Call this at the safe checkpoints the executor walks through
        (between passes, before each sidecar write). Cheap — a single
        `Event.is_set()` is a memory-barrier-free read.
        """
        if self._event.is_set():
            raise CancelledError(self._reason)


# ----------------------------------------------------------------------
# For the passes: the token of the run they are part of
# ----------------------------------------------------------------------

_current: ContextVar[CancelToken | None] = ContextVar("laov_cancel_token", default=None)


@contextmanager
def running(token: CancelToken | None) -> Iterator[None]:
    """Inside, `current()` is `token` (this thread only: a mask preview made
    by another thread is not part of the run)."""
    before = _current.set(token)
    try:
        yield
    finally:
        _current.reset(before)


def current() -> CancelToken | None:
    return _current.get()


def stop_point() -> None:
    """A place in a pass's loop where it can stop. Free when no run asks."""
    token = _current.get()
    if token is not None:
        token.raise_if_stopped()


def stops_in(module: Any) -> None:
    """A safe point before every call of this torch module: for a model that
    takes the whole clip and does its windows itself."""
    module.register_forward_pre_hook(lambda *_a: stop_point())


def pause(seconds: float) -> None:
    """`time.sleep` for a pass that waits for something: ends with a skip."""
    token = _current.get()
    if token is None:
        time.sleep(seconds)
    else:
        token.wait(seconds)


def tell(stage: str, slow_after_s: float | None = None) -> None:
    """Say what the running pass is doing ("try 2 of 4"), and after how long
    in total the artist gets the hint that this shot is slow."""
    token = _current.get()
    if token is not None:
        token.tell(stage, slow_after_s)


__all__ = [
    "CancelToken",
    "CancelledError",
    "StepInfo",
    "StepStopped",
    "current",
    "pause",
    "running",
    "stop_point",
    "stops_in",
    "tell",
]
