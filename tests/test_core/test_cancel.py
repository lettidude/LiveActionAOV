"""CancelToken — unit tests for the core cancellation primitive.

Covers the contract every consumer relies on:

- `is_cancelled()` flips False → True after `cancel()`.
- `raise_if_cancelled()` is a no-op before, raises after.
- `cancel()` is idempotent and the FIRST reason wins (so a second
  cancel from a different code path doesn't overwrite the user's
  context).
- The exception type is the project's `CancelledError`, not the
  stdlib `concurrent.futures.CancelledError` — important so the
  executor's `except CancelledError:` arm catches it without an
  ambiguous import.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from live_action_aov.core.cancel import CancelledError, CancelToken


def test_token_starts_uncancelled() -> None:
    token = CancelToken()
    assert token.is_cancelled() is False
    # raise_if_cancelled is the safe no-op the executor checkpoints rely on.
    token.raise_if_cancelled()


def test_cancel_flips_state_and_raises() -> None:
    token = CancelToken()
    token.cancel("user clicked Cancel")
    assert token.is_cancelled() is True
    assert token.reason() == "user clicked Cancel"

    with pytest.raises(CancelledError) as excinfo:
        token.raise_if_cancelled()
    assert "user clicked Cancel" in str(excinfo.value)


def test_cancel_is_idempotent_and_first_reason_wins() -> None:
    """Two concurrent producers (e.g. SIGINT + GUI button) shouldn't
    fight for the reason field — whichever lands first describes the
    cancel."""
    token = CancelToken()
    token.cancel("SIGINT")
    token.cancel("GUI button")
    assert token.reason() == "SIGINT"


def test_cancelled_error_is_runtime_error() -> None:
    """`CancelledError` deliberately subclasses `RuntimeError` so the
    executor's general `except Exception` arms still observe it before
    the dedicated `except CancelledError` arm catches it. Guard the
    inheritance chain so a future refactor doesn't accidentally break
    the catch order."""
    assert issubclass(CancelledError, RuntimeError)


# --- Skip (one step, or the shot) -------------------------------------


def test_skip_step_needs_a_running_step() -> None:
    from live_action_aov.core import cancel

    t = CancelToken()
    assert not t.skip_step()  # nothing is running
    with t.step("camera"):
        assert not t.skip_step("flow")  # the menu was opened on another step
        assert t.skip_step("camera")
        with pytest.raises(cancel.StepStopped):
            t.raise_if_stopped()
    assert not t.is_cancelled()
    with t.step("flow"):  # the next step is not touched
        t.raise_if_stopped()


def test_a_skip_that_comes_too_late_does_nothing() -> None:
    t = CancelToken()
    with t.step("camera"):
        t.close_step()  # its results are taken
        assert not t.skip_step("camera")
        t.raise_if_stopped()


def test_skip_shot_is_a_stop_of_its_own_kind() -> None:
    t = CancelToken()
    assert t.outcome == "cancelled"
    t.skip_shot()
    assert t.is_cancelled() and t.outcome == "skipped"
    first = CancelToken()
    first.cancel()
    first.skip_shot()
    assert first.outcome == "cancelled"  # the first word counts


@pytest.mark.parametrize("how", ["cancel", "skip_shot", "skip_step"])
def test_every_stop_reaches_inside_a_pass(how: str) -> None:
    from live_action_aov.core import cancel

    t = CancelToken()
    with cancel.running(t), t.step("depth"):
        cancel.stop_point()
        getattr(t, how)()
        with pytest.raises(cancel.StepStopped):
            cancel.stop_point()
    # A cancelled or skipped run stays stopped; a skipped step frees the next.
    with cancel.running(t), t.step("normals"):
        if how == "skip_step":
            cancel.stop_point()
        else:
            with pytest.raises(cancel.StepStopped):
                cancel.stop_point()


def test_stop_point_and_pause_are_free_without_a_run() -> None:
    from live_action_aov.core import cancel

    cancel.stop_point()
    cancel.tell("COLMAP")
    t0 = time.monotonic()
    cancel.pause(0.05)
    assert time.monotonic() - t0 >= 0.04


def test_pause_ends_with_the_skip() -> None:
    from live_action_aov.core import cancel

    t = CancelToken()
    with cancel.running(t), t.step("ltx"):
        threading.Timer(0.1, t.skip_step).start()
        t0 = time.monotonic()
        with pytest.raises(cancel.StepStopped):
            cancel.pause(20.0)
        assert time.monotonic() - t0 < 2.0


def test_step_info() -> None:
    from live_action_aov.core import cancel

    t = CancelToken()
    assert t.step_info() is None
    with cancel.running(t), t.step("camera"):
        info = t.step_info()
        assert info is not None and info.name == "camera" and info.stage == ""
        cancel.tell("try 2 of 4", slow_after_s=0.0)
        info = t.step_info()
        assert info is not None and info.stage == "try 2 of 4" and info.slow
    assert t.step_info() is None


def test_a_stopped_run_is_not_a_failure_in_the_log(caplog: pytest.LogCaptureFixture) -> None:
    from live_action_aov.core.logging_setup import RunLoggingSession

    log = RunLoggingSession("sh010", Path("unused"))
    with caplog.at_level("INFO", logger="live_action_aov"):
        for e in (CancelledError("skipped by you"), RuntimeError("broke")):
            log.__exit__(type(e), e, None)
    stopped, failed = caplog.records
    assert stopped.levelname == "INFO"
    assert stopped.getMessage() == "===== Submit stopped: sh010 (skipped by you) ====="
    assert failed.levelname == "ERROR" and "Submit FAILED: sh010" in failed.getMessage()
