"""GUI fixtures: a whole main window that touches nothing of the user's -
not their autosaved session, not their settings, not their ComfyUI."""

from __future__ import annotations

import gc
import socket
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from live_action_aov.gui import comfy_dialog, comfy_status, main_window
from live_action_aov.gui.cuda_check import CudaState


def pytest_runtest_logfinish() -> None:
    """After each test here, once pytest has let go of its fixtures: free the windows
    it leaves behind in this thread. Later, Python might do it in another test's
    worker thread, and Qt crashes."""
    gc.collect()


@pytest.fixture
def dead_url() -> str:
    """An address nothing listens on."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


@pytest.fixture
def window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dead_url: str
) -> Iterator[main_window.MainWindow]:
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(comfy_dialog, "comfy_url", lambda: dead_url)
    monkeypatch.setattr(comfy_dialog, "start_file", lambda: None)
    monkeypatch.setattr(comfy_dialog, "_last", None)
    monkeypatch.setattr(comfy_status.ComfyMonitor, "begin", lambda self: None)
    real_ping = comfy_status.ping

    def ping(url: str, timeout: float = 3.0) -> tuple[bool, str]:
        if url != dead_url:
            return real_ping(url, timeout)
        return False, f"ComfyUI not reachable at {url}: nothing is running there."  # at once

    monkeypatch.setattr(comfy_status, "ping", ping)
    monkeypatch.setattr(main_window, "autosave_path", lambda: tmp_path / "s.laov.json")
    gpu = CudaState(True, "test", True, "test card", 1, "")
    monkeypatch.setattr(main_window, "cuda_state", lambda: gpu)
    win = main_window.MainWindow()
    yield win
    win._autosave_timer.stop()
    win._comfy.stop()
    win.close()
    win.deleteLater()
    app.processEvents()
