# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Play / Pause for the previews (main viewport and output preview).

One `Player` loops over a list of frames. A worker thread prepares them ahead,
one at a time, and they stay in memory at preview size: the first time round
plays as fast as the frames can be read, after that at full speed. When the
memory budget is full, the frames farthest from being shown again go first.

The owner says how to make a frame (`job`, called on the worker thread) and how
to turn the result into a pixmap (`finish`, called on the GUI thread, the only
one allowed to touch pixmaps).
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from typing import Any

from PySide6.QtCore import QObject, QPointF, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap, QPolygonF
from PySide6.QtWidgets import QApplication, QPushButton, QWidget

from live_action_aov.gui.preview_loader import DECODE_LOCK

FPS = 24.0
BUDGET_BYTES = 1024**3

Job = Callable[[int], Any]
Finish = Callable[[Any], "QPixmap | None"]


class Player(QObject):
    #: Show this frame: (frame, QPixmap).
    frame_ready = Signal(int, object)
    #: Playing (True) or paused (False).
    playing_changed = Signal(bool)
    #: Frames ready in memory, frames in the loop.
    progress = Signal(int, int)
    _done = Signal(int, int, object)  # generation, frame, result (worker thread)

    def __init__(
        self,
        parent: QWidget,
        *,
        fps: float = FPS,
        budget_bytes: int = BUDGET_BYTES,
    ) -> None:
        super().__init__(parent)
        self._owner = parent
        self._budget = int(budget_bytes)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(max(1, round(1000.0 / fps)))
        self._timer.timeout.connect(self._tick)
        self._done.connect(self._on_done)
        self._key: Hashable = None
        self._job: Job | None = None
        self._finish: Finish | None = None
        self._frames: list[int] = []
        self._index: dict[int, int] = {}
        self._pos = 0  # index of the frame on screen
        self._shown = False  # was the frame at _pos shown since play()?
        self._cache: dict[int, QPixmap] = {}
        self._bytes = 0
        self._bad: set[int] = set()
        self._generation = 0
        self._busy = False
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.shutdown)

    # --- control ---

    def is_playing(self) -> bool:
        return self._timer.isActive()

    def set_source(self, key: Hashable, job: Job, finish: Finish) -> None:
        """What to play. A new `key` (another shot, another look) drops the
        frames in memory; the same one keeps them."""
        self._job, self._finish = job, finish
        if key != self._key:
            self._key = key
            self.clear()
            if self.is_playing():
                self._prefetch()

    def play(self, frames: Sequence[int], start: int) -> None:
        """Loop over `frames` from `start` (or the first one after it)."""
        if self._job is None or len(frames) < 2:
            return
        self._frames = list(frames)
        self._index = {f: i for i, f in enumerate(self._frames)}
        after = [i for i, f in enumerate(self._frames) if f >= start]
        self._pos = after[0] if after else 0
        self._shown = False
        self._bad.clear()
        for f in set(self._cache) - set(self._frames):
            self._drop(f)
        self._timer.start()
        self.playing_changed.emit(True)
        self._report()
        self._prefetch()

    def pause(self) -> None:
        if self.is_playing():
            self._timer.stop()
            self.playing_changed.emit(False)

    def clear(self) -> None:
        """Forget every frame in memory (and the one being prepared)."""
        self._generation += 1
        self._busy = False
        self._cache.clear()
        self._bad.clear()
        self._bytes = 0

    def shutdown(self) -> None:
        """The owner is closing: no more work, no thread left behind."""
        self.pause()
        self._job = None
        self.clear()
        self._pool.waitForDone(10_000)

    # --- the loop ---

    def _tick(self) -> None:
        modal = QApplication.activeModalWidget()
        if modal is not None and modal is not self._owner.window():
            self.pause()  # a window on top is asking something
            return
        if len(self._bad) >= len(self._frames):
            self.pause()
            return
        pos = self._next(self._pos) if self._shown else self._pos
        while self._frames[pos] in self._bad:
            pos = self._next(pos)
        pm = self._cache.get(self._frames[pos])
        if pm is None:
            self._prefetch()
            return  # not ready yet: hold the frame on screen
        self._pos, self._shown = pos, True
        self.frame_ready.emit(self._frames[pos], pm)
        self._prefetch()

    def _next(self, pos: int) -> int:
        return (pos + 1) % len(self._frames)

    def _ahead(self, frame: int) -> int:
        """In how many frames from now `frame` is on screen."""
        return (self._index[frame] - self._pos) % len(self._frames)

    # --- frames in memory ---

    def _prefetch(self) -> None:
        """Prepare the next frame that is missing, one at a time."""
        if self._busy or not self.is_playing() or self._job is None:
            return
        n = len(self._frames)
        wanted = next(
            (
                f
                for f in (self._frames[(self._pos + k) % n] for k in range(n))
                if f not in self._cache and f not in self._bad
            ),
            None,
        )
        if wanted is None or not self._make_room(wanted):
            return
        self._busy = True
        self._pool.start(_FrameTask(self._job, self._generation, wanted, self._done))

    def _make_room(self, wanted: int) -> bool:
        """Drop frames over budget, those shown again last first. False when
        everything in memory is needed sooner than `wanted`."""
        while self._cache and self._bytes >= self._budget:
            far = max(self._cache, key=self._ahead)
            if self._ahead(far) <= self._ahead(wanted):
                return False
            self._drop(far)
        return True

    def _drop(self, frame: int) -> None:
        pm = self._cache.pop(frame, None)
        if pm is not None:
            self._bytes -= _size(pm)

    def _on_done(self, generation: int, frame: int, result: object) -> None:
        if generation != self._generation:
            return  # asked before the shot or the look changed
        self._busy = False
        pm = None
        if self._finish is not None and result is not None:
            pm = self._finish(result)
        if pm is None or pm.isNull():
            self._bad.add(frame)
        else:
            self._drop(frame)
            self._cache[frame] = pm
            self._bytes += _size(pm)
        self._report()
        self._prefetch()

    def _report(self) -> None:
        ready = sum(1 for f in self._frames if f in self._cache or f in self._bad)
        self.progress.emit(ready, len(self._frames))


class _FrameTask(QRunnable):
    def __init__(self, job: Job, generation: int, frame: int, done: Any) -> None:
        super().__init__()
        self._job, self._generation, self._frame, self._done = job, generation, frame, done

    def run(self) -> None:
        try:
            with DECODE_LOCK:
                result = self._job(self._frame)
        except Exception:
            result = None  # an unreadable frame is skipped
        try:
            self._done.emit(self._generation, self._frame, result)
        except RuntimeError:
            pass  # the window closed meanwhile


def _size(pm: QPixmap) -> int:
    return pm.width() * pm.height() * 4


def _icon(pause: bool) -> QIcon:
    """Drawn here: the system's own are black, unreadable on the dark theme."""
    pm = QPixmap(32, 32)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(228, 228, 228))
    if pause:
        p.drawRect(7, 5, 6, 22)
        p.drawRect(19, 5, 6, 22)
    else:
        p.drawPolygon(QPolygonF([QPointF(8, 4), QPointF(27, 16), QPointF(8, 28)]))
    p.end()
    return QIcon(pm)


class PlayButton(QPushButton):
    """Play / Pause, following a `Player`."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedWidth(84)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # space must not press it twice
        self.show_playing(False)

    def show_playing(self, playing: bool) -> None:
        self.setIcon(_icon(playing))
        self.setText("Pause" if playing else "Play")


__all__ = ["PlayButton", "Player"]
