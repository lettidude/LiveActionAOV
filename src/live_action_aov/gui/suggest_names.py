# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""The "Suggest names" part of the Masks tab (`core.suggest_names`).

Nothing happens without a click. The names field above it stays the only
thing a run reads: a tick here means "this name is in the field", so the
artist always sees what a run will look for. Names that were already in the
field are never removed or moved by a suggestion.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field

from PySide6.QtCore import QCoreApplication, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from live_action_aov.core.suggest_names import (
    CannotNameError,
    Check,
    Namer,
    OllamaNamer,
    Plate,
    PlateNames,
    StoppedError,
    add_name,
    is_listed,
    means_the_same,
    remove_name,
    suggest,
)
from live_action_aov.gui.preview_loader import DECODE_LOCK
from live_action_aov.gui.shot_state import ShotRegistry, ShotState
from live_action_aov.passes.matte.sam31_names import check_names

_GREY = "#6f7177"
_SOFT = "#a8abb0"


def plate_of(shot: ShotState) -> Plate:
    """The shot as a run would read it now."""
    return Plate(
        name=shot.name,
        folder=shot.folder,
        pattern=shot.sequence_pattern,
        frames=shot.effective_frame_range(),
        colorspace=shot.effective_colorspace(),
        exposure_ev=float(shot.exposure_ev),
        crop=shot.crop,
        pixel_aspect=shot.pixel_aspect,
        desqueeze=bool(shot.desqueeze),
    )


@dataclass
class _Row:
    name: str
    found: int
    seen: int


@dataclass
class _ShotList:
    """What was suggested for one shot, as shown in the tab."""

    shot: ShotState
    state: str = "waiting"  # PlateNames.state, or "stopped"
    rows: list[_Row] = field(default_factory=list)
    frames: int = 0
    note: str = ""
    filled: bool = False  # the names went into the field (once per click)
    touched: set[str] = field(default_factory=set)  # ticks the artist changed


class _Job(QObject):
    """One press of the button, on its own thread."""

    told = Signal(object, int, object)  # job, plate index, _ShotList without a shot
    ended = Signal(object, str)  # job, "" | "stopped" | why there are no names

    def __init__(self, shots: list[ShotState], namer: Namer, check: Check) -> None:
        super().__init__()
        self.shots = shots
        self._plates = [plate_of(s) for s in shots]
        self._namer, self._check = namer, check
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        def tell(i: int, res: PlateNames) -> None:
            rows = [_Row(s.name, s.found, s.seen) for s in res.names]
            self.told.emit(self, i, (res.state, rows, res.frames, res.note))

        try:
            suggest(self._plates, self._namer, self._check, self.stop, tell, DECODE_LOCK)
            why = ""
        except StoppedError:
            why = "stopped"
        except CannotNameError as e:
            why = str(e)
        except Exception as e:
            why = f"Suggest names stopped with an error: {e}"
        self.ended.emit(self, why)


class SuggestNames(QWidget):
    #: The graphics card is about to be used: let go of the mask preview.
    starting = Signal()
    _probed = Signal(str)

    def __init__(self, registry: ShotRegistry) -> None:
        super().__init__()
        self._registry = registry
        self._shot: ShotState | None = registry.current()
        self._lists: dict[int, _ShotList] = {}  # by id(shot)
        self._job: _Job | None = None
        self._problem: str | None = None  # None = not asked yet
        self._probing = False
        self._last_error = ""
        self.make_namer: Callable[[], Namer] = OllamaNamer
        self.check: Check = check_names

        self.one_btn = QPushButton("Suggest names")
        self.one_btn.clicked.connect(self._on_one)
        self.all_btn = QPushButton("For all shots")
        self.all_btn.setToolTip(
            "Suggest names for every loaded shot, one after the other. Each shot gets its "
            "own list: look at it in this tab before you run."
        )
        self.all_btn.clicked.connect(self._on_all)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setToolTip("Stop looking. Your own names stay as they are.")
        self.stop_btn.clicked.connect(self.cancel)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        for b in (self.one_btn, self.all_btn, self.stop_btn):
            buttons.addWidget(b)
        buttons.addStretch(1)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet(f"color: {_SOFT}; font-size: 9pt;")
        self.boxes: list[QCheckBox] = []
        self.counts: list[QLabel] = []
        self._grid = QGridLayout()
        self._grid.setContentsMargins(2, 2, 0, 0)
        self._grid.setVerticalSpacing(3)
        self._grid.setColumnStretch(1, 1)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(6)
        lay.addLayout(buttons)
        lay.addWidget(self.status)
        lay.addLayout(self._grid)

        self._probed.connect(self._on_probed)
        self._again = QTimer(self)  # Ollama may be started while the tab is open
        self._again.setInterval(5000)
        self._again.timeout.connect(self._probe)
        registry.current_changed.connect(self.show_shot)
        registry.shot_added.connect(lambda _s: self._refresh())
        registry.shot_removed.connect(self._on_removed)
        registry.shot_updated.connect(lambda _s: self._refresh())
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.release)
        self._refresh()

    # --- can it be used? --------------------------------------------------

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._probe()

    def _probe(self) -> None:
        """Ask off the GUI thread: a refused connection takes seconds on Windows."""
        if not self.isVisible():
            self._again.stop()
            return
        if self._probing or self._job is not None:
            return
        self._probing = True
        namer = self.make_namer()

        def ask() -> None:
            why = namer.problem()
            try:
                self._probed.emit(why)
            except RuntimeError:
                pass  # the window is gone

        threading.Thread(target=ask, daemon=True).start()

    def _on_probed(self, why: str) -> None:
        self._probing = False
        self._problem = why
        if why and self.isVisible():
            self._again.start()
        else:
            self._again.stop()
        self._refresh()

    # --- start and stop ---------------------------------------------------

    def _on_one(self) -> None:
        if self._shot is not None:
            self.start([self._shot])

    def _on_all(self) -> None:
        self.start(self._registry.shots())

    def start(self, shots: list[ShotState]) -> None:
        if self._job is not None or not shots or self._running_shot():
            return
        self.starting.emit()
        self._last_error = ""
        for s in shots:
            before = self._lists.get(id(s))  # a name unticked by hand stays out
            self._lists[id(s)] = _ShotList(s, touched=before.touched if before else set())
        job = self._job = _Job(shots, self.make_namer(), self.check)
        job.told.connect(self._on_told)
        job.ended.connect(self._on_ended)
        job.worker.start()
        self._refresh()

    def cancel(self) -> None:
        if self._job is not None:
            self._job.stop.set()
            self._refresh()

    def release(self) -> None:
        """Stop and wait: a run (or the end of the app) needs the card now."""
        job = self._job
        if job is None:
            return
        job.stop.set()
        job.worker.join(20)
        self._on_ended(job, "stopped")

    # --- what comes back --------------------------------------------------

    def _on_told(self, job: _Job, index: int, news: tuple[str, list[_Row], int, str]) -> None:
        got = self._lists.get(id(job.shots[index]))
        if job is not self._job or job.stop.is_set() or got is None:
            return
        got.state, got.rows, got.frames, got.note = news
        if got.state in ("checked", "unchecked"):
            self._fill(got)
        self._refresh()

    def _on_ended(self, job: _Job, why: str) -> None:
        if job is not self._job:
            return
        self._job = None
        for s in job.shots:
            got = self._lists.get(id(s))
            if got is not None and got.state in ("waiting", "naming", "checking"):
                if got.rows:
                    got.state = "stopped"
                else:
                    del self._lists[id(s)]
        if why and why != "stopped":
            self._last_error = why
        self._refresh()

    def _fill(self, got: _ShotList) -> None:
        """Put the names in the shot's field, after what is already there. Not
        the ones SAM 3.1 finds nowhere, nor any the artist already decided on."""
        if got.filled:
            return
        got.filled = True
        text = got.shot.sam3_concepts
        for row in got.rows:
            if row.name in got.touched or (row.seen and not row.found):
                continue
            if not means_the_same(text, row.name):
                text = add_name(text, row.name)
        if text != got.shot.sam3_concepts:
            got.shot.sam3_concepts = text
            self._registry.notify_updated(got.shot)

    def _on_ticked(self, index: int, on: bool) -> None:
        got = self._lists.get(id(self._shot))
        if got is None or self._shot is None or index >= len(got.rows):
            return
        name = got.rows[index].name
        got.touched.add(name)
        change = add_name if on else remove_name
        self._shot.sam3_concepts = change(self._shot.sam3_concepts, name)
        self._registry.notify_updated(self._shot)

    def _on_removed(self, shot: ShotState) -> None:
        self._lists.pop(id(shot), None)
        self._refresh()

    # --- show -------------------------------------------------------------

    def show_shot(self, shot: ShotState | None) -> None:
        self._shot = shot
        self._refresh()

    def _running_shot(self) -> bool:
        return any(s.status == "running" for s in self._registry.shots())

    def _refresh(self) -> None:
        busy = self._job is not None
        why = ""
        if self._problem:
            why = self._problem
        elif self._running_shot():
            why = "Suggest names waits for the run to finish."
        can = not busy and not why and self._problem is not None and self._shot is not None
        for b in (self.one_btn, self.all_btn):
            b.setEnabled(can)
        self.one_btn.setToolTip(
            why
            or "Looks at a few frames of this shot and suggests names for the list above. "
            "It then checks each name with SAM on the same frames. You decide what stays."
        )
        self.all_btn.setVisible(not busy and len(self._registry.shots()) > 1)
        self.stop_btn.setVisible(busy)
        self.stop_btn.setEnabled(self._job is not None and not self._job.stop.is_set())
        got = self._lists.get(id(self._shot)) if self._shot is not None else None
        text = self._status_text(got) or ("" if busy else self._last_error or why)
        self.status.setText(text)
        self.status.setVisible(bool(text))
        self._show_rows(got)

    def _status_text(self, got: _ShotList | None) -> str:
        job = self._job
        where = ""
        if job is not None:
            if job.stop.is_set():
                return "Stopping…"
            if len(job.shots) > 1:
                done = sum(
                    self._lists[id(s)].state in ("checked", "unchecked", "failed")
                    for s in job.shots
                    if id(s) in self._lists
                )
                where = f"  ({done} of {len(job.shots)} shots done)"
        if got is None:
            return f"Working on other shots…{where}" if job is not None else ""
        if got.state == "waiting":
            return f"Waiting for its turn…{where}"
        if got.state == "naming":
            return f"Looking at the plate…{where}"
        if got.state == "checking":
            seen = got.rows[0].seen if got.rows else 0
            now = f"frame {seen + 1} of {got.frames}" if seen else "loading SAM"
            return f"Checking the names with SAM: {now}…{where}"
        if got.state == "failed":
            return got.note + where
        if got.state == "stopped":
            return "Stopped before the check was done. Tick the names you want."
        if got.state == "unchecked":
            return f"{got.note} Untick what is not in the shot.{where}"
        if all(not r.found for r in got.rows):
            return f"SAM finds none of these names in the shot. Tick one to try it anyway.{where}"
        return f"Ticked names are in the list above. SAM does not find the grey ones.{where}"

    def _show_rows(self, got: _ShotList | None) -> None:
        rows = got.rows if got is not None else []
        while len(self.boxes) < len(rows):
            i = len(self.boxes)
            box, count = QCheckBox(""), QLabel("")
            box.toggled.connect(lambda on, i=i: self._on_ticked(i, on))
            count.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            self._grid.addWidget(box, i, 0)
            self._grid.addWidget(count, i, 1)
            self.boxes.append(box)
            self.counts.append(count)
        text = self._shot.sam3_concepts if self._shot is not None else ""
        for i, (box, count) in enumerate(zip(self.boxes, self.counts, strict=True)):
            box.setVisible(i < len(rows))
            count.setVisible(i < len(rows))
            if got is None or i >= len(rows):
                continue
            r = rows[i]
            nowhere = got.state == "checked" and not r.found
            box.blockSignals(True)
            box.setText(r.name)
            box.setChecked(is_listed(text, r.name))
            box.blockSignals(False)
            box.setStyleSheet(f"color: {_GREY};" if nowhere else "")
            count.setText(_count_text(r, got))
            count.setStyleSheet(f"color: {_GREY if nowhere else _SOFT}; font-size: 9pt;")


def _count_text(r: _Row, got: _ShotList) -> str:
    if got.state == "checked":
        return f"found on {r.found} of {r.seen} frame{'s' if r.seen != 1 else ''}"
    if got.state == "checking":
        return f"checking… found on {r.found} of {r.seen}" if r.seen else "checking…"
    return "not checked"


__all__ = ["SuggestNames", "plate_of"]
