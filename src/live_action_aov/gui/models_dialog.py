# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Models window (menu Models > Models...): what each pass needs, whether it is
here, its licence, and Download / Verify / Export pack / Import pack.

Built on `live_action_aov.models.manager`, the same code as `liveaov models`.
Long work (hashing, downloads, copies) runs in a worker thread; the window
shows its progress lines.

Setting "Show research-only models" (off by default, QSettings
`models/show_noncommercial`): when off, research-only models are hidden here
and in the Passes list. Turning it on shows what that means and needs a tick.
"""

from __future__ import annotations

import gc
import time
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from live_action_aov.core.downloads import Follow, reason_text
from live_action_aov.core.suggest_names import OllamaNamer
from live_action_aov.gui import terms_note
from live_action_aov.models import manager as mm

_SETTINGS = ("LiveActionAOV", "LiveActionAOV")
_KEY_SHOW_NC = "models/show_noncommercial"


def show_noncommercial() -> bool:
    """The "Show research-only models" setting (default off)."""
    v = QSettings(*_SETTINGS).value(_KEY_SHOW_NC, False)
    return v is True or str(v).lower() in ("true", "1")


def set_show_noncommercial(on: bool) -> None:
    QSettings(*_SETTINGS).setValue(_KEY_SHOW_NC, bool(on))


_STATE_COLOUR = {
    "verified": "#5ec864",
    "installed": "#5ec864",
    "missing": "#e0a040",
    "partial": "#e0a040",
    "broken": "#e05050",
    "failed": "#e05050",
    "waiting": "#888888",
    "external": "#888888",
    "not pinned": "#888888",
}


class _Worker(QObject):
    progress = Signal(str)
    done = Signal(object, str)  # result, error text ("" = ok)

    def __init__(self, fn: Callable[[Callable[[str], None]], Any]) -> None:
        super().__init__()
        self._fn = fn

    def run(self) -> None:
        try:
            result = self._fn(self.progress.emit)
            self.done.emit(result, "")
        except Exception as e:
            self.done.emit(None, reason_text(e))


class _Download(QObject):
    """A download of several models, watched by the window. `run_all` is called in the
    worker thread; the signals arrive in the window's own thread."""

    starting = Signal(str)  # model id
    bytes_done = Signal(object, object)  # done, total of that model
    finished = Signal(object)  # mm.DownloadResult

    def __init__(self, specs: list[mm.ModelSpec], accepted: list[str], dirs: mm.CacheDirs) -> None:
        super().__init__()
        self.specs, self.accepted, self.dirs = specs, accepted, dirs
        self.sizes = {s.id: s.total_bytes or 0 for s in specs}
        self.results: list[mm.DownloadResult] = []
        self.current = ""
        self.done = 0
        # `run_all` puts the signal in and takes it out again. Left in, it would
        # point back here and make this a cycle, which Python may clean up in any
        # thread; Qt objects must go in the window's own.
        self.follow = Follow()
        self._seen: deque[tuple[float, int]] = deque()
        self._resumed_at = 0

    def run_all(self, say: Callable[[str], None]) -> list[mm.DownloadResult]:
        self.follow.watch(self.bytes_done.emit)
        try:
            return mm.download_all(
                self.specs,
                self.dirs,
                self.accepted,
                self.follow,
                say,
                lambda s: self.starting.emit(s.id),
                self.finished.emit,
            )
        finally:
            self.follow.watch(None)

    def start_model(self, mid: str) -> None:
        self.current, self.done = mid, 0
        self._seen.clear()

    def note(self, done: int, total: int) -> None:
        self.done, self.sizes[self.current] = done, total
        now = time.monotonic()
        # What was here already did not come in now: it is no part of the speed. (This
        # hears the bytes a little late: only from that point on.)
        resumed = self.follow.resumed_at
        if resumed != self._resumed_at and done >= resumed:
            self._resumed_at = resumed
            self._seen.clear()
        if self._seen and done < self._seen[-1][1]:
            self._seen.clear()
        self._seen.append((now, done))
        while len(self._seen) > 2 and now - self._seen[0][0] > 5.0:
            self._seen.popleft()

    def quiet_for(self) -> float:
        """Seconds without a byte while some are still to come."""
        if not self.current or not self._seen or self.done >= self.sizes[self.current]:
            return 0.0
        return time.monotonic() - self._seen[-1][0]

    def speed(self) -> float:
        """Bytes per second over the last seconds, 0 while unknown."""
        if len(self._seen) < 2 or self._seen[-1][0] - self._seen[0][0] < 0.5:
            return 0.0
        (t0, b0), (t1, b1) = self._seen[0], self._seen[-1]
        return (b1 - b0) / (t1 - t0)

    def overall(self) -> tuple[int, int]:
        """Bytes done and to do over all models; a failed one no longer counts."""
        ended = {r.spec.id: r.ok for r in self.results}
        done = sum(self.sizes[i] for i, ok in ended.items() if ok)
        total = sum(n for i, n in self.sizes.items() if ended.get(i, True))
        return done + (self.done if self.current not in ended else 0), total

    def left(self) -> list[mm.ModelSpec]:
        """The models still to fetch: failed, stopped or never started."""
        good = {r.spec.id for r in self.results if r.ok}
        return [s for s in self.specs if s.id not in good]


def _name(spec: mm.ModelSpec) -> str:
    return spec.label.split(" - ")[0]


def _of(done: int, total: int) -> str:
    """ "1.2 of 3.7 GB"."""
    for unit, size in (("GB", 1e9), ("MB", 1e6)):
        if total >= size:
            return f"{done / size:.1f} of {total / size:.1f} {unit}"
    return f"{done / 1e3:.0f} of {total / 1e3:.0f} KB"


def _time_left(seconds: float) -> str:
    if seconds < 60:
        return "less than a minute left"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"about {minutes} min left"
    return f"about {minutes // 60} h {minutes % 60} min left"


class LicenceDialog(QDialog):
    """Shows each licence; OK only once the tick is set (restricted models)."""

    def __init__(self, specs: list[mm.ModelSpec], title: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(640, 420)
        lay = QVBoxLayout(self)
        text = QPlainTextEdit()
        text.setReadOnly(True)
        text.setPlainText("\n\n".join("\n".join(mm.licence_lines(s)) for s in specs))
        lay.addWidget(text)
        restricted = [s for s in specs if s.licence.restricted]
        self._tick: QCheckBox | None = None
        if restricted:
            self._tick = QCheckBox(
                "I have read these licences. I accept them for: "
                + ", ".join(s.id for s in restricted)
            )
            lay.addWidget(self._tick)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if self._tick is not None:
            ok.setEnabled(False)
            self._tick.toggled.connect(ok.setEnabled)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def accepted_ids(self) -> list[str]:
        return [] if self._tick is None else ["all"] if self._tick.isChecked() else []


#: The one model that is not in the table: Ollama keeps it, not our cache.
SUGGEST_NAMES_NOTE = (
    "Suggest names (Masks tab, optional) uses <b>Qwen3.5 4B</b> by the Qwen team, Apache-2.0, "
    "paid work OK. It runs in <a href='https://ollama.com/download'>Ollama</a>, which you install "
    f"yourself. Then, once, in a terminal: <code>ollama pull {OllamaNamer.model}</code> (3.4 GB)."
)


class ModelsDialog(QDialog):
    #: Emitted when "Show research-only models" changes (the Passes list follows).
    noncommercial_toggled = Signal(bool)

    COLS = ("", "Model", "Passes", "Size", "Licence", "Use", "Default", "Here")

    def __init__(self, parent: QWidget | None = None, dirs: mm.CacheDirs | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Models")
        self.resize(1000, 640)
        self._dirs = dirs or mm.CacheDirs.default()
        self._manifest = mm.load_manifest()
        self._status: dict[str, mm.ModelStatus] = {}
        self._thread: QThread | None = None
        self._worker: _Worker | None = None
        self._after: Callable[[Any], None] = lambda result: None
        self._download: _Download | None = None
        self._close_when_done = False
        self._quiet = QTimer(self)  # says so when the server sends nothing
        self._quiet.setInterval(1000)
        self._quiet.timeout.connect(self._on_quiet)

        lay = QVBoxLayout(self)
        where = QLabel(
            f"Models folder (the cache the passes read): {self._dirs.hf_hub}  +  "
            f"{self._dirs.torch_hub}"
        )
        where.setWordWrap(True)
        where.setStyleSheet("color: #aaa;")
        lay.addWidget(where)

        self._show_nc = QCheckBox("Show research-only models")
        self._show_nc.setChecked(show_noncommercial())
        self._show_nc.setToolTip(
            "Models for research only. Off: they are hidden here and in the Passes list."
        )
        self._show_nc.toggled.connect(self._on_show_nc)
        lay.addWidget(self._show_nc)

        self._table = QTableWidget(0, len(self.COLS))
        self._table.setHorizontalHeaderLabels(list(self.COLS))
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self._table.cellDoubleClicked.connect(self._open_page)
        lay.addWidget(self._table, 3)
        self.suggest_note = QLabel(SUGGEST_NAMES_NOTE)
        self.suggest_note.setWordWrap(True)
        self.suggest_note.setOpenExternalLinks(True)
        self.suggest_note.setStyleSheet("color: #aaa;")
        lay.addWidget(self.suggest_note)

        row = QHBoxLayout()
        self._btn_default = QPushButton("Select default set")
        self._btn_default.clicked.connect(self._select_default)
        self._btn_verify = QPushButton("Verify")
        self._btn_verify.setToolTip("Check the sha256 of every file that is here.")
        self._btn_verify.clicked.connect(self._on_verify)
        self._btn_download = QPushButton("Download selected")
        self._btn_download.clicked.connect(self._on_download)
        self._btn_export = QPushButton("Export pack...")
        self._btn_export.setToolTip(
            "Copy the selected models into a folder for an offline machine "
            "(MANIFEST.json + LICENSES/, the same pack the Nuke suite reads)."
        )
        self._btn_export.clicked.connect(self._on_export)
        self._btn_import = QPushButton("Import pack...")
        self._btn_import.setToolTip(
            "Copy models from a pack folder into the cache, checking every file."
        )
        self._btn_import.clicked.connect(self._on_import)
        for b in (
            self._btn_default,
            self._btn_verify,
            self._btn_download,
            self._btn_export,
            self._btn_import,
        ):
            row.addWidget(b)
        row.addStretch()
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        row.addWidget(close)
        lay.addLayout(row)

        self._panel = QWidget()
        pl = QVBoxLayout(self._panel)
        pl.setContentsMargins(0, 4, 0, 4)
        self._line = QLabel()
        self._line.setWordWrap(True)
        self._line.setTextFormat(Qt.TextFormat.PlainText)
        pl.addWidget(self._line)
        bar_row = QHBoxLayout()
        self._bar = QProgressBar()
        self._bar.setTextVisible(True)
        bar_row.addWidget(self._bar, 1)
        self._btn_cancel = QPushButton("Cancel")
        self._btn_cancel.setToolTip("What is finished stays. The next try goes on from there.")
        self._btn_cancel.clicked.connect(self._on_cancel)
        bar_row.addWidget(self._btn_cancel)
        self._btn_again = QPushButton("Try again")
        self._btn_again.clicked.connect(self._on_again)
        bar_row.addWidget(self._btn_again)
        bar_row.addStretch(0)
        pl.addLayout(bar_row)
        self._panel.hide()
        lay.addWidget(self._panel)

        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(2000)
        lay.addWidget(self._log, 1)
        hint = QLabel(
            "Double-click a model to open its page. Research-only and GPL models ask you to "
            "tick their licence before they are downloaded, exported or imported."
        )
        hint.setStyleSheet("color: #888;")
        lay.addWidget(hint)
        for m in self._manifest.models:
            if m.licence.conditions:
                terms = QLabel(
                    f"{m.label.split(' - ')[0]} - {m.licence.conditions} "
                    f"({terms_note.link(m.licence.terms_url, 'terms')}). {m.licence.attribution}. "
                    f"{m.note}".rstrip()
                )
                terms.setOpenExternalLinks(True)
                terms.setWordWrap(True)
                terms.setStyleSheet("color: #aaa;")
                lay.addWidget(terms)

        self._fill(mm.statuses(self._manifest.models, self._dirs))

    # ---------------------------------------------------------------- table
    def _visible_specs(self) -> list[mm.ModelSpec]:
        show = self._show_nc.isChecked()
        return [m for m in self._manifest.models if show or m.licence.commercial]

    def _fill(self, sts: list[mm.ModelStatus]) -> None:
        for st in sts:
            self._status[st.spec.id] = st
        specs = self._visible_specs()
        checked = set(self.selected_ids())
        self._table.setRowCount(len(specs))
        for r, s in enumerate(specs):
            cur = self._status.get(s.id)
            box = QTableWidgetItem()
            box.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            box.setCheckState(Qt.CheckState.Checked if s.id in checked else Qt.CheckState.Unchecked)
            box.setData(Qt.ItemDataRole.UserRole, s.id)
            self._table.setItem(r, 0, box)
            cells = [
                s.label,
                ", ".join(s.passes),
                mm.human_bytes(s.total_bytes),
                s.licence.id,
                s.licence.short + (" - login" if s.gated else ""),
                "yes" if s.default_set else "",
                cur.state if cur else "?",
            ]
            for c, text in enumerate(cells, start=1):
                item = QTableWidgetItem(text)
                tip = "\n".join(mm.licence_lines(s))
                if cur and cur.detail:
                    tip += "\n" + cur.detail
                item.setToolTip(tip)
                if c == 7 and cur:
                    item.setForeground(_qcolor(_STATE_COLOUR.get(cur.state, "#ccc")))
                if c == 5 and s.licence.restricted:
                    item.setForeground(_qcolor("#e0a040"))
                self._table.setItem(r, c, item)

    def selected_ids(self) -> list[str]:
        out = []
        for r in range(self._table.rowCount()):
            it = self._table.item(r, 0)
            if it is not None and it.checkState() == Qt.CheckState.Checked:
                out.append(str(it.data(Qt.ItemDataRole.UserRole)))
        return out

    def set_selected(self, ids: list[str]) -> None:
        want = set(ids)
        for r in range(self._table.rowCount()):
            it = self._table.item(r, 0)
            if it is not None:
                mid = str(it.data(Qt.ItemDataRole.UserRole))
                it.setCheckState(Qt.CheckState.Checked if mid in want else Qt.CheckState.Unchecked)

    def _select_default(self) -> None:
        self.set_selected([m.id for m in self._manifest.default_set()])

    def _open_page(self, row: int, _col: int) -> None:
        from PySide6.QtCore import QUrl

        it = self._table.item(row, 0)
        if it is None:
            return
        page = self._manifest.get(str(it.data(Qt.ItemDataRole.UserRole))).page
        if page:
            QDesktopServices.openUrl(QUrl(page))

    # ---------------------------------------------------------------- setting
    def _on_show_nc(self, on: bool) -> None:
        if on:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Information)
            box.setWindowTitle("Show research-only models")
            box.setText(
                "These models are for research only. Their results are not "
                "for paid work.\n\n"
                "Each one shows its licence and asks for your tick before it is downloaded. "
                "A run that uses one asks you to confirm."
            )
            tick = QCheckBox("I understand: these models are not for paid work.")
            box.setCheckBox(tick)
            box.setStandardButtons(
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel
            )
            if box.exec() != QMessageBox.StandardButton.Ok or not tick.isChecked():
                self._show_nc.blockSignals(True)
                self._show_nc.setChecked(False)
                self._show_nc.blockSignals(False)
                return
        set_show_noncommercial(on)
        self._fill([])
        self.noncommercial_toggled.emit(on)

    # ---------------------------------------------------------------- actions
    def _busy(self, busy: bool) -> None:
        for b in (
            self._btn_default,
            self._btn_verify,
            self._btn_download,
            self._btn_export,
            self._btn_import,
            self._show_nc,
        ):
            b.setEnabled(not busy)

    def _say(self, msg: str) -> None:
        self._log.appendPlainText(msg)

    def _run(
        self, fn: Callable[[Callable[[str], None]], Any], after: Callable[[Any], None]
    ) -> None:
        self._busy(True)
        # The error of a stopped download can keep the last worker in a cycle. Free it
        # here: Python might do it in the new thread, and Qt objects must go in this one.
        self._thread = self._worker = None
        gc.collect()
        thread = QThread(self)
        worker = _Worker(fn)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._say)
        self._after = after
        worker.done.connect(self._on_done)
        self._thread, self._worker = thread, worker
        thread.start()

    def _on_done(self, result: Any, err: str) -> None:
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait()
        self._busy(False)
        if err:
            self._say(f"ERROR: {err}")
            self._panel.hide()
        else:
            self._after(result)
        if self._close_when_done:
            self.close()

    def _specs(self) -> list[mm.ModelSpec]:
        ids = self.selected_ids()
        if not ids:
            QMessageBox.information(self, "Models", "Tick the models first (left column).")
        return [self._manifest.get(i) for i in ids]

    def _on_verify(self) -> None:
        specs = [self._manifest.get(i) for i in self.selected_ids()] or self._visible_specs()
        dirs = self._dirs

        def work(say: Callable[[str], None]) -> list[mm.ModelStatus]:
            return mm.statuses(specs, dirs, deep=True, progress=say)

        def after(sts: list[mm.ModelStatus]) -> None:
            self._fill(sts)
            self._say(mm.verify_summary(sts))

        self._run(work, after)

    def _licence_ok(self, specs: list[mm.ModelSpec], what: str) -> list[str] | None:
        """Show the licences; returns the accepted ids, or None when cancelled."""
        dlg = LicenceDialog(specs, f"Licences: {what}", self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        if what == "download":
            terms_note.show_once(
                self, terms_note.entries_with_terms(p for s in specs for p in s.passes)
            )
        return dlg.accepted_ids()

    def _on_download(self) -> None:
        specs = [s for s in self._specs() if s.downloadable]
        if not specs:
            return
        accepted = self._licence_ok(specs, "download")
        if accepted is not None:
            self._start_download(specs, accepted)

    def _start_download(self, specs: list[mm.ModelSpec], accepted: list[str]) -> None:
        d = self._download = _Download(specs, accepted, self._dirs)
        d.starting.connect(self._on_model_start)
        d.bytes_done.connect(self._on_bytes)
        d.finished.connect(self._on_model_end)
        for s in specs:
            self._set_state(s.id, "waiting")
        self._line.setText("Connecting...")
        self._bar.setRange(0, 0)  # moves by itself until the first bytes
        self._bar.show()
        self._btn_cancel.setText("Cancel")
        self._btn_cancel.setEnabled(True)
        self._btn_cancel.show()
        self._btn_again.hide()
        self._panel.show()
        self._quiet.start()
        self._run(d.run_all, self._on_download_end)

    def _row(self, mid: str) -> int:
        for r in range(self._table.rowCount()):
            it = self._table.item(r, 0)
            if it is not None and it.data(Qt.ItemDataRole.UserRole) == mid:
                return r
        return -1

    def _set_state(self, mid: str, text: str, tip: str = "") -> None:
        """The last column ("Here") of a model's row."""
        r = self._row(mid)
        it = self._table.item(r, len(self.COLS) - 1) if r >= 0 else None
        if it is not None:
            it.setText(text)
            it.setForeground(_qcolor(_STATE_COLOUR.get(text, "#6ab0f0")))
            if tip:
                it.setToolTip(tip)

    def _head(self, d: _Download) -> str:
        ids = [s.id for s in d.specs]
        spec = d.specs[ids.index(d.current)]
        return f"Model {ids.index(d.current) + 1} of {len(ids)}: {_name(spec)}"

    def _on_model_start(self, mid: str) -> None:
        d = self._download
        if d is None:
            return
        d.start_model(mid)
        self._set_state(mid, "connecting")
        row = self._table.item(self._row(mid), 1)
        if row is not None:
            self._table.scrollToItem(row)
        if not d.follow.cancelled:
            self._line.setText(f"{self._head(d)}, connecting...")

    def _on_bytes(self, done: int, total: int) -> None:
        d = self._download
        if d is None or d.follow.cancelled or not d.current:
            return
        d.note(done, total)
        if not done:
            return
        all_done, all_total = d.overall()
        self._bar.setRange(0, 1000)
        self._bar.setValue(int(1000 * all_done / max(1, all_total)))
        words = [self._head(d), _of(done, total)]
        if done >= total:
            self._set_state(d.current, "checking")
            words.append("checking the files...")
        else:
            self._set_state(d.current, f"downloading {100 * done // max(1, total)} %")
            speed = d.speed()
            if speed > 0:
                words += [f"{speed / 1e6:.1f} MB/s", _time_left((all_total - all_done) / speed)]
        self._line.setText(", ".join(words))

    def _on_quiet(self) -> None:
        d = self._download
        if d is None or not self._working():
            self._quiet.stop()
        elif d.quiet_for() > 5 and not d.follow.cancelled:
            self._line.setText(
                f"{self._head(d)}, waiting for the server ({d.quiet_for():.0f} s without data)..."
            )

    def _on_model_end(self, result: mm.DownloadResult) -> None:
        d = self._download
        if d is None:
            return
        d.results.append(result)
        if result.ok and result.status is not None:
            self._status[result.spec.id] = replace(result.status, state="installed")
            self._set_state(result.spec.id, "installed")
        else:
            self._set_state(result.spec.id, "failed", result.error)
            self._say(f"FAILED: {_name(result.spec)}: {result.error}")
        all_done, all_total = d.overall()
        if all_done:
            self._bar.setRange(0, 1000)
            self._bar.setValue(int(1000 * all_done / max(1, all_total)))

    def _on_cancel(self) -> None:
        d = self._download
        if d is not None and self._working():
            self._btn_cancel.setEnabled(False)
            self._line.setText("Stopping...")
            d.follow.cancel()

    def _on_download_end(self, _results: list[mm.DownloadResult]) -> None:
        d = self._download
        if d is None:
            return
        good = [r for r in d.results if r.ok]
        failed = [r for r in d.results if not r.ok]
        for s in d.left():
            if s.id not in {r.spec.id for r in failed}:  # stopped or not started: what is there now
                self._status[s.id] = mm.model_status(s, d.dirs)
                self._set_state(s.id, self._status[s.id].state)
        counts = f"{len(good)} installed" + (f", {len(failed)} failed" if failed else "")
        if d.follow.cancelled:
            text = (
                f"Stopped: {counts}, {len(d.left()) - len(failed)} not finished. "
                "What is here stays, the next try goes on from there."
            )
        else:
            text = f"Finished: {counts}."
        self._say(text)
        self._line.setText("\n".join([text, *(f"-  {_name(r.spec)}: {r.error}" for r in failed)]))
        self._bar.hide()
        self._btn_cancel.hide()
        self._btn_again.setText("Go on" if d.follow.cancelled else "Try again")
        self._btn_again.setVisible(bool(d.left()))

    def _on_again(self) -> None:
        if self._download is not None and not self._working():
            self._start_download(self._download.left(), self._download.accepted)

    def _on_export(self) -> None:
        specs = self._specs()
        if not specs:
            return
        folder = QFileDialog.getExistingDirectory(self, "Export pack to folder")
        if not folder:
            return
        accepted = (
            self._licence_ok(specs, "export") if any(s.licence.restricted for s in specs) else []
        )
        if accepted is None:
            return
        dirs = self._dirs

        def work(say: Callable[[str], None]) -> mm.PackReport:
            from live_action_aov import __version__

            return mm.export_pack(specs, Path(folder), dirs, accepted, say, __version__)

        self._run(work, lambda rep: self._report(rep, "exported"))

    def _on_import(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Import pack from folder")
        if not folder:
            return
        ids = mm.pack_models(folder)
        known = [self._manifest.get(i) for i in ids if i in self._manifest.ids()]
        if not known:
            QMessageBox.information(self, "Models", "No LiveActionAOV models in that pack.")
            return
        accepted = (
            self._licence_ok(known, "import") if any(s.licence.restricted for s in known) else []
        )
        if accepted is None:
            return
        dirs = self._dirs

        def work(say: Callable[[str], None]) -> mm.PackReport:
            return mm.import_pack(folder, dirs, ids, accepted, say)

        def after(rep: mm.PackReport) -> None:
            self._report(rep, "imported")
            self._fill(mm.statuses(self._manifest.models, self._dirs))

        self._run(work, after)

    def _report(self, rep: mm.PackReport, verb: str) -> None:
        self._say(
            f"{len(rep.copied)} file(s) {verb} ({mm.human_bytes(rep.bytes_copied)}), "
            f"{len(rep.skipped)} already there."
        )
        for r in rep.refused:
            self._say(f"  not done: {r}")

    def _working(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    def _may_close(self) -> bool:
        if not self._working():
            return True
        d = self._download
        if d is None or not self._btn_cancel.isVisibleTo(self):
            QMessageBox.information(self, "Models", "Still working: wait for it to finish.")
            return False
        if not d.follow.cancelled:
            yes = QMessageBox.question(
                self,
                "Models",
                "A download is running. Stop it and close the window?\n\n"
                "What is here stays, and the next try goes on from there.",
            )
            if yes != QMessageBox.StandardButton.Yes or not self._working():
                return not self._working()
            self._on_cancel()
        self._close_when_done = True
        return False

    def reject(self) -> None:  # Esc
        if self._may_close():
            super().reject()

    def closeEvent(self, event: Any) -> None:
        if not self._may_close():
            event.ignore()
            return
        super().closeEvent(event)


def _qcolor(hex_: str) -> Any:
    from PySide6.QtGui import QBrush, QColor

    return QBrush(QColor(hex_))


__all__ = ["LicenceDialog", "ModelsDialog", "set_show_noncommercial", "show_noncommercial"]
