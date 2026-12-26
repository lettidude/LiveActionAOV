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

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QSettings, Qt, QThread, Signal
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
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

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
            self.done.emit(None, f"{type(e).__name__}: {e}")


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
        thread = QThread(self)
        worker = _Worker(fn)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._say)

        def _done(result: Any, err: str) -> None:
            thread.quit()
            self._busy(False)
            if err:
                self._say(f"ERROR: {err}")
            else:
                after(result)

        worker.done.connect(_done)
        self._thread, self._worker = thread, worker
        thread.start()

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
            bad = [s.spec.id for s in sts if s.bad]
            self._say(
                f"Verify: {len(sts)} checked"
                + (f", damaged: {', '.join(bad)}" if bad else ", all files match.")
            )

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
        if accepted is None:
            return
        dirs = self._dirs

        def work(say: Callable[[str], None]) -> list[mm.ModelStatus]:
            out = []
            for s in specs:
                out.append(mm.download(s, dirs, accepted, progress=say))
            return out

        def after(sts: list[mm.ModelStatus]) -> None:
            self._fill(sts)
            self._say("Download finished.")

        self._run(work, after)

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

    def closeEvent(self, event: Any) -> None:
        if self._thread is not None and self._thread.isRunning():
            QMessageBox.information(self, "Models", "Still working: wait for it to finish.")
            event.ignore()
            return
        super().closeEvent(event)


def _qcolor(hex_: str) -> Any:
    from PySide6.QtGui import QBrush, QColor

    return QBrush(QColor(hex_))


__all__ = ["LicenceDialog", "ModelsDialog", "set_show_noncommercial", "show_noncommercial"]
