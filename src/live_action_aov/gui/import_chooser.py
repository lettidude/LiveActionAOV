# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Import dialogs: pick a plate (file or folder) and choose what to import.

- `PlateFileDialog`: the "Add shot..." browser. It shows the files (EXR, PNG,
  JPG, TIFF frames and movies): pick a frame, a movie, or press "Use this
  folder" to import a whole folder.
- `ImportChooserDialog`: what a folder holds, one row per sequence or movie,
  with a tick box each. Movies that look like the preview of a sequence next
  to them start unticked.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from live_action_aov.io.media_scan import (
    IMAGE_EXTS,
    MOVIE_EXTS,
    FoundMovie,
    FoundSequence,
    ScanResult,
)

_IMAGE_FILTER = " ".join(f"*{e}" for e in IMAGE_EXTS)
_MOVIE_FILTER = " ".join(f"*{e}" for e in MOVIE_EXTS)
NAME_FILTERS = [
    f"Plates and movies ({_IMAGE_FILTER} {_MOVIE_FILTER})",
    f"Image sequences ({_IMAGE_FILTER})",
    f"Movies ({_MOVIE_FILTER})",
    "All files (*)",
]


class PlateFileDialog(QFileDialog):
    """A file browser that also accepts the folder it is showing.

    Qt's own dialog (not the system one): the system folder picker hides the
    files, so an artist could not see what a folder held.
    """

    def __init__(self, parent: QWidget | None = None, start_dir: str = "") -> None:
        super().__init__(parent, "Add shot: pick a frame, a movie or a folder", start_dir)
        self.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        self.setFileMode(QFileDialog.FileMode.ExistingFile)
        self.setNameFilters(NAME_FILTERS)
        self._folder: Path | None = None
        btn = QPushButton("Use this folder")
        btn.setToolTip(
            "Import from the folder shown above: LiveActionAOV lists the sequences and "
            "movies it holds and you tick what to import."
        )
        btn.clicked.connect(self._use_folder)
        layout = self.layout()
        if layout is not None and hasattr(layout, "addWidget"):
            # The Qt dialog's grid: put the button under the file-type row.
            try:
                layout.addWidget(btn, layout.rowCount(), 0, 1, -1)  # type: ignore[call-arg, attr-defined]
            except TypeError:
                layout.addWidget(btn)

    def _use_folder(self) -> None:
        # A folder selected in the list wins over the folder being shown.
        picked = [Path(p) for p in self.selectedFiles() if Path(p).is_dir()]
        self._folder = picked[0] if picked else Path(self.directory().absolutePath())
        self.done(QDialog.DialogCode.Accepted)

    def chosen_path(self) -> Path | None:
        if self._folder is not None:
            return self._folder
        files = self.selectedFiles()
        return Path(files[0]) if files else None


def _frames_text(item: FoundSequence | FoundMovie) -> str:
    if isinstance(item, FoundSequence):
        a, b = item.frame_range
        text = f"{a}-{b}  ({item.count})"
        if item.missing:
            text += f"  {item.missing} missing"
        return text
    if item.frames:
        fps = f" @ {item.fps:.3f}".rstrip("0").rstrip(".") if item.fps else ""
        return f"{item.frames} frames{fps}"
    return "?"


def _res_text(item: FoundSequence | FoundMovie) -> str:
    return f"{item.resolution[0]} x {item.resolution[1]}" if item.resolution else "?"


def _note_text(item: FoundSequence | FoundMovie) -> str:
    if isinstance(item, FoundMovie):
        if item.likely_preview:
            return f"likely a preview of {item.preview_of}"
        return "converted to frames once, on import"
    return "in a subfolder" if item.in_subfolder else ""


class ImportChooserDialog(QDialog):
    """Tick what to import from a folder; each ticked row becomes a shot."""

    COLUMNS = ("Plate", "Kind", "Frames", "Resolution", "Format", "Note")

    def __init__(self, scan: ScanResult, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Import from {scan.root.name}")
        self._items = scan.items
        n_seq, n_mov = len(scan.sequences), len(scan.movies)
        head = QLabel(
            f"<b>{scan.root}</b><br/>"
            f"Found {n_seq} image sequence{'s' * (n_seq != 1)} and "
            f"{n_mov} movie{'s' * (n_mov != 1)}. Tick what to import: each becomes a shot. "
            "Movies are converted to frames once, inside the shot's output folder."
        )
        head.setWordWrap(True)

        self._table = QTableWidget(len(self._items), len(self.COLUMNS))
        self._table.setHorizontalHeaderLabels(self.COLUMNS)
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        for row, item in enumerate(self._items):
            name = QTableWidgetItem(item.display_name)
            name.setFlags(name.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            name.setCheckState(
                Qt.CheckState.Checked if scan.default_ticked(item) else Qt.CheckState.Unchecked
            )
            name.setToolTip(str(item.path if isinstance(item, FoundMovie) else item.first_file))
            self._table.setItem(row, 0, name)
            kind = "Movie" if isinstance(item, FoundMovie) else "Sequence"
            for col, text in enumerate(
                (kind, _frames_text(item), _res_text(item), item.format_label, _note_text(item)),
                start=1,
            ):
                self._table.setItem(row, col, QTableWidgetItem(text))
        hh = self._table.horizontalHeader()
        for col in range(len(self.COLUMNS) - 1):
            hh.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(len(self.COLUMNS) - 1, QHeaderView.ResizeMode.Stretch)

        all_btn = QPushButton("Tick all")
        all_btn.clicked.connect(lambda: self._set_all(True))
        none_btn = QPushButton("Untick all")
        none_btn.clicked.connect(lambda: self._set_all(False))
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Import")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        bar = QHBoxLayout()
        bar.addWidget(all_btn)
        bar.addWidget(none_btn)
        bar.addStretch()
        bar.addWidget(buttons)

        layout = QVBoxLayout(self)
        layout.addWidget(head)
        layout.addWidget(self._table)
        layout.addLayout(bar)
        self.resize(1200, min(640, 160 + 34 * len(self._items)))

    def _tick(self, row: int) -> QTableWidgetItem:
        cell = self._table.item(row, 0)
        assert cell is not None
        return cell

    def _set_all(self, on: bool) -> None:
        for row in range(self._table.rowCount()):
            self.set_checked(row, on)

    def set_checked(self, row: int, on: bool) -> None:
        self._tick(row).setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    def chosen(self) -> list[FoundSequence | FoundMovie]:
        return [
            item
            for row, item in enumerate(self._items)
            if self._tick(row).checkState() == Qt.CheckState.Checked
        ]


__all__ = ["NAME_FILTERS", "ImportChooserDialog", "PlateFileDialog"]
