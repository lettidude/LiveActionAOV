# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""The "Start from" row of the Passes tab: add the 3D background to a run
that is already there (`core.earlier_run`).

Shown only when the shot has a finished run. Picking a version sets
`ShotState.add_to`; the artist's own ticks are not touched, and they are back
as soon as the row says "Nothing, new run" again.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from live_action_aov.core import earlier_run
from live_action_aov.core.earlier_run import EarlierRun, EarlierRunError, RunChoice
from live_action_aov.core.output_layout import version_dirs
from live_action_aov.gui.pass_catalog import pass_label
from live_action_aov.gui.shot_list import choose_colorspace
from live_action_aov.gui.shot_state import ShotRegistry, ShotState
from live_action_aov.gui.submit_worker import _build_pass_configs, _shot_state_to_core_shot
from live_action_aov.gui.theme import wrapping

_NEW = "Nothing, new run"
_BACKGROUND = "splat_gsplat"


def add_problem(shot: ShotState) -> str:
    """Why this shot cannot be added to the version it starts from, in one
    sentence, or "" (also for a run of its own). Reads the earlier files."""
    if not shot.add_to:
        return ""
    try:
        earlier_run.prepare(_shot_state_to_core_shot(shot), list(_build_pass_configs(shot)))
    except (EarlierRunError, ValueError) as e:
        return str(e)
    return ""


def settings_problem(shot: ShotState, run: EarlierRun) -> str:
    """The settings that differ from the earlier run, or ""."""
    try:
        return earlier_run.difference_message(run, _shot_state_to_core_shot(shot))
    except ValueError as e:
        return str(e)


def plate_problem(shot: ShotState, run: EarlierRun) -> str:
    """Why the shot's plate is not the one the earlier run read, or ""."""
    try:
        earlier_run.check_plate(run, _shot_state_to_core_shot(shot))
    except (EarlierRunError, ValueError) as e:
        return str(e)
    return ""


def use_settings(shot: ShotState, run: EarlierRun) -> None:
    """Set the shot to what the earlier run was made with."""
    was, inp = run.report.shot, run.report.input
    assert inp is not None
    frames = (int(was.frame_range[0]), int(was.frame_range[1]))
    shot.work_range = None if frames == tuple(shot.frame_range) else frames
    shot.crop = was.crop
    shot.proxy_long_edge = was.proxy_long_edge or None
    if inp.pixel_aspect is not None:
        shot.pixel_aspect = inp.pixel_aspect
    if inp.colorspace_used and shot.effective_colorspace() != inp.colorspace_used:
        choose_colorspace(shot, inp.colorspace_used)


class StartFrom(QWidget):
    def __init__(self, registry: ShotRegistry) -> None:
        super().__init__()
        self._registry = registry
        self._shot: ShotState | None = None
        self._choices: list[RunChoice] = []
        self._read: tuple[object, ...] = ()  # what `_choices` was read for
        self._plate: tuple[object, str] = (None, "")  # (checked for, what is wrong)

        self.combo = QComboBox()
        self.combo.setToolTip(
            "Add the 3D background to a run you already have: its camera and mattes are used "
            "again, and the new version only holds the background. Its comp reads both, so "
            "keep the version folders next to each other."
        )
        # The longest line must not make the tab wider than the panel.
        self.combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.combo.setMinimumContentsLength(12)
        self.combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.combo.activated.connect(self._on_picked)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Start from:"))
        row.addWidget(self.combo, stretch=1)

        self.adds = QLabel("")
        self.adds.setStyleSheet("color: #ffffff; font-weight: 600;")
        self.already = QLabel("")
        self.already.setStyleSheet("color: #a8abb0;")
        self.rest = QLabel("Anything else needs a new run.")
        self.rest.setStyleSheet("color: #8f9196; font-size: 8pt;")
        self.older = QLabel("")
        self.older.setStyleSheet("color: #8f9196; font-size: 8pt;")
        self.differs = QLabel("")
        self.differs.setStyleSheet("color: #e0a040;")
        self.use_btn = QPushButton("")
        self.use_btn.clicked.connect(self._on_use_settings)
        self.panel = QWidget()
        box = QVBoxLayout(self.panel)
        box.setContentsMargins(0, 8, 0, 0)
        box.setSpacing(8)
        for w in (self.adds, self.already, self.differs, self.use_btn, self.rest, self.older):
            if isinstance(w, QLabel):
                w.setWordWrap(True)
            box.addWidget(w)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 4)
        lay.addLayout(row)
        lay.addWidget(self.panel)
        self.setVisible(False)

    # ------------------------------------------------------------------

    def show_shot(self, shot: ShotState | None) -> None:
        self._shot = shot
        root = shot.resolve_output_dir() if shot is not None else None
        self._refresh_choices(shot, root)
        if shot is not None and shot.add_to and self._run() is None:
            shot.add_to = ""  # another output folder, or the version is gone
        self.setVisible(bool(self._choices))
        self._fill_combo()
        self._fill_panel()

    def _refresh_choices(self, shot: ShotState | None, root: Path | None) -> None:
        """Read the reports again only when there may be a new one: this is
        called for every move of a slider."""
        if shot is None or root is None:
            self._choices, self._read = [], ()
            return
        read = (id(shot), root, shot.status, tuple(d.name for d in version_dirs(root)))
        if read != self._read:
            self._choices, self._read = earlier_run.run_choices(root), read

    def _run(self) -> EarlierRun | None:
        want = self._shot.add_to if self._shot is not None else ""
        return next((c.run for c in self._choices if c.label == want and _why_not(c) == ""), None)

    def _fill_combo(self) -> None:
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem(_NEW, "")
        for c in self._choices:
            why = _why_not(c)
            text = f"{c.label}  ({c.when})" if c.when else c.label
            self.combo.addItem(text, c.label)
            i = self.combo.count() - 1
            if why:
                self.combo.setItemData(i, why, Qt.ItemDataRole.ToolTipRole)
                model = self.combo.model()
                assert isinstance(model, QStandardItemModel)
                model.item(i).setEnabled(False)
        want = self._shot.add_to if self._shot is not None else ""
        self.combo.setCurrentIndex(max(self.combo.findData(want), 0))
        self.combo.blockSignals(False)

    def _fill_panel(self) -> None:
        run = self._run()
        self.panel.setVisible(run is not None)
        if run is None or self._shot is None:
            return
        done = earlier_run.done_passes(run)
        again = " (again: the comp takes the new one)" if _BACKGROUND in done else ""
        self.adds.setText(f"This run adds: 3D background{again}")
        self.already.setText(
            f"Already in {run.label}: " + ", ".join(pass_label(p) for p in done) + "."
        )
        older = earlier_run.weaker_plate_check(run)
        self.older.setText(older)
        self.older.setVisible(bool(older))
        plate = self._plate_problem(self._shot, run)
        problem = "" if plate else settings_problem(self._shot, run)
        self.differs.setText(wrapping(plate) if plate else problem)
        self.differs.setVisible(bool(plate or problem))
        self.use_btn.setText(f"Use {run.label}'s settings")
        self.use_btn.setVisible(bool(problem))

    def _plate_problem(self, shot: ShotState, run: EarlierRun) -> str:
        """Said when the version is picked, not only at Run (which looks again).
        Kept, because it reads the plate's file list and this is called often."""
        key = (id(shot), shot.folder, shot.sequence_pattern, shot.resolution, run.folder)
        if key != self._plate[0]:
            self._plate = (key, plate_problem(shot, run))
        return self._plate[1]

    # ------------------------------------------------------------------

    def _on_picked(self, index: int) -> None:
        if self._shot is None:
            return
        self._shot.add_to = str(self.combo.itemData(index) or "")
        self._plate = (None, "")
        self._registry.notify_updated(self._shot)

    def _on_use_settings(self) -> None:
        run = self._run()
        if self._shot is None or run is None:
            return
        use_settings(self._shot, run)
        self._registry.notify_updated(self._shot)


def _why_not(choice: RunChoice) -> str:
    """Why this version cannot be picked here ("" = it can)."""
    if choice.problem or choice.run is None:
        return choice.problem or "It cannot be read."
    inp = choice.run.report.input
    if inp is not None and not inp.display_transform:
        return (
            f"{choice.label} was made on the command line without the display transform: "
            "add to it there (--add-to)."
        )
    return ""


__all__ = ["StartFrom", "add_problem", "plate_problem", "settings_problem", "use_settings"]
