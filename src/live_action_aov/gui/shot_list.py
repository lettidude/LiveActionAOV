"""Shot list panel — left of the three-panel main window.

A `QListWidget` with an "Add shot…" button at the top. Each list entry
shows the shot name + frame count; selection emits through the shared
`ShotRegistry` so the viewport and inspector refresh together.

"Add shot" opens a file browser that shows the files: pick a frame, a
movie or a folder. Plates are EXR, PNG, JPG or TIFF sequences, or movies
(converted once to frames, `io.movie_ingest`). A folder is scanned
(`io.media_scan`, one level of subfolders, LAOV's own outputs skipped):
one clear plate imports straight away, otherwise a chooser lists every
sequence and movie and the artist ticks what to import (a movie that looks
like the preview of a sequence next to it starts unticked). Each plate's
first frame is probed for colorspace, then a `ShotState` is registered.
Drag and drop of folders and files onto the list goes the same way.

Pass the discovery errors through to a `QMessageBox` so a bad folder
gives a loud, recoverable failure rather than a silent no-op.
"""

from __future__ import annotations

import html
import logging
from pathlib import Path

import numpy as np
from PySide6.QtCore import QModelIndex, QPersistentModelIndex, QPoint, QSettings, QSize, Qt, QUrl
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QFontMetrics,
    QFontMetricsF,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from live_action_aov.core.output_layout import version_dirs
from live_action_aov.core.pass_base import DisplayTransformParams
from live_action_aov.gui.shot_state import ShotRegistry, ShotState
from live_action_aov.io.colorspace_detect import detect_colorspace
from live_action_aov.io.display_transform import DisplayTransform
from live_action_aov.io.media_scan import (
    FORMAT_LABELS,
    FoundMovie,
    FoundSequence,
    is_image,
    is_movie,
    probe_image_size,
    scan_folder,
    sequence_for_file,
)
from live_action_aov.io.oiio_io import read_exr

_log = logging.getLogger(__name__)

_NOTHING_FOUND = (
    "No plate found in {where}.\n\nLiveActionAOV imports EXR, PNG, JPG and TIFF "
    "sequences (frame number at the end of the name: shot.1001.exr) and movies "
    "(.mov, .mp4, .mxf...)."
)


class ShotListPanel(QWidget):
    def __init__(self, registry: ShotRegistry) -> None:
        super().__init__()
        self._registry = registry

        self._list = QListWidget()
        self._list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self._list.currentItemChanged.connect(self._on_selection_changed)
        # When the user toggles the per-shot checkbox we need to mirror
        # it onto ShotState.queued. `itemChanged` fires for any item
        # data change (including colour updates from rebuild), so we
        # guard reentrancy with a flag.
        self._list.itemChanged.connect(self._on_item_changed)
        self._list.setTextElideMode(Qt.TextElideMode.ElideRight)
        # Every row fits the panel, so there is nothing to scroll to.
        self._list.setItemDelegate(_RowDelegate(self._list))
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._list.customContextMenuRequested.connect(self._on_context_menu)
        self._suppress_item_change = False
        # Pin a minimum width so the "Add shot…" button + shortest shot
        # name don't clip when the splitter is squashed.
        self.setMinimumWidth(180)

        add_btn = QPushButton("Add shot…")
        add_btn.clicked.connect(self._on_add_clicked)

        remove_btn = QPushButton("Remove")
        remove_btn.setToolTip("Remove the selected shot (Delete / Backspace).")
        remove_btn.clicked.connect(self._on_remove_clicked)

        top = QHBoxLayout()
        top.addWidget(add_btn)
        top.addWidget(remove_btn)
        top.addStretch()

        # Keyboard shortcut: Delete / Backspace on a focused list row.
        # Scope to the list widget so global typing elsewhere isn't
        # swallowed — Qt treats "WidgetShortcut" as "only when this
        # widget has focus".
        for key in (QKeySequence.StandardKey.Delete, QKeySequence("Backspace")):
            sc = QShortcut(key, self._list)
            sc.setContext(Qt.ShortcutContext.WidgetShortcut)
            sc.activated.connect(self._on_remove_clicked)

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self._list)

        # Drag-and-drop: accept folder drops.
        self.setAcceptDrops(True)

        # Stay in sync when shots are added/removed elsewhere.
        self._registry.shot_added.connect(self._on_shot_added)
        self._registry.shot_removed.connect(self._on_shot_removed)
        # Status changes (running / done / failed) need to refresh the
        # row label so the list is the at-a-glance submit dashboard.
        self._registry.shot_updated.connect(self._on_shot_updated)

    # --- DnD ---

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls()]
        event.acceptProposedAction()
        # Several frames of one sequence dropped together = that sequence once.
        seen: set[tuple[Path, str]] = set()
        for path in paths:
            if path.is_file() and is_image(path):
                seq = sequence_for_file(path)
                key = (path.parent, seq.pattern if seq else path.name)
                if key in seen:
                    continue
                seen.add(key)
            self.import_path(path)

    # --- Actions ---

    def _on_add_clicked(self) -> None:
        from live_action_aov.gui.import_chooser import PlateFileDialog

        start = str(QSettings("LiveActionAOV", "LiveActionAOV").value("last_plate_dir", "") or "")
        dlg = PlateFileDialog(self, start)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        path = dlg.chosen_path()
        if path is None:
            return
        QSettings("LiveActionAOV", "LiveActionAOV").setValue(
            "last_plate_dir", str(path if path.is_dir() else path.parent)
        )
        self.import_path(path)

    def import_path(self, path: Path) -> list[ShotState]:
        """Import whatever `path` is: a folder (scanned, chooser when there is
        a choice), a frame of a sequence, or a movie. Returns the new shots."""
        path = Path(path)
        if path.is_dir():
            return self._import_folder(path)
        if is_movie(path):
            shot = self._add_shot_from_movie(path)
            return [shot] if shot is not None else []
        if is_image(path):
            seq = sequence_for_file(path)
            if seq is None:
                QMessageBox.warning(
                    self,
                    "Not a sequence",
                    f"{path.name} has no frame number at the end of its name, so it is "
                    "not part of a sequence.",
                )
                return []
            seq.resolution = probe_image_size(seq.first_file)
            shot = self._add_shot_from_sequence(seq)
            return [shot] if shot is not None else []
        QMessageBox.warning(self, "Not a plate", _NOTHING_FOUND.format(where=path.name))
        return []

    def _import_folder(self, folder: Path) -> list[ShotState]:
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            scan = scan_folder(folder)
        finally:
            QApplication.restoreOverrideCursor()
        if not scan.items:
            QMessageBox.warning(self, "No plate found", _NOTHING_FOUND.format(where=folder))
            return []
        single = scan.single_clear_item()
        if single is not None:
            chosen: list[FoundSequence | FoundMovie] = [single]
        else:
            from live_action_aov.gui.import_chooser import ImportChooserDialog

            dlg = ImportChooserDialog(scan, self)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return []
            chosen = dlg.chosen()
        added = []
        for item in chosen:
            if isinstance(item, FoundMovie):
                shot = self._add_shot_from_movie(item.path)
            else:
                shot = self._add_shot_from_sequence(item)
            if shot is not None:
                added.append(shot)
        return added

    def _on_remove_clicked(self) -> None:
        item = self._list.currentItem()
        # PySide6 stubs annotate `currentItem()` as never-None; runtime it
        # absolutely can be None when the list is empty. Keep the runtime
        # guard, suppress mypy's stub-driven "unreachable" complaint.
        # `unused-ignore` covers stub updates that fix it upstream.
        if item is None:
            return  # type: ignore[unreachable, unused-ignore]
        shot = item.data(Qt.ItemDataRole.UserRole)
        if shot is not None:
            self._registry.remove(shot)

    def _on_context_menu(self, pos: QPoint) -> None:
        item = self._list.itemAt(pos)
        shot = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if item is None or shot is None:
            return
        self._list.setCurrentItem(item)
        root = shot.resolve_output_dir()
        versions = version_dirs(root) if root is not None else []
        latest = versions[0] if versions else None
        comps = sorted(latest.glob("*.nk")) if latest is not None else []  # top level = the comp

        menu = QMenu(self)
        preview = menu.addAction("Preview output…")
        preview.setEnabled(bool(versions))
        preview.triggered.connect(lambda: self.preview_output(shot))
        out = menu.addAction(
            f"Open output folder ({latest.name})" if latest else "Open output folder"
        )
        out.setEnabled(root is not None and root.is_dir())
        out.triggered.connect(lambda: _open_path(latest or root))
        nk = menu.addAction("Open comp in Nuke")
        nk.setEnabled(bool(comps))
        nk.triggered.connect(lambda: _open_path(comps[0]))
        menu.addSeparator()
        menu.addAction("Open plate folder").triggered.connect(lambda: _open_path(shot.folder))
        menu.addAction("Copy plate path").triggered.connect(
            lambda: QApplication.clipboard().setText(str(shot.folder / shot.sequence_pattern))
        )
        menu.addSeparator()
        menu.addAction("Remove").triggered.connect(lambda: self._registry.remove(shot))
        menu.exec(self._list.viewport().mapToGlobal(pos))

    def preview_output(self, shot: ShotState) -> None:
        root = shot.resolve_output_dir()
        versions = version_dirs(root) if root is not None else []
        if not versions:
            QMessageBox.information(self, "No output yet", f"'{shot.name}' has no runs to preview.")
            return
        from live_action_aov.gui.output_preview import OutputPreviewDialog

        OutputPreviewDialog(shot, versions, self).exec()

    def _add_shot_from_folder(self, folder: Path) -> None:
        """Import a plate folder (kept for callers and tests: same as dropping
        the folder on the list)."""
        self._import_folder(folder)

    def _add_shot_from_sequence(self, seq: FoundSequence) -> ShotState | None:
        first_frame_path = seq.first_file
        # Probe the first frame's header + pixels for colorspace detection.
        # Pixels enable the lying-tag heuristic; the header gives the
        # authoritative answer when it exists.
        try:
            pixels, attrs = read_exr(first_frame_path)
        except Exception as e:
            QMessageBox.warning(self, "Could not read first frame", str(e))
            return None
        h, w = pixels.shape[:2]
        fmt = None if seq.ext == ".exr" else FORMAT_LABELS.get(seq.ext, seq.ext).lower()
        detected = detect_colorspace(
            attrs,
            sample_pixels=pixels,
            image_format=fmt,
            names=(seq.pattern, seq.folder.name),
        )
        par = float(attrs.get("pixelAspectRatio", 1.0)) or 1.0
        shot = ShotState(
            name=seq.shot_name,
            folder=seq.folder,
            sequence_pattern=seq.pattern,
            frame_range=seq.frame_range,
            resolution=(w, h),
            pixel_aspect=par,
            detected=detected,
            current_frame=seq.frame_range[0],
        )
        if seq.shares_folder:
            # Two sequences in one folder must not share one output folder.
            shot.output_external_name = f"{seq.shot_name}_utility"
        return self._register(shot, pixels)

    def _add_shot_from_movie(self, movie: Path) -> ShotState | None:
        """Convert a movie to frames once (inside its shot folder), then add
        the frames as the shot's plate."""
        from live_action_aov.io.movie_ingest import (
            SOURCE_DIR,
            MovieCancelledError,
            convert_movie,
            probe_movie,
        )

        try:
            info = probe_movie(movie)
        except Exception as e:
            QMessageBox.warning(self, "Cannot read movie", str(e))
            return None
        # The shot folder decides where the frames go: build the shot first
        # (session output settings included), then convert into it.
        shot = ShotState(
            name=movie.stem,
            folder=movie.parent,  # replaced by the frames folder below
            sequence_pattern="",
            frame_range=(0, 0),
            resolution=(info.width, info.height),
            source_movie=movie,
        )
        self._inherit_or_remember(shot)
        root = shot.resolve_output_dir()
        if root is None:  # "one root" mode with no root chosen yet
            shot.output_mode = "plate"
            root = shot.resolve_output_dir()
        assert root is not None
        dest = root / SOURCE_DIR

        progress = QProgressDialog(
            f"Converting {movie.name} to frames (once)...", "Cancel", 0, max(info.frames, 1), self
        )
        progress.setWindowTitle("Import movie")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(300)
        try:
            converted = convert_movie(
                movie,
                dest,
                progress=lambda i, n: progress.setValue(min(i, n)),
                cancelled=progress.wasCanceled,
            )
        except MovieCancelledError:
            return None
        except Exception as e:
            QMessageBox.warning(self, "Movie conversion failed", str(e))
            return None
        finally:
            progress.close()

        if converted.outdated_folder is not None and not converted.reused:
            QMessageBox.information(
                self,
                "Movie converted again",
                f"An earlier version converted {movie.name} with wrong levels or "
                f"colours. This shot uses new frames:\n{converted.folder}\n\n"
                f"The old frames are untouched in:\n{converted.outdated_folder}\n\n"
                "Shots and sessions made from them still use the old frames: import the movie "
                "again there. You can delete the old folder when nothing needs it.",
            )

        first_png = converted.folder / converted.pattern.replace(
            "####", f"{converted.frame_range[0]:04d}"
        )
        try:
            pixels, attrs = read_exr(first_png)
        except Exception as e:
            QMessageBox.warning(self, "Could not read first frame", str(e))
            return None
        shot.folder = converted.folder
        shot.sequence_pattern = converted.pattern
        shot.frame_range = converted.frame_range
        shot.current_frame = converted.frame_range[0]
        shot.detected = detect_colorspace(attrs, sample_pixels=pixels)
        return self._register(shot, pixels, inherited=True)

    def _inherit_or_remember(self, shot: ShotState) -> None:
        existing = self._registry.shots()
        if existing:
            _inherit_session_settings(shot, existing[-1])
        else:
            shot.output_external_root = remembered_output_root()
            shot.output_mode = remembered_output_mode()

    def _register(
        self, shot: ShotState, pixels: np.ndarray, *, inherited: bool = False
    ) -> ShotState:
        if not inherited:
            keep_name = shot.output_external_name
            self._inherit_or_remember(shot)
            shot.output_external_name = keep_name
        elif self._registry.shots():
            # The colourspace override rule of `_inherit_session_settings`
            # needs the detection, which a movie only has after conversion.
            template = self._registry.shots()[-1]
            _inherit_colorspace(shot, template)
        seed_exposure(shot, pixels)  # after the colourspace: it is measured in it
        self._registry.add(shot)
        return shot

    # --- Registry → widget sync ---

    def _on_shot_added(self, shot: ShotState) -> None:
        item = QListWidgetItem(_format_item_label(shot))
        item.setData(Qt.ItemDataRole.UserRole, shot)
        # Per-row checkbox drives ShotState.queued — determines which
        # shots Submit local will iterate.
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked if shot.queued else Qt.CheckState.Unchecked)
        # Full info in a tooltip so the label can truncate without losing
        # data — compers hover to confirm frame range + resolution when
        # the panel is sized narrow.
        item.setToolTip(_format_item_tooltip(shot))
        _apply_status_colour(item, shot)
        self._list.addItem(item)
        self._list.setCurrentItem(item)

    def _on_shot_removed(self, shot: ShotState) -> None:
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) is shot:
                self._list.takeItem(i)
                return

    def _on_shot_updated(self, shot: ShotState) -> None:
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) is shot:
                self._suppress_item_change = True
                try:
                    item.setText(_format_item_label(shot))
                    item.setToolTip(_format_item_tooltip(shot))
                    # Keep the checkbox state in sync when another
                    # surface (e.g. a "queue all" button) toggles it.
                    desired = Qt.CheckState.Checked if shot.queued else Qt.CheckState.Unchecked
                    if item.checkState() != desired:
                        item.setCheckState(desired)
                    _apply_status_colour(item, shot)
                finally:
                    self._suppress_item_change = False
                return

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        """Sync the per-row checkbox → ShotState.queued. Called by the
        list whenever item data changes; guarded against reentrant
        refreshes from `_on_shot_updated`."""
        if self._suppress_item_change:
            return
        shot = item.data(Qt.ItemDataRole.UserRole)
        if shot is None:
            return
        new_queued = item.checkState() == Qt.CheckState.Checked
        if shot.queued != new_queued:
            shot.queued = new_queued
            self._registry.notify_updated(shot)

    def _on_selection_changed(
        self, current: QListWidgetItem | None, _previous: QListWidgetItem | None
    ) -> None:
        shot = current.data(Qt.ItemDataRole.UserRole) if current else None
        self._registry.set_current(shot)


def seed_exposure(shot: ShotState, pixels: np.ndarray) -> ShotState:
    """Seed a shot's exposure from one sampled frame, exactly as "Add folder" does.

    Fills `auto_ev`, `auto_ev_source`, `sampled_luma` and sets `exposure_ev`
    (the value the passes will see at submit) to the auto value. Anything that
    builds a `ShotState` outside the shot list (scripts, batch runners) should
    call this too; otherwise the shot is submitted at 0 EV.

    One frame keeps the add step fast and is good enough for the first look;
    the user can refine it with the slider.
    """
    _measure_auto_exposure(shot, pixels)
    shot.exposure_ev = float(shot.auto_ev or 0.0)
    return shot


def _measure_auto_exposure(shot: ShotState, pixels: np.ndarray) -> None:
    auto = _seed_auto_exposure(pixels, shot.effective_colorspace())
    shot.auto_ev = auto.get("ev")
    shot.auto_ev_source = str(auto.get("source", ""))
    shot.sampled_luma = auto.get("sampled_luma")


def choose_colorspace(shot: ShotState, choice: str | None) -> None:
    """Set the shot's colourspace by hand (None = back to Auto) and measure the
    auto exposure again in it. An exposure set by hand is left alone; only the
    auto value next to it (what Reset goes back to) follows."""
    from live_action_aov.gui.preview_loader import DECODE_LOCK, _resolve_frame_path

    before = shot.effective_colorspace()
    shot.override = choice
    if shot.effective_colorspace() == before or shot.auto_ev is None:
        return
    on_auto = shot.exposure_ev == float(shot.auto_ev)
    try:
        with DECODE_LOCK:
            pixels, _attrs = read_exr(_resolve_frame_path(shot, shot.frame_range[0]))
    except Exception as e:  # plate moved or offline: the choice still stands
        _log.warning("%s: auto exposure not measured again (%s)", shot.name, e)
        return
    _measure_auto_exposure(shot, pixels)
    if on_auto:
        shot.exposure_ev = float(shot.auto_ev or 0.0)


def _seed_auto_exposure(pixels: np.ndarray, colorspace: str) -> dict:
    """Run the real `DisplayTransform.analyze_clip` against a single
    sampled frame — returns the `{ev, source, sampled_luma}` dict the
    executor would produce at submit time.

    Previewing with this EV makes the GUI's Transformed mode look like
    what the pipeline will feed the model. The executor re-runs the
    same analysis across N frames at submit; the GUI's one-frame seed
    is a fast approximation of that result.
    """
    # Linearize via the same preview path the viewport uses so the
    # sampled luma is in a consistent scale.
    from live_action_aov.gui.preview_loader import _preview_to_linear

    linear = _preview_to_linear(pixels, colorspace)
    # Trim border pixels (frequently pure black from codec padding)
    # that would drag the median down.
    params = DisplayTransformParams(
        auto_exposure_enabled=True, exposure_anchor="median", exposure_target=0.18
    )
    return DisplayTransform().analyze_clip(
        [linear],
        params,
        working_space="lin_rec709" if colorspace != "acescg" else "acescg",
    )


#: Status -> (the sign in front of the name, the words after it).
_STATUS_MARKER = {
    "new": ("", ""),
    "queued": ("•", "queued"),
    "running": ("⟳", "running"),
    "done": ("✓", "done"),
    "failed": ("✗", "failed"),
    "cancelled": ("■", "cancelled"),
    "skipped": ("»", "skipped by you"),
}

# Foreground colours per status — keeps the default row background so
# selection highlight still reads. "done" lifts to a saturated green,
# "failed" drops to red, "running" glows cyan.
_STATUS_COLOURS: dict[str, QColor] = {
    "running": QColor("#4aa8ff"),
    "done": QColor("#5ec864"),
    "failed": QColor("#e65c5c"),
    "skipped": QColor("#8f9196"),
}


#: A finished run that is not what was asked for (ShotState.last_run_mark).
_RUN_MARK = {"fallback": "fallback used", "failed": "pass failed"}
_RUN_MARK_COLOUR = QColor("#e0a040")


def _apply_status_colour(item: QListWidgetItem, shot: ShotState) -> None:
    colour = _STATUS_COLOURS.get(shot.status)
    if shot.status == "done" and shot.last_run_mark in _RUN_MARK:
        colour = _RUN_MARK_COLOUR
    brush = QBrush(colour) if colour is not None else QBrush()
    item.setForeground(brush)


def _open_path(path: Path | None) -> None:
    if path is not None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def remembered_output_root() -> Path | None:
    """The output root picked last time the GUI ran (QSettings)."""
    v = QSettings("LiveActionAOV", "LiveActionAOV").value("output_root", "")
    return Path(str(v)) if v and Path(str(v)).is_dir() else None


def remembered_output_mode() -> str:
    """ "plate" (next to the plate, default) or "root" - last GUI choice."""
    v = str(QSettings("LiveActionAOV", "LiveActionAOV").value("output_mode", "plate") or "")
    return v if v in ("plate", "root") else "plate"


def remember_output_mode(mode: str) -> None:
    QSettings("LiveActionAOV", "LiveActionAOV").setValue("output_mode", mode)


def remember_output_root(root: Path) -> None:
    QSettings("LiveActionAOV", "LiveActionAOV").setValue("output_root", str(root))


def _inherit_session_settings(shot: ShotState, template: ShotState) -> None:
    """A newly added shot takes the session's output routing, proxy and
    delivery settings from the shots already loaded (they are session-wide:
    the inspector broadcasts them) instead of resetting to defaults (field
    report). A colourspace override carries over too, unless the new
    plate's own header or name says something clear (e.g. ARRI LogC4)."""
    # The shot-folder name stays per shot: inheriting a custom one would
    # send two shots into the same folder.
    for attr in (
        "output_mode",
        "output_external_root",
        "proxy_long_edge",
        "tracker_proxy",
        "delivery_compression",
        "delivery_dtype",
        "delivery_layout",
    ):
        setattr(shot, attr, getattr(template, attr))
    _inherit_colorspace(shot, template)


def _inherit_colorspace(shot: ShotState, template: ShotState) -> None:
    """The previous shot's manual colourspace, unless this plate has an answer
    of its own: a real tag, or one clear colourspace in its name."""
    own = shot.detected is not None and (shot.detected.confident or shot.detected.named)
    if template.override and not own:
        shot.override = template.override


def _status(shot: ShotState) -> tuple[str, str]:
    """(sign, words) for the shot's status; ("", "") for a new one."""
    if shot.status == "queued" and shot.put_off:
        return "◷", "later, starts again"
    if shot.status == "done" and shot.last_run_mark == "skipped":
        return "✓»", f"done, {len(shot.last_skipped)} skipped"
    if shot.status == "done" and shot.last_run_mark:
        return "⚠", f"done, {_RUN_MARK.get(shot.last_run_mark, shot.last_run_mark)}"
    return _STATUS_MARKER.get(shot.status, ("", ""))


def _row_texts(shot: ShotState) -> tuple[str, str, str, str, str]:
    """(sign, name, frame count, status words, flag) of a row."""
    start, end = shot.frame_range
    sign, words = _status(shot)
    # The run report's "needs a human" count: look before you comp.
    looked_at = shot.status in ("done", "failed", "cancelled")
    flag = f"⚑ {len(shot.last_needs_human)}" if looked_at and shot.last_needs_human else ""
    return sign, shot.name, f"({end - start + 1} fr)", words, flag


def _format_item_label(shot: ShotState) -> str:
    """The whole row: "✓ sh010   (100 fr)   done   ⚑ 1"."""
    sign, name, *rest = _row_texts(shot)
    return "   ".join(filter(None, [f"{sign} {name}".strip(), *rest]))


def _fit_label(shot: ShotState, metrics: QFontMetrics, width: int) -> str:
    """The row in `width` pixels. The sign and the flag always stay; first the
    frame count goes, then the words, then the middle of the name (its end
    tells one take from the next). The tooltip has it all."""
    sign, name, count, words, flag = _row_texts(shot)
    front = f"{sign} " if sign else ""
    # Exact widths: rounded ones cut the last letters on a scaled screen.
    exact = QFontMetricsF(metrics)
    for rest in ([count, words, flag], [words, flag], [flag]):
        text = "   ".join(filter(None, [front + name, *rest]))
        if exact.horizontalAdvance(text) <= width:
            return text
    tail = f"   {flag}" if flag else ""
    room = width - exact.horizontalAdvance(front + tail) - 1  # the parts are measured apart
    return front + exact.elidedText(name, Qt.TextElideMode.ElideMiddle, max(room, 0)) + tail


class _RowDelegate(QStyledItemDelegate):
    """Draws a shot's row in the width the panel has."""

    def initStyleOption(
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> None:
        super().initStyleOption(option, index)
        shot = index.data(Qt.ItemDataRole.UserRole)
        widget = option.widget
        if not isinstance(shot, ShotState) or widget is None or option.rect.width() <= 0:
            return
        style = widget.style()
        text = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, option, widget)
        # The style keeps this much free on both sides of the text.
        margin = style.pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin, option, widget) + 1
        option.text = _fit_label(shot, option.fontMetrics, text.width() - 2 * margin)

    def sizeHint(
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> QSize:
        # No width of its own: a long name must not make the list scroll sideways.
        return QSize(1, super().sizeHint(option, index).height())


def _format_item_tooltip(shot: ShotState) -> str:
    start, end = shot.frame_range
    n = end - start + 1
    w, h = shot.resolution
    words = _status(shot)[1]
    lines = [
        f"<b>{shot.name}</b>",
        *([f"Status: {words}"] if words else []),
        f"Folder: {shot.folder}",
        f"Pattern: {shot.sequence_pattern}",
        f"Frames: {start}–{end}  ({n} total)",
        f"Resolution: {w} × {h}",
    ]
    if shot.detected is not None:
        lines.append(f"Colorspace: {shot.colorspace_label()}")
    lines.extend(f"⚠ {html.escape(i)}" for i in shot.last_pass_issues)
    lines.extend(html.escape(i) for i in shot.last_skipped)
    if shot.last_report_summary:
        lines.append(f"Last run: {html.escape(shot.last_report_summary)}")
        lines.extend(f"⚑ {html.escape(r)}" for r in shot.last_needs_human)
    return "<br/>".join(lines)


__all__ = ["ShotListPanel"]
