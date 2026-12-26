"""MainWindow — three-panel QSplitter host for the prep GUI.

Left panel   shot list (ShotListPanel)
Centre       viewport + view-mode radios + frame scrub (ViewportPanel)
Right        inspector: colorspace + exposure + pass toggles (InspectorPanel)

The three panels share a single `ShotRegistry` and communicate via its
signals — no back-references between panels, no inheritance from a
common base. That keeps each panel independently testable and makes
adding a fourth panel (histogram, pixel inspector in M3) a matter of
wiring one more signal handler.

Phase 5 GUI is deliberately prep-only in M1. "Submit local" and
"Submit Deadline" buttons live on the future bottom bar; wiring them
to `LocalExecutor` lands in M2.
"""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from live_action_aov.core import device
from live_action_aov.core.output_layout import latest_version_dir
from live_action_aov.core.work_dir import set_work_root, work_root
from live_action_aov.gui import comfy_dialog, comfy_status, terms_note
from live_action_aov.gui.comfy_status import ComfyMonitor, ltx_is_the_choice, wants_ltx
from live_action_aov.gui.cuda_check import CudaState, cuda_state
from live_action_aov.gui.inspector import InspectorPanel
from live_action_aov.gui.log_panel import LogPanel
from live_action_aov.gui.pass_catalog import expand_models, has_noncommercial, pass_label
from live_action_aov.gui.preflight import (
    ask_colorspace,
    ask_ltx,
    ask_setup,
    check_setup,
    wait_for_comfy,
)
from live_action_aov.gui.run_summary import RunSummaryDialog, ShotOutcome
from live_action_aov.gui.session_io import (
    SESSION_SUFFIX,
    autosave_path,
    load_session,
    save_session,
)
from live_action_aov.gui.shot_list import ShotListPanel, choose_colorspace
from live_action_aov.gui.shot_state import ShotRegistry, ShotState
from live_action_aov.gui.start_from import add_problem
from live_action_aov.gui.submit_worker import (
    PassIssue,
    SubmitResult,
    SubmitWorker,
    _build_pass_configs,
    outside_range_message,
    passes_without,
)
from live_action_aov.gui.viewport import ViewportPanel

_WINDOW_TITLE = "LiveActionAOV"


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(_WINDOW_TITLE)
        # Default to something that fits a 1080p laptop comfortably.
        # 1400×820 was eating the taskbar on the dev machine and hiding
        # the scrub slider off-screen; keep the footprint smaller.
        self.resize(1200, 720)
        # Anything smaller than this clips the scrub slider or chops the
        # inspector in half — users can still resize below this but we
        # won't let Qt auto-size into an unusable layout.
        self.setMinimumSize(900, 560)

        # Probe CUDA once at startup. The result drives both the
        # header banner (shown only when CUDA is missing) and the
        # submit-time gate that refuses to run neural passes on CPU.
        self._cuda = cuda_state()

        self._registry = ShotRegistry()

        self._shot_list = ShotListPanel(self._registry)
        self._viewport = ViewportPanel(self._registry)
        self._inspector = InspectorPanel(self._registry)

        # Click-to-mask: the Masks tab drives the viewport — arming point
        # placement and selecting which object receives the clicks.
        self._inspector.click_mode_changed.connect(self._viewport.set_click_mode)
        self._inspector.active_click_instance_changed.connect(self._viewport.set_active_instance)
        self._inspector.mask_preview_requested.connect(self._viewport.preview_active_mask)
        self._inspector.mask_prompts_edited.connect(self._viewport.mask_prompts_edited)
        self._inspector.mask_auto_preview_toggled.connect(self._viewport.set_auto_preview)
        self._inspector.frame_requested.connect(self._viewport.go_to_frame)
        # Crop: the Output tab arms one drag in the viewer; the viewer reports
        # back when the box is set so the button pops out.
        self._inspector.crop_mode_changed.connect(self._viewport.set_crop_mode)
        self._viewport.crop_mode_ended.connect(self._inspector.crop_mode_finished)
        self._inspector.suggest_names.starting.connect(self._viewport.release_mask_preview)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._shot_list)
        splitter.addWidget(self._viewport)
        splitter.addWidget(self._inspector)
        # Sensible initial proportions: 220 / 800 / 380 px.
        splitter.setSizes([220, 720, 480])
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, False)
        splitter.setCollapsible(2, False)

        # --- Bottom bar: Submit + progress + reveal-output ---
        # Sits under the splitter so it stays visible regardless of how
        # the three panels are sized. M2 scope is local submit only;
        # Deadline lands when the executor side does. Submit iterates
        # every queued shot (the per-row checkbox), so users can
        # process a whole list in one click.
        self._submit_btn = QPushButton("Run")
        self._submit_btn.setObjectName("primary")
        self._submit_btn.setMinimumWidth(150)
        self._submit_btn.setToolTip("Run every ticked shot on this machine.")
        self._submit_btn.setEnabled(False)
        self._submit_btn.clicked.connect(self._on_submit_clicked)
        # Queue state — populated by _on_submit_clicked, drained by
        # _on_submit_finished. The currently-running shot is the head
        # of the deque.
        self._queue: list[ShotState] = []
        # Every shot this batch has taken (id()): a shot ticked WHILE the
        # batch runs is picked up when the queue drains (Submit is disabled
        # meanwhile, so it used to be silently ignored).
        self._batch_seen: set[int] = set()
        # Set when the user clicks Cancel — the next pop in
        # _start_next_in_queue() honours this and short-circuits the
        # remaining batch instead of starting the next shot.
        self._batch_cancelled: bool = False
        # Waiting shots unticked during the batch (id() -> shot): ticked
        # again, they are back. And what each shot's status was before Run.
        self._taken_out: dict[int, ShotState] = {}
        self._status_before: dict[int, str] = {}
        # Plugins this batch leaves out: not installed here, and the artist
        # chose to run without them.
        self._skip_passes: frozenset[str] = frozenset()
        # What each shot of the batch has to say at the end (run_summary).
        self._outcomes: list[ShotOutcome] = []
        # "Use ViTMatte" was pressed: new shots of this session get it too.
        self._prefer_vitmatte = False
        self._adopting = False
        self._comfy_dismissed = False

        self._progress = QProgressBar()
        self._progress.setRange(0, 1000)
        self._progress.setFormat("%p% — %v")  # replaced with label text at run time
        self._progress.setTextVisible(True)
        self._progress.setVisible(False)

        # Cancel sits next to the progress bar, hidden until a submit
        # starts. We deliberately keep it OUT of the layout slot the
        # Submit button occupies so the user can't accidentally click
        # the wrong action — Submit is "start", Cancel is "stop", and
        # they're mutually exclusive. A model that is computing still has
        # to finish its frames first: the tooltip says so, so the user
        # isn't confused by the lag between click and abort.
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setVisible(False)
        self._cancel_btn.setToolTip(
            "Stop the whole batch. Only files already written stay. To keep what is done "
            "in this shot, skip the step instead. The camera solve, SAM 3.1 and LTX end "
            "at once, other steps after the frames they are on."
        )
        self._cancel_btn.clicked.connect(self._on_cancel_clicked)
        self._build_skip_button()
        self._progress_text = ""
        # Once a second while a shot runs: how long the camera has been at it.
        self._alive_timer = QTimer(self)
        self._alive_timer.setInterval(1000)
        self._alive_timer.timeout.connect(self._show_alive)
        self._slow_hint = QLabel("This shot is slow, you can skip this step")
        self._slow_hint.setStyleSheet("color: #9a9a9a; padding-right: 8px;")
        self._slow_hint.setVisible(False)

        self._reveal_btn = QPushButton("Reveal output")
        self._reveal_btn.setEnabled(False)
        self._reveal_btn.setToolTip("Open the latest run's version folder.")
        self._reveal_btn.clicked.connect(self._on_reveal_clicked)
        self._preview_btn = QPushButton("Preview output")
        self._preview_btn.setEnabled(False)
        self._preview_btn.setToolTip(
            "Look at what the last run generated (every layer, any frame) without Nuke."
        )
        self._preview_btn.clicked.connect(self._on_preview_clicked)

        # Log-panel toggle — the panel stays hidden until the user
        # opts in, so the prep-UX surface area doesn't shrink for
        # people who just want to submit and walk away.
        self._log_toggle_btn = QPushButton("Show log")
        self._log_toggle_btn.setCheckable(True)
        self._log_toggle_btn.setChecked(False)
        self._log_toggle_btn.toggled.connect(self._on_log_toggle)

        bottom_row = QHBoxLayout()
        bottom_row.setContentsMargins(8, 6, 8, 6)
        bottom_row.setSpacing(8)
        # Run on the left, progress in the middle, the quiet buttons packed
        # on the right (they stay their natural width instead of sharing
        # the row equally).
        for b in (
            self._log_toggle_btn,
            self._reveal_btn,
            self._preview_btn,
            self._skip_btn,
            self._cancel_btn,
        ):
            b.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self._submit_btn.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        bottom_row.addWidget(self._submit_btn)
        bottom_row.addWidget(self._progress, stretch=3)
        bottom_row.addWidget(self._skip_btn)
        bottom_row.addWidget(self._cancel_btn)
        bottom_row.addStretch(1)
        bottom_row.addWidget(self._log_toggle_btn)
        bottom_row.addWidget(self._reveal_btn)
        bottom_row.addWidget(self._preview_btn)

        # Log panel — stays at the bottom of the window, wired to
        # SubmitWorker.progress + Python logging. Hidden by default.
        self._log_panel = LogPanel()
        self._log_panel.setVisible(False)

        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        # Environment banner — only visible when the CUDA preflight
        # failed. Sits at the very top so it's impossible to miss.
        # "Details" opens a dialog with the exact reinstall command.
        banner = _build_cuda_banner(self._cuda, self, mac=device.mps_available())
        if banner is not None:
            central_layout.addWidget(banner)
        self._comfy_banner = self._build_comfy_banner()
        self._viewport.add_notice(self._comfy_banner)
        central_layout.addWidget(splitter, stretch=1)
        central_layout.addLayout(bottom_row)
        central_layout.addWidget(self._log_panel)
        self.setCentralWidget(central)
        # Temp folder for plate-derived frames: app-level, remembered.
        set_work_root(str(QSettings("LiveActionAOV", "LiveActionAOV").value("work_root", "") or ""))
        self._build_menus()

        status = QStatusBar()
        status.showMessage("Drop a plate folder on the left, or File → Add shot.")
        self.setStatusBar(status)
        self._comfy_light = self._build_comfy_light()
        status.addPermanentWidget(self._slow_hint)
        status.addPermanentWidget(self._comfy_light)
        self._comfy = ComfyMonitor(self)
        self._comfy.changed.connect(self._on_comfy_changed)
        for sig in (self._registry.shot_removed, self._registry.shot_updated):
            sig.connect(lambda *_: self._refresh_comfy())
        self._registry.shot_added.connect(self._on_shot_added)
        self._refresh_comfy()
        # Asked once the window is up: the light starts grey, nothing waits.
        QTimer.singleShot(0, self._comfy.begin)

        # Async executor driver — re-used across submits (one-shot runner
        # per job; owns a QRunnable submitted to the global thread pool).
        self._submit_worker = SubmitWorker()
        self._submit_worker.finished.connect(self._on_submit_finished)
        self._submit_worker.progress.connect(self._on_submit_progress)

        # Submit gate: button enables when any shot with at least one
        # enabled pass is selected.
        self._registry.current_changed.connect(self._refresh_submit_button)
        self._registry.shot_updated.connect(lambda s: self._refresh_submit_button(s))
        self._registry.shot_updated.connect(self._follow_tick)

        # --- Session autosave (crash insurance) ---
        # Debounced: any registry change arms a 2 s timer; quiet typing /
        # scrubbing collapses into a single atomic write. The artist never
        # loses a 50-shot prep to a crash again.
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(2000)
        self._autosave_timer.timeout.connect(self._do_autosave)
        self._registry.shot_added.connect(lambda *_: self._autosave_timer.start())
        self._registry.shot_removed.connect(lambda *_: self._autosave_timer.start())
        self._registry.shot_updated.connect(lambda *_: self._autosave_timer.start())

        # Offer to restore the autosaved session once the window is up
        # (singleShot(0) → after this constructor returns and Qt paints).
        QTimer.singleShot(0, self._offer_restore)

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")

        add_action = QAction("&Add shot…", self)
        add_action.setShortcut(QKeySequence.StandardKey.Open)
        add_action.triggered.connect(self._shot_list._on_add_clicked)
        file_menu.addAction(add_action)

        file_menu.addSeparator()

        open_session_action = QAction("&Open session…", self)
        open_session_action.triggered.connect(self._on_open_session)
        file_menu.addAction(open_session_action)

        save_session_action = QAction("&Save session as…", self)
        save_session_action.setShortcut(QKeySequence.StandardKey.Save)
        save_session_action.triggered.connect(self._on_save_session)
        file_menu.addAction(save_session_action)

        file_menu.addSeparator()

        temp_action = QAction("&Temp folder…", self)
        temp_action.setToolTip(
            "Where passes write temporary frames exported from the plate. "
            "Default: the system temp folder. Pick a LOCAL disk (not a network share)."
        )
        temp_action.triggered.connect(self._on_temp_folder)
        file_menu.addAction(temp_action)

        file_menu.addSeparator()

        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        # Models & network — app-level machinery, so it lives in the menu
        # bar (field feedback: it is not a per-shot output setting).
        models_menu = self.menuBar().addMenu("&Models")
        manage_action = QAction("&Models...", self)
        manage_action.setToolTip(
            "Every model file: here or missing, size, licence. Download, verify, "
            "export a pack for an offline machine, import a pack."
        )
        manage_action.triggered.connect(self._on_models_window)
        models_menu.addAction(manage_action)
        prefetch_action = QAction("&Download all models (prefetch)", self)
        prefetch_action.setToolTip(
            "Warm the model cache while online (background, CPU only). Research-only "
            "and GPL models are skipped: get them from Models... after reading their "
            "licence. Afterwards the tool can run fully offline."
        )
        prefetch_action.triggered.connect(self._on_prefetch_models)
        models_menu.addAction(prefetch_action)
        self._offline_action = QAction("&Offline mode (never touch the network)", self)
        self._offline_action.setCheckable(True)
        import os as _os

        self._offline_action.setChecked(_os.environ.get("HF_HUB_OFFLINE") == "1")
        self._offline_action.toggled.connect(self._on_offline_mode_toggled)
        models_menu.addAction(self._offline_action)
        models_menu.addSeparator()
        comfy_action = QAction("&ComfyUI for LTX Alpha...", self)
        comfy_action.setToolTip(
            "Where your ComfyUI runs (LTX-2.5 Alpha engine), with a Test button."
        )
        comfy_action.triggered.connect(self._on_comfy_settings)
        models_menu.addAction(comfy_action)

        help_menu = self.menuBar().addMenu("&Help")
        open_logs = QAction("Open &log folder", self)
        open_logs.setToolTip(
            "Open the central directory where every submit writes a "
            "run log (plus a rolling warnings digest)."
        )
        open_logs.triggered.connect(self._open_log_folder)
        help_menu.addAction(open_logs)
        licence_action = QAction("&Licence...", self)
        licence_action.triggered.connect(self._show_licence)
        help_menu.addAction(licence_action)
        help_menu.addSeparator()
        about = QAction("&About", self)
        about.triggered.connect(self._show_about)
        help_menu.addAction(about)

    def _on_temp_folder(self) -> None:
        current = work_root()
        box = QMessageBox(self)
        box.setWindowTitle("Temp folder")
        box.setText(
            "Temporary frames exported from the plate (camera solve, LTX crops, "
            f"Marigold) go to:\n\n{current or 'the system temp folder (default)'}\n\n"
            "They are deleted after each pass. Use a local disk: the camera's "
            "database does not work reliably on a network share."
        )
        pick = box.addButton("Choose folder…", QMessageBox.ButtonRole.AcceptRole)
        reset = box.addButton("Use system temp", QMessageBox.ButtonRole.ResetRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is pick:
            folder = QFileDialog.getExistingDirectory(
                self, "Temp folder", str(current or Path.home())
            )
            if not folder:
                return
            value = folder
        elif box.clickedButton() is reset:
            value = ""
        else:
            return
        set_work_root(value)
        QSettings("LiveActionAOV", "LiveActionAOV").setValue("work_root", value)
        self.statusBar().showMessage(f"Temp folder: {value or 'system temp'}", 5000)

    def _on_comfy_settings(self) -> None:
        from live_action_aov.gui.comfy_dialog import ComfyDialog

        ComfyDialog(self).exec()
        self._inspector.refresh_engine_note()
        self._comfy.poll()

    # --- ComfyUI: the light, the banner, the question before Run ---------

    def _build_comfy_light(self) -> QToolButton:
        light = QToolButton()
        light.setAutoRaise(True)
        light.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(light)
        self._comfy_start_action = menu.addAction("Start ComfyUI")
        self._comfy_start_action.triggered.connect(lambda: self._start_comfy())
        menu.addAction("Check now").triggered.connect(lambda: self._comfy.poll())
        menu.addAction("Settings…").triggered.connect(self._on_comfy_settings)
        light.setMenu(menu)
        return light

    def _build_comfy_banner(self) -> QFrame:
        """A strip under the picture, shown while LTX is the matte engine and
        ComfyUI is not ready. It blocks nothing, and it comes and goes with the
        passes that are picked: it must not move them (`add_notice`)."""
        banner = QFrame(self)
        banner.setObjectName("comfyBanner")
        banner.setStyleSheet(
            "QFrame#comfyBanner { background: #3a2a15; border: 1px solid #6a4820; }"
        )
        # Ignored: its buttons must not widen the picture's column.
        banner.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        column = QVBoxLayout(banner)
        column.setContentsMargins(8, 6, 8, 6)
        self._comfy_text = QLabel("")
        self._comfy_text.setStyleSheet("color: #ffdca0;")
        self._comfy_text.setWordWrap(True)
        column.addWidget(self._comfy_text)
        row = QHBoxLayout()
        row.addStretch(1)
        column.addLayout(row)
        self._comfy_start_btn = QPushButton("Start ComfyUI")
        self._comfy_start_btn.clicked.connect(lambda: self._start_comfy())
        self._comfy_settings_btn = QPushButton("ComfyUI settings…")
        self._comfy_settings_btn.clicked.connect(self._on_comfy_settings)
        vit = QPushButton("Use ViTMatte")
        vit.setToolTip("Matte these shots without ComfyUI (Passes tab, default engine).")
        vit.clicked.connect(self._use_vitmatte)
        hide = QPushButton("Hide")
        hide.clicked.connect(self._dismiss_comfy_banner)
        for b in (self._comfy_start_btn, self._comfy_settings_btn, vit, hide):
            row.addWidget(b)
        banner.setVisible(False)
        return banner

    def _dismiss_comfy_banner(self) -> None:
        self._comfy_dismissed = True
        self._refresh_comfy()

    def _on_comfy_changed(self) -> None:
        if self._comfy.ready:
            self._comfy_dismissed = False  # say it again if it goes away
        self._refresh_comfy()
        self._inspector.refresh_engine_note()

    def _refresh_comfy(self) -> None:
        """Light + banner from the monitor's state and the shots' engines."""
        state = self._comfy.state
        chosen = ltx_is_the_choice(
            self._registry.shots(), "vitmatte" if self._prefer_vitmatte else "ltx_whole"
        )
        text, colour = {
            comfy_status.READY: ("ComfyUI ready", "#5ec864"),
            comfy_status.STARTING: ("ComfyUI starting…", "#e0a040"),
            comfy_status.INCOMPLETE: ("ComfyUI: LTX files missing", "#e0a040"),
            comfy_status.DOWN: ("ComfyUI off", "#e65c5c"),
        }.get(state, ("ComfyUI…", "#8f9196"))
        if state == comfy_status.DOWN and not chosen:
            colour = "#8f9196"  # off, and nothing asks for it
        self._comfy_light.setText(f"● {text}")
        self._comfy_light.setStyleSheet(
            f"QToolButton {{ color: {colour}; border: none; padding-right: 10px; }}"
            "QToolButton::menu-indicator { image: none; }"
        )
        self._comfy_light.setToolTip(self._comfy.message)
        off = state == comfy_status.DOWN
        here = comfy_status.is_this_machine(comfy_dialog.comfy_url())
        self._comfy_start_action.setEnabled(off and here)
        self._comfy_start_btn.setVisible(off and here)
        self._comfy_settings_btn.setVisible(not (off and here))
        if state == comfy_status.INCOMPLETE:
            self._comfy_text.setText(
                f"LTX Alpha mattes are not ready: {self._comfy.message}. "
                "Until then the mattes use ViTMatte."
            )
        else:
            self._comfy_text.setText(
                "ComfyUI is not running. LTX Alpha, the default matte engine, needs it: "
                "until then the mattes use ViTMatte."
            )
        self._comfy_banner.setVisible(
            chosen
            and not self._comfy_dismissed
            and state in (comfy_status.DOWN, comfy_status.INCOMPLETE)
        )

    def _start_comfy(self) -> bool:
        """Start the artist's own ComfyUI; ask for its launcher the first time."""
        why = self._comfy.start()
        if (
            why
            and comfy_status.is_this_machine(comfy_dialog.comfy_url())
            and comfy_dialog.start_file() is None
        ):
            QMessageBox.information(
                self,
                "Start ComfyUI",
                "Choose once the file you start ComfyUI with (Start it with). "
                "After that this button does it.",
            )
            self._on_comfy_settings()
            if comfy_dialog.start_file() is None:
                return False
            why = self._comfy.start()
        if why:
            QMessageBox.warning(self, "ComfyUI not started", why)
            return False
        return True

    def _use_vitmatte(self) -> None:
        """Every shot that would go to ComfyUI uses ViTMatte instead, and so
        do the shots added later in this session."""
        self._prefer_vitmatte = True
        for shot in self._registry.shots():
            if _swap_ltx_for_vitmatte(shot):
                self._registry.notify_updated(shot)
        self._refresh_comfy()
        self.statusBar().showMessage("Matte engine: ViTMatte (Passes tab to change it).", 8_000)

    def _on_shot_added(self, shot: ShotState) -> None:
        if self._prefer_vitmatte and not self._adopting and _swap_ltx_for_vitmatte(shot):
            self._registry.notify_updated(shot)
        self._refresh_comfy()

    def _check_ltx(self, queue: list[ShotState]) -> bool:
        """Before Run: LTX is chosen and ComfyUI is not ready -> ask. False =
        do not run. Continuing keeps the shots as they are: the LTX pass falls
        back to ViTMatte by itself and the run report says so."""
        names = [s.name for s in queue if wants_ltx(s)]
        while names:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                if self._comfy.check_now():
                    return True
            finally:
                QApplication.restoreOverrideCursor()
            can_start = self._comfy.state in (
                comfy_status.DOWN,
                comfy_status.STARTING,
            ) and comfy_status.is_this_machine(comfy_dialog.comfy_url())
            answer = ask_ltx(self, self._comfy.message, names, can_start)
            if answer == "continue":
                return True
            if answer == "settings":
                self._on_comfy_settings()
            elif answer == "start":
                if self._comfy.state == comfy_status.STARTING or self._start_comfy():
                    wait_for_comfy(self, self._comfy)
            else:
                return False
        return True

    def _on_models_window(self) -> None:
        from live_action_aov.gui.models_dialog import ModelsDialog

        dlg = ModelsDialog(self)
        dlg.noncommercial_toggled.connect(
            lambda _on: self._inspector.apply_noncommercial_visibility()
        )
        dlg.exec()
        self._inspector.refresh_pass_setup()

    def _on_offline_mode_toggled(self, checked: bool) -> None:
        """Forbid the cache-miss network fallback (TPN posture). Loads are
        cache-first regardless; this makes a genuine miss FAIL instead of
        silently downloading."""
        import os

        if checked:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            self.statusBar().showMessage("Offline mode ON - no network access", 5000)
        else:
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
            self.statusBar().showMessage("Offline mode off", 5000)
        self._inspector.refresh_pass_setup()

    def _on_prefetch_models(self) -> None:
        """Warm the model cache in a background CPU-only process."""
        import subprocess
        import sys

        terms_note.show_once(self, terms_note.all_entries_with_terms())
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "from live_action_aov.cli.app import app; app(['prefetch', '--all'])",
                ],
                creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
            )
        except Exception as e:
            self.statusBar().showMessage(f"Prefetch failed to start: {e}", 8000)
            return
        self.statusBar().showMessage("Prefetch running in a background console...", 8000)
        from PySide6.QtCore import QTimer

        def _poll() -> None:
            if proc.poll() is None:
                QTimer.singleShot(3000, _poll)
                return
            ok = proc.returncode == 0
            self.statusBar().showMessage(
                "All models cached - you can enable Offline mode."
                if ok
                else f"Prefetch finished with errors (exit {proc.returncode}).",
                15000,
            )

        QTimer.singleShot(3000, _poll)

    def _open_log_folder(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        from live_action_aov.core.logging_setup import get_log_dir

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(get_log_dir())))

    # --- Session save / load -------------------------------------------

    def _on_save_session(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Save session", "", f"LiveActionAOV session (*{SESSION_SUFFIX})"
        )
        if not path_str:
            return
        if not path_str.endswith(SESSION_SUFFIX):
            path_str += SESSION_SUFFIX
        try:
            save_session(Path(path_str), self._registry.shots())
        except Exception as e:
            QMessageBox.critical(self, "Save failed", f"{type(e).__name__}: {e}")
            return
        self.statusBar().showMessage(f"Session saved → {path_str}", 5000)

    def _on_open_session(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Open session",
            "",
            f"LiveActionAOV session (*{SESSION_SUFFIX});;All files (*)",
        )
        if not path_str:
            return
        try:
            shots, warnings = load_session(Path(path_str))
        except Exception as e:
            QMessageBox.critical(self, "Open failed", f"{type(e).__name__}: {e}")
            return
        if self._registry.shots():
            resp = QMessageBox.question(
                self,
                "Replace current session?",
                "Loading a session replaces the current shot list. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if resp != QMessageBox.StandardButton.Yes:
                return
            for shot in list(self._registry.shots()):
                self._registry.remove(shot)
        self._adopt_loaded_shots(shots, warnings, source=path_str)

    def _adopt_loaded_shots(self, shots: list[ShotState], warnings: list[str], source: str) -> None:
        self._adopting = True  # a saved session keeps the engines it was saved with
        try:
            for shot in shots:
                self._registry.add(shot)
        finally:
            self._adopting = False
        msg = f"Session loaded — {len(shots)} shot(s) from {source}"
        self.statusBar().showMessage(msg, 5000)
        if warnings:
            QMessageBox.warning(
                self,
                "Session loaded with warnings",
                "\n".join(warnings[:12]) + ("\n…" if len(warnings) > 12 else ""),
            )

    # --- Autosave (crash insurance) -------------------------------------

    def _do_autosave(self) -> None:
        try:
            save_session(autosave_path(), self._registry.shots())
        except Exception:
            # Autosave must never interrupt the artist; failures surface
            # only in the log.
            import logging

            logging.getLogger(__name__).warning("session autosave failed", exc_info=True)

    def _offer_restore(self) -> None:
        p = autosave_path()
        if not p.is_file():
            return
        try:
            shots, warnings = load_session(p)
        except Exception:
            return
        if not shots or self._registry.shots():
            return
        resp = QMessageBox.question(
            self,
            "Restore previous session?",
            f"An autosaved session with {len(shots)} shot(s) was found.\nRestore it?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if resp == QMessageBox.StandardButton.Yes:
            self._adopt_loaded_shots(shots, warnings, source="autosave")

    def _show_licence(self) -> None:
        from live_action_aov.gui.licence_dialog import LicenceDialog

        LicenceDialog(self).exec()

    def _show_about(self) -> None:
        powered = "\n".join(
            f"{e.label.split(' - ')[0]}: {e.terms.attribution}"
            for e in terms_note.all_entries_with_terms()
            if e.terms is not None
        )
        QMessageBox.about(
            self,
            "About Live Action AOV",
            "Live Action AOV — Shot Prep GUI.\n\n"
            "Submit runs the pipeline locally via LocalExecutor.\n"
            "Sessions autosave continuously; File → Save/Open session for "
            "explicit files. Deadline submit lands in a later milestone.\n\n" + powered,
        )

    # --- Submit lifecycle ---

    def _refresh_submit_button(self, shot: ShotState | None) -> None:
        # Submit iterates every queued shot with passes. The button
        # enables when there's at least one such shot AND nothing is
        # currently running.
        queued_with_passes = [s for s in self._registry.shots() if s.queued and s.enabled_passes]
        any_running = any(s.status == "running" for s in self._registry.shots())
        self._submit_btn.setEnabled(bool(queued_with_passes) and not any_running)
        n = len(queued_with_passes)
        self._submit_btn.setText("Run" if n <= 1 else f"Run  ({n} shots)")
        cur = self._registry.current()
        has_out = cur is not None and _latest_run(cur) is not None
        self._reveal_btn.setEnabled(has_out)
        self._preview_btn.setEnabled(has_out)
        del shot

    def _on_submit_clicked(self) -> None:
        queue = [s for s in self._registry.shots() if s.queued and s.enabled_passes]
        if not queue:
            return
        # Free the resident mask-preview model (if any) so the executor's
        # passes get the whole GPU — same VRAM-hygiene rule as between passes.
        self._viewport.release_mask_preview()
        self._inspector.suggest_names.release()
        # Environment precheck — every pass in the catalog is a neural
        # model that needs CUDA. Don't let the user wait 20 minutes for
        # a CPU-fp16 failure they could have been warned about in 2s.
        # An Apple Silicon Mac (experimental) gets its own check instead:
        # passes that cannot run there stop the submit, the others run
        # after a warning that they are not checked on a real Mac yet.
        if not self._cuda.available:
            if not device.mps_available():
                QMessageBox.critical(
                    self,
                    "CUDA GPU not available",
                    self._cuda.advisory,
                )
                return
            if not _confirm_mac_run(self, queue):
                return
        # SAM 3.1 runs in its own environment: check it now, not after
        # the first shot's depth pass.
        if any(s.detector == "sam3.1" and "sam3_matte_on" in s.run_models for s in queue):
            from live_action_aov.passes.matte.sam31_bridge import find_python

            try:
                find_python({})
            except RuntimeError as e:
                QMessageBox.warning(self, "SAM 3.1 not set up", str(e))
                return
        # Validate every shot up-front so we fail loud before any
        # expensive work starts.
        for shot in queue:
            if shot.output_mode == "root" and shot.output_external_root is None:
                QMessageBox.warning(
                    self,
                    "Output root missing",
                    f"'{shot.name}': pick an output root (Inspector → Output → "
                    "Choose root…). Each run lands in <root>/<shot>/v###/.",
                )
                return
            outside = outside_range_message(shot)
            if outside:
                QMessageBox.warning(self, "Object outside the frames to process", outside)
                return
            problem = add_problem(shot)
            if problem:
                QMessageBox.warning(self, f"Cannot add to {shot.add_to}", problem)
                return

        if not self._check_colorspace(queue):
            return

        # Passes this machine cannot run: say so now, not in the middle.
        checked = self._check_pass_setup(queue)
        if checked is None:
            return
        queue, skip = checked
        if not self._check_ltx([s for s in queue if "sam3_matte" not in skip]):
            return

        # Research-only models: one question for the whole batch, listing
        # every one enabled across the queued shots. We can't enforce the
        # license; we confirm the user knows what they've selected.
        nc_summary = _collect_nc_entries(queue)
        if nc_summary:
            if not _confirm_nc_consent(self, nc_summary):
                return
        # Models with conditions for paid work: a note the first time only.
        terms_note.show_once(
            self, terms_note.entries_with_terms(k for s in queue for k in s.run_models)
        )
        # Passed validation — mark queued shots as 'queued' state, then
        # kick the first one.
        self._taken_out = {}
        self._status_before = {id(s): s.status for s in queue}
        for shot in queue:
            shot.put_off = False
            shot.status = "queued"
            shot.last_error = ""
            self._registry.notify_updated(shot)
        self._skip_passes = skip
        if skip:
            self._log_panel.append_lifecycle(
                "Not installed, left out of this batch: " + ", ".join(sorted(skip))
            )
        self._queue = queue
        self._outcomes = []
        self._batch_seen = {id(s) for s in queue}
        self._batch_cancelled = False
        self._submit_btn.setEnabled(False)
        # Cancel button activates while the batch runs. Hidden again
        # in _start_next_in_queue() once the queue drains.
        self._cancel_btn.setVisible(True)
        self._cancel_btn.setEnabled(True)
        self._cancel_btn.setText("Cancel")
        self._skip_btn.setVisible(True)
        self._skip_btn.setEnabled(True)
        self._alive_timer.start()
        self._start_next_in_queue()

    def _start_next_in_queue(self) -> None:
        # Honor a mid-batch cancel: if the user clicked Cancel while
        # one shot was running, every remaining shot is dropped. We
        # mark them back to queued (not failed) so re-clicking Submit
        # picks them up next time — a cancelled run is reversible
        # state, not a failure mode.
        if self._batch_cancelled and self._queue:
            for shot in self._queue:
                shot.status = "queued"
                shot.put_off = False
                self._registry.notify_updated(shot)
            self._queue.clear()
        if not self._queue and not self._batch_cancelled:
            self._queue = self._pick_up_late_shots()
        if not self._queue:
            # Done with the whole batch (or batch was cancelled).
            self._progress.setVisible(False)
            self._cancel_btn.setVisible(False)
            self._skip_btn.setVisible(False)
            self._slow_hint.setVisible(False)
            self._alive_timer.stop()
            self._taken_out = {}
            if self._batch_cancelled:
                self.statusBar().showMessage("Batch cancelled.", 8_000)
                self._log_panel.append_lifecycle("===== Batch cancelled =====")
                self._batch_cancelled = False
            else:
                self.statusBar().showMessage("Batch complete.", 8_000)
                self._log_panel.append_lifecycle("===== Batch complete =====")
            self._refresh_submit_button(None)
            self._show_run_summary()
            return
        shot = self._queue[0]
        shot.status = "running"
        shot.put_off = False
        self._slow_hint.setVisible(False)
        self._progress_text = ""
        self._skip_btn.setEnabled(True)
        self._registry.notify_updated(shot)
        self._progress.setValue(0)
        self._progress.setFormat("Starting…")
        self._progress.setVisible(True)
        self._say_running()
        self._log_panel.append_lifecycle(
            f"===== Submit start: {shot.name} "
            f"({len(shot.run_models)} model{'s' if len(shot.run_models) != 1 else ''}) ====="
        )
        self._submit_worker.submit(shot, skip=self._skip_passes)

    def _say_running(self) -> None:
        remaining = len(self._queue)
        msg = f"Running {self._queue[0].name} …"
        if remaining > 1:
            msg += f"   ({remaining} shots left in batch)"
        self.statusBar().showMessage(msg)

    def _check_colorspace(self, queue: list[ShotState]) -> bool:
        """Ask for the colourspace Auto cannot tell. False: do not run."""
        groups: dict[tuple[str, ...], list[ShotState]] = {}
        for shot in queue:
            if shot.colorspace_choices():
                groups.setdefault(shot.colorspace_choices(), []).append(shot)
        for choices, shots in groups.items():
            chosen = ask_colorspace(self, [s.name for s in shots], choices)
            if not chosen:
                return False
            for shot in shots:
                choose_colorspace(shot, chosen)
                self._registry.notify_updated(shot)
        return True

    def _check_pass_setup(
        self, queue: list[ShotState]
    ) -> tuple[list[ShotState], frozenset[str]] | None:
        """(the shots to run, the plugins to leave out), or None: do not run."""
        while True:
            self._inspector.refresh_pass_setup()
            configs = [(s, _build_pass_configs(s)) for s in queue]
            issues = check_setup([(s.name, pcs) for s, pcs in configs])
            skip = frozenset(i.plugin for i in issues if i.readiness.state == "missing")
            if not issues:
                return queue, skip
            left = [s for s, pcs in configs if passes_without(pcs, skip)]
            answer = ask_setup(self, issues, bool(left))
            if answer == "run":
                return left, skip
            if answer != "models":
                return None
            self._on_models_window()

    def _pick_up_late_shots(self) -> list[ShotState]:
        """Shots ticked while the batch ran, validated like a Submit click
        (no dialogs: nobody may be watching an overnight batch)."""
        late = late_queued_shots(self._registry.shots(), self._batch_seen)
        out: list[ShotState] = []
        for shot in late:
            self._batch_seen.add(id(shot))
            if shot.output_mode == "root" and shot.output_external_root is None:
                self._log_panel.append_error(
                    f"'{shot.name}' was ticked during the batch but has no output root - skipped."
                )
                continue
            outside = outside_range_message(shot)
            if outside:
                self._log_panel.append_error(f"{outside} Skipped.")
                continue
            problem = add_problem(shot)
            if problem:
                self._log_panel.append_error(f"'{shot.name}': {problem} Skipped.")
                continue
            if shot.colorspace_choices():
                self._log_panel.append_error(
                    f"'{shot.name}' was ticked during the batch and its colourspace is not clear - "
                    "skipped; choose it in the Colour tab."
                )
                continue
            if _collect_nc_entries([shot]):
                self._log_panel.append_error(
                    f"'{shot.name}' was ticked during the batch and uses models for "
                    "research only - skipped; press Run to confirm them."
                )
                continue
            for entry in terms_note.entries_with_terms(shot.run_models):
                if entry.terms is not None and not terms_note.is_seen(entry.terms):
                    self._log_panel.append_lifecycle(
                        f"{entry.label.split(' - ')[0]} - {entry.terms.line} ({entry.terms.url})"
                    )
            self._status_before[id(shot)] = shot.status
            shot.status = "queued"
            shot.put_off = False
            shot.last_error = ""
            self._registry.notify_updated(shot)
            out.append(shot)
        if out:
            self._log_panel.append_lifecycle(
                f"===== Picked up {len(out)} shot(s) ticked during the batch ====="
            )
        return out

    def _show_run_summary(self) -> None:
        """One window at the end of the batch with everything that did not run
        as asked. It does NOT block (a modal one stopped an overnight batch)."""
        outcomes, self._outcomes = self._outcomes, []
        if any(o.needs_a_look for o in outcomes):
            RunSummaryDialog(outcomes, self).show()

    def _on_cancel_clicked(self) -> None:
        # First click flips both the worker's CancelToken AND a
        # batch-level flag so any remaining queued shots are dropped
        # in _start_next_in_queue() once the current shot's worker
        # callback fires. Disable the button immediately so the user
        # gets visual feedback that the click registered, even though
        # the executor won't observe it until its next checkpoint.
        if not self._cancel_btn.isEnabled():
            return
        self._batch_cancelled = True
        self._submit_worker.cancel()
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.setText("Cancelling…")
        self._skip_btn.setEnabled(False)
        self.statusBar().showMessage("Cancelling…", 0)
        self._log_panel.append_lifecycle("===== User cancel requested =====")

    # --- Skip: this step, this shot, or later ---

    def _build_skip_button(self) -> None:
        self._skip_btn = QPushButton("Skip")
        self._skip_btn.setVisible(False)
        self._skip_btn.setToolTip("Skip the step or the shot that is running. The batch goes on.")
        menu = QMenu(self._skip_btn)
        menu.setToolTipsVisible(True)
        self._skip_step_act = menu.addAction("Skip this step")
        self._skip_shot_act = menu.addAction("Skip this shot")
        self._skip_shot_act.setToolTip(
            "Go on with the next shot. Only files already written stay. "
            "To keep what is done, skip the step."
        )
        self._later_act = menu.addAction("Do it later")
        self._skip_step_act.triggered.connect(self._on_skip_step)
        self._skip_shot_act.triggered.connect(lambda: self._on_skip_shot(later=False))
        self._later_act.triggered.connect(lambda: self._on_skip_shot(later=True))
        menu.aboutToShow.connect(self._refresh_skip_menu)
        self._skip_btn.setMenu(menu)
        # The step the menu was opened on: a click must not hit the next one.
        self._skip_step_name = ""

    def _refresh_skip_menu(self) -> None:
        step = self._submit_worker.step_info()
        self._skip_step_name = step.name if step is not None else ""
        self._skip_step_act.setEnabled(step is not None)
        if step is not None:
            self._skip_step_act.setText(f"Skip this step: {pass_label(step.name)}")
            self._skip_step_act.setToolTip(
                "Leave this step out, and what needs it. Everything else is still written."
            )
        else:
            self._skip_step_act.setText("Skip this step")
            self._skip_step_act.setToolTip("No step is running right now.")
        others = len(self._queue) > 1 or bool(
            late_queued_shots(self._registry.shots(), self._batch_seen)
        )
        self._later_act.setEnabled(others)
        self._later_act.setToolTip(
            "Put this shot at the end of the batch. It starts again from zero there, "
            "in a new version folder."
            if others
            else "This is the last shot of the batch."
        )

    def _on_skip_step(self) -> None:
        name = self._skip_step_name
        if not name or not self._submit_worker.skip_step(name):
            self.statusBar().showMessage("That step had just finished: nothing skipped.", 8_000)
            return
        self.statusBar().showMessage(f"Skipping {pass_label(name)}…", 0)
        self._log_panel.append_lifecycle(f"===== Skipped by you: {pass_label(name)} =====")

    def _on_skip_shot(self, later: bool) -> None:
        if self._batch_cancelled or not self._queue:
            return
        self._submit_worker.skip_shot(later=later)
        self._skip_btn.setEnabled(False)
        name = self._queue[0].name
        self.statusBar().showMessage(
            f"{name}: goes to the end of the batch…" if later else f"Skipping {name}…", 0
        )

    def _follow_tick(self, shot: ShotState) -> None:
        """A waiting shot unticked while the batch runs leaves it; ticked
        again, it goes back to its place."""
        if not self._queue or self._batch_cancelled:
            return
        if not shot.queued and any(s is shot for s in self._queue[1:]):
            self._queue = [s for s in self._queue if s is not shot]
            self._taken_out[id(shot)] = shot
            shot.status = self._status_before.get(id(shot), "new")
            self._log_panel.append_lifecycle(f"Taken out of the batch: {shot.name}")
            self._say_running()
            self._registry.notify_updated(shot)
        elif shot.queued and shot.enabled_passes and id(shot) in self._taken_out:
            del self._taken_out[id(shot)]
            order = {id(s): i for i, s in enumerate(self._registry.shots())}
            at = len(self._queue)
            for i, s in enumerate(self._queue[1:], start=1):
                if not shot.put_off and (s.put_off or order.get(id(s), 0) > order[id(shot)]):
                    at = i
                    break
            self._queue.insert(at, shot)
            shot.status = "queued"
            self._log_panel.append_lifecycle(f"Back in the batch: {shot.name}")
            self._say_running()
            self._registry.notify_updated(shot)

    def _show_alive(self) -> None:
        """Time so far and which try, for a step that says so (the camera)."""
        step = self._submit_worker.step_info()
        self._slow_hint.setVisible(step is not None and step.slow)
        if step is None or not step.stage or not self._progress_text:
            return
        m, s = divmod(int(step.seconds), 60)
        clock = f"{m // 60}:{m % 60:02d}:{s:02d}" if m >= 60 else f"{m}:{s:02d}"
        self._progress.setFormat(f"{self._progress_text}  —  {clock}, {step.stage}")

    def _on_submit_progress(self, fraction: float, label: str) -> None:
        self._progress.setValue(int(fraction * 1000))
        # Keep the percentage visible AND the stage label — compositors
        # want to see "Pass 2/3: Depth Anything v2" not just 67%.
        # In the words of the app, like the Skip menu ("Camera + point cloud").
        plain = re.sub(r"\w+", _plain_name, label)
        self._progress_text = f"{int(fraction * 100)}%  —  {plain}"
        self._progress.setFormat(self._progress_text)
        # Mirror to the log panel so a hidden progress bar still leaves
        # a paper trail.
        self._log_panel.append_progress(fraction, label)

    def _on_log_toggle(self, checked: bool) -> None:
        self._log_panel.setVisible(checked)
        self._log_toggle_btn.setText("Hide log" if checked else "Show log")

    def _on_submit_finished(self, result: SubmitResult) -> None:
        # Locate the shot that produced the result by identity.
        target: ShotState | None = None
        for s in self._registry.shots():
            if id(s) == result.shot_state_id:
                target = s
                break
        if target is None:
            return

        target.last_report_summary = result.report_summary
        target.last_needs_human = list(result.needs_human)
        target.last_pass_issues = [i.line() for i in result.issues if not (i.expected or i.by_user)]
        target.last_skipped = [i.line() for i in result.issues if i.by_user]
        target.last_run_mark = run_mark(result.issues)
        if not result.cancelled:
            self._outcomes.append(
                ShotOutcome(
                    target.name,
                    result.issues,
                    "" if result.success else (result.error or "unknown error"),
                )
            )
        put_off = False
        if result.report_summary:
            self._log_panel.append_lifecycle(f"Run report: {result.report_summary}")
            for line in result.needs_human:
                self._log_panel.append_error(f"Needs a human: {line}")
        if result.success:
            target.status = "done"
            if target.last_run_mark != "failed":
                target.add_to = ""  # back to a run of its own, with the artist's ticks
            target.last_sidecar_dir = result.sidecar_dir
            self._log_panel.append_lifecycle(
                f"===== Submit done: {target.name} → {result.sidecar_dir} ====="
            )
            if result.report_summary:
                self.statusBar().showMessage(result.report_summary, 15_000)
        elif result.skipped:
            target.status = "skipped"
            target.last_error = ""
            self._status_before[id(target)] = "skipped"
            put_off = result.later and target.queued and not self._batch_cancelled
            self._log_panel.append_lifecycle(
                f"===== Put off until the end of the batch: {target.name} ====="
                if put_off
                else f"===== Skipped by you: {target.name} ====="
            )
        elif result.cancelled:
            # User-initiated abort. Mark the shot as cancelled (not
            # failed) — partial sidecars on disk are expected and the
            # user will commonly retry without a code change. No
            # error dialog: the click was the user's intent.
            target.status = "cancelled"
            target.last_error = ""
            self._log_panel.append_lifecycle(f"===== Submit cancelled: {target.name} =====")
        else:
            target.status = "failed"
            target.last_error = result.error or "unknown error"
            self._log_panel.append_error(f"Submit failed — {target.name}: {target.last_error}")
            self._log_panel.append_lifecycle(f"===== Submit FAILED: {target.name} =====")
            # In a batch, a failure on one shot shouldn't nuke the
            # whole queue — say it, keep going, and list it in the summary
            # at the end.
            if len(self._queue) > 1 or late_queued_shots(self._registry.shots(), self._batch_seen):
                self.statusBar().showMessage(f"'{target.name}' failed — continuing batch", 8_000)
        if put_off:
            target.status, target.put_off = "queued", True
        self._registry.notify_updated(target)

        # Pop the head of the queue (whichever shot just finished) and
        # move on. This is resilient to a shot dropping out mid-batch
        # (user un-queues it, or we add cancellation later).
        if self._queue and self._queue[0] is target:
            self._queue.pop(0)
        if put_off:
            # After everything else, the shots ticked meanwhile included.
            self._queue += [*self._pick_up_late_shots(), target]
        self._start_next_in_queue()

    def _on_reveal_clicked(self) -> None:
        cur = self._registry.current()
        run = _latest_run(cur) if cur is not None else None
        if run is None:
            return
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(run)))

    def _on_preview_clicked(self) -> None:
        cur = self._registry.current()
        if cur is not None:
            self._shot_list.preview_output(cur)


def run_mark(issues: tuple[PassIssue, ...]) -> str:
    """The mark a finished shot gets in the list (ShotState.last_run_mark)."""
    states = {i.status for i in issues if not (i.expected or i.by_user)}
    if states & {"failed", "skipped"}:
        return "failed"
    if states:
        return "fallback"
    return "skipped" if any(i.by_user for i in issues) else ""


def _plain_name(word: re.Match[str]) -> str:
    return pass_label(word[0])


def _swap_ltx_for_vitmatte(shot: ShotState) -> bool:
    changed = False
    if shot.default_engine == "ltx_whole":
        shot.default_engine = "vitmatte"
        changed = True
    for ci in shot.click_instances:
        if ci.refiner == "ltx":
            ci.refiner = "vitmatte"
            changed = True
    return changed


def late_queued_shots(shots: list[ShotState], seen: set[int]) -> list[ShotState]:
    """Ticked shots with passes that this batch has not taken yet."""
    return [
        s
        for s in shots
        if s.queued and s.enabled_passes and id(s) not in seen and s.status != "running"
    ]


def _latest_run(shot: ShotState) -> Path | None:
    """The shot's newest version folder on disk (survives a GUI restart)."""
    root = shot.resolve_output_dir()
    return latest_version_dir(root) if root is not None else None


def _mac_check(shots: list[ShotState]) -> tuple[list[str], list[str]]:
    """(passes that cannot run on a Mac, passes not checked on a real Mac
    yet) across the queued shots, as "name: why" lines."""
    from live_action_aov.core.registry import get_registry

    reg = get_registry()
    names: dict[str, object] = {}
    for shot in shots:
        for name in expand_models(list(shot.run_models)):
            try:
                names[name] = reg.get_pass(name)
            except KeyError:
                continue
    return device.mac_check(names)


def _confirm_mac_run(parent: QMainWindow, shots: list[ShotState]) -> bool:
    """The submit check on an Apple Silicon Mac. False = do not run."""
    blocked, unverified = _mac_check(shots)
    if blocked:
        QMessageBox.warning(
            parent,
            "Not available on Mac",
            "These passes cannot run on a Mac. Untick them to run the rest:\n\n"
            + "\n".join(f"  - {b}" for b in blocked),
        )
        return False
    if not unverified:
        return True
    reply = QMessageBox.question(
        parent,
        "Mac support is experimental",
        "LiveActionAOV has not been checked on a real Mac yet. These passes "
        "should run on the Apple GPU but may be slow or fail:\n\n"
        + "\n".join(f"  - {u}" for u in unverified)
        + "\n\nRun anyway?",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    return reply == QMessageBox.StandardButton.Yes


def _build_cuda_banner(
    state: CudaState, parent: QMainWindow, *, mac: bool = False
) -> QWidget | None:
    """Return an amber warning strip when CUDA isn't available, or
    None when everything's OK (banner becomes invisible by not being
    added to the layout at all). `mac`: an Apple Silicon Mac, where the
    strip says Mac support is experimental instead."""
    if state.available:
        return None
    banner = QFrame(parent)
    banner.setFrameShape(QFrame.Shape.NoFrame)
    banner.setStyleSheet("background: #3a2a15; border-bottom: 1px solid #6a4820;")
    banner.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    layout = QHBoxLayout(banner)
    layout.setContentsMargins(12, 6, 12, 6)

    icon = QLabel("⚠")
    icon.setStyleSheet("color: #ffb94a; font-size: 14pt;")
    layout.addWidget(icon)

    if mac:
        msg = QLabel(
            "<b>Apple GPU (MPS): experimental</b> &nbsp;—&nbsp; not checked on a real "
            "Mac yet; some passes are not available. Submit lists them. "
            f"<i>{state.torch_version}</i>"
        )
    else:
        msg = QLabel(
            f"<b>No CUDA GPU detected</b> &nbsp;—&nbsp; neural passes will fail. "
            f"<i>{state.torch_version}</i>"
        )
    msg.setStyleSheet("color: #ffdca0;")
    msg.setTextFormat(Qt.TextFormat.RichText)
    layout.addWidget(msg)
    layout.addStretch()

    details_btn = QPushButton("Details / How to fix")
    details = (
        "Mac support is experimental. `liveaov doctor` lists what each pass is "
        "expected to do on a Mac. Set LAOV_DEVICE=cpu to run everything on the CPU."
        if mac
        else state.advisory
    )
    details_btn.clicked.connect(lambda: QMessageBox.information(parent, "CUDA preflight", details))
    layout.addWidget(details_btn)
    return banner


def _collect_nc_entries(shots: list[ShotState]) -> list[tuple[str, str, str]]:
    """Return `(shot_name, model_label, license_tag)` tuples for every
    enabled research-only model across the batch. Stable order so the
    confirmation dialog reads deterministically."""
    entries: list[tuple[str, str, str]] = []
    for shot in shots:
        for entry in has_noncommercial(shot.run_models):
            entries.append((shot.name, entry.label, entry.license_tag))
    return entries


def _confirm_nc_consent(parent: QMainWindow, entries: list[tuple[str, str, str]]) -> bool:
    """The question before a run that uses research-only models.

    We can't enforce those terms technically — they govern the *outputs* of
    the model. The user says what the run is for before it starts.
    """
    lines = [f"  • {shot} — {label}  ({tag})" for shot, label, tag in entries]
    msg = (
        "These models are for research only (licence in brackets):\n\n"
        + "\n".join(lines)
        + "\n\nTheir results are not for paid work. For a paid job, press Cancel and "
        "pick another model.\n\nRun them for research?"
    )
    reply = QMessageBox.question(
        parent,
        "Research only",
        msg,
        QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
        QMessageBox.StandardButton.Cancel,
    )
    return reply == QMessageBox.StandardButton.Ok


# Silence ruff's unused-import noise when we prune widgets in a future iteration.
_ = QWidget

__all__ = ["MainWindow"]
