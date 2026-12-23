# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""What the GUI asks before a batch starts: passes that are not installed on
this machine, LTX mattes without a ComfyUI. Said before Run, not by a crash
in the middle of it or a line in the log."""

from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtWidgets import QMessageBox, QProgressDialog, QWidget

from live_action_aov.core.job import PassConfig
from live_action_aov.gui.comfy_status import STARTING, ComfyMonitor
from live_action_aov.gui.pass_catalog import pass_label
from live_action_aov.models.readiness import Readiness, pass_readiness


@dataclass
class SetupIssue:
    """One plugin that is not ready, and the shots that ask for it."""

    plugin: str
    readiness: Readiness
    shots: list[str] = field(default_factory=list)

    def line(self) -> str:
        return f"{pass_label(self.plugin)}  ({', '.join(self.shots)})\n    {self.readiness.reason}"


def check_setup(jobs: list[tuple[str, list[PassConfig]]]) -> list[SetupIssue]:
    """`jobs`: (shot name, its passes). One entry per plugin that is not ready."""
    seen: dict[str, SetupIssue] = {}
    ready: set[str] = set()
    for shot, configs in jobs:
        for pc in configs:
            if pc.name in ready:
                continue
            issue = seen.get(pc.name)
            if issue is None:
                r = pass_readiness(pc.name, pc.params)
                if r.ready:
                    if not pc.params.get("model_id"):
                        ready.add(pc.name)
                    continue
                issue = seen[pc.name] = SetupIssue(pc.name, r)
            if shot not in issue.shots:
                issue.shots.append(shot)
    return list(seen.values())


def ask_setup(parent: QWidget | None, issues: list[SetupIssue], something_left: bool) -> str:
    """ "run" (without the passes that are not installed), "models" or "cancel".
    `something_left`: is there any other pass to run?"""
    missing = [i for i in issues if i.readiness.state == "missing"]
    late = [i for i in issues if i.readiness.state == "download"]
    parts: list[str] = []
    if missing:
        parts.append("Not installed on this machine:\n\n" + "\n\n".join(i.line() for i in missing))
    if late:
        parts.append("Not downloaded yet:\n\n" + "\n\n".join(i.line() for i in late))
    if missing and not something_left:
        parts.append("There is nothing else to run.")
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("Some passes are not ready")
    box.setText("\n\n".join(parts))
    run = None
    if something_left:
        run = box.addButton(
            "Run without them" if missing else "Download and run",
            QMessageBox.ButtonRole.AcceptRole,
        )
    models = box.addButton("Models…", QMessageBox.ButtonRole.ActionRole)
    cancel = box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(run or cancel)
    box.exec()
    clicked = box.clickedButton()
    if run is not None and clicked is run:
        return "run"
    return "models" if clicked is models else "cancel"


def ask_colorspace(parent: QWidget | None, shots: list[str], choices: tuple[str, ...]) -> str:
    """Only the artist can tell these plates' colourspace: the one they chose,
    or "" (cancel)."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle("Which colourspace?")
    box.setText(
        f"The file does not say, and the name does not settle it: {', '.join(shots)}.\n\n"
        "Choose what the plate is. You can change it later in the Colour tab."
    )
    buttons = {box.addButton(c, QMessageBox.ButtonRole.AcceptRole): c for c in choices}
    cancel = box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(cancel)
    box.exec()
    return buttons.get(box.clickedButton(), "")  # type: ignore[call-overload,no-any-return,unused-ignore]


def ask_ltx(parent: QWidget | None, why: str, shots: list[str], can_start: bool) -> str:
    """LTX is chosen and ComfyUI is not ready: "start", "continue" (with
    ViTMatte), "settings" or "cancel"."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("LTX Alpha mattes need ComfyUI")
    box.setText(f"These shots are set to LTX Alpha mattes: {', '.join(shots)}.\n\n{why}")
    start = settings = None
    if can_start:
        start = box.addButton("Start ComfyUI", QMessageBox.ButtonRole.AcceptRole)
    else:
        settings = box.addButton("ComfyUI settings…", QMessageBox.ButtonRole.ActionRole)
    go = box.addButton("Continue with ViTMatte", QMessageBox.ButtonRole.AcceptRole)
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(start or go)
    box.exec()
    clicked = box.clickedButton()
    if start is not None and clicked is start:
        return "start"
    if settings is not None and clicked is settings:
        return "settings"
    return "continue" if clicked is go else "cancel"


def wait_for_comfy(parent: QWidget | None, monitor: ComfyMonitor) -> None:
    """Until ComfyUI answers, gives up, or the artist stops waiting."""
    dlg = QProgressDialog("Waiting for ComfyUI to start…", "Stop waiting", 0, 0, parent)
    dlg.setWindowTitle("ComfyUI")
    dlg.setMinimumDuration(0)
    dlg.setAutoClose(False)
    dlg.setAutoReset(False)

    def changed() -> None:
        if monitor.state != STARTING:
            dlg.done(0)

    monitor.changed.connect(changed)
    try:
        monitor.poll()
        if monitor.state == STARTING:
            dlg.exec()
    finally:
        monitor.changed.disconnect(changed)
        dlg.deleteLater()


__all__ = ["SetupIssue", "ask_colorspace", "ask_ltx", "ask_setup", "check_setup", "wait_for_comfy"]
