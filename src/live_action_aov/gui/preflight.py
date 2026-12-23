# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""What the GUI asks before a batch starts: passes that are not installed on
this machine. Said before Run, not by a crash in the middle of it."""

from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtWidgets import QMessageBox, QWidget

from live_action_aov.core.job import PassConfig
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


__all__ = ["SetupIssue", "ask_setup", "check_setup"]
