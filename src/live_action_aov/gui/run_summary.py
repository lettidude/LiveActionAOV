# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""The notice at the end of a batch: every pass that did not run as asked
(fell back to another engine, failed, was skipped), per shot, with the reason.
Nothing to say = no window."""

from __future__ import annotations

import html
from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from live_action_aov.gui.submit_worker import PassIssue

_COLOUR = {"fell_back": "#e0a040", "skipped": "#e0a040", "failed": "#e65c5c"}


@dataclass(frozen=True)
class ShotOutcome:
    shot: str
    issues: tuple[PassIssue, ...] = ()
    error: str = ""  # the whole run failed

    @property
    def needs_a_look(self) -> bool:
        return bool(self.error) or any(not (i.expected or i.by_user) for i in self.issues)


def headline(outcomes: list[ShotOutcome]) -> str:
    """ "2 passes used another engine, 1 failed" over the whole batch."""
    issues = [i for o in outcomes for i in o.issues if not (i.expected or i.by_user)]
    runs = sum(1 for o in outcomes if o.error)
    fell = sum(1 for i in issues if i.status == "fell_back")
    failed = sum(1 for i in issues if i.status == "failed")
    skipped = sum(1 for i in issues if i.status == "skipped")
    bits = []
    if runs:
        bits.append(f"{runs} shot{'s' if runs != 1 else ''} failed")
    if fell:
        bits.append(f"{fell} pass{'es' if fell != 1 else ''} used another engine")
    if failed:
        bits.append(f"{failed} pass{'es' if failed != 1 else ''} failed")
    if skipped:
        bits.append(f"{skipped} skipped")
    return ", ".join(bits)


def summary_html(outcomes: list[ShotOutcome]) -> str:
    parts: list[str] = []
    for o in outcomes:
        if not o.needs_a_look:
            continue
        rows = [f"<p style='margin:10px 0 2px 0'><b>{html.escape(o.shot)}</b></p>"]
        if o.error:
            rows.append(
                f"<p style='margin:0 0 4px 12px; color:{_COLOUR['failed']}'>Run failed</p>"
                f"<p style='margin:0 0 6px 24px'>{html.escape(o.error)}</p>"
            )
        for i in o.issues:
            colour = "#8f9196" if i.expected or i.by_user else _COLOUR.get(i.status, "#e0a040")
            rows.append(
                f"<p style='margin:0 0 2px 12px'>{html.escape(i.label)}: "
                f"<span style='color:{colour}'>{html.escape(i.what)}</span></p>"
            )
            if i.reason:
                rows.append(f"<p style='margin:0 0 6px 24px'>{html.escape(i.reason)}</p>")
        parts.append("".join(rows))
    return "".join(parts)


class RunSummaryDialog(QDialog):
    """Not modal: the next batch can start behind it."""

    def __init__(self, outcomes: list[ShotOutcome], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Run finished: have a look")
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(620, 360)
        head = QLabel(headline(outcomes))
        head.setWordWrap(True)
        head.setStyleSheet("font-weight: 600; font-size: 10pt;")
        body = QTextBrowser()
        body.setHtml(summary_html(outcomes))
        self.body = body
        hint = QLabel("The other passes are written. Shots marked ⚠ in the list keep the details.")
        hint.setStyleSheet("color: #8f9196;")
        hint.setVisible(any(not o.error for o in outcomes if o.needs_a_look))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        lay = QVBoxLayout(self)
        for w in (head, body, hint, buttons):
            lay.addWidget(w)


__all__ = ["RunSummaryDialog", "ShotOutcome", "headline", "summary_html"]
