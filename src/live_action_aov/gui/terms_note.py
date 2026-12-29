# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""The note about a model whose licence allows paid work on conditions: shown
once per licence, the first time such a model is run or downloaded. It informs,
it never stops a run. "Got it" is remembered (QSettings `licences/noted`)."""

from __future__ import annotations

from collections.abc import Iterable
from html import escape

from PySide6.QtCore import QSettings, Qt, QUrl
from PySide6.QtWidgets import QMessageBox, QWidget

from live_action_aov.gui.pass_catalog import PASS_CATALOG, ModelEntry, find_entry
from live_action_aov.licences import Terms

_KEY = "licences/noted"


def _noted() -> list[str]:
    v = str(QSettings("LiveActionAOV", "LiveActionAOV").value(_KEY, "") or "")
    return [x for x in v.split(",") if x]


def is_seen(terms: Terms) -> bool:
    return terms.folder in _noted()


def mark_seen(terms: Terms) -> None:
    QSettings("LiveActionAOV", "LiveActionAOV").setValue(
        _KEY, ",".join(sorted({*_noted(), terms.folder}))
    )


def entries_with_terms(keys: Iterable[str]) -> list[ModelEntry]:
    """The catalog entries among `keys` that have conditions, each once."""
    found = (find_entry(k) for k in dict.fromkeys(keys))
    return [e for e in found if e is not None and e.terms is not None]


def all_entries_with_terms() -> list[ModelEntry]:
    return entries_with_terms(e.key for es in PASS_CATALOG.values() for e in es)


def link(url: str, text: str) -> str:
    return f'<a href="{escape(url)}" style="color: #7fb0e0;">{escape(text)}</a>'


def note_html(terms: Terms) -> str:
    points = "".join(f"<li>{escape(p)}</li>" for p in terms.points)
    copy = QUrl.fromLocalFile(str(terms.file("LICENSE.txt"))).toString()
    return (
        f"<p>{escape(terms.intro)}</p><ul>{points}</ul>"
        f"<p>{link(terms.url, 'Register or read more')} &nbsp;|&nbsp; "
        f"{link(copy, 'Read the full licence')}</p>"
        f"<p>{escape(terms.attribution)}</p>"
    )


def show_once(parent: QWidget | None, entries: Iterable[ModelEntry]) -> None:
    """One note per licence not seen yet. Always returns: nothing is refused."""
    by_terms: dict[Terms, list[str]] = {}
    for e in entries:
        if e.terms is not None and not is_seen(e.terms):
            by_terms.setdefault(e.terms, []).append(e.label.split(" - ")[0])
    for terms, names in by_terms.items():
        models = ", ".join(dict.fromkeys(names))
        box = QMessageBox(parent)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(f"{models}: licence")
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        box.setText(note_html(terms))
        got_it = box.addButton("Got it", QMessageBox.ButtonRole.AcceptRole)
        box.exec()
        if box.clickedButton() is got_it:
            mark_seen(terms)


__all__ = [
    "all_entries_with_terms",
    "entries_with_terms",
    "is_seen",
    "link",
    "mark_seen",
    "note_html",
    "show_once",
]
