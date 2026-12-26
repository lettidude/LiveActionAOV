"""The shot list says how each shot is doing without scrolling, at the size
the window starts with and with a long shot name."""

from __future__ import annotations

from math import ceil
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontMetrics, QFontMetricsF
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionViewItem

from live_action_aov.gui.main_window import MainWindow
from live_action_aov.gui.shot_list import _fit_label, _format_item_label
from live_action_aov.gui.shot_state import ShotState

NAME = "abc_010_0010_plate_main_v00123"  # 30 characters

SIGNS = {
    "queued": "•",
    "later": "◷",
    "running": "⟳",
    "done": "✓",
    "done_skipped": "✓»",
    "fallback": "⚠",
    "failed": "✗",
    "skipped": "»",
    "cancelled": "■",
}


def _add(window: MainWindow, how: str, name: str = NAME) -> ShotState:
    s = ShotState(
        name=name,
        folder=Path("."),
        sequence_pattern="a.####.exr",
        frame_range=(1001, 1100),
        resolution=(1920, 1080),
    )
    s.status = {"later": "queued", "done_skipped": "done", "fallback": "done"}.get(how, how)  # type: ignore[assignment]
    s.put_off = how == "later"
    if how == "done_skipped":
        s.last_run_mark, s.last_skipped = "skipped", ["Camera: skipped by you"]
    if how == "fallback":
        s.last_run_mark = "fallback"
    window._registry.add(s)
    return s


def _size(window: MainWindow, w: int, h: int) -> None:
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.resize(w, h)
    window.show()
    for _ in range(5):
        QApplication.processEvents()


def _seen(window: MainWindow, row: int) -> str:
    """What is on screen of a row: its text, cut where the panel ends."""
    lst = window._shot_list._list
    index = lst.model().index(row, 0)
    opt = QStyleOptionViewItem()
    lst.initViewItemOption(opt)
    opt.rect = lst.visualRect(index)
    lst.itemDelegate().initStyleOption(opt, index)
    text = lst.style().subElementRect(QStyle.SubElement.SE_ItemViewItemText, opt, lst)
    right = min(text.right(), lst.viewport().width())
    return opt.fontMetrics.elidedText(
        opt.text, Qt.TextElideMode.ElideRight, right - text.left() + 1
    )


@pytest.mark.parametrize("width", [1200, 1900])
def test_the_status_is_always_there(window: MainWindow, width: int) -> None:
    for how in SIGNS:
        _add(window, how)
    _size(window, width, 720)
    for row, (how, sign) in enumerate(SIGNS.items()):
        seen = _seen(window, row)
        assert seen.startswith(f"{sign} a"), (how, seen)
        assert "3" in seen, (how, seen)  # the end of the name says which take
    assert window._shot_list._list.horizontalScrollBar().maximum() == 0


def test_a_flag_for_a_human_stays_too(window: MainWindow) -> None:
    s = _add(window, "done")
    s.last_needs_human = ["check the matte", "check the camera"]
    window._registry.notify_updated(s)
    _size(window, 1200, 720)
    seen = _seen(window, 0)
    assert seen.startswith("✓ a") and seen.endswith("⚑ 2")


def test_the_words_go_before_the_name_does(window: MainWindow) -> None:
    s = _add(window, "running", "sh010")
    fm = window._shot_list._list.fontMetrics()

    def width(text: str) -> int:
        return ceil(QFontMetricsF(fm).horizontalAdvance(text))

    whole = "⟳ sh010   (100 fr)   running"
    assert _format_item_label(s) == whole
    wide = width(whole)
    assert _fit_label(s, fm, wide) == whole
    assert _fit_label(s, fm, wide - 1) == "⟳ sh010   running"
    assert _fit_label(s, fm, width("⟳ sh010")) == "⟳ sh010"


@pytest.mark.parametrize("how", list(SIGNS))
def test_a_row_is_never_cut_by_a_part_of_a_pixel(window: MainWindow, how: str) -> None:
    """A scaled screen (125 %) draws letters on parts of a pixel."""
    font = QFont(window.font())
    for spacing in (0.1, 0.3, 0.37):
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
        fm = QFontMetrics(font)
        for name in ("sh010", "jungle_run", NAME):
            s = _add(window, how, name)
            whole = fm.horizontalAdvance(_format_item_label(s))
            for width in range(whole // 2, whole + 3):
                text = _fit_label(s, fm, width)
                drawn = fm.elidedText(text, Qt.TextElideMode.ElideRight, width)
                assert drawn == text, (spacing, width)


def test_the_tooltip_has_the_whole_status(window: MainWindow) -> None:
    _add(window, "done_skipped")
    tip = window._shot_list._list.item(0).toolTip()
    assert NAME in tip and "100 total" in tip and "Status: done, 1 skipped" in tip
