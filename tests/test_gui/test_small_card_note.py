"""MegaFlow on a small card: one line under it, and nothing else changes."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QLabel

from live_action_aov.core.hardware import Hardware
from live_action_aov.gui import inspector
from live_action_aov.gui.shot_state import ShotRegistry


@pytest.mark.parametrize(("vram", "told"), [(6.0, True), (7.99, False), (32.0, False)])
def test_megaflow_line_only_on_a_small_card(
    window: object, monkeypatch: pytest.MonkeyPatch, vram: float, told: bool
) -> None:
    monkeypatch.setattr(inspector, "_MACHINE", (Hardware("card", vram, 64.0, 32.0, "cuda"), False))
    panel = inspector.InspectorPanel(ShotRegistry())
    assert ("flow_megaflow" in panel._model_notes) is told
    if told:
        line = panel._model_notes["flow_megaflow"].findChild(QLabel)
        assert "very slow on this card" in line.text() and "RAFT" in line.text()
    assert panel._model_radios["flow_megaflow"].isEnabled()  # a note, no block
    panel.deleteLater()
