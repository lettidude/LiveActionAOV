"""Crowd mode tracks scenery concepts (sky, water ...) on the whole frame
only, not on the zoomed tiles. Stubbed worker, no model, no GPU."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from live_action_aov.passes.matte import sam31_bridge
from live_action_aov.passes.matte.sam3 import SAM3MattePass
from live_action_aov.passes.matte.sam31_merge import MergeReport

FRAMES = np.full((30, 120, 160, 3), 0.5, np.float32)


def _calls(monkeypatch: pytest.MonkeyPatch, params: dict[str, Any]) -> list[tuple[list[str], int]]:
    calls: list[tuple[list[str], int]] = []

    def fake_small(frames, concepts, seeds, python, **kw):  # type: ignore[no-untyped-def]
        calls.append((list(concepts), len(kw.get("tiles") or [])))
        return []

    monkeypatch.setattr(sam31_bridge, "run_sam31_small", fake_small)
    monkeypatch.setattr(sam31_bridge, "find_python", lambda p: "py312")
    monkeypatch.setattr(sam31_bridge, "merge_sessions", lambda f, c: ([], MergeReport(), []))
    concepts = ["person", "sky", "water"]
    p = SAM3MattePass({"concepts": concepts, **params})
    p._instances, p._priority = [], {}
    p._add_sam31_small(FRAMES, concepts, 15, 1)
    return calls


def test_crowd_mode_tracks_scenery_on_the_whole_frame_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _calls(monkeypatch, {"sam31_tiles": "on"})
    assert [c for c, _ in calls] == [["person"], ["sky", "water"]]
    assert calls[0][1] > 0 and calls[1][1] == 0


def test_tile_scenery_true_keeps_every_concept_on_the_tiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _calls(monkeypatch, {"sam31_tiles": "on", "sam31_tile_scenery": True})
    assert len(calls) == 1 and calls[0][0] == ["person", "sky", "water"] and calls[0][1] > 0


def test_without_crowd_mode_nothing_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _calls(monkeypatch, {}) == [(["person", "sky", "water"], 0)]


def test_an_explicit_scenery_list_decides(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _calls(monkeypatch, {"sam31_tiles": "on", "scenery_labels": ["water"]})
    assert [c for c, _ in calls] == [["person", "sky"], ["water"]]
