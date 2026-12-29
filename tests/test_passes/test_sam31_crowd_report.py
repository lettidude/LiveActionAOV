"""Crowd mode with `sam31_seed_concepts` (two worker runs): the run report
counts the sessions, time and peak of every run, and the sub-tiles each run
split off keep their own numbers. Stubbed worker, no model, no GPU."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from live_action_aov.passes.matte import sam31_bridge
from live_action_aov.passes.matte.sam3 import SAM3MattePass, _add_run_info
from live_action_aov.passes.matte.sam31_merge import MergeReport

FRAMES = np.full((30, 40, 50, 3), 0.5, np.float32)
CONCEPTS = ["person", "face", "ears"]


class _T:
    def __init__(self, src: int) -> None:
        self.src = src


def test_crowd_report_counts_the_sessions_of_every_run(monkeypatch: pytest.MonkeyPatch) -> None:
    per_run = [2, 3]
    calls: list[int] = []

    def fake_small(frames, concepts, seeds, python, **kw):  # type: ignore[no-untyped-def]
        k = per_run[len(calls)]
        calls.append(k)
        info = kw.get("info")
        if info is not None:
            info.update(
                {
                    "sessions": [{"src": s, "seconds": 1.0} for s in range(k)],
                    "tiles": kw.get("tiles") or [],
                    "seconds": float(k),
                    "peak_vram_gb": float(k),
                }
            )
        return []

    monkeypatch.setattr(sam31_bridge, "run_sam31_small", fake_small)
    monkeypatch.setattr(sam31_bridge, "find_python", lambda p: "py312")
    monkeypatch.setattr(sam31_bridge, "merge_sessions", lambda f, c: ([], MergeReport(), []))
    p = SAM3MattePass(
        {
            "concepts": CONCEPTS,
            "sam31_seed_frames": "multi",
            "sam31_tiles": "on",
            "small_objects": "max",
            "sam31_seed_concepts": ["ears"],
        }
    )
    p._instances, p._priority = [], {}
    p._add_sam31_small(FRAMES, CONCEPTS, 15, 1)
    assert len(calls) == 2
    assert p._crowd_mode["sessions"] == 5
    assert p._crowd_mode["worker_seconds"] == 5.0
    assert p._crowd_mode["peak_vram_gb"] == 3.0


def test_sub_tiles_of_a_later_run_are_renumbered() -> None:
    tiles = [(0, 0, 10, 10), (0, 10, 10, 20)]
    info: dict[str, Any] = {}
    sub_a = (0, 0, 5, 5)
    sub_b = (0, 10, 5, 15)
    run1 = {"tiles": [*tiles, sub_a], "sessions": [{"src": 0}, {"src": 3, "split": True}]}
    t1 = [_T(0), _T(1), _T(3)]
    _add_run_info(info, run1, t1, tiles)
    run2 = {"tiles": [*tiles, sub_b], "sessions": [{"src": 2}, {"src": 3, "split": True}]}
    t2 = [_T(2), _T(3)]
    _add_run_info(info, run2, t2, tiles)
    assert info["tiles"] == [*tiles, sub_a, sub_b]
    assert [t.src for t in t1] == [0, 1, 3]  # first run unchanged
    assert [t.src for t in t2] == [2, 4]  # its sub-tile is now tile 4
    assert [s["src"] for s in info["sessions"]] == [0, 3, 2, 4]
