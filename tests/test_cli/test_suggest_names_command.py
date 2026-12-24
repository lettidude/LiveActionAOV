"""`liveaov suggest-names <folder>`: prints names, runs nothing else."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from live_action_aov.cli.app import app
from live_action_aov.core import suggest_names as sn
from live_action_aov.passes.matte import sam31_names


@pytest.fixture(autouse=True)
def _fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    def check(jobs: Any, stop: Any, tell: Any) -> None:
        for i in range(len(jobs[0][0])):
            tell(0, i + 1, frozenset({"person"}))

    monkeypatch.setattr(sn, "free_commit_gb", lambda: 64.0)
    monkeypatch.setattr(sn.OllamaNamer, "problem", lambda self: "")
    monkeypatch.setattr(sn.OllamaNamer, "names", lambda self, f, stop: ["a man", "ghost"])
    monkeypatch.setattr(sn.OllamaNamer, "unload", lambda self: None)
    monkeypatch.setattr(sam31_names, "check_names", check)


def test_prints_the_names(test_plate_1080p: Path) -> None:
    before = sorted(test_plate_1080p.parent.rglob("*"))
    r = CliRunner().invoke(app, ["suggest-names", str(test_plate_1080p)])
    assert r.exit_code == 0, r.output
    assert "person\tfound on 5 of 5 frames" in r.stdout
    assert "ghost\tfound on 0 of 5 frames" in r.stdout
    assert sorted(test_plate_1080p.parent.rglob("*")) == before


def test_says_why_not(test_plate_1080p: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sn.OllamaNamer, "problem", lambda self: "It is not running.")
    r = CliRunner().invoke(app, ["suggest-names", str(test_plate_1080p)])
    assert r.exit_code == 1 and "It is not running." in r.output
