"""`--normals-backend auto`: Marigold V2 where it can run, else no normals and a
line that says so. Never a research-only model by itself."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from live_action_aov.cli import app as cli
from live_action_aov.passes.intrinsic.marigold_v2 import MarigoldV2NormalsPass

runner = CliRunner()


@pytest.fixture
def resolved(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The passes the licence gate sees; nothing after it runs."""
    seen: list[list[str]] = []

    def gate(names: list[str], _allow: bool) -> None:
        seen.append(names)
        raise cli.typer.Exit(code=7)

    monkeypatch.setattr(cli, "_licence_gate", gate)
    return seen


def _run(tmp_path: Path, *args: str):
    r = runner.invoke(cli.app, ["run-shot", str(tmp_path), *args])
    return r.exit_code, " ".join(r.stdout.split())


def test_auto_is_marigold_v2_where_it_can_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resolved: list[list[str]]
) -> None:
    monkeypatch.setattr(MarigoldV2NormalsPass, "missing_setup", classmethod(lambda c, p=None: ""))
    assert _run(tmp_path, "-p", "flow,depth,normals")[0] == 7
    assert resolved == [["flow", "video_depth_steady", "marigold_v2_normals"]]


def test_auto_leaves_the_normals_out_and_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resolved: list[list[str]]
) -> None:
    monkeypatch.setattr(
        MarigoldV2NormalsPass, "missing_setup", classmethod(lambda c, p=None: "it has 12 GB.")
    )
    code, out = _run(tmp_path, "-p", "flow,depth,normals", "--stabilise", "normals")
    assert code == 7 and "No normals in this run. it has 12 GB." in out
    assert resolved == [["flow", "video_depth_steady"]]
    # Nothing else asked for: that is an error, not an empty run.
    assert _run(tmp_path, "-p", "normals")[0] == 2
    # A model named by hand is not touched.
    assert _run(tmp_path, "-p", "normals", "--normals-backend", "normalcrafter")[0] == 7
    assert resolved[-1] == ["normalcrafter"]
