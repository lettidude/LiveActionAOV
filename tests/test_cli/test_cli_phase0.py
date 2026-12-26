"""CLI exit criterion: --version, plugins list, run-shot."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

import live_action_aov
from live_action_aov.cli.app import app
from live_action_aov.io.oiio_io import HAS_OIIO

runner = CliRunner()


def test_version_prints() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert live_action_aov.__version__ in result.stdout


def test_plugins_list_includes_noop() -> None:
    result = runner.invoke(app, ["plugins", "list"])
    assert result.exit_code == 0
    assert "noop" in result.stdout


@pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")
def test_run_shot_produces_sidecar(test_plate_1080p: Path) -> None:
    result = runner.invoke(
        app,
        [
            "run-shot",
            str(test_plate_1080p),
            "--out",
            str(test_plate_1080p.parent / "out"),
            "--passes",
            "noop",
        ],
    )
    assert result.exit_code == 0, result.stdout
    # Sidecar file should have been written in the same folder.
    written = sorted(
        (
            sorted(test_plate_1080p.parent.joinpath("out", test_plate_1080p.name).glob("v*"))[-1]
            / "passes"
        ).glob("*.utility.*.exr")
    )
    assert len(written) == 5


@pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")
def test_run_shot_without_out_writes_next_to_the_plate(test_plate_1080p: Path) -> None:
    result = runner.invoke(app, ["run-shot", str(test_plate_1080p), "--passes", "noop"])
    assert result.exit_code == 0, result.stdout
    sibling = test_plate_1080p.parent / f"{test_plate_1080p.name}_utility"
    written = sorted((sibling / "v001" / "passes").glob("*.utility.*.exr"))
    assert len(written) == 5
    assert not list(test_plate_1080p.glob("*.utility.*"))  # plate folder stays clean


@pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")
def test_run_shot_says_the_frames_it_runs(test_plate_1080p: Path, tmp_path: Path) -> None:
    first = min(int(p.stem.split(".")[-1]) for p in test_plate_1080p.glob("*.exr"))
    span = ["--first", str(first + 1), "--last", str(first + 2)]
    base = ["run-shot", str(test_plate_1080p), "--out", str(tmp_path), "--passes", "noop"]
    result = runner.invoke(app, [*base, *span])
    assert result.exit_code == 0, result.stdout
    assert f"frames {first + 1}..{first + 2} " in result.stdout
    assert len(list(tmp_path.rglob("*.utility.*.exr"))) == 2


@pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")
def test_run_shot_proxy_and_window_options(test_plate_1080p: Path, tmp_path: Path) -> None:
    base = ["run-shot", str(test_plate_1080p), "--out", str(tmp_path), "--passes", "noop"]
    ok = runner.invoke(app, [*base, "--proxy", "320", "--window", "off"])
    assert ok.exit_code == 0, ok.stdout
    auto = runner.invoke(app, [*base, "--proxy", "auto"])
    assert auto.exit_code == 0 and "--proxy auto:" in auto.stdout, auto.stdout
    assert runner.invoke(app, [*base, "--proxy", "big"]).exit_code == 2
    assert runner.invoke(app, [*base, "--window", "1"]).exit_code == 2


def test_doctor_reports_the_machine_and_a_suggestion(monkeypatch: pytest.MonkeyPatch) -> None:
    from live_action_aov.passes.matte import ltx_alpha

    monkeypatch.setattr(ltx_alpha, "comfy_check", lambda params=None: (False, "not reachable"))
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0, result.stdout
    for word in ("GPU", "SAM 3.1", "LTX Alpha", "Suggested for"):
        assert word in result.stdout


@pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")
def test_run_shot_crowd_flag_reaches_the_matte_pass(
    test_plate_1080p: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs: list = []
    monkeypatch.setattr(live_action_aov, "run", lambda job, **kw: jobs.append(job))
    base = ["run-shot", str(test_plate_1080p), "--out", str(tmp_path)]
    res = runner.invoke(app, [*base, "--passes", "matte", "--crowd"])
    assert res.exit_code == 0, res.stdout
    assert "Crowd mode is on" in res.stdout
    matte = next(p for p in jobs[-1].passes if p.name == "sam3_matte")
    assert matte.params == {"sam31_tiles": "on"}
    res = runner.invoke(app, [*base, "--passes", "matte"])
    matte = next(p for p in jobs[-1].passes if p.name == "sam3_matte")
    assert "sam31_tiles" not in matte.params
    res = runner.invoke(app, [*base, "--passes", "noop", "--crowd"])
    assert "--crowd ignored" in res.stdout
