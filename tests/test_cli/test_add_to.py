"""`liveaov run-shot --add-to`: the settings come from the earlier run, what
contradicts it is refused with exit code 2."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from live_action_aov.cli.app import app
from live_action_aov.core.earlier_run import report_file
from live_action_aov.core.registry import get_registry
from live_action_aov.core.run_record import RunInput
from live_action_aov.core.run_report import load_report
from live_action_aov.io.oiio_io import HAS_OIIO
from tests.fixtures.earlier_run import PASSES, H, N, W, first_run, make_older

pytestmark = pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")
runner = CliRunner()


@pytest.fixture(autouse=True)
def _passes(monkeypatch: pytest.MonkeyPatch) -> None:
    reg = get_registry()
    reg.list_passes()
    for name, cls in PASSES.items():
        monkeypatch.setitem(reg._passes, name, cls)


def report_input(version: Path) -> RunInput:
    path = report_file(version)
    assert path is not None
    found = load_report(path).input
    assert found is not None
    return found


def _run(plate: Path, out: Path, *more: str) -> tuple[int, str]:
    r = runner.invoke(app, ["run-shot", str(plate), "--out", str(out), *more])
    return r.exit_code, " ".join(r.output.split())


def test_add_to(tmp_path: Path) -> None:
    from tests.fixtures.generate_test_plate import generate

    plate, out = tmp_path / "sh", tmp_path / "out"
    generate(plate, frame_count=N, width=W, height=H)
    code, text = _run(plate, out, "--passes", "splat_gsplat", "--add-to", "latest")
    assert code == 2 and "no earlier run" in text
    first = ["--passes", "t_matte,t_camera", "--first", "2", "--proxy", "64", "--display-transform"]
    assert _run(plate, out, *first)[0] == 0
    root = out / "sh"

    # By name, by `latest` and by folder; frames, proxy and transform follow.
    for i, to in enumerate(("v001", "latest", str(root / "v001")), start=2):
        code, text = _run(plate, out, "--passes", "splat_gsplat", "--add-to", to)
        assert code == 0, text
        rep = load_report(report_file(root / f"v{i:03d}"))  # type: ignore[arg-type]
        assert rep.shot.frame_range == (2, N)
        assert rep.shot.proxy_long_edge == 64
        assert rep.input is not None and rep.input.display_transform
        assert rep.adds_to == ("v002" if to == "latest" else "v001")

    # An aspect typed in the app over a file that says 1.0 is carried over.
    for older in (False, True):
        shot = first_run(plate, root / "v010", pixel_aspect=1.33)
        assert shot.status == "done"
        if older:
            make_older(root / "v010")
        code, text = _run(plate, out, "--passes", "splat_gsplat", "--add-to", "v010")
        assert code == 0, text
        comp = next((root / "v011").glob("*.comp.nk")).read_text(encoding="utf-8")
        assert " 1.33 LiveActionAOV_" in comp
        assert report_input(root / "v011").pixel_aspect == 1.33
        for v in ("v010", "v011"):
            shutil.rmtree(root / v)

    add = ("--passes", "splat_gsplat", "--add-to", "v001")
    for more, words in (
        (("--first", "1"), "frames 2-4; this shot is now set to frames 1-4"),
        (("--proxy", "80"), "a 64 px proxy; this shot is now set to a 80 px proxy"),
        (("--no-display-transform",), "without the display transform"),
        (("--set", 'splat_gsplat.mask_labels=["bag"]'), "one by one"),
    ):
        code, text = _run(plate, out, *add, *more)
        assert code == 2 and words in text, text
    code, text = _run(plate, out, "--passes", "splat_gsplat", "--add-to", "v042")
    assert code == 2 and "There is no v042" in text
    assert not (root / "v005").exists()  # a refusal leaves nothing behind
