"""Add a pass to a run that is already there: what is read back is exact, the
earlier run is not touched, the comp reads both, and every case that cannot
work is refused with a sentence before a version folder is made."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import live_action_aov
from live_action_aov.core import earlier_run
from live_action_aov.core.earlier_run import (
    EarlierRunError,
    comp_parts,
    open_run,
    read_channels,
    report_file,
    run_choices,
)
from live_action_aov.core.job import Job, PassConfig
from live_action_aov.core.registry import get_registry
from live_action_aov.core.run_report import load_report
from live_action_aov.io.oiio_io import HAS_OIIO, write_exr
from tests.fixtures.earlier_run import (
    PASSES,
    FakeSplat,
    H,
    N,
    W,
    add_run,
    first_run,
    make_older,
    make_shot,
)

pytestmark = pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")

SPLAT = ["splat.R", "splat.G", "splat.B", "splat.A", "splat.Z"]


@pytest.fixture(autouse=True)
def _passes(monkeypatch: pytest.MonkeyPatch) -> None:
    reg = get_registry()
    reg.list_passes()  # loaded on first use: not over the ones below
    for name, cls in PASSES.items():
        monkeypatch.setitem(reg._passes, name, cls)


@pytest.fixture
def plate(tmp_path: Path) -> Path:
    from tests.fixtures.generate_test_plate import generate

    folder = tmp_path / "plate"
    generate(folder, frame_count=N, width=W, height=H)
    return folder


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "sh"


def _splat(version: Path, frame: int) -> list[np.ndarray]:
    found = sorted((version / "passes").rglob(f"*{frame:04d}.exr"))
    for f in found:
        try:
            return read_channels(f, SPLAT)
        except EarlierRunError:
            continue
    raise AssertionError(f"no splat in {version} at {frame}")


def _linear(plate: Path, root: Path) -> list[np.ndarray]:
    """The same background at the exposure of v001."""
    add_run(plate, root / "v003", root / "v001")
    return _splat(root / "v003", 1)


def _hashes(folder: Path) -> dict[str, str]:
    return {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob("*")
        if p.is_file()
    }


def _edit_report(version: Path, change: Any) -> None:
    path = report_file(version)
    assert path is not None
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


# --- what comes back ---------------------------------------------------


@pytest.mark.parametrize(
    ("over", "params"),
    [
        ({}, {}),
        ({"delivery_layout": "per_pass"}, {}),
        ({"delivery_compression": "dwab:45", "delivery_dtype": "float16"}, {}),
        ({}, {"t_matte": {"crypto": False}}),
        ({"delivery_layout": "per_pass"}, {"t_matte": {"crypto": False}}),
    ],
    ids=["one file", "per pass", "compact", "masks", "masks per pass"],
)
def test_same_as_in_one_run(
    plate: Path, root: Path, over: dict[str, Any], params: dict[str, dict[str, Any]]
) -> None:
    """Person, part of the person and bag; the background sees the same masks,
    camera and plate from disk as in one run."""
    first_run(plate, root / "v001", ("t_matte", "t_camera", "splat_gsplat"), params, **over)
    in_memory = dict(FakeSplat.seen)
    first_run(plate, root / "v002", params=params, **over)
    before = _hashes(root / "v002")
    shot = add_run(plate, root / "v003", root / "v002", **over)
    assert shot.status == "done"
    assert _hashes(root / "v002") == before  # the earlier run is only read
    assert FakeSplat.seen["solve"] == in_memory["solve"]
    for f in range(1, N + 1):
        for a, b in zip(_splat(root / "v001", f), _splat(root / "v003", f), strict=True):
            np.testing.assert_array_equal(a, b)
    assert float(_splat(root / "v003", 2)[0].mean()) > 0.05  # there were masks


@pytest.mark.parametrize("crypto", [True, False], ids=["cryptomatte", "masks"])
def test_scenery_stays_in_the_background(plate: Path, root: Path, crypto: bool) -> None:
    """The tree stays in, the wall drawn by hand is cut out: the same from
    disk as in one run."""
    params = {"t_matte": {"crypto": crypto, "scenery": True}}
    keep = {"keep_labels": "auto"}
    passes = ("t_matte", "t_camera", "splat_gsplat")
    first_run(plate, root / "v001", passes, {**params, "splat_gsplat": keep})
    first_run(plate, root / "v002", passes, params)  # the tree is cut out
    first_run(plate, root / "v003", params=params)
    assert add_run(plate, root / "v004", root / "v003", keep).status == "done"
    assert add_run(plate, root / "v005", root / "v003").status == "done"
    for f in range(1, N + 1):
        kept, cut = _splat(root / "v001", f)[0], _splat(root / "v002", f)[0]
        np.testing.assert_array_equal(kept, _splat(root / "v004", f)[0])
        np.testing.assert_array_equal(cut, _splat(root / "v005", f)[0])
        tree, wall = int(W * 0.95), int(W * 0.6)
        assert kept[5, tree] == 0.0 and cut[5, tree] == 1.0
        assert kept[5, wall] == cut[5, wall] == 1.0


def test_a_run_that_does_not_say_what_is_scenery(plate: Path, root: Path) -> None:
    """Nothing is kept, and the artist is told."""
    first_run(plate, root / "v001", params={"t_matte": {"scenery": True}})
    _edit_report(root / "v001", lambda d: [p.pop("objects", None) for p in d["passes"]])
    shot = make_shot(plate, root / "v002", add_to=root / "v001", colorspace="auto")
    ask = [PassConfig(name="splat_gsplat", params={"keep_labels": "auto"})]
    assert any("which objects are scenery" in n for n in earlier_run.prepare(shot, ask).notes)
    assert not earlier_run.prepare(shot, [PassConfig(name="splat_gsplat")]).notes


def test_the_new_version_only_holds_the_new_pass(plate: Path, root: Path) -> None:
    import OpenImageIO as oiio

    first_run(plate, root / "v001")
    add_run(plate, root / "v002", root / "v001")
    f = next((root / "v002" / "passes").glob("*0001.exr"))
    spec = oiio.ImageInput.open(str(f)).spec()
    assert sorted(spec.channelnames) == sorted(SPLAT)
    assert spec.getattribute("liveaov/adds_to") == "v001"
    assert not (root / "v002" / "camera").exists()
    rep = load_report(report_file(root / "v002"))  # type: ignore[arg-type]
    assert rep.adds_to == "v001"
    assert [p.name for p in rep.passes] == ["splat_gsplat"]


def test_proxy_run(plate: Path, root: Path) -> None:
    """The proxy comes from the earlier run's report; masks come back at plate
    size and the pass takes them."""
    first_run(plate, root / "v001", proxy_long_edge=48)
    shot = add_run(plate, root / "v002", root / "v001", proxy_long_edge=48)
    assert shot.status == "done"
    assert float(_splat(root / "v002", 2)[0].mean()) > 0.05


def test_no_masks_keeps_everyone(plate: Path, root: Path) -> None:
    first_run(plate, root / "v001", ("t_camera",))
    add_run(plate, root / "v002", root / "v001")
    assert FakeSplat.seen["tracks"] == 0
    log = "".join(p.read_text() for p in (root / "v002" / "logs").glob("*.log"))
    assert "people stay in the 3D background" in log


def test_frames_without_a_camera_are_written_empty(plate: Path, root: Path) -> None:
    first_run(plate, root / "v001", params={"t_camera": {"skip": [3]}})
    add_run(plate, root / "v002", root / "v001")
    assert not np.any(_splat(root / "v002", 3))
    assert np.any(_splat(root / "v002", 2))
    assert len(list((root / "v002" / "passes").glob("*.exr"))) == N


def test_auto_colour_is_taken_from_the_earlier_run(plate: Path, root: Path) -> None:
    from live_action_aov.core.pass_base import DisplayTransformParams

    t = DisplayTransformParams(input_colorspace="acescg", manual_exposure_ev=1.25)
    first_run(plate, root / "v001", transform=t)
    shot = add_run(plate, root / "v002", root / "v001")
    assert shot.colorspace == "acescg"
    assert shot.transform.manual_exposure_ev == 1.25


# --- versions on versions ----------------------------------------------


def test_chain_and_comp(plate: Path, root: Path) -> None:
    first_run(plate, root / "v001")
    add_run(plate, root / "v002", root / "v001")
    add_run(plate, root / "v003", root / "v002")
    run = open_run(root / "v003")
    assert [r.label for r in run.chain()] == ["v003", "v002", "v001"]
    text = (root / "v003" / "sh_v003.comp.nk").read_text(encoding="utf-8")
    assert "../v001/passes/sh_v001.utility.####.exr" in text  # Cryptomatte
    assert "v002" not in re.sub(r"Note_versions.*?\n}", "", text, flags=re.S).replace(
        "sh_v002.comp", ""
    )  # its background was made again
    assert "passes/sh_v003.utility.####.exr" in text
    assert "../v001/camera/sh_v001.points.obj" in text
    assert "Camera_t" in text
    assert "v003 adds to v002 and v001" in text
    names = re.findall(r"^ name (\S+)$", text, flags=re.M)
    assert len(names) == len(set(names))  # Nuke renames doubles and loses links
    assert str(root).replace("\\", "/") not in text  # nothing breaks when the shot moves


def test_newest_version_wins_per_channel(plate: Path, root: Path) -> None:
    first_run(plate, root / "v001", ("t_matte", "t_camera", "splat_gsplat"))
    add_run(plate, root / "v002", root / "v001")
    parts = comp_parts(open_run(root / "v002"), set())
    owner = {c: p.pattern for p in parts.passes for c in p.channels}
    assert all(owner[c].startswith("../v002/") for c in SPLAT)
    assert parts.cryptomatte.startswith("../v001/")


def test_the_tracked_head_of_the_earlier_run_stays_in_the_comp(plate: Path, root: Path) -> None:
    first_run(plate, root / "v001")
    head = root / "v001" / "head"
    (head / "obj").mkdir(parents=True)
    (head / "cam.nk").write_text("Camera2 {\n name HeadCam\n xpos 0\n ypos 0\n}\n", "utf-8")
    files = {"camera_nuke": "head/cam.nk", "mesh": "head/obj/sh_v001.head.####.obj"}
    _edit_report(root / "v001", lambda d: d["files"].update(head={**files, "made_by": "small"}))
    add_run(plate, root / "v002", root / "v001")
    text = (root / "v002" / "sh_v002.comp.nk").read_text(encoding="utf-8")
    assert "/../v001/head/obj/sh_v001.head.####.obj" in text
    assert "name HeadCam" in text and "the tracked head\\nsmall" in text


@pytest.mark.parametrize(("space", "read"), [("metric", False), ("relative", True)])
def test_ao_made_from_metres_is_not_read_again(
    plate: Path, root: Path, space: str, read: bool
) -> None:
    """Runs up to 0.13.0 made AO by themselves, wrong on depth in metres."""
    first_run(plate, root / "v001")
    for f in range(1, N + 1):
        write_exr(
            root / "v001" / "passes" / "more" / f"sh_v001.more.{f:04d}.exr",
            np.ones((H, W, 2), np.float32),
            ["ao.a", "P.x"],
            attrs={"liveaov/depth/space": space},
        )
    entry = {
        "label": "more",
        "pattern": "passes/more/sh_v001.more.####.exr",
        "channels": ["ao.a", "P.x"],
    }
    _edit_report(root / "v001", lambda d: d["files"]["passes"].append(entry))
    before = _hashes(root / "v001")
    assert add_run(plate, root / "v002", root / "v001").status == "done"
    assert _hashes(root / "v001") == before  # the old files stay as they are
    parts = comp_parts(open_run(root / "v001"), set())
    more = next(p for p in parts.passes if "/more/" in p.pattern)
    assert more.channels == (["ao.a", "P.x"] if read else ["P.x"])
    comp = (root / "v002" / "sh_v002.comp.nk").read_text(encoding="utf-8")
    assert "sh_v001.more" in comp
    assert ("{ao " in comp) == read


def test_the_whole_shot_folder_can_move(plate: Path, root: Path, tmp_path: Path) -> None:
    first_run(plate, root / "v001")
    add_run(plate, root / "v002", root / "v001")
    moved = tmp_path / "elsewhere" / "sh"
    shutil.copytree(root, moved)
    shutil.rmtree(root)
    assert [r.label for r in open_run(moved / "v002").chain()] == ["v002", "v001"]
    assert add_run(plate, moved / "v003", moved / "v002").status == "done"


def test_run_choices(plate: Path, root: Path) -> None:
    first_run(plate, root / "v001")
    first_run(plate, root / "v002")
    _edit_report(root / "v002", lambda d: d.update(adds_to="v000"))
    (root / "v003").mkdir()  # nothing in it
    choices = run_choices(root)
    assert [(c.label, bool(c.problem)) for c in choices] == [("v002", True), ("v001", False)]
    assert "start a new run" in choices[0].problem


# --- refusals ----------------------------------------------------------


def _touch_plate(plate: Path) -> None:
    f = sorted(plate.glob("*.exr"))[0]
    t = f.stat().st_mtime + 60
    os.utime(f, (t, t))


def _refused(plate: Path, root: Path, match: str, to: str = "v001", **over: Any) -> None:
    new = root / "v009"
    FakeSplat.seen = {}
    with pytest.raises(EarlierRunError, match=match):
        add_run(plate, new, root / to, **over)
    assert not new.exists()  # no empty version left behind
    assert FakeSplat.seen == {}  # nothing was computed


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"frame_range": (2, N)}, "frames 1-4; this shot is now set to frames 2-4"),
        ({"proxy_long_edge": 48}, "the full plate; this shot is now set to a 48 px proxy"),
        ({"apply_display_transform": False}, "without the display transform"),
        ({"colorspace": "lin_rec709"}, "colourspace acescg.*colourspace lin_rec709"),
        ({"pixel_aspect": 2.0}, "pixel aspect 1;.*pixel aspect 2"),
        ({"resolution": (W, H + 2)}, "made from another plate"),
    ],
    ids=["frames", "proxy", "transform", "colourspace", "aspect", "size"],
)
def test_other_settings_are_refused(
    plate: Path, root: Path, over: dict[str, Any], match: str
) -> None:
    first_run(plate, root / "v001")
    _refused(plate, root, match, **over)


def test_another_exposure_is_fine(plate: Path, root: Path) -> None:
    from live_action_aov.core.pass_base import DisplayTransformParams

    def t(ev: float) -> DisplayTransformParams:
        return DisplayTransformParams(input_colorspace="acescg", manual_exposure_ev=ev)

    first_run(plate, root / "v001", transform=t(1.0))
    assert add_run(plate, root / "v002", root / "v001", transform=t(2.0)).status == "done"
    for a, b in zip(_splat(root / "v002", 1), _linear(plate, root), strict=True):
        np.testing.assert_array_equal(a, b)  # exposure does not reach the background


def test_a_changed_or_missing_plate_is_refused(plate: Path, root: Path) -> None:
    first_run(plate, root / "v001")
    _touch_plate(plate)
    _refused(plate, root, "plate files have changed")
    sorted(plate.glob("*.exr"))[-1].unlink()
    _refused(plate, root, "are missing")


@pytest.mark.parametrize(
    ("params", "passes", "match"),
    [
        ({}, ("t_matte",), "needs the camera, and v001 has none"),
        ({"t_camera": {"mapper": "nodal"}}, ("t_camera",), "only turns on the spot"),
        ({"t_camera": {"verdict": "FAILED"}}, ("t_camera",), "failed its check"),
    ],
    ids=["none", "nodal", "failed"],
)
def test_a_camera_that_cannot_do_it_is_refused(
    plate: Path, root: Path, params: Any, passes: tuple[str, ...], match: str
) -> None:
    first_run(plate, root / "v001", passes, params)
    _refused(plate, root, match)


def test_files_gone_from_the_earlier_run_are_refused(plate: Path, root: Path) -> None:
    first_run(plate, root / "v001")
    mask = root / "v001" / "passes" / "sh_v001.utility.0003.exr"
    mask.rename(mask.with_suffix(".bak"))
    _refused(plate, root, "masks of frame 3 are missing")
    mask.with_suffix(".bak").rename(mask)
    next((root / "v001" / "camera").glob("*.json")).unlink()
    _refused(plate, root, "camera file of v001 is missing")


def test_reports_that_do_not_help_are_refused(plate: Path, root: Path) -> None:
    first_run(plate, root / "v001")
    good = report_file(root / "v001").read_text(encoding="utf-8")  # type: ignore[union-attr]

    def again(change: Any, match: str) -> None:
        report_file(root / "v001").write_text(good, encoding="utf-8")  # type: ignore[union-attr]
        _edit_report(root / "v001", change)
        _refused(plate, root, match)

    again(lambda d: d.update(status="failed"), "did not finish")
    again(lambda d: d.update(adds_to="v001"), "report is damaged")
    again(lambda d: d.update(adds_to="v000"), "v001 adds to v000, and v000 is not next to it")
    report_file(root / "v001").write_text("{", encoding="utf-8")  # type: ignore[union-attr]
    _refused(plate, root, "cannot be read")
    report_file(root / "v001").unlink()  # type: ignore[union-attr]
    _refused(plate, root, "has no run report")
    _refused(plate, root, "There is no v007", to="v007")


def test_what_cannot_be_added_yet(plate: Path, root: Path, tmp_path: Path) -> None:
    first_run(plate, root / "v001")

    def run(version: Path, *passes: PassConfig) -> None:
        shot = make_shot(plate, version, add_to=root / "v001", colorspace="auto")
        live_action_aov.run(Job(shot=shot, passes=list(passes)))

    with pytest.raises(EarlierRunError, match="t_camera cannot be added"):
        run(root / "v002", PassConfig(name="t_camera"), PassConfig(name="splat_gsplat"))
    with pytest.raises(EarlierRunError, match="mask_labels"):
        run(root / "v002", PassConfig(name="splat_gsplat", params={"mask_labels": ["bag"]}))
    with pytest.raises(EarlierRunError, match="next to v001"):
        run(tmp_path / "other" / "v001", PassConfig(name="splat_gsplat"))
    with pytest.raises(EarlierRunError, match="next to v001"):
        run(root / "v001", PassConfig(name="splat_gsplat"))


def test_a_pass_that_is_not_installed_leaves_no_version(
    plate: Path, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_run(plate, root / "v001")
    why = classmethod(lambda cls, params=None: "no gsplat")
    monkeypatch.setattr(FakeSplat, "missing_setup", why)
    _refused(plate, root, "no gsplat")


# --- runs of 0.13.0: the facts come from their other files ---------------

LAYOUTS = [
    {},
    {"delivery_layout": "per_pass"},
    {"delivery_compression": "dwab:45", "delivery_dtype": "float16"},
    {"proxy_long_edge": 48},
    {"naming": "{shot}_{pass}_{version}.{frame}.{ext}"},
    {"tracker_proxy": True},
    {"pixel_aspect": 2.0},
]


@pytest.mark.parametrize("over", LAYOUTS, ids=[next(iter(o), "default") for o in LAYOUTS])
@pytest.mark.parametrize("crypto", [True, False], ids=["crypto", "masks"])
def test_older_run_gives_the_same(
    plate: Path, root: Path, over: dict[str, Any], crypto: bool
) -> None:
    first_run(plate, root / "v001", params={"t_matte": {"crypto": crypto}}, **over)
    add_run(plate, root / "v002", root / "v001", **over)
    new = open_run(root / "v001").report
    make_older(root / "v001")
    old = open_run(root / "v001").report
    assert old.input is not None and new.input is not None and old.files and new.files
    assert old.input.colorspace_used == new.input.colorspace_used
    assert old.input.display_transform is new.input.display_transform is True
    assert old.input.pixel_aspect == new.input.pixel_aspect
    key = [(p.label, p.pattern, sorted(p.channels)) for p in new.files.passes]
    assert [(p.label, p.pattern, sorted(p.channels)) for p in old.files.passes] == sorted(key)
    for name in ("cryptomatte", "camera", "camera_nuke", "points", "points_colours"):
        assert getattr(old.files, name) == getattr(new.files, name), name
    add_run(plate, root / "v003", root / "v001", **over)
    for f in range(1, N + 1):
        for a, b in zip(_splat(root / "v002", f), _splat(root / "v003", f), strict=True):
            np.testing.assert_array_equal(a, b)


def test_older_long_run_made_in_windows(plate: Path, root: Path) -> None:
    """Its log reads differently from a run made in one go."""
    passes = ("t_matte", "t_camera", "t_windowed")
    first_run(plate, root / "v001", passes, window_frames=2, window_overlap=1)
    log = next((root / "v001" / "logs").glob("*.log")).read_text(encoding="utf-8")
    assert "windows of" in log and "Pass 1/" not in log
    make_older(root / "v001")
    assert add_run(plate, root / "v002", root / "v001").status == "done"


def test_older_run_in_a_moved_folder(plate: Path, root: Path, tmp_path: Path) -> None:
    first_run(plate, root / "v001")
    make_older(root / "v001")
    moved = tmp_path / "elsewhere" / "sh"
    root_parent = root.rename(tmp_path / "gone")
    shutil.copytree(root_parent, moved)
    assert add_run(plate, moved / "v002", moved / "v001").status == "done"


def test_older_runs_that_lack_a_fact(plate: Path, root: Path, tmp_path: Path) -> None:
    """Each refusal names what is missing."""
    first_run(plate, root / "v001")
    make_older(root / "v001")
    _edit_report(root / "v001", lambda d: d["shot"].update(colorspace="auto"))
    _refused(plate, root, "colourspace on auto")
    _edit_report(root / "v001", lambda d: d["shot"].update(colorspace="acescg"))

    other = tmp_path / "plate_copy"
    shutil.copytree(plate, other)
    _refused(other, root, "made from the plate in .*plate, and this shot reads")

    cam = next((root / "v001" / "camera").glob("*.json"))
    whole = cam.read_text(encoding="utf-8")
    data = json.loads(whole)
    data["shot"].pop("pixel_aspect")
    cam.write_text(json.dumps(data), encoding="utf-8")
    _refused(plate, root, "does not say the pixel aspect")
    cam.write_text(whole, encoding="utf-8")

    log = next((root / "v001" / "logs").glob("*.log"))
    log.rename(log.with_suffix(".bak"))
    _refused(plate, root, "log of v001 is missing.*display transform")
    log.with_suffix(".bak").rename(log)

    _touch_plate(plate)
    _refused(plate, root, "files newer than v001")


def test_older_run_with_masks_gone(plate: Path, root: Path) -> None:
    """The last file missing must not read as "no objects"."""
    first_run(plate, root / "v001")
    make_older(root / "v001")
    (root / "v001" / "passes" / "sh_v001.utility.0004.exr").rename(root / "kept.exr")
    _refused(plate, root, "not complete")


def test_older_run_on_auto_colourspace(plate: Path, root: Path) -> None:
    """Fine when the display transform was off (the colourspace was not used),
    refused when it was on or when no log says."""
    off: dict[str, Any] = {"apply_display_transform": False, "colorspace": "auto"}
    first_run(plate, root / "v001", ("t_matte", "t_camera", "splat_gsplat"), **off)
    make_older(root / "v001")
    assert add_run(plate, root / "v002", root / "v001", **off).status == "done"
    for f in range(1, N + 1):
        for a, b in zip(_splat(root / "v001", f), _splat(root / "v002", f), strict=True):
            np.testing.assert_array_equal(a, b)
    log = next((root / "v001" / "logs").glob("*.log"))
    log.rename(log.with_suffix(".bak"))
    _refused(plate, root, "cannot be told whether the display transform was on", **off)

    first_run(plate, root / "v003", colorspace="auto")
    make_older(root / "v003")
    _refused(plate, root, "colourspace on auto", to="v003")


def test_older_run_without_the_transform(plate: Path, root: Path) -> None:
    first_run(plate, root / "v001", apply_display_transform=False)
    make_older(root / "v001")
    _refused(plate, root, "without the display transform; this shot is now set to with")
    shot = add_run(plate, root / "v002", root / "v001", apply_display_transform=False)
    assert shot.status == "done"


# --- every run's report -------------------------------------------------


def test_report_says_how_the_plate_was_read(plate: Path, root: Path) -> None:
    first_run(plate, root / "v001")
    path = report_file(root / "v001")
    assert path is not None
    rep = load_report(path)
    assert rep.input is not None and rep.files is not None
    assert rep.input.display_transform is True
    assert rep.input.colorspace_used == "acescg"
    assert rep.input.exposure_ev is not None
    assert rep.input.pixel_aspect == 1.0
    files = rep.input.plate_files
    assert files is not None
    assert (files.first, files.last, files.count) == (
        "test_plate.0001.exr",
        "test_plate.0004.exr",
        N,
    )
    assert files.total_bytes > 0 and files.newest
    assert rep.files.camera == "camera/sh_v001.camera.json"
    assert rep.adds_to == ""
    # Nothing absolute in the two new blocks.
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert ":/" not in json.dumps([raw["input"], raw["files"]]).replace("\\\\", "/")
