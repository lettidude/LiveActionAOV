"""Preview output: every layer shows its own channel on every frame, under the
name an artist expects, and only mattes are drawn red over the plate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from live_action_aov.gui.output_preview import Layer, layer_to_display, read_layer, scan_run
from live_action_aov.io.oiio_io import HAS_OIIO, write_exr

needs_oiio = pytest.mark.skipif(not HAS_OIIO, reason="OpenImageIO not installed")

H, W = 12, 16
#: What each channel holds, the same on every frame it is written on.
LEVEL = {"mask.building": 0.2, "mask.person": 0.4, "mask.sky": 0.6, "mask.tree": 0.8}
MATTE = {"matte.r": 0.1, "matte.g": 0.3, "matte.b": 0.5, "matte.a": 0.7}


def _write(path: Path, channels: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    px = np.stack([np.full((H, W), v, np.float32) for v in channels.values()], axis=-1)
    write_exr(path, px, list(channels))


def _changing_run(tmp_path: Path) -> Path:
    """The building leaves after 1001, the tree only comes in at 1003, and the
    matte loses its first slot at 1002."""
    run = tmp_path / "v001"
    names = {
        1001: ["mask.building", "mask.person", "mask.sky", *MATTE],
        1002: ["mask.person", "mask.sky", "matte.g", "matte.b", "matte.a"],
        1003: ["mask.person", "mask.sky", "mask.tree", *MATTE],
    }
    for f, chans in names.items():
        _write(
            run / "passes" / "matte" / f"s_v001.matte.{f}.exr",
            {c: {**LEVEL, **MATTE}[c] for c in chans},
        )
    return run


@needs_oiio
def test_a_mask_keeps_its_name_when_the_channel_list_changes(tmp_path: Path) -> None:
    layers = {layer.name: layer for layer in scan_run(_changing_run(tmp_path))}
    there = {
        "mask.building": (1001,),
        "mask.person": (1001, 1002, 1003),
        "mask.sky": (1001, 1002, 1003),
        "mask.tree": (1003,),  # not in the first file, and still listed
    }
    assert set(there) <= set(layers)
    for name, frames in there.items():
        for f in (1001, 1002, 1003):
            px = read_layer(layers[name], f)
            want = LEVEL[name] if f in frames else 0.0
            assert px.shape == (H, W, 1)
            np.testing.assert_allclose(px, want, atol=1e-3, err_msg=f"{name} on {f}")


@needs_oiio
def test_the_matte_slots_do_not_shift_either(tmp_path: Path) -> None:
    matte = next(layer for layer in scan_run(_changing_run(tmp_path)) if layer.name == "matte")
    for f, first in ((1001, 0.1), (1002, 0.0), (1003, 0.1)):
        px = read_layer(matte, f)
        np.testing.assert_allclose(px[0, 0], [first, 0.3, 0.5, 0.7], atol=1e-3)


@needs_oiio
def test_a_missing_layer_is_black_at_the_plate_size_of_a_cropped_run(tmp_path: Path) -> None:
    run = tmp_path / "v001" / "passes"
    run.mkdir(parents=True)
    ones = np.ones((4, 5, 1), np.float32)
    box = {"origin": (3, 2), "full_size": (W, H)}
    write_exr(run / "s.utility.1.exr", ones, ["mask.person"], **box)
    write_exr(run / "s.utility.2.exr", ones, ["mask.sky"], **box)
    person = next(x for x in scan_run(tmp_path / "v001") if x.name == "mask.person")
    assert read_layer(person, 1).sum() == 20
    gone = read_layer(person, 2)
    assert gone.shape == (H, W, 1) and not gone.any()


@needs_oiio
def test_the_run_report_saves_opening_every_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from live_action_aov.gui import output_preview

    run = _changing_run(tmp_path)
    slow = [(x.name, x.channels) for x in scan_run(run)]
    entry = {"pattern": "passes/matte/s_v001.matte.####.exr", "channels": [*LEVEL, *MATTE]}
    (run / "logs").mkdir()
    (run / "logs" / "s_v001.run_report.json").write_text(json.dumps({"files": {"passes": [entry]}}))
    monkeypatch.setattr(output_preview, "_channel_names", lambda p: pytest.fail(f"opened {p}"))
    assert [(x.name, x.channels) for x in scan_run(run)] == slow


def _full_run(tmp_path: Path) -> Path:
    run = tmp_path / "v001"
    groups: dict[str, dict[str, float]] = {
        "ao": {"ao.a": 0.8},
        "depth": {"Z": 7.0, "Z_raw": 7.0, "depth.confidence": 1.0, "da3.Z": 8.0, "moge.Z": 8.0},
        "flow": {
            **{f"{n}.{a}": 1.0 for n in ("back", "motion") for a in "xy"},
            **{f"{n}.{a}": 1.0 for n in ("backward", "forward") for a in "uv"},
            "flow.confidence": 0.9,
            "flow.occlusion": 0.1,
        },
        "matte": {"foreground.a": 0.9, "mask.person": 0.4, **MATTE},
        "normals": {"N.x": 0.0, "N.y": 0.0, "N.z": 1.0, "normals.confidence": 1.0},
        "position": {"P.x": 1.0, "P.y": 1.0, "P.z": 7.0},
    }
    for g, chans in groups.items():
        _write(run / "passes" / g / f"s_v001.{g}.1001.exr", chans)
    return run


@needs_oiio
def test_plain_names_with_doubles_and_confidence_last(tmp_path: Path) -> None:
    layers = scan_run(_full_run(tmp_path))
    names = [layer.name for layer in layers]
    main = ["depth", "normals", "position", "motion", "motion back"]
    main += ["matte", "foreground", "mask.person", "ao"]
    last = ["DA3 depth", "MoGe depth", "depth raw", "depth confidence", "normals confidence"]
    last += ["motion confidence", "motion occlusion", "motion for Nuke", "motion back for Nuke"]
    assert names == main + last
    by_name = {layer.name: layer.channels for layer in layers}
    assert by_name["depth"] == ["Z"]
    assert by_name["depth confidence"] == ["depth.confidence"]
    assert by_name["DA3 depth"] == ["da3.Z"]
    assert by_name["MoGe depth"] == ["moge.Z"]  # runs made before 0.13.1
    assert by_name["motion for Nuke"] == ["forward.u", "forward.v"]


@needs_oiio
def test_only_mattes_go_red_over_the_plate(tmp_path: Path) -> None:
    red = set()
    for layer in scan_run(_full_run(tmp_path)):
        rgb, matte = layer_to_display(layer, read_layer(layer, 1001))
        if matte is not None:
            red.add(layer.name)
        if layer.name in ("ao", "depth confidence", "motion confidence"):
            # Grey, at its own value: 0.8 stays 0.8.
            want = {"ao": 0.8, "depth confidence": 1.0, "motion confidence": 0.9}[layer.name]
            np.testing.assert_allclose(rgb, want, atol=1e-3)
    assert red == {"foreground", "mask.person"}


def test_depth_between_0_and_1_is_depth_and_not_a_matte() -> None:
    ramp = np.linspace(0.2, 0.6, H * W, dtype=np.float32).reshape(H, W, 1)
    rgb, matte = layer_to_display(Layer("depth", None, ["Z"]), ramp)  # type: ignore[arg-type]
    assert matte is None
    assert rgb.min() == 0.0 and rgb.max() == 1.0
