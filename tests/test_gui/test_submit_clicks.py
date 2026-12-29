"""Interactive click-to-mask prompts → sam3_matte `prompt_instances` param.

The GUI viewport lets the user click an element to seed a mask; each seeded
object is a `ClickInstance` (points + optional box, in plate px, on a seed
frame). The worker serializes these into the `sam3_matte` pass's
`prompt_instances` param, which the pass replays through SAM 3's video tracker
(`add_inputs_to_inference_session(input_points=…, input_boxes=…)`) — the same
seed→propagate→Cryptomatte path the text-concept matte uses. Clicks and text
concepts may coexist.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from live_action_aov.gui.shot_state import ClickInstance, ShotState
from live_action_aov.gui.submit_worker import (
    _build_pass_configs,
    _serialize_click_instances,
)


def _shot(**kw: object) -> ShotState:
    base: dict[str, object] = dict(
        name="PF0071",
        folder=Path("."),
        sequence_pattern="PF0071.%04d.exr",
        frame_range=(1, 10),
        resolution=(1920, 1080),
    )
    base.update(kw)
    return ShotState(**base)  # type: ignore[arg-type]


# --- _serialize_click_instances --------------------------------------


def test_serialize_points_and_box() -> None:
    inst = ClickInstance(
        name="hero",
        seed_frame=1003,
        points=[(120.0, 240.0, 1), (300.5, 80.0, 0)],
        box=(10.0, 20.0, 200.0, 400.0),
    )
    out = _serialize_click_instances([inst], (1920, 1080))
    assert out == [
        {
            "name": "hero",
            "seed_frame": 1003,
            "points": [[120.0, 240.0, 1], [300.5, 80.0, 0]],
            "box": [10.0, 20.0, 200.0, 400.0],
            "ref_size": [1920, 1080],
        }
    ]


def test_serialize_points_only_box_is_none() -> None:
    inst = ClickInstance(name="rock", seed_frame=1, points=[(5.0, 6.0, 1)])
    out = _serialize_click_instances([inst], (1920, 1080))
    assert out[0]["box"] is None
    assert out[0]["points"] == [[5.0, 6.0, 1]]
    assert out[0]["ref_size"] == [1920, 1080]


def test_serialize_drops_empty_instances() -> None:
    # No points and no box → nothing to seed the tracker with → dropped.
    empty = ClickInstance(name="ghost", seed_frame=2, points=[], box=None)
    keep = ClickInstance(name="real", seed_frame=2, box=(0.0, 0.0, 1.0, 1.0))
    out = _serialize_click_instances([empty, keep], (3840, 2160))
    assert out == [
        {
            "name": "real",
            "seed_frame": 2,
            "points": [],
            "box": [0.0, 0.0, 1.0, 1.0],
            "ref_size": [3840, 2160],
        }
    ]


# --- _build_pass_configs ---------------------------------------------


def test_clicks_injected_onto_sam3_matte() -> None:
    state = _shot(
        enabled_models=["sam3_rvm"],
        click_instances=[ClickInstance(name="a", seed_frame=1, points=[(1.0, 2.0, 1)])],
    )
    configs = {c.name: c for c in _build_pass_configs(state)}
    assert "prompt_instances" in configs["sam3_matte"].params
    assert configs["sam3_matte"].params["prompt_instances"][0]["name"] == "a"
    # The refiner is untouched.
    assert configs["rvm_refiner"].params == {}


def test_clicks_and_concepts_coexist() -> None:
    state = _shot(
        enabled_models=["sam3_rvm"],
        sam3_concepts="person, car",
        click_instances=[ClickInstance(name="prop", seed_frame=1, box=(0.0, 0.0, 9.0, 9.0))],
    )
    params = next(c for c in _build_pass_configs(state) if c.name == "sam3_matte").params
    assert params["concepts"] == ["person", "car"]
    assert params["prompt_instances"][0]["name"] == "prop"


def test_no_clicks_no_concepts_leaves_defaults() -> None:
    state = _shot(enabled_models=["sam3_rvm"])
    sam3 = next(c for c in _build_pass_configs(state) if c.name == "sam3_matte")
    assert sam3.params == {"scenery_slots": False}


def test_small_objects_option_reaches_sam3() -> None:
    state = _shot(enabled_models=["sam3_matte_on"], small_objects="max")
    sam3 = next(c for c in _build_pass_configs(state) if c.name == "sam3_matte")
    assert sam3.params["small_objects"] == "max"


def test_crowd_mode_is_per_shot_opt_in_and_reaches_sam3() -> None:
    off = _shot(enabled_models=["sam3_matte_on"], small_objects="max")
    assert (
        "sam31_tiles"
        not in next(c for c in _build_pass_configs(off) if c.name == "sam3_matte").params
    )
    on = _shot(enabled_models=["sam3_matte_on"], small_objects="off", crowd_mode=True)
    params = next(c for c in _build_pass_configs(on) if c.name == "sam3_matte").params
    assert params["sam31_tiles"] == "on" and params["small_objects"] == "auto"


def test_clicks_without_concepts_disable_default_concepts() -> None:
    """Click objects + empty concepts field -> clicks ONLY: the built-in
    default concepts would duplicate a clicked object under another label
    (click 'ARM' + default 'person') and the two tracks then fight in the
    exclusion step (the 2026-08 edge-ring case)."""
    state = _shot(
        enabled_models=["sam3_matte_on"],
        click_instances=[ClickInstance(name="ARM", seed_frame=1, points=[(1.0, 2.0, 1)])],
    )
    params = next(c for c in _build_pass_configs(state) if c.name == "sam3_matte").params
    assert params["concepts"] == []
    assert params["prompt_instances"][0]["name"] == "ARM"


def test_per_object_engine_builds_dedicated_pass() -> None:
    """A click object pinned to ViTMatte gets its own only_labels pass while
    the run's main engine skips that label."""
    from live_action_aov.gui.submit_worker import _build_pass_configs

    state = _shot()
    state.enabled_models = ["sam3_birefnet"]
    state.refine_all_masks = True
    state.click_instances = [
        ClickInstance(name="hero", seed_frame=1, points=[(1.0, 2.0, 1)]),
        ClickInstance(name="car", seed_frame=1, points=[(3.0, 4.0, 1)], refiner="vitmatte"),
    ]
    cfgs = {c.name: c.params for c in _build_pass_configs(state)}
    assert "birefnet_refiner" in cfgs and "vitmatte_refiner" in cfgs
    assert cfgs["birefnet_refiner"].get("skip_labels") == ["car"]
    assert cfgs["vitmatte_refiner"].get("only_labels") == ["car"]
    assert cfgs["vitmatte_refiner"].get("pack_heroes") is False
    assert cfgs["vitmatte_refiner"].get("refine_all_masks") is True


def test_ltx_object_gets_the_ltx_pass_only_for_itself() -> None:
    """LTX Alpha crop is chosen per object: with another run engine only
    that object goes to ComfyUI, the rest stay on the run engine."""
    from live_action_aov.gui.submit_worker import _build_pass_configs

    state = _shot()
    state.enabled_models = ["sam3_matte_on"]
    state.default_engine = "vitmatte"
    state.click_instances = [
        ClickInstance(name="girl", seed_frame=1, points=[(1.0, 2.0, 1)], refiner="ltx"),
        ClickInstance(name="car", seed_frame=1, points=[(3.0, 4.0, 1)]),
    ]
    cfgs = {c.name: c.params for c in _build_pass_configs(state)}
    assert cfgs["ltx_alpha_refiner"]["only_labels"] == ["girl"]
    assert cfgs["ltx_alpha_refiner"]["mode"] == "per_object"
    assert str(cfgs["ltx_alpha_refiner"]["comfy_url"]).startswith("http")
    assert cfgs["vitmatte_refiner"].get("skip_labels") == ["girl"]


def test_ltx_crop_object_inside_a_whole_frame_run() -> None:
    """The default run engine is LTX on the whole frame; an object given
    "LTX Alpha crop" gets its own crop run inside the same pass."""
    from live_action_aov.gui.submit_worker import _build_pass_configs

    state = _shot()
    state.enabled_models = ["sam3_matte_on"]
    assert state.default_engine == "ltx_whole"
    state.click_instances = [
        ClickInstance(name="girl", seed_frame=1, points=[(1.0, 2.0, 1)], refiner="ltx"),
        ClickInstance(name="car", seed_frame=1, points=[(3.0, 4.0, 1)]),
    ]
    cfgs = [c for c in _build_pass_configs(state) if c.name == "ltx_alpha_refiner"]
    assert len(cfgs) == 1  # one LTX pass, not a second one for the crop
    assert cfgs[0].params["mode"] == "whole_frame"
    assert cfgs[0].params["crop_labels"] == ["girl"]
    assert "only_labels" not in cfgs[0].params


def test_outline_option_reaches_birefnet_only() -> None:
    from live_action_aov.gui.submit_worker import _build_pass_configs

    state = _shot()
    state.enabled_models = ["sam3_birefnet"]
    state.refiner_outline = True
    cfgs = {c.name: c.params for c in _build_pass_configs(state)}
    assert cfgs["birefnet_refiner"].get("outline") == "refiner"
    state.enabled_models = ["sam3_vitmatte"]
    cfgs = {c.name: c.params for c in _build_pass_configs(state)}
    assert "outline" not in (cfgs.get("vitmatte_refiner") or {})


# --- crop: clicks move into crop coordinates ---------------------------


def test_crop_shifts_clicks_and_clips_the_box() -> None:
    inst = ClickInstance(
        name="hero",
        seed_frame=1,
        points=[(150.0, 120.0, 1), (10.0, 10.0, 0)],  # second point outside the crop
        box=(50.0, 60.0, 500.0, 400.0),
    )
    out = _serialize_click_instances([inst], (1920, 1080), crop=(100, 100, 300, 200))
    assert out == [
        {
            "name": "hero",
            "seed_frame": 1,
            "points": [[50.0, 20.0, 1]],
            "box": [0.0, 0.0, 300.0, 200.0],
            "ref_size": [300, 200],
        }
    ]


def test_crop_drops_instances_left_outside() -> None:
    inst = ClickInstance(name="far", seed_frame=1, points=[(10.0, 10.0, 1)])
    assert _serialize_click_instances([inst], (1920, 1080), crop=(1000, 500, 100, 100)) == []


def test_work_range_and_crop_reach_the_core_shot() -> None:
    from live_action_aov.gui.submit_worker import _shot_state_to_core_shot

    state = _shot(
        work_range=(3, 7),
        crop=(10, 20, 300, 200),
        naming="{shot}_{pass}_{version}.{frame}.{ext}",
        folder=Path("."),
    )
    state.output_mode = "root"
    state.output_external_root = Path(".") / "_out"
    shot = _shot_state_to_core_shot(state)
    assert shot.frame_range == (3, 7)
    assert shot.crop == (10, 20, 300, 200)
    assert shot.naming == "{shot}_{pass}_{version}.{frame}.{ext}"
    assert _shot().effective_frame_range() == (1, 10)
    assert _shot(work_range=(0, 99)).effective_frame_range() == (1, 10)  # clipped to the plate
