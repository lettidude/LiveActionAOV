"""run-shot flags: --flow-fb-error reaches the flow pass only."""

from __future__ import annotations

from live_action_aov.cli.app import _pass_config


def test_flow_fb_error_flag() -> None:
    assert _pass_config("flow", {}, True).params == {"fb_residual": True}
    assert _pass_config("flow_megaflow", {}, True).params == {"fb_residual": True}
    assert _pass_config("flow", {}, False).params == {}
    assert _pass_config("moge3", {"emit_depth": True}, True).params == {"emit_depth": True}
    assert _pass_config("sam3_matte", {}, True).params == {}


def test_flow_fb_error_with_confidence_mode() -> None:
    both = _pass_config("flow", {}, True, "relative").params
    assert both == {"fb_mode": "relative", "fb_residual": True}
    assert _pass_config("flow", {}, False, "relative").params == {"fb_mode": "relative"}
    assert _pass_config("sam3_matte", {}, True, "relative").params == {}
