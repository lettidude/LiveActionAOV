"""Before Run: passes that are not installed, and running without them."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from live_action_aov.core.job import PassConfig
from live_action_aov.gui import preflight
from live_action_aov.gui.inspector import InspectorPanel
from live_action_aov.gui.pass_catalog import pass_label
from live_action_aov.gui.shot_state import ShotRegistry
from live_action_aov.gui.submit_worker import passes_without
from live_action_aov.models import readiness
from live_action_aov.models.readiness import Readiness


def _not_here(name: str, params: object = None, dirs: object = None) -> Readiness:
    if name.startswith("marigold"):
        return Readiness("missing", "its environment is not here")
    if name == "flow_megaflow":
        return Readiness("download", "downloaded on the first run")
    return Readiness()


def test_check_setup_groups_shots_per_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preflight, "pass_readiness", _not_here)
    a = [PassConfig(name="marigold_v2_albedo"), PassConfig(name="flow")]
    b = [PassConfig(name="marigold_v2_albedo"), PassConfig(name="flow_megaflow")]
    issues = preflight.check_setup([("sh010", a), ("sh020", b)])
    assert [(i.plugin, i.shots) for i in issues] == [
        ("marigold_v2_albedo", ["sh010", "sh020"]),
        ("flow_megaflow", ["sh020"]),
    ]
    assert "Marigold V2 albedo" in issues[0].line()


def test_running_without_a_pass_drops_what_needs_it() -> None:
    names = ["sam3_matte", "vitmatte_refiner", "cryptomatte", "flow", "marigold_v2_albedo"]
    configs = [PassConfig(name=n) for n in names]
    assert passes_without(configs, frozenset()) == configs
    left = passes_without(configs, frozenset({"marigold_v2_albedo"}))
    assert [p.name for p in left] == names[:-1]
    left = passes_without(configs, frozenset({"sam3_matte"}))
    assert [p.name for p in left] == ["flow", "marigold_v2_albedo"]


def test_passes_tab_marks_what_is_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(readiness, "pass_readiness", _not_here)
    panel = InspectorPanel(ShotRegistry())
    marks = {k: m.text() for k, m in panel._setup_markers.items() if m.text()}
    assert marks == {
        "marigold_v2_albedo": "not installed",
        "marigold_v2_depth_seethrough": "not installed",
        "marigold_v2_normals": "not installed",
        "flow_megaflow": "not downloaded",
    }


def test_labels_are_the_artists_words() -> None:
    assert pass_label("ltx_alpha_refiner") == "LTX Alpha mattes"
    assert pass_label("camera_pycolmap") == "Camera + point cloud"
    assert pass_label("something_else") == "something_else"
