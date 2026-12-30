"""Is a pass ready on this machine: its own environment, its model files."""

from __future__ import annotations

from pathlib import Path

import pytest

from live_action_aov.core.registry import get_registry
from live_action_aov.models import manager as mm
from live_action_aov.models.readiness import pass_readiness


@pytest.fixture(autouse=True)
def _online(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)


def _empty(tmp_path: Path) -> mm.CacheDirs:
    return mm.CacheDirs.from_root(tmp_path)


def _fake_marigold(root: Path) -> dict[str, str]:
    py = root / "env" / "python.exe"
    for f in (root / "scripts" / "infer.py", py):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.touch()
    return {"repo_dir": str(root), "env_python": str(py)}


def test_external_environment(tmp_path: Path) -> None:
    params = _fake_marigold(tmp_path)
    r = pass_readiness("marigold_v2_albedo", params)
    assert r.state == "missing" and "Qwen-Image-Edit-2509" in r.reason
    (tmp_path / "assets" / "checkpoints" / "Qwen-Image-Edit-2509").mkdir(parents=True)
    assert pass_readiness("marigold_v2_albedo", params).ready


def test_model_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dirs = _empty(tmp_path)
    r = pass_readiness("sam3_matte", dirs=dirs)
    assert r.state == "download" and "login" in r.reason
    # Weights picked by hand are not the ones the manifest knows.
    assert pass_readiness("birefnet_refiner", {"model_id": "x/y"}, dirs).ready
    assert pass_readiness("birefnet_refiner", dirs=dirs).state == "download"
    # No weights at all, and a plugin nobody knows: nothing to say.
    assert pass_readiness("screen_pull", dirs=dirs).ready
    assert pass_readiness("no_such_pass", dirs=dirs).ready
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    r = pass_readiness("sam3_matte", dirs=dirs)
    assert r.state == "missing" and "offline" in r.reason


def test_models_window_lists_a_missing_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = mm.load_manifest().get("marigold_v2")
    cls = get_registry().get_pass("marigold_v2_albedo")
    monkeypatch.setitem(cls.DEFAULT_PARAMS, "repo_dir", str(tmp_path / "nowhere"))
    st = mm.model_status(spec, _empty(tmp_path))
    assert st.state == "missing" and "nowhere" in st.detail
    # ComfyUI's models: only the server can tell.
    assert mm.model_status(mm.load_manifest().get("ltx_alpha"), _empty(tmp_path)).state == (
        "external"
    )


def test_a_small_card_is_not_called_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    from live_action_aov.passes.intrinsic import marigold_v2

    monkeypatch.setattr(marigold_v2, "_card_gb", lambda: (11.0, 12.0))
    r = pass_readiness("marigold_v2_normals")
    assert r.state == "missing" and r.mark == "card too small" and "12 GB" in r.reason
    monkeypatch.setattr(marigold_v2, "_card_gb", lambda: (30.0, 32.0))
    r = pass_readiness("marigold_v2_normals", {"repo_dir": "nowhere"})
    assert r.state == "missing" and r.mark == "not installed" and "43 GB" in r.reason
