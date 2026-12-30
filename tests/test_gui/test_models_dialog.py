"""Models window + the "Show non-commercial models" setting (offscreen, no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLabel

from live_action_aov.core.downloads import DownloadError
from live_action_aov.core.registry import get_registry
from live_action_aov.gui import models_dialog as md
from live_action_aov.gui.pass_catalog import PASS_CATALOG
from live_action_aov.models import manager as mm


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def _ids_in_table(dlg: md.ModelsDialog) -> list[str]:
    from PySide6.QtCore import Qt

    return [
        str(dlg._table.item(r, 0).data(Qt.ItemDataRole.UserRole))
        for r in range(dlg._table.rowCount())
    ]


def test_noncommercial_hidden_by_default(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(md, "show_noncommercial", lambda: False)
    dlg = md.ModelsDialog(dirs=mm.CacheDirs.from_root(tmp_path))
    ids = _ids_in_table(dlg)
    assert "sam3" in ids and "rvm_mobilenetv3" in ids  # GPL is shown (outputs OK)
    assert "normalcrafter" in ids  # paid work is fine on conditions
    assert not {"dsine", "depthcrafter", "svd_xt", "depthpro"} & set(ids)
    dlg._select_default()
    assert set(dlg.selected_ids()) == {m.id for m in mm.load_manifest().default_set()}


def test_noncommercial_shown_when_setting_on(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(md, "show_noncommercial", lambda: True)
    dlg = md.ModelsDialog(dirs=mm.CacheDirs.from_root(tmp_path))
    assert "dsine" in _ids_in_table(dlg)


def test_licence_dialog_needs_the_tick(qapp: QApplication) -> None:
    from PySide6.QtWidgets import QDialogButtonBox

    m = mm.load_manifest()
    dlg = md.LicenceDialog([m.get("dsine"), m.get("sam3")], "t")
    ok = dlg.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok)
    assert not ok.isEnabled()
    assert dlg.accepted_ids() == []
    assert dlg._tick is not None
    dlg._tick.setChecked(True)
    assert ok.isEnabled()
    assert dlg.accepted_ids() == ["all"]
    # Commercial-only: no tick needed.
    plain = md.LicenceDialog([m.get("sam3")], "t")
    assert plain._tick is None


def test_inspector_hides_noncommercial_passes(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from live_action_aov.gui.inspector import InspectorPanel
    from live_action_aov.gui.shot_state import ShotRegistry

    monkeypatch.setattr(md, "show_noncommercial", lambda: False)
    panel = InspectorPanel(ShotRegistry())
    assert panel._model_rows["dsine"].isHidden()
    assert panel._model_rows["moge3_normals"].isHidden()
    assert panel._model_rows["moge3_depth"].isHidden()
    assert not panel._model_rows["marigold_v2_normals"].isHidden()
    assert not panel._model_rows["da3_metric"].isHidden()
    monkeypatch.setattr(md, "show_noncommercial", lambda: True)
    panel.apply_noncommercial_visibility()
    assert not panel._model_rows["dsine"].isHidden()


def test_normalcrafter_says_it_wants_a_big_card(qapp: QApplication, tmp_path: Path) -> None:
    """The same words in the Passes tab, the Models window and before a download."""
    entry = next(e for e in PASS_CATALOG["Normals"] if e.key == "normalcrafter")
    spec = mm.load_manifest().get("normalcrafter")
    assert "big card" in entry.note and entry.note == spec.note
    dlg = md.ModelsDialog(dirs=mm.CacheDirs.from_root(tmp_path))
    assert any(spec.note in label.text() for label in dlg.findChildren(QLabel))
    assert any(spec.note in line for line in mm.licence_lines(spec))


def test_verify_says_what_is_missing(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing downloaded it used to say "all files match"."""
    # Marigold V2 lives outside the cache: not the one of this machine.
    albedo = get_registry().get_pass("marigold_v2_albedo")
    monkeypatch.setitem(albedo.DEFAULT_PARAMS, "repo_dir", str(tmp_path / "nowhere"))
    dlg = md.ModelsDialog(dirs=mm.CacheDirs(tmp_path / "hf", tmp_path / "torch"))
    dlg._run = lambda fn, after: after(fn(dlg._say))  # type: ignore[method-assign]
    dlg.set_selected([])
    dlg._on_verify()
    last = dlg._log.toPlainText().splitlines()[-1]
    assert last.startswith("Verify: 0 here and OK")
    assert "missing (" in last and "match" not in last


def test_verify_counts_each_state() -> None:
    specs = mm.load_manifest().models[:5]
    states = ("verified", "missing", "broken", "partial", "external")
    line = mm.verify_summary(mm.ModelStatus(s, st) for s, st in zip(specs, states, strict=True))
    ids = [s.id for s in specs]
    assert line == (
        f"Verify: 1 here and OK, 1 incomplete ({ids[3]}), 1 missing ({ids[1]}), "
        f"1 damaged ({ids[2]}), 1 not checked from here ({ids[4]})."
    )


def test_a_failed_download_shows_one_plain_sentence() -> None:
    got: list[str] = []

    def fail(say: object) -> None:
        raise DownloadError("network", "No connection.")

    worker = md._Worker(fail)
    worker.done.connect(lambda result, err: got.append(err))
    worker.run()
    assert got == ["No connection."]
