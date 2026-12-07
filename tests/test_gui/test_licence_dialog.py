"""Help > Licence dialog (offscreen): shows the status, never blocks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from live_action_aov import licence
from live_action_aov.gui import licence_dialog


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


@pytest.fixture
def lic_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(licence, "licence_dir", lambda: tmp_path)
    monkeypatch.setattr(licence_dialog, "licence_dir", lambda: tmp_path)
    return tmp_path


def _texts(dlg: licence_dialog.LicenceDialog) -> str:
    return "\n".join(w.text() for w in dlg.findChildren(QLabel))


def test_dialog_free_use(qapp: QApplication, lic_dir: Path) -> None:
    dlg = licence_dialog.LicenceDialog()
    text = _texts(dlg)
    assert licence.FREE_USE_TEXT in text
    assert "No licence.lic found" in text
    assert any(b.text() == "Open licence folder" for b in dlg.findChildren(QPushButton))


def test_dialog_commercial(qapp: QApplication, lic_dir: Path) -> None:
    (lic_dir / "licence.lic").write_text(
        json.dumps({"kind": "commercial", "holder": "Example <Studio>", "signature": "x"}),
        encoding="utf-8",
    )
    text = _texts(licence_dialog.LicenceDialog())
    assert "Example <Studio>" in text
    assert "Whole company / studio" in text
    assert "Never (perpetual)" in text


def test_open_folder_creates_it(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "cfg"
    opened: list[str] = []
    monkeypatch.setattr(licence, "licence_dir", lambda: target)
    monkeypatch.setattr(licence_dialog, "licence_dir", lambda: target)
    monkeypatch.setattr(
        licence_dialog.QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile())
    )
    licence_dialog.LicenceDialog()._open_folder()
    assert target.is_dir()
    assert Path(opened[0]) == target
