"""Add shot / drag and drop: file browser, folder chooser, PNG and movie plates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QDialog, QPushButton

from live_action_aov.gui import import_chooser, main_window
from live_action_aov.gui.import_chooser import ImportChooserDialog, PlateFileDialog
from live_action_aov.gui.session_io import shot_from_dict, shot_to_dict
from live_action_aov.gui.shot_list import ShotListPanel
from live_action_aov.gui.shot_state import ShotRegistry, ShotState
from live_action_aov.io.media_scan import scan_folder
from live_action_aov.io.oiio_io import HAS_OIIO, write_exr

pytestmark = pytest.mark.skipif(not HAS_OIIO, reason="needs OpenImageIO")


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def _png(path: Path, value: int = 128) -> None:
    import OpenImageIO as oiio

    px = np.full((16, 24, 3), value, np.uint8)
    out = oiio.ImageOutput.create(str(path))
    out.open(str(path), oiio.ImageSpec(24, 16, 3, oiio.UINT8))
    out.write_image(px)
    out.close()


def _movie(path: Path, n: int = 4) -> None:
    cv2 = pytest.importorskip("cv2")
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (32, 24))
    if not vw.isOpened():
        pytest.skip("this OpenCV cannot write a test movie")
    for i in range(n):
        vw.write(np.full((24, 32, 3), 60 + 20 * i, np.uint8))
    vw.release()


def test_png_folder_imports_directly(qapp: QApplication, tmp_path: Path) -> None:
    plate = tmp_path / "sh010"
    plate.mkdir()
    for f in (1001, 1002, 1003):
        _png(plate / f"sh010.{f}.png")
    reg = ShotRegistry()
    (shot,) = ShotListPanel(reg).import_path(plate)
    assert reg.shots() == [shot]
    assert shot.name == "sh010" and shot.sequence_pattern == "sh010.####.png"
    assert shot.frame_range == (1001, 1003) and shot.resolution == (24, 16)
    assert shot.detected is not None and shot.detected.detected == "srgb_display"
    assert not shot.detected.confident  # shown in the Colour tab as a guess


def test_picking_a_frame_file_imports_its_sequence(qapp: QApplication, tmp_path: Path) -> None:
    for f in (1, 2):
        _png(tmp_path / f"a.{f:04d}.png")
        _png(tmp_path / f"b.{f:04d}.png")
    reg = ShotRegistry()
    (shot,) = ShotListPanel(reg).import_path(tmp_path / "b.0002.png")
    assert shot.sequence_pattern == "b.####.png"


def test_chooser_defaults_and_choice(qapp: QApplication, tmp_path: Path) -> None:
    plate = tmp_path / "sh020"
    plate.mkdir()
    for f in (1001, 1002):
        write_exr(plate / f"sh020.{f}.exr", np.full((4, 4, 3), 0.2, np.float32), list("RGB"))
    (tmp_path / "sh020.mov").write_bytes(b"")
    (tmp_path / "sh030.mov").write_bytes(b"")
    scan = scan_folder(tmp_path, probe=False)
    dlg = ImportChooserDialog(scan)
    names = [i.display_name for i in dlg.chosen()]
    assert names == ["sh020/sh020.####.exr", "sh030.mov"]  # the preview starts unticked
    dlg.set_checked(0, False)
    assert [i.display_name for i in dlg.chosen()] == ["sh030.mov"]


def test_two_sequences_go_through_the_chooser(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for f in (1, 2):
        _png(tmp_path / f"bg.{f:04d}.png")
        _png(tmp_path / f"fg.{f:04d}.png")
    shown: list[int] = []

    def fake_exec(self: QDialog) -> int:
        shown.append(1)
        return int(QDialog.DialogCode.Accepted)

    monkeypatch.setattr(import_chooser.ImportChooserDialog, "exec", fake_exec)
    reg = ShotRegistry()
    shots = ShotListPanel(reg).import_path(tmp_path)
    assert shown == [1]
    assert sorted(s.name for s in shots) == ["bg", "fg"]
    roots = {s.resolve_output_dir() for s in shots}
    assert len(roots) == 2  # one output folder each


def test_movie_becomes_a_shot_with_frames_in_its_folder(qapp: QApplication, tmp_path: Path) -> None:
    movie = tmp_path / "clip.avi"
    _movie(movie)
    reg = ShotRegistry()
    (shot,) = ShotListPanel(reg).import_path(movie)
    assert shot.name == "clip" and shot.source_movie == movie
    assert shot.folder == tmp_path / "clip_utility" / "source"
    assert shot.resolve_output_dir() == tmp_path / "clip_utility"
    assert shot.sequence_pattern == "clip.####.png" and shot.frame_range == (1001, 1004)
    assert (shot.folder / "clip.1004.png").is_file()
    assert shot.detected is not None and not shot.detected.confident
    assert "movie" in shot.detected.reason
    # Saved and re-opened sessions keep the link to the movie.
    assert shot_from_dict(shot_to_dict(shot)).source_movie == movie


def test_add_shot_browser_shows_files_and_takes_a_folder(
    qapp: QApplication, tmp_path: Path
) -> None:
    dlg = PlateFileDialog(None, str(tmp_path))
    assert dlg.testOption(dlg.Option.DontUseNativeDialog)
    assert dlg.fileMode() == dlg.FileMode.ExistingFile
    assert any("*.mov" in f and "*.exr" in f for f in dlg.nameFilters())
    btn = next(b for b in dlg.findChildren(QPushButton) if b.text() == "Use this folder")
    btn.click()
    assert dlg.result() == int(QDialog.DialogCode.Accepted)
    assert dlg.chosen_path() == tmp_path


def test_movie_with_old_frames_uses_new_ones_and_tells_once(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from live_action_aov.gui import shot_list
    from live_action_aov.io import movie_libav
    from live_action_aov.io.movie_ingest import convert_movie

    try:
        movie_libav._api()
    except movie_libav.LibavUnavailableError as e:
        pytest.skip(str(e))
    said: list[str] = []
    monkeypatch.setattr(shot_list.QMessageBox, "information", lambda *a: said.append(a[2]))
    movie = tmp_path / "log.mp4"
    luma = np.tile(np.linspace(0, 1023, 64).astype("<u2"), (32, 1)).tobytes()
    chroma = np.full((32, 64), 512, "<u2").tobytes()  # Cb and Cr, 4:2:2
    head = b"YUV4MPEG2 W64 H32 F24:1 Ip A1:1 C422p10 XCOLORRANGE=FULL\n"
    movie.write_bytes(head + (b"FRAME\n" + luma + chroma) * 2)
    source = tmp_path / "log_utility" / "source"
    convert_movie(movie, source, legacy=True)  # what the first build left there

    reg = ShotRegistry()
    (shot,) = ShotListPanel(reg).import_path(movie)
    assert shot.folder == source.with_name("source_v002") and shot.frame_range == (1001, 1002)
    assert len(said) == 1 and str(source) in said[0]
    (again,) = ShotListPanel(ShotRegistry()).import_path(movie)
    assert again.folder == shot.folder and len(said) == 1
    # A session saved with the old frames says so when it is opened.
    from live_action_aov.gui.session_io import load_session, save_session

    save_session(tmp_path / "new.json", [shot])
    assert load_session(tmp_path / "new.json")[1] == []
    shot.folder = source
    save_session(tmp_path / "old.json", [shot])
    shots, warnings = load_session(tmp_path / "old.json")
    assert len(shots) == 1 and len(warnings) == 1 and "import the movie again" in warnings[0]


def test_the_folder_shown_for_a_movie_is_the_one_it_writes_to(
    window: main_window.MainWindow, tmp_path: Path
) -> None:
    """Not the frames' own folder ("source"), which is inside it."""
    movie = tmp_path / "car_lake.mov"
    frames = tmp_path / "car_lake_utility" / "source"
    for shot in (
        ShotState("a", frames, "c.####.png", (1001, 1010), (64, 36), source_movie=movie),
        ShotState("b", tmp_path / "plate_b", "p.####.exr", (1001, 1010), (64, 36)),
    ):
        window._registry.add(shot)
        window._registry.set_current(shot)
        root = shot.resolve_output_dir()
        assert root is not None
        assert window._inspector._external_name_edit.placeholderText() == root.name
