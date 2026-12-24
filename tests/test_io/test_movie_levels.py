"""Movie levels: full-range movies keep their levels and bit depth, every other
movie comes out exactly as before, and frames made with wrong levels are
neither reused nor touched. All movies here are small files made in the test."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from live_action_aov.io import movie_ingest, movie_libav
from live_action_aov.io.movie_ingest import convert_movie, probe_movie
from live_action_aov.io.oiio_io import HAS_OIIO

pytest.importorskip("cv2")
pytestmark = pytest.mark.skipif(not HAS_OIIO, reason="needs OpenImageIO")


@pytest.fixture
def libav() -> None:
    try:
        movie_libav._api()
    except movie_libav.LibavUnavailableError as e:
        pytest.skip(str(e))


def _y4m(path: Path, planes: list[np.ndarray], colour: str, tag: str | None, n: int = 3) -> Path:
    """An uncompressed movie holding exactly these Y, Cb, Cr codes."""
    h, w = planes[0].shape
    head = f"YUV4MPEG2 W{w} H{h} F24:1 Ip A1:1 C{colour}"
    if tag:
        head += f" XCOLORRANGE={tag}"
    body = b"FRAME\n" + b"".join(p.tobytes() for p in planes)
    path.write_bytes(head.encode() + b"\n" + body * n)
    return path


def _grey_ramp(bits: int) -> list[np.ndarray]:
    """Every code of the bit depth, on neutral colour, 4:2:2."""
    top = 1 << bits
    dtype = np.uint8 if bits == 8 else np.dtype("<u2")
    y = np.tile(np.arange(top).reshape(-1, 64).repeat(2, axis=0), (1, 1)).astype(dtype)
    chroma = np.full((y.shape[0], y.shape[1] // 2), top // 2, dtype)
    return [y, chroma, chroma]


def _pixels(folder: Path, pattern: str, frame: int = 1001) -> np.ndarray:
    import OpenImageIO as oiio

    buf = oiio.ImageBuf(str(folder / pattern.replace("####", str(frame))))
    return np.asarray(buf.get_pixels(oiio.UINT16))


def _opencv_frame(movie: Path) -> np.ndarray:
    import cv2

    ok, bgr = cv2.VideoCapture(str(movie), cv2.CAP_FFMPEG).read()
    assert ok
    return bgr[..., ::-1].astype(np.uint16) * 257


def test_the_bundled_libraries_are_a_known_version() -> None:
    """Fails after a PySide6 upgrade that moves to another FFmpeg: check the
    struct offsets in `io.movie_libav`, then extend `_SUPPORTED`."""
    pytest.importorskip("PySide6.QtMultimedia", exc_type=ImportError)
    movie_libav._api()


@pytest.mark.parametrize("bits", [8, 10, 12])
def test_full_range_keeps_every_code(tmp_path: Path, libav: None, bits: int) -> None:
    planes = _grey_ramp(bits)
    colour = "422" if bits == 8 else f"422p{bits}"
    movie = _y4m(tmp_path / "log.y4m", planes, colour, "FULL")
    if movie_libav.probe_levels(movie).pix_fmt.startswith("yuvj"):
        pytest.skip("this build names the format full range: OpenCV reads it right")
    conv = convert_movie(movie, tmp_path / "source")
    assert conv.frame_range == (1001, 1003)
    top = (1 << bits) - 1
    codes = _pixels(conv.folder, conv.pattern) * (top / 65535.0)
    want = planes[0].astype(float)[..., None]
    assert np.abs(codes - want).max() < 0.5  # under half a code, darkest to brightest
    assert codes.min() == 0 and codes.max() == top
    data = json.loads((conv.folder / "log.movie.json").read_text(encoding="utf-8"))
    assert data["version"] == 2
    assert data["levels"]["range_found"] == data["levels"]["range_used"] == "full"
    assert data["levels"]["decoded_bit_depth"] == bits


def test_full_range_colours(tmp_path: Path, libav: None) -> None:
    """A flat tint comes out as the textbook full-range conversion."""
    y, cb, cr = 500, 560, 450
    planes = [
        np.full((16, 32), y, "<u2"),
        np.full((16, 16), cb, "<u2"),
        np.full((16, 16), cr, "<u2"),
    ]
    conv = convert_movie(_y4m(tmp_path / "tint.y4m", planes, "422p10", "FULL"), tmp_path / "source")
    got = _pixels(conv.folder, conv.pattern)[8, 16] * (1023 / 65535.0)
    want = [
        y + 1.402 * (cr - 512),
        y - 0.344136 * (cb - 512) - 0.714136 * (cr - 512),
        y + 1.772 * (cb - 512),
    ]
    np.testing.assert_allclose(got, want, atol=1.0)


@pytest.mark.parametrize(("tag", "found"), [("LIMITED", "video"), (None, "none")])
def test_video_range_and_untagged_stay_as_they_were(
    tmp_path: Path, libav: None, caplog: pytest.LogCaptureFixture, tag: str | None, found: str
) -> None:
    movie = _y4m(tmp_path / "clip.y4m", _grey_ramp(10), "422p10", tag)
    with caplog.at_level(logging.INFO, logger=movie_ingest.__name__):
        conv = convert_movie(movie, tmp_path / "source")
    np.testing.assert_array_equal(_pixels(conv.folder, conv.pattern), _opencv_frame(movie))
    data = json.loads((conv.folder / "clip.movie.json").read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert (data["levels"]["range_found"], data["levels"]["range_used"]) == (found, "video")
    assert conv.levels in caplog.text and "video range" in conv.levels
    assert convert_movie(movie, tmp_path / "source").reused


def test_frames_with_wrong_levels_are_kept_but_not_reused(tmp_path: Path, libav: None) -> None:
    movie = _y4m(tmp_path / "log.y4m", _grey_ramp(10), "422p10", "FULL")
    dest = tmp_path / "source"
    # What 0.13.0 left behind: its frames, and a sidecar without `levels`.
    old = convert_movie(movie, dest, full_range=False)
    np.testing.assert_array_equal(_pixels(dest, old.pattern), _opencv_frame(movie))
    sidecar = dest / "log.movie.json"
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    del data["levels"]
    sidecar.write_text(json.dumps(data), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in dest.iterdir()}

    new = convert_movie(movie, dest)
    assert not new.reused and new.folder == tmp_path / "source_v002"
    assert new.wrong_levels_folder == dest
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == before
    again = convert_movie(movie, dest)
    assert again.reused and again.folder == new.folder


def test_video_range_frames_from_before_are_reused(tmp_path: Path, libav: None) -> None:
    movie = _y4m(tmp_path / "clip.y4m", _grey_ramp(10), "422p10", "LIMITED")
    dest = tmp_path / "source"
    convert_movie(movie, dest)
    sidecar = dest / "clip.movie.json"
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    del data["levels"]
    sidecar.write_text(json.dumps(data), encoding="utf-8")
    again = convert_movie(movie, dest)
    assert again.reused and again.folder == dest and again.wrong_levels_folder is None


def test_without_the_libraries_the_import_still_works_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def missing(path: Path) -> None:
        raise movie_libav.LibavUnavailableError("PySide6 is not installed")

    monkeypatch.setattr(movie_libav, "probe_levels", missing)
    movie = _y4m(tmp_path / "log.y4m", _grey_ramp(10), "422p10", "FULL")
    conv = convert_movie(movie, tmp_path / "source")
    np.testing.assert_array_equal(_pixels(conv.folder, conv.pattern), _opencv_frame(movie))
    assert "could not be read" in conv.levels
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_good_frames_are_reused_without_the_libraries(
    tmp_path: Path, libav: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    movie = _y4m(tmp_path / "log.y4m", _grey_ramp(10), "422p10", "FULL")
    convert_movie(movie, tmp_path / "source")

    def missing(path: Path) -> None:
        raise movie_libav.LibavUnavailableError("PySide6 is not installed")

    monkeypatch.setattr(movie_libav, "probe_levels", missing)
    again = convert_movie(movie, tmp_path / "source")
    assert again.reused and again.folder == tmp_path / "source"


def test_unreadable_movie_is_an_error_not_a_crash(tmp_path: Path, libav: None) -> None:
    bad = tmp_path / "bad.mov"
    bad.write_bytes(b"not a movie" * 100)
    with pytest.raises(movie_libav.LibavError):
        movie_libav.probe_levels(bad)
    with pytest.raises(movie_ingest.MovieError):
        convert_movie(bad, tmp_path / "source")


def test_second_conversion_folder_is_not_offered_as_a_plate(tmp_path: Path, libav: None) -> None:
    from live_action_aov.io.media_scan import scan_folder

    movie = _y4m(tmp_path / "log.y4m", _grey_ramp(10), "422p10", "FULL")
    convert_movie(movie, tmp_path / "source", full_range=False)
    convert_movie(movie, tmp_path / "source")
    assert (tmp_path / "source_v002").is_dir()
    assert not scan_folder(tmp_path).sequences


def test_probe_is_unchanged(tmp_path: Path) -> None:
    movie = _y4m(tmp_path / "log.y4m", _grey_ramp(10), "422p10", "FULL")
    assert probe_movie(movie).frames in (0, 3)


# --- the camera's XML file ----------------------------------------------------


def _sony_xml(gamma: str, primaries: str, root: str = "NonRealTimeMeta") -> str:
    return (
        f'<?xml version="1.0" encoding="UTF-8"?><{root} xmlns="urn:x"><AcquisitionRecord>'
        '<Group name="CameraUnitMetadataSet">'
        f'<Item name="CaptureGammaEquation" value="{gamma}"/>'
        f'<Item name="CaptureColorPrimaries" value="{primaries}"/>'
        f"</Group></AcquisitionRecord></{root}>"
    )


@pytest.mark.parametrize(
    ("movie", "xml", "want"),
    [
        ("C0001.MP4", _sony_xml("s-log3-cine", "s-gamut3-cine"), "sony_slog3_cine"),
        ("C0001.MXF", _sony_xml("s-log3", "s-gamut3"), "sony_slog3"),
        ("C0001.mov", _sony_xml("s-log3-cine", "s-gamut3-cine"), None),  # a transcode
        ("C0001.MP4", _sony_xml("rec709", "rec709"), None),
        ("C0001.MP4", _sony_xml("s-log3", "s-gamut3", root="Other"), None),
        ("C0001.MP4", "not xml <", None),
        ("C0001.MP4", None, None),
    ],
)
def test_colourspace_from_the_camera_file(
    tmp_path: Path, movie: str, xml: str | None, want: str | None
) -> None:
    if xml is not None:
        (tmp_path / "C0001M01.XML").write_text(xml, encoding="utf-8")
    assert movie_ingest.colourspace_from_camera_file(tmp_path / movie) == want


@pytest.mark.parametrize("tagged", [None, "rec709_display"])
def test_camera_file_is_a_guess_and_movie_tags_come_first(
    tmp_path: Path, libav: None, monkeypatch: pytest.MonkeyPatch, tagged: str | None
) -> None:
    from live_action_aov.io.colorspace_detect import detect_colorspace
    from live_action_aov.io.oiio_io import read_exr

    # The content decides the container, so a raw test movie can be `.mp4`.
    movie = _y4m(tmp_path / "C0001.mp4", _grey_ramp(10), "422p10", "FULL")
    (tmp_path / "C0001M01.XML").write_text(_sony_xml("s-log3-cine", "s-gamut3-cine"))
    monkeypatch.setattr(movie_ingest, "colourspace_from_tags", lambda info: tagged)
    conv = convert_movie(movie, tmp_path / "source")
    _, attrs = read_exr(conv.folder / "C0001.1001.png")
    found = detect_colorspace(attrs)
    assert found.detected == (tagged or "sony_slog3_cine") and not found.confident
    assert found.source == ("movie tags" if tagged else "camera file")


# --- command line -------------------------------------------------------------


def test_cli_runs_on_the_new_frames_and_says_so(tmp_path: Path, libav: None) -> None:
    from typer.testing import CliRunner

    from live_action_aov.cli.app import app

    movie = _y4m(tmp_path / "log.y4m", _grey_ramp(10), "422p10", "FULL").rename(
        tmp_path / "log.mp4"
    )
    source = tmp_path / "log_utility" / "source"
    convert_movie(movie, source, full_range=False)  # what 0.13.0 left there
    result = CliRunner().invoke(app, ["run-shot", str(movie), "--passes", "noop"])
    assert result.exit_code == 0, result.stdout
    text = " ".join(result.stdout.split())
    assert "tagged full range, read as full range" in text and "wrong levels" in text
    assert (source.with_name("source_v002") / "log.1001.png").is_file()
    assert len(list((tmp_path / "log_utility" / "v001" / "passes").glob("*.exr"))) == 3
