"""Movie levels and colours: range and colour matrix follow the movie's tags,
deep movies keep their bit depth, and frames made in another way are neither
reused nor touched. All movies here are small files made in the test."""

from __future__ import annotations

import json
import logging
import os
import struct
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


def _box(kind: bytes, *parts: bytes) -> bytes:
    body = b"".join(parts)
    return struct.pack(">I4s", 8 + len(body), kind) + body


def _mov(
    path: Path,
    frames: list[bytes],
    size: tuple[int, int],
    fourcc: bytes = b"v210",
    matrix: int | None = 1,
    full: bool = False,
) -> Path:
    """A QuickTime movie with uncompressed frames and, unless `matrix` is
    None, a colour tag."""
    w, h = size
    n, unity = len(frames), struct.pack(">9I", 65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30)
    entry = b"\0" * 6 + struct.pack(">H", 1) + b"\0" * 16 + struct.pack(">HH", w, h)
    entry += (
        struct.pack(">IIIH", 72 << 16, 72 << 16, 0, 1) + b"\0" * 32 + struct.pack(">Hh", 24, -1)
    )
    if matrix is not None:
        entry += _box(b"colr", b"nclx", struct.pack(">HHHB", 2, 2, matrix, 128 * full))
    ftyp = _box(b"ftyp", b"qt  \0\0\0\0qt  ")
    mdat = _box(b"mdat", *frames)
    stbl = _box(
        b"stbl",
        _box(b"stsd", struct.pack(">II", 0, 1), _box(fourcc, entry)),
        _box(b"stts", struct.pack(">IIII", 0, 1, n, 1)),
        _box(b"stsc", struct.pack(">IIIII", 0, 1, 1, n, 1)),
        _box(b"stsz", struct.pack(">III", 0, len(frames[0]), n)),
        _box(b"stco", struct.pack(">III", 0, 1, len(ftyp) + 8)),
    )
    dref = _box(b"dref", struct.pack(">II", 0, 1), _box(b"url ", struct.pack(">I", 1)))
    mdia = _box(
        b"mdia",
        _box(b"mdhd", struct.pack(">IIIIII", 0, 0, 0, 24, n, 0)),
        _box(b"hdlr", b"\0" * 4 + b"mhlrvide" + b"\0" * 13),
        _box(b"minf", _box(b"vmhd", struct.pack(">IIHH", 1, 0, 0, 0)), _box(b"dinf", dref), stbl),
    )
    tkhd = struct.pack(">IIIIIIIIHHHH", 7, 0, 0, 1, 0, n, 0, 0, 0, 0, 0, 0) + unity
    trak = _box(b"trak", _box(b"tkhd", tkhd, struct.pack(">II", w << 16, h << 16)), mdia)
    mvhd = struct.pack(">IIIIIIH", 0, 0, 0, 24, n, 65536, 256) + b"\0" * 10 + unity
    moov = _box(b"moov", _box(b"mvhd", mvhd, b"\0" * 24, struct.pack(">I", 2)), trak)
    path.write_bytes(ftyp + mdat + moov)
    return path


#: Y, Cb, Cr codes (10-bit) of the colour bars, none of them clipped in RGB.
_BARS = [(502, 512, 512), (400, 600, 480), (450, 450, 610), (600, 470, 430)]


def _bars(size: tuple[int, int], bits: int) -> bytes:
    """One 4:2:2 frame of flat vertical bars: `v210` (10-bit) or `2vuy`."""
    w, h = size
    row = b""
    for x in range(0, w, 6):  # w is a multiple of 48
        y, cb, cr = _BARS[x * len(_BARS) // w]
        if bits == 10:
            row += struct.pack(
                "<4I",
                cb | y << 10 | cr << 20,
                y | cb << 10 | y << 20,
                cr | y << 10 | cb << 20,
                y | cr << 10 | y << 20,
            )
        else:
            row += bytes([cb >> 2, y >> 2, cr >> 2, y >> 2]) * 3
    return row * h


def _expected(bits: int, matrix: int, full: bool) -> np.ndarray:
    """The textbook conversion of `_BARS` to RGB, 0..1."""
    kr, kb = {1: (0.2126, 0.0722), 6: (0.299, 0.114), 9: (0.2627, 0.0593)}[matrix]
    out = []
    for codes in _BARS:
        y, cb, cr = (c >> (10 - bits) for c in codes)
        unit, top, half = 1 << (bits - 8), (1 << bits) - 1, 1 << (bits - 1)
        if full:
            luma, u, v = y / top, (cb - half) / top, (cr - half) / top
        else:
            luma = (y - 16 * unit) / (219 * unit)
            u, v = (cb - half) / (224 * unit), (cr - half) / (224 * unit)
        red, blue = luma + 2 * (1 - kr) * v, luma + 2 * (1 - kb) * u
        out.append((red, (luma - kr * red - kb * blue) / (1 - kr - kb), blue))
    return np.array(out)


def _bar_colours(folder: Path, pattern: str) -> np.ndarray:
    px = _pixels(folder, pattern)
    h, w = px.shape[:2]
    n = len(_BARS)
    return np.stack([px[h // 2, (2 * i + 1) * w // (2 * n)] for i in range(n)]) / 65535.0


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
    conv = convert_movie(movie, tmp_path / "source")
    assert conv.frame_range == (1001, 1003)
    top = (1 << bits) - 1
    codes = _pixels(conv.folder, conv.pattern) * (top / 65535.0)
    want = planes[0].astype(float)[..., None]
    np.testing.assert_allclose(codes, np.broadcast_to(want, codes.shape), atol=0.05)
    assert codes.min() == 0 and codes.max() == top
    data = json.loads((conv.folder / "log.movie.json").read_text(encoding="utf-8"))
    assert data["version"] == 2
    assert data["levels"]["range_found"] == data["levels"]["range_used"] == "full"
    assert data["levels"]["decoded_bit_depth"] == bits


HD, SD = (1296, 48), (720, 48)


@pytest.mark.parametrize("bits", [8, 10])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize(
    ("tag", "size", "used"),
    [(1, SD, 1), (6, HD, 6), (9, HD, 9), (None, HD, 1), (None, SD, 6), (10, HD, 1)],
)
def test_colours_follow_the_matrix_tag_or_the_size(
    tmp_path: Path, libav: None, bits: int, full: bool, tag: int | None, size: tuple, used: int
) -> None:
    if tag is None and full:
        pytest.skip("without a colour tag there is no range tag either")
    fourcc = b"v210" if bits == 10 else b"2vuy"
    movie = _mov(tmp_path / "c.mov", [_bars(size, bits)] * 2, size, fourcc, tag, full)
    conv = convert_movie(movie, tmp_path / "source")
    top = (1 << bits) - 1
    got = _bar_colours(conv.folder, conv.pattern) * top
    np.testing.assert_allclose(got, _expected(bits, used, full) * top, atol=0.6)
    data = json.loads((conv.folder / "c.movie.json").read_text(encoding="utf-8"))["levels"]
    names = {1: "BT.709", 6: "BT.601", 9: "BT.2020"}
    assert data["matrix_used"] == names[used]
    assert data["matrix_found"] == (names.get(tag, f"code {tag}") if tag else "none")
    assert data["range_used"] == ("full" if full else "video")
    assert data["decoded_bit_depth"] == bits


@pytest.mark.parametrize(("tag", "found"), [("LIMITED", "video"), (None, "none")])
def test_what_was_found_and_used_is_logged(
    tmp_path: Path, libav: None, caplog: pytest.LogCaptureFixture, tag: str | None, found: str
) -> None:
    movie = _y4m(tmp_path / "clip.y4m", _grey_ramp(10), "422p10", tag)
    with caplog.at_level(logging.INFO, logger=movie_ingest.__name__):
        conv = convert_movie(movie, tmp_path / "source")
    codes = _pixels(conv.folder, conv.pattern) * (1023 / 65535.0)
    want = np.clip((_grey_ramp(10)[0].astype(float) - 64) * 1023 / 876, 0, 1023)[..., None]
    np.testing.assert_allclose(codes, np.broadcast_to(want, codes.shape), atol=0.6)
    data = json.loads((conv.folder / "clip.movie.json").read_text(encoding="utf-8"))
    assert (data["levels"]["range_found"], data["levels"]["range_used"]) == (found, "video")
    assert conv.levels in caplog.text and "BT.601 used" in conv.levels
    assert convert_movie(movie, tmp_path / "source").reused


@pytest.mark.parametrize("width", [31, 32])
def test_odd_widths_keep_the_colours_in_place(tmp_path: Path, libav: None, width: int) -> None:
    cw = (width + 1) // 2
    y = np.full((8, width), 500, "<u2")
    cb = np.full((8, cw), 512, "<u2")
    cr = np.where(np.arange(cw) % 4 < 2, 440, 580).astype("<u2") * np.ones((8, 1), "<u2")
    movie = _y4m(tmp_path / "odd.y4m", [y, cb, cr], "422p10", "FULL")
    conv = convert_movie(movie, tmp_path / "source")
    got = _pixels(conv.folder, conv.pattern) * (1023 / 65535.0)
    assert got.shape == (8, width, 3)
    # Every second pixel holds a stored colour sample (BT.601: a small picture).
    np.testing.assert_allclose(got[:, ::2, 0], 500 + 1.402 * (cr.astype(float) - 512), atol=0.6)


def test_frames_with_wrong_levels_are_kept_but_not_reused(tmp_path: Path, libav: None) -> None:
    movie = _y4m(tmp_path / "log.y4m", _grey_ramp(10), "422p10", "FULL")
    dest = tmp_path / "source"
    # What the first build left behind: its frames, and a sidecar without `levels`.
    old = convert_movie(movie, dest, legacy=True)
    np.testing.assert_array_equal(_pixels(dest, old.pattern), _opencv_frame(movie))
    sidecar = dest / "log.movie.json"
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    del data["levels"]
    sidecar.write_text(json.dumps(data), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in dest.iterdir()}

    new = convert_movie(movie, dest)
    assert not new.reused and new.folder == tmp_path / "source_v002"
    assert new.outdated_folder == dest
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == before
    again = convert_movie(movie, dest)
    assert again.reused and again.folder == new.folder


@pytest.mark.parametrize(("tag", "size", "used"), [(1, SD, 1), (6, HD, 6), (None, HD, 1)])
def test_without_the_libraries_the_matrix_is_still_right(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tag: int | None,
    size: tuple,
    used: int,
) -> None:
    def missing(path: Path) -> None:
        raise movie_libav.LibavUnavailableError("PySide6 is not installed")

    movie = _mov(tmp_path / "c.mov", [_bars(size, 10)], size, b"v210", tag)
    with monkeypatch.context() as m:
        m.setattr(movie_libav, "probe_format", missing)
        conv = convert_movie(movie, tmp_path / "source")
        assert convert_movie(movie, tmp_path / "source").reused
    got = _bar_colours(conv.folder, conv.pattern) * 255
    np.testing.assert_allclose(got, _expected(10, used, False) * 255, atol=2.0)
    assert "range could not be read" in conv.levels
    assert any(r.levelno == logging.WARNING for r in caplog.records)
    try:
        movie_libav._api()
    except movie_libav.LibavUnavailableError:
        return
    # With the libraries back, the full bit depth goes to a new folder.
    better = convert_movie(movie, tmp_path / "source")
    assert not better.reused and better.folder == tmp_path / "source_v002"


def test_good_frames_are_reused_without_the_libraries(
    tmp_path: Path, libav: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    movie = _y4m(tmp_path / "log.y4m", _grey_ramp(10), "422p10", "FULL")
    convert_movie(movie, tmp_path / "source")

    def missing(path: Path) -> None:
        raise movie_libav.LibavUnavailableError("PySide6 is not installed")

    monkeypatch.setattr(movie_libav, "probe_format", missing)
    again = convert_movie(movie, tmp_path / "source")
    assert again.reused and again.folder == tmp_path / "source"


def test_unreadable_movie_is_an_error_not_a_crash(tmp_path: Path, libav: None) -> None:
    bad = tmp_path / "bad.mov"
    bad.write_bytes(b"not a movie" * 100)
    with pytest.raises(movie_libav.LibavError):
        movie_libav.probe_format(bad)
    with pytest.raises(movie_ingest.MovieError):
        convert_movie(bad, tmp_path / "source")


def test_second_conversion_folder_is_not_offered_as_a_plate(tmp_path: Path, libav: None) -> None:
    from live_action_aov.io.media_scan import scan_folder

    movie = _y4m(tmp_path / "log.y4m", _grey_ramp(10), "422p10", "FULL")
    convert_movie(movie, tmp_path / "source", legacy=True)
    convert_movie(movie, tmp_path / "source")
    assert (tmp_path / "source_v002").is_dir()
    assert not scan_folder(tmp_path).sequences


def test_probe_is_unchanged(tmp_path: Path) -> None:
    movie = _y4m(tmp_path / "log.y4m", _grey_ramp(10), "422p10", "FULL")
    assert probe_movie(movie).frames in (0, 3)


def test_odd_heights_keep_the_colours_in_place(tmp_path: Path, libav: None) -> None:
    """4:2:0: the last row has a colour sample of its own."""
    y = np.full((33, 32), 500, "<u2")
    cb = np.full((17, 16), 512, "<u2")
    cr = np.full((17, 16), 440, "<u2")
    cr[8:] = 580  # the colour changes between rows 15 and 16
    movie = _y4m(tmp_path / "odd.y4m", [y, cb, cr], "420p10", "FULL")
    conv = convert_movie(movie, tmp_path / "source")
    red = _pixels(conv.folder, conv.pattern)[:, 8, 0] * (1023 / 65535.0)
    assert red.shape == (33,)
    # Symmetric around the change: nothing slid up or down.
    np.testing.assert_allclose(red[14:16] + red[17:15:-1], [998.0 - 3.6] * 2, atol=2.0)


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
    convert_movie(movie, source, legacy=True)  # what the first build left there
    result = CliRunner().invoke(app, ["run-shot", str(movie), "--passes", "noop"])
    assert result.exit_code == 0, result.stdout
    text = " ".join(result.stdout.split())
    assert "tagged full range, read as full range" in text and "wrong levels or colours" in text
    assert (source.with_name("source_v002") / "log.1001.png").is_file()
    assert len(list((tmp_path / "log_utility" / "v001" / "passes").glob("*.exr"))) == 3


def test_cli_leaves_out_the_frames_of_a_longer_movie_it_replaced(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from live_action_aov.cli.app import app

    movie = tmp_path / "take.mp4"
    for n, version in ((5, "v001"), (3, "v002")):
        _y4m(tmp_path / "new.y4m", _grey_ramp(8), "422", None, n=n).replace(movie)
        result = CliRunner().invoke(app, ["run-shot", str(movie), "--passes", "noop"])
        assert result.exit_code == 0, result.stdout
        passes = tmp_path / "take_utility" / version / "passes"
        assert len(list(passes.glob("*.exr"))) == n


# --- a movie replaced by another one ------------------------------------------


def test_a_movie_replaced_within_the_same_second_converts_again(tmp_path: Path) -> None:
    movie = _y4m(tmp_path / "a.y4m", _grey_ramp(8), "422", None)
    second = 1_700_000_000 * 10**9
    os.utime(movie, ns=(second, second + 100_000_000))
    convert_movie(movie, tmp_path / "source")
    assert convert_movie(movie, tmp_path / "source").reused
    size = movie.stat().st_size
    y, cb, cr = _grey_ramp(8)
    _y4m(movie, [y[::-1], cb, cr], "422", None)
    os.utime(movie, ns=(second, second + 600_000_000))
    assert movie.stat().st_size == size
    assert not convert_movie(movie, tmp_path / "source").reused


def test_frames_with_the_older_whole_second_date_are_still_reused(tmp_path: Path) -> None:
    movie = _y4m(tmp_path / "a.y4m", _grey_ramp(8), "422", None)
    convert_movie(movie, tmp_path / "source")
    sidecar = movie_ingest.sidecar_path(tmp_path / "source", "a")
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    del data["source"]["mtime_ns"]
    sidecar.write_text(json.dumps(data), encoding="utf-8")
    assert convert_movie(movie, tmp_path / "source").reused
    data["source"]["mtime"] -= 1
    sidecar.write_text(json.dumps(data), encoding="utf-8")
    assert not convert_movie(movie, tmp_path / "source").reused
