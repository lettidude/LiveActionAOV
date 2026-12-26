"""Multi-format plates: PNG / JPG / TIFF sequences, movies decoded once to
frames, the folder scan behind the import chooser, and colour detection for
these inputs."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from live_action_aov.io.colorspace_detect import detect_colorspace
from live_action_aov.io.media_scan import (
    FoundMovie,
    frame_template,
    scan_folder,
    sequence_for_file,
)
from live_action_aov.io.oiio_io import HAS_OIIO, read_exr, write_exr

needs_oiio = pytest.mark.skipif(not HAS_OIIO, reason="needs OpenImageIO")


def _write(path: Path, pixels: np.ndarray, fmt: str = "uint8") -> None:
    import OpenImageIO as oiio

    h, w = pixels.shape[:2]
    ch = 1 if pixels.ndim == 2 else pixels.shape[2]
    td = {"uint8": oiio.UINT8, "uint16": oiio.UINT16}[fmt]
    spec = oiio.ImageSpec(w, h, ch, td)
    out = oiio.ImageOutput.create(str(path))
    assert out is not None and out.open(str(path), spec)
    out.write_image(np.ascontiguousarray(pixels))
    out.close()


def _ramp(h: int = 16, w: int = 24, ch: int = 3, dtype: type = np.uint8) -> np.ndarray:
    top = 255 if dtype == np.uint8 else 65535
    x = np.linspace(0, top, w * h * ch).reshape(h, w, ch)
    return x.astype(dtype)


# --- frame names --------------------------------------------------------------


def test_frame_template_variants() -> None:
    assert frame_template("shot.1001.exr") == ("shot.####.exr", 1001)
    assert frame_template("shot_0012.png") == ("shot_####.png", 12)
    assert frame_template("PF01_Clip-1_1001.tif") == ("PF01_Clip-1_####.tif", 1001)
    assert frame_template("still.jpg") is None


# --- scan ---------------------------------------------------------------------


@needs_oiio
def test_scan_lists_sequences_of_every_format_and_skips_outputs(tmp_path: Path) -> None:
    for f in (1001, 1002, 1003):
        _write(tmp_path / f"a.{f}.png", _ramp())
        _write(tmp_path / f"b_{f}.jpg", _ramp())
        write_exr(
            tmp_path / f"a_v001.utility.{f}.exr", np.zeros((4, 4, 3), np.float32), list("RGB")
        )
    (tmp_path / "a_utility" / "v001").mkdir(parents=True)
    for f in (1001, 1002):
        write_exr(
            tmp_path / "a_utility" / f"x.{f}.exr", np.zeros((4, 4, 3), np.float32), list("RGB")
        )
    _write(tmp_path / "reference.png", _ramp())  # a still without a number: not a plate
    scan = scan_folder(tmp_path)
    pats = sorted(s.pattern for s in scan.sequences)
    assert pats == ["a.####.png", "b_####.jpg"]
    assert all(s.resolution == (24, 16) for s in scan.sequences)
    assert all(s.shares_folder for s in scan.sequences)
    # Two sequences in one folder: each takes its own name, not the folder's.
    assert sorted(s.shot_name for s in scan.sequences) == ["a", "b"]
    assert scan.single_clear_item() is None


@needs_oiio
def test_movie_next_to_its_sequence_is_a_likely_preview(tmp_path: Path) -> None:
    plate = tmp_path / "PF01_Clip-1"
    plate.mkdir()
    for f in (1001, 1002):
        write_exr(plate / f"PF01_Clip-1_{f}.exr", np.zeros((4, 4, 3), np.float32), list("RGB"))
    (tmp_path / "PF01_Clip-1.mov").write_bytes(b"")
    (tmp_path / "other_shot.mp4").write_bytes(b"")
    scan = scan_folder(tmp_path, probe=False)
    movies = {m.path.name: m for m in scan.movies}
    assert movies["PF01_Clip-1.mov"].likely_preview
    assert not movies["other_shot.mp4"].likely_preview
    assert not scan.default_ticked(movies["PF01_Clip-1.mov"])
    assert scan.default_ticked(movies["other_shot.mp4"])
    (seq,) = scan.sequences
    assert seq.in_subfolder and scan.default_ticked(seq)  # a folder of shot folders


@needs_oiio
def test_one_sequence_with_only_its_preview_imports_directly(tmp_path: Path) -> None:
    for f in (1001, 1002):
        _write(tmp_path / f"sh010.{f}.png", _ramp())
    (tmp_path / "sh010_LowRes.mov").write_bytes(b"")
    scan = scan_folder(tmp_path, probe=False)
    single = scan.single_clear_item()
    assert single is not None and single.kind == "sequence"


@needs_oiio
def test_single_numbered_frame_still_imports_and_picked_file_finds_its_sequence(
    tmp_path: Path,
) -> None:
    write_exr(tmp_path / "one.1001.exr", np.zeros((4, 4, 3), np.float32), list("RGB"))
    scan = scan_folder(tmp_path, probe=False)
    assert [s.pattern for s in scan.sequences] == ["one.####.exr"]
    for f in (1, 2, 3):
        _write(tmp_path / f"seq.{f:04d}.tif", _ramp(dtype=np.uint16), "uint16")
    seq = sequence_for_file(tmp_path / "seq.0002.tif")
    assert seq is not None and seq.frame_range == (1, 3)


# --- readers ------------------------------------------------------------------


@needs_oiio
@pytest.mark.parametrize(
    ("ext", "fmt", "dtype"),
    [(".png", "uint8", np.uint8), (".png", "uint16", np.uint16), (".tif", "uint16", np.uint16)],
)
def test_integer_frames_read_as_float_0_1_exactly(
    tmp_path: Path, ext: str, fmt: str, dtype: type
) -> None:
    from live_action_aov.io.readers.oiio_sequence import OIIOImageSequenceReader, reader_for

    src = _ramp(dtype=dtype)
    for f in (1, 2):
        _write(tmp_path / f"p.{f:04d}{ext}", src, fmt)
    r = reader_for(tmp_path, f"p.####{ext}")
    assert isinstance(r, OIIOImageSequenceReader)
    assert r.frame_range() == (1, 2) and r.resolution() == (24, 16) and r.pixel_aspect() == 1.0
    px, _ = r.read_frame(2)
    top = 255.0 if dtype == np.uint8 else 65535.0
    np.testing.assert_allclose(px, src.astype(np.float32) / top, atol=1e-6)


@needs_oiio
def test_jpg_sequence_reads(tmp_path: Path) -> None:
    from live_action_aov.io.readers.oiio_sequence import reader_for

    for f in (1, 2):
        _write(tmp_path / f"j.{f:04d}.jpg", np.full((16, 24, 3), 128, np.uint8))
    px, _ = reader_for(tmp_path, "j.####.jpg").read_frame(1)
    assert px.shape == (16, 24, 3)
    assert abs(float(px.mean()) - 128 / 255) < 2 / 255


@needs_oiio
def test_alpha_and_grey_give_the_passes_rgb(tmp_path: Path) -> None:
    from live_action_aov.io.readers.oiio_sequence import reader_for

    _write(tmp_path / "rgba.0001.png", _ramp(ch=4))
    _write(tmp_path / "rgba.0002.png", _ramp(ch=4))
    px, _ = reader_for(tmp_path, "rgba.####.png").read_frame(1)
    assert px.shape[-1] == 3
    full, _ = read_exr(tmp_path / "rgba.0001.png")
    assert full.shape[-1] == 4  # the file keeps its alpha
    grey = np.linspace(0, 255, 16 * 24).reshape(16, 24).astype(np.uint8)
    _write(tmp_path / "g.0001.png", grey)
    _write(tmp_path / "g.0002.png", grey)
    gpx, _ = reader_for(tmp_path, "g.####.png").read_frame(1)
    assert gpx.shape == (16, 24, 3)
    np.testing.assert_array_equal(gpx[..., 0], gpx[..., 2])


def test_exr_plates_keep_the_exr_reader() -> None:
    from live_action_aov.io.readers.oiio_exr import OIIOExrReader
    from live_action_aov.io.readers.oiio_sequence import OIIOImageSequenceReader, reader_for

    r = reader_for(Path("."), "shot.####.exr")
    assert type(r) is OIIOExrReader and not isinstance(r, OIIOImageSequenceReader)


# --- movies -------------------------------------------------------------------


def _make_movie(path: Path, n: int = 5, size: tuple[int, int] = (64, 48)) -> list[np.ndarray]:
    cv2 = pytest.importorskip("cv2")
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24.0, (w, h))
    if not vw.isOpened():
        pytest.skip("this OpenCV cannot write a test movie")
    frames = []
    for i in range(n):
        img = np.zeros((h, w, 3), np.uint8)
        img[:, : (i + 1) * 8] = (40 * i, 100, 200)
        vw.write(img)
        frames.append(img)
    vw.release()
    return frames


@needs_oiio
def test_movie_converts_once_to_16bit_png(tmp_path: Path) -> None:
    from live_action_aov.io.movie_ingest import convert_movie, read_sidecar

    movie = tmp_path / "clip.avi"
    _make_movie(movie)
    dest = tmp_path / "clip_utility" / "source"
    calls: list[int] = []
    conv = convert_movie(movie, dest, progress=lambda i, n: calls.append(i))
    assert conv.frame_range == (1001, 1005) and conv.pattern == "clip.####.png"
    assert calls == [1, 2, 3, 4, 5] and not conv.reused
    first = dest / "clip.1001.png"
    px, attrs = read_exr(first)
    assert px.shape == (48, 64, 3)
    # Lossless for the decoder's 8-bit output: every value is k/255.
    np.testing.assert_allclose(px * 255, np.round(px * 255), atol=1e-4)
    assert attrs["laov:source_movie"] == str(movie)
    assert attrs["FramesPerSecond"] == "24"
    data = read_sidecar(dest)
    assert data is not None and data["frame_range"] == [1001, 1005]
    assert data["movie"]["frames"] == 5
    # Second import: nothing decoded again.
    again = convert_movie(movie, dest, progress=lambda i, n: calls.append(-1))
    assert again.reused and -1 not in calls
    # A changed movie converts again.
    _make_movie(movie, n=3)
    assert convert_movie(movie, dest).frame_range == (1001, 1003)


@needs_oiio
def test_movie_conversion_can_be_cancelled(tmp_path: Path) -> None:
    from live_action_aov.io.movie_ingest import MovieCancelledError, convert_movie

    movie = tmp_path / "clip.avi"
    _make_movie(movie)
    with pytest.raises(MovieCancelledError):
        convert_movie(movie, tmp_path / "out", cancelled=lambda: True)


@needs_oiio
def test_movie_probe_from_the_scan(tmp_path: Path) -> None:
    movie = tmp_path / "shot.avi"
    _make_movie(movie, n=4)
    (m,) = scan_folder(tmp_path).movies
    assert isinstance(m, FoundMovie)
    assert m.frames == 4 and m.resolution == (64, 48) and m.fps == pytest.approx(24.0)


def test_timecode_maths() -> None:
    from live_action_aov.io.movie_ingest import frames_to_timecode, timecode_to_frames

    assert frames_to_timecode(0, 24) == "00:00:00:00"
    assert frames_to_timecode(24 * 3600 + 25, 24) == "01:00:01:01"
    assert timecode_to_frames("01:00:01:01", 24) == 24 * 3600 + 25
    # 29.97 drop frame: the minute after 00:00:59;29 is 00:01:00;02.
    assert frames_to_timecode(1800, 30, drop_frame=True) == "00:01:00;02"
    assert frames_to_timecode(17982, 30, drop_frame=True) == "00:10:00;00"


def _box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def _quicktime_with_tmcd_and_colr(counter: int) -> bytes:
    # Video track: stsd with one visual sample entry holding a `colr` box.
    visual = b"\0" * 6 + struct.pack(">H", 1) + b"\0" * 70
    colr = _box(b"colr", b"nclc" + struct.pack(">HHH", 1, 1, 1))
    vstsd = _box(b"stsd", struct.pack(">II", 0, 1) + _box(b"apch", visual + colr))
    vtrak = _box(
        b"trak",
        _box(
            b"mdia",
            _box(b"hdlr", b"\0" * 8 + b"vide" + b"\0" * 12) + _box(b"minf", _box(b"stbl", vstsd)),
        ),
    )
    # Timecode track: tmcd entry (24 fps, non-drop) + one chunk with the counter.
    tmcd_entry = b"\0" * 6 + struct.pack(">H", 1) + b"\0" * 4 + struct.pack(">IIIB", 0, 24, 1, 24)
    tmcd_entry += b"\0" * 3
    tstsd = _box(b"stsd", struct.pack(">II", 0, 1) + _box(b"tmcd", tmcd_entry))
    head = _box(b"ftyp", b"qt  ")  # then mdat with the counter, then moov
    mdat = _box(b"mdat", struct.pack(">I", counter))
    counter_offset = len(head) + 8

    def ttrak(offset: int) -> bytes:
        stco = _box(b"stco", struct.pack(">III", 0, 1, offset))
        return _box(
            b"trak",
            _box(
                b"mdia",
                _box(b"hdlr", b"\0" * 8 + b"tmcd" + b"\0" * 12)
                + _box(b"minf", _box(b"stbl", tstsd + stco)),
            ),
        )

    moov = _box(b"moov", vtrak + ttrak(counter_offset))
    return head + mdat + moov


def test_quicktime_timecode_and_colour_tags_are_read(tmp_path: Path) -> None:
    from live_action_aov.io.movie_ingest import (
        MovieInfo,
        _read_iso_boxes,
        colourspace_from_tags,
    )

    counter = 24 * 3600 + 25  # 01:00:01:01
    data = _quicktime_with_tmcd_and_colr(counter)
    p = tmp_path / "x.mov"
    p.write_bytes(data)
    info = MovieInfo(path=str(p), frames=0, fps=24.0, width=0, height=0)
    with p.open("rb") as fh:
        _read_iso_boxes(fh, info)
    assert info.timecode == "01:00:01:01" and info.tc_rate == 24 and not info.tc_drop_frame
    assert (info.colour_primaries, info.colour_transfer, info.colour_matrix) == (1, 1, 1)
    assert colourspace_from_tags(info) == "rec709_display"


# --- colour -------------------------------------------------------------------


def test_movie_frames_are_a_guess_from_the_movie_tags() -> None:
    d = detect_colorspace(
        {
            "oiio:ColorSpace": "sRGB",
            "laov:source_movie": "A:/x/slog3_test.mov",  # a path is not camera metadata
            "laov:movie_colorspace": "rec709_display",
            "laov:movie_colour_tags": "transfer BT.709, primaries BT.709",
        }
    )
    assert d.detected == "rec709_display" and not d.confident
    assert "movie" in d.reason
    untagged = detect_colorspace({"laov:source_movie": "x.mov", "laov:movie_colorspace": ""})
    assert untagged.detected == "rec709_display" and not untagged.confident


def test_integer_stills_sRGB_is_not_confident_but_exr_is_unchanged() -> None:
    png = detect_colorspace({"oiio:ColorSpace": "sRGB"}, image_format="png")
    assert png.detected == "srgb_display" and not png.confident
    exr = detect_colorspace({"oiio:ColorSpace": "sRGB"})
    assert exr.detected == "srgb_display" and exr.confident
    # Explicit tags still win over the format rule.
    tagged = detect_colorspace(
        {"colorspace": "ACEScg", "oiio:ColorSpace": "sRGB"}, image_format="tiff"
    )
    assert tagged.detected == "acescg" and tagged.confident


@needs_oiio
def test_cli_sniff_takes_a_png_folder(tmp_path: Path) -> None:
    from live_action_aov.cli.app import _sniff_sequence

    for f in (1001, 1002, 1003):
        _write(tmp_path / f"sh.{f}.png", _ramp())
    assert _sniff_sequence(tmp_path) == ("sh.####.png", (1001, 1003), (24, 16), 1.0)


def test_sidecar_is_found_only_for_converted_movies(tmp_path: Path) -> None:
    from live_action_aov.io.movie_ingest import read_sidecar

    assert read_sidecar(tmp_path) is None
    (tmp_path / "x.movie.json").write_text(json.dumps({"kind": "something else"}))
    assert read_sidecar(tmp_path) is None
