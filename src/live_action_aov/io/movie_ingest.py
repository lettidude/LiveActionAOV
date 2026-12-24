# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Movie files (.mov, .mp4, ...) as plates: decoded ONCE to a frame sequence.

The pipeline reads frame sequences; a movie is turned into one the first time
it is imported and the run then reads those frames like any other plate. The
frames live inside the shot's output folder (`<shot folder>/source/`), so a
movie plate never writes next to the movie or into another plate's folder.

Decoder: the FFmpeg build that ships inside `opencv-python-headless` (already
a LiveActionAOV dependency). That build is LGPL-2.1 and contains no GPL
components; nothing else is bundled. It hands frames over as 8-bit RGB.

Levels: that decoder reads most full-range movies (many cameras record log
this way) as if they were video range. Those, and only those, are decoded by
`io.movie_libav` instead: right levels, and the movie's full bit depth. A
movie without a range tag is taken as video range, the usual convention. The
range found and the range used are logged and kept in `<name>.movie.json`.

Intermediate: 16-bit PNG.
- lossless for what the decoder delivers (8-bit codes x 257, read back exactly;
  10 and 12-bit codes spread over 0..65535);
- an integer, display-referred container for display-referred video: an EXR
  would claim scene-linear (OpenImageIO stamps every untagged EXR as linear),
  the exact "lying tag" we warn artists about;
- 16 bits hold every bit depth a movie has.

Colour: the pixels are written exactly as decoded; nothing is converted. The
movie's own colour tags (QuickTime / MP4 `colr`) are kept in each frame's
metadata and in `<name>.movie.json`; colour detection reports them as a
guess the artist checks in the Colour tab (tags can lie).

Timecode and frame rate: read from the movie (QuickTime `tmcd` track, frame
rate from the decoder), kept in `<name>.movie.json` and on every frame
(`timecode` = that frame's timecode, `FramesPerSecond`).
"""

from __future__ import annotations

import json
import logging
import struct
from collections.abc import Callable, Generator, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO
from xml.etree import ElementTree

if TYPE_CHECKING:
    import numpy as np

#: First frame number of a converted movie (the usual VFX start).
MOVIE_FIRST_FRAME = 1001
#: Sub-folder of the shot folder that holds the converted frames.
SOURCE_DIR = "source"
SIDECAR_SUFFIX = ".movie.json"
DECODER_NAME = "FFmpeg (LGPL-2.1 build bundled with opencv-python-headless)"
_SIDECAR_VERSION = 1
#: Full-range movies decoded with the right levels. A version 1 folder of such
#: a movie has wrong levels and is never reused.
_SIDECAR_VERSION_FULL_RANGE = 2

_log = logging.getLogger(__name__)


class MovieError(RuntimeError):
    """The movie cannot be opened or decoded."""


class MovieCancelledError(RuntimeError):
    """The artist cancelled the conversion."""


@dataclass
class MovieInfo:
    path: str
    frames: int
    fps: float
    width: int
    height: int
    codec: str = ""
    source_bit_depth: int | None = None
    timecode: str | None = None  # first frame, HH:MM:SS:FF (";" = drop frame)
    tc_rate: int | None = None
    tc_drop_frame: bool = False
    colour_primaries: int | None = None  # ISO/IEC 23091-2 code points
    colour_transfer: int | None = None
    colour_matrix: int | None = None
    has_alpha: bool = False

    @property
    def fps_label(self) -> str:
        return f"{self.fps:.3f}".rstrip("0").rstrip(".")


@dataclass
class ConvertedMovie:
    folder: Path
    pattern: str
    frame_range: tuple[int, int]
    info: MovieInfo
    reused: bool = False
    extra: dict[str, Any] = field(default_factory=dict)
    #: One line for the log: the range found in the movie and the range used.
    levels: str = ""
    #: Folder of an earlier conversion with wrong levels, left untouched.
    wrong_levels_folder: Path | None = None


@dataclass(frozen=True)
class _Levels:
    """Which decoder a movie needs, and what the artist is told about it."""

    range_found: str  # "full", "video", "none" (no tag), "unknown" (not readable)
    range_used: str  # "full", "video"
    accurate: bool  # decoded by `io.movie_libav`
    bit_depth: int  # of the converted frames
    note: str = ""

    @property
    def version(self) -> int:
        return _SIDECAR_VERSION_FULL_RANGE if self.accurate else _SIDECAR_VERSION

    @property
    def label(self) -> str:
        found = {
            "full": "tagged full range",
            "video": "tagged video range",
            "none": "no range tag",
            "unknown": "range could not be read",
        }[self.range_found]
        text = f"{found}, read as {self.range_used} range, {self.bit_depth} bits per channel"
        return f"{text} ({self.note})" if self.note else text

    def as_json(self) -> dict[str, Any]:
        return {
            "range_found": self.range_found,
            "range_used": self.range_used,
            "decoded_bit_depth": self.bit_depth,
            "note": self.note,
        }


# ---------------------------------------------------------------------------
# Colour tags -> LiveActionAOV colourspace names
# ---------------------------------------------------------------------------

_TRANSFER_NAMES = {
    1: "BT.709",
    6: "BT.601",
    8: "linear",
    13: "sRGB",
    14: "BT.2020 (10-bit)",
    15: "BT.2020 (12-bit)",
    16: "PQ (HDR)",
    18: "HLG (HDR)",
}
_PRIMARIES_NAMES = {1: "BT.709", 5: "BT.601 PAL", 6: "BT.601 NTSC", 9: "BT.2020", 12: "P3-D65"}


def colour_tags_label(info: MovieInfo) -> str:
    if info.colour_transfer is None and info.colour_primaries is None:
        return "no colour tags"
    tr = _TRANSFER_NAMES.get(info.colour_transfer or -1, f"code {info.colour_transfer}")
    pr = _PRIMARIES_NAMES.get(info.colour_primaries or -1, f"code {info.colour_primaries}")
    return f"transfer {tr}, primaries {pr}"


def colourspace_from_tags(info: MovieInfo) -> str | None:
    """Our colourspace name for the movie's transfer tag, or None when the
    tag is missing or not one we can name (HDR, unknown)."""
    t = info.colour_transfer
    if t in (1, 6, 14, 15):  # BT.709 family = BT.1886 display
        return "rec709_display"
    if t == 13:
        return "srgb_display"
    if t == 8:
        return "lin_rec709"
    return None


#: (gamma, primaries) in a Sony clip's XML -> our colourspace name.
_SONY_XML_NAMES = {
    ("s-log3-cine", "s-gamut3-cine"): "sony_slog3_cine",
    ("s-log3", "s-gamut3-cine"): "sony_slog3_cine",
    ("s-log3", "s-gamut3"): "sony_slog3",
}


def colourspace_from_camera_file(movie: Path) -> str | None:
    """The colourspace a Sony camera wrote in the XML next to its clip
    (`C0001.MP4` + `C0001M01.XML`), or None. Only for the camera's own file
    types: a `.mov` of the same name is a transcode and may be graded."""
    if movie.suffix.lower() not in (".mp4", ".mxf"):
        return None
    xml = movie.with_name(f"{movie.stem}M01.XML")
    try:
        if not xml.is_file() or xml.stat().st_size > 4_000_000:
            return None
        root = ElementTree.fromstring(xml.read_bytes())
    except (OSError, ElementTree.ParseError, LookupError, ValueError):
        return None
    if root.tag.rpartition("}")[2] != "NonRealTimeMeta":
        return None
    items = {e.get("name"): (e.get("value") or "").lower() for e in root.iter() if e.get("name")}
    return _SONY_XML_NAMES.get(
        (items.get("CaptureGammaEquation", ""), items.get("CaptureColorPrimaries", ""))
    )


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------


def _open_capture(path: Path) -> Any:
    import cv2

    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise MovieError(f"Cannot open movie {path.name} (unknown or unsupported codec)")
    return cap


def _fourcc_str(v: float) -> str:
    try:
        raw = int(v).to_bytes(4, "little")
    except (OverflowError, ValueError):
        return ""
    s = "".join(chr(b) if 32 <= b < 127 else "" for b in raw)
    return s.strip()


def _bit_depth_from_pixfmt(v: float) -> int | None:
    """FFmpeg raw pixel-format tags carry the depth in their last byte for
    high bit-depth formats (`Y2\\x0a\\x0a` = 4:2:2 10-bit)."""
    try:
        raw = int(v).to_bytes(4, "little")
    except (OverflowError, ValueError):
        return None
    if int(v) == 0:
        return None
    return int(raw[3]) if 8 < raw[3] <= 16 else 8


_CODEC_NAMES = {
    "apco": "ProRes 422 Proxy",
    "apcs": "ProRes 422 LT",
    "apcn": "ProRes 422",
    "apch": "ProRes 422 HQ",
    "ap4h": "ProRes 4444",
    "ap4x": "ProRes 4444 XQ",
    "avc1": "H.264",
    "h264": "H.264",
    "hvc1": "H.265",
    "hev1": "H.265",
    "AVdn": "DNxHD",
    "AVdh": "DNxHR",
    "mp4v": "MPEG-4",
    "jpeg": "Photo-JPEG",
    "mjpg": "Motion JPEG",
    "av01": "AV1",
    "vp09": "VP9",
}


def probe_movie(path: Path | str) -> MovieInfo:
    """Frames, rate, size, codec, timecode and colour tags of a movie."""
    import cv2

    path = Path(path)
    cap = _open_capture(path)
    try:
        fourcc = _fourcc_str(cap.get(cv2.CAP_PROP_FOURCC))
        pixfmt = (
            cap.get(cv2.CAP_PROP_CODEC_PIXEL_FORMAT)
            if hasattr(cv2, "CAP_PROP_CODEC_PIXEL_FORMAT")
            else 0
        )
        info = MovieInfo(
            path=str(path),
            frames=int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)),
            fps=float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            codec=_CODEC_NAMES.get(fourcc, fourcc),
            source_bit_depth=_bit_depth_from_pixfmt(pixfmt),
            has_alpha=fourcc in ("ap4h", "ap4x"),
        )
    finally:
        cap.release()
    try:
        with path.open("rb") as fh:
            _read_iso_boxes(fh, info)
    except (OSError, struct.error, ValueError):
        pass  # not an ISO/QuickTime file, or a damaged one: no timecode / tags
    return info


# --- QuickTime / ISO-BMFF boxes: just enough for `tmcd` and `colr` ---------

_CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf"}


def _boxes(fh: BinaryIO, start: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    pos = start
    while pos + 8 <= end:
        fh.seek(pos)
        hdr = fh.read(8)
        if len(hdr) < 8:
            return
        size, kind = struct.unpack(">I4s", hdr)
        head = 8
        if size == 1:
            size = struct.unpack(">Q", fh.read(8))[0]
            head = 16
        elif size == 0:
            size = end - pos
        if size < head:
            return
        yield kind, pos + head, pos + size
        pos += size


def _find(fh: BinaryIO, start: int, end: int, kind: bytes) -> tuple[int, int] | None:
    for k, a, b in _boxes(fh, start, end):
        if k == kind:
            return a, b
    return None


def _read_iso_boxes(fh: BinaryIO, info: MovieInfo) -> None:
    fh.seek(0, 2)
    size = fh.tell()
    moov = _find(fh, 0, size, b"moov")
    if moov is None:
        return
    for kind, a, b in _boxes(fh, *moov):
        if kind != b"trak":
            continue
        mdia = _find(fh, a, b, b"mdia")
        if mdia is None:
            continue
        hdlr = _find(fh, *mdia, b"hdlr")
        if hdlr is None:
            continue
        fh.seek(hdlr[0] + 8)
        handler = fh.read(4)
        minf = _find(fh, *mdia, b"minf")
        stbl = _find(fh, *minf, b"stbl") if minf else None
        stsd = _find(fh, *stbl, b"stsd") if stbl else None
        if stsd is None or stbl is None:
            continue
        # stsd: version/flags(4) + entry count(4), then the first entry.
        entry_start = stsd[0] + 8
        fh.seek(entry_start)
        esize, etype = struct.unpack(">I4s", fh.read(8))
        if handler == b"vide":
            # Visual sample entry: 8 header + 8 + 70 fixed bytes, then boxes.
            for k, ca, _cb in _boxes(fh, entry_start + 86, entry_start + esize):
                if k == b"colr":
                    fh.seek(ca)
                    ctype = fh.read(4)
                    if ctype in (b"nclc", b"nclx"):
                        p, t, m = struct.unpack(">HHH", fh.read(6))
                        info.colour_primaries, info.colour_transfer, info.colour_matrix = p, t, m
        elif handler == b"tmcd" and etype == b"tmcd":
            # reserved(6) dref(2) reserved(4) flags(4) timescale(4)
            # frameDuration(4) numberOfFrames(1)
            fh.seek(entry_start + 8 + 6 + 2 + 4)
            flags, timescale, frame_dur, nframes = struct.unpack(">IIIB", fh.read(13))
            counter = _first_sample_u32(fh, *stbl)
            if counter is None or nframes == 0:
                continue
            drop = bool(flags & 0x1)
            info.tc_rate = int(nframes)
            info.tc_drop_frame = drop
            info.timecode = frames_to_timecode(counter, int(nframes), drop)


def _first_sample_u32(fh: BinaryIO, start: int, end: int) -> int | None:
    stco = _find(fh, start, end, b"stco")
    co64 = _find(fh, start, end, b"co64")
    if stco is not None:
        fh.seek(stco[0] + 8)
        offset = struct.unpack(">I", fh.read(4))[0]
    elif co64 is not None:
        fh.seek(co64[0] + 8)
        offset = struct.unpack(">Q", fh.read(8))[0]
    else:
        return None
    fh.seek(offset)
    data = fh.read(4)
    return struct.unpack(">I", data)[0] if len(data) == 4 else None


def frames_to_timecode(frames: int, rate: int, drop_frame: bool = False) -> str:
    """Frame counter -> `HH:MM:SS:FF` (`HH:MM:SS;FF` for drop frame)."""
    if drop_frame and rate in (30, 60):
        drop = 2 if rate == 30 else 4
        per_10min = rate * 600 - drop * 9
        per_min = rate * 60 - drop
        d, m = divmod(frames, per_10min)
        if m > drop:
            frames += drop * 9 * d + drop * ((m - drop) // per_min)
        else:
            frames += drop * 9 * d
    ff = frames % rate
    s = frames // rate
    sep = ";" if drop_frame else ":"
    return f"{(s // 3600) % 24:02d}:{(s // 60) % 60:02d}:{s % 60:02d}{sep}{ff:02d}"


def timecode_to_frames(tc: str, rate: int) -> int:
    """`HH:MM:SS:FF` -> frame counter (non-drop)."""
    hh, mm, ss, ff = (int(x) for x in tc.replace(";", ":").split(":"))
    return ((hh * 60 + mm) * 60 + ss) * rate + ff


# ---------------------------------------------------------------------------
# Convert
# ---------------------------------------------------------------------------


def sidecar_path(folder: Path, stem: str) -> Path:
    return Path(folder) / f"{stem}{SIDECAR_SUFFIX}"


def frame_pattern(stem: str) -> str:
    return f"{stem}.####.png"


def _source_stamp(movie: Path) -> dict[str, Any]:
    st = movie.stat()
    return {"path": str(movie.resolve()), "size": st.st_size, "mtime": int(st.st_mtime)}


def read_sidecar(folder: Path) -> dict[str, Any] | None:
    """The `<name>.movie.json` of a converted-movie folder, if there is one."""
    try:
        hits = sorted(Path(folder).glob(f"*{SIDECAR_SUFFIX}"))
    except OSError:
        return None
    for p in hits:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("kind") == "laov-movie-frames":
            return data
    return None


def _probe_levels(movie: Path, full_range: bool) -> _Levels:
    if not full_range:
        return _Levels("unknown", "video", False, 8, "range check turned off")
    from live_action_aov.io import movie_libav

    try:
        found = movie_libav.probe_levels(movie)
    except (movie_libav.LibavError, movie_libav.LibavUnavailableError) as e:
        return _Levels("unknown", "video", False, 8, str(e))
    tag = found.range_tag or "none"
    if found.opencv_misses_full_range:
        return _Levels(tag, "full", True, found.bit_depth)
    # What the OpenCV decoder does with it: `yuvj` and RGB are full range.
    video = found.pix_fmt.startswith("yuv") and not found.pix_fmt.startswith("yuvj")
    return _Levels(tag, "video" if video else "full", False, 8)


def _load_sidecar(folder: Path, stem: str) -> dict[str, Any] | None:
    try:
        data = json.loads(sidecar_path(folder, stem).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _folder_for(movie: Path, dest: Path, stem: str, version: int) -> tuple[Path, Path | None]:
    """Where a conversion of this kind goes, and the older folder of this very
    movie it replaces.

    `dest`, unless that holds frames of the same movie name made with other
    levels: those stay as they are and the new ones go to `<dest>_v002`, ...
    """
    folder, older, n = dest, None, 1
    while (data := _load_sidecar(folder, stem)) is not None and data.get("version") != version:
        if data.get("source") == _source_stamp(movie):
            older = older or folder
        n += 1
        folder = dest.with_name(f"{dest.name}_v{n:03d}")
    return folder, older


def _existing_conversion(movie: Path, dest: Path, stem: str, version: int) -> ConvertedMovie | None:
    data = _load_sidecar(dest, stem)
    if data is None:
        return None
    if data.get("version") != version or data.get("source") != _source_stamp(movie):
        return None
    first, last = data["frame_range"]
    pattern = data["pattern"]
    for f in range(first, last + 1):
        if not (dest / pattern.replace("####", f"{f:04d}")).is_file():
            return None
    info = MovieInfo(**data["movie"])
    return ConvertedMovie(dest, pattern, (first, last), info, reused=True)


def _frames_opencv(movie: Path) -> Generator[np.ndarray, None, None]:
    """Every frame as uint16 RGB (8-bit codes x 257)."""
    import numpy as np

    cap = _open_capture(movie)
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                return
            rgb = bgr[..., ::-1] if bgr.ndim == 3 else bgr
            if rgb.dtype == np.uint8:
                px = rgb.astype(np.uint16) * 257  # 0..255 -> 0..65535, exact
            else:
                px = rgb.astype(np.uint16)
            yield np.ascontiguousarray(px)
    finally:
        cap.release()


def _frames_full_range(movie: Path, info: MovieInfo) -> Generator[np.ndarray, None, None]:
    """Every frame as uint16 RGB with full-range levels, the same way up as
    the OpenCV decoder gives it."""
    import cv2
    import numpy as np

    from live_action_aov.io.movie_libav import LibavError, decode_full_range

    cap = _open_capture(movie)
    try:
        # Some OpenCV builds turn the picture upright, some only report it.
        applied = bool(cap.get(cv2.CAP_PROP_ORIENTATION_AUTO))
        turn = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0) % 360 if applied else 0
    finally:
        cap.release()
    quarter_turns = {90: 3, 180: 2, 270: 1}.get(turn, 0)  # np.rot90 turns left
    try:
        for rgb in decode_full_range(movie):
            px = np.ascontiguousarray(np.rot90(rgb, quarter_turns)) if quarter_turns else rgb
            if px.shape[:2] != (info.height, info.width):
                raise MovieError(f"{movie.name}: the picture size changes inside the movie")
            yield px
    except LibavError as e:
        raise MovieError(f"Cannot decode {movie.name}: {e}") from None


def convert_movie(
    movie: Path | str,
    dest: Path | str,
    *,
    first_frame: int = MOVIE_FIRST_FRAME,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    compression_level: int = 1,
    full_range: bool = True,
) -> ConvertedMovie:
    """Decode `movie` into `dest/<name>.####.png` (16-bit), once.

    A second call with the same unchanged movie reuses the frames (checked
    through `<name>.movie.json`: source path, size and date). `progress(i, n)`
    is called per frame; `cancelled()` returning True stops the conversion
    and removes nothing already written (a later call starts over).

    Full-range movies come out with the right levels and their full bit depth;
    `full_range=False` ignores the range tag, as 0.13.0 did. When `dest` holds
    frames that 0.13.0 made of such a movie, they are not touched: the new
    frames go to `<dest>_v002` (see the returned `folder` and
    `wrong_levels_folder`).
    """
    import OpenImageIO as oiio

    movie = Path(movie)
    dest = Path(dest)
    stem = movie.stem
    levels = _probe_levels(movie, full_range)
    if full_range and levels.range_found == "unknown":
        # Converted on a machine that could read the range: nothing to redo.
        done = _existing_conversion(movie, dest, stem, _SIDECAR_VERSION_FULL_RANGE)
        if done is not None:
            done.levels = "full range, converted before"
            return done
    dest, older = _folder_for(movie, dest, stem, levels.version)
    if not levels.accurate:
        older = None  # nothing wrong with full-range frames of another run
    _log.log(
        logging.WARNING if levels.range_found == "unknown" and full_range else logging.INFO,
        "Movie levels of %s: %s",
        movie.name,
        levels.label,
    )
    if older is not None:
        _log.warning(
            "%s was converted before with wrong levels. Those frames are kept in %s; use %s.",
            movie.name,
            older,
            dest,
        )
    reuse = _existing_conversion(movie, dest, stem, levels.version)
    if reuse is not None:
        reuse.levels, reuse.wrong_levels_folder = levels.label, older
        return reuse

    info = probe_movie(movie)
    decoder = DECODER_NAME
    if levels.accurate:
        from live_action_aov.io import movie_libav

        decoder = movie_libav.DECODER_NAME
    dest.mkdir(parents=True, exist_ok=True)
    pattern = frame_pattern(stem)
    colour = colourspace_from_tags(info)
    # The camera's own file only speaks where the movie's tags say nothing.
    camera = colourspace_from_camera_file(movie) if colour is None else None
    tc_start = (
        timecode_to_frames(info.timecode, info.tc_rate)
        if info.timecode and info.tc_rate and not info.tc_drop_frame
        else None
    )
    fps_attr = info.fps_label

    n_expected = max(info.frames, 1)
    written = 0
    frames = _frames_full_range(movie, info) if levels.accurate else _frames_opencv(movie)
    try:
        while True:
            if cancelled is not None and cancelled():
                raise MovieCancelledError(f"Conversion of {movie.name} cancelled")
            px = next(frames, None)
            if px is None:
                break
            frame = first_frame + written
            h, w = px.shape[:2]
            ch = 1 if px.ndim == 2 else px.shape[2]
            spec = oiio.ImageSpec(w, h, ch, oiio.UINT16)
            spec.attribute("png:compressionLevel", int(compression_level))
            spec.attribute("Software", "LiveActionAOV movie import")
            spec.attribute("laov:source_movie", str(movie))
            spec.attribute("laov:movie_colour_tags", colour_tags_label(info))
            spec.attribute("laov:movie_colorspace", colour or camera or "")
            if camera:
                spec.attribute("laov:movie_colorspace_from", "camera file")
            spec.attribute("laov:decoder", decoder)
            if levels.accurate:
                spec.attribute("laov:movie_levels", levels.label)
            spec.attribute("FramesPerSecond", fps_attr)
            if tc_start is not None and info.tc_rate:
                spec.attribute("timecode", frames_to_timecode(tc_start + written, info.tc_rate))
            out_path = dest / pattern.replace("####", f"{frame:04d}")
            out = oiio.ImageOutput.create(str(out_path))
            if out is None or not out.open(str(out_path), spec):
                raise MovieError(f"Cannot write {out_path} ({oiio.geterror()})")
            try:
                if not out.write_image(px):
                    raise MovieError(f"Cannot write {out_path} ({out.geterror()})")
            finally:
                out.close()
            written += 1
            if progress is not None:
                progress(written, n_expected)
    finally:
        frames.close()
    if written == 0:
        raise MovieError(f"No frames could be decoded from {movie.name}")
    info.frames = written
    frame_range = (first_frame, first_frame + written - 1)
    data = {
        "kind": "laov-movie-frames",
        "version": levels.version,
        "source": _source_stamp(movie),
        "pattern": pattern,
        "frame_range": list(frame_range),
        "intermediate": "PNG 16-bit, pixels as decoded (no colour change)",
        "decoder": decoder,
        "levels": levels.as_json(),
        "colorspace_from_tags": colour,
        "colorspace_from_camera_file": camera,
        "colour_tags": colour_tags_label(info),
        "movie": asdict(info),
    }
    sidecar_path(dest, stem).write_text(json.dumps(data, indent=2), encoding="utf-8")
    return ConvertedMovie(
        dest, pattern, frame_range, info, levels=levels.label, wrong_levels_folder=older
    )


def movie_shot_root(movie: Path) -> Path:
    """Where a movie shot's folder goes by default: next to the movie,
    `<movie dir>/<name>_utility/` (the same rule as a plate folder)."""
    movie = Path(movie)
    return movie.parent / f"{movie.stem}_utility"


__all__ = [
    "DECODER_NAME",
    "MOVIE_FIRST_FRAME",
    "SOURCE_DIR",
    "ConvertedMovie",
    "MovieCancelledError",
    "MovieError",
    "MovieInfo",
    "colour_tags_label",
    "colourspace_from_camera_file",
    "colourspace_from_tags",
    "convert_movie",
    "frame_pattern",
    "frames_to_timecode",
    "movie_shot_root",
    "probe_movie",
    "read_sidecar",
    "timecode_to_frames",
]
