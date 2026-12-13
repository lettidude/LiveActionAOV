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

Intermediate: 16-bit PNG.
- lossless for what the decoder delivers (8-bit codes x 257, read back exactly);
- an integer, display-referred container for display-referred video: an EXR
  would claim scene-linear (OpenImageIO stamps every untagged EXR as linear),
  the exact "lying tag" we warn artists about;
- 16 bits leave room for a higher bit-depth decoder later without a format
  change.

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
import struct
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

#: First frame number of a converted movie (the usual VFX start).
MOVIE_FIRST_FRAME = 1001
#: Sub-folder of the shot folder that holds the converted frames.
SOURCE_DIR = "source"
SIDECAR_SUFFIX = ".movie.json"
DECODER_NAME = "FFmpeg (LGPL-2.1 build bundled with opencv-python-headless)"
_SIDECAR_VERSION = 1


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


def _existing_conversion(movie: Path, dest: Path, stem: str) -> ConvertedMovie | None:
    sc = sidecar_path(dest, stem)
    if not sc.is_file():
        return None
    try:
        data = json.loads(sc.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("version") != _SIDECAR_VERSION or data.get("source") != _source_stamp(movie):
        return None
    first, last = data["frame_range"]
    pattern = data["pattern"]
    for f in range(first, last + 1):
        if not (dest / pattern.replace("####", f"{f:04d}")).is_file():
            return None
    info = MovieInfo(**data["movie"])
    return ConvertedMovie(dest, pattern, (first, last), info, reused=True)


def convert_movie(
    movie: Path | str,
    dest: Path | str,
    *,
    first_frame: int = MOVIE_FIRST_FRAME,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    compression_level: int = 1,
) -> ConvertedMovie:
    """Decode `movie` into `dest/<name>.####.png` (16-bit), once.

    A second call with the same unchanged movie reuses the frames (checked
    through `<name>.movie.json`: source path, size and date). `progress(i, n)`
    is called per frame; `cancelled()` returning True stops the conversion
    and removes nothing already written (a later call starts over).
    """
    import numpy as np
    import OpenImageIO as oiio

    movie = Path(movie)
    dest = Path(dest)
    stem = movie.stem
    reuse = _existing_conversion(movie, dest, stem)
    if reuse is not None:
        return reuse

    info = probe_movie(movie)
    dest.mkdir(parents=True, exist_ok=True)
    pattern = frame_pattern(stem)
    colour = colourspace_from_tags(info)
    tc_start = (
        timecode_to_frames(info.timecode, info.tc_rate)
        if info.timecode and info.tc_rate and not info.tc_drop_frame
        else None
    )
    fps_attr = info.fps_label

    cap = _open_capture(movie)
    n_expected = max(info.frames, 1)
    written = 0
    try:
        while True:
            if cancelled is not None and cancelled():
                raise MovieCancelledError(f"Conversion of {movie.name} cancelled")
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            frame = first_frame + written
            rgb = bgr[..., ::-1] if bgr.ndim == 3 else bgr
            if rgb.dtype == np.uint8:
                px = rgb.astype(np.uint16) * 257  # 0..255 -> 0..65535, exact
            else:
                px = rgb.astype(np.uint16)
            px = np.ascontiguousarray(px)
            h, w = px.shape[:2]
            ch = 1 if px.ndim == 2 else px.shape[2]
            spec = oiio.ImageSpec(w, h, ch, oiio.UINT16)
            spec.attribute("png:compressionLevel", int(compression_level))
            spec.attribute("Software", "LiveActionAOV movie import")
            spec.attribute("laov:source_movie", str(movie))
            spec.attribute("laov:movie_colour_tags", colour_tags_label(info))
            spec.attribute("laov:movie_colorspace", colour or "")
            spec.attribute("laov:decoder", DECODER_NAME)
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
        cap.release()
    if written == 0:
        raise MovieError(f"No frames could be decoded from {movie.name}")
    info.frames = written
    frame_range = (first_frame, first_frame + written - 1)
    data = {
        "kind": "laov-movie-frames",
        "version": _SIDECAR_VERSION,
        "source": _source_stamp(movie),
        "pattern": pattern,
        "frame_range": list(frame_range),
        "intermediate": "PNG 16-bit, pixels as decoded (no colour change)",
        "decoder": DECODER_NAME,
        "colorspace_from_tags": colour,
        "colour_tags": colour_tags_label(info),
        "movie": asdict(info),
    }
    sidecar_path(dest, stem).write_text(json.dumps(data, indent=2), encoding="utf-8")
    return ConvertedMovie(dest, pattern, frame_range, info)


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
    "colourspace_from_tags",
    "convert_movie",
    "frame_pattern",
    "frames_to_timecode",
    "movie_shot_root",
    "probe_movie",
    "read_sidecar",
    "timecode_to_frames",
]
