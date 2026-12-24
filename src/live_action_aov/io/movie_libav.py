# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Range-aware 16-bit movie decoding with the FFmpeg libraries PySide6 ships.

`cv2.VideoCapture` has no control over the video range and hands over 8 bits.
PySide6 (already a dependency, for the GUI) carries its own FFmpeg as shared
libraries: an LGPL-2.1-or-later build without GPL parts. This module calls
their public C API through `ctypes`; nothing is bundled, linked or downloaded.
No Qt code is imported, so it also works without a display.

What it depends on: the library major versions in `_SUPPORTED`. FFmpeg keeps
struct layouts within a major version, and the few fields read here (`_OFF_*`)
sit at the start of their structs. Any other version is refused
(`LibavUnavailableError`) and the caller keeps the OpenCV decoder: after a
PySide6 upgrade, check the offsets and add the new versions to `_SUPPORTED`.
"""

from __future__ import annotations

import ctypes as C
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

DECODER_NAME = "FFmpeg (LGPL-2.1 build bundled with PySide6)"

#: Library -> major versions whose struct layouts below are checked.
_SUPPORTED = {
    "avutil": (59,),
    "swresample": (5,),
    "avcodec": (61,),
    "avformat": (61,),
    "swscale": (8,),
}

_OFF_FORMAT_NB_STREAMS = 44  # AVFormatContext.nb_streams
_OFF_FORMAT_STREAMS = 48  # AVFormatContext.streams
_OFF_STREAM_CODECPAR = 16  # AVStream.codecpar
_OFF_PACKET_STREAM = 36  # AVPacket.stream_index
_OFF_FRAME_LINESIZE = 64  # AVFrame.linesize (AVFrame.data is at 0)
_OFF_FRAME_WIDTH = 104
_OFF_FRAME_HEIGHT = 108
_OFF_FRAME_FORMAT = 116

_AVMEDIA_TYPE_VIDEO = 0
_AVCOL_RANGE = {1: "video", 2: "full"}
_SWS_CS_DEFAULT = 5  # BT.601, what the OpenCV decoder uses for every movie
_SWS_FLAGS = 0x4 | 0x40000 | 0x2000  # bicubic, accurate rounding, full chroma


class LibavUnavailableError(RuntimeError):
    """PySide6's FFmpeg is missing, or a version this module does not know."""


class LibavError(RuntimeError):
    """The movie cannot be opened or decoded."""


@dataclass(frozen=True)
class StreamLevels:
    """How the video stream stores its levels."""

    pix_fmt: str
    bit_depth: int
    range_tag: str | None  # "full", "video", None = no tag

    @property
    def opencv_misses_full_range(self) -> bool:
        """Full-range YUV that OpenCV expands as if it were video range. The
        `yuvj` formats (8-bit H.264, H.265, Motion JPEG) carry the range in
        their name and come out right there."""
        return (
            self.range_tag == "full"
            and self.pix_fmt.startswith("yuv")
            and not self.pix_fmt.startswith("yuvj")
        )


def _bit_depth(pix_fmt: str) -> int:
    m = re.search(r"p(\d{1,2})(?:le|be)$", pix_fmt)
    return int(m.group(1)) if m else 8


def _library_file(folder: Path, name: str, major: int) -> Path | None:
    if sys.platform == "win32":
        p = folder / f"{name}-{major}.dll"
    elif sys.platform == "darwin":
        p = folder / "Qt" / "lib" / f"lib{name}.{major}.dylib"
    else:
        p = folder / "Qt" / "lib" / f"lib{name}.so.{major}"
    return p if p.is_file() else None


class _Api:
    """The FFmpeg functions used here, with their C signatures."""

    def __init__(self, libs: dict[str, C.CDLL]) -> None:
        p, i, s = C.c_void_p, C.c_int, C.c_char_p
        pp = C.POINTER(C.c_void_p)

        def f(lib: str, name: str, res: Any, *args: Any) -> Any:
            fn = getattr(libs[lib], name)
            fn.restype, fn.argtypes = res, list(args)
            return fn

        self.strerror = f("avutil", "av_strerror", i, i, s, C.c_size_t)
        self.log_level = f("avutil", "av_log_set_level", None, i)
        self.frame_alloc = f("avutil", "av_frame_alloc", p)
        self.frame_free = f("avutil", "av_frame_free", None, pp)
        self.opt_set = f("avutil", "av_opt_set", i, p, s, s, i)
        self.opt_get_int = f("avutil", "av_opt_get_int", i, p, s, i, C.POINTER(C.c_int64))
        self.pix_fmt_name = f("avutil", "av_get_pix_fmt_name", s, i)
        self.pix_fmt = f("avutil", "av_get_pix_fmt", i, s)
        self.open_input = f("avformat", "avformat_open_input", i, pp, s, p, p)
        self.close_input = f("avformat", "avformat_close_input", None, pp)
        self.find_stream_info = f("avformat", "avformat_find_stream_info", i, p, p)
        self.best_stream = f("avformat", "av_find_best_stream", i, p, i, i, i, pp, i)
        self.read_frame = f("avformat", "av_read_frame", i, p, p)
        self.context_alloc = f("avcodec", "avcodec_alloc_context3", p, p)
        self.context_free = f("avcodec", "avcodec_free_context", None, pp)
        self.context_params = f("avcodec", "avcodec_parameters_to_context", i, p, p)
        self.codec_open = f("avcodec", "avcodec_open2", i, p, p, p)
        self.send_packet = f("avcodec", "avcodec_send_packet", i, p, p)
        self.receive_frame = f("avcodec", "avcodec_receive_frame", i, p, p)
        self.packet_alloc = f("avcodec", "av_packet_alloc", p)
        self.packet_free = f("avcodec", "av_packet_free", None, pp)
        self.packet_unref = f("avcodec", "av_packet_unref", None, p)
        self.opt_set_int = f("avutil", "av_opt_set_int", i, p, s, C.c_int64, i)
        self.sws_alloc = f("swscale", "sws_alloc_context", p)
        self.sws_init = f("swscale", "sws_init_context", i, p, p, p)
        self.sws_free = f("swscale", "sws_freeContext", None, p)
        self.sws_coefficients = f("swscale", "sws_getCoefficients", p, i)
        self.sws_details = f("swscale", "sws_setColorspaceDetails", i, p, p, i, p, i, i, i, i)
        self.sws_scale = f("swscale", "sws_scale", i, p, p, p, i, i, p, p)

    def error(self, code: int) -> str:
        buf = C.create_string_buffer(256)
        self.strerror(code, buf, 256)
        return buf.value.decode("utf-8", "replace") or f"error {code}"


@lru_cache(maxsize=1)
def _api() -> _Api:
    import importlib.util

    if C.sizeof(C.c_void_p) != 8:
        raise LibavUnavailableError("needs 64-bit Python")
    spec = importlib.util.find_spec("PySide6")
    if spec is None or not spec.origin:
        raise LibavUnavailableError("PySide6 is not installed")
    folder = Path(spec.origin).parent
    libs: dict[str, C.CDLL] = {}
    for name, majors in _SUPPORTED.items():  # in dependency order
        path = next((q for m in majors if (q := _library_file(folder, name, m))), None)
        if path is None:
            raise LibavUnavailableError(f"PySide6 has no {name} library of a known version")
        try:
            libs[name] = C.CDLL(str(path))
        except OSError as e:
            raise LibavUnavailableError(f"cannot load {path.name}: {e}") from None
        version = getattr(libs[name], f"{name}_version")
        version.restype = C.c_uint
        if version() >> 16 not in majors:
            raise LibavUnavailableError(f"{path.name} reports an unknown version")
    try:
        api = _Api(libs)
    except AttributeError as e:
        raise LibavUnavailableError(str(e)) from None
    api.log_level(16)  # errors only
    return api


def _i32(base: int, offset: int) -> int:
    return C.c_int32.from_address(base + offset).value


def _ptr(base: int, offset: int) -> int:
    return C.c_void_p.from_address(base + offset).value or 0


class _Decoder:
    """One open movie; use as a context manager."""

    def __init__(self, path: Path) -> None:
        self.api = _api()
        self._format = C.c_void_p()
        self._context = C.c_void_p()
        self._sws = C.c_void_p()
        self._sws_key: tuple[int, int, int] | None = None
        self._frame = C.c_void_p(self.api.frame_alloc())
        self._packet = C.c_void_p(self.api.packet_alloc())
        try:
            self._open(path)
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> _Decoder:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.api.sws_free(self._sws)
        self._sws = C.c_void_p()
        self.api.context_free(C.byref(self._context))
        self.api.close_input(C.byref(self._format))
        self.api.frame_free(C.byref(self._frame))
        self.api.packet_free(C.byref(self._packet))

    def _check(self, code: int, what: str) -> int:
        if code < 0:
            raise LibavError(f"{what}: {self.api.error(code)}")
        return code

    def _open(self, path: Path) -> None:
        api = self.api
        self._check(
            api.open_input(C.byref(self._format), str(path).encode("utf-8"), None, None), "open"
        )
        self._check(api.find_stream_info(self._format, None), "read streams")
        codec = C.c_void_p()
        self._stream = self._check(
            api.best_stream(self._format, _AVMEDIA_TYPE_VIDEO, -1, -1, C.byref(codec), 0),
            "find video",
        )
        base = self._format.value or 0
        if not 0 <= self._stream < _i32(base, _OFF_FORMAT_NB_STREAMS):
            raise LibavError("unexpected stream table")
        stream = _ptr(_ptr(base, _OFF_FORMAT_STREAMS), 8 * self._stream)
        self._context = C.c_void_p(api.context_alloc(codec))
        self._check(
            api.context_params(self._context, _ptr(stream, _OFF_STREAM_CODECPAR)), "codec setup"
        )
        api.opt_set(self._context, b"threads", b"auto", 0)
        self._check(api.codec_open(self._context, codec, None), "open codec")

    def _next(self) -> Iterator[int]:
        """Address of each decoded frame, in display order."""
        api = self.api
        draining = False
        while True:
            if api.receive_frame(self._context, self._frame) == 0:
                yield self._frame.value or 0
                continue
            if draining:
                return
            while True:
                if api.read_frame(self._format, self._packet) < 0:
                    api.send_packet(self._context, None)
                    draining = True
                    break
                mine = _i32(self._packet.value or 0, _OFF_PACKET_STREAM) == self._stream
                if mine:  # a damaged packet is skipped, like OpenCV does
                    api.send_packet(self._context, self._packet)
                api.packet_unref(self._packet)
                if mine:
                    break

    def levels(self) -> StreamLevels:
        """Decodes the first frame: some codecs only state their range there."""
        frame = next(self._next(), None)
        if frame is None:
            raise LibavError("no frame could be decoded")
        value = C.c_int64(0)
        self._check(
            self.api.opt_get_int(self._context, b"color_range", 0, C.byref(value)), "read range"
        )
        name = (self.api.pix_fmt_name(_i32(frame, _OFF_FRAME_FORMAT)) or b"").decode()
        return StreamLevels(name, _bit_depth(name), _AVCOL_RANGE.get(value.value))

    def full_range_rgb(self) -> Iterator[np.ndarray]:
        import numpy as np

        api = self.api
        lut: np.ndarray | None = None
        for frame in self._next():
            w, h = _i32(frame, _OFF_FRAME_WIDTH), _i32(frame, _OFF_FRAME_HEIGHT)
            fmt = _i32(frame, _OFF_FRAME_FORMAT)
            if self._sws_key != (w, h, fmt):
                api.sws_free(self._sws)
                self._sws = C.c_void_p(api.sws_alloc())
                rgb = api.pix_fmt(b"rgb48le" if sys.byteorder == "little" else b"rgb48be")
                options = {
                    b"srcw": w,
                    b"srch": h,
                    b"src_format": fmt,
                    b"dstw": w,
                    b"dsth": h,
                    b"dst_format": rgb,
                    b"sws_flags": _SWS_FLAGS,
                    # Colour samples sit on the left pixel of each pair (the
                    # rule for H.264 / H.265 / VP9), not between the two.
                    b"src_h_chr_pos": 0,
                }
                for key, value in options.items():
                    self._check(api.opt_set_int(self._sws, key, value, 0), key.decode())
                self._check(api.sws_init(self._sws, None, None), "unsupported pixel format")
                table = api.sws_coefficients(_SWS_CS_DEFAULT)
                one = 1 << 16
                self._check(
                    api.sws_details(self._sws, table, 1, table, 1, 0, one, one), "set full range"
                )
                self._sws_key = (w, h, fmt)
                # swscale shifts codes up to 16 bits, so white stops short of
                # 65535; spread them over the whole range.
                bits = _bit_depth((api.pix_fmt_name(fmt) or b"").decode())
                white = ((1 << bits) - 1) << (16 - bits)
                codes = np.arange(65536, dtype=np.float64) * 65535.0 / white
                lut = np.minimum(np.rint(codes), 65535).astype(np.uint16)
            out = np.empty((h, w, 3), np.uint16)
            planes = (C.c_void_p * 4)(out.ctypes.data)
            strides = (C.c_int * 4)(out.strides[0])
            api.sws_scale(self._sws, frame, frame + _OFF_FRAME_LINESIZE, 0, h, planes, strides)
            assert lut is not None
            yield lut[out]


def probe_levels(path: Path | str) -> StreamLevels:
    """Pixel format, bit depth and range tag of the movie's video stream."""
    with _Decoder(Path(path)) as d:
        return d.levels()


def decode_full_range(path: Path | str) -> Iterator[np.ndarray]:
    """Every frame as (h, w, 3) uint16 RGB, the source read as full range:
    code 0 becomes 0 and the highest code becomes 65535."""
    with _Decoder(Path(path)) as d:
        yield from d.full_range_rgb()


__all__ = [
    "DECODER_NAME",
    "LibavError",
    "LibavUnavailableError",
    "StreamLevels",
    "decode_full_range",
    "probe_levels",
]
