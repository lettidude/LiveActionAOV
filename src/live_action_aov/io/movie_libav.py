# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Movie decoding with the right range, colour matrix and bit depth, by the
FFmpeg libraries PySide6 ships.

`cv2.VideoCapture` has no control over the video range or the colour matrix
(it uses BT.601 for every movie) and hands over 8 bits.
PySide6 (already a dependency, for the GUI) carries its own FFmpeg as shared
libraries: an LGPL-2.1-or-later build without GPL parts. This module calls
their public C API through `ctypes`; nothing is bundled, linked or downloaded.
No Qt code is imported, so it also works without a display.

What it depends on: the library major versions in `_SUPPORTED`. FFmpeg keeps
struct layouts within a major version, so the few fields read here (`_OFF_*`)
stay where they are. Any other version is refused
(`LibavUnavailableError`) and the caller keeps the OpenCV decoder: after a
PySide6 upgrade, check the offsets and add the new versions to `_SUPPORTED`.
"""

from __future__ import annotations

import ctypes as C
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
_OFF_FRAME_RANGE = 296
_OFF_FRAME_MATRIX = 308
_OFF_FRAME_CHROMA = 312  # chroma_location

_AVMEDIA_TYPE_VIDEO = 0
_MATRIX_UNSPECIFIED = 2
_AVCOL_RANGE = {1: "video", 2: "full"}
_SWS_FLAGS = 0x4 | 0x40000 | 0x2000  # bicubic, accurate rounding, full chroma
_CHROMA_CENTRE, _CHROMA_TOP_LEFT = 2, 3  # AVChromaLocation

_OFF_DESC_COMPONENTS = 8  # AVPixFmtDescriptor.nb_components
_OFF_DESC_CHROMA_W = 9  # AVPixFmtDescriptor.log2_chroma_w
_OFF_DESC_FLAGS = 16  # AVPixFmtDescriptor.flags
_OFF_DESC_STEP = 28  # AVPixFmtDescriptor.comp[0].step
_OFF_DESC_DEPTH = 40  # AVPixFmtDescriptor.comp[0].depth
_FLAG_RGB = 1 << 5
_FLAG_ALPHA = 1 << 7
#: Palette, bitstream, Bayer, float and XYZ formats: left to OpenCV.
_FLAGS_OTHER = (1 << 1) | (1 << 2) | (1 << 8) | (1 << 9) | (1 << 10)

#: ISO/IEC 23091-2 matrix code -> (name, FFmpeg's table of coefficients).
MATRICES = {
    1: ("BT.709", 1),
    5: ("BT.601", 5),
    6: ("BT.601", 5),
    9: ("BT.2020", 9),
}


class LibavUnavailableError(RuntimeError):
    """PySide6's FFmpeg is missing, or a version this module does not know."""


class LibavError(RuntimeError):
    """The movie cannot be opened or decoded."""


@dataclass(frozen=True)
class StreamFormat:
    """How the video stream stores its picture."""

    pix_fmt: str
    kind: str  # "yuv", "rgb", "other" (grey, palette, ...)
    bit_depth: int
    has_alpha: bool
    range_tag: str | None  # "full", "video", None = no tag
    matrix_tag: int | None  # ISO/IEC 23091-2 code, None = no tag
    chroma_place: int = 0  # AVChromaLocation, 0 = not stated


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
        self.pix_fmt_desc = f("avutil", "av_pix_fmt_desc_get", p, i)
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

    def __init__(self, path: Path, threads: bytes = b"auto") -> None:
        self.api = _api()
        self._format = C.c_void_p()
        self._context = C.c_void_p()
        self._sws = C.c_void_p()
        self._sws_key: tuple[int, int, int] | None = None
        self._frame = C.c_void_p(self.api.frame_alloc())
        self._packet = C.c_void_p(self.api.packet_alloc())
        try:
            self._open(path, threads)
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

    def _open(self, path: Path, threads: bytes) -> None:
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
        api.opt_set(self._context, b"threads", threads, 0)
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

    def _option(self, name: bytes) -> int:
        value = C.c_int64(0)
        self._check(self.api.opt_get_int(self._context, name, 0, C.byref(value)), name.decode())
        return value.value

    def _pix_fmt(self, fmt: int) -> tuple[str, str, int, bool]:
        """(name, kind, bit depth, has alpha) of a pixel format."""
        name = (self.api.pix_fmt_name(fmt) or b"").decode()
        desc = self.api.pix_fmt_desc(fmt)
        if not desc:
            raise LibavError("unknown pixel format")
        flags = C.c_uint64.from_address(desc + _OFF_DESC_FLAGS).value
        colours = C.c_uint8.from_address(desc + _OFF_DESC_COMPONENTS).value - bool(
            flags & _FLAG_ALPHA
        )
        if flags & _FLAGS_OTHER or colours < 3:
            kind = "other"
        else:
            kind = "rgb" if flags & _FLAG_RGB else "yuv"
        return name, kind, _i32(desc, _OFF_DESC_DEPTH), bool(flags & _FLAG_ALPHA)

    def _even_luma(self, frame: int, w: int, h: int, fmt: int) -> np.ndarray | None:
        """The luma plane with its last column / row repeated, when the size is
        odd and pixels share colour samples in that direction; else None.
        swscale would stretch the colour over an odd size."""
        import numpy as np

        desc = self.api.pix_fmt_desc(fmt)
        shared_w, shared_h = (
            C.c_uint8.from_address(desc + _OFF_DESC_CHROMA_W + i).value for i in (0, 1)
        )
        pad = (h % 2 if shared_h == 1 else 0, w % 2 if shared_w == 1 else 0)
        size = 1 if _i32(desc, _OFF_DESC_DEPTH) <= 8 else 2
        planar = _i32(desc, _OFF_DESC_STEP) == size
        stride = _i32(frame, _OFF_FRAME_LINESIZE)
        if pad == (0, 0) or not planar or stride < w * size:
            return None
        raw = (C.c_uint8 * (stride * (h - 1) + w * size)).from_address(_ptr(frame, 0))
        dtype = np.uint8 if size == 1 else np.uint16
        luma: np.ndarray = np.ndarray((h, w), dtype, memoryview(raw), strides=(stride, size))
        return np.pad(luma, ((0, pad[0]), (0, pad[1])), mode="edge")

    def stream_format(self) -> StreamFormat:
        """Decodes the first frame: some codecs only state their tags there."""
        frame = next(self._next(), None)
        if frame is None:
            raise LibavError("no frame could be decoded")
        name, kind, depth, alpha = self._pix_fmt(_i32(frame, _OFF_FRAME_FORMAT))
        # The frame's own tags, then the stream's (ProRes only has the former).
        matrix = _i32(frame, _OFF_FRAME_MATRIX)
        if matrix == _MATRIX_UNSPECIFIED:
            matrix = self._option(b"colorspace")
        range_tag = _AVCOL_RANGE.get(_i32(frame, _OFF_FRAME_RANGE) or self._option(b"color_range"))
        if name.startswith("yuvj"):  # full range by name
            range_tag = "full"
        return StreamFormat(
            name,
            kind,
            depth,
            alpha,
            range_tag,
            None if matrix == _MATRIX_UNSPECIFIED else matrix,
            _i32(frame, _OFF_FRAME_CHROMA) or self._option(b"chroma_sample_location"),
        )

    def _set_up_rgb(
        self, w: int, h: int, fmt: int, matrix: int, full: bool, place: int
    ) -> np.ndarray | None:
        """Prepare swscale for this frame format. Returns the table that puts
        its 16-bit output on 0..65535, or None when the output is 8-bit."""
        import numpy as np

        api = self.api
        _, kind, depth, _ = self._pix_fmt(fmt)
        deep = depth > 8
        native = "le" if sys.byteorder == "little" else "be"
        options = {
            b"srcw": w,
            b"srch": h,
            b"src_format": fmt,
            b"dstw": w,
            b"dsth": h,
            b"dst_format": api.pix_fmt(f"rgb48{native}".encode() if deep else b"rgb24"),
            b"sws_flags": _SWS_FLAGS,
        }
        # Shared colour samples sit on the left pixel of each pair (the rule
        # for H.264, H.265, ProRes, ...) unless the movie says otherwise.
        # swscale would place them in the middle.
        if place != _CHROMA_CENTRE:
            options[b"src_h_chr_pos"] = 0
        if place == _CHROMA_TOP_LEFT:
            options[b"src_v_chr_pos"] = 0
        api.sws_free(self._sws)
        self._sws = C.c_void_p(api.sws_alloc())
        for key, value in options.items():
            self._check(api.opt_set_int(self._sws, key, value, 0), key.decode())
        self._check(api.sws_init(self._sws, None, None), "unsupported pixel format")
        if kind == "yuv":
            table = api.sws_coefficients(MATRICES[matrix][1])
            one = 1 << 16
            self._check(
                api.sws_details(self._sws, table, int(full), table, 1, 0, one, one),
                "set range and matrix",
            )
        if not deep:
            return None
        # Where swscale puts white in 16 bits.
        white = 65535
        if kind == "yuv":
            white = ((1 << depth) - 1) << (16 - depth) if full else 65280
        # Rounded to the movie's own codes (at most half a code): the bits
        # below are interpolation noise and would double the file size.
        top = (1 << depth) - 1
        codes = np.rint(np.arange(65536, dtype=np.float64) * top / white)
        return np.rint(np.minimum(codes, top) * 65535.0 / top).astype(np.uint16)

    def rgb(self, matrix: int, full: bool, place: int) -> Iterator[np.ndarray]:
        import numpy as np

        lut: np.ndarray | None = None
        for frame in self._next():
            w, h = _i32(frame, _OFF_FRAME_WIDTH), _i32(frame, _OFF_FRAME_HEIGHT)
            fmt = _i32(frame, _OFF_FRAME_FORMAT)
            luma = self._even_luma(frame, w, h, fmt)
            th, tw = (h, w) if luma is None else luma.shape
            if self._sws_key != (tw, th, fmt):
                lut = self._set_up_rgb(tw, th, fmt, matrix, full, place)
                self._sws_key = (tw, th, fmt)
            data = (C.c_void_p * 4)(*(_ptr(frame, 8 * i) for i in range(4)))
            sizes = (C.c_int * 4)(*(_i32(frame, _OFF_FRAME_LINESIZE + 4 * i) for i in range(4)))
            if luma is not None:
                data[0], sizes[0] = luma.ctypes.data, luma.strides[0]
            out = np.empty((th, tw, 3), np.uint8 if lut is None else np.uint16)
            planes = (C.c_void_p * 4)(out.ctypes.data)
            strides = (C.c_int * 4)(out.strides[0])
            self.api.sws_scale(self._sws, data, sizes, 0, th, planes, strides)
            out = np.ascontiguousarray(out[:h, :w])
            yield out if lut is None else lut[out]


def probe_format(path: Path | str) -> StreamFormat:
    """Pixel format, bit depth, range tag and matrix tag of the video stream."""
    # One thread: with more, a codec's tags reach the context a frame late.
    with _Decoder(Path(path), b"1") as d:
        return d.stream_format()


def decode_rgb(
    path: Path | str, *, matrix: int, full_range: bool, chroma_place: int = 0
) -> Iterator[np.ndarray]:
    """Every frame as (h, w, 3) RGB: uint8 for 8-bit movies, else uint16.

    `matrix` is a key of `MATRICES`; `full_range` says how the stored levels
    are read; `chroma_place` is `StreamFormat.chroma_place`. Black becomes 0 and white the highest value. Alpha is dropped,
    the colours under it are not changed. RGB movies need neither setting.
    """
    with _Decoder(Path(path)) as d:
        yield from d.rgb(matrix, full_range, chroma_place)


__all__ = [
    "DECODER_NAME",
    "MATRICES",
    "LibavError",
    "LibavUnavailableError",
    "StreamFormat",
    "decode_rgb",
    "probe_format",
]
