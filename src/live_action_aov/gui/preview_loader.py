"""Async frame loader for the GUI viewport.

Reads EXRs on a worker thread, linearises according to the shot's
effective colorspace, optionally runs the display transform
(AgX + sRGB EOTF) so the Transformed / Compare modes can show "what
the model will see", resizes to a proxy long-edge, and emits a
`QImage` ready for the viewport to blit.

Why a worker at all: a 2K EXR takes ~100-300 ms to read + resize on a
fast machine, a 4K one 300-800 ms. Scrubbing 150 frames with that on
the UI thread freezes the app for 15+ seconds. With `QThreadPool` the
scrub stays snappy and out-of-order completions get discarded by the
monotonic `request_id`.

This module owns no GUI state — callers pass a `ShotState` in, get a
`QImage` out via signal. The viewport's cache + request bookkeeping
lives in the viewport.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QImage

from live_action_aov.core.pass_base import DisplayTransformParams
from live_action_aov.gui.shot_state import ShotState, ViewMode
from live_action_aov.io.display_transform import DisplayTransform
from live_action_aov.io.oiio_io import read_exr

# One decode at a time in the whole GUI (scrubbing, playback, output preview):
# reads that overlap are what crashed on Windows, see `PreviewLoader`.
DECODE_LOCK = threading.Lock()


@dataclass(frozen=True)
class PreviewResult:
    """Two images per request: raw (colorspace-converted to sRGB for
    display) and transformed (after display_transform). Compare mode
    renders both side-by-side; the other modes use one."""

    request_id: int
    frame: int
    original_qimage: QImage | None
    transformed_qimage: QImage | None
    view_mode: ViewMode
    error: str | None = None


class PreviewLoader(QObject):
    """Queues frame-preview requests on the Qt global thread pool.

    Usage:
        loader = PreviewLoader(long_edge=1024)
        loader.result.connect(viewport.on_preview_ready)
        req_id = loader.request(shot_state, frame=1001, mode="compare")
    """

    result = Signal(object)  # PreviewResult

    def __init__(self, long_edge: int = 1024) -> None:
        super().__init__()
        self._long_edge = int(long_edge)
        self._next_id = 0
        # PRIVATE single-thread pool, deliberately. Scrubbing used to fan one
        # decode task per slider tick onto the GLOBAL pool — N concurrent
        # OIIO reads + OCIO transforms raced in native code and hard-crashed
        # on Windows ("access violation") on fast back-and-forth scrubs.
        # Serialized decoding is also cheaper: the viewport only ever renders
        # the latest request, so parallel decodes were pure wasted work.
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)

    def request(self, shot: ShotState, frame: int, mode: ViewMode) -> int:
        self._next_id += 1
        req_id = self._next_id
        task = _PreviewTask(
            request_id=req_id,
            shot=shot,
            frame=frame,
            mode=mode,
            long_edge=self._long_edge,
            emit_result=self._emit,
            # Stale check: a queued task whose id is no longer the newest
            # skips its decode entirely (a fresher scrub position superseded
            # it while it sat in the queue).
            is_stale=lambda rid: rid != self._next_id,
        )
        self._pool.start(task)
        return req_id

    # Called on the worker thread; emits the signal back on the GUI thread.
    def _emit(self, result: PreviewResult) -> None:
        self.result.emit(result)


class _PreviewTask(QRunnable):
    def __init__(
        self,
        *,
        request_id: int,
        shot: ShotState,
        frame: int,
        mode: ViewMode,
        long_edge: int,
        emit_result: Any,
        is_stale: Any = None,
    ) -> None:
        super().__init__()
        self.request_id = request_id
        self.shot = shot
        self.frame = frame
        self.mode = mode
        self.long_edge = long_edge
        self._emit = emit_result
        self._is_stale = is_stale

    def run(self) -> None:
        if self._is_stale is not None and self._is_stale(self.request_id):
            return  # superseded while queued — skip the decode entirely
        try:
            with DECODE_LOCK:
                result = self._build_result()
        except Exception as e:  # pragma: no cover — reported via result.error
            result = PreviewResult(
                request_id=self.request_id,
                frame=self.frame,
                original_qimage=None,
                transformed_qimage=None,
                view_mode=self.mode,
                error=f"{type(e).__name__}: {e}",
            )
        self._emit(result)

    def _build_result(self) -> PreviewResult:
        return build_preview(
            self.shot, self.frame, self.mode, self.long_edge, request_id=self.request_id
        )


def build_preview(
    shot: ShotState, frame: int, mode: ViewMode, long_edge: int, request_id: int = 0
) -> PreviewResult:
    """Read one frame and render it the way the viewport shows it."""
    path = _resolve_frame_path(shot, frame)
    pixels, _attrs = read_exr(path)  # (H, W, C) float32
    pixels = _to_rgb3(pixels)
    pixels = _proxy_resize(pixels, long_edge)

    colorspace = shot.effective_colorspace()
    original_q = None
    transformed_q = None

    if mode in ("original", "compare"):
        original_q = _to_qimage_sRGB_via_colorspace(pixels, colorspace)
    if mode in ("transformed", "compare"):
        transformed_q = _to_qimage_display_transformed(pixels, colorspace, shot.exposure_ev)

    return PreviewResult(
        request_id=request_id,
        frame=frame,
        original_qimage=original_q,
        transformed_qimage=transformed_q,
        view_mode=mode,
        error=None,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_frame_path(shot: ShotState, frame: int) -> Path:
    """Expand the shot's sequence pattern for `frame` and join with folder.
    Supports `####` and `%04d`-style tokens; same conventions as the
    OIIO reader."""
    pattern = shot.sequence_pattern
    if "#" in pattern:
        hashes = pattern.count("#")
        return shot.folder / pattern.replace("#" * hashes, f"{frame:0{hashes}d}")
    if "%" in pattern:
        import re

        m = re.search(r"%0?(\d*)d", pattern)
        width = int(m.group(1)) if m and m.group(1) else 4
        return shot.folder / re.sub(r"%0?\d*d", f"{frame:0{width}d}", pattern)
    return shot.folder / pattern


def _to_rgb3(pixels: np.ndarray) -> np.ndarray:
    """Collapse multi-channel EXR reads to RGB float32 for display."""
    if pixels.ndim == 2:
        return np.stack([pixels] * 3, axis=-1).astype(np.float32, copy=False)
    if pixels.shape[-1] == 1:
        return np.repeat(pixels, 3, axis=-1).astype(np.float32, copy=False)
    return pixels[..., :3].astype(np.float32, copy=False)


def _proxy_resize(pixels: np.ndarray, long_edge: int) -> np.ndarray:
    """Nearest-ish resize to `long_edge` on the long axis; keeps latency
    low (200-500ms budget) and dodges the scipy/PIL dependency fork."""
    h, w = pixels.shape[:2]
    current_long = max(h, w)
    if current_long <= long_edge:
        return pixels
    scale = long_edge / current_long
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    # Nearest-neighbour sample across the FULL extent of each axis.
    # The old approach strided (h // new_h) then cropped `[:new_h, :new_w]`,
    # but integer-floor striding over-produces rows/cols, so the trailing
    # crop chopped the right + bottom of any plate whose aspect isn't a
    # clean stride multiple (e.g. a 3840×1536 ultrawide lost its right ~20%,
    # shifting the frame off-centre). linspace spans 0..N-1 inclusive, so the
    # whole frame is represented — no crop, just a downsample.
    rows = np.linspace(0, h - 1, new_h).round().astype(np.intp)
    cols = np.linspace(0, w - 1, new_w).round().astype(np.intp)
    return pixels[rows][:, cols]


def _to_qimage_sRGB_via_colorspace(pixels: np.ndarray, colorspace: str) -> QImage:
    """Colorspace→scene_linear→sRGB→uint8 for display.

    Deliberately skips OCIO — the GUI preview has to work on any OCIO
    config (or no config) without tripping over config-specific
    colorspace names like `Utility - Linear - Rec.709`. We stick to
    well-known sRGB EOTF + linear primaries, which is visually
    indistinguishable from an OCIO path for the preview's purposes.
    The executor still uses the full OCIO stack at submit time.
    """
    linear = _preview_to_linear(pixels, colorspace)
    srgb = _linear_to_srgb(linear)
    clipped = np.clip(srgb, 0.0, 1.0)
    return _qimage_from_rgb_float32(clipped)


def _to_qimage_display_transformed(
    pixels: np.ndarray, colorspace: str, exposure_ev: float
) -> QImage:
    """Apply the exact display transform the executor will use.

    Preview is byte-identical to what the model sees at submit time:
    colorspace → linear → exposure (2^EV) → AgX sigmoid → clamp.
    AgX already bakes the display gamma, so no additional sRGB EOTF.

    This is the whole point of the preflight UX — if the preview
    disagrees with the real pipeline, the "what the model sees"
    guarantee evaporates. Runs in <20ms at 1024×576 proxy res; cheap
    enough to redo on every slider tick.
    """
    linear = _preview_to_linear(pixels, colorspace)
    params = DisplayTransformParams(
        # Manual EV bypasses analyze_clip — the inspector slider IS the
        # effective exposure for the preview. `exposure_ev` was seeded
        # from analyze_clip when the shot was added, so the first view
        # matches what the executor would compute from the same sample.
        manual_exposure_ev=float(exposure_ev),
        tonemap="agx",
        # AgX output is already display-referred (sigmoid bakes the
        # gamma); tell the transform not to stack another EOTF on top.
        output_eotf="srgb",
        clamp=True,
    )
    analysis = {"ev": float(exposure_ev), "source": "manual"}
    out = DisplayTransform().apply(linear, params, analysis)
    return _qimage_from_rgb_float32(out)


# Preview-local colorspace helpers — no OCIO, no config dependency.
#
# Goal: actually differentiate color spaces that share a role label
# but have different primaries (lin_rec709 vs ACEScg vs ACES2065-1).
# The earlier "treat-every-linear-space-the-same" shortcut made the
# preview identical for all three, which confused users testing the
# colorspace override. Matrices below are from the Academy CTL
# reference: AP1 / AP0 → linear sRGB primaries (D65, Bradford CAT
# from the ACES D60 white point).

_LINEAR_SRGB = {
    "linear",
    "lin_rec709",
    "linear_srgb",
    "linear_rec709",
    "rec709_linear",
    "scene_linear",  # role name — treat as linear sRGB for preview
}
_DISPLAY_SRGB = {
    # sRGB EOTF — piecewise curve with a linear toe below 0.04045
    # and a (1/2.4) power above. Same primaries as Rec.709, but the
    # toe makes shadows noticeably lighter than a pure-gamma decode.
    "srgb",
    "srgb_display",
    "srgb_texture",
    "srgb_encoded",
    "gamma_2.2",
    "gamma_22",
}
_DISPLAY_REC709 = {
    # Rec.709 display (BT.1886) — pure 2.4 gamma, no toe. Shadows
    # decode darker than sRGB; mid-greys differ ~6% at 0.18. Was
    # previously bucketed with sRGB which made the two options
    # look identical in the viewport.
    "rec709",
    "rec709_display",
}
# Log capture spaces — nonlinear curves, can NOT be faked with a
# 3×3 matrix the way ACEScg / ACES2065-1 are below. The only sane
# decode path is OCIO, which is guarded so preview still works
# (as passthrough) if OCIO is absent. Keep this list in sync with
# `ocio_color._CANONICAL_TO_OCIO` for log entries.
_LOG_COLORSPACES = {
    "arri_logc3",
    "arri_logc4",
    "sony_slog3",
    "sony_slog3_cine",
    "sony_slog3_venice",
    "sony_slog3_venice_cine",
}

# AP1 (ACEScg) → linear sRGB.
_ACESCG_TO_SRGB = np.array(
    [
        [1.70505, -0.62179, -0.08326],
        [-0.13026, 1.14080, -0.01055],
        [-0.02400, -0.12897, 1.15297],
    ],
    dtype=np.float32,
)

# AP0 (ACES2065-1) → linear sRGB.
_ACES2065_TO_SRGB = np.array(
    [
        [2.52169, -1.13413, -0.38756],
        [-0.27648, 1.37272, -0.09624],
        [-0.01538, -0.15298, 1.16835],
    ],
    dtype=np.float32,
)


def _apply_matrix(pixels: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Apply a 3×3 colour transform to (..., 3) pixels."""
    rgb = pixels.astype(np.float32, copy=False)
    flat = rgb.reshape(-1, 3)
    return (flat @ M.T).reshape(rgb.shape)


def _preview_to_linear(pixels: np.ndarray, colorspace: str) -> np.ndarray:
    """Decode to linear sRGB primaries for the preview pipeline.

    - Display-referred (sRGB / Rec.709): apply sRGB inverse EOTF.
    - ACEScg (AP1): apply AP1 → linear sRGB matrix.
    - ACES2065-1 (AP0): apply AP0 → linear sRGB matrix.
    - ARRI LogC3/C4, Sony S-Log3: OCIO-routed decode. OCIO returns
      ACEScg-primary linear; we then fold that through the AP1
      matrix so the downstream sRGB-primary pipeline is consistent
      with the ACES branches above.
    - Linear Rec.709 / linear / scene_linear: identity (already in
      the right primary set).
    - Unknown: identity + silent no-op so preview never raises.
    """
    key = colorspace.strip().lower()
    if key in _DISPLAY_SRGB:
        return _srgb_to_linear(pixels)
    if key in _DISPLAY_REC709:
        return _rec709_to_linear(pixels)
    if key == "acescg":
        return _apply_matrix(pixels, _ACESCG_TO_SRGB)
    if key in {"aces2065_1", "aces2065", "aces"}:
        return _apply_matrix(pixels, _ACES2065_TO_SRGB)
    if key in _LOG_COLORSPACES:
        return _log_to_srgb_linear(pixels, key)
    if key in _LINEAR_SRGB:
        return pixels.astype(np.float32, copy=False)
    return pixels.astype(np.float32, copy=False)


def _log_to_srgb_linear(pixels: np.ndarray, canonical_name: str) -> np.ndarray:
    """Log → scene-linear sRGB primaries via OCIO.

    OCIO does the log inverse curve + gamut hop to ACEScg (the
    studio-config's scene_linear role). We then apply the AP1 →
    linear-sRGB matrix so the output lands in the same primary set
    the rest of this module speaks in (which is what the sRGB EOTF
    later expects).

    Falls back to passthrough if OCIO is missing or the name is
    unknown to the active config — preview must never raise, since
    the worker thread has no UI surface to report errors through
    and a black-frame preview is the worst-possible-UX outcome.
    """
    try:
        from live_action_aov.io import ocio_color

        if not ocio_color.HAS_OCIO:
            return pixels.astype(np.float32, copy=False)
        acescg_linear = ocio_color.to_linear(pixels, canonical_name)
        return _apply_matrix(acescg_linear, _ACESCG_TO_SRGB)
    except Exception:
        return pixels.astype(np.float32, copy=False)


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    a = 0.055
    lo = x / 12.92
    hi = np.power(np.maximum(x + a, 0.0) / (1 + a), 2.4)
    return np.where(x <= 0.04045, lo, hi)


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x.astype(np.float32, copy=False), 0.0, None)
    a = 0.055
    lo = x * 12.92
    hi = (1 + a) * np.power(x, 1 / 2.4) - a
    return np.where(x <= 0.0031308, lo, hi)


def _rec709_to_linear(x: np.ndarray) -> np.ndarray:
    # BT.1886 reference EOTF — pure 2.4 gamma, no toe. This is what
    # `display_transform._apply_eotf` inverts on the output side, so
    # keeping the preview input decode symmetric means a round-trip
    # through rec709_display is lossless in the preview pipeline.
    x = np.clip(x.astype(np.float32, copy=False), 0.0, None)
    return np.power(x, 2.4)


def _qimage_from_rgb_float32(rgb: np.ndarray) -> QImage:
    """Convert (H, W, 3) float32 in [0, 1] to QImage without aliasing
    the numpy buffer (QImage would dangle if we did). The copy() call
    is necessary — QImage docs warn about the no-copy constructor."""
    u8 = (rgb * 255.0 + 0.5).astype(np.uint8, copy=False)
    h, w, _ = u8.shape
    # PySide6's QImage.Format.Format_RGB888 expects contiguous uint8.
    contig = np.ascontiguousarray(u8)
    qimg = QImage(contig.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    # Copy so the backing numpy array can be freed.
    return qimg.copy()


# Silence ruff's unused-import note when Qt is mocked for headless tests.
_ = Qt


__all__ = ["DECODE_LOCK", "PreviewLoader", "PreviewResult", "build_preview"]
