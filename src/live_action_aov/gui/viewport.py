"""Viewport panel — centre of the main window.

Shows the current shot's current frame, with:

- Radio group to pick Original / Transformed / Compare.
- Frame scrub slider below the image, with Play / Pause (space bar): loops
  over the shot, or over the work range when one is set.
- Loading placeholder while the async preview worker fetches.

"Compare" mode stitches the raw-decoded and display-transformed
frames side-by-side with a thin divider — the "what the model will
see" preview flagged in the preflight memory. A future M3 polish adds
a wipe slider, but for M1 the side-by-side is explicit and easy to
read.

Requests are fire-and-forget: when the user scrubs fast we enqueue a
preview request per frame, then on each arrival we discard results
whose `request_id` is older than the latest outstanding request. That
way the viewport always shows the user's latest intent even if the
worker pool is backed up.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from live_action_aov.gui.mask_preview import MaskPreviewWorker
from live_action_aov.gui.playback import PlayButton, Player
from live_action_aov.gui.preview_loader import PreviewLoader, PreviewResult, build_preview
from live_action_aov.gui.shot_state import ClickInstance, ShotRegistry, ShotState, ViewMode

_LONG_EDGE = 1024  # preview size


def _pixmap_to_rgb_float(pm: QPixmap) -> np.ndarray:
    """QPixmap → (H, W, 3) float32 in [0, 1] — the SAM preview input."""
    img = pm.toImage().convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    buf = np.frombuffer(img.constBits(), np.uint8, count=h * bpl).reshape(h, bpl)
    return buf[:, : w * 3].reshape(h, w, 3).astype(np.float32) / 255.0


def _mask_to_overlay(mask: np.ndarray) -> QImage:
    """(H, W) float mask → semi-transparent green RGBA image for overlay.

    Alpha is proportional to the mask value (not thresholded) so a SOFT
    refined matte shows its fading edges here, not a hard cutout — that's
    the whole point of previewing the refined result.
    """
    h, w = mask.shape
    m = np.clip(mask.astype(np.float32), 0.0, 1.0)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = 80
    rgba[..., 1] = 220
    rgba[..., 2] = 100
    # Gamma-lifted alpha: proportional to coverage so soft edges read as
    # soft, but lifted (m^0.45) so semi-transparent regions (motion-blurred
    # hands, hair) stay clearly visible instead of looking "eroded".
    rgba[..., 3] = (np.power(m, 0.45) * 140.0).astype(np.uint8)
    img = QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
    return img.copy()  # detach from the numpy buffer before it goes away


def _canvas_pos_to_norm(
    pos_x: float,
    pos_y: float,
    canvas_w: int,
    canvas_h: int,
    pix_w: int,
    pix_h: int,
) -> tuple[float, float] | None:
    """Map a click on the canvas to normalized [0,1] image coordinates.

    The canvas centres its (aspect-preserving) scaled pixmap, so the image
    sits at a letterbox offset. Returns None when the click lands outside
    the image (in the letterbox bars) or no image is shown. Normalized
    coords are resolution-independent: the caller multiplies by the plate
    resolution, which is what `ClickInstance` stores.
    """
    if pix_w <= 0 or pix_h <= 0:
        return None
    off_x = (canvas_w - pix_w) / 2.0
    off_y = (canvas_h - pix_h) / 2.0
    nx = (pos_x - off_x) / float(pix_w)
    ny = (pos_y - off_y) / float(pix_h)
    if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
        return None
    return nx, ny


class _ClickCanvas(QLabel):
    """The viewport image label, emitting normalized click / box positions.

    Mouse semantics (all in [0,1] image coords; the panel decides whether
    they mean anything — click mode armed, active instance, view mode):
    - Right-click → `pressed(nx, ny, 0)` — an exclude point, immediately.
    - Left-click (no drag) → `pressed(nx, ny, 1)` — an include point, on
      release once it's clear it wasn't a drag.
    - Left-drag → `boxed(nx0, ny0, nx1, ny1)` — a box prompt (normalized,
      top-left → bottom-right). `dragging((…)|None)` fires live for the
      rubber-band overlay.
    """

    pressed = Signal(float, float, int)
    boxed = Signal(float, float, float, float)
    dragging = Signal(object)  # (nx0, ny0, nx1, ny1) live, or None on end
    wheel_zoomed = Signal(float, float, float)  # delta, widget x, widget y
    panned = Signal(float, float)  # dx, dy in widget px (MMB drag)
    view_reset = Signal()  # MMB double-click — back to fit
    resized = Signal()

    _DRAG_PX = 5  # movement below this on release = a click, not a box

    def __init__(self) -> None:
        super().__init__()
        self._press_pos: Any = None  # QPointF in widget coords, or None
        self._press_norm: tuple[float, float] | None = None
        self._pan_last: Any = None  # QPointF while an MMB drag is live
        # The panel installs this to map widget coords → normalized image
        # coords under the current zoom/pan. None = legacy centred-fit.
        self.mapper: Callable[[float, float], tuple[float, float] | None] | None = None

    def _norm_at(self, pos: Any) -> tuple[float, float] | None:
        if self.mapper is not None:
            return self.mapper(pos.x(), pos.y())
        pm = self.pixmap()
        if pm is None or pm.isNull():
            return None
        return _canvas_pos_to_norm(
            pos.x(), pos.y(), self.width(), self.height(), pm.width(), pm.height()
        )

    def wheelEvent(self, ev: QWheelEvent) -> None:
        self.wheel_zoomed.emit(float(ev.angleDelta().y()), ev.position().x(), ev.position().y())
        ev.accept()

    def mousePressEvent(self, ev: QMouseEvent) -> None:
        if ev.button() == Qt.MouseButton.MiddleButton:
            self._pan_last = ev.position()
        elif ev.button() == Qt.MouseButton.RightButton:
            norm = self._norm_at(ev.position())
            if norm is not None:
                self.pressed.emit(norm[0], norm[1], 0)
        elif ev.button() == Qt.MouseButton.LeftButton:
            self._press_pos = ev.position()
            self._press_norm = self._norm_at(ev.position())
        super().mousePressEvent(ev)

    def mouseDoubleClickEvent(self, ev: QMouseEvent) -> None:
        if ev.button() == Qt.MouseButton.MiddleButton:
            self._pan_last = None
            self.view_reset.emit()
        super().mouseDoubleClickEvent(ev)

    def mouseMoveEvent(self, ev: QMouseEvent) -> None:
        if self._pan_last is not None:
            pos = ev.position()
            self.panned.emit(pos.x() - self._pan_last.x(), pos.y() - self._pan_last.y())
            self._pan_last = pos
        elif self._press_pos is not None and self._press_norm is not None:
            cur = self._norm_at(ev.position())
            if cur is not None:
                self.dragging.emit((self._press_norm[0], self._press_norm[1], cur[0], cur[1]))
        super().mouseMoveEvent(ev)

    def resizeEvent(self, ev: Any) -> None:
        super().resizeEvent(ev)
        self.resized.emit()

    def mouseReleaseEvent(self, ev: QMouseEvent) -> None:
        if ev.button() == Qt.MouseButton.MiddleButton:
            self._pan_last = None
        if ev.button() == Qt.MouseButton.LeftButton and self._press_pos is not None:
            start, start_norm = self._press_pos, self._press_norm
            self._press_pos, self._press_norm = None, None
            self.dragging.emit(None)
            end = ev.position()
            end_norm = self._norm_at(end)
            moved = (
                abs(end.x() - start.x()) >= self._DRAG_PX
                or abs(end.y() - start.y()) >= self._DRAG_PX
            )
            if start_norm is not None:
                if moved and end_norm is not None:
                    x0, x1 = sorted((start_norm[0], end_norm[0]))
                    y0, y1 = sorted((start_norm[1], end_norm[1]))
                    self.boxed.emit(x0, y0, x1, y1)
                else:
                    self.pressed.emit(start_norm[0], start_norm[1], 1)
        super().mouseReleaseEvent(ev)


class ViewportPanel(QWidget):
    #: The crop box was drawn (or the drag was too small): crop mode is off.
    crop_mode_ended = Signal()

    def __init__(self, registry: ShotRegistry) -> None:
        super().__init__()
        self._registry = registry
        self._loader = PreviewLoader(long_edge=_LONG_EDGE)
        self._loader.result.connect(self._on_preview_ready)

        self._current: ShotState | None = None
        self._latest_request_id = 0

        # Click-to-mask state (driven by the inspector's Masks tab).
        # `_click_mode` arms point placement; `_active_instance` is the
        # ClickInstance receiving clicks. `_last_composed` keeps the last
        # unscaled preview so markers repaint without re-decoding the EXR.
        self._click_mode = False
        self._active_instance: ClickInstance | None = None
        # Crop mode (Output tab, "Draw crop"): the next left-drag sets the
        # shot's crop box instead of a mask prompt, then the mode ends.
        self._crop_mode = False
        self._last_composed: QPixmap | None = None
        # Single-frame SAM 3 preview of the active instance's mask. The
        # ndarray lives at `_last_composed` resolution; it's invalidated on
        # any point/frame/instance change so a stale mask never lies.
        self._preview_mask: np.ndarray | None = None
        # Auto preview: every click or box asks for a preview by itself. A
        # request that arrives while one is running is remembered and run
        # when that one lands, so the overlay always matches the points.
        self._auto_preview = True
        self._preview_again = False
        # The points changed while a preview was running and no new one was
        # asked for (none left, or Auto off): its result must not be shown.
        self._preview_stale = False
        # Live rubber-band rect while the user drags a box, in normalized
        # [0,1] image coords — drawn as a dashed rectangle, cleared on release.
        self._drag_rect: tuple[float, float, float, float] | None = None
        self._mask_worker = MaskPreviewWorker()
        self._mask_worker.ready.connect(self._on_mask_preview_ready)
        self._mask_worker.failed.connect(self._on_mask_preview_failed)
        self._mask_worker.status.connect(self._frame_status)

        # --- View mode radios ---
        # "Transformed" is the default because that's the mode compers
        # live in — "what the model will see". "Compare" is where the
        # raw-vs-transformed side-by-side check lives. "Raw" (renamed
        # from Original) is kept but de-prioritised — it's occasionally
        # useful to confirm a pure colorspace decode without exposure
        # or tonemap confusing things, but it's not a primary mode.
        self._radio_transformed = QRadioButton("Transformed")
        self._radio_compare = QRadioButton("Compare")
        self._radio_original = QRadioButton("Raw")
        self._radio_original.setToolTip(
            "Raw colorspace decode — no exposure, no tonemap. "
            "Useful when sanity-checking a suspicious colorspace tag."
        )
        self._radio_transformed.setChecked(True)
        self._mode_group = QButtonGroup(self)
        self._mode_group.addButton(self._radio_transformed, 1)
        self._mode_group.addButton(self._radio_compare, 2)
        self._mode_group.addButton(self._radio_original, 0)
        self._mode_group.idToggled.connect(self._on_mode_toggled)

        mode_row = QHBoxLayout()
        mode_row.addWidget(self._radio_transformed)
        mode_row.addWidget(self._radio_compare)
        mode_row.addWidget(self._radio_original)
        mode_row.addStretch()

        # --- Image canvas ---
        # Min width is a suggestion; the canvas grows to fill the
        # splitter's centre column. Wrapping inside a QScrollArea is a
        # future move when we add high-res overlays — for now the
        # QLabel's scaled pixmap fits any viewport size.
        self._canvas = _ClickCanvas()
        self._canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._canvas.setMinimumSize(320, 200)
        self._canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._canvas.setStyleSheet("background: #0e0e10; color: #777;")
        self._canvas.setWordWrap(True)
        self._canvas.setText("(no shot loaded)")
        self._canvas.pressed.connect(self._on_canvas_pressed)
        self._canvas.boxed.connect(self._on_canvas_boxed)
        self._canvas.dragging.connect(self._on_canvas_dragging)
        # Zoom/pan: wheel zooms around the cursor, MMB-drag pans, MMB
        # double-click resets to fit. State lives here (not per shot) —
        # it's a viewing aid, not prep data.
        self._zoom = 1.0
        self._pan = (0.0, 0.0)
        # Displayed image rect (off_x, off_y, w, h) in canvas coords under
        # the current zoom/pan — the click mapper reads it.
        self._img_rect: tuple[float, float, float, float] | None = None
        self._canvas.mapper = self._pos_to_norm
        self._canvas.wheel_zoomed.connect(self._on_canvas_wheel)
        self._canvas.panned.connect(self._on_canvas_panned)
        self._canvas.view_reset.connect(self._reset_view)
        self._canvas.resized.connect(self._repaint_canvas)

        # --- Frame scrub slider + label ---
        self._frame_slider = QSlider(Qt.Orientation.Horizontal)
        self._frame_slider.setEnabled(False)
        self._frame_slider.valueChanged.connect(self._on_frame_slider_changed)
        self._frame_label = QLabel("Frame: —")
        self._frame_label.setFixedWidth(110)

        # --- Play / Pause ---
        self._player = Player(self)
        self._player.frame_ready.connect(self._show_played)
        self._player.playing_changed.connect(self._on_playing_changed)
        self._player.progress.connect(self._on_play_progress)
        self._play_btn = PlayButton()
        self._play_btn.setEnabled(False)
        self._play_btn.setToolTip(
            "Play or pause (space bar). Loops over the shot, or over the frames chosen in "
            "This shot. The first time round goes as fast as the frames can be read."
        )
        self._play_btn.clicked.connect(self.toggle_play)
        self._player.playing_changed.connect(self._play_btn.show_playing)
        self._play_info = QLabel("")
        self._play_info.setStyleSheet("color: #888;")
        space = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        space.setAutoRepeat(False)
        space.activated.connect(self.toggle_play)

        scrub_row = QHBoxLayout()
        scrub_row.addWidget(self._play_btn)
        scrub_row.addWidget(self._frame_label)
        scrub_row.addWidget(self._frame_slider, stretch=1)
        scrub_row.addWidget(self._play_info)

        # --- Assemble ---
        root = QVBoxLayout(self)
        root.addLayout(mode_row)
        root.addWidget(self._canvas, stretch=1)
        root.addLayout(scrub_row)
        self._root = root

        # Registry wiring last.
        self._registry.current_changed.connect(self._on_current_changed)
        self._registry.shot_updated.connect(self._on_shot_updated)

    # --- Registry → UI ---

    def add_notice(self, notice: QWidget) -> None:
        """A strip between the picture and the play controls. Shown or hidden, it
        only changes the height of the picture: no control moves."""
        self._root.insertWidget(self._root.indexOf(self._canvas) + 1, notice)

    def _on_current_changed(self, shot: ShotState | None) -> None:
        if shot is not self._current:
            self._player.pause()
            self._player.clear()
        self._current = shot
        self._zoom, self._pan = 1.0, (0.0, 0.0)  # fit view per shot
        self._refresh_for_current()

    def _on_shot_updated(self, shot: ShotState) -> None:
        if shot is self._current:
            self._request_preview()

    def _refresh_for_current(self) -> None:
        shot = self._current
        if shot is None:
            self._frame_slider.setEnabled(False)
            self._frame_slider.setRange(0, 0)
            self._play_btn.setEnabled(False)
            self._frame_label.setText("Frame: —")
            self._last_composed = None
            self._img_rect = None
            self._canvas.setPixmap(QPixmap())
            self._canvas.setText("(no shot loaded)")
            return

        start, end = shot.frame_range
        self._frame_slider.blockSignals(True)
        self._frame_slider.setRange(start, end)
        self._frame_slider.setValue(shot.current_frame or start)
        self._frame_slider.setEnabled(end > start)
        self._play_btn.setEnabled(end > start)
        self._frame_slider.blockSignals(False)
        self._frame_label.setText(f"Frame: {shot.current_frame or start}")

        # Reflect the stored view_mode back into the radios.
        mode_to_button = {
            "original": self._radio_original,
            "transformed": self._radio_transformed,
            "compare": self._radio_compare,
        }
        self._mode_group.blockSignals(True)
        mode_to_button[shot.view_mode].setChecked(True)
        self._mode_group.blockSignals(False)

        self._canvas.setText("loading…")
        self._request_preview()

    def go_to_frame(self, frame: int) -> None:
        """Scrub the viewer to `frame` (clamped to the shot)."""
        if self._current is None or not self._frame_slider.isEnabled():
            return
        lo, hi = self._frame_slider.minimum(), self._frame_slider.maximum()
        self._frame_slider.setValue(min(max(int(frame), lo), hi))

    # --- UI → state ---

    def _on_frame_slider_changed(self, value: int) -> None:
        if self._current is None:
            return
        self._player.pause()  # the user took the slider
        self._current.current_frame = value
        self._frame_label.setText(f"Frame: {value}")
        # Mask preview belongs to the seed frame — scrubbing away drops it.
        self._preview_mask = None
        self._request_preview()

    def _on_mode_toggled(self, button_id: int, checked: bool) -> None:
        if not checked or self._current is None:
            return
        modes: dict[int, ViewMode] = {0: "original", 1: "transformed", 2: "compare"}
        self._current.view_mode = modes[button_id]
        self._request_preview()

    # --- Worker plumbing ---

    def _request_preview(self) -> None:
        shot = self._current
        if shot is None:
            return
        if self._player.is_playing():
            self._set_play_source(shot)  # the look may have changed: keep playing
            return
        self._latest_request_id = self._loader.request(
            shot=shot, frame=shot.current_frame, mode=shot.view_mode
        )

    def _on_preview_ready(self, result: PreviewResult) -> None:
        # Drop stale results from earlier scrubs.
        if result.request_id != self._latest_request_id:
            return
        if result.error is not None:
            self._canvas.setText(f"Preview failed:\n{result.error}")
            return
        pixmap = _compose_pixmap(result)
        if pixmap is None:
            self._canvas.setText("(nothing to show)")
            return
        self._last_composed = self._desqueezed(pixmap)
        self._repaint_canvas()

    def _desqueezed(self, pixmap: QPixmap) -> QPixmap:
        # Display-only desqueeze for anamorphic plates: stretch the composed
        # pixmap horizontally by the pixel aspect so the viewer shows correct
        # proportions. The PIPELINE stays in pixel space (design §8.2 — we
        # never desqueeze data); and click->plate mapping is normalized
        # against this displayed pixmap, so a uniform stretch keeps click
        # coordinates exact.
        pa = 1.0
        if self._current is not None:
            pa = float(self._current.pixel_aspect or 1.0)
        if abs(pa - 1.0) > 1e-3:
            pixmap = pixmap.scaled(
                max(1, round(pixmap.width() * pa)),
                pixmap.height(),
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        return pixmap

    # --- Play / Pause ---

    def toggle_play(self) -> None:
        shot = self._current
        if self._player.is_playing():
            self._player.pause()
            return
        if shot is None or not self._play_btn.isEnabled():
            return
        first, last = shot.effective_frame_range()
        self._drop_mask_preview()  # it belongs to one frame
        self._latest_request_id = -1  # a scrub still loading must not land on top
        self._set_play_source(shot)
        self._player.play(range(first, last + 1), shot.current_frame or first)

    def _set_play_source(self, shot: ShotState) -> None:
        mode = shot.view_mode
        key = (
            id(shot),
            mode,
            shot.effective_colorspace(),
            float(shot.exposure_ev) if mode != "original" else 0.0,
            float(shot.pixel_aspect or 1.0),
        )

        def finish(result: PreviewResult) -> QPixmap | None:
            pixmap = _compose_pixmap(result)
            return None if pixmap is None else self._desqueezed(pixmap)

        self._player.set_source(
            key, lambda frame: build_preview(shot, frame, mode, _LONG_EDGE), finish
        )

    def _show_played(self, frame: int, pixmap: object) -> None:
        if self._current is None or not isinstance(pixmap, QPixmap):
            return
        self._current.current_frame = frame
        self._frame_slider.blockSignals(True)
        self._frame_slider.setValue(frame)
        self._frame_slider.blockSignals(False)
        self._frame_label.setText(f"Frame: {frame}")
        self._last_composed = pixmap
        self._repaint_canvas()

    def _on_playing_changed(self, playing: bool) -> None:
        if not playing:
            self._play_info.setText("")
            self._request_preview()  # the frame we stopped on

    def _on_play_progress(self, ready: int, total: int) -> None:
        done = ready >= total or not self._player.is_playing()
        self._play_info.setText("" if done else f"caching {ready}/{total}")

    # --- Click-to-mask (driven by the inspector's Masks tab) ---

    def set_click_mode(self, on: bool) -> None:
        """Arm/disarm viewport point placement (inspector Masks tab toggle)."""
        self._click_mode = bool(on)
        self._canvas.setCursor(
            Qt.CursorShape.CrossCursor if self._click_mode else Qt.CursorShape.ArrowCursor
        )
        self._repaint_canvas()

    def set_crop_mode(self, on: bool) -> None:
        """Arm one drag that sets the shot's crop (Output tab button)."""
        if on:
            self._player.pause()
        self._crop_mode = bool(on)
        self._canvas.setCursor(
            Qt.CursorShape.CrossCursor
            if (self._crop_mode or self._click_mode)
            else Qt.CursorShape.ArrowCursor
        )
        if not self._crop_mode:
            self._drag_rect = None
        self._repaint_canvas()

    def set_active_instance(self, inst: object) -> None:
        """Select which ClickInstance receives clicks (or None)."""
        new = inst if isinstance(inst, ClickInstance) else None
        if new is not self._active_instance:
            self._drop_mask_preview()
        self._active_instance = new
        self._repaint_canvas()

    def preview_active_mask(self) -> None:
        """Run SAM 3 on the seed frame only and overlay the resulting mask —
        the 'what will my points produce?' check before a full submit."""
        shot = self._current
        inst = self._active_instance
        self._player.pause()
        if shot is None or inst is None or (not inst.points and inst.box is None):
            self._frame_status("Preview: add at least one point first.")
            return
        frame = shot.current_frame or shot.frame_range[0]
        if frame != inst.seed_frame:
            self._frame_status(f"Preview: scrub to the seed frame (f{inst.seed_frame}).")
            return
        if shot.view_mode == "compare":
            self._frame_status("Preview: exit Compare mode first.")
            return
        if self._last_composed is None or self._last_composed.isNull():
            self._frame_status("Preview: no image loaded yet.")
            return
        if self._mask_worker.is_busy():
            self._preview_again = True
            return
        self._preview_stale = False
        image = _pixmap_to_rgb_float(self._last_composed)
        ih, iw = image.shape[0], image.shape[1]
        w, h = shot.resolution
        pts = [[px / float(w) * iw, py / float(h) * ih] for (px, py, _lbl) in inst.points]
        lbls = [int(lbl) for (_px, _py, lbl) in inst.points]
        box = (
            [
                inst.box[0] / float(w) * iw,
                inst.box[1] / float(h) * ih,
                inst.box[2] / float(w) * iw,
                inst.box[3] / float(h) * ih,
            ]
            if inst.box is not None
            else None
        )
        # The preview ALWAYS shows the refined (soft) mask with the shot's
        # chosen refiner weights — one extra ~0.3s pass, and what you see is
        # what the submit produces. Model comparison = change the Refiner
        # dropdown and re-preview.
        # Preview engine: the Masks-tab "Preview with" override wins; "auto"
        # mirrors the run choice from the Passes tab (the tabs communicate).
        override = str(getattr(shot, "preview_refiner", "auto") or "auto")
        if override == "none":
            # Debug view: the RAW SAM 3 hard mask, no refinement — the tool
            # for telling "SAM got it wrong" apart from "the refiner broke it".
            self._mask_worker.request(image, pts, lbls, box, refine=False)
            return
        if override == "auto":
            # The active object's pinned engine takes precedence — the
            # weight belongs to the layer.
            inst = self._active_instance
            pinned = str(getattr(inst, "refiner", "") or "") if inst is not None else ""
            if pinned == "vitmatte":
                override = "vitmatte"
            elif pinned == "chromakey":
                override = "chromakey"
            elif pinned == "rvm":
                override = "rvm"
            elif pinned == "birefnet":
                override = "birefnet:"
        if override == "auto":
            de = str(getattr(shot, "default_engine", "birefnet") or "birefnet")
            if de == "ltx_whole":  # LTX runs at submit; preview its fallback engine
                kind, model_id = "vitmatte", ""
            elif de in ("vitmatte", "chromakey", "rvm"):
                kind, model_id = de, ""
            else:
                kind, model_id = "birefnet", str(shot.refiner_model or "")
        if override.startswith("birefnet:"):
            kind, model_id = "birefnet", override.split(":", 1)[1]
        elif override != "auto":
            kind, model_id = override, ""
        self._mask_worker.request(
            image,
            pts,
            lbls,
            box,
            refine=True,
            model_id=model_id,
            refiner_kind=kind,
        )

    def release_mask_preview(self) -> None:
        """Drop the overlay and free the resident preview model — called
        before Submit so the batch executor gets the whole GPU."""
        self._player.pause()
        self._preview_mask = None
        self._mask_worker.unload()
        self._repaint_canvas()

    def _frame_status(self, text: str) -> None:
        self._frame_label.setText(text)

    def set_auto_preview(self, on: bool) -> None:
        self._auto_preview = bool(on)
        if not on:
            self._preview_again = False

    def _drop_mask_preview(self) -> None:
        """The overlay no longer matches the points: forget it, and the one
        being computed (if any) too."""
        self._preview_mask = None
        self._preview_stale = self._mask_worker.is_busy()

    def mask_prompts_edited(self) -> None:
        """Undo point / Clear points (Masks tab): what is on screen belongs to
        the old points. Preview the ones left, or show none."""
        self._drop_mask_preview()
        self._preview_again = False
        self._repaint_canvas()
        inst = self._active_instance
        if inst is not None and (inst.points or inst.box is not None):
            self._kick_auto_preview()

    def _kick_auto_preview(self) -> None:
        """After a click or a box: preview by itself (Masks tab "Auto")."""
        if self._auto_preview:
            QTimer.singleShot(0, self.preview_active_mask)

    def _on_mask_preview_ready(self, mask: object) -> None:
        if self._preview_again:
            # The points changed while this one ran: it is stale, run the new one.
            self._preview_again = False
            self._preview_stale = False
            self._preview_mask = None
            QTimer.singleShot(0, self.preview_active_mask)
            return
        if self._preview_stale:
            self._preview_stale = False
            mask = None
        self._preview_mask = mask if isinstance(mask, np.ndarray) else None
        shot = self._current
        frame = (shot.current_frame or shot.frame_range[0]) if shot else "—"
        self._frame_label.setText(f"Frame: {frame}")
        self._repaint_canvas()

    def _on_mask_preview_failed(self, error: str) -> None:
        self._preview_mask = None
        self._preview_again = False
        self._preview_stale = False
        self._frame_status(f"Preview failed: {error[:60]}")

    def _can_edit_active(self) -> bool:
        """Shared guard for point/box input. True if the armed active
        instance can take input on the current frame — anchoring the seed
        frame on the very first input — else False with a status hint."""
        shot = self._current
        inst = self._active_instance
        if not self._click_mode or shot is None or inst is None:
            return False
        self._player.pause()  # the click belongs to the frame on screen
        if shot.view_mode == "compare":
            self._frame_label.setText("Frame: — (exit Compare to place points)")
            return False
        frame = shot.current_frame or shot.frame_range[0]
        if not inst.points and inst.box is None:
            inst.seed_frame = frame  # first input anchors the seed frame
            return True
        if frame != inst.seed_frame:
            self._frame_label.setText(f"Frame: {frame} (object lives on f{inst.seed_frame})")
            return False
        return True

    def _on_canvas_pressed(self, nx: float, ny: float, label: int) -> None:
        if self._crop_mode:
            return  # a crop is a drag, a click means nothing here
        if not self._can_edit_active():
            return
        shot, inst = self._current, self._active_instance
        assert shot is not None and inst is not None
        w, h = shot.resolution
        inst.points.append((nx * float(w), ny * float(h), int(label)))
        self._drop_mask_preview()  # point set changed → previewed mask stale
        self._repaint_canvas()
        self._registry.notify_updated(shot)
        self._kick_auto_preview()

    def _on_canvas_boxed(self, nx0: float, ny0: float, nx1: float, ny1: float) -> None:
        if self._crop_mode:
            self._set_crop_from_drag(nx0, ny0, nx1, ny1)
            return
        if not self._can_edit_active():
            return
        shot, inst = self._current, self._active_instance
        assert shot is not None and inst is not None
        w, h = shot.resolution
        inst.box = (nx0 * float(w), ny0 * float(h), nx1 * float(w), ny1 * float(h))
        self._drop_mask_preview()
        self._drag_rect = None
        self._repaint_canvas()
        self._registry.notify_updated(shot)
        self._kick_auto_preview()

    def _set_crop_from_drag(self, nx0: float, ny0: float, nx1: float, ny1: float) -> None:
        """Crop mode: the dragged box (normalized) becomes the shot's crop in
        plate px; a drag under 8 px is ignored. Either way crop mode ends."""
        shot = self._current
        self._drag_rect = None
        if shot is not None:
            w, h = shot.resolution
            x0, y0 = int(round(nx0 * w)), int(round(ny0 * h))
            x1, y1 = int(round(nx1 * w)), int(round(ny1 * h))
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                shot.crop = (x0, y0, x1 - x0, y1 - y0)
        self.set_crop_mode(False)
        self.crop_mode_ended.emit()
        if shot is not None:
            self._registry.notify_updated(shot)

    def _on_canvas_dragging(self, rect: object) -> None:
        """Live rubber-band overlay while the user drags a box."""
        if self._crop_mode:
            self._drag_rect = rect if isinstance(rect, tuple) else None
            self._repaint_canvas()
            return
        if not self._click_mode or self._active_instance is None:
            return
        self._drag_rect = rect if isinstance(rect, tuple) else None
        self._repaint_canvas()

    def _paint_crop(
        self, painter: QPainter, shot: ShotState, off_x: float, off_y: float, zw: float, zh: float
    ) -> None:
        _paint_crop_overlay(
            painter,
            shot.crop,
            self._drag_rect if self._crop_mode else None,
            shot.resolution,
            off_x,
            off_y,
            zw,
            zh,
        )

    def _pos_to_norm(self, x: float, y: float) -> tuple[float, float] | None:
        """Widget coords → normalized image coords under the current
        zoom/pan. None when the point lands outside the image."""
        r = self._img_rect
        if r is None:
            return None
        off_x, off_y, zw, zh = r
        if zw <= 0 or zh <= 0:
            return None
        nx = (x - off_x) / zw
        ny = (y - off_y) / zh
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            return None
        return nx, ny

    def _reset_view(self) -> None:
        self._zoom, self._pan = 1.0, (0.0, 0.0)
        self._repaint_canvas()

    def _on_canvas_wheel(self, delta: float, x: float, y: float) -> None:
        if self._last_composed is None or self._last_composed.isNull():
            return
        new_zoom = min(8.0, max(1.0, self._zoom * (1.25 ** (delta / 120.0))))
        if abs(new_zoom - self._zoom) < 1e-6:
            return
        # Keep the image point under the cursor fixed through the zoom.
        r = self._img_rect
        if r is not None and r[2] > 0 and r[3] > 0:
            nx = (x - r[0]) / r[2]
            ny = (y - r[1]) / r[3]
        else:
            nx = ny = 0.5
        self._zoom = new_zoom
        if new_zoom <= 1.0 + 1e-6:
            self._pan = (0.0, 0.0)
        else:
            cw, ch = self._canvas.width(), self._canvas.height()
            bw, bh = self._last_composed.width(), self._last_composed.height()
            s = min(cw / bw, ch / bh) * new_zoom
            zw, zh = bw * s, bh * s
            self._pan = (x - nx * zw - (cw - zw) / 2.0, y - ny * zh - (ch - zh) / 2.0)
        self._repaint_canvas()

    def _on_canvas_panned(self, dx: float, dy: float) -> None:
        if self._zoom <= 1.0:
            return
        self._pan = (self._pan[0] + dx, self._pan[1] + dy)
        self._repaint_canvas()

    def _repaint_canvas(self) -> None:
        """Render the last composed preview into a canvas-sized pixmap
        under the current zoom/pan and overlay the active instance's
        points (seed frame only). Pure-paint — never re-decodes the EXR."""
        base = self._last_composed
        if base is None or base.isNull():
            return
        cw, ch = self._canvas.width(), self._canvas.height()
        if cw <= 0 or ch <= 0:
            return
        bw, bh = base.width(), base.height()
        s = min(cw / bw, ch / bh) * self._zoom
        zw, zh = bw * s, bh * s
        off_x = (cw - zw) / 2.0 + self._pan[0]
        off_y = (ch - zh) / 2.0 + self._pan[1]
        # Clamp so the image never pans fully out of view; write the
        # clamped offsets back into _pan to keep further deltas sane.
        if zw > cw:
            off_x = min(0.0, max(cw - zw, off_x))
        else:
            off_x = (cw - zw) / 2.0
        if zh > ch:
            off_y = min(0.0, max(ch - zh, off_y))
        else:
            off_y = (ch - zh) / 2.0
        self._pan = (off_x - (cw - zw) / 2.0, off_y - (ch - zh) / 2.0)
        self._img_rect = (off_x, off_y, zw, zh)

        out = QPixmap(cw, ch)
        out.fill(QColor(26, 26, 26))
        painter = QPainter(out)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        # Painter-side scaling from the source rect — no giant intermediate
        # pixmap at high zoom.
        painter.drawPixmap(QRectF(off_x, off_y, zw, zh), base, QRectF(base.rect()))

        shot = self._current
        if shot is not None and (shot.crop is not None or (self._crop_mode and self._drag_rect)):
            self._paint_crop(painter, shot, off_x, off_y, zw, zh)
        inst = self._active_instance
        on_seed = (
            shot is not None
            and inst is not None
            and self._click_mode
            and shot.view_mode != "compare"
            and (shot.current_frame or shot.frame_range[0]) == inst.seed_frame
        )
        has_marks = inst is not None and (
            inst.points or inst.box is not None or self._preview_mask is not None
        )
        if shot is not None and inst is not None and on_seed and (has_marks or self._drag_rect):
            w, h = shot.resolution
            sw, sh = zw, zh
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.translate(off_x, off_y)
            # Mask preview first (under markers): SAM 3 result at composed-
            # image resolution, painter-scaled onto the zoomed image rect.
            if self._preview_mask is not None:
                overlay = _mask_to_overlay(self._preview_mask)
                painter.drawImage(QRectF(0.0, 0.0, sw, sh), overlay)
            # Committed box (solid cyan).
            if inst.box is not None:
                bx0, by0, bx1, by1 = inst.box
                painter.setPen(QPen(QColor(90, 200, 255), 1.5))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(
                    int(bx0 / w * sw),
                    int(by0 / h * sh),
                    int((bx1 - bx0) / w * sw),
                    int((by1 - by0) / h * sh),
                )
            # Live rubber-band while dragging (dashed white).
            if self._drag_rect is not None:
                dx0, dy0, dx1, dy1 = self._drag_rect
                pen = QPen(QColor(255, 255, 255), 1.0, Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(
                    int(min(dx0, dx1) * sw),
                    int(min(dy0, dy1) * sh),
                    int(abs(dx1 - dx0) * sw),
                    int(abs(dy1 - dy0) * sh),
                )
            for px, py, lbl in inst.points:
                cx = (px / float(w)) * sw
                cy = (py / float(h)) * sh
                colour = QColor(80, 220, 100) if lbl == 1 else QColor(230, 80, 80)
                painter.setPen(QPen(QColor(255, 255, 255), 1.5))
                painter.setBrush(colour)
                painter.drawEllipse(int(cx) - 4, int(cy) - 4, 8, 8)
        painter.end()
        self._canvas.setPixmap(out)


def _paint_crop_overlay(
    painter: QPainter,
    crop: tuple[int, int, int, int] | None,
    drag: tuple[float, float, float, float] | None,
    plate: tuple[int, int],
    off_x: float,
    off_y: float,
    zw: float,
    zh: float,
) -> None:
    """Shade what the crop leaves out, outline the crop (orange) and the live
    drag (dashed white). Coordinates: plate px -> the zoomed image rect."""
    w, h = max(int(plate[0]), 1), max(int(plate[1]), 1)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(off_x, off_y)
    if crop is not None:
        cx, cy, cw, ch = crop
        rx, ry, rw, rh = cx / w * zw, cy / h * zh, cw / w * zw, ch / h * zh
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 110))
        painter.drawRect(QRectF(0.0, 0.0, zw, ry))
        painter.drawRect(QRectF(0.0, ry + rh, zw, zh - ry - rh))
        painter.drawRect(QRectF(0.0, ry, rx, rh))
        painter.drawRect(QRectF(rx + rw, ry, zw - rx - rw, rh))
        painter.setPen(QPen(QColor(255, 170, 40), 1.5))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(QRectF(rx, ry, rw, rh))
        painter.drawText(QPointF(rx + 4.0, ry + 14.0), f"crop {cw}x{ch}")
    if drag is not None:
        dx0, dy0, dx1, dy1 = drag
        painter.setPen(QPen(QColor(255, 255, 255), 1.0, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(
            QRectF(min(dx0, dx1) * zw, min(dy0, dy1) * zh, abs(dx1 - dx0) * zw, abs(dy1 - dy0) * zh)
        )
    painter.restore()


def _compose_pixmap(result: PreviewResult) -> QPixmap | None:
    """Side-by-side for Compare, single-image otherwise."""
    mode = result.view_mode
    if mode == "original" and result.original_qimage is not None:
        return QPixmap.fromImage(result.original_qimage)
    if mode == "transformed" and result.transformed_qimage is not None:
        return QPixmap.fromImage(result.transformed_qimage)
    if (
        mode == "compare"
        and result.original_qimage is not None
        and result.transformed_qimage is not None
    ):
        return _stitch_side_by_side(result.original_qimage, result.transformed_qimage)
    return None


def _stitch_side_by_side(left: QImage, right: QImage) -> QPixmap:
    """2-wide composite with a 2px divider. Both sides are letterboxed
    to the taller image's height so different aspect ratios align."""
    height = max(left.height(), right.height())
    divider = 2
    width = left.width() + right.width() + divider
    combined = QPixmap(width, height)
    combined.fill(Qt.GlobalColor.black)
    painter = QPainter(combined)
    painter.drawImage(0, (height - left.height()) // 2, left)
    painter.fillRect(left.width(), 0, divider, height, Qt.GlobalColor.darkGray)
    painter.drawImage(left.width() + divider, (height - right.height()) // 2, right)
    painter.end()
    return combined


__all__ = ["ViewportPanel"]
