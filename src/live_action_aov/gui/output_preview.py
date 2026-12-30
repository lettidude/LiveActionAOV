# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Preview what a run generated, without opening Nuke.

Right-click a shot -> "Preview output": pick a version, a layer
(depth, normals, each mask, the splat ...) and scrub frames. Mattes can
be shown over the plate. Camera / splat solves are summarised from their
JSON reports. Play / Pause (space bar) loops over the layer's frames.
Reads only the channels of the shown layer, downsampled to
the window, so scrubbing a 4K multi-layer EXR stays usable.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QDesktopServices, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from live_action_aov.core.output_layout import CAMERA_DIR, LOGS_DIR, PASSES_DIR, SPLAT_DIR
from live_action_aov.core.run_report import REPORT_SUFFIX
from live_action_aov.gui.playback import PlayButton, Player
from live_action_aov.gui.preview_loader import (
    DECODE_LOCK,
    _linear_to_srgb,
    _preview_to_linear,
    _proxy_resize,
    _qimage_from_rgb_float32,
    _resolve_frame_path,
)
from live_action_aov.gui.shot_state import ShotState
from live_action_aov.io.channels import CANONICAL_CHANNEL_ORDER

_FRAME_RE = re.compile(r"\.(\d+)\.(?=(?:crypto\.)?exr$)")
_DISPLAY_LONG_EDGE = 1600


@dataclass
class _Sequence:
    template: str  # path with `{frame}` in place of the frame number
    pad: int
    frames: list[int] = field(default_factory=list)
    channels: list[str] = field(default_factory=list)

    def path(self, frame: int) -> Path:
        return Path(self.template.replace("{frame}", f"{frame:0{self.pad}d}"))


@dataclass
class Layer:
    name: str
    seq: _Sequence
    channels: list[str]


#: What an artist calls a channel or an EXR layer, top of the list first.
_MAIN_NAMES = {
    "Z": "depth",
    "depth.Z": "depth",
    "N": "normals",
    "P": "position",
    "motion": "motion",
    "back": "motion back",
    "matte": "matte",
    "foreground": "foreground",
}
#: Doubles and measures, at the end of the list.
_LAST_NAMES = {
    "da3.Z": "DA3 depth",
    "moge.Z": "MoGe depth",
    "Z_raw": "depth raw",
    "depth.confidence": "depth confidence",
    "normals.confidence": "normals confidence",
    "flow.confidence": "motion confidence",
    "flow.occlusion": "motion occlusion",
    "forward": "motion for Nuke",
    "backward": "motion back for Nuke",
    "motion_fb": "motion check",
    "back_fb": "motion back check",
}
_NAMES = _MAIN_NAMES | _LAST_NAMES


def _layer_name(channel: str) -> str:
    layer, dot, _ = channel.rpartition(".")
    if layer.lower().startswith("mask"):  # one entry per object, not a 2-ch "image"
        return channel
    if not dot:
        return _NAMES.get(channel, "rgba" if channel.upper() in ("R", "G", "B", "A") else channel)
    return _NAMES.get(channel) or _NAMES.get(layer, layer)


def _list_position(layer: Layer) -> int:
    """The passes, the masks, whatever else there is, then doubles and measures."""
    main, last = list(_MAIN_NAMES.values()), list(_LAST_NAMES.values())
    if layer.name in main:
        return main.index(layer.name)
    if layer.name in last:
        return len(main) + 2 + last.index(layer.name)
    return len(main) + (0 if layer.name.lower().startswith("mask") else 1)


def scan_run(run_dir: Path) -> list[Layer]:
    """Every displayable layer of a run (Cryptomatte excluded)."""
    seqs: dict[str, _Sequence] = {}
    for p in sorted((run_dir / PASSES_DIR).rglob("*.exr")):
        m = _FRAME_RE.search(p.name)
        if m is None or p.name.endswith(".crypto.exr"):
            continue
        tmpl = str(p.parent / (p.name[: m.start(1)] + "{frame}" + p.name[m.end(1) :]))
        seq = seqs.setdefault(tmpl, _Sequence(tmpl, len(m.group(1))))
        seq.frames.append(int(m.group(1)))
    layers: list[Layer] = []
    reported = _reported_channels(run_dir)
    for seq in seqs.values():
        seq.frames.sort()
        seq.channels = _all_channels(seq, reported)
        groups: dict[str, list[str]] = {}
        for ch in seq.channels:
            if not ch.lower().startswith("crypto"):
                groups.setdefault(_layer_name(ch), []).append(ch)
        layers += [Layer(n, seq, chs) for n, chs in groups.items()]
    return sorted(layers, key=_list_position)


def _reported_channels(run_dir: Path) -> dict[str, list[str]]:
    """Every channel the run wrote, per file pattern, from its run report.
    Empty while the run goes on, or for one that was stopped or is older."""
    out: dict[str, list[str]] = {}
    for p in sorted((run_dir / LOGS_DIR).glob(f"*{REPORT_SUFFIX}")):
        try:
            files = json.loads(p.read_text(encoding="utf-8")).get("files") or {}
            for entry in files.get("passes") or []:
                out[Path(str(entry["pattern"])).name] = [str(c) for c in entry["channels"]]
        except Exception:
            continue
    return out


def _all_channels(seq: _Sequence, reported: dict[str, list[str]]) -> list[str]:
    """The channels of ALL the frames: a mask is only in the files of the
    frames where its object is, so no single file has the whole list."""
    pattern = Path(seq.template).name.replace("{frame}", "#" * seq.pad)
    found = reported.get(pattern)
    if found is None:
        found = list(dict.fromkeys(c for f in seq.frames for c in _channel_names(seq.path(f))))
    known = {c: i for i, c in enumerate(CANONICAL_CHANNEL_ORDER)}
    return sorted(found, key=lambda c: known.get(c, len(known)))


def _channel_names(path: Path) -> list[str]:
    import OpenImageIO as oiio

    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        return []
    try:
        return list(inp.spec().channelnames)
    finally:
        inp.close()


def read_layer(layer: Layer, frame: int) -> np.ndarray:
    """(H, W, C) float32 of just this layer's channels, found by name in this
    frame's own file: the list changes along a shot. One that is not there is black."""
    import OpenImageIO as oiio

    inp = oiio.ImageInput.open(str(layer.seq.path(frame)))
    if inp is None:
        raise OSError(f"cannot open {layer.seq.path(frame)}")
    try:
        spec = inp.spec()
        place = {c: i for i, c in enumerate(spec.channelnames)}
        idx = [place[c] for c in layer.channels if c in place]
        out = np.zeros((spec.height, spec.width, len(layer.channels)), np.float32)
        if idx:
            lo, hi = min(idx), max(idx) + 1
            px = inp.read_image(0, 0, lo, hi, oiio.FLOAT)
            arr = np.asarray(px, dtype=np.float32).reshape(spec.height, spec.width, hi - lo)
            here = [k for k, c in enumerate(layer.channels) if c in place]
            out[..., here] = arr[..., [i - lo for i in idx]]
    finally:
        inp.close()
    return _pad_to_display_window(out, spec)


def _pad_to_display_window(arr: np.ndarray, spec: Any) -> np.ndarray:
    """A crop run writes its box as the EXR data window inside the plate's
    display window; pad it back out so the layer sits over the plate."""
    fw, fh = int(spec.full_width), int(spec.full_height)
    x, y = int(spec.x - spec.full_x), int(spec.y - spec.full_y)
    h, w = arr.shape[:2]
    if (w, h) == (fw, fh) and (x, y) == (0, 0):
        return arr
    if fw < 1 or fh < 1:
        return arr
    out = np.zeros((fh, fw, arr.shape[2]), np.float32)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, fw), min(y + h, fh)
    if x1 > x0 and y1 > y0:
        out[y0:y1, x0:x1] = arr[y0 - y : y1 - y, x0 - x : x1 - x]
    return out


#: Black and white points (depth) or full scale (motion) of a layer on screen.
Range = tuple[float, float]


def layer_to_display(
    layer: Layer, px: np.ndarray, held: list[Range] | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Display RGB in [0, 1], plus a single-channel matte (for the
    over-plate view) when the layer is a mask, a matte or the foreground.

    Depth and motion are stretched to fit the frame. With `held` (an empty list
    to start with) the first frame sets the stretch for the next ones: in
    movement, what flickers is then the pass and not the display."""

    def stretch(measure: Range) -> Range:
        if held is None:
            return measure
        if not held:
            held.append(measure)
        return held[0]

    px = np.nan_to_num(px, nan=0.0, posinf=0.0, neginf=0.0)
    names = [c.rsplit(".", 1)[-1].lower() for c in layer.channels]
    lname = layer.name.lower()
    if px.shape[-1] == 1:
        v = px[..., 0]
        is_matte = lname.startswith(("mask", "matte", "foreground"))
        if is_matte or lname == "ao" or names[0] in ("confidence", "occlusion"):
            m = np.clip(v, 0.0, 1.0)
            return np.repeat(m[..., None], 3, axis=-1), m if is_matte else None
        if held:
            lo, hi = held[0]
        else:
            p1, p99 = np.percentile(v, [1.0, 99.0])
            lo, hi = stretch((float(p1), float(p99)))
        g = np.clip((v - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        return np.repeat(g[..., None], 3, axis=-1), None
    if lname == "normals" and px.shape[-1] >= 3:
        return np.clip(px[..., :3] * 0.5 + 0.5, 0.0, 1.0), None
    if names in (["x", "y"], ["u", "v"]):  # motion vectors: u, v -> red / green around grey
        s = held[0][1] if held else float(np.percentile(np.abs(px), 99.0))
        s = max(stretch((0.0, s))[1], 1e-6)
        rg = np.clip(px / (2 * s) + 0.5, 0.0, 1.0)
        return np.concatenate([rg, np.full_like(rg[..., :1], 0.5)], axis=-1), None
    rgb = px[..., :3]
    if rgb.shape[-1] < 3:  # a matte with two slots
        rgb = np.concatenate([rgb, np.zeros_like(rgb[..., :1])], axis=-1)
    alpha = px[..., 3] if px.shape[-1] >= 4 and names[-1] == "alpha" else None
    disp = np.clip(_linear_to_srgb(np.clip(rgb, 0.0, None)), 0.0, 1.0)
    if alpha is not None and rgb.max() <= 1e-6:  # alpha-only rgba (a matte)
        a = np.clip(alpha, 0.0, 1.0)
        return np.repeat(a[..., None], 3, axis=-1), a
    return disp, None


def summary_lines(run_dir: Path) -> list[str]:
    """Camera + splat solve stats from their JSON reports."""
    out: list[str] = []
    for p in sorted((run_dir / CAMERA_DIR).glob("*.camera.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            q = d.get("quality") or {}
            n_ok = len(d.get("extrinsics") or [])
            n_bad = len(d.get("unregistered_frames") or [])
            err = q.get("aggregate_reprojection_error_px")
            fx = (d.get("intrinsics") or {}).get("fx_px")
            line = f"Camera: {n_ok} frames solved"
            line += f", {n_bad} lost" if n_bad else ""
            line += f", reprojection {float(err):.2f} px" if err is not None else ""
            line += f", focal {float(fx):.0f} px" if fx else ""
            out.append(line)
        except Exception:
            out.append(f"Camera: {p.name} (unreadable report)")
    for p in sorted((run_dir / SPLAT_DIR).glob("*.splat.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            bits = [f"{int(d['gaussians']):,} gaussians"] if d.get("gaussians") else []
            if d.get("holdout_psnr_db") is not None:
                bits.append(f"held-out PSNR {d['holdout_psnr_db']} dB")
            if (d.get("masked_fraction") or 0) > 0.4:
                bits.append(
                    f"{100 * d['masked_fraction']:.0f}% masked: splat background unreliable"
                )
            if d.get("train_seconds") is not None:
                bits.append(f"{d['train_seconds']:.0f} s training")
            out.append("Splat: " + (", ".join(bits) or p.name))
        except Exception:
            out.append(f"Splat: {p.name} (unreadable report)")
    return out


def _read_plate(shot: ShotState, frame: int, shape: tuple[int, int]) -> np.ndarray | None:
    """The plate as display RGB at `shape` (h, w), or None if unreadable."""
    import cv2

    from live_action_aov.io.oiio_io import read_exr

    try:
        px, _ = read_exr(_resolve_frame_path(shot, frame))
    except Exception:
        return None
    px = np.ascontiguousarray(px[..., :3])
    if px.shape[:2] != shape:
        px = cv2.resize(px, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    lin = _preview_to_linear(px, shot.effective_colorspace())
    return np.clip(_linear_to_srgb(lin), 0.0, 1.0)


def _over(plate: np.ndarray, matte: np.ndarray) -> np.ndarray:
    a = matte[..., None] * 0.6
    return plate * (1 - a) + np.array([1.0, 0.25, 0.2], dtype=np.float32) * a


def _to_qimage(rgb: np.ndarray) -> QImage:
    return _qimage_from_rgb_float32(np.ascontiguousarray(rgb, dtype=np.float32))


class OutputPreviewDialog(QDialog):
    def __init__(
        self, shot: ShotState, versions: list[Path], parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Output preview - {shot.name}")
        self.resize(1280, 820)
        self._shot = shot
        self._layers: list[Layer] = []
        self._run: Path | None = None
        self._plate_cache: dict[tuple[int, tuple[int, int]], np.ndarray] = {}
        self._held: list[Range] | None = None  # set once Play is used on a layer

        self._version = QComboBox()
        for v in versions:
            self._version.addItem(v.name, v)
        self._version.currentIndexChanged.connect(self._load_version)
        self._layer_list = QListWidget()
        self._layer_list.currentRowChanged.connect(self._on_layer_changed)
        self._over_plate = QCheckBox("Matte over plate")
        self._over_plate.setChecked(True)
        self._over_plate.toggled.connect(lambda _c: self._look_changed())
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._spin = QSpinBox()
        self._slider.valueChanged.connect(self._spin.setValue)
        self._spin.valueChanged.connect(self._slider.setValue)
        self._slider.valueChanged.connect(self._on_frame_changed)
        self._player = Player(self)
        self._player.frame_ready.connect(self._show_played)
        self._player.playing_changed.connect(self._on_playing_changed)
        self._player.progress.connect(self._on_play_progress)
        self._play_btn = PlayButton()
        self._play_btn.setToolTip(
            "Play or pause (space bar). Loops over the frames of this layer. Depth and "
            "motion keep one display range while you watch the layer in movement."
        )
        self._play_btn.clicked.connect(self.toggle_play)
        self._player.playing_changed.connect(self._play_btn.show_playing)
        self._play_info = QLabel("")
        self._play_info.setStyleSheet("color: #888;")
        space = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        space.setAutoRepeat(False)
        space.activated.connect(self.toggle_play)
        self._image = QLabel()
        self._image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image.setMinimumSize(640, 360)
        self._image.setStyleSheet("background: #111;")
        self._info = QLabel("")
        self._info.setWordWrap(True)
        self._info.setStyleSheet("color: #aaa;")
        open_btn = QPushButton("Open folder")
        open_btn.clicked.connect(lambda: self._open(self._run))
        nk_btn = QPushButton("Open in Nuke")
        nk_btn.clicked.connect(self._open_comp)

        side = QVBoxLayout()
        side.addWidget(QLabel("Version"))
        side.addWidget(self._version)
        side.addWidget(QLabel("Layer"))
        side.addWidget(self._layer_list, stretch=1)
        side.addWidget(self._over_plate)
        side.addWidget(open_btn)
        side.addWidget(nk_btn)
        frame_row = QHBoxLayout()
        frame_row.addWidget(self._play_btn)
        frame_row.addWidget(self._slider, stretch=1)
        frame_row.addWidget(self._spin)
        frame_row.addWidget(self._play_info)
        main = QVBoxLayout()
        main.addWidget(self._image, stretch=1)
        main.addLayout(frame_row)
        main.addWidget(self._info)
        root = QHBoxLayout(self)
        side_w = QWidget()
        side_w.setLayout(side)
        side_w.setFixedWidth(240)
        root.addWidget(side_w)
        root.addLayout(main, stretch=1)
        self._load_version()

    def _load_version(self) -> None:
        self._player.pause()
        self._run = self._version.currentData()
        self._layers = scan_run(self._run) if self._run else []
        self._layer_list.blockSignals(True)
        self._layer_list.clear()
        for layer in self._layers:
            self._layer_list.addItem(layer.name)
        self._layer_list.blockSignals(False)
        frames = sorted({f for layer in self._layers for f in layer.seq.frames})
        lo, hi = (frames[0], frames[-1]) if frames else (0, 0)
        for w in (self._slider, self._spin):
            w.blockSignals(True)
            w.setRange(lo, hi)
            w.setValue(lo)
            w.blockSignals(False)
        lines = summary_lines(self._run) if self._run else []
        if not self._layers:
            lines.insert(0, "No EXR passes in this version.")
        self._info.setText("\n".join(lines))
        if self._layers:
            self._layer_list.setCurrentRow(0)
        else:
            self._image.clear()

    def _layer(self) -> Layer | None:
        row = self._layer_list.currentRow()
        return self._layers[row] if 0 <= row < len(self._layers) else None

    def _on_layer_changed(self, _row: int) -> None:
        self._held = [] if self._player.is_playing() else None
        self._look_changed()

    def _look_changed(self) -> None:
        """Another layer, or the plate on / off: same frame, and keep playing."""
        layer = self._layer()
        if self._player.is_playing() and layer is not None and len(layer.seq.frames) > 1:
            self._start_player(layer)
            return
        self._player.pause()
        self._refresh()

    def _on_frame_changed(self, _frame: int) -> None:
        self._player.pause()  # the user took the slider
        self._refresh()

    def _plate(self, frame: int, shape: tuple[int, int]) -> np.ndarray | None:
        key = (frame, shape)
        if key not in self._plate_cache:
            plate = _read_plate(self._shot, frame, shape)
            if plate is None:
                return None
            self._plate_cache = {key: plate}
        return self._plate_cache[key]

    # --- Play / Pause ---

    def toggle_play(self) -> None:
        if self._player.is_playing():
            self._player.pause()
            return
        layer = self._layer()
        if layer is None or len(layer.seq.frames) < 2:
            return
        if self._held is None:
            self._held = []
        self._start_player(layer)

    def _start_player(self, layer: Layer) -> None:
        shot, held, over = self._shot, self._held, self._over_plate.isChecked()

        def job(frame: int) -> QImage:
            px = _proxy_resize(read_layer(layer, frame), _DISPLAY_LONG_EDGE)
            rgb, matte = layer_to_display(layer, px, held)
            if matte is not None and over:
                plate = _read_plate(shot, frame, (matte.shape[0], matte.shape[1]))
                if plate is not None:
                    rgb = _over(plate, matte)
            return _to_qimage(rgb)

        key = (str(self._run), layer.seq.template, layer.name, over, id(held))
        self._player.set_source(key, job, QPixmap.fromImage)
        self._player.play(layer.seq.frames, self._slider.value())

    def _show_played(self, frame: int, pixmap: object) -> None:
        if not isinstance(pixmap, QPixmap):
            return
        for w in (self._slider, self._spin):
            w.blockSignals(True)
            w.setValue(frame)
            w.blockSignals(False)
        self._show(pixmap)

    def _on_playing_changed(self, playing: bool) -> None:
        if not playing:
            self._play_info.setText("")

    def _on_play_progress(self, ready: int, total: int) -> None:
        done = ready >= total or not self._player.is_playing()
        self._play_info.setText("" if done else f"caching {ready}/{total}")

    def _show(self, pixmap: QPixmap) -> None:
        self._image.setPixmap(
            pixmap.scaled(
                self._image.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def done(self, result: int) -> None:
        self._player.shutdown()
        super().done(result)

    def _refresh(self) -> None:
        layer = self._layer()
        if layer is None:
            return
        frame = self._slider.value()
        if frame not in layer.seq.frames:
            self._image.setText(f"{layer.name}: no file for frame {frame}")
            return
        with DECODE_LOCK:
            try:
                px = _proxy_resize(read_layer(layer, frame), _DISPLAY_LONG_EDGE)
            except Exception as e:
                self._image.setText(f"Could not read {layer.name}: {e}")
                return
            rgb, matte = layer_to_display(layer, px, self._held)
            if matte is not None and self._over_plate.isChecked():
                plate = self._plate(frame, (matte.shape[0], matte.shape[1]))
                if plate is not None:
                    rgb = _over(plate, matte)
        self._show(QPixmap.fromImage(_to_qimage(rgb)))

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if not self._player.is_playing():  # the next frame fits by itself
            self._refresh()

    def _open_comp(self) -> None:
        if self._run is None:
            return
        comps = sorted(self._run.glob("*.nk"))  # the comp; camera .nk lives in camera/
        self._open(comps[0] if comps else self._run)

    @staticmethod
    def _open(path: Path | None) -> None:
        if path is None:
            return
        from PySide6.QtCore import QUrl

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


__all__ = [
    "Layer",
    "OutputPreviewDialog",
    "layer_to_display",
    "read_layer",
    "scan_run",
    "summary_lines",
]
