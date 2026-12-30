"""Shot-level state model for the prep GUI.

One `ShotState` per plate folder the user has loaded into the session.
Holds everything the three panels need to render consistently:

- identity    (name, folder, pattern, frame range, resolution)
- detected    (colorspace auto-detect result + provenance)
- override    (user's explicit colorspace override; `None` = use auto)
- transform   (current display-transform knobs — exposure EV etc.)
- ui state    (current frame index being previewed, view mode radio)

Panels mutate this via the `update()` convenience and connect to the
`changed` signal to refresh. The MainWindow owns the list of states
and the "currently selected" pointer.

This is GUI-local — deliberately NOT the core `Shot` pydantic model
from `core.job`, because the GUI's state is a superset (UI radios,
scrub position, auto-detect provenance, …) and the `Shot` must stay
serialization-focused for the CLI handoff. When the user clicks
Submit in a future milestone, `ShotState.to_shot()` will project the
relevant bits into a core `Shot` for the executor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from PySide6.QtCore import QObject, Signal

from live_action_aov.io.colorspace_detect import DetectedColorspace

ViewMode = Literal["original", "transformed", "compare"]


@dataclass
class ClickInstance:
    """One object the user seeded interactively (click-to-mask, v0.3).

    The serializable prompt spec for SAM 3's video tracker: a name (→
    Cryptomatte manifest name + `mask.<name>` label), the frame the user
    clicked on, foreground/background points, and an optional box — all in
    PLATE pixel coordinates. This is what makes the interaction reproducible
    headlessly: the executor replays these prompts via the tracker's
    `add_inputs_to_inference_session(input_points=…, input_boxes=…)`, no human
    in the loop — the same seed→propagate→Cryptomatte path the text-concept
    matte already uses.
    """

    name: str
    seed_frame: int
    # (x, y, label) in plate px; label 1 = foreground/include, 0 = background/exclude.
    points: list[tuple[float, float, int]] = field(default_factory=list)
    # Optional box (x1, y1, x2, y2) in plate px; None = points only.
    box: tuple[float, float, float, float] | None = None
    # Per-object soft-edge ENGINE: "" = the shot's run engine (Passes tab);
    # "vitmatte" | "birefnet" | "chromakey" | "rvm" | "ltx" route THIS object's
    # mask.<name> refinement to that engine at submit (and drive its
    # preview). The right engine depends on the object: portrait weights on
    # a person, trimap/chroma on cars, plants, props.
    refiner: str = ""
    # Which of the four `matte.rgba` slots this object's soft matte goes to:
    # "" = the ranking decides, "r" | "g" | "b" | "a" = that one (the comp
    # knows where to find the hero without opening the header).
    slot: str = ""


@dataclass
class ShotState:
    """Per-shot GUI state. See module docstring."""

    name: str
    folder: Path
    sequence_pattern: str
    frame_range: tuple[int, int]
    resolution: tuple[int, int]
    pixel_aspect: float = 1.0

    # Auto-detect result; `override` takes precedence when set.
    detected: DetectedColorspace | None = None
    override: str | None = None

    # Preview state
    current_frame: int = 0
    view_mode: ViewMode = "transformed"
    exposure_ev: float = 0.0

    # Auto-exposure analysis — computed once per shot when it's added,
    # seeds `exposure_ev` so the first view looks correct without any
    # slider movement. `auto_ev_source` is one of: "auto", "manual",
    # "disabled", "no_samples" — surfaced in the inspector.
    auto_ev: float | None = None
    auto_ev_source: str = ""
    sampled_luma: float | None = None

    # Models the user has enabled — keys from
    # `gui.pass_catalog.PASS_CATALOG`. A single ShotState can have
    # multiple models per category (e.g. both `depth_anything_v2` and
    # `depthpro`); the submit worker expands virtual entries (matte
    # combos) into concrete plugin names for the executor.
    enabled_models: list[str] = field(default_factory=list)

    # "Start from" (Passes tab): the earlier version ("v003") the next run
    # adds the 3D background to; "" = a run of its own. Runtime only: never
    # saved, and `enabled_models` keeps the artist's own ticks meanwhile.
    add_to: str = ""

    @property
    def run_models(self) -> list[str]:
        """The catalog keys the next run uses."""
        return ["splat_only"] if self.add_to else self.enabled_models

    # What SAM 3 should detect, for the Matte AND Cryptomatte passes
    # (both run the `sam3_matte` detector). Comma-separated free text,
    # e.g. "person, red car, dog". Empty = the pass's built-in default
    # list (person/vehicle/tree/building/sky/water/animal). SAM 3 only
    # finds the concepts you prompt — an empty/black matte usually just
    # means the subject wasn't on the list.
    sam3_concepts: str = ""

    # Interactive click-to-mask prompts (v0.3). Each entry is one object the
    # user seeded by clicking in the viewport; serialized into the
    # `sam3_matte` pass's `prompt_instances` param at submit time. Empty = the
    # text-concept path only. Both can coexist (named clicks + concepts).
    click_instances: list[ClickInstance] = field(default_factory=list)

    # Refine EVERY tracked object's edges into soft alpha (not just the 4 hero
    # matte slots): the active refiner emits soft `mask.<label>` channels that
    # replace SAM 3's hard ones. Premium "all-objects soft" delivery; slower
    # (one refine per object). Injected as the refiner's `refine_all_masks`
    # param at submit time.
    refine_all_masks: bool = False

    # BiRefNet decides the whole outline (SAM 3 only gates leaks) instead of
    # just the edge band around SAM's shape. Injected as `outline="refiner"`.
    refiner_outline: bool = False

    # Small subjects (crowds): "off" | "auto" | "max" - SAM 3 also looks at
    # zoomed tiles of the frame. Injected as the sam3_matte `small_objects`.
    small_objects: str = "auto"

    # Crowd mode: SAM 3.1 also tracks the zoomed tiles as their own clips
    # (one ID per person in a dense crowd of small people). Much slower and
    # needs a big card, so per shot and off by default; never copied by
    # "Apply passes to all shots". Injected as the sam3_matte `sam31_tiles`.
    crowd_mode: bool = False

    # Detector + tracker for the concepts: "sam3" (built in) or "sam3.1"
    # (Meta's SAM 3.1 Object Multiplex in its own Python 3.12 environment,
    # LAOV_SAM31_PYTHON). Injected as the sam3_matte `detector`.
    detector: str = "auto"

    # Camera track: when COLMAP and the rotation-only fallback both fail,
    # solve from the metric depth of the middle frame (depth-anchored PnP).
    # Injected as the camera_pycolmap `pnp_fallback`.
    camera_pnp_fallback: bool = True

    # "Steady normals" (Passes tab): average the per-frame normals over a few
    # frames along the motion. On for a new shot, off for a session saved
    # before it was. Needs a Motion pass. Injected as `stabilise`.
    steady_normals: bool = True

    # Work range: the frames to PROCESS, inside `frame_range` (the whole
    # plate, which the viewer keeps scrubbing). None = every plate frame.
    work_range: tuple[int, int] | None = None

    # Crop: process one box of the plate only, (x, y, w, h) in plate px,
    # origin top-left; drawn in the viewer from the Output tab. None = the
    # whole frame. The EXRs keep the plate as display window with the crop
    # as data window. Camera + splat need the whole frame and refuse it.
    crop: tuple[int, int, int, int] | None = None

    # Which soft-edge refiner weights to use, per shot — drives BOTH the
    # Masks-tab preview and the submit. Empty = the pass default (portrait).
    # HF model id string (e.g. "ZhengPeng7/BiRefNet-matting").
    refiner_model: str = ""

    # The RUN's default engine for objects without a per-object pin:
    # "birefnet" | "vitmatte" | "chromakey" | "rvm" | "ltx_whole" (LTX Alpha
    # once on the whole frame, split by object). BiRefNet weight variants
    # ride on refiner_model.
    default_engine: str = "ltx_whole"

    # Masks-tab PREVIEW override: which refiner engine the seed-frame
    # preview applies, independent of the run choice on the Passes tab —
    # so you can eye-compare algorithms per shot before committing.
    # "auto" = mirror the run setting. Other values: "vitmatte", "rvm",
    # "birefnet:<model_id-or-empty-for-default>".
    preview_refiner: str = "auto"

    # --- Legacy M2 surface kept as properties below ---
    # Other code that still references `enabled_passes` / `pass_backends`
    # will need to migrate to `enabled_models` over time. The Inspector
    # and SubmitWorker already use the new field.

    @property
    def enabled_passes(self) -> list[str]:
        """Backwards-compat shim. Returns the unique category names
        derived from `enabled_models` so existing refresh-gate logic
        (e.g. "at least one pass enabled?") keeps working without
        being rewritten."""
        from live_action_aov.gui.pass_catalog import PASS_CATALOG

        key_to_category: dict[str, str] = {
            e.key: cat.lower() for cat, entries in PASS_CATALOG.items() for e in entries
        }
        seen: set[str] = set()
        out: list[str] = []
        for k in self.run_models:
            cat = key_to_category.get(k)
            if cat and cat not in seen:
                out.append(cat)
                seen.add(cat)
        return out

    # Where a run lands (core.output_layout), every run a new v###:
    #   "plate" -> <plate parent>/<plate folder>_utility/v###/ (default)
    #   "root"  -> <output_external_root>/<external_name>/v###/
    output_mode: str = "plate"
    output_external_root: Path | None = None
    # Empty string → falls back to the shot's name. Lets the user
    # type custom names like `v001` or `linear_plates` without
    # touching the name field having to mean "whatever the shot is
    # called this session".
    output_external_name: str = ""
    # A movie plate: the .mov / .mp4 the frames in `folder` were decoded
    # from (`io.movie_ingest`). Its shot folder sits next to the movie,
    # `<movie dir>/<movie name>_utility/`, and `folder` is that folder's
    # `source/`. None for image-sequence plates.
    source_movie: Path | None = None

    # Proxy resolution for fast iterations. `None` = plate-native.
    # Long-edge target in pixels — 1920 = 1080p, 1280 = 720p,
    # 960 = 540p. Applied as a resize-on-read wrapper in the
    # executor; sidecars land at the proxy resolution (big disk
    # savings on 4K / 6K plates).
    proxy_long_edge: int | None = None

    # Anamorphic plates: run the passes de-squeezed and write them back at
    # the plate's squeeze (`Shot.desqueeze`). Per shot, next to the pixel
    # aspect it acts on.
    desqueeze: bool = True
    # A quarter-size EXR per frame for trackers (`Shot.tracker_proxy`); also
    # turns on the flow's forward-backward error channels. Session-wide.
    tracker_proxy: bool = False

    # Sidecar delivery: EXR codec + bit depth. Defaults = lossless float32
    # (historic output). Bandwidth-bound jobs pick a compact lossy delivery
    # (e.g. dwab:45 + float16) in the Output tab. Cryptomatte is auto-split
    # to a lossless float32 sibling by the writer when needed.
    delivery_compression: str = "zips"
    delivery_dtype: str = "float32"
    # "multilayer" (one EXR, every pass a layer) or "per_pass" (one EXR
    # sequence per pass in its own subfolder). A <shot>.comp.nk is written
    # either way.
    delivery_layout: str = "multilayer"
    # File naming template (`core.output_layout.NAMING_PRESETS`); "" = the
    # default `{shot}_{version}.{pass}.{frame}.{ext}`. Session-wide like
    # the other Output settings.
    naming: str = ""

    # Per-shot queue flag. The list panel renders a checkbox beside
    # each shot; Submit local iterates every queued shot in order.
    queued: bool = True

    # Submit status lifecycle: "new" → "queued" → "running" → "done" /
    # "failed" / "cancelled" / "skipped". The shot list renders this as an icon + colour; the
    # Submit button disables while running.
    status: str = "new"
    last_error: str = ""
    last_sidecar_dir: Path | None = None
    # The last run's report (runtime only, like the status): its one-line
    # summary and its "needs a human" reasons.
    last_report_summary: str = ""
    last_needs_human: list[str] = field(default_factory=list)
    # Passes of the last run that did not run as asked: "" | "fallback" |
    # "failed" | "skipped" (by the artist) for the mark on the row, one line
    # each for the tooltip.
    last_run_mark: str = ""
    last_pass_issues: list[str] = field(default_factory=list)
    last_skipped: list[str] = field(default_factory=list)
    # "Do it later": waiting at the end of the batch, to start again.
    put_off: bool = False

    def resolve_output_dir(self) -> Path | None:
        """The shot's folder (its versions live inside it): next to the
        plate, or under the chosen root (None until one is chosen)."""
        if self.output_mode == "plate":
            from live_action_aov.core.output_layout import plate_sibling_dir

            if self.source_movie is not None:
                # Next to the movie (the frames' own folder is inside it).
                movie = Path(self.source_movie)
                return plate_sibling_dir(movie.parent / movie.stem, self.output_external_name)
            return plate_sibling_dir(self.folder, self.output_external_name)
        if self.output_external_root is None:
            return None
        return self.output_external_root / (self.output_external_name.strip() or self.name)

    def effective_frame_range(self) -> tuple[int, int]:
        """The frames a run processes: the work range clipped to the plate."""
        first, last = self.frame_range
        if self.work_range is None:
            return (first, last)
        a, b = sorted((int(self.work_range[0]), int(self.work_range[1])))
        return (min(max(a, first), last), min(max(b, first), last))

    def effective_colorspace(self) -> str:
        """Return the colorspace the preview should use."""
        if self.override is not None and self.override != "auto":
            return self.override
        if self.detected is not None:
            return self.detected.detected
        return "lin_rec709"

    def colorspace_choices(self) -> tuple[str, ...]:
        """The colourspaces only the artist can choose between, or ()."""
        if self.detected is None or (self.override is not None and self.override != "auto"):
            return ()
        return self.detected.choices

    def colorspace_label(self) -> str:
        """One-line UI string for the inspector's current-colorspace
        status. Surfaces the provenance verbatim — that's the whole
        point of this work."""
        if self.override is not None and self.override != "auto":
            return f"override: {self.override}"
        if self.detected is None:
            return "auto: (not yet probed)"
        if self.detected.choices:
            return self.detected.reason
        return f"auto: {self.detected.detected} ({self.detected.reason})"


class ShotRegistry(QObject):
    """Session-level list of ShotStates + current selection.

    Emitted signals let the three panels stay in sync without
    back-references: a panel listens for `shot_added` or
    `current_changed`, pulls the state, refreshes itself.
    """

    shot_added = Signal(object)  # ShotState
    shot_removed = Signal(object)  # ShotState
    current_changed = Signal(object)  # ShotState | None
    shot_updated = Signal(object)  # ShotState — colorspace override / view / etc.

    def __init__(self) -> None:
        super().__init__()
        self._shots: list[ShotState] = []
        self._current: ShotState | None = None

    def shots(self) -> list[ShotState]:
        return list(self._shots)

    def current(self) -> ShotState | None:
        return self._current

    def add(self, shot: ShotState) -> None:
        self._shots.append(shot)
        self.shot_added.emit(shot)
        if self._current is None:
            self.set_current(shot)

    def remove(self, shot: ShotState) -> None:
        if shot not in self._shots:
            return
        self._shots.remove(shot)
        if self._current is shot:
            self._current = self._shots[0] if self._shots else None
            self.current_changed.emit(self._current)
        self.shot_removed.emit(shot)

    def set_current(self, shot: ShotState | None) -> None:
        if shot is not None and shot not in self._shots:
            raise ValueError("Shot is not registered.")
        if shot is self._current:
            return
        self._current = shot
        self.current_changed.emit(shot)

    def notify_updated(self, shot: ShotState) -> None:
        """Panels that mutated a shot call this so others refresh."""
        if shot in self._shots:
            self.shot_updated.emit(shot)


__all__ = ["ClickInstance", "ShotRegistry", "ShotState", "ViewMode"]
