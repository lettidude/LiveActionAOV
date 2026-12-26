# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Pass plugin contract.

Every built-in and third-party pass subclasses `UtilityPass` and is discovered
via the `live_action_aov.passes` entry point group (design §24).

The types here are the comper-visible contract (channel names, license flags,
temporal mode) and the DAG-visible contract (provides/requires artifacts,
channel declarations). Resizing, smoothing, and metadata recording all run
off these declarations without pass-specific special cases.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import Enum
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from live_action_aov.core import cancel

LicenceLevel = Literal["free", "conditions", "research"]


class License(BaseModel):
    """Per-plugin license declaration.

    Three levels, see `level`:

    - ``free``: paid work is fine (`commercial_use=True`);
    - ``conditions``: paid work is fine once `conditions` are met
      (`commercial_use=True`): one line for the artist, with `terms_url`. Shown
      once in the app, printed by the CLI, written in the header and the report;
    - ``research``: `commercial_use=False`. The CLI needs `--allow-noncommercial`
      (design §17) and the app asks before each run.

    `commercial_tool_resale` is used to distinguish models like CorridorKey
    where outputs are commercially OK but the tool/inference itself cannot be
    resold.
    """

    spdx: str
    commercial_use: bool
    commercial_tool_resale: bool = True
    notes: str = ""
    conditions: str = ""
    terms_url: str = ""

    @property
    def level(self) -> LicenceLevel:
        if not self.commercial_use:
            return "research"
        return "conditions" if self.conditions else "free"


class MacSupport(str, Enum):
    """What a pass is expected to do on an Apple Silicon Mac.

    Expectations, not results: `DeviceSupport.mac_verified` stays False
    until the pass has been run on a real Mac.
    """

    MPS = "mps"  # runs on the Apple GPU
    MPS_FP32 = "mps_fp32"  # runs on the Apple GPU in fp32 only (no fp16 / bf16)
    CPU = "cpu"  # no GPU model: the same code on any machine
    CPU_ONLY = "cpu_only"  # a GPU model kept on the CPU on a Mac (Apple GPU off for it)
    UNAVAILABLE = "unavailable"  # needs CUDA, or too heavy for a Mac
    UNKNOWN = "unknown"  # not declared (third-party passes)


class DeviceSupport(BaseModel):
    """Per-pass device declaration, read by `core.device.pick_device`,
    `liveaov doctor` and the GUI submit check.

    `devices`: the torch devices the pass can be placed on, in no order
    (the order is CUDA, MPS, CPU). The default is what every pass did
    before Mac support: CUDA, else the CPU.
    """

    model_config = ConfigDict(frozen=True)

    devices: tuple[str, ...] = ("cuda", "cpu")
    mac: MacSupport = MacSupport.UNKNOWN
    mac_verified: bool = False
    mac_notes: str = ""

    def mac_label(self) -> str:
        """One short phrase for the doctor table and the submit dialog."""
        base = {
            MacSupport.MPS: "Apple GPU",
            MacSupport.MPS_FP32: "Apple GPU, fp32",
            MacSupport.CPU: "CPU (no GPU model)",
            MacSupport.CPU_ONLY: "CPU on a Mac (Apple GPU off)",
            MacSupport.UNAVAILABLE: "not available on Mac",
            MacSupport.UNKNOWN: "unknown",
        }[self.mac]
        if self.mac in (MacSupport.UNAVAILABLE, MacSupport.UNKNOWN):
            return base
        return base if self.mac_verified else f"{base} (unverified)"


class PassType(str, Enum):
    """Pass family. The v2+ values are declared now so the architecture flows
    through them from day one (design §14, decision 5)."""

    GEOMETRIC = "geometric"
    MOTION = "motion"
    SEMANTIC = "semantic"
    RADIOMETRIC = "radiometric"
    CAMERA = "camera"
    SCENE_3D = "scene_3d"


class TemporalMode(str, Enum):
    """How a pass consumes time.

    - `PER_FRAME`: one frame in, one frame out. Temporal smoother applies.
    - `VIDEO_CLIP`: whole clip at once (e.g. DepthCrafter window).
    - `SLIDING_WINDOW`: overlapping chunks.
    - `PAIR`: two adjacent frames (e.g. RAFT).
    """

    PER_FRAME = "per_frame"
    VIDEO_CLIP = "video_clip"
    SLIDING_WINDOW = "sliding_window"
    PAIR = "pair"


class ChannelSpec(BaseModel):
    """One output channel in the sidecar EXR.

    The ExrSidecarWriter walks these to assemble the output. Dynamic channels
    (e.g. `mask.<concept>` from the matte pass) may be returned by
    `postprocess()` without pre-declaration as long as they follow the naming
    conventions in `io/channels.py` (design §5.1).
    """

    name: str
    dtype: Literal["float16", "float32"] = "float32"
    description: str = ""


class SidecarSpec(BaseModel):
    """A non-EXR sidecar a pass emits (JSON, Alembic, Nuke script, etc.).

    v1 only uses EXR and JSON; v2a adds `abc` and `nk`; v2b adds `fbx`; v3
    adds `ply` for Gaussian Splats. The shape is declared now so the writer
    registry flows through from day one (design §20.10).
    """

    name: str
    format: Literal["exr", "json", "abc", "fbx", "ply", "nk"] = "exr"


class UtilityPass(ABC):
    """Abstract base class every pass implements.

    Subclasses are plain Python classes (not Pydantic) because they carry
    heavy runtime state (loaded models, tensors). The class-level attributes
    are the declarative contract; the three lifecycle methods are the
    inference pipeline.

    Construction should be cheap: lazy-load weights in `infer` or via a
    separate `setup()` if needed, not in `__init__`. The scheduler may
    instantiate many passes during planning without running any of them.
    """

    # --- Identity ---
    name: str
    version: str
    license: License
    pass_type: PassType

    # --- Resource planning ---
    # (w, h) -> estimated VRAM in GB for a single inference call
    vram_estimate_gb_fn: Callable[[int, int], float] = staticmethod(lambda w, h: 0.0)
    model_native_resolution: tuple[int, int] | None = None
    supports_tiling: bool = False
    # Where the model can run (CUDA / Apple GPU / CPU) and what is expected
    # on a Mac. Default = CUDA, else the CPU; Mac unknown.
    device_support: DeviceSupport = DeviceSupport()
    # True for passes that only make sense on the whole plate (a camera
    # solve, the Gaussian splat): the executor refuses them when the shot
    # has a crop, instead of solving from a quarter of the image.
    needs_full_frame: bool = False
    # Long clips are run in overlapping windows of frames so host RAM stays
    # bounded (`executors.local`). True = this pass gives the same result
    # for a frame whether it sees the whole clip or a window around it
    # (per-frame and pair passes, given the clip-level decisions from
    # `probe_clip`). False (the default, the safe side) = it must see the
    # whole clip: trackers, camera solves, video models with clip context.
    window_safe: bool = False
    # A window-safe pass whose result still differs a little from window
    # to window (a generative matte levelled per call): its channels are
    # cross-faded over the first frames after each cut.
    window_crossfade: bool = False
    # Set by the executor before `run_shot`. `run_notes`: one dict per pass
    # and run, the same in every window, for what a later window should know
    # of the earlier ones. `core_range`: the frames this window writes
    # (without its frames of context); None = all it is given.
    run_notes: dict[str, Any] | None = None
    core_range: tuple[int, int] | None = None

    # --- Temporal behavior ---
    temporal_mode: TemporalMode = TemporalMode.PER_FRAME
    temporal_window: int | None = None

    # --- Colorspace expectation ---
    # What colorspace the pass wants to receive from the display transform.
    # Most AI models trained on display-referred data want "srgb_display".
    input_colorspace: str = "srgb_display"

    # --- Dependency graph (DAG) ---
    produces_channels: list[ChannelSpec] = []
    produces_sidecars: list[SidecarSpec] = []
    provides_artifacts: list[str] = []
    requires_artifacts: list[str] = []
    # Soft deps: consumed when an upstream pass provides them, ignored
    # otherwise (DAG orders the pass after the provider if present).
    optional_artifacts: list[str] = []
    # A pass that can fail because of the FOOTAGE (a camera solve on a
    # locked-off or panning shot): the executor logs the failure and keeps
    # the rest of the run instead of throwing away the mattes with it.
    footage_dependent: bool = False

    # --- Smoother wiring ---
    # Which of this pass's channels the temporal smoother should touch when
    # `smooth: auto` is enabled. Channels omitted from this list are never
    # smoothed even if the pass is PER_FRAME. Default empty = "nothing to
    # smooth" (used by the flow pass itself and by stubs).
    smoothable_channels: list[str] = []

    @classmethod
    def smoothable_for(cls, params: dict[str, Any]) -> list[str]:
        """`smoothable_channels` for this configuration. A pass whose params
        switch outputs off narrows it, so it never smooths a channel another
        pass wrote (MoGe-3 serving only normals next to VDA's Z)."""
        return list(cls.smoothable_channels)

    @classmethod
    def depth_in_metres(cls, params: dict[str, Any]) -> bool:
        """True if this configuration writes Z in metres (bigger = farther),
        not a relative 0 to 1 depth (bigger = nearer)."""
        return "depth_metric" in cls.provides_artifacts and bool(params.get("emit_depth", True))

    @classmethod
    def stabilisable_for(cls, params: dict[str, Any]) -> list[str]:
        """Channels the opt-in window stabiliser touches when this pass sets
        `stabilise`. The smoothable ones; for a pass with none (video
        models), its declared image channels (depth, normals, mattes,
        shading), never confidences or raw copies."""
        chans = cls.smoothable_for(params)
        if chans:
            return chans
        from live_action_aov.post.temporal_stabilise import default_stabilisable

        return default_stabilisable([c.name for c in cls.produces_channels])

    # --- Pass parameters (populated from YAML via `configure`) ---
    params: dict[str, Any]

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = dict(params or {})

    # --- Lifecycle ---
    @abstractmethod
    def preprocess(self, frames: np.ndarray) -> Any:
        """Convert plate pixels → model input tensor.

        Input: (N, H, W, C) float32 numpy array in this pass's
        `input_colorspace`. Output: whatever the model wants (usually
        torch.Tensor on device).
        """

    @abstractmethod
    def infer(self, tensor: Any) -> Any:
        """Run the model. Output shape is model-defined."""

    @abstractmethod
    def postprocess(self, tensor: Any) -> dict[str, np.ndarray]:
        """Convert model output → `{channel_name: array}` matching
        `produces_channels`.

        Each array should be (H, W) float32 at plate resolution. The ExrSidecarWriter
        packs them into the sidecar using the channel name as the EXR layer path.
        """

    # --- Shot-level iteration (overridable) ---
    def run_shot(
        self,
        reader: Any,
        frame_range: tuple[int, int],
    ) -> dict[int, dict[str, np.ndarray]]:
        """Run the pass across a shot's frame range.

        Default implementation: one preprocess → infer → postprocess call per
        frame (for PER_FRAME passes). PAIR / VIDEO_CLIP passes override this
        to handle batched or paired inference and still return a per-frame
        `{frame_idx: {channel_name: array}}` dict.

        Passes may also populate internal state that `emit_artifacts()` later
        exposes to post-processors and downstream passes.
        """
        out: dict[int, dict[str, np.ndarray]] = {}
        for f in range(frame_range[0], frame_range[1] + 1):
            cancel.stop_point()
            frame, _ = reader.read_frame(f)
            model_in = self.preprocess(frame[None, ...])
            model_out = self.infer(model_in)
            out[f] = self.postprocess(model_out)
        return out

    def probe_clip(self, reader: Any, frame_range: tuple[int, int]) -> dict[str, Any]:
        """Clip-level decisions of a window-safe pass, as params.

        Called once on the WHOLE frame range before a run in windows; the
        returned params are merged into the pass's params for every window,
        so a decision taken once per shot (a field of view, a letterbox box)
        is the same in each. Default: nothing to pin.
        """
        return {}

    def emit_artifacts(self) -> dict[str, dict[int, Any]]:
        """Return any non-channel artifacts produced by this pass.

        Format: `{artifact_name: {frame_idx: value}}`. Called once per shot,
        after `run_shot` completes. Default: empty. Flow publishes
        `forward_flow` / `backward_flow` / `occlusion_mask` here.

        `value` is usually a numpy array, but the framework doesn't enforce
        the type — passes that publish richer structures (e.g. SAM 3's
        per-track mask stacks, a ranked instance list) can stash whatever
        shape they like, and downstream consumers read it by convention.
        """
        return {}

    # --- Resource lifecycle ---
    def unload(self) -> None:
        """Release GPU/model state after this pass's `run_shot` completes.

        The executor calls this between passes (then empties the CUDA cache),
        so peak VRAM stays at the single heaviest pass rather than the sum of
        every model in the job. Without it a multi-pass / multi-shot session
        accumulates resident models until it OOMs (a 5-pass stack crashed on
        the 2nd shot loading SAM 3 on top of the first shot's models).

        Default nulls the common model/pipeline/processor attributes so they
        become GC-able. Passes that hold heavy state under other names should
        override and null those too.
        """
        for attr in (
            "_model",
            "_pipe",
            "_det_model",
            "_trk_model",
            "_det_processor",
            "_trk_processor",
            "_image_processor",
        ):
            if getattr(self, attr, None) is not None:
                setattr(self, attr, None)

    # --- Non-EXR sidecar emission ---
    def emit_sidecars(self, shot: Any) -> dict[str, Any]:
        """Write any non-EXR sidecars (JSON / .nk / .ply ...) this pass
        produces and return `{tag: path}` for the executor to merge into
        `shot.sidecars`. Called once per shot, after `run_shot`. Default
        is a no-op. `shot` is typed Any to keep this module free of a
        circular import on `Shot`.
        """
        del shot
        return {}

    # --- Run report ---
    def report_fields(self) -> dict[str, Any]:
        """Fields this pass adds to its entry in the run report
        (`core.run_report.PassContribution`: engine, fallbacks, objects,
        metrics, verdict, warnings, needs_human, section + summary, extra).
        Called after `run_shot` (also after a failure), before `unload`.
        Default: nothing - the executor already records status, timings,
        peak VRAM / RAM and the channels written. Must be cheap and must
        not raise (an error is logged and ignored)."""
        return {}

    # --- Cross-pass artifact consumption ---
    def ingest_artifacts(self, artifacts: dict[str, dict[int, Any]]) -> None:
        """Receive the full artifact dict produced by upstream passes.

        Called by the executor *once per shot*, before `run_shot`, iff this
        pass declares any `requires_artifacts`. Default is a no-op — passes
        that genuinely need upstream data (e.g. the RVM refiner reading
        SAM 3's `sam3_hard_masks`) override this to stash references on
        `self` and read them during `run_shot`.

        The dict is shared, not copied — do not mutate it.
        """

    # --- Convenience ---
    @classmethod
    def missing_setup(cls, params: dict[str, Any] | None = None) -> str:
        """Why this pass cannot run on this machine ("" = it can): its own
        environment or a library that is installed apart is not there. Asked
        before a run and to mark the pass "not installed" in the GUI, so it
        must be cheap (no model loading, no network). Model files are checked
        elsewhere (`models.readiness`)."""
        del params
        return ""

    @classmethod
    def wanted_model_ids(cls, params: dict[str, Any] | None = None) -> list[str] | None:
        """Manifest ids this configuration loads, for a pass whose params
        choose between models. None (the default) = the manifest's own
        default set for the pass (`models.readiness`)."""
        del params
        return None

    @classmethod
    def declared_license(cls) -> License:
        """Return the license of the *class* (bypasses instance state).

        Used by the CLI license gate before instantiation so we never
        construct a pass just to check if it's allowed to run.
        """
        lic = getattr(cls, "license", None)
        if not isinstance(lic, License):
            raise TypeError(
                f"{cls.__name__} must declare a class-level `license: License` attribute"
            )
        return lic


class PassProtocolError(RuntimeError):
    """Raised when a pass violates the plugin contract (e.g. missing channel
    in `postprocess()` output, wrong dtype, etc.)."""


class DisplayTransformParams(BaseModel):
    """Per-shot display transform configuration (design §7).

    Duplicated here rather than in `io/display_transform.py` so `Shot` can
    reference it without a circular import. The algorithm implementation
    lives in io/.
    """

    model_config = ConfigDict(extra="forbid")

    input_colorspace: str = "auto"
    auto_exposure_enabled: bool = True
    exposure_anchor: Literal["median", "p75", "mean_log"] = "median"
    exposure_target: float = 0.18
    sample_frames: int = 10
    tonemap: str = "agx"
    output_eotf: Literal["srgb", "rec709", "linear"] = "srgb"
    manual_exposure_ev: float | None = None
    clamp: bool = True
    # Computed during analysis; None until `analyze_clip` has run.
    computed_exposure_ev: float | None = Field(default=None)


__all__ = [
    "ChannelSpec",
    "DeviceSupport",
    "DisplayTransformParams",
    "License",
    "MacSupport",
    "PassProtocolError",
    "PassType",
    "SidecarSpec",
    "TemporalMode",
    "UtilityPass",
]
