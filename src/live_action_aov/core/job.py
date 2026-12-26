# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Job / Shot / Task — the data model that moves through the pipeline.

Shot is the human-prepared unit; Job is the execution unit (a Shot plus a
pass list plus farm-shaped fields); Task is the farm chunk (unused in v1 but
already shaped for v2 Deadline — design §14, decision 1).

YAML round-trip is first-class: both CLI and GUI read/write YAML as the
source of truth (design §12).
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from live_action_aov.core.pass_base import DisplayTransformParams

ShotStatus = Literal[
    "new",
    "analyzed",
    "reviewed",
    "queued",
    "running",
    "done",
    "failed",
    "cancelled",
    "skipped",
]


class PassConfig(BaseModel):
    """One pass invocation in a job: plugin name + user-supplied params."""

    model_config = ConfigDict(extra="forbid")

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class PostConfig(BaseModel):
    """One post-processor invocation in a job (e.g. temporal smoother).

    Post-processors are NOT passes — they mutate per-frame channel outputs
    after all passes have run. Resolved via the `live_action_aov.post`
    entry-point group (design §9).
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class Shot(BaseModel):
    """Human-prepared ingest unit: a folder of EXRs plus transform + passes.

    Pixel aspect is carried through to every EXR header. By default the
    passes work in plate pixels (design §8.2); `desqueeze` runs them on
    square pixels instead and writes the passes back at the plate's squeeze.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    name: str
    folder: Path
    sequence_pattern: str
    frame_range: tuple[int, int]
    resolution: tuple[int, int]
    pixel_aspect: float = 1.0
    colorspace: str = "auto"

    transform: DisplayTransformParams = Field(default_factory=DisplayTransformParams)
    # Add the job's passes to an earlier run: its version folder, next to
    # `output_dir`. What they need from others is read back from it and the
    # comp reads both versions (`core.earlier_run`). None = a run of its own.
    add_to: Path | None = None

    # Toggle the executor-side display transform wire-up. Off by default
    # so synthetic-array unit tests keep their pass-through behaviour; the
    # CLI flips it on (--display-transform) for real scene-referred plates.
    apply_display_transform: bool = False
    passes_enabled: list[str] = Field(default_factory=list)
    pass_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)

    # Dict not single path — Shot.sidecars holds multiple output types from
    # v2a onward (utility/camera/scene) (design §14, decision 9).
    sidecars: dict[str, Path] = Field(default_factory=dict)

    # Optional override for where sidecar EXRs are written. `None` =
    # next to the plate (the historic default). GUI Phase 5 surfaces
    # this so users can route outputs to a subfolder, a reviews drive,
    # or a shot-named folder under a shared render root.
    output_dir: Path | None = None

    # Proxy resolution for fast iteration. `None` = plate-native.
    # When set, every plate frame is resized down to this long-edge
    # before passes see it; sidecars land at the proxy resolution.
    # Big disk-I/O + plate-size-scaling-pass savings on 4K / 6K
    # plates. Pixel aspect is preserved. GUI Output tab flips it.
    proxy_long_edge: int | None = None

    # Sidecar delivery: codec + bit depth. Defaults match the historic
    # lossless float32 output. Bandwidth-bound jobs pick a compact lossy
    # delivery (e.g. `dwab:45` + `float16`) in the GUI Output tab — ~5-20x
    # smaller. Cryptomatte is auto-split to a lossless float32 sibling when
    # the delivery would corrupt its exact hash IDs (the writer handles it).
    # "zips" = ZIP one scanline at a time: the same size as "zip" (16 scanlines)
    # but about 8x faster to write on a 4K multi-layer frame, and the flavour
    # Nuke reads fastest.
    delivery_compression: str = "zips"
    delivery_dtype: str = "float32"
    # "multilayer": one EXR per frame with every pass as a layer (one Read in
    # Nuke). "per_pass": one EXR sequence per pass, each in its own subfolder
    # (`depth/`, `matte/`, `splat/` ...). Either way a `<shot>.comp.nk`
    # starter script wires everything up.
    delivery_layout: str = "multilayer"

    # File naming template (`core.output_layout`): tokens {shot} {plate}
    # {version} {pass} {frame} {ext}. "" = the default
    # `{shot}_{version}.{pass}.{frame}.{ext}`. Studios map their own
    # convention here; validated at construction.
    naming: str = ""

    # Process one box of the plate only: (x, y, w, h) in plate pixels,
    # origin top-left. Passes see the crop as if it were the plate; the
    # EXRs carry it as data window inside the full plate's display window,
    # so Nuke places them. None = the whole frame. Passes that need the
    # whole frame (camera, splat) refuse to run with a crop.
    crop: tuple[int, int, int, int] | None = None

    # Long clips: host RAM grows with the frame count (every pass's channels
    # are kept until the write), so a clip that does not fit is run in
    # overlapping windows of frames. "auto" = sized from the free RAM, one
    # go when the clip fits; an int = that many frames per window; None =
    # never. `window_overlap` = context frames on each side of a window.
    window_frames: int | str | None = "auto"
    window_overlap: int = 16

    # Anamorphic plates (`pixel_aspect` != 1): run the passes on square
    # pixels (the plate de-squeezed on read, no axis grows) and write every
    # pass back at the plate's own size and squeeze, with the filter its
    # type needs (Cryptomatte ids nearest, flow x scaled). No effect on a
    # square-pixel plate. Skipped (with a warning) when a camera solve or a
    # splat is in the run. On by default (an anamorphic plate fed to the
    # models squeezed gives them the wrong geometry); off = the plate's pixels.
    desqueeze: bool = True

    # A small extra EXR per frame for trackers (`tracker/` next to the
    # passes): flow (+ its forward-backward error when the flow pass writes
    # it), Z and the mattes at `tracker_proxy_scale` of the plate size, so a
    # tracker does not decode the full utility EXR. Vector values stay in
    # plate pixels.
    tracker_proxy: bool = False
    tracker_proxy_scale: float = 0.25

    # Run-report QC: how steady the delivered depth is over time, read back
    # from the written EXRs (needs the flow pass). Off by default: it reads
    # every frame again. The EXRs are the same either way.
    stability_qc: bool = False

    status: ShotStatus = "new"
    notes: str = ""

    # External pipeline IDs — None in v1, populated by v2+ integrations.
    prism_task_id: str | None = None
    shotgrid_version_id: int | None = None
    openpype_version_id: str | None = None
    external_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("folder", mode="before")
    @classmethod
    def _coerce_folder(cls, v: Any) -> Path:
        return Path(v) if not isinstance(v, Path) else v

    @field_validator("output_dir", "add_to", mode="before")
    @classmethod
    def _coerce_output_dir(cls, v: Any) -> Path | None:
        if v is None or v == "":
            return None
        return Path(v) if not isinstance(v, Path) else v

    @field_validator("frame_range", "resolution", mode="before")
    @classmethod
    def _coerce_tuple(cls, v: Any) -> tuple[int, int]:
        if isinstance(v, list):
            return tuple(v)
        return v

    @field_validator("delivery_compression")
    @classmethod
    def _check_compression(cls, v: str) -> str:
        allowed = {"none", "rle", "zip", "zips", "piz", "pxr24", "b44", "b44a", "dwaa", "dwab"}
        base = v.split(":", 1)[0].strip().lower()
        if base not in allowed:
            raise ValueError(f"unknown EXR compression {v!r}; use one of {sorted(allowed)}")
        return v

    @field_validator("delivery_layout")
    @classmethod
    def _check_layout(cls, v: str) -> str:
        if v not in ("multilayer", "per_pass"):
            raise ValueError(f"delivery_layout must be 'multilayer' or 'per_pass', got {v!r}")
        return v

    @field_validator("delivery_dtype")
    @classmethod
    def _check_dtype(cls, v: str) -> str:
        if v not in ("float16", "float32"):
            raise ValueError(f"delivery_dtype must be 'float16' or 'float32', got {v!r}")
        return v

    @field_validator("naming")
    @classmethod
    def _check_naming(cls, v: str) -> str:
        from live_action_aov.core.output_layout import DEFAULT_NAMING, validate_naming

        t = validate_naming(v or "")
        return "" if t == DEFAULT_NAMING else t

    @field_validator("crop", mode="before")
    @classmethod
    def _coerce_crop(cls, v: Any) -> tuple[int, int, int, int] | None:
        if v is None or v == "" or v == []:
            return None
        vals = [int(round(float(x))) for x in v]
        if len(vals) != 4:
            raise ValueError("crop must be (x, y, w, h) in plate pixels")
        return (vals[0], vals[1], vals[2], vals[3])

    @field_validator("window_frames", mode="before")
    @classmethod
    def _check_window(cls, v: Any) -> int | str | None:
        if v is None or (isinstance(v, str) and v.strip().lower() in ("", "off", "none")):
            return None
        if isinstance(v, str) and v.strip().lower() == "auto":
            return "auto"
        n = int(v)
        if n < 2:
            raise ValueError("window_frames wants 'auto', nothing, or at least 2 frames")
        return n

    @field_validator("tracker_proxy_scale")
    @classmethod
    def _check_tracker_scale(cls, v: float) -> float:
        v = float(v)
        if not 0.0 < v <= 1.0:
            raise ValueError("tracker_proxy_scale wants a fraction of the plate size in (0, 1]")
        return v

    @model_validator(mode="after")
    def _check_crop_in_plate(self) -> Shot:
        if self.crop is not None:
            from live_action_aov.io.readers.crop import clamp_crop

            self.crop = clamp_crop(self.crop, self.resolution)
        return self

    @field_serializer("folder")
    def _serialize_folder(self, v: Path) -> str:
        return str(v)

    @field_serializer("sidecars")
    def _serialize_sidecars(self, v: dict[str, Path]) -> dict[str, str]:
        return {k: str(p) for k, p in v.items()}


class Task(BaseModel):
    """A farm-chunk unit of work. LocalExecutor iterates these sequentially
    in v1; DeadlineExecutor will dispatch them in v2."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    job_id: str
    pass_name: str
    frame_range: tuple[int, int]
    dependencies: list[str] = Field(default_factory=list)

    @field_validator("frame_range", mode="before")
    @classmethod
    def _coerce_frame_range(cls, v: Any) -> tuple[int, int]:
        if isinstance(v, list):
            return tuple(v)
        return v


class Job(BaseModel):
    """Executable unit: one Shot + a list of passes to run on it.

    Farm-shaped fields (priority, pool, chunk_size, etc.) are ignored by
    LocalExecutor in v1 — their presence means DeadlineExecutor can be
    dropped in v2 without refactoring core (design §14, decision 1).
    """

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    shot: Shot
    passes: list[PassConfig]
    post: list[PostConfig] = Field(default_factory=list)
    # Run-report verdict limits / needs-a-human policy for this job,
    # `{"limits": {...}, "policy": {...}}` over `core.verdicts` defaults.
    report_thresholds: dict[str, Any] = Field(default_factory=dict)

    # A pass that fails is reported and the others still run (their results
    # are written); the run fails only when no pass worked. Off: the first
    # failure stops the run, except for passes that depend on the footage.
    keep_going: bool = False

    # Farm-shaped fields — LocalExecutor ignores in v1.
    priority: int = 50
    pool: str = "gpu"
    chunk_size: int = 10
    dependencies: list[Job] = Field(default_factory=list)
    gpu_affinity: str | None = None
    max_retries: int = 2
    timeout_minutes: int = 120

    def to_tasks(self) -> list[Task]:
        """Chunk a job into tasks of at most `chunk_size` frames per pass.

        LocalExecutor iterates these sequentially. v2 DeadlineExecutor
        dispatches them in parallel respecting `dependencies`.
        """
        start, end = self.shot.frame_range
        tasks: list[Task] = []
        for pc in self.passes:
            cursor = start
            while cursor <= end:
                chunk_end = min(cursor + self.chunk_size - 1, end)
                tasks.append(
                    Task(
                        job_id=self.job_id,
                        pass_name=pc.name,
                        frame_range=(cursor, chunk_end),
                    )
                )
                cursor = chunk_end + 1
        return tasks

    # --- YAML round-trip ---

    def to_yaml(self) -> str:
        """Serialize to YAML for hand-off between CLI/GUI/farm."""
        data = self.model_dump(mode="json", exclude={"dependencies"})
        return yaml.safe_dump(data, sort_keys=False)

    @classmethod
    def from_yaml(cls, src: str | Path) -> Job:
        """Load a Job from a YAML file or string."""
        if isinstance(src, Path):
            text = src.read_text(encoding="utf-8")
        elif isinstance(src, str) and "\n" not in src and Path(src).exists():
            text = Path(src).read_text(encoding="utf-8")
        else:
            text = src
        data = yaml.safe_load(text)
        return cls.model_validate(data)


__all__ = ["Job", "PassConfig", "PostConfig", "Shot", "ShotStatus", "Task"]
