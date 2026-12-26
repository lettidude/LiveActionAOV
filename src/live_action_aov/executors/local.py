# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""LocalExecutor — single-GPU, in-process execution (v1).

Responsibilities:
  1. Resolve passes + post-processors from the plugin registry
  2. Topologically sort passes via the DAG (provides/requires artifacts)
  3. Call each pass's `run_shot(reader, frame_range)` — which handles its own
     frame iteration (PER_FRAME by default, PAIR for RAFT, etc.)
  4. Collect artifacts emitted by passes (flow → FlowCache)
  5. Apply configured post-processors (temporal smoother) to the per-frame
     channel dict
  6. Write one sidecar EXR per frame with `liveaov/*` metadata
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import shutil
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from live_action_aov.core import earlier_run, hardware
from live_action_aov.core.cancel import CancelledError, CancelToken, StepStopped, running
from live_action_aov.core.dag import PassNode, topological_sort
from live_action_aov.core.job import Job, PassConfig, PostConfig, Shot
from live_action_aov.core.logging_setup import RunLoggingSession
from live_action_aov.core.output_layout import LOGS_DIR, file_name, frame_padding, frame_template
from live_action_aov.core.output_layout import sidecar_template as layout_sidecar_template
from live_action_aov.core.pass_base import TemporalMode, UtilityPass
from live_action_aov.core.registry import get_registry
from live_action_aov.core.run_record import HeadFiles, PassFiles, RunFiles, record_input
from live_action_aov.core.run_report import (
    SKIPPED_BY_YOU,
    RunReportBuilder,
    report_path,
    write_report,
)
from live_action_aov.core.work_dir import make_work_dir
from live_action_aov.executors.base import Executor
from live_action_aov.io.channels import (
    CH_BACK_X,
    CH_BACK_Y,
    CH_FLOW_CONFIDENCE,
    CH_HEAD_ALPHA,
    CH_MOTION_X,
    CH_MOTION_Y,
    CH_N_X,
    CH_N_Y,
    CH_N_Z,
    CH_Z,
    CRYPTOMATTE_CHANNELS,
    FLOW_FB_CHANNELS,
    FLOW_VECTOR_CHANNELS,
)
from live_action_aov.io.colorspace_name import colorspace_from_name
from live_action_aov.io.movie_ingest import read_sidecar as read_movie_sidecar
from live_action_aov.io.oiio_io import OiioError
from live_action_aov.io.readers.crop import wrap_if_crop
from live_action_aov.io.readers.desqueeze import is_squeezed, wrap_if_desqueeze
from live_action_aov.io.readers.display_transform_reader import (
    DisplayTransformedReader,
    LinearizedReader,
)
from live_action_aov.io.readers.oiio_sequence import reader_for
from live_action_aov.io.readers.proxy import wrap_if_proxy
from live_action_aov.io.writers.exr import ExrSidecarWriter
from live_action_aov.io.writers.nuke_comp import (
    MatteInfo,
    engine_name,
    matte_engine_label,
    pass_group,
)
from live_action_aov.post.ssao import NO_AO_ON_METRES
from live_action_aov.shared.optical_flow.cache import FlowCache

METADATA_NAMESPACE = "liveaov"
NORMAL_XYZ = (CH_N_X, CH_N_Y, CH_N_Z)

_log = logging.getLogger(__name__)


def provenance_key(pass_name: str) -> str:
    """Header key segment for a pass's provenance (`liveaov/<key>/model` ...).

    Older Nuke Cryptomatte nodes crash on any NON-string header attribute
    whose name contains "cryptomatte" (`liveaov/cryptomatte/commercial`, then
    `liveaov/cryptomatte_pass/commercial`). So no provenance key contains the
    word: the cryptomatte pass is recorded under ``liveaov/crypto_pass/...``
    (readers accept the older prefixes too, see `io.crypto_header`).

    A name containing ``cryptomatte`` gets it shortened to ``crypto`` plus a
    ``_pass`` suffix; a name already ending in ``_pass`` gets ``_pass``
    appended; every other name is kept. `provenance_keys` resolves the
    (contrived) names that would still meet.
    """
    if "cryptomatte" in pass_name:
        return pass_name.replace("cryptomatte", "crypto") + "_pass"
    if pass_name.endswith("_pass"):
        return pass_name + "_pass"
    return pass_name


def provenance_keys(pass_names: list[str]) -> dict[str, str]:
    """`provenance_key` for each pass of a run, never two the same: a key
    already taken gets `_2`, `_3` ... in run order."""
    out: dict[str, str] = {}
    taken: set[str] = set()
    for name in pass_names:
        key = provenance_key(name)
        k, i = key, 2
        while k in taken:
            k, i = f"{key}_{i}", i + 1
        taken.add(k)
        out[name] = k
    return out


def _retry_io(
    fn: Callable[[], Any], *, what: str, attempts: int = 8, base_delay: float = 1.5
) -> Any:
    """Run `fn`, retrying transient OS/I/O errors a few times before giving up.

    Sidecars often land on a network share (NAS); a brief connection blip
    mid-write would otherwise abort a whole multi-pass shot (minutes of GPU
    work) over a momentary glitch. Retries `OSError` (network-path / I/O
    errors, incl. Windows WinError) and `OiioError` (OIIO reports a share
    that dropped mid-write as a failed open/write, not as an OSError) — a
    genuine fault (disk full, permission) still surfaces after the attempts.
    Linear backoff, ~40 s in all: longer than an SMB reconnect.
    """
    last: OSError | OiioError | None = None
    for i in range(attempts):
        try:
            return fn()
        except (OSError, OiioError) as e:
            last = e
            if i < attempts - 1:
                delay = base_delay * (i + 1)
                _log.warning(
                    "%s failed (attempt %d/%d): %s — retrying in %.1fs",
                    what,
                    i + 1,
                    attempts,
                    e,
                    delay,
                )
                time.sleep(delay)
    assert last is not None
    raise last


# Callers pass a function that receives `(fraction_done, label)` per
# milestone; the GUI routes these to its progress bar + status bar,
# the CLI routes them to a `rich` progress display. `None` = silent.
ProgressCallback = Callable[[float, str], None]


class LocalExecutor(Executor):
    name = "local"

    def submit(
        self,
        job: Job,
        progress_callback: ProgressCallback | None = None,
        cancel: CancelToken | None = None,
    ) -> Job:
        """Run the job synchronously. Optional `progress_callback(fraction,
        label)` is called at each milestone: reader analysis, each pass
        start, post-processor apply, sidecar write batch, done. Default
        `None` keeps the pre-M2.5 behaviour untouched (CLI + tests stay
        working without edits).

        Optional `cancel` is a `CancelToken` (see `core.cancel`). When
        set externally between checkpoints, the executor raises
        `CancelledError` at the next safe point and stamps the shot's
        status as ``cancelled`` (or ``skipped``) before re-raising. Inside a
        pass that is its next safe point, or at once for a child process; a
        torch inference call holds the GIL and has to return first."""
        report = progress_callback or (lambda _f, _l: None)
        registry = get_registry()
        shot = job.shot
        # Sidecar dir is resolved up-front so the per-run log file can be
        # placed alongside the outputs. See `core/logging_setup.py` for why
        # we want both a sidecar-local log and a central mirror.
        sidecar_dir = shot.output_dir or shot.folder
        # Added to an earlier run: compared with it and read back first, so a
        # refusal loads nothing and leaves no version folder behind.
        borrowed: earlier_run.Borrowed | None = None
        if shot.add_to is not None:
            borrowed = earlier_run.prepare(shot, list(job.passes))
            for pc in job.passes:
                missing = registry.get_pass(pc.name).missing_setup(pc.params)
                if missing:
                    raise earlier_run.EarlierRunError(missing)
        with RunLoggingSession(
            shot_name=shot.name, sidecar_dir=sidecar_dir / LOGS_DIR
        ) as log_paths:
            return self._submit_logged(
                job, report, registry, shot, sidecar_dir, log_paths, cancel, borrowed
            )

    def _submit_logged(
        self,
        job: Job,
        caller_report: ProgressCallback,
        registry: Any,
        shot: Shot,
        sidecar_dir: Path,
        log_paths: Any,
        cancel: CancelToken | None,
        borrowed: earlier_run.Borrowed | None = None,
    ) -> Job:
        """The run, then its `logs/<shot>_v###.run_report.json` - written
        whatever happened (done, failed, cancelled)."""
        rr = RunReportBuilder(job)
        error = ""
        try:
            return self._submit_run(
                job, caller_report, registry, shot, sidecar_dir, log_paths, cancel, rr, borrowed
            )
        except CancelledError:
            raise
        except BaseException as e:
            error = f"{type(e).__name__}: {e}"
            raise
        finally:
            stopped = shot.status in ("cancelled", "skipped")
            status = "failed" if error else (shot.status if stopped else "done")
            if not error and shot.status != "done" and not stopped:
                status = "failed"
            _write_run_report(rr, shot, status, error)

    def _submit_run(
        self,
        job: Job,
        caller_report: ProgressCallback,
        registry: Any,
        shot: Shot,
        sidecar_dir: Path,
        log_paths: Any,
        cancel: CancelToken | None,
        rr: RunReportBuilder,
        borrowed: earlier_run.Borrowed | None = None,
    ) -> Job:
        _log.info(
            "passes=%s post=%s frames=%s colorspace=%s proxy=%s output=%s",
            [pc.name for pc in job.passes],
            [pc.name for pc in job.post],
            shot.frame_range,
            shot.colorspace,
            shot.proxy_long_edge,
            sidecar_dir,
        )

        # Tee every progress milestone into the run log so the file
        # mirrors what the GUI bar shows — no new log lines needed at
        # each milestone below, and the CLI (which has no progress bar
        # in the console log) gets a readable timeline for free.
        # Parameter is `caller_report` (not `report`) so the local
        # `report` definition below isn't a shadowing redefinition.
        def report(frac: float, label: str) -> None:
            _log.info("[%3.0f%%] %s", frac * 100, label)
            caller_report(frac, label)

        report(0.0, "Resolving passes…")

        # Resolve pass classes up-front; fail loud on unknown names before
        # we read a single frame.
        resolved: list[tuple[PassConfig, type[UtilityPass]]] = []
        for pc in job.passes:
            resolved.append((pc, registry.get_pass(pc.name)))

        if borrowed is not None:
            rr.adds_to = borrowed.run.label
            for note in borrowed.notes:
                _log.warning("%s", note)

        nodes = [_node_for(pc, cls) for (pc, cls) in resolved]
        ordered = topological_sort(
            nodes, frozenset(borrowed.artifacts) if borrowed is not None else frozenset()
        )
        resolved_by_name = {pc.name: (pc, cls) for (pc, cls) in resolved}
        for node in ordered:
            rr.declare(node.name, resolved_by_name[node.name][1])

        if any(p.name == "ssao" for p in job.post):
            # Before the first frame: the depth would only say so at the end.
            for pc, cls in resolved:
                merged = {
                    **(getattr(cls, "DEFAULT_PARAMS", {}) or {}),
                    **pc.params,
                    **shot.pass_overrides.get(pc.name, {}),
                }
                if cls.depth_in_metres(merged):
                    raise ValueError(NO_AO_ON_METRES)

        if shot.crop is not None:
            whole = [pc.name for pc, cls in resolved if getattr(cls, "needs_full_frame", False)]
            if whole:
                raise ValueError(
                    f"{', '.join(whole)}: a camera solve / Gaussian splat needs the whole frame. "
                    "Clear the crop or untick these passes."
                )

        raw_reader: Any = reader_for(shot.folder, shot.sequence_pattern)
        # Crop first (plate pixels), then proxy: a proxy scales the crop.
        raw_reader = wrap_if_crop(raw_reader, shot.crop)
        # Anamorphic: de-squeeze after the crop (plate pixels), before the
        # proxy (which then scales square pixels). Write-back in write_frames.
        desqueezed = _desqueeze_wanted(shot, [cls for _pc, cls in resolved])
        raw_reader = wrap_if_desqueeze(raw_reader, shot.pixel_aspect, desqueezed)
        if desqueezed:
            _log.info(
                "Pixel aspect %.3f: passes run de-squeezed at %dx%d, written back at the plate's squeeze",
                float(shot.pixel_aspect),
                *raw_reader.resolution(),
            )
        # Proxy resolution for fast iterations. Wraps the raw reader
        # with a resize-on-read shim before the display transform sees
        # anything, so exposure analysis runs on the downsampled clip
        # too (consistent with what the passes see). `None` = no-op.
        raw_reader = wrap_if_proxy(raw_reader, shot.proxy_long_edge)
        reader: Any
        if shot.apply_display_transform:
            # Clip-uniform display transform (auto-exposure + AgX + sRGB
            # EOTF) analysed once, applied on every read. Lets scene-referred
            # plates (lin_rec709 / ACEScg / ACES) work with models trained
            # on sRGB-display images. See
            # `io.readers.display_transform_reader` for the full rationale.
            wrapped = DisplayTransformedReader(
                raw_reader,
                params=shot.transform,
                colorspace_override=(
                    shot.colorspace if shot.colorspace and shot.colorspace != "auto" else None
                ),
            )
            report(0.05, "Analysing plate exposure…")
            analysis = wrapped.analyze(shot.frame_range)
            # The EV the passes will see, and where it came from: the same
            # value goes into the header as `input/exposure_offset`.
            _log.info(
                "Plate exposure: %+.2f EV (%s)",
                float(shot.transform.computed_exposure_ev or 0.0),
                analysis.get("source", "?"),
            )
            reader = wrapped
        else:
            reader = raw_reader
        _warn_if_name_disagrees(shot, reader)
        _record_input(rr, shot, reader, desqueezed)
        writer = ExrSidecarWriter(
            compression=shot.delivery_compression,
            dtype=shot.delivery_dtype,
        )

        # Shared state published between passes and post-processors.
        artifacts: dict[str, dict[int, Any]] = {}
        if borrowed is not None:
            artifacts.update(borrowed.artifacts)
        failed_passes: dict[str, str] = {}
        run_notes: dict[str, dict[str, Any]] = {}
        # The ones in there because the artist skipped them (or what they need).
        by_user: set[str] = set()
        token = cancel if cancel is not None else CancelToken()

        def user_skipped(name: str) -> None:
            why = SKIPPED_BY_YOU
            if (pr := rr.passes.get(name)) is not None and pr.channels:
                why += "; only the first frames have it"  # a long clip, in windows
            _log.info("%s: %s, the rest of the run is kept.", name, why)
            failed_passes[name] = why
            by_user.add(name)
            rr.pass_skipped_by_user(name, why)

        total_passes = max(1, len(ordered))
        sidecar_template = layout_sidecar_template(shot)
        per_pass = getattr(shot, "delivery_layout", "multilayer") == "per_pass"
        written_channels: dict[str, Path] = {}
        # Stability QC: where each frame's channels went (only when asked).
        qc_index: dict[int, dict[str, Path]] = {}
        first_written: Path | None = None
        attrs_base: dict[str, Any] | None = None

        def run_node(
            node: PassNode,
            frame_range: tuple[int, int],
            channels_out: dict[int, dict[str, Any]],
            arts: dict[str, dict[int, Any]],
            flows: FlowCache,
            extra_params: dict[str, Any],
            core_range: tuple[int, int] | None = None,
        ) -> set[str]:
            """Run one pass on `frame_range`; returns the channels it wrote
            (empty when it failed on this footage or was skipped)."""
            # Cancel checkpoint #1: between passes. This is the most useful
            # one in practice — a heavy pass can run for minutes, and
            # cancelling between passes lets the user abort before the next.
            if cancel is not None:
                cancel.raise_if_cancelled()
            pc, cls = resolved_by_name[node.name]
            if node.name in failed_passes:
                return set()  # failed in an earlier window: not retried
            missing = [a for a in cls.requires_artifacts if not arts.get(a)]
            culprits = list(failed_passes)
            if job.keep_going:
                # Any pass may fail here: blame only the ones it needed.
                culprits = [
                    n
                    for n in failed_passes
                    if set(resolved_by_name[n][1].provides_artifacts) & set(missing)
                ]
            if missing and culprits and by_user.issuperset(culprits):
                why = f"needs {', '.join(culprits)}, {SKIPPED_BY_YOU}"
                _log.info("%s skipped: %s", node.name, why)
                failed_passes[node.name] = why
                by_user.add(node.name)
                rr.pass_skipped_by_user(node.name, why)
                return set()
            if missing and culprits:
                # Its input came from a pass that failed on this footage.
                _log.warning(
                    "%s skipped: needs %s (%s failed)",
                    node.name,
                    ", ".join(missing),
                    ", ".join(culprits),
                )
                failed_passes[node.name] = f"needs {', '.join(missing)}"
                rr.pass_skipped(
                    node.name, f"needs {', '.join(missing)} ({', '.join(culprits)} failed)"
                )
                return set()
            pass_params = dict(pc.params)
            pass_params.update(shot.pass_overrides.get(node.name, {}))
            pass_params.update(extra_params)
            instance = cls(pass_params)
            instance.run_notes = run_notes.setdefault(node.name, {})
            instance.core_range = core_range
            rr.pass_started(node.name)
            try:
                with running(cancel), token.step(node.name):
                    wrote = self._run_pass(
                        instance,
                        cls,
                        node.name,
                        reader,
                        shot,
                        arts,
                        channels_out,
                        flows,
                        frame_range,
                        token,
                    )
                # Before `unload`: the pass's own report fields read its state.
                rr.pass_done(
                    node.name,
                    frame_range=frame_range,
                    vram_gb=_vram_peak_gib(),
                    channels=wrote,
                    instance=instance,
                )
                return wrote
            except StepStopped as e:
                if token.is_cancelled():
                    raise CancelledError(token.reason()) from e
                user_skipped(node.name)
                return set()
            except CancelledError:
                raise
            except Exception as e:
                rr.pass_failed(
                    node.name,
                    f"{type(e).__name__}: {e}" if not cls.footage_dependent else str(e),
                    frame_range=frame_range,
                    vram_gb=_vram_peak_gib(),
                    instance=instance,
                )
                if not cls.footage_dependent and not job.keep_going:
                    raise
                _log.error(
                    "%s failed%s, the rest of the run is kept: %s",
                    node.name,
                    " on this footage" if cls.footage_dependent else "",
                    e,
                )
                _log.log(
                    logging.DEBUG if cls.footage_dependent else logging.ERROR,
                    "%s traceback",
                    node.name,
                    exc_info=True,
                )
                failed_passes[node.name] = (
                    str(e) if cls.footage_dependent else f"{type(e).__name__}: {e}"
                )
                return set()
            finally:
                # Free this pass's GPU model before the next one loads. Peak
                # VRAM then tracks the single heaviest pass, not the sum of
                # every model.
                try:
                    instance.unload()
                except Exception:
                    _log.debug("unload() failed for %s", node.name, exc_info=True)
                del instance
                _free_gpu_memory()

        def probe_node(node: PassNode) -> dict[str, Any]:
            """The clip-level decisions of a window pass (`probe_clip`)."""
            pc, cls = resolved_by_name[node.name]
            if cls.probe_clip is UtilityPass.probe_clip or node.name in failed_passes:
                return {}
            pass_params = dict(pc.params)
            pass_params.update(shot.pass_overrides.get(node.name, {}))
            instance = cls(pass_params)
            try:
                if getattr(cls, "requires_artifacts", None) or getattr(
                    cls, "optional_artifacts", None
                ):
                    instance.ingest_artifacts(artifacts)
                pinned = dict(instance.probe_clip(reader, shot.frame_range) or {})
                if pinned:
                    _log.info("%s: decided once for the whole clip: %s", node.name, pinned)
                return pinned
            finally:
                try:
                    instance.unload()
                except Exception:
                    _log.debug("unload() failed for %s", node.name, exc_info=True)
                del instance
                _free_gpu_memory()

        def probe_or_fail(node: PassNode) -> dict[str, Any]:
            try:
                with running(cancel), token.step(node.name):
                    pinned = probe_node(node)
                    token.close_step()
                return pinned
            except StepStopped as e:
                if token.is_cancelled():
                    raise CancelledError(token.reason()) from e
                user_skipped(node.name)
                return {}
            except CancelledError:
                raise
            except Exception as e:
                if not job.keep_going:
                    raise
                _log.error("%s failed, the rest of the run is kept: %s", node.name, e)
                _log.error("%s traceback", node.name, exc_info=True)
                failed_passes[node.name] = f"{type(e).__name__}: {e}"
                rr.pass_failed(node.name, failed_passes[node.name])
                return {}

        def apply_posts(
            per_frame_channels: dict[int, dict[str, Any]],
            arts: dict[str, dict[int, Any]],
            flows: FlowCache,
        ) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
            """Auto-wire and run the post-processors on these frames."""
            # --- Auto-wire TemporalSmoother for PER_FRAME passes with
            # `smooth: auto` (spec §13.1 Phase 2). Only runs when a flow pass
            # actually emitted forward_flow — otherwise the smoother would
            # have nothing to consume and the auto-wire is a no-op anyway.
            flow_available = "forward_flow" in arts and bool(arts["forward_flow"])
            existing_post_names = {p.name for p in job.post}
            auto_post: list[PostConfig] = []

            # Auto-wire PositionFromDepth if any frame carries a Z channel
            # and the user didn't already schedule their own. P = unproject
            # of Z + intrinsics; every Nuke relight gizmo needs it and it's
            # free once depth exists. See post/position_from_depth.py for
            # the intrinsics-source priority chain.
            from live_action_aov.io.channels import (
                CH_Z as _CH_Z,
            )

            has_depth = any(_CH_Z in ch for ch in per_frame_channels.values())
            if has_depth and "position_from_depth" not in existing_post_names:
                auto_post.append(PostConfig(name="position_from_depth", params={}))

            # --- Opt-in flow-warped window stabiliser (`stabilise: median |
            # mean | blend` on any pass). Replaces that pass's EMA and runs
            # before the derived posts (P) so they see the steady values.
            # Off by default: with no pass asking, nothing here changes.
            stab_post: list[PostConfig] = []
            stabilised: set[str] = set()
            # `stabilise_channels` narrows it; the rest of the pass keeps its EMA.
            narrowed: dict[str, set[str]] = {}
            for node in ordered:
                pc, cls = resolved_by_name[node.name]
                stab_mode = _stabilise_mode(
                    pc.params.get("stabilise", getattr(cls, "DEFAULT_PARAMS", {}).get("stabilise"))
                )
                if stab_mode is None:
                    continue
                if not flow_available:
                    _log.warning(
                        "%s: stabilise needs a motion pass in the same job; left as is.",
                        node.name,
                    )
                    continue
                merged = {**getattr(cls, "DEFAULT_PARAMS", {}), **pc.params}
                chans = cls.stabilisable_for(merged)
                only = merged.get("stabilise_channels")
                if only:
                    chans = [c for c in chans if c in only]
                if not chans:
                    continue
                stab_post.append(
                    PostConfig(
                        name="temporal_stabilise",
                        params={
                            "applied_to": chans,
                            "mode": stab_mode,
                            "window": int(merged.get("stabilise_window", 5)),
                            "_auto_for": node.name,
                            **(
                                {"thin_guard": bool(merged.get("stabilise_thin_guard", True))}
                                if stab_mode == "median_mean"
                                else {}
                            ),
                            **(
                                {"soft_edges": True}
                                if stab_mode == "blend" and merged.get("stabilise_soft_edges")
                                else {}
                            ),
                        },
                    )
                )
                if only:
                    narrowed[node.name] = set(chans)
                else:
                    stabilised.add(node.name)
            # Flow-confidence mode of the flow pass, handed on to the
            # auto-wired smoothers so both read the same forward-backward test.
            # Absolute (the default) adds nothing: params and output unchanged.
            smooth_fb: dict[str, Any] = {}
            for fname, (fpc, fcls) in resolved_by_name.items():
                if "forward_flow" not in (getattr(fcls, "provides_artifacts", None) or []):
                    continue
                fparams = {
                    **getattr(fcls, "DEFAULT_PARAMS", {}),
                    **fpc.params,
                    **shot.pass_overrides.get(fname, {}),
                }
                if str(fparams.get("fb_mode", "absolute")).lower() != "absolute":
                    smooth_fb = {
                        k: fparams[k]
                        for k in ("fb_mode", "fb_alpha1", "fb_alpha2_px")
                        if k in fparams
                    }
                    smooth_fb["fb_inference_resolution"] = fparams.get("inference_resolution")
                break

            if flow_available:
                for node in ordered:
                    if node.name in stabilised:
                        continue
                    pc, cls = resolved_by_name[node.name]
                    smooth_param = pc.params.get(
                        "smooth", getattr(cls, "DEFAULT_PARAMS", {}).get("smooth")
                    )
                    if not _smooth_wanted(smooth_param):
                        continue
                    if getattr(cls, "temporal_mode", None) != TemporalMode.PER_FRAME:
                        continue
                    if hasattr(cls, "smoothable_for"):
                        merged = {**getattr(cls, "DEFAULT_PARAMS", {}), **pc.params}
                        smoothable = cls.smoothable_for(merged)
                    else:
                        smoothable = list(getattr(cls, "smoothable_channels", []) or [])
                    if node.name in narrowed:
                        smoothable = [c for c in smoothable if c not in narrowed[node.name]]
                    if not smoothable:
                        continue
                    auto_name = f"temporal_smooth::{node.name}"
                    if auto_name in existing_post_names:
                        continue
                    auto_post.append(
                        PostConfig(
                            name="temporal_smooth",
                            params={
                                "applied_to": smoothable,
                                "_auto_for": node.name,
                                **smooth_fb,
                            },
                        )
                    )

            # Matte layering resolves shared seams between per-object soft
            # mattes (front edge + held-out back). It must see the FINAL
            # alphas, so it always runs last - after any smoother.
            if arts.get("sam3_hard_masks") and "matte_layering" not in existing_post_names:
                auto_post.append(PostConfig(name="matte_layering", params={}))
            # The head track's matte is held inside the final person matte.
            if "head_matte" not in existing_post_names and any(
                CH_HEAD_ALPHA in ch for ch in per_frame_channels.values()
            ):
                auto_post.append(PostConfig(name="head_matte", params={}))
            if stab_post:
                auto_post = stab_post + auto_post
            posts = list(job.post) + auto_post
            # Last: the matte layering, then what reads the final mattes.
            last = ("matte_layering", "head_matte", "holdout")
            posts = [p for p in posts if p.name not in last] + [
                p for name in last for p in posts if p.name == name
            ]

            # --- Post-processors (user-configured + auto-wired smoothers) ---
            applied_post: list[dict[str, Any]] = []
            for post_cfg in posts:
                post_cls = registry._post.get(post_cfg.name)
                if post_cls is None:
                    raise KeyError(
                        f"No post-processor named '{post_cfg.name}'. "
                        f"Available: {sorted(registry._post)}"
                    )
                post_instance = post_cls(post_cfg.params)
                if hasattr(post_instance, "ingest_artifacts"):
                    post_instance.ingest_artifacts(arts)
                post_kw: dict[str, Any] = {"shot": shot}
                if getattr(post_instance, "needs_plate", False):
                    post_kw["plate_reader"] = reader
                per_frame_channels = post_instance.apply(
                    per_frame_channels, flows, shot.name, **post_kw
                )
                # Capture any resolved state the post left on itself
                # (e.g. PositionFromDepth stamps intrinsics_source +
                # resolved_intrinsics after apply). This gets forwarded to
                # the sidecar metadata in _base_attrs.
                params_snapshot = dict(post_instance.params)
                if hasattr(post_instance, "intrinsics_source"):
                    params_snapshot["_intrinsics_source"] = post_instance.intrinsics_source
                if getattr(post_instance, "resolved_intrinsics", None) is not None:
                    params_snapshot["_resolved_intrinsics"] = post_instance.resolved_intrinsics
                applied_post.append(
                    {
                        "name": post_cfg.name,
                        "algorithm": getattr(post_instance, "algorithm", post_cfg.name),
                        "applied_to": list(post_instance.params.get("applied_to") or []),
                        "params": params_snapshot,
                    }
                )

            return per_frame_channels, applied_post

        def write_frames(
            per_frame_channels: dict[int, dict[str, Any]],
            arts: dict[str, dict[int, Any]],
            applied_post: list[dict[str, Any]],
            only: set[int] | None,
            whole: bool,
        ) -> None:
            """Write the sidecars of these frames (`only`: just those)."""
            nonlocal first_written, attrs_base
            # --- Write sidecars ---
            # Output dir was resolved at submit() entry so the per-run
            # log could be placed alongside the outputs; reuse it here.
            sidecar_dir.mkdir(parents=True, exist_ok=True)
            if attrs_base is None:
                # Shot-level header, built once and written identically on
                # every frame: a run in windows must not change a key from
                # one window to the next.
                attrs_base = _base_attrs(shot, job, arts, applied_post)
                if desqueezed:
                    attrs_base[f"{METADATA_NAMESPACE}/input/pixel_aspect"] = float(
                        shot.pixel_aspect
                    )
                    attrs_base[f"{METADATA_NAMESPACE}/input/processing"] = "desqueezed"
                if borrowed is not None:
                    attrs_base[f"{METADATA_NAMESPACE}/adds_to"] = borrowed.run.label
            if whole:
                report(0.9, "Writing sidecars…")

            # Identify the matte refiner (if any) for the `matte/commercial`
            # shortcut attr. The refiner is whichever pass declared
            # `provides_artifacts` containing "matte_heroes" — keeps us
            # agnostic to rvm_refiner / matanyone2 / any future backend.
            matte_refiner_cls: type[UtilityPass] | None = None
            matte_detector_cls: type[UtilityPass] | None = None
            for node in ordered:
                _, cls = resolved_by_name[node.name]
                provides = set(getattr(cls, "provides_artifacts", ()) or ())
                if "matte_heroes" in provides:
                    matte_refiner_cls = cls
                if "sam3_hard_masks" in provides or "sam3_instances" in provides:
                    matte_detector_cls = cls

            # Proxy mode: passes ran at the downsampled resolution, but
            # sidecars should still line up with the plate in comp. So
            # we upscale every channel back to the native plate size
            # right before writing. Professional VFX tools treat proxy
            # as invisible to downstream comp — sidecars at proxy res
            # force a Nuke Resize + quality loss that's avoidable here.
            # With a crop the "plate" the passes saw is the crop; the EXR
            # places it back inside the full plate (data vs display window).
            plate_w, plate_h = (
                (shot.crop[2], shot.crop[3]) if shot.crop is not None else shot.resolution
            )
            window: dict[str, Any] = (
                {"origin": (shot.crop[0], shot.crop[1]), "full_size": tuple(shot.resolution)}
                if shot.crop is not None
                else {}
            )
            needs_upscale = False
            # Channels resampled NEAREST instead of bilinear (ID channels: a
            # blend of two Cryptomatte hash ids is a third, random id). Opt-in
            # per pass (`proxy_upscale: "nearest"` on the cryptomatte pass);
            # empty = every channel bilinear, as before.
            nearest_channels: set[str] = set()
            for node in ordered:
                pc_n, cls_n = resolved_by_name[node.name]
                ids = tuple(getattr(cls_n, "id_channels", ()) or ())
                if not ids:
                    continue
                merged = {
                    **(getattr(cls_n, "DEFAULT_PARAMS", {}) or {}),
                    **pc_n.params,
                    **shot.pass_overrides.get(node.name, {}),
                }
                if str(merged.get("proxy_upscale", "linear")) == "nearest":
                    nearest_channels.update(ids)
            # De-squeezed run: ID channels are never blended on the way back
            # to the plate's squeeze (a mix of two Cryptomatte hash ids names
            # no object), normals are made unit length again.
            desq_nearest: set[str] = set(CRYPTOMATTE_CHANNELS) if desqueezed else set()
            if shot.proxy_long_edge is not None or desqueezed:
                # Check the first channel's shape against plate res.
                for cdict in per_frame_channels.values():
                    for arr in cdict.values():
                        if arr.ndim >= 2 and (arr.shape[0] != plate_h or arr.shape[1] != plate_w):
                            needs_upscale = True
                        break
                    break

            total_frames = max(1, len(per_frame_channels))
            for frame_write_idx, (frame_idx, channels) in enumerate(per_frame_channels.items()):
                if only is not None and frame_idx not in only:
                    continue
                # Cancel checkpoint #2: between sidecar writes. Each
                # write is ~50ms, so per-frame polling is essentially
                # free here — the user gets near-instant abort during
                # the 0.9→1.0 phase of the progress bar.
                if cancel is not None:
                    cancel.raise_if_cancelled()
                if whole and frame_write_idx % max(1, total_frames // 20) == 0:
                    frac = 0.9 + 0.1 * (frame_write_idx / total_frames)
                    report(
                        min(frac, 0.99),
                        f"Writing sidecars ({frame_write_idx}/{total_frames})",
                    )
                if not channels:
                    # A frame where no pass emitted pixels (e.g. SAM 3 found
                    # nothing and the only other pass writes non-EXR
                    # sidecars, like the camera track): nothing to write.
                    continue
                if needs_upscale:
                    channels = _upscale_channels_to_plate(
                        channels,
                        plate_h,
                        plate_w,
                        nearest=nearest_channels | desq_nearest,
                        renormalize_normals=desqueezed,
                    )
                out_path = sidecar_dir / sidecar_template.format(frame=frame_idx)
                # (path, channels, path of the lossless Cryptomatte sibling)
                targets: list[tuple[Path, dict[str, Any], Path]]
                if per_pass:
                    groups: dict[str, dict[str, Any]] = {}
                    for ch_name, arr in channels.items():
                        groups.setdefault(pass_group(ch_name), {})[ch_name] = arr
                    targets = [
                        (
                            sidecar_dir / frame_template(shot, g, sub=g).format(frame=frame_idx),
                            chs,
                            sidecar_dir
                            / frame_template(shot, "crypto", sub=g).format(frame=frame_idx),
                        )
                        for g, chs in groups.items()
                    ]
                else:
                    targets = [
                        (
                            out_path,
                            channels,
                            sidecar_dir / frame_template(shot, "crypto").format(frame=frame_idx),
                        )
                    ]
                attrs = dict(attrs_base)
                attrs[f"{METADATA_NAMESPACE}/frame"] = frame_idx
                prov_keys = provenance_keys([n.name for n in ordered])
                for node in ordered:
                    _, cls = resolved_by_name[node.name]
                    lic = cls.declared_license()
                    key = prov_keys[node.name]
                    attrs[f"{METADATA_NAMESPACE}/{key}/model"] = cls.name
                    attrs[f"{METADATA_NAMESPACE}/{key}/version"] = cls.version
                    attrs[f"{METADATA_NAMESPACE}/{key}/license"] = lic.spdx
                    attrs[f"{METADATA_NAMESPACE}/{key}/commercial"] = lic.commercial_use
                    if lic.conditions:
                        attrs[f"{METADATA_NAMESPACE}/{key}/license_conditions"] = lic.conditions
                if matte_refiner_cls is not None:
                    # `matte/commercial` is a downstream QC shortcut: the
                    # deliverable is commercial-safe iff the refiner is
                    # commercial-safe (detector doesn't affect downstream
                    # usability). Stored as "true"/"false" strings so Nuke's
                    # metadata TCL reads it as a plain scalar attribute.
                    r_lic = matte_refiner_cls.declared_license()
                    attrs[f"{METADATA_NAMESPACE}/matte/refiner"] = matte_refiner_cls.name
                    attrs[f"{METADATA_NAMESPACE}/matte/commercial"] = (
                        "true" if r_lic.commercial_use else "false"
                    )
                if matte_detector_cls is not None:
                    attrs[f"{METADATA_NAMESPACE}/matte/detector"] = matte_detector_cls.name
                # Retry the write: sidecars usually land on a NAS, and a
                # momentary share blip shouldn't throw away a multi-pass shot.
                for t_path, t_channels, t_crypto in targets:
                    t_path.parent.mkdir(parents=True, exist_ok=True)
                    _retry_io(
                        partial(
                            writer.write_frame,
                            t_path,
                            t_channels,
                            attrs=attrs,
                            pixel_aspect=shot.pixel_aspect,
                            crypto_path=t_crypto,
                            **window,
                        ),
                        what=f"sidecar write {t_path.name}",
                    )
                    for ch_name in t_channels:
                        written_channels.setdefault(ch_name, t_path)
                    if shot.stability_qc:
                        qc_index.setdefault(frame_idx, {}).update(dict.fromkeys(t_channels, t_path))
                if shot.tracker_proxy:
                    t_path = sidecar_dir / frame_template(shot, "tracker", sub="tracker").format(
                        frame=frame_idx
                    )
                    t_path.parent.mkdir(parents=True, exist_ok=True)
                    _retry_io(
                        partial(
                            _write_tracker_proxy,
                            t_path,
                            channels,
                            attrs,
                            float(shot.tracker_proxy_scale),
                            float(shot.pixel_aspect),
                            window,
                        ),
                        what=f"tracker proxy write {t_path.name}",
                    )
                if first_written is None:
                    first_written = targets[0][0] if targets else out_path

        try:
            shot.status = "running"
            spans = _window_plan(shot, [cls for _pc, cls in resolved])
            if len(spans) == 1:
                per_frame_channels: dict[int, dict[str, Any]] = {}
                flow_cache = FlowCache()
                for pass_idx, node in enumerate(ordered):
                    # Passes dominate runtime — split the 0.1 → 0.9 band
                    # evenly across them so the bar moves predictably even
                    # though we can't see inside each pass.
                    report(
                        0.1 + 0.8 * (pass_idx / total_passes),
                        f"Pass {pass_idx + 1}/{total_passes}: {node.name}",
                    )
                    run_node(node, shot.frame_range, per_frame_channels, artifacts, flow_cache, {})
                if borrowed is not None:
                    # The post steps work on this run's passes only.
                    for name in borrowed.artifacts:
                        artifacts.pop(name, None)
                    empty = earlier_run.fill_empty_frames(per_frame_channels, shot.frame_range)
                    if empty:
                        _log.warning(
                            "No camera on %d frames: they are written empty (from %d).",
                            len(empty),
                            empty[0],
                        )
                per_frame_channels, applied = apply_posts(per_frame_channels, artifacts, flow_cache)
                write_frames(per_frame_channels, artifacts, applied, None, True)
                del per_frame_channels
            else:
                # --- A long clip, in windows -------------------------------
                # Whole-clip passes (trackers, the camera, video models) run
                # once and their channels go to disk; the window-safe ones
                # run per window with `window_overlap` frames of context on
                # each side, and each window's core frames are written
                # before the next one starts. Host RAM is bounded by the
                # window, not the clip.
                clip = _clip_scope(ordered, resolved_by_name)
                win_nodes = [n for n in ordered if n.name not in clip]
                _log.info(
                    "Long clip: %d frames in %d windows of %d (+%d context each side). "
                    "Whole-clip passes: %s. Per window: %s.",
                    shot.frame_range[1] - shot.frame_range[0] + 1,
                    len(spans),
                    spans[0][3] - spans[0][2] + 1,
                    int(shot.window_overlap),
                    ", ".join(n.name for n in ordered if n.name in clip) or "none",
                    ", ".join(n.name for n in win_nodes),
                )
                steps = max(1, len(clip) + len(spans) * len(win_nodes))
                step = 0
                spill = make_work_dir("laov_spill_")
                try:
                    for node in ordered:
                        if node.name not in clip:
                            continue
                        report(0.1 + 0.8 * step / steps, f"{node.name} (whole clip)")
                        step += 1
                        clip_channels: dict[int, dict[str, Any]] = {}
                        run_node(node, shot.frame_range, clip_channels, artifacts, FlowCache(), {})
                        _spill_save(spill, node.name, clip_channels)
                        del clip_channels
                    pinned = {n.name: probe_or_fail(n) for n in win_nodes}
                    n_fade = max(0, int(shot.window_overlap) // 2)
                    tail: dict[int, dict[str, Any]] = {}
                    for wi, (run_a, run_b, core_a, core_b) in enumerate(spans):
                        arts_w = dict(artifacts)
                        flows_w = FlowCache()
                        win_channels: dict[int, dict[str, Any]] = {}
                        fade_names: set[str] = set()
                        # Same order as a whole-clip run, so a later pass
                        # still overrides an earlier one's channel.
                        for node in ordered:
                            if node.name in clip:
                                _spill_load(spill, node.name, run_a, run_b, win_channels)
                                continue
                            report(
                                0.1 + 0.8 * step / steps,
                                f"Window {wi + 1}/{len(spans)} ({core_a}-{core_b}): {node.name}",
                            )
                            step += 1
                            names = run_node(
                                node,
                                (run_a, run_b),
                                win_channels,
                                arts_w,
                                flows_w,
                                pinned.get(node.name, {}),
                                (core_a, core_b),
                            )
                            if getattr(resolved_by_name[node.name][1], "window_crossfade", False):
                                fade_names |= names
                        win_channels, applied = apply_posts(win_channels, arts_w, flows_w)
                        _crossfade_in(win_channels, tail, core_a, n_fade)
                        tail = {
                            fr: {
                                k: v.copy()
                                for k, v in win_channels.get(fr, {}).items()
                                if k in fade_names
                            }
                            for fr in range(core_b + 1, min(core_b + n_fade, run_b) + 1)
                        }
                        write_frames(
                            win_channels, arts_w, applied, set(range(core_a, core_b + 1)), False
                        )
                        del win_channels, arts_w, flows_w
                        _free_gpu_memory()
                finally:
                    shutil.rmtree(spill, ignore_errors=True)

            all_by_user = bool(by_user) and len(by_user) == len(ordered)
            if all_by_user and first_written is None:
                token.skip_shot()  # nothing left of this shot
                token.raise_if_cancelled()
            if (
                job.keep_going
                and ordered
                and len(failed_passes) == len(ordered)
                and not all_by_user
            ):
                raise RuntimeError("no pass worked. " + _failure_lines(failed_passes))
            shot.sidecars["utility"] = first_written or sidecar_dir
            try:
                _write_display_cloud(shot, sidecar_dir, written_channels, per_pass, reader)
            except Exception:
                # The camera, its points and the USD are already on disk.
                _log.warning("could not write the display point cloud", exc_info=True)
            try:
                files = _run_files(
                    shot,
                    sidecar_dir,
                    sidecar_template,
                    written_channels,
                    per_pass,
                    writer._delivery_corrupts_crypto(),
                    _matte_info(ordered, resolved_by_name, shot, rr),
                )
                rr.files = files
                comp = _write_comp_script(
                    shot,
                    sidecar_dir,
                    files,
                    borrowed.run if borrowed is not None else None,
                    [n.name for n in ordered if n.name in by_user],
                )
                if comp is not None:
                    shot.sidecars["comp"] = comp
            except Exception:
                # A starter script is a convenience: never fail a finished run on it.
                _log.warning("could not write the Nuke comp script", exc_info=True)
            if shot.stability_qc:
                _stability_qc(rr, qc_index, ordered, resolved_by_name)
            if failed_passes:
                lines = [f"{n}: {why}" for n, why in failed_passes.items()]
                _log.warning("Run finished WITHOUT %s", "; ".join(lines))
                shot.notes = "\n".join(filter(None, [shot.notes, *lines]))
            shot.status = "done"
            report(
                1.0, "Done." if not failed_passes else f"Done without {', '.join(failed_passes)}."
            )
        except CancelledError:
            # Distinct status so the GUI can render "Cancelled" rather
            # than "Failed", and downstream tooling can tell the
            # difference between "user aborted" and "actually broken".
            # Partial sidecars on disk are accepted as the price of
            # cancelling — cleaning them up automatically would surprise
            # users who wanted to inspect what got written.
            shot.status = "skipped" if token.outcome == "skipped" else "cancelled"
            _log.info("Shot skipped by you." if shot.status == "skipped" else "Cancelled by you.")
            raise
        except Exception:
            shot.status = "failed"
            raise
        return job

    @staticmethod
    def _run_pass(
        instance: UtilityPass,
        cls: type[UtilityPass],
        name: str,
        reader: Any,
        shot: Shot,
        artifacts: dict[str, dict[int, Any]],
        per_frame_channels: dict[int, dict[str, Any]],
        flow_cache: FlowCache,
        frame_range: tuple[int, int] | None = None,
        token: CancelToken | None = None,
    ) -> set[str]:
        """One pass: feed artifacts in, run it on `frame_range` (default:
        the shot's), collect its channels, artifacts and sidecars. Returns
        the names of the channels it wrote."""
        # Pipe upstream artifacts into passes that declare requires.
        # Default `ingest_artifacts` is a no-op so flow/depth/normals
        # pay nothing; refiner passes read sam3_hard_masks etc. here.
        if getattr(cls, "requires_artifacts", None) or getattr(cls, "optional_artifacts", None):
            instance.ingest_artifacts(artifacts)

        # Colour-maths passes (screen_pull) key on SCENE-LINEAR
        # pixels: the display transform's desaturation collapses
        # the chroma discriminant they depend on. Same OCIO
        # linearize stage, minus exposure/tonemap/EOTF.
        pass_reader = reader
        if getattr(cls, "input_colorspace", "") == "scene_linear" and isinstance(
            reader, DisplayTransformedReader
        ):
            pass_reader = LinearizedReader(reader)
        _reset_vram_peak()
        frame_outputs = instance.run_shot(pass_reader, frame_range or shot.frame_range)
        if token is not None:
            token.close_step()  # skipped until now: nothing of it is kept
        peak = _vram_peak_gib()
        if peak is not None:
            # Which pass decides the GPU a job needs (small cards).
            _log.info("%s: peak VRAM %.1f GB", name, peak)
        wrote: set[str] = set()
        for frame_idx, channels in frame_outputs.items():
            per_frame_channels.setdefault(frame_idx, {}).update(channels)
            wrote.update(channels)

        emitted = instance.emit_artifacts()
        for art_name, per_frame in emitted.items():
            artifacts.setdefault(art_name, {}).update(per_frame)
        # Mirror forward/backward flow into the FlowCache so the
        # smoother (and future passes) can read them by
        # (shot_id, frame, direction).
        if "forward_flow" in emitted:
            for f, arr in emitted["forward_flow"].items():
                flow_cache.put(shot.name, f, "forward", arr)
        if "backward_flow" in emitted:
            for f, arr in emitted["backward_flow"].items():
                flow_cache.put(shot.name, f, "backward", arr)

        # Non-EXR sidecars (camera .json / .nk / .ply ...). Default
        # emit_sidecars is a no-op, so EXR-only passes pay nothing.
        for tag, path in (instance.emit_sidecars(shot) or {}).items():
            shot.sidecars[tag] = Path(path)
        return wrote


def _failure_lines(failed: dict[str, str]) -> str:
    return "; ".join(f"{n}: {why}" for n, why in failed.items())


def _stability_qc(
    rr: RunReportBuilder,
    index: dict[int, dict[str, Path]],
    ordered: list[Any],
    resolved_by_name: dict[str, Any],
) -> None:
    """Stability QC of the delivered depth (read back from the sidecars) into
    the run report. Never raises: a QC must not fail a finished run."""
    from live_action_aov.io.channels import CH_Z
    from live_action_aov.qc.stability import depth_stability_from_files

    owner = ""
    for node in ordered:  # the last pass writing Z is the one delivered
        _pc, cls = resolved_by_name[node.name]
        if any(c.name == CH_Z for c in getattr(cls, "produces_channels", []) or []):
            owner = node.name
    if not owner or not index:
        return
    try:
        metrics, warnings = depth_stability_from_files(index)
        rr.stability(owner, CH_Z, metrics, warnings)
        _log.info("Stability QC (%s, Z): %s", owner, metrics)
    except Exception:
        _log.warning("stability QC failed", exc_info=True)


def _write_run_report(rr: RunReportBuilder, shot: Shot, status: str, error: str) -> None:
    """`logs/<shot>_v###.run_report.json` + its one-line summary in the log.
    Never raises: a report must not turn a finished run into a failed one."""
    try:
        rep = rr.finish(shot, status, error)
        path = write_report(rep, report_path(shot))
        shot.sidecars["run_report"] = path
        _log.info("Run report: %s", rep.summary)
        for n in rep.needs_human:
            where = f" (frames {n.frames[0]}-{n.frames[1]})" if n.frames else ""
            _log.warning("Needs a human: %s%s", n.reason, where)
        _log.info("Run report written: %s", path)
    except Exception:
        _log.warning("could not write the run report", exc_info=True)
    finally:
        rr.ram.stop()


def _window_plan(shot: Shot, classes: list[type[UtilityPass]]) -> list[tuple[int, int, int, int]]:
    """The frame windows of this run: (run_first, run_last, core_first,
    core_last) in plate frame numbers, ends inclusive. One entry = the whole
    clip in one go (the clip fits, windows are off, or no pass of the job
    can run in windows)."""
    first, last = shot.frame_range
    n = last - first + 1
    whole = [(first, last, first, last)]
    want = shot.window_frames
    if want is None or not any(getattr(c, "window_safe", False) for c in classes):
        return whole
    overlap = max(0, int(shot.window_overlap))
    if want == "auto":
        res = (shot.crop[2], shot.crop[3]) if shot.crop is not None else shot.resolution
        channels = min(hardware.DEFAULT_CHANNELS, 6 + 8 * len(classes))
        free = hardware.detect_ram()[1]
        win = hardware.plan_windows(res, n, free, shot.proxy_long_edge, channels, overlap)
        if win is None:
            return whole
        _log.info(
            "This clip needs about %.0f GB of RAM in one go (%.0f GB free): running it in windows.",
            hardware.estimate_ram_gb(res, n, shot.proxy_long_edge, channels),
            free or 0.0,
        )
    else:
        win = int(want)
    spans = hardware.window_spans(n, win, overlap)
    return [(first + ra, first + rb - 1, first + ca, first + cb - 1) for ra, rb, ca, cb in spans]


def _clip_scope(
    ordered: list[PassNode], resolved_by_name: dict[str, tuple[PassConfig, type[UtilityPass]]]
) -> set[str]:
    """Passes that run once on the whole clip: those that are not
    window-safe, and whatever a whole-clip pass REQUIRES (its input has to
    exist for the whole clip before it runs)."""
    clip = {
        n.name for n in ordered if not getattr(resolved_by_name[n.name][1], "window_safe", False)
    }
    provider = {a: n.name for n in ordered for a in n.provides}
    changed = True
    while changed:
        changed = False
        for n in ordered:
            if n.name not in clip:
                continue
            for a in n.requires:
                p = provider.get(a)
                if p is not None and p not in clip:
                    clip.add(p)
                    changed = True
    return clip


def _spill_save(folder: Path, node: str, channels: dict[int, dict[str, Any]]) -> None:
    """A whole-clip pass's channels, one file per frame, out of RAM."""
    import numpy as np

    for frame, chans in channels.items():
        if chans:
            np.savez(folder / f"{node}.{frame}.npz", **chans)


def _spill_load(
    folder: Path, node: str, first: int, last: int, out: dict[int, dict[str, Any]]
) -> None:
    import numpy as np

    for frame in range(first, last + 1):
        p = folder / f"{node}.{frame}.npz"
        if p.is_file():
            with np.load(p) as z:
                out.setdefault(frame, {}).update({k: z[k] for k in z.files})


def _crossfade_in(
    channels: dict[int, dict[str, Any]], tail: dict[int, dict[str, Any]], core_first: int, n: int
) -> None:
    """Blend the previous window's result into this window's first `n`
    frames (mostly the old one on the first frame, all the new one after
    the last), so a result that differs between two windows changes over a
    few frames instead of popping at the cut. Pixels the two windows agree
    on are left exactly as they are."""
    import numpy as np

    for i in range(n):
        frame = core_first + i
        old, new = tail.get(frame), channels.get(frame)
        if not old or not new:
            continue
        w_old = 1.0 - (i + 1) / (n + 1)
        for name, a in old.items():
            b = new.get(name)
            if b is None or b.shape != a.shape:
                continue
            mixed = (w_old * a + (1.0 - w_old) * b).astype(b.dtype, copy=False)
            new[name] = np.where(a == b, b, mixed)


def _reset_vram_peak() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _vram_peak_gib() -> float | None:
    """Peak VRAM torch reserved since the last reset (None without CUDA)."""
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_reserved()) / 2**30
    except Exception:
        pass
    return None


def _free_gpu_memory() -> None:
    """Run a GC pass + release torch's cached GPU blocks back to the driver
    (CUDA, or the Apple GPU on a Mac).

    Called after each pass unloads its model so the freed allocations are
    actually returned (torch caches them otherwise) before the next pass —
    or the next shot — loads. No-op when torch or a GPU aren't present.
    """
    import gc

    from live_action_aov.core.device import empty_cache

    gc.collect()
    empty_cache()


def _smooth_wanted(value: Any) -> bool:
    """Resolve a `smooth` param value to a boolean.

    Accepts:
      - "auto"            → True (per-frame backends get smoothing by default)
      - True / "true" / 1 → True
      - False / "false"/0 → False
      - None              → False (explicit opt-out via config)
    """
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        return v in {"auto", "true", "1", "yes", "on"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _stabilise_mode(value: Any) -> str | None:
    """Resolve a pass's `stabilise` param: None (off) or a stabiliser mode.

    Off: None / False / "off" / "false" / "no" / "". On: "median", "mean",
    "blend", "median_mean"; True / "on" / "true" mean "median".
    """
    if value is None or value is False:
        return None
    if value is True:
        return "median"
    v = str(value).strip().lower()
    if v in {"", "off", "false", "no", "0", "none"}:
        return None
    if v in {"on", "true", "yes", "1"}:
        return "median"
    if v in {"median", "mean", "blend", "median_mean"}:
        return v
    raise ValueError(f"stabilise: expected off, median, mean, blend or median_mean, got {value!r}")


def _node_for(pc: PassConfig, cls: type[UtilityPass]) -> PassNode:
    return PassNode(
        name=pc.name,
        plugin=pc.name,
        provides=tuple(getattr(cls, "provides_artifacts", ()) or ()),
        requires=tuple(getattr(cls, "requires_artifacts", ()) or ()),
        optional=tuple(getattr(cls, "optional_artifacts", ()) or ()),
    )


def _hash_pattern(template: str) -> str:
    """`shot.utility.{frame:04d}.exr` -> `shot.utility.####.exr`."""
    import re

    return re.sub(r"\{frame:0?(\d+)d\}", lambda m: "#" * int(m.group(1)), template)


def _write_display_cloud(
    shot: Shot,
    sidecar_dir: Path,
    written_channels: dict[str, Path],
    per_pass: bool,
    reader: Any,
) -> None:
    """With a camera: the point cloud made for looking at (dense when the run
    wrote depth), as an OBJ + colour atlas for Nuke and inside the camera's
    USD. See `io.writers.display_cloud`."""
    import numpy as np
    import OpenImageIO as oiio

    from live_action_aov.core.output_layout import CAMERA_DIR, sub_dir
    from live_action_aov.io.camera_schema import CameraSolve
    from live_action_aov.io.writers.display_cloud import build_display_cloud, write_cloud_obj
    from live_action_aov.io.writers.usd import write_usd

    cam_json = shot.sidecars.get("camera")
    if cam_json is None or not Path(cam_json).exists():
        return
    solve = CameraSolve.model_validate_json(Path(cam_json).read_text(encoding="utf-8"))
    wanted = [
        c
        for c in written_channels
        if c in ("Z", "depth.confidence") or c.startswith(("mask.", "matte."))
    ]

    def read_plate(frame: int) -> np.ndarray:
        return np.asarray(reader.read_frame(frame)[0])[..., :3]

    def read_passes(frame: int) -> dict[str, np.ndarray]:
        by_file: dict[Path, list[str]] = {}
        for c in wanted:
            g = pass_group(c)
            tmpl = frame_template(shot, g, sub=g) if per_pass else layout_sidecar_template(shot)
            by_file.setdefault(Path(sidecar_dir) / tmpl.format(frame=frame), []).append(c)
        out: dict[str, np.ndarray] = {}
        for path, chans in by_file.items():
            inp = oiio.ImageInput.open(str(path))
            if inp is None:
                continue
            try:
                spec = inp.spec()
                names = list(spec.channelnames)
                px = np.asarray(inp.read_image(0, 0, 0, spec.nchannels, oiio.FLOAT)).reshape(
                    spec.height, spec.width, spec.nchannels
                )
            finally:
                inp.close()
            for c in chans:
                if c in names:
                    out[c] = px[..., names.index(c)]
        return out

    cloud = build_display_cloud(solve, read_plate, read_passes if "Z" in wanted else None)
    if cloud is None:
        return
    face = np.mean([e.translation for e in solve.extrinsics], axis=0)
    obj, tex = write_cloud_obj(
        cloud, sub_dir(shot, CAMERA_DIR) / file_name(shot, "cloud", "obj"), face
    )
    shot.sidecars["camera_cloud_obj"] = obj
    shot.sidecars["camera_cloud_tex"] = tex
    usd = shot.sidecars.get("camera_usd")
    if usd is not None:
        write_usd(Path(usd), solve, cloud)
    _log.info("Display point cloud: %s", cloud.note)


def _record_input(rr: RunReportBuilder, shot: Shot, reader: Any, desqueezed: bool) -> None:
    """The report's `input` block. Never raises: a report must not fail a run."""
    try:
        rr.input = record_input(shot, reader, desqueezed)
    except Exception:
        _log.warning("could not record how the plate was read", exc_info=True)


def _run_files(
    shot: Shot,
    sidecar_dir: Path,
    sidecar_template: str,
    written_channels: dict[str, Path],
    per_pass: bool,
    crypto_split: bool,
    matte_info: MatteInfo,
) -> RunFiles:
    """The files this run wrote, as paths inside its version folder: for its
    comp script, its report, and a later run added to it."""
    pattern = _hash_pattern(sidecar_template)
    crypto = [c for c in written_channels if c.lower().startswith("crypto")]
    out = RunFiles(
        matte_engine=matte_info.matte,
        mask_detector=matte_info.detector,
        soft_masks=matte_info.soft_masks,
    )
    if per_pass:
        groups: dict[str, list[str]] = {}
        for ch in written_channels:
            if ch in crypto:
                continue
            groups.setdefault(pass_group(ch), []).append(ch)
        for g, chs in groups.items():
            out.passes.append(
                PassFiles(
                    label=g, pattern=_hash_pattern(frame_template(shot, g, sub=g)), channels=chs
                )
            )
        if crypto:
            cg = pass_group(crypto[0])
            out.cryptomatte = _hash_pattern(
                frame_template(shot, "crypto" if crypto_split else cg, sub=cg)
            )
    else:
        main = [c for c in written_channels if c not in crypto]
        if main:
            out.passes.append(PassFiles(label="all passes", pattern=pattern, channels=main))
        if crypto:
            out.cryptomatte = (
                _hash_pattern(frame_template(shot, "crypto")) if crypto_split else pattern
            )

    def inside(path: Path | None) -> str:
        if path is None:
            return ""
        try:
            return Path(path).relative_to(sidecar_dir).as_posix()
        except ValueError:
            return ""

    out.camera = inside(shot.sidecars.get("camera"))
    out.camera_nuke = inside(shot.sidecars.get("camera_nk"))
    # The cloud made for looking at when there is one, else the solve's points.
    out.points = inside(
        shot.sidecars.get("camera_cloud_obj") or shot.sidecars.get("camera_points_obj")
    )
    if out.points and "camera_cloud_obj" in shot.sidecars:
        out.points_colours = inside(shot.sidecars.get("camera_cloud_tex"))
    head_cam, mesh = shot.sidecars.get("head_camera_nk"), shot.sidecars.get("head_obj")
    if head_cam is not None and mesh is not None:
        pad = "#" * frame_padding(shot.sequence_pattern)
        out.head = HeadFiles(
            camera_nuke=inside(head_cam),
            mesh=inside(Path(mesh).parent / file_name(shot, "head", "obj", frame=pad)),
            made_by=_head_made_by(shot.sidecars.get("head_json")),
        )
    return out


def _write_comp_script(
    shot: Shot,
    sidecar_dir: Path,
    files: RunFiles,
    earlier: earlier_run.EarlierRun | None = None,
    skipped: list[str] | None = None,
) -> Path | None:
    """`<shot>.comp.nk`: every output of the run wired up in Nuke, with the
    passes of the run it was added to (`earlier`)."""
    from live_action_aov.io.writers.nuke_comp import CompRead, HeadGeo, write_comp_script

    cam = shot.sidecars.get("camera_nk")
    if not files.passes and not files.cryptomatte and cam is None:
        return None
    reads = [
        CompRead(group=p.label, rel_pattern=p.pattern, channels=p.channels) for p in files.passes
    ]
    camera_nk = Path(cam) if cam is not None else None
    crypto, points, colours = files.cryptomatte, files.points, files.points_colours
    info = MatteInfo(files.matte_engine, files.mask_detector, files.soft_masks)
    head_files, head_cam = files.head, shot.sidecars.get("head_camera_nk")
    note = ""
    if earlier is not None:
        parts = earlier_run.comp_parts(earlier, {c for p in files.passes for c in p.channels})
        label = Path(sidecar_dir).name
        reads = [CompRead(f"{r.group} {label}", r.rel_pattern, r.channels) for r in reads] + [
            CompRead(p.label, p.pattern, p.channels) for p in parts.passes
        ]
        crypto = crypto or parts.cryptomatte
        if camera_nk is None:
            camera_nk = parts.camera_nuke
            points, colours = parts.points, parts.points_colours
        if head_files is None:
            head_files, head_cam = parts.head, parts.head_camera
        info = MatteInfo(parts.matte_engine, parts.mask_detector, parts.soft_masks)
        bases = " and ".join(r.label for r in earlier.chain())
        note = f"{label} adds to {bases}.\nKeep these folders next to each other."
    if skipped:
        note = "\n".join(filter(None, [note, f"Skipped by you: {', '.join(skipped)}"]))
    head: HeadGeo | None = None
    if head_files is not None and head_cam is not None:
        text = Path(head_cam).read_text(encoding="utf-8")
        head = HeadGeo(camera=text, rel_path=head_files.mesh, made_by=head_files.made_by)
    out = Path(sidecar_dir) / file_name(shot, "comp", "nk")
    return write_comp_script(
        out,
        shot_name=shot.name,
        plate_pattern=(Path(shot.folder) / shot.sequence_pattern).as_posix(),
        frame_range=tuple(shot.frame_range),
        resolution=tuple(shot.resolution),
        pixel_aspect=float(shot.pixel_aspect),
        reads=reads,
        camera_nk=camera_nk,
        points_obj_rel=points or None,
        points_tex_rel=colours or None,
        crypto_rel_pattern=crypto or None,
        matte_info=info,
        plate_colorspace=shot.colorspace,
        head_geo=head,
        note=note,
    )


def _matte_info(
    ordered: list[PassNode],
    resolved_by_name: dict[str, tuple[PassConfig, type[UtilityPass]]],
    shot: Shot,
    rr: RunReportBuilder,
) -> MatteInfo:
    """Which engines made the mattes, for the comp script's labels: the
    refiner that wrote `matte.rgba` (and what the run report says it really
    used: LTX falls back to ViTMatte), and the detector of `mask.*`."""
    info = MatteInfo()
    for node in ordered:
        pc, cls = resolved_by_name[node.name]
        pr = rr.passes.get(node.name)
        if pr is None or pr.status != "ran":
            continue
        params = {
            **getattr(cls, "DEFAULT_PARAMS", {}),
            **pc.params,
            **shot.pass_overrides.get(node.name, {}),
        }
        provides = set(getattr(cls, "provides_artifacts", ()) or ())
        if "matte_heroes" in provides and not params.get("channel_suffix"):
            # A suffixed refiner (compare mode) writes its own layers.
            info.matte = matte_engine_label(
                cls.name,
                pr.engine,
                str(pr.extra.get("mode", "")),
                partial=any(f.partial for f in pr.fallbacks),
            )
            info.soft_masks = bool(params.get("refine_all_masks"))
        if "sam3_hard_masks" in provides:
            info.detector = engine_name(pr.engine or cls.name)
    return info


def _head_made_by(info: Any) -> str:
    """The comp's words for the landmark model behind the head."""
    try:
        d = json.loads(Path(info).read_text(encoding="utf-8"))
        used, asked = str(d["landmark_model"]), str(d["landmark_model_asked"])
    except (OSError, TypeError, KeyError, ValueError):
        return ""
    return f"{used} model" + (f", NOT the {asked} one asked for" if used != asked else "")


def _base_attrs(
    shot: Shot,
    job: Job,
    artifacts: dict[str, dict[int, Any]],
    applied_post: list[dict[str, Any]],
) -> dict[str, Any]:
    base: dict[str, Any] = {
        f"{METADATA_NAMESPACE}/version": "1.0.0",
        f"{METADATA_NAMESPACE}/created": _dt.datetime.now(_dt.UTC).isoformat(),
        f"{METADATA_NAMESPACE}/plate_source": str(shot.folder),
        f"{METADATA_NAMESPACE}/job_id": job.job_id,
        f"{METADATA_NAMESPACE}/shot_name": shot.name,
        f"{METADATA_NAMESPACE}/input/colorspace": shot.colorspace,
        f"{METADATA_NAMESPACE}/input/exposure_offset": float(
            shot.transform.computed_exposure_ev or 0.0
        ),
        f"{METADATA_NAMESPACE}/input/exposure_anchor": shot.transform.exposure_anchor,
        f"{METADATA_NAMESPACE}/input/tonemap": shot.transform.tonemap,
        f"{METADATA_NAMESPACE}/input/eotf": shot.transform.output_eotf,
    }
    # A movie plate: where the frames came from, its timecode and rate.
    movie = read_movie_sidecar(Path(shot.folder))
    if movie is not None:
        info = movie.get("movie") or {}
        base[f"{METADATA_NAMESPACE}/input/source_movie"] = str(info.get("path", ""))
        if info.get("timecode"):
            base[f"{METADATA_NAMESPACE}/input/timecode_start"] = str(info["timecode"])
        if info.get("fps"):
            base[f"{METADATA_NAMESPACE}/input/fps"] = float(info["fps"])
    # Parallax estimate (flow artifact) — one scalar per shot, exposed as a
    # header attribute so downstream passes can route (v2a).
    parallax = artifacts.get("parallax_estimate") or {}
    if parallax:
        sample_arr = next(iter(parallax.values()))
        try:
            base[f"{METADATA_NAMESPACE}/flow/parallax_estimate"] = float(sample_arr[0])
        except (IndexError, TypeError, ValueError):
            pass
        base[f"{METADATA_NAMESPACE}/flow/direction"] = "bidirectional"
        base[f"{METADATA_NAMESPACE}/flow/unit"] = "pixels_at_plate_res"
        # forward/backward .v point UP (Nuke axes); motion/back .y point down.
        # Absent on older renders, where the aliases still pointed down.
        base[f"{METADATA_NAMESPACE}/flow/nuke_aliases_v"] = "up"
    # Depth-pass normalization constants (trap 5 — per-clip, not per-frame).
    for art_key, attr_key in (
        ("depth_norm_min", "depth/normalization/min"),
        ("depth_norm_max", "depth/normalization/max"),
    ):
        art = artifacts.get(art_key) or {}
        if art:
            sample_arr = next(iter(art.values()))
            try:
                base[f"{METADATA_NAMESPACE}/{attr_key}"] = float(sample_arr[0])
            except (IndexError, TypeError, ValueError):
                pass
    # Metric-depth backends (DepthPro) flag themselves via `depth_metric` so
    # the sidecar headers read `metric / meters` instead of the relative /
    # per-clip wiring used by DA V2 + DepthCrafter. Metric wins if both are
    # present (mixed-backend jobs are undefined but should prefer metric).
    if artifacts.get("depth_metric"):
        base[f"{METADATA_NAMESPACE}/depth/space"] = "metric"
        base[f"{METADATA_NAMESPACE}/depth/unit"] = "meters"
    elif artifacts.get("depth_norm_min") and artifacts.get("depth_norm_max"):
        base[f"{METADATA_NAMESPACE}/depth/space"] = "relative"
        base[f"{METADATA_NAMESPACE}/depth/unit"] = "normalized_per_clip"
    # The head track: the landmark model that made the head, and the one asked
    # for (they differ when the pass had to use the smaller one).
    head = next(iter((artifacts.get("head_track_info") or {}).values()), None)
    if head:
        base[f"{METADATA_NAMESPACE}/head_track/landmark_model"] = str(head["used"])
        base[f"{METADATA_NAMESPACE}/head_track/landmark_model_asked"] = str(head["asked"])
    # Matte-pass metadata (Phase 3). Detector + refiner identities are
    # stamped from the per-pass loop later; this block adds the richer
    # matte-specific attrs: the concept list from SAM 3, the per-slot hero
    # names/track_ids/scores from the refiner, and the commercial-safety
    # flag downstream QC uses to decide if a deliverable may ship. The
    # refiner's license decides commercial safety (detector is always SAM3;
    # it's the refiner that flips to non-commercial when MatAnyone 2 is
    # wired in Round 2).
    matte_concepts = artifacts.get("matte_concepts") or {}
    if matte_concepts:
        concepts = next(iter(matte_concepts.values())) or []
        base[f"{METADATA_NAMESPACE}/matte/concepts"] = ",".join(str(c) for c in concepts)
    matte_heroes = artifacts.get("matte_heroes") or {}
    if matte_heroes:
        heroes = next(iter(matte_heroes.values())) or []
        for hero in heroes:
            slot = str(hero.get("slot", "")).lower()
            if slot not in {"r", "g", "b", "a"}:
                continue
            prefix = f"{METADATA_NAMESPACE}/matte/hero_{slot}"
            base[f"{prefix}/label"] = str(hero.get("label", ""))
            base[f"{prefix}/track_id"] = int(hero.get("track_id", 0))
            base[f"{prefix}/score"] = float(hero.get("score", 0.0))
            # Slot -> Cryptomatte table: which crypto object this slot is.
            if hero.get("crypto_name"):
                base[f"{prefix}/crypto_name"] = str(hero["crypto_name"])
                base[f"{prefix}/crypto_id"] = str(hero.get("crypto_id", ""))
            if hero.get("mean_area") is not None:
                base[f"{prefix}/mean_area"] = float(hero["mean_area"])
    # Temporal smoothers — stamped under `smooth/`.
    smoothers = [p for p in applied_post if p["name"] == "temporal_smooth"]
    if smoothers:
        # Disambiguate per-pass auto-wired smoothers via a `::<pass>` suffix on
        # the metadata key. Manual post entries keep their raw name.
        tagged: list[str] = []
        for p in smoothers:
            auto_for = p["params"].get("_auto_for")
            key = f"{p['name']}::{auto_for}" if auto_for else p["name"]
            tagged.append(key)
            base[f"{METADATA_NAMESPACE}/smooth/{key}/algorithm"] = p["algorithm"]
            base[f"{METADATA_NAMESPACE}/smooth/{key}/applied_to"] = ",".join(p["applied_to"])
            if auto_for:
                base[f"{METADATA_NAMESPACE}/smooth/{key}/auto_for"] = auto_for
            if "alpha" in p["params"]:
                base[f"{METADATA_NAMESPACE}/smooth/{key}/alpha"] = float(p["params"]["alpha"])
            if str(p["params"].get("fb_mode", "absolute")).lower() != "absolute":
                base[f"{METADATA_NAMESPACE}/smooth/{key}/fb_mode"] = str(p["params"]["fb_mode"])
            if "fb_threshold_px" in p["params"]:
                base[f"{METADATA_NAMESPACE}/smooth/{key}/fb_threshold"] = float(
                    p["params"]["fb_threshold_px"]
                )
        base[f"{METADATA_NAMESPACE}/smooth/post_processors"] = ",".join(tagged)
    # Window stabilisers (opt-in) — own keys under `smooth/`, so a run without
    # them writes exactly the header it wrote before they existed.
    for p in [p for p in applied_post if p["name"] == "temporal_stabilise"]:
        auto_for = p["params"].get("_auto_for")
        key = f"{p['name']}::{auto_for}" if auto_for else p["name"]
        base[f"{METADATA_NAMESPACE}/smooth/{key}/algorithm"] = p["algorithm"]
        base[f"{METADATA_NAMESPACE}/smooth/{key}/applied_to"] = ",".join(p["applied_to"])
        base[f"{METADATA_NAMESPACE}/smooth/{key}/mode"] = str(p["params"].get("mode", ""))
        base[f"{METADATA_NAMESPACE}/smooth/{key}/window"] = int(p["params"].get("window", 0))
        if p["params"].get("soft_edges"):
            base[f"{METADATA_NAMESPACE}/smooth/{key}/soft_edges"] = 1

    # Position derivation — lives under `position/`.
    positions = [p for p in applied_post if p["name"] == "position_from_depth"]
    if positions:
        p = positions[0]
        base[f"{METADATA_NAMESPACE}/position/derived_from"] = "depth"
        base[f"{METADATA_NAMESPACE}/position/algorithm"] = p["algorithm"]
        src = p["params"].get("_intrinsics_source", "approximate_from_hfov")
        base[f"{METADATA_NAMESPACE}/position/intrinsics_source"] = src
        resolved = p["params"].get("_resolved_intrinsics")
        if resolved is not None:
            fx, fy, cx, cy = resolved
            base[f"{METADATA_NAMESPACE}/position/fx"] = float(fx)
            base[f"{METADATA_NAMESPACE}/position/fy"] = float(fy)
            base[f"{METADATA_NAMESPACE}/position/cx"] = float(cx)
            base[f"{METADATA_NAMESPACE}/position/cy"] = float(cy)

    # SSAO — stamped under `ao/`. Derived purely from Z + N channels, so
    # we record the input provenance so downstream QC can tell a synth
    # AO apart from a rendered one.
    aos = [p for p in applied_post if p["name"] == "ssao"]
    if aos:
        p = aos[0]
        base[f"{METADATA_NAMESPACE}/ao/derived_from"] = "depth+normals"
        base[f"{METADATA_NAMESPACE}/ao/algorithm"] = p["algorithm"]
        base[f"{METADATA_NAMESPACE}/ao/radius"] = float(p["params"].get("radius", 0.0))
        base[f"{METADATA_NAMESPACE}/ao/samples"] = int(p["params"].get("samples", 0))
        base[f"{METADATA_NAMESPACE}/ao/bias"] = float(p["params"].get("bias", 0.0))
        base[f"{METADATA_NAMESPACE}/ao/intensity"] = float(p["params"].get("intensity", 1.0))

    # Cryptomatte — the pass emits the full `cryptomatte/<keyhash>/*` header
    # attrs (name, hash, conversion, manifest) as a shot-level artifact.
    # These are NOT under the liveaov namespace: Nuke's Cryptomatte node
    # reads them as `exr/cryptomatte/...`, so they must land verbatim.
    crypto_hdr = artifacts.get("cryptomatte_header") or {}
    if crypto_hdr:
        base.update(next(iter(crypto_hdr.values())) or {})

    return base


def _upscale_channels_to_plate(
    channels: dict[str, Any],
    plate_h: int,
    plate_w: int,
    nearest: set[str] | frozenset[str] = frozenset(),
    renormalize_normals: bool = False,
) -> dict[str, Any]:
    """Upscale each per-frame channel array back to plate resolution.

    Channels named in `nearest` are resampled nearest-neighbour: ID channels
    (Cryptomatte hash ids and their paired coverage) must never be blended,
    a bilinear mix of two ids is a third id that names no object.

    Proxy mode ran passes at a smaller resolution for speed; sidecars
    should still match the plate so comp can use them without an
    extra Resize node. Depth / normals / AO / matte are all scalar-ish
    fields; bilinear upscale is correct for depth + matte + AO. For
    normals we'd ideally renormalise to unit length post-upscale, but
    the NormalCrafter pass already renormalises inside its own
    run_shot after its own internal resize step, so by the time we
    get here normals are unit-length at the proxy resolution and the
    bilinear upscale introduces tiny sub-unit drift that's
    indistinguishable in comp. `renormalize_normals` (de-squeezed runs)
    makes N unit length again after the resample. Flow channels
    (motion.x/y etc.) are pixel-magnitude fields — bilinear upscale is
    topologically correct but the magnitudes need to scale by the
    upscale ratio, per axis (an anamorphic write-back stretches one axis
    only). We apply that correction inline.
    """
    import cv2

    upscaled: dict[str, Any] = {}
    scale_w: float | None = None
    scale_h: float | None = None
    flow_channels = set(FLOW_VECTOR_CHANNELS)
    for name, arr in channels.items():
        if arr.ndim < 2 or (arr.shape[0] == plate_h and arr.shape[1] == plate_w):
            upscaled[name] = arr
            continue
        if scale_w is None:
            scale_h = plate_h / arr.shape[0]
            scale_w = plate_w / arr.shape[1]
        interp = cv2.INTER_NEAREST if name in nearest else cv2.INTER_LINEAR
        up = cv2.resize(arr, (plate_w, plate_h), interpolation=interp)
        if name in flow_channels:
            # Flow vectors are in source-pixel units. When we upscale
            # the field, each vector's magnitude scales with the
            # pixel-stride change — otherwise a 5-pixel displacement
            # at proxy res stays 5 pixels at plate res, which is
            # pointing a frame at the wrong target position.
            axis_scale = scale_w if name.endswith((".x", ".u")) else scale_h
            up = up * float(axis_scale or 1.0)
        upscaled[name] = up.astype(arr.dtype, copy=False)
    if renormalize_normals and all(c in upscaled for c in NORMAL_XYZ):
        import numpy as np

        n = np.stack([np.asarray(upscaled[c], dtype=np.float32) for c in NORMAL_XYZ], axis=-1)
        length = np.linalg.norm(n, axis=-1, keepdims=True)
        n = np.where(length > 1e-6, n / np.maximum(length, 1e-6), n)
        for i, c in enumerate(NORMAL_XYZ):
            upscaled[c] = n[..., i].astype(np.float32)
    return upscaled


def _warn_if_name_disagrees(shot: Shot, reader: Any) -> None:
    """Colourspace on auto (command line, job files): the run keeps to the
    file's own header, but says so when the plate's name tells another story."""
    if shot.colorspace and shot.colorspace != "auto":
        return
    hint = colorspace_from_name(shot.sequence_pattern, Path(shot.folder).name)
    if hint is None:
        return
    if isinstance(reader, DisplayTransformedReader):
        used = reader._resolve_colorspace()
        if used in hint.choices:
            return
        what = f"this run reads it as {used}"
    else:
        what = "this run gives the pixels to the passes as they are"
    _log.warning(
        "Colourspace: the plate's name says %s, but %s. If the name is right, set it with "
        "--colorspace %s (and --display-transform).",
        hint.said,
        what,
        " or ".join(hint.choices),
    )


def _desqueeze_wanted(shot: Shot, classes: list[type[UtilityPass]]) -> bool:
    """`Shot.desqueeze` on an anamorphic plate, and nothing in the run that
    needs the plate's own pixels (a camera solve / splat writes a camera for
    the plate as it is: those runs keep the plate squeezed)."""
    if not getattr(shot, "desqueeze", False) or not is_squeezed(shot.pixel_aspect):
        return False
    whole = [c.name for c in classes if getattr(c, "needs_full_frame", False)]
    if whole:
        _log.warning(
            "De-squeeze skipped: %s runs on the plate's own pixels (pixel aspect %.3f)",
            ", ".join(whole),
            float(shot.pixel_aspect),
        )
        return False
    return True


#: Channels the tracker proxy carries: flow both ways (+ its error), depth,
#: and every matte. Vector values stay in the passes' (plate) pixels.
_TRACKER_POINT_SAMPLED = frozenset({CH_Z})
_TRACKER_CHANNELS = frozenset(
    {CH_MOTION_X, CH_MOTION_Y, CH_BACK_X, CH_BACK_Y, CH_FLOW_CONFIDENCE, *FLOW_FB_CHANNELS, CH_Z}
)
_TRACKER_PREFIXES = ("mask.", "matte.", "mask_object.")
TRACKER_PROXY_COMPRESSION = "zips"
TRACKER_PROXY_DTYPE = "float16"


def tracker_proxy_channels(
    channels: dict[str, Any], scale: float
) -> tuple[dict[str, Any], tuple[int, int]]:
    """The tracker proxy's channels at `scale` of their size, and that size.

    Flow, mattes and confidences are area-averaged; Z is point-sampled at
    each proxy pixel's centre (an average would invent a depth between the
    foreground and the background). Vector values are NOT rescaled: a tracker
    reads the proxy at (x * scale, y * scale) and gets plate pixels back."""
    import cv2
    import numpy as np

    keep = {
        n: a
        for n, a in channels.items()
        if getattr(a, "ndim", 0) >= 2
        and (n in _TRACKER_CHANNELS or n.startswith(_TRACKER_PREFIXES))
    }
    if not keep:
        return {}, (0, 0)
    h, w = next(iter(keep.values())).shape[:2]
    tw, th = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    ys = np.clip(((np.arange(th) + 0.5) * h / th).astype(np.int64), 0, h - 1)
    xs = np.clip(((np.arange(tw) + 0.5) * w / tw).astype(np.int64), 0, w - 1)
    out: dict[str, Any] = {}
    for n, a in keep.items():
        a = np.asarray(a, dtype=np.float32)
        if (tw, th) == (w, h):
            out[n] = a
        elif n in _TRACKER_POINT_SAMPLED:
            out[n] = np.ascontiguousarray(a[np.ix_(ys, xs)])
        else:
            out[n] = cv2.resize(a, (tw, th), interpolation=cv2.INTER_AREA)
    return out, (tw, th)


def _write_tracker_proxy(
    path: Path,
    channels: dict[str, Any],
    attrs: dict[str, Any],
    scale: float,
    pixel_aspect: float,
    window: dict[str, Any],
) -> None:
    """One small EXR for trackers next to the passes (`Shot.tracker_proxy`)."""
    small, (tw, th) = tracker_proxy_channels(channels, scale)
    if not small:
        return
    h, w = channels[next(iter(small))].shape[:2]
    meta = {k: v for k, v in attrs.items() if not str(k).startswith("cryptomatte/")}
    meta[f"{METADATA_NAMESPACE}/tracker_proxy/scale_x"] = tw / w
    meta[f"{METADATA_NAMESPACE}/tracker_proxy/scale_y"] = th / h
    meta[f"{METADATA_NAMESPACE}/tracker_proxy/source_size"] = f"{w}x{h}"
    meta[f"{METADATA_NAMESPACE}/tracker_proxy/vector_unit"] = "source_pixels"
    win: dict[str, Any] = {}
    if window:
        ox, oy = window["origin"]
        fw, fh = window["full_size"]
        sx, sy = tw / w, th / h
        win = {
            "origin": (int(round(ox * sx)), int(round(oy * sy))),
            "full_size": (max(1, int(round(fw * sx))), max(1, int(round(fh * sy)))),
        }
    ExrSidecarWriter._write_one(
        path,
        small,
        meta,
        pixel_aspect,
        TRACKER_PROXY_COMPRESSION,
        TRACKER_PROXY_DTYPE,
        **win,
    )


__all__ = ["LocalExecutor"]
