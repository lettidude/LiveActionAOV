"""Background submit worker — runs `LocalExecutor` off the UI thread.

The executor's `submit()` reads EXRs, loads torch models, and
iterates frames — blocking the UI for multiple seconds or minutes.
This worker hosts that call in a `QRunnable` and emits Qt signals for
start / finish / fail so the main window can update status + progress
without freezing.

Cancellation: each `submit()` call constructs a fresh `CancelToken`
and stashes it on the worker. The main window's Cancel button calls
`worker.cancel()`, which flips the token; the executor then raises
`CancelledError` at its next safe checkpoint (inside the running pass,
between passes, before each sidecar write). The result comes back with `cancelled=True` so
the UI can render "Cancelled" rather than a generic failure dialog.

Skip: `skip_step()` drops the running step only, `skip_shot()` ends this
run as "skipped" (or, with `later`, as "put off": the main window runs the
shot again at the end of the batch).

M2 progress is indeterminate (a busy spinner while `submit` runs).
Per-frame progress wants the executor to gain a `progress_callback`
hook; that lands with M3's polish pass alongside the histogram.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from live_action_aov.core.cancel import CancelledError, CancelToken, StepInfo
from live_action_aov.core.job import Job, PassConfig, Shot
from live_action_aov.core.output_layout import next_version_dir, run_dir
from live_action_aov.core.pass_base import DisplayTransformParams
from live_action_aov.core.run_report import SKIPPED_BY_YOU, skipped_by_user
from live_action_aov.executors.local import LocalExecutor
from live_action_aov.gui.pass_catalog import (
    STEADY_NORMALS,
    entry_params,
    expand_models,
    pass_label,
)
from live_action_aov.gui.shot_state import ClickInstance, ShotState
from live_action_aov.io.channels import CH_N_X, CH_N_Y, CH_N_Z


@dataclass(frozen=True)
class PassIssue:
    """One pass that did not run as asked."""

    name: str  # plugin name
    status: str  # "fell_back" | "failed" | "skipped"
    what: str  # "used vitmatte, not ltx" / "failed" / "skipped"
    reason: str = ""
    #: A designed route (camera SfM -> rotation-only ...): said, not alarming.
    expected: bool = False
    #: The artist skipped it, or a pass it needs: said, never an alarm.
    by_user: bool = False

    @property
    def label(self) -> str:
        return pass_label(self.name)

    def line(self) -> str:
        return f"{self.label}: {self.what}" + (f" - {self.reason}" if self.reason else "")


@dataclass(frozen=True)
class SubmitResult:
    shot_state_id: int
    success: bool
    sidecar_dir: Path | None
    error: str | None
    # True iff the run ended because the user clicked Cancel (or the
    # token was flipped externally). The MainWindow uses this to
    # branch on cancellation vs a real failure — partial sidecars on
    # disk after a cancel are expected, not an error condition.
    cancelled: bool = False
    #: It ended because the artist skipped this shot; `later`: "Do it later".
    skipped: bool = False
    later: bool = False
    # From the run's `logs/<shot>_v###.run_report.json` ("" when none).
    report_summary: str = ""
    needs_human: tuple[str, ...] = ()
    #: Every pass that did not run as asked, from the same report.
    issues: tuple[PassIssue, ...] = ()


def read_pass_issues(shot: Shot) -> tuple[PassIssue, ...]:
    """The passes of the run that just ended that fell back, failed or were
    skipped, with the reason the report gives."""
    path = shot.sidecars.get("run_report")
    if path is None:
        return ()
    try:
        from live_action_aov.core.run_report import load_report

        rep = load_report(Path(path))
    except Exception:
        return ()
    out: list[PassIssue] = []
    for p in rep.passes:
        if p.status == "fell_back":
            for f in (f for f in p.fallbacks if not f.partial):
                out.append(
                    PassIssue(
                        p.name, "fell_back", f"used {f.used}, not {f.wanted}", f.reason, f.expected
                    )
                )
        elif skipped_by_user(p):
            # "skipped by you", or "skipped" with what it needed as the reason.
            own = p.reason.startswith(SKIPPED_BY_YOU)
            what, why = (p.reason, "") if own else (p.status, _needs_label(p.reason))
            out.append(PassIssue(p.name, p.status, what, why, by_user=True))
        elif p.status in ("failed", "skipped"):
            out.append(PassIssue(p.name, p.status, p.status, p.reason))
    return tuple(out)


def _needs_label(reason: str) -> str:
    """ "needs camera_pycolmap, skipped by you" in the words of the app."""
    names, sep, rest = reason.removeprefix("needs ").rpartition(", ")
    return f"needs {', '.join(pass_label(n) for n in names.split(', '))}{sep}{rest}"


def read_run_report(shot: Shot) -> tuple[str, tuple[str, ...]]:
    """(one-line summary, needs-a-human lines) of the run that just ended."""
    path = shot.sidecars.get("run_report")
    if path is None:
        return "", ()
    try:
        from live_action_aov.core.run_report import load_report

        rep = load_report(Path(path))
    except Exception:
        return "", ()
    lines = tuple(
        n.reason + (f" (frames {n.frames[0]}-{n.frames[1]})" if n.frames else "")
        for n in rep.needs_human
    )
    return rep.summary, lines


class SubmitWorker(QObject):
    """One-shot async submit driver.

    Usage:
        worker = SubmitWorker()
        worker.finished.connect(main_window.on_submit_finished)
        worker.submit(shot_state)   # returns immediately
        worker.cancel()             # request abort at next checkpoint
    """

    finished = Signal(object)  # SubmitResult
    progress = Signal(float, str)  # fraction 0..1, label

    def __init__(self) -> None:
        super().__init__()
        self._pool = QThreadPool.globalInstance()
        # The token in flight, or None when nothing is running. Set
        # at submit() entry, cleared by the task on finish so a stale
        # cancel() call after a clean finish is a harmless no-op.
        self._cancel: CancelToken | None = None
        self._later = False

    def submit(self, shot_state: ShotState, skip: frozenset[str] = frozenset()) -> None:
        """`skip`: plugins to leave out (not installed on this machine)."""
        passes = passes_without(_build_pass_configs(shot_state), skip)
        job = Job(
            shot=_shot_state_to_core_shot(shot_state),
            passes=passes,
            # One pass that fails must not cost the artist the others.
            keep_going=True,
        )
        cancel = CancelToken()
        self._cancel = cancel
        self._later = False
        task = _SubmitTask(
            job=job,
            shot_state_id=id(shot_state),
            cancel=cancel,
            emit_result=self._emit_result,
            emit_progress=self._emit_progress,
            on_finished=self._on_task_finished,
        )
        self._pool.start(task)

    def cancel(self) -> None:
        """Request cancellation of the in-flight submit, if any.

        Safe to call multiple times — `CancelToken.cancel()` is
        idempotent. Safe to call when nothing is running — no-op.
        The running pass stops at its next safe point, its child
        processes and our own ComfyUI job end at once; a torch
        inference call that's mid-flight has to complete first.
        """
        if self._cancel is not None:
            self._cancel.cancel("Cancelled by you")

    def step_info(self) -> StepInfo | None:
        """The step that is running now, None between steps and when idle."""
        return self._cancel.step_info() if self._cancel is not None else None

    def skip_step(self, name: str) -> bool:
        """Drop the running step `name`. False: it was over already."""
        return self._cancel is not None and self._cancel.skip_step(name)

    def skip_shot(self, later: bool = False) -> None:
        """End this run and leave the rest of the batch alone."""
        if self._cancel is not None and not self._cancel.is_cancelled():
            self._later = later
            self._cancel.skip_shot(
                "put off until the end of the batch" if later else SKIPPED_BY_YOU
            )

    def _emit_result(self, result: SubmitResult) -> None:
        if result.skipped and self._later:
            result = replace(result, later=True)
        self.finished.emit(result)

    def _emit_progress(self, fraction: float, label: str) -> None:
        # Signal emit is thread-safe; Qt auto-queues across threads.
        self.progress.emit(float(fraction), str(label))

    def _on_task_finished(self) -> None:
        # Worker is one-shot per submit; clearing the token here means
        # a Cancel click that arrives after the executor naturally
        # finished does nothing (rather than poisoning the next submit).
        self._cancel = None


class _SubmitTask(QRunnable):
    def __init__(
        self,
        *,
        job: Job,
        shot_state_id: int,
        cancel: CancelToken,
        emit_result: Any,
        emit_progress: Any,
        on_finished: Any,
    ) -> None:
        super().__init__()
        self.job = job
        self.shot_state_id = shot_state_id
        self._cancel = cancel
        self._emit = emit_result
        self._emit_progress = emit_progress
        self._on_finished = on_finished

    def run(self) -> None:
        try:
            executor = LocalExecutor()
            executor.submit(
                self.job,
                progress_callback=self._emit_progress,
                cancel=self._cancel,
            )
            # Surface the run's version folder (comp script, passes/,
            # camera/ ...) so the UI can reveal / preview it.
            sidecar_dir = run_dir(self.job.shot)
            summary, human = read_run_report(self.job.shot)
            self._emit(
                SubmitResult(
                    shot_state_id=self.shot_state_id,
                    success=True,
                    sidecar_dir=sidecar_dir,
                    error=None,
                    report_summary=summary,
                    needs_human=human,
                    issues=read_pass_issues(self.job.shot),
                )
            )
        except CancelledError as e:
            # User-initiated abort — surface as a non-success result
            # but flag it so the MainWindow doesn't pop a "Submit
            # failed" error dialog. The executor still wrote a
            # "cancelled" run report for the passes that ran.
            summary, human = read_run_report(self.job.shot)
            self._emit(
                SubmitResult(
                    shot_state_id=self.shot_state_id,
                    success=False,
                    sidecar_dir=None,
                    error=str(e) or "Cancelled",
                    cancelled=True,
                    skipped=self.job.shot.status == "skipped",
                    report_summary=summary,
                    needs_human=human,
                    issues=read_pass_issues(self.job.shot),
                )
            )
        except Exception as e:
            summary, human = read_run_report(self.job.shot)
            self._emit(
                SubmitResult(
                    shot_state_id=self.shot_state_id,
                    success=False,
                    sidecar_dir=None,
                    error=f"{type(e).__name__}: {e}",
                    report_summary=summary,
                    needs_human=human,
                    issues=read_pass_issues(self.job.shot),
                )
            )
        finally:
            # Clear the worker's token reference even if emit_result
            # blew up for some reason — we never want a stale token
            # carried across to the next submit.
            try:
                self._on_finished()
            except Exception:
                pass


def passes_without(configs: list[PassConfig], skip: frozenset[str]) -> list[PassConfig]:
    """`configs` minus the plugins in `skip` and whatever cannot run without
    them (a refiner without its detector)."""
    from live_action_aov.core.registry import get_registry

    kept = [pc for pc in configs if pc.name not in skip]
    if len(kept) == len(configs):
        return kept
    classes = {pc.name: get_registry().get_pass(pc.name) for pc in kept}
    while True:
        here = {a for pc in kept for a in classes[pc.name].provides_artifacts}
        ok = [pc for pc in kept if set(classes[pc.name].requires_artifacts) <= here]
        if len(ok) == len(kept):
            return kept
        kept = ok


def _shot_state_to_core_shot(state: ShotState) -> Shot:
    """Project the GUI's `ShotState` into the pydantic `Shot` the
    executor expects. GUI-only fields (view mode, detected provenance,
    status) are dropped — they're prep-time only."""
    transform = DisplayTransformParams(
        input_colorspace=state.effective_colorspace(),
        # Seed analyze_clip with the user's current exposure rather
        # than re-sampling — the GUI's slider value IS the user's
        # declared intent, and surprising them by overriding it is
        # worse than a slightly-off auto at submit time.
        manual_exposure_ev=float(state.exposure_ev),
        tonemap="agx",
        output_eotf="srgb",
        clamp=True,
    )
    # Every run is a new version folder (next to the plate or under the root).
    shot_root = state.resolve_output_dir()
    if shot_root is None:
        raise ValueError(f"{state.name}: choose an output root (Output tab) before submitting")
    output_dir = next_version_dir(shot_root)
    return Shot(
        name=state.name,
        folder=state.folder,
        sequence_pattern=state.sequence_pattern,
        frame_range=state.effective_frame_range(),
        resolution=state.resolution,
        pixel_aspect=state.pixel_aspect,
        colorspace=state.effective_colorspace(),
        transform=transform,
        apply_display_transform=True,
        passes_enabled=list(state.run_models),
        output_dir=output_dir,
        add_to=shot_root / state.add_to if state.add_to else None,
        proxy_long_edge=state.proxy_long_edge,
        desqueeze=bool(state.desqueeze),
        tracker_proxy=bool(state.tracker_proxy),
        delivery_compression=state.delivery_compression,
        delivery_dtype=state.delivery_dtype,
        delivery_layout=state.delivery_layout,
        naming=state.naming,
        crop=state.crop,
    )


def _parse_concepts(raw: str) -> list[str]:
    """Split the GUI's comma-separated concepts field into a clean list.

    Comma (not whitespace) is the separator so multi-word concepts like
    "red car" survive. Blanks are dropped; "" -> [] (use pass defaults).
    """
    return [c.strip() for c in raw.split(",") if c.strip()]


def _serialize_click_instances(
    instances: list[ClickInstance],
    ref_size: tuple[int, int],
    crop: tuple[int, int, int, int] | None = None,
) -> list[dict[str, Any]]:
    """Project the GUI's ClickInstance objects into plain JSON-friendly dicts
    for the `sam3_matte` pass's `prompt_instances` param:
    {name, seed_frame, points: [[x, y, label], ...], box: [x1, y1, x2, y2] |
    None, ref_size: [w, h]}.

    `ref_size` is the plate resolution the clicks were captured at — the pass
    rescales the coordinates onto whatever frames it actually reads, so proxy
    mode can't shift the clicks. With a `crop` (x, y, w, h) the pass only sees
    that box, so the clicks move into crop coordinates (`ref_size` becomes the
    crop size); points outside the crop are dropped, a box is clipped to it.
    Instances left with neither points nor a box are dropped — there is
    nothing to seed the tracker with.
    """
    out: list[dict[str, Any]] = []
    for inst in instances:
        pts = [[float(x), float(y), int(lbl)] for (x, y, lbl) in inst.points]
        box = [float(v) for v in inst.box] if inst.box is not None else None
        if crop is not None:
            cx, cy, cw, ch = (float(v) for v in crop)
            pts = [
                [x - cx, y - cy, lbl]
                for x, y, lbl in pts
                if cx <= x < cx + cw and cy <= y < cy + ch
            ]
            if box is not None:
                bx0, by0 = max(box[0], cx) - cx, max(box[1], cy) - cy
                bx1, by1 = min(box[2], cx + cw) - cx, min(box[3], cy + ch) - cy
                box = [bx0, by0, bx1, by1] if bx1 > bx0 and by1 > by0 else None
            ref_size = (int(cw), int(ch))
        if not pts and box is None:
            continue
        spec: dict[str, Any] = {
            "name": inst.name,
            "seed_frame": int(inst.seed_frame),
            "points": pts,
            "box": box,
            "ref_size": [int(ref_size[0]), int(ref_size[1])],
        }
        if getattr(inst, "slot", ""):
            spec["slot"] = inst.slot  # this object's matte.rgba slot
        out.append(spec)
    return out


def objects_outside_range(state: ShotState) -> list[tuple[str, int]]:
    """(name, frame) of every Masks-tab object drawn on a frame the run will
    not process. The tracker can only start from a frame it reads: seeded on
    another one, the points sit on the wrong image and the mask is wrong for
    the whole range."""
    if "sam3_matte_on" not in state.run_models:
        return []
    first, last = state.effective_frame_range()
    return [
        (inst.name, int(inst.seed_frame))
        for inst in state.click_instances
        if (inst.points or inst.box is not None) and not first <= int(inst.seed_frame) <= last
    ]


def outside_range_message(state: ShotState) -> str:
    """One sentence for the artist, or "" when every object is inside."""
    bad = objects_outside_range(state)
    if not bad:
        return ""
    first, last = state.effective_frame_range()
    names = ", ".join(f"'{n}' (frame {f})" for n, f in bad)
    return (
        f"'{state.name}': {names} was drawn outside the frames to process ({first}-{last}). "
        "Widen the range in the This shot tab, or draw the object again on a frame inside it "
        "(Masks tab > Go to shows where it was drawn)."
    )


def _sam3_matte_params(state: ShotState) -> dict[str, Any]:
    """Assemble the `sam3_matte` param dict from the GUI: text concepts and/or
    interactive click prompts. Both may be present (named clicks alongside
    concept categories). An empty dict means the pass uses its own defaults."""
    params: dict[str, Any] = {"scenery_slots": False}  # trees and doors take no matte slot
    if (state.small_objects or "auto") != "auto":  # "auto" is the pass default
        params["small_objects"] = state.small_objects
    if state.crowd_mode:
        # Crowd mode = SAM 3.1 on the zoomed tiles too; it needs small
        # objects on, so "Off" becomes "Auto" for this shot.
        params["sam31_tiles"] = "on"
        if (state.small_objects or "auto") == "off":
            params["small_objects"] = "auto"
    if (state.detector or "auto") != "auto":
        params["detector"] = state.detector
    concepts = _parse_concepts(state.sam3_concepts)
    if concepts:
        params["concepts"] = concepts
    outside = outside_range_message(state)
    if outside:
        raise ValueError(outside)  # the window checks first; this is the backstop
    clicks = _serialize_click_instances(state.click_instances, state.resolution, state.crop)
    if clicks:
        params["prompt_instances"] = clicks
        if not concepts:
            # Clicks present + empty concepts field -> clicks ONLY. The
            # pass's built-in default concepts would silently duplicate a
            # clicked object under another label (click 'ARM' + default
            # 'person'), and the two tracks then fight in the exclusion
            # step. Typed concepts still combine with clicks as before.
            params["concepts"] = []
    return params


def _build_pass_configs(state: ShotState) -> list[PassConfig]:
    """Resolve the ShotState's enabled model keys into concrete
    PassConfig list for the Job.

    The GUI speaks in catalog keys (one key per user-visible
    checkbox); the executor speaks in plugin names. `expand_models`
    bridges the two — trivially for single-plugin models, via a
    preset pair for matte combos (sam3 + refiner).

    SAM 3 `concepts` (text) and `prompt_instances` (interactive clicks) are
    injected onto the `sam3_matte` pass when set; empty falls back to defaults.
    """
    plugin_names = expand_models(state.run_models)
    if state.add_to:
        return [PassConfig(name=n) for n in plugin_names]
    # New single Matte switch: the catalog expands it to the detector only;
    # append the run's DEFAULT engine here so the refiner branch below
    # configures it exactly like a legacy combo would have.
    if "sam3_matte_on" in state.enabled_models:
        eng = _DEFAULT_ENGINE_PLUGIN.get(state.default_engine, "birefnet_refiner")
        if eng not in plugin_names:
            plugin_names.append(eng)
    sam3_params = _sam3_matte_params(state)
    # Multi-engine mode: when MORE THAN ONE matte refiner is selected
    # (Matte is multi-select), each engine's layers are auto-namespaced
    # (matte_<engine>.* / mask_<engine>.<name>) so they can't overwrite
    # each other. A single engine keeps the canonical names.
    n_refiners = sum(1 for n in plugin_names if n in _COMPARE_SUFFIX)
    multi_engine = n_refiners > 1 or "sam3_all_refiners" in state.enabled_models
    # Per-OBJECT engine routing: click objects may pin their own engine
    # (ClickInstance.refiner). Those labels are refined by dedicated
    # engine passes (only_labels) and SKIPPED by the run's main engines,
    # so each object is refined exactly once, by exactly one engine.
    assigned: dict[str, list[str]] = {}
    for ci in state.click_instances:
        eng_plugin = _OBJECT_ENGINES.get(getattr(ci, "refiner", "") or "")
        if eng_plugin and ci.name:
            assigned.setdefault(eng_plugin, []).append(ci.name)
    out: list[PassConfig] = []
    for n in plugin_names:
        if n == "sam3_matte" and sam3_params:
            out.append(PassConfig(name=n, params=sam3_params))
        elif n in _REFINER_PLUGINS:
            # Per-shot refiner options: all-masks soft mode + weight choice.
            rp: dict[str, object] = {}
            if state.refine_all_masks:
                rp["refine_all_masks"] = True
            if state.refiner_outline and n == "birefnet_refiner":
                rp["outline"] = "refiner"
            # Weight choice only applies to the BiRefNet-family pass — RVM /
            # MatAnyone have their own model_id defaults that must not be
            # overwritten with a BiRefNet HF id.
            if state.refiner_model and n == "birefnet_refiner":
                rp["model_id"] = state.refiner_model
            # Compare mode: several refiners run side by side — each writes
            # its own layer so they don't overwrite each other in the EXR.
            if multi_engine:
                rp["channel_suffix"] = _COMPARE_SUFFIX.get(n, "")
            skip = [lab for eng, labs in assigned.items() if eng != n for lab in labs]
            if skip:
                rp["skip_labels"] = skip
            if n == "ltx_alpha_refiner":
                from live_action_aov.gui.comfy_dialog import comfy_url

                rp["comfy_url"] = comfy_url()
                whole = state.default_engine == "ltx_whole" and not multi_engine
                rp["mode"] = "whole_frame" if whole else "per_object"
                # Objects the user gave "LTX Alpha crop": their own crop run.
                if whole and assigned.get(n):
                    rp["crop_labels"] = list(assigned[n])
            out.append(PassConfig(name=n, params=rp) if rp else PassConfig(name=n))
        elif n in ("camera_pycolmap", "splat_gsplat"):
            # Trees and buildings get a mask, but stay in the 3D background.
            sp: dict[str, object] = {"keep_labels": "auto"}
            if n == "camera_pycolmap":
                sp["small_start_angle_deg"] = 4.0  # a second try, when no start is found
                if not state.camera_pnp_fallback:
                    sp["pnp_fallback"] = False
            out.append(PassConfig(name=n, params=sp))
        elif n == "moge3":
            out.append(PassConfig(name=n, params=_moge3_params(state.enabled_models)))
        elif extra := entry_params(state.enabled_models, n):
            out.append(PassConfig(name=n, params=extra))
        elif n in ("flow", "flow_megaflow") and state.tracker_proxy:
            # Trackers want the flow's forward-backward error with the proxy.
            out.append(PassConfig(name=n, params={"fb_residual": True}))
        else:
            out.append(PassConfig(name=n))
    # Dedicated passes for per-object engine assignments not already
    # covered by the run's main engines. They emit ONLY those objects'
    # soft mask.<name> channels (no hero packing, labels are disjoint).
    for eng_plugin, labels in assigned.items():
        if eng_plugin in plugin_names:
            continue  # the main pass keeps those labels (not skipped there)
        params: dict[str, object] = {
            "only_labels": labels,
            "refine_all_masks": True,
            "pack_heroes": False,
        }
        if eng_plugin == "ltx_alpha_refiner":
            from live_action_aov.gui.comfy_dialog import comfy_url

            params["comfy_url"] = comfy_url()
            params["mode"] = "per_object"
        out.append(PassConfig(name=eng_plugin, params=params))
    if state.steady_normals:
        steady = {p for key, p in STEADY_NORMALS.items() if key in state.enabled_models}
        for pc in out:
            if pc.name in steady:
                pc.params = {**pc.params, **_STEADY_NORMALS_PARAMS}
    return out


#: "Steady normals": only N, so a depth from the same pass is left alone.
_STEADY_NORMALS_PARAMS: dict[str, Any] = {
    "stabilise": "blend",
    "stabilise_window": 5,
    "stabilise_soft_edges": True,
    "stabilise_channels": [CH_N_X, CH_N_Y, CH_N_Z],
}


def _moge3_params(enabled: list[str]) -> dict[str, object]:
    """MoGe-3 fills only the slots it was picked for (Depth and/or Normals),
    so it never overwrites another backend's Z or N."""
    return {
        "emit_depth": "moge3_depth" in enabled,
        "emit_normals": "moge3_normals" in enabled,
    }


#: ShotState.default_engine -> refiner plugin (the run's main engine).
_DEFAULT_ENGINE_PLUGIN = {
    "birefnet": "birefnet_refiner",
    "vitmatte": "vitmatte_refiner",
    "chromakey": "chroma_key",
    "rvm": "rvm_refiner",
    "ltx_whole": "ltx_alpha_refiner",
}

#: ClickInstance.refiner value -> refiner plugin name (per-object engines).
_OBJECT_ENGINES = {
    "ltx": "ltx_alpha_refiner",
    "vitmatte": "vitmatte_refiner",
    "birefnet": "birefnet_refiner",
    "chromakey": "chroma_key",
    "rvm": "rvm_refiner",
}


#: Soft-matte refiner plugins that accept the `refine_all_masks` param.
_REFINER_PLUGINS = frozenset(
    {
        "rvm_refiner",
        "birefnet_refiner",
        "vitmatte_refiner",
        "chroma_key",
        "matanyone2",
        "ltx_alpha_refiner",
    }
)

#: Layer suffix per refiner in compare mode (sam3_all_refiners) — each
#: engine's output lands in matte_<engine>.* / mask_<engine>.<name>.
_COMPARE_SUFFIX = {
    "rvm_refiner": "_rvm",
    "birefnet_refiner": "_birefnet",
    "vitmatte_refiner": "_vitmatte",
    "chroma_key": "_key",
    "matanyone2": "_matanyone",
    "ltx_alpha_refiner": "_ltx",
}


__all__ = ["PassIssue", "SubmitResult", "SubmitWorker"]
