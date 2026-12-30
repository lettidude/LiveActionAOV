# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""SAM 3 concept detector + video tracker (spec §13.1 Phase 3).

Backend: `facebookresearch/sam3` on HuggingFace. Takes a list of concept
prompts (e.g. `["person", "vehicle", ...]`), detects every instance
matching any concept on a seed frame, then tracks each instance across
the clip with SAM 3's own memory bank.

License: `SAM-License-1.0` (Meta's custom license). Commercial use is
permitted with a prohibition on military / ITAR applications — we ship
with `commercial_use=True` and surface the carve-out in `notes`. The
CLI license gate does not block this pass; users who ship for defense
must consult the upstream license themselves.

Outputs (spec §5.1, channels.py):
- Dynamic `mask.<concept>` channels — **union of all instances** of that
  concept per frame. The ExrSidecarWriter appends them after the canonical
  channel order.

Artifacts:
- `sam3_hard_masks`: `dict[int, {"label": str, "stack": (T, H, W) uint8}]`
  keyed by `track_id`. Raw per-instance hard masks (0/1) across the clip;
  uint8, not float32 — mattes are binary, and holding every instance's
  whole-clip stack at once made float32 the dominant host-RAM cost.
  Consumers cast to float32 one instance at a time. This
  is the same structure CorridorKey (v2c) will consume, so we ship it in
  the shape the spec §21.8 locks in — don't simplify later.
- `sam3_instances`: a list of `HeroSlot` objects from `rank.py`, sorted
  by slot (r, g, b, a). The refiner consumes this to drive per-slot
  refinement.
- `matte_concepts`: the list of concept names actually detected on this
  clip (so the executor can stamp the list into sidecar metadata).

Temporal mode: VIDEO_CLIP — SAM 3 carries state across frames internally.
Per-clip slot lock (brainstorm decision #3): slots never change mid-clip.

Test plumbing mirrors DepthCrafter: `_load_model` + `_detect_seed` +
`_track_instance` are subclass-override hooks so CI can inject deterministic
rectangles without downloading 2 GB of weights.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from live_action_aov.core import cancel
from live_action_aov.core.device import cuda_index, forced_device, pick_device
from live_action_aov.core.downloads import LOGIN, DownloadError
from live_action_aov.core.pass_base import (
    DeviceSupport,
    License,
    MacSupport,
    PassType,
    TemporalMode,
    UtilityPass,
)
from live_action_aov.core.runtime_env import load_local_first
from live_action_aov.io.channels import CH_Z_RAW, mask_channel
from live_action_aov.passes.matte.boxmask import (
    BoxMask,
    LazyStack,
    MaskDict,
    boxes_touch,
    inter_area,
    paint_max,
    union_box,
)
from live_action_aov.passes.matte.rank import (
    SLOT_ORDER,
    HeroOverride,
    Instance,
    RankWeights,
    is_only_scenery,
    is_scenery_label,
    mean_coverage,
    rank_and_assign,
)

_log = logging.getLogger(__name__)

# Shown in the log when crowd mode (`sam31_tiles` "on") runs; the GUI and the
# CLI say the same before the run starts.
CROWD_MODE_WARNING = (
    "Crowd mode is on (SAM 3.1 tiles): for a dense crowd of small people that needs one ID "
    "per person. Expect a much longer matte run (many times the normal time) and a full "
    "big GPU (32 GB class); leave it off on shots without a crowd."
)


def _crowd_summary(info: dict[str, Any], n_tiles: int, absorbed: int, swap: Any) -> dict[str, Any]:
    """Crowd mode's run-report entry: tiles, sessions, sessions that hit the
    per-session object cap, sessions skipped or empty, time and GPU peak,
    plus the absorb and swap-guard counts; `line` = one readable line."""
    ss = list(info.get("sessions", []))
    capped = [s for s in ss if s.get("cap_hit")]
    skipped = [s for s in ss if "skipped" in s]
    empty = [s for s in ss if s.get("empty")]
    split = sum(1 for s in ss if s.get("split"))
    times = [float(s["seconds"]) for s in ss if s.get("seconds") is not None]
    out: dict[str, Any] = {
        "tiles": n_tiles,
        "sessions": len(ss),
        "sessions_cap_hit": len(capped),
        "sessions_skipped": len(skipped),
        "sessions_empty": len(empty),
        "sessions_split": split,
        "worker_seconds": round(float(info.get("seconds") or 0.0), 1),
        "session_seconds_max": round(max(times), 1) if times else None,
        "peak_vram_gb": info.get("peak_vram_gb"),
        "tile_tracks_absorbed": absorbed,
    }
    if swap is not None:
        out["swap_guard"] = {
            "flagged": swap.events,
            "stretches_dropped": swap.dropped_stretches,
            "splits": swap.splits,
            "joined_back": swap.rejoined,
        }
    caps = sorted({int(s.get("cap") or 0) for s in capped})
    out["line"] = (
        f"{n_tiles} tiles, {len(ss)} sessions"
        + (f" ({split} on smaller tiles)" if split else "")
        + f", {len(capped)} hit the per-session object cap"
        + (f" ({', '.join(str(c) for c in caps)})" if caps else "")
        + f", {len(skipped) + len(empty)} skipped or empty (no points)"
        + f", {absorbed} tile pieces absorbed"
        + (f", swap guard {swap.events} flagged" if swap is not None else "")
        + f"; SAM 3.1 {out['worker_seconds']:.0f} s, peak {out['peak_vram_gb']} GB."
    )
    return out


def _available_ram_bytes() -> int | None:
    """Free host RAM in bytes, or ``None`` if it can't be measured.

    Uses ``psutil`` when present (a transitive dep already in the env). The
    pre-flight check degrades to estimate-only logging if it's missing, so
    this is never a hard dependency.
    """
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def _total_vram_gb(index: int = 0) -> float | None:
    """A CUDA card's memory in GB (the first one unless `index` says
    otherwise), or None when it can't be read."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return float(torch.cuda.get_device_properties(index).total_memory) / 2**30
    except Exception:
        return None


def _free_vram_gb(index: int = 0) -> tuple[float, float] | None:
    """(free, total) GB of a CUDA card as the driver sees it, all processes
    included, or None when it can't be read. Asks nvidia-smi (no CUDA
    context of our own); torch when that is missing."""
    from live_action_aov.core.vram import card_memory, torch_memory

    got = card_memory(index) or torch_memory(index)
    return None if got is None else (got[0] / 2**30, got[1] / 2**30)


def _mask_ram_message(n_inst: int, n_frames: int, h: int, w: int, peak_bytes: int) -> str:
    """Actionable OOM guidance — what's needed, and the levers to fit it."""
    need_gib = peak_bytes / 2**30
    avail = _available_ram_bytes()
    avail_str = f"{avail / 2**30:.1f} GiB free" if avail is not None else "free RAM unknown"
    return (
        f"SAM3 matte needs ~{need_gib:.1f} GiB of host RAM to hold {n_inst} "
        f"instance(s) of {w}x{h} masks over {n_frames} frames ({avail_str}). "
        "Reduce the number of detected instances (tighten the concepts list / "
        "raise min_area_fraction / set max_heroes), run the matte at a lower "
        "proxy resolution, or process the shot in a shorter frame range."
    )


def _warn_unmatched_concepts(concepts: list[str], found_labels: set[str]) -> None:
    """Loud warning for every USER-typed concept that seeded no track.

    SAM 3 only finds what it's prompted for, so a typo ('peron') or an
    off-frame subject silently produces no mask.<name> channel at all —
    the delivery just misses a matte with zero errors. Field case
    2026-08-12: 'peron, rifle, car, greenscreen' shipped without the
    person matte."""
    for concept in concepts:
        if concept not in found_labels:
            _log.warning(
                "SAM3 matte: concept '%s' matched 0 objects on the seed frame - "
                "no track and no mask.%s channel will be produced. Check the "
                "spelling in 'SAM 3 detects', or the subject may not be visible "
                "on the seed frame.",
                concept,
                concept,
            )


def _wrap_if_gated_repo(repo: str, exc: BaseException) -> DownloadError | None:
    """Translate a Hugging Face gated-repo / 401 error into actionable guidance.

    Returns a ``DownloadError`` with setup steps if ``exc`` is recognisable
    as an HF gated-repo failure, or ``None`` if it's some other exception
    (network blip, bad model_id, torch issue) that should propagate unchanged.

    Why both a typed check and a string match: ``transformers.from_pretrained``
    catches ``huggingface_hub.errors.GatedRepoError`` and re-raises it as
    ``OSError``, so the typed isinstance check rarely fires through the
    transformers path. The substring fallback is what handles real-world
    cases. The typed check still helps for direct ``huggingface_hub`` calls.
    """
    is_gated = getattr(exc, "kind", "") in ("login", "access")  # core.downloads.DownloadError
    try:
        from huggingface_hub.errors import GatedRepoError

        if isinstance(exc, GatedRepoError):
            is_gated = True
    except ImportError:
        pass
    if not is_gated:
        msg = str(exc).lower()
        if (
            "gated repo" in msg
            or "401 client error" in msg
            or ("access" in msg and "restricted" in msg)
        ):
            is_gated = True
    if not is_gated:
        return None
    return DownloadError(
        str(getattr(exc, "kind", "") or LOGIN),
        f"{repo} needs a Hugging Face login: accept its terms, log in once, then run again.\n\n"
        f"  1. Accept the terms at https://huggingface.co/{repo}\n"
        "  2. Create a token at https://huggingface.co/settings/tokens "
        "(type 'Read').\n"
        "  3. Double-click login.bat in the LiveActionAOV folder and paste the token\n"
        "     (Linux: `uv run liveaov login` in a terminal in that folder).\n\n"
        "Being logged in in the browser is not enough: this program needs its own login.\n\n"
        "Full instructions: docs/install.md → "
        "'Hugging Face authentication for gated models'.",
    )


def _area_fraction(m: Any) -> float:
    """Share of the frame a 0/1 mask (BoxMask or dense) covers."""
    crop = getattr(m, "crop", None)
    shape = getattr(m, "shape", None) or (1, 1)
    n = np.count_nonzero(crop) if crop is not None else np.count_nonzero(np.asarray(m))
    return round(float(n) / float(max(1, int(shape[0]) * int(shape[1]))), 6)


@dataclass
class _DetectedInstance:
    """Internal scratch structure — one detected + tracked instance.

    Kept separate from `rank.Instance` because this one carries the full
    per-frame mask stack (heavy), while `rank.Instance` only carries the
    reduced scalars (light, serializable).
    """

    track_id: int
    label: str
    # frame_idx -> (H, W) 0/1 mask, stored as its bounding-box crop
    # (BoxMask): a crowd of tiny people at 4K would otherwise hold ~8 MB per
    # person per frame. Plain arrays assigned in are compressed.
    masks: dict[int, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.masks, MaskDict):
            self.masks = MaskDict(self.masks)


class SAM3MattePass(UtilityPass):
    name = "sam3_matte"
    version = "0.1.0"
    license = License(
        spdx="SAM-License-1.0",
        commercial_use=True,
        commercial_tool_resale=True,
        notes=(
            "SAM 3 uses Meta's custom license. Commercial use is permitted "
            "but military / ITAR applications are prohibited. Consult the "
            "upstream LICENSE before any defense-adjacent deployment."
        ),
    )
    # No "mps": on a Mac SAM 3 stays on the CPU for now (NVIDIA, else CPU).
    device_support = DeviceSupport(
        devices=("cuda", "cpu"),
        mac=MacSupport.CPU_ONLY,
        mac_notes="SAM 3 runs on the CPU on a Mac for now (slower): the Apple GPU is off for it. The SAM 3.1 detector runs in its own CUDA environment: not on Mac.",
    )
    pass_type = PassType.SEMANTIC
    temporal_mode = TemporalMode.VIDEO_CLIP
    input_colorspace = "srgb_display"

    # Channels are dynamic (one `mask.<concept>` per detected concept). We
    # declare none statically — the writer accepts unknown channels as long
    # as they follow the `mask.*` / `matte.*` naming convention.
    produces_channels: list[Any] = []
    provides_artifacts = ["sam3_hard_masks", "sam3_instances", "matte_concepts"]

    DEFAULT_PARAMS: dict[str, Any] = {
        "model_id": "facebook/sam3",
        "concepts": ["person", "vehicle", "tree", "building", "sky", "water", "animal"],
        "confidence_threshold": 0.4,
        "min_area_fraction": 0.005,  # drop instances smaller than 0.5% of plate
        # Small subjects (a crowd on a beach). SAM 3 sees ~1008 px, so a 4K
        # plate reaches it 4x smaller and people under ~100 px vanish. "auto"
        # ALSO runs the detector on 2x2 overlapping tiles of plates 1800 px
        # and up, "max" on 3x3 (each tile reaches the model zoomed in); "off"
        # = full frame only. Tiles on, the size floor is `min_object_px` (box
        # height in plate px) instead of `min_area_fraction`, which dropped
        # anyone shorter than ~1/5 of the frame: large crowds of small people
        # are mostly missed at full frame; tiling recovers most of them.
        "small_objects": "auto",
        "tile_overlap": 0.2,
        "min_object_px": 10,
        # Re-detection budget when tiles are on (a crowd keeps arriving).
        "small_redetect_tracks": 64,
        # Objects post-processed together in a joint tracker session (bounds
        # GPU memory with crowds).
        "tracker_chunk": 24,
        # At most this many objects per tracker session: the tracker attends
        # over every object of a session at once, so VRAM grows with the
        # count (126 people, 100 frames at a 1K proxy: 17.4 GB in one
        # session). Bigger groups are split by position (neighbours stay
        # together and still compete for pixels).
        "tracker_max_objects": 32,
        # Sessions with more objects than this keep the tracker's memory bank
        # in host RAM (same speed; 126 people at a 1K proxy: 13 GB VRAM peak
        # instead of 30).
        "tracker_state_cpu_above": 8,
        # Detection masks are upsampled at most to this long edge, then
        # scaled per box (VRAM: a 4K frame's candidates at once took ~9 GB).
        "detect_post_px": 2048,
        "sample_frame": "middle",  # "first" | "middle" | "last" | int
        # Re-run the detector every N frames and start a track for anything
        # not already covered (objects entering after the seed frame, or lost
        # by the tracker). None/0 = seed-and-track only (pre-0.9 behaviour).
        "redetect_stride": 12,
        "redetect_new_coverage": 0.5,  # det. less covered than this = new object
        "max_redetect_tracks": 8,
        # A new detection overlapping a same-label track by at least this
        # much is a lost PART of it (re-attached), not a new object.
        "redetect_merge_coverage": 0.1,
        # ...but only a PIECE: at most this fraction of the track's own area.
        # A whole new person standing next to another (a crowd) is not a
        # lost arm of them (beach plate: dozens of people merged in pairs).
        "redetect_merge_max_ratio": 0.6,
        # Track all objects that share a seed frame in ONE tracker session
        # (video encoded once, not once per object) and give each pixel to
        # ONE object: the per-object sessions let masks overlap freely
        # (person vs greenscreen at the hair, car vs a person in its window),
        # which is where the refiners' edges broke.
        "joint_tracking": True,
        "exclusive_masks": True,
        # Inside a joint session, user clicks out-rank detector objects on
        # contested pixels (added to the click objects' mask logits).
        "click_priority_bias": 4.0,
        # Two tracks this similar (clip IoU) are the same object tracked
        # twice (e.g. a click on a person the detector also found): keep one.
        "duplicate_iou": 0.85,
        # SAM leaves a thin unowned line (~3-8 px at 2K) where two objects
        # touch: neither logit is positive on the contact pixels. Pixels in a
        # gap this narrow, between two DIFFERENT objects, go to the nearest
        # one (closes gaps up to this wide). "auto" = 0.4% of the long edge
        # (4 px at 1024, 8 px at 2K); 0 = off.
        "seam_close_px": "auto",
        # Front-to-back order (who owns a contested pixel, who is held out in
        # the layering post): "depth" = Depth Anything V2 Small (Apache-2.0)
        # on a few frames, nearer first; objects at about the same depth (a
        # rifle in the hands) fall back to "area" = the smaller object in
        # front. Area alone put thin background shelves IN FRONT of the
        # person behind whom they stand (field report 2026-10-28).
        "layer_order": "depth",
        "depth_order_frames": 5,
        # Parts of an object ("hair", "jacket" inside "person"): a track with a
        # part-like label (`part_labels`) whose mask lies at least this much
        # inside a bigger object of another label is that object's PART. The
        # whole keeps its full mask (mask.person = the full body), parts share
        # its pixels only among themselves, and each part stays inside the
        # whole. 0 = off (everything exclusive).
        "part_containment": 0.7,
        # "auto" = clothing / body / vehicle-part words (see _PART_WORDS), or
        # a list of labels. A person inside a car is NOT a part of the car.
        "part_labels": "auto",
        # SCENERY labels (sky, building, tree, water, …): tracked and given
        # their `mask.<label>` + Cryptomatte id like any object, but never a
        # hero slot while a subject (person, animal, vehicle, a click) is
        # still unslotted, and the LTX refiner keeps SAM's edge for them (no
        # hair / motion blur to recover) and never grows a subject's crop to
        # take them in. "auto" = the scenery words in rank.SCENERY_WORDS, or
        # a list of labels. A user click is never scenery.
        "scenery_labels": "auto",
        # False = scenery gets no hero slot as long as the shot has a subject;
        # True = it takes the slots the subjects leave free.
        "scenery_slots": True,
        # Ranking weights (RankWeights schema).
        "ranking": {
            "area": 0.4,
            "centrality": 0.2,
            "motion": 0.2,
            "duration": 0.2,
            "user_priority": 0.0,
        },
        "max_heroes": 4,
        # How the `matte.rgba` hero slots are filled: "score" = the ranking
        # weights above; "coverage" = mean coverage of the frame over the
        # shot, biggest first (`matte.r` = the biggest subject). The slots
        # are locked for the whole shot either way.
        "hero_order": "score",
        # User overrides, each claims its slot before the order above:
        # {"track_id": 17, "slot": "r"}, {"name": "person_3", "slot": "g"}
        # (the object's Cryptomatte name, as in the run report), or
        # {"box": [x1, y1, x2, y2], "frame": 1040, "slot": "b",
        # "ref_size": [w, h]}: the object covering most of that box on that
        # frame (plate numbering; default the sample frame).
        "heroes": [],
        # Crowds: more objects than `crowd_warn_above` logs a warning (it
        # slows the matte refiners and SAM down a lot); `crowd_cap` > 0
        # keeps only the N biggest detected objects (mean coverage; user
        # clicks are always kept), 0 = keep all.
        "crowd_warn_above": 20,
        "crowd_cap": 0,
        # The seed frame shows none of the concepts (a range cut where
        # nobody is in shot yet): look again on other frames (first, last,
        # quarter points) before giving an empty result. Off = the empty
        # result, as before.
        "reseed_empty": True,
        # Interactive click-to-mask prompts (GUI viewport, v0.3). Each entry:
        # {"name": str, "seed_frame": int (plate numbering), "points":
        # [[x, y, label], ...] (label 1=fg, 0=bg), "box": [x1, y1, x2, y2] |
        # None, "slot": "r" | "g" | "b" | "a" (optional: this object's
        # `matte.rgba` slot, instead of the ranking), "ref_size": [w, h]
        # (resolution the clicks were captured at —
        # we rescale to the frames the pass actually sees, so proxy mode
        # doesn't shift the clicks)}. ADDITIVE to text concepts: empty list =
        # concept detection only.
        "prompt_instances": [],
        # Detector + tracker for the text concepts. "sam3" = SAM 3 through
        # transformers (above). "sam3.1" = Meta's SAM 3.1 Object Multiplex
        # (facebook/sam3.1, gated), run in its own Python 3.12 environment
        # (`sam31_bridge`): every instance of a concept tracked jointly, which
        # keeps identities apart where SAM 3 can swap two similar
        # objects. Clicks still use SAM 3's tracker; re-detection is skipped
        # (SAM 3.1 propagates from the seed frame both ways).
        # "auto" = SAM 3.1 when its environment is installed and the card has
        # `sam31_min_vram_gb`, else SAM 3; if SAM 3.1 then fails (out of
        # memory on a long clip), the shot is redone with SAM 3 and the log
        # says so. Asking for "sam3.1" by name never falls back.
        "detector": "auto",
        "sam31_min_vram_gb": 24.0,
        # `sam31_no_spill`: hold SAM 3.1 to the GPU memory free when it starts.
        # A shot that does not fit then stops at once and is redone with SAM 3,
        # instead of the driver spilling it into system RAM (Windows) and the
        # run crawling. "auto" = on when `detector` is "auto" (there is a SAM 3
        # to fall back to), off when SAM 3.1 is asked for by name. false = as before.
        "sam31_no_spill": "auto",
        # The free memory `sam31_no_spill` goes by. false = torch's figure, with
        # a warning in the log when other programs hold a good part of the card.
        # true = what the driver says is free, other programs taken off: a shot
        # goes to SAM 3 sooner, also when they are idle and could make room.
        "sam31_strict_memory": False,
        "sam31_python": "",  # its python.exe; "" = $LAOV_SAM31_PYTHON
        "sam31_checkpoint": "",  # "" = sam3.1_multiplex.pt from the HF cache
        "sam31_timeout_s": 3600,
        # SAM 3.1 false hits (shelf items, posters): an object must cover this
        # much of the frame on its biggest frame, on at least that many frames.
        "sam31_min_peak_coverage": 0.005,
        "sam31_min_frames": 3,
        # SAM 3.1 with `small_objects` on ("off" = the run above, unchanged).
        # Objects per session: `sam31_max_objects` (the model's own default
        # is lower than a crowd). One session per seed frame in
        # `sam31_seed_frames` ("auto" = "multi" with `small_objects` "max",
        # else "single"; "multi" = `sample_frame` first, then the first and
        # last frame and every `sam31_seed_every` frames; "single" =
        # `sample_frame` only). A session other than the first one that
        # SAM 3.1 fails on is logged and skipped.
        # `sam31_tiles`: "on" = CROWD MODE: the plate's tiles each tracked
        # as their own zoomed clip too, "off" (default). Opt-in per shot, for
        # a dense crowd of small people that needs one ID per person: many
        # sessions, so a much longer run and a big card. Needs
        # `small_objects` "auto" or "max" (2x2 / 3x3 tiles). Crowd mode only
        # (each 0 / "off" = tiles as before these options):
        # `sam31_tile_absorb`: a tile track that lies at least this much
        # inside a whole-frame track of the same label (on
        # `sam31_tile_absorb_frames` of its frames) and is a piece of it
        # (reaches a tile edge inside the frame on `sam31_tile_absorb_cut` of
        # its frames, or is `sam31_tile_absorb_size` of its size) is absorbed
        # into it: big people are not cut into one ID per tile.
        # `sam31_tile_max_objects`: object cap of the tile sessions (0 =
        # `sam31_max_objects`). `sam31_tile_split` "dense": a tile whose
        # session hit its cap is tracked again as 2x2 smaller tiles.
        # `sam31_tile_work_size`: long side (px) every tile clip is shrunk
        # to (0 = the `sam31_work_size` rule): the model reads ~1008 px, a
        # bigger tile mostly costs GPU memory. `sam31_free_between`: give the
        # GPU cache back between sessions.
        # `sam31_swap_guard` ("auto" = on in crowd mode, "on", "off"): an ID
        # whose mask moves further than `sam31_swap_jump` x half its size
        # (the bigger of the two readings; a half-hidden person never) AND
        # changes size more than `sam31_swap_area` times between frames has
        # jumped onto a neighbour: a stretch that comes back within
        # `sam31_swap_stretch` frames is dropped, else the ID is split there
        # (split pieces that continue each other are joined back).
        # `sam31_work_size`: long side (px) a clip SAM 3.1 sees is shrunk to
        # when its long side is over `sam31_work_size_above` (big plates
        # only: its memory grows with objects x frames x clip size, and a
        # full-res big plate with a high object cap can outgrow the card;
        # smaller input runs as is). 0 = never shrink. Floor: present
        # on `sam31_min_frames` frames, `min_object_px` tall and
        # `sam31_small_min_peak_coverage` of the frame.
        # `sam31_merge`: how the sessions' tracks become one per object.
        # "tracks" (`sam31_merge` module): the same object linked across
        # sessions (`sam31_link_iou`; tracks that coexist under
        # `sam31_conflict_iou` stay two), a track lost and found again in
        # place stitched (`sam31_stitch_iou`, up to `sam31_stitch_gap`
        # frames), sudden whole-frame readings dropped (`sam31_glitch_*`),
        # and duplicates merged. "duplicates": duplicates only. Duplicates:
        # the smaller lies `sam31_merge_containment` inside the other on
        # `sam31_merge_frames` of their shared frames and is at least
        # `sam31_merge_size_ratio` of its size (a hand inside its body, a
        # person inside a group mask: not merged). "auto" = "tracks" when
        # there is more than one session, else "duplicates".
        "sam31_max_objects": 64,
        # Frames SAM 3.1 turns into masks at once: smaller needs less memory,
        # same masks. 0 = the model's own.
        "sam31_post_batch": 2,
        "sam31_seed_frames": "auto",
        # Several seed frames ("multi") are for close-ups with small parts
        # such as ears that one seed frame misses; slower (one session per
        # seed frame). Which concepts get them: "all" (recommended), or a list
        # (e.g. ["ears"]; not recommended: a part seeded alone
        # loses the other concepts around it and comes out weaker); the other
        # concepts keep the primary seed only (faster).
        "sam31_seed_concepts": "all",
        "sam31_seed_every": 40,
        "sam31_tiles": "off",
        # Crowd mode: scenery concepts (`scenery_labels`: sky, water, building,
        # tree ...) are tracked on the whole frame only, never on the zoomed
        # tiles, where a tile's piece of sky can come back as its own
        # rectangular object. True = every concept on the tiles too (as before).
        "sam31_tile_scenery": False,
        "sam31_tile_absorb": 0.7,  # 0 = off
        "sam31_tile_absorb_frames": 0.5,
        "sam31_tile_absorb_cut": 0.25,
        "sam31_tile_absorb_size": 0.5,
        "sam31_tile_max_objects": 128,
        "sam31_tile_split": "off",
        "sam31_tile_work_size": 1008,
        "sam31_free_between": True,
        "sam31_swap_guard": "auto",
        "sam31_swap_jump": 1.0,
        "sam31_swap_area": 3.0,
        "sam31_swap_stretch": 8,
        "sam31_work_size": 1024,
        "sam31_work_size_above": 1920,
        "sam31_small_min_peak_coverage": 0.0003,
        "sam31_merge": "auto",
        "sam31_merge_containment": 0.6,
        "sam31_merge_frames": 0.6,
        "sam31_merge_size_ratio": 0.5,
        "sam31_link_iou": 0.5,
        "sam31_conflict_iou": 0.3,
        "sam31_stitch_iou": 0.3,
        "sam31_stitch_gap": 8,  # 0 = no stitch
        "sam31_glitch_factor": 6.0,  # 0 = no glitch filter
        "sam31_glitch_min_jump": 0.05,
        "sam31_glitch_window": 0,  # frames either side; 0 = whole-track median
        # Over-merge guard of "tracks": a merge is refused when, on at least
        # `sam31_split_frames` shared frames and `sam31_split_share` of them,
        # the two tracks together fall into separate blobs and one of them
        # (at least `sam31_split_guard` of their area) belongs to one track
        # only: one ID would hold two people most of the time they meet.
        # Defaults are cautious: a split now and then is a stray frame.
        "sam31_split_guard": 0.25,  # 0 = off
        "sam31_split_frames": 3,
        "sam31_split_share": 0.5,
        # Concept mix-up guard of "tracks" (several seed frames): a secondary
        # seed's track that covers (at least this IoU) a region the primary
        # seed gave to another concept loses that frame, so an extra seed
        # cannot read a face as "ears" and take its pixels. 0 = off.
        # "auto" = 0.5 when SAM 3.1 looks on several seed frames, else off
        # (one seed frame: nothing to guard, output unchanged).
        "sam31_concept_guard": "auto",
        # Several SAM 3.1 sessions (`small_objects` "max") need the card to
        # themselves: with less than `sam31_max_free_vram_gb` free on the
        # GPU (another job on it, or a smaller card) SAM 3.1 spills into
        # system RAM and runs many times slower. "warn" logs it, "refuse"
        # stops SAM 3.1 for the shot (`detector` "auto" then uses SAM 3),
        # "off" skips the check.
        "sam31_max_vram_check": "warn",
        "sam31_max_free_vram_gb": 28.0,
    }

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params)
        # Whether the concepts list was TYPED by the user (GUI field / YAML)
        # rather than our built-in defaults — user concepts that match
        # nothing get a loud warning (typos: 'peron'); silent defaults
        # matching nothing is normal and stays quiet.
        self._user_concepts = bool((params or {}).get("concepts"))
        for k, v in self.DEFAULT_PARAMS.items():
            self.params.setdefault(k, v)
        self._model: Any = None
        self._device: Any = None
        self._dtype: Any = None
        # Populated by `run_shot`; consumed by `emit_artifacts`.
        self._instances: list[_DetectedInstance] = []
        # Click objects the user pinned to a matte.rgba slot: track id -> slot.
        self._click_slots: dict[int, str] = {}
        # Which detector the last run used and why (log + run report).
        self.detector_used = ""
        self.detector_reason = ""
        # SAM 3.1's error when "auto" redid the shot with SAM 3 (run report).
        self.detector_fallback = ""
        self._priority: dict[int, int] = {}  # track_id -> 1 = user click, 0 = detector
        # track_id -> depth rank, 0 = front. Published in sam3_hard_masks so
        # the matte layering post knows whose edge defines a shared seam.
        self._layer: dict[int, int] = {}
        self._nearness: dict[int, float] = {}
        # part track_id -> whole track_id ("hair" -> "person").
        self._parent: dict[int, int] = {}
        self._heroes: list[Any] = []  # list[rank.HeroSlot]
        self._n_frames = 1
        self._crowd_warning = ""
        self._crowd_mode: dict[str, Any] = {}
        self._crowd_dropped: list[str] = []
        self._reseeded = ""
        self._concepts_found: list[str] = []
        self._plate_shape: tuple[int, int] = (0, 0)
        # Flow snapshot (optional) — used for motion-energy feature when
        # present, ignored otherwise. Populated via ingest_artifacts.
        self._forward_flow: dict[int, np.ndarray] = {}

    # ------------------------------------------------------------------
    # Artifact ingestion — consume flow if the flow pass ran first.
    # ------------------------------------------------------------------

    # SAM 3 doesn't *require* flow, but if the user put `flow` in their job
    # the ranker can use it. We declare the soft dep by reading it in
    # `ingest_artifacts` and tolerating absence.
    requires_artifacts: list[str] = []  # soft dep; no DAG enforcement

    def ingest_artifacts(self, artifacts: dict[str, dict[int, Any]]) -> None:
        self._forward_flow = dict(artifacts.get("forward_flow") or {})

    # ------------------------------------------------------------------
    # Model lifecycle (tests override)
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """Load BOTH the detector and the tracker.

        SAM 3 ships two models that live under the same HF repo:

        - `Sam3Model` / `Sam3Processor`  — single-image, concept-conditioned
          instance segmentation. Used by `_detect_seed`. `AutoProcessor` on
          `facebook/sam3` resolves to the *video* processor instead of this
          one (the checkpoint's `model_type` is `sam3_video`), so we import
          the image classes explicitly to force the correct path.
        - `Sam3TrackerVideoModel` / `Sam3TrackerVideoProcessor` — inference
          session API with `input_masks=` seeding and
          `propagate_in_video_iterator`. Used by `_track_instance`.

        Tracker runs in bf16 on CUDA (per the SAM 3 model card); the
        detector stays in float32 because it fires once per concept and
        is not the hot loop.
        """
        if self._model is not None:
            return
        import torch
        from transformers import (
            Sam3Model,
            Sam3Processor,
            Sam3TrackerVideoModel,
            Sam3TrackerVideoProcessor,
        )

        repo = str(self.params["model_id"])
        self._device = pick_device(self.device_support)
        self._dtype = torch.float32

        # SAM 3 (and other Meta releases) are gated on the HF Hub. The raw
        # `OSError: You are trying to access a gated repo.` PyTorch surfaces
        # is unhelpful — users don't know they need to (a) request access
        # and (b) `liveaov login` locally. Wrap the four `from_pretrained`
        # calls and translate gated-repo / 401 errors into actionable
        # guidance pointing at `docs/install.md`.
        try:
            self._det_processor = load_local_first(Sam3Processor.from_pretrained, repo)
            det_model = load_local_first(Sam3Model.from_pretrained, repo)
            det_model.to(self._device).eval()
            self._det_model = det_model

            self._trk_processor = load_local_first(Sam3TrackerVideoProcessor.from_pretrained, repo)
            trk_dtype = torch.bfloat16 if self._device.type == "cuda" else torch.float32
            trk_model = load_local_first(
                Sam3TrackerVideoModel.from_pretrained, repo, dtype=trk_dtype
            )
            trk_model.to(self._device).eval()
            self._trk_model = trk_model
            self._trk_dtype = trk_dtype
        except Exception as exc:
            wrapped = _wrap_if_gated_repo(repo, exc)
            if wrapped is not None:
                raise wrapped from exc
            raise

        # Sentinel that the other guard checks — any of the four attrs
        # set above would work; pick one that's definitely non-None.
        self._model = det_model

    # ------------------------------------------------------------------
    # Detection + tracking — split so tests can override either.
    # ------------------------------------------------------------------

    def _tile_grid(self, h: int, w: int) -> int:
        """Detector tiles per side for this frame size (1 = full frame only)."""
        mode = str(self.params.get("small_objects", "auto")).lower()
        if mode == "max":
            return 3
        if mode == "auto":
            # Tiles reach the model zoomed in only when the frame is bigger
            # than its ~1008 px input.
            return 2 if max(h, w) >= 1200 else 1
        return 1

    def _detect_frame(
        self, frames: np.ndarray, k: int, concepts: list[str]
    ) -> list[tuple[int, str, Any]]:
        """Detect on local frame `k`. In proxy mode the detector reads the
        ORIGINAL plate (same colour transform) and the masks are scaled to
        the proxy: SAM 3's tracker works at ~1008 px either way, but a 1K
        proxy hides people the 4K plate shows (very small people on a wide
        plate are mostly lost on the proxy and found on the plate)."""
        h, w = int(frames.shape[1]), int(frames.shape[2])
        reader = getattr(self, "_reader", None)
        full = getattr(reader, "read_frame_full_res", None)
        if full is not None and str(self.params.get("small_objects", "auto")).lower() != "off":
            img = np.asarray(full(self._first + k)[0], dtype=np.float32)
            if img.shape[:2] != (h, w):
                self._det_hw = (int(img.shape[0]), int(img.shape[1]))
                return [
                    (t, lb, BoxMask.from_dense(m).resized((h, w)))
                    for t, lb, m in self._detect_seed(img, concepts)
                ]
        return [
            (t, lb, BoxMask.from_dense(m)) for t, lb, m in self._detect_seed(frames[k], concepts)
        ]

    def _size_ok(self, m: BoxMask, h: int, w: int) -> bool:
        """The size floor: box height with tiles on, area fraction without.

        Decided by the frames DETECTION ran on (the original plate in proxy
        mode), with `min_object_px` scaled to this (h, w): the 1K-proxy
        beach tracked 131 people and then dropped every one of them on the
        area floor, because the proxy itself is too small for tiles."""
        dh, dw = getattr(self, "_det_hw", None) or (h, w)
        if self._tile_grid(dh, dw) > 1:
            px = max(2.0, float(self.params.get("min_object_px", 10)) * h / float(dh))
            return m.height >= px and m.sum() >= max(1, int(px * px) // 4)
        return m.sum() >= float(self.params["min_area_fraction"]) * h * w

    def _full_hw(self) -> tuple[int, int]:
        """Size of the original plate (the proxy's source), if known."""
        reader = getattr(self, "_reader", None)
        full = getattr(getattr(reader, "_base", None), "full_res_reader", None)
        if full is None:
            return self._plate_shape
        w, h = full().resolution()
        return int(h), int(w)

    def _zoom_on_plate(
        self,
        frames: np.ndarray,
        k: int,
        pts: list[list[float]],
        lbls: list[int],
        box: list[float] | None,
    ) -> BoxMask | None:
        """`_zoom_click_seed` on the original plate in proxy mode (clicks and
        mask scaled), on the frames themselves otherwise."""
        h, w = int(frames.shape[1]), int(frames.shape[2])
        full = getattr(getattr(self, "_reader", None), "read_frame_full_res", None)
        fh, fw = self._full_hw()
        if full is None or (fh, fw) == (h, w):
            return self._zoom_click_seed(frames[k], pts, lbls, box)
        sx, sy = fw / w, fh / h
        img = np.asarray(full(self._first + k)[0], dtype=np.float32)
        z = self._zoom_click_seed(
            img,
            [[p[0] * sx, p[1] * sy] for p in pts],
            lbls,
            None if box is None else [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy],
        )
        return None if z is None else z.resized((h, w))

    def _zoom_click_seed(
        self,
        frame: np.ndarray,
        points: list[list[float]],
        labels: list[int],
        box: list[float] | None,
    ) -> BoxMask | None:
        """Segment a clicked object inside a zoomed window around the click.

        None when there is nothing to gain (a big object) or the object runs
        out of the window: the click then seeds the tracker as usual."""
        H, W = int(frame.shape[0]), int(frame.shape[1])
        win = _click_window(points, labels, box, H, W)
        if win is None:
            return None
        import torch
        from PIL import Image

        y0, x0, y1, x1 = win
        h, w = y1 - y0, x1 - x0
        self._load_model()
        processor, model = self._trk_processor, self._trk_model
        pil = Image.fromarray(
            (np.clip(frame[y0:y1, x0:x1], 0.0, 1.0) * 255.0).astype(np.uint8), "RGB"
        )
        session = processor.init_video_session(
            video=[pil], inference_device=self._device, dtype=self._trk_dtype
        )
        kw: dict[str, Any] = {}
        if points:
            kw["input_points"] = [[[[p[0] - x0, p[1] - y0] for p in points]]]
            kw["input_labels"] = [[labels or [1] * len(points)]]
        if box is not None:
            kw["input_boxes"] = [[[box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0]]]
        processor.add_inputs_to_inference_session(
            session, frame_idx=0, obj_ids=1, original_size=(h, w), **kw
        )
        m = None
        with torch.no_grad():
            for step in model.propagate_in_video_iterator(session, start_frame_idx=0):
                pm = step.pred_masks
                post = processor.post_process_masks(
                    pm.unsqueeze(0) if pm.ndim == 4 else pm,
                    original_sizes=[(h, w)],
                    binarize=False,
                )
                m = (post[0].reshape(-1, h, w)[0].float() > 0.0).cpu().numpy()
                break
        if m is None or not m.any():
            return None
        # Touching a window side that is not the frame edge: the object is
        # bigger than the window - let the full-frame click handle it.
        if (
            (y0 > 0 and m[0].any())
            or (y1 < H and m[-1].any())
            or (x0 > 0 and m[:, 0].any())
            or (x1 < W and m[:, -1].any())
        ):
            return None
        return BoxMask.from_crop((H, W), y0, x0, m.astype(np.uint8))

    def _detect_seed(
        self,
        seed_frame: np.ndarray,
        concepts: list[str],
    ) -> list[tuple[int, str, Any]]:
        """Run SAM 3 on one frame (and its tiles, see `small_objects`),
        return a list of (track_id, label, BoxMask).

        Single-image, open-vocabulary instance segmentation: for each
        concept in `concepts`, run one forward pass and collect every
        detected instance whose score exceeds `confidence_threshold`.
        Track IDs are assigned sequentially starting at 1 — the tracker
        uses them as SAM 3 `obj_ids` in the downstream session.

        SAM 3's classification head is single-concept per forward, so we
        loop over concepts. For the "person + vehicle + tree" style job
        this means ~3 forward passes on the seed frame — cheap.
        """
        import torch
        from PIL import Image

        self._load_model()
        assert self._det_model is not None
        processor = self._det_processor
        model = self._det_model
        device = self._device

        H, W = int(seed_frame.shape[0]), int(seed_frame.shape[1])
        threshold = float(self.params.get("confidence_threshold", 0.4))
        mask_threshold = 0.5

        # Windows: the full frame, plus overlapping tiles for small subjects.
        g = self._tile_grid(H, W)
        windows = [(0, 0, H, W)]
        if g > 1:
            ov = float(self.params.get("tile_overlap", 0.2))
            th, tw = H / (g - (g - 1) * ov), W / (g - (g - 1) * ov)
            for iy in range(g):
                for ix in range(g):
                    y0, x0 = int(iy * th * (1 - ov)), int(ix * tw * (1 - ov))
                    windows.append((y0, x0, min(H, int(y0 + th)), min(W, int(x0 + tw))))

        def _run(concept: str, y0: int, x0: int, y1: int, x1: int) -> list[tuple[float, Any]]:
            # Processor expects PIL RGB uint8 (or a torch/numpy tensor the
            # image processor can rescale). PIL is the least-surprising path.
            crop = seed_frame[y0:y1, x0:x1]
            pil = Image.fromarray((np.clip(crop, 0.0, 1.0) * 255.0).astype(np.uint8), "RGB")
            inputs = processor(images=pil, text=concept, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            # target_sizes is (H, W) not (W, H) — the post-processor
            # asserts this ordering when upsampling the mask logits.
            # Capped at `detect_post_px`: SAM's masks come from ~288 px
            # logits, and upsampling every candidate of a 4K frame at once
            # took ~9 GB of VRAM; each kept mask is scaled up in its box.
            wh, ww = y1 - y0, x1 - x0
            cap = int(self.params.get("detect_post_px", 2048))
            sc = min(1.0, cap / float(max(wh, ww)))
            ph, pw = max(1, round(wh * sc)), max(1, round(ww * sc))
            results = processor.post_process_instance_segmentation(
                outputs,
                threshold=threshold,
                mask_threshold=mask_threshold,
                target_sizes=[(ph, pw)],
            )
            if not results:
                return []
            masks, scores = results[0].get("masks"), results[0].get("scores")
            if masks is None or scores is None:
                return []
            tile = (y0, x0, y1, x1) != (0, 0, H, W)
            out: list[tuple[float, Any]] = []
            for i in range(int(masks.shape[0]) if hasattr(masks, "shape") else 0):
                m = masks[i]
                mask_np = m.float().cpu().numpy() if hasattr(m, "float") else np.asarray(m)
                local = BoxMask.from_dense(np.asarray(mask_np) > 0.5)
                if not local.crop.size:
                    continue
                if (ph, pw) != (wh, ww):
                    local = local.resized((wh, ww))
                bm = BoxMask((H, W), y0 + local.y0, x0 + local.x0, local.crop)
                if tile:
                    # Cut by an INNER tile border: the overlapping neighbour
                    # tile (or the full frame) has it whole.
                    by0, bx0, by1, bx1 = bm.box
                    if (
                        (by0 <= y0 + 1 and y0 > 0)
                        or (bx0 <= x0 + 1 and x0 > 0)
                        or (by1 >= y1 - 1 and y1 < H)
                        or (bx1 >= x1 - 1 and x1 < W)
                    ):
                        continue
                score = float(scores[i])
                out.append((score, bm))
            return out

        seeds: list[tuple[int, str, Any]] = []
        next_track_id = 1
        for concept in concepts:
            full = _run(concept, *windows[0])
            tiled = [d for win in windows[1:] for d in _run(concept, *win)]
            for _score, bm in _merge_detections(full, tiled):
                # Belt-and-braces size floor — the ranker will drop them
                # too, but skipping here saves a tracker session.
                if not self._size_ok(bm, H, W):
                    continue
                seeds.append((next_track_id, concept, bm))
                next_track_id += 1
        if g > 1:
            _log.info(
                "SAM3 matte: detection on the full frame + %dx%d tiles: %d object(s).",
                g,
                g,
                len(seeds),
            )
        return seeds

    def _track_instance(
        self,
        frames: np.ndarray,
        seed_frame_idx: int,
        seed_mask: np.ndarray | None,
        *,
        points: list[list[float]] | None = None,
        labels: list[int] | None = None,
        box: list[float] | None = None,
    ) -> np.ndarray:
        """Propagate one object across all frames with SAM 3's tracker.

        Uses SAM 3's inference-session API: seed the object at
        `seed_frame_idx` via `add_inputs_to_inference_session` — either from
        a detector mask (`input_masks=`, the text-concept path) or from
        interactive click prompts (`input_points`/`input_labels`/
        `input_boxes`, the click-to-mask path) — then propagate forward +
        backward with `propagate_in_video_iterator`. Each yielded step
        carries the logits for its frame, which `post_process_masks`
        upsamples + binarizes.

        Input: `frames` is (N, H, W, 3) float32 in [0, 1]; `seed_frame_idx`
        is the local index within `frames`; `seed_mask` is (H, W) float32
        in [0, 1] at plate resolution, or None when seeding from prompts.
        `points` is [[x, y], ...] and `labels` [1|0, ...] (1=fg, 0=bg);
        `box` is [x1, y1, x2, y2] — all in pixels of `frames`. Output:
        (N, H, W) float32 stack of hard-ish masks.
        """
        if seed_mask is None and not points and box is None:
            raise ValueError("_track_instance needs a seed_mask, points, or a box")
        from PIL import Image

        self._load_model()
        assert self._trk_model is not None
        processor = self._trk_processor
        model = self._trk_model
        device = self._device
        dtype = self._trk_dtype

        N = int(frames.shape[0])
        H, W = int(frames.shape[1]), int(frames.shape[2])

        # Processor accepts a list of PIL images (or a 4D torch tensor);
        # PIL matches the detector path and dodges dtype surprises.
        frame_pils = [
            Image.fromarray(
                (np.clip(frames[i], 0.0, 1.0) * 255.0).astype(np.uint8),
                "RGB",
            )
            for i in range(N)
        ]

        session = processor.init_video_session(
            video=frame_pils,
            inference_device=device,
            dtype=dtype,
        )

        if seed_mask is not None:
            # SAM 3 wants a bool / {0,1} mask. Threshold at 0.5.
            seed_bool = (seed_mask > 0.5).astype(np.uint8)
            processor.add_inputs_to_inference_session(
                session,
                frame_idx=int(seed_frame_idx),
                obj_ids=1,  # single-object track; we repeat per instance
                input_masks=seed_bool,
                original_size=(H, W),
            )
        else:
            # Click-to-mask path: seed from interactive prompts. Nesting per
            # the modeling docstrings — points (batch, point_batch, n, 2),
            # labels (batch, point_batch, n), boxes (batch, point_batch, 4):
            # one batch, one object ⇒ wrap twice.
            prompt_kwargs: dict[str, Any] = {}
            if points:
                prompt_kwargs["input_points"] = [[points]]
                prompt_kwargs["input_labels"] = [[labels or [1] * len(points)]]
            if box is not None:
                prompt_kwargs["input_boxes"] = [[box]]
            processor.add_inputs_to_inference_session(
                session,
                frame_idx=int(seed_frame_idx),
                obj_ids=1,
                original_size=(H, W),
                **prompt_kwargs,
            )

        out = np.zeros((N, H, W), dtype=np.float32)

        def _consume(step_iter: Any) -> None:
            """Drain a propagate_in_video_iterator into `out`.

            Each `step` is a Sam3TrackerVideoSegmentationOutput. We try the
            two field names transformers has used historically
            (`frame_idx` / `frame_index`) and skip the step if neither is
            present — defensive against minor API drift between versions.
            """
            for step in step_iter:
                cancel.stop_point()
                frame_idx = getattr(step, "frame_idx", None)
                if frame_idx is None:
                    frame_idx = getattr(step, "frame_index", None)
                pred_masks = getattr(step, "pred_masks", None)
                if frame_idx is None or pred_masks is None:
                    continue
                # Step yields pred_masks of shape (batch, obj_ids, h, w) — 4D.
                # post_process_masks expects a 5D input (list-of-batches
                # style: batch, frames_per_batch, obj_ids, h, w) and upsamples
                # the trailing 2D to original_sizes. Add the leading dim here.
                if pred_masks.ndim == 4:
                    pred_masks_5d = pred_masks.unsqueeze(0)
                else:
                    pred_masks_5d = pred_masks
                post = processor.post_process_masks(
                    pred_masks_5d,
                    original_sizes=[(H, W)],
                    mask_threshold=0.0,
                    binarize=True,
                )
                # post_process_masks returns list-per-batch; we have one batch.
                if not post:
                    continue
                m = post[0]
                if hasattr(m, "float"):
                    arr = m.float().cpu().numpy()
                else:
                    arr = np.asarray(m, dtype=np.float32)
                # Collapse leading non-spatial dims — post is either
                # (frames_in_batch, obj_ids, H, W) or (obj_ids, H, W).
                # We asked for obj_ids=[1], so the first slice along any
                # non-spatial dim is the single object.
                while arr.ndim > 2:
                    arr = arr[0]
                out[int(frame_idx)] = arr.astype(np.float32, copy=False)

        # Forward from seed to end; then backward from seed to start. The
        # seed frame itself is emitted by forward propagation.
        _consume(model.propagate_in_video_iterator(session, start_frame_idx=int(seed_frame_idx)))
        _consume(
            model.propagate_in_video_iterator(
                session,
                start_frame_idx=int(seed_frame_idx),
                reverse=True,
            )
        )

        return out

    def _use_sam31(self) -> bool:
        return self._resolve_detector()[0] == "sam3.1"

    def _resolve_detector(self) -> tuple[str, str]:
        """(the detector this run uses, why)."""
        asked = str(self.params.get("detector", "auto")).lower().replace(".", "")
        if asked == "sam31":
            return "sam3.1", "asked for"
        if asked != "auto":
            return "sam3", "asked for"
        from live_action_aov.passes.matte import sam31_bridge

        ok, _ = sam31_bridge.available(self.params)
        if not ok:
            return "sam3", "SAM 3.1 is not installed: `liveaov setup-sam31`"
        # LAOV_DEVICE reaches SAM 3.1 too: it is an NVIDIA-only model in
        # its own process, so on another device the concepts go to SAM 3.
        forced = forced_device(self.device_support)
        if forced is not None and not forced.startswith("cuda"):
            return "sam3", f"SAM 3.1 needs an NVIDIA card, this run is on {forced} (LAOV_DEVICE)"
        need = float(self.params.get("sam31_min_vram_gb", 24.0))
        card = cuda_index(forced)
        vram = _total_vram_gb() if card is None else _total_vram_gb(card)
        if vram is not None and vram < need:
            return "sam3", f"SAM 3.1 wants a {need:.0f} GB card, this one has {vram:.1f} GB"
        return "sam3.1", "installed"

    def _add_sam31(
        self, frames: np.ndarray, concepts: list[str], seed_local: int, first: int
    ) -> None:
        """Detect + track the concepts with SAM 3.1 (separate environment)
        and append the objects to `self._instances`, like `_track_objects`."""
        import cv2

        from live_action_aov.passes.matte import sam31_bridge

        python = sam31_bridge.find_python(self.params)
        n, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        found = sam31_bridge.run_sam31(
            frames,
            concepts,
            seed_local,
            python,
            timeout_s=float(self.params.get("sam31_timeout_s", 3600)),
            checkpoint=str(self.params.get("sam31_checkpoint", "") or ""),
            device=forced_device(self.device_support) or "",
            no_spill=sam31_no_spill(self.params),
            strict_memory=_yes(self.params.get("sam31_strict_memory", False)),
        )
        min_cov = float(self.params.get("sam31_min_peak_coverage", 0.005))
        min_frames = int(self.params.get("sam31_min_frames", 3))
        used = {i.track_id for i in self._instances}
        next_id = 1
        kept = 0
        for o in found:
            st = o.stack
            if st.shape[0] != n:
                raise ValueError(f"SAM 3.1 returned {st.shape[0]} frames for a {n}-frame shot")
            if st.shape[1:] != (h, w):  # NEAREST keeps the masks binary
                st = np.stack([cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) for m in st])
            if not sam31_bridge.keep_object(st, min_cov, min_frames):
                _log.info(
                    "SAM 3.1: dropped '%s' object %d (too small / too brief).", o.label, o.obj_id
                )
                continue
            while next_id in used:
                next_id += 1
            used.add(next_id)
            masks = MaskDict((first + k, st[k]) for k in range(n))
            self._instances.append(_DetectedInstance(next_id, o.label, masks))
            self._priority[next_id] = 0
            kept += 1
        _log.info("SAM 3.1: %d object(s) kept of %d.", kept, len(found))

    def _sam31_seeds(self, n: int, seed_local: int) -> list[int]:
        """Local seed frames of the small-objects SAM 3.1 run, the primary
        (`sample_frame`) first."""
        from live_action_aov.passes.matte.sam31_merge import seed_frames

        mode = str(self.params.get("sam31_seed_frames", "auto")).lower()
        if mode == "auto":
            big = str(self.params.get("small_objects", "auto")).lower() == "max"
            mode = "multi" if big else "single"
        if mode != "multi":
            return [seed_local]
        return seed_frames(n, seed_local, int(self.params.get("sam31_seed_every", 40) or 0))

    def _sam31_merge_config(self, n_seeds: int = 1, primary_seed: int | None = None) -> Any:
        """Merge settings; `n_seeds` = seed frames of the run (the concept
        guard's "auto" turns on with more than one), `primary_seed` = its
        primary seed frame (the guard protects that seed's tracks)."""
        from live_action_aov.passes.matte.sam31_merge import MergeConfig

        g = self.params.get
        guard = g("sam31_concept_guard", "auto")
        if str(guard).lower() == "auto":
            guard = 0.5 if n_seeds > 1 else 0.0
        return MergeConfig(
            link_iou=float(g("sam31_link_iou", 0.5)),
            conflict_iou=float(g("sam31_conflict_iou", 0.3)),
            stitch_iou=float(g("sam31_stitch_iou", 0.3)),
            stitch_gap=int(g("sam31_stitch_gap", 8) or 0),
            glitch_factor=float(g("sam31_glitch_factor", 6.0) or 0.0),
            glitch_min_jump=float(g("sam31_glitch_min_jump", 0.05)),
            glitch_window=int(g("sam31_glitch_window", 0) or 0),
            dup_containment=float(g("sam31_merge_containment", 0.6)),
            dup_frames=float(g("sam31_merge_frames", 0.6) or 0.0),
            dup_size_ratio=float(g("sam31_merge_size_ratio", 0.5)),
            split_guard=float(g("sam31_split_guard", 0.25) or 0.0),
            split_frames=int(g("sam31_split_frames", 3) or 1),
            split_share=float(g("sam31_split_share", 0.5) or 0.0),
            concept_guard=float(guard or 0.0),
            primary_seed=primary_seed,
        )

    def _sam31_vram_preflight(self, n_sessions: int) -> None:
        """Before a several-session SAM 3.1 run: warn (or refuse) when the
        GPU has less free memory than it needs (`sam31_max_vram_check`)."""
        mode = str(self.params.get("sam31_max_vram_check", "warn")).lower()
        if mode == "off" or n_sessions <= 1:
            return
        card = cuda_index(forced_device(self.device_support))
        got = _free_vram_gb() if card is None else _free_vram_gb(card)
        if got is None:
            return
        free, total = got
        need = float(self.params.get("sam31_max_free_vram_gb", 28.0))
        if free >= need:
            return
        used = total - free
        msg = (
            f"SAM 3.1 Max: the GPU has {free:.1f} GB free of {total:.1f} GB ({used:.1f} GB in "
            f"use by other programs or jobs); it wants about {need:.0f} GB. Short of that it "
            f"spills into system RAM and runs many times slower. Free the GPU (close other "
            f"GPU jobs), or use small_objects auto for this shot."
        )
        if mode == "refuse":
            raise RuntimeError(msg)
        _log.warning(msg)

    def _add_sam31_small(
        self, frames: np.ndarray, concepts: list[str], seed_local: int, first: int
    ) -> None:
        """`_add_sam31` with `small_objects` on: object cap lifted, a relative
        size floor, with "max" several seed frames whose tracks are merged
        into one per object, optionally the plate's tiles tracked as zoomed
        clips (see DEFAULT_PARAMS)."""
        from live_action_aov.passes.matte import sam31_bridge

        python = sam31_bridge.find_python(self.params)
        n, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        dh, dw = getattr(self, "_det_hw", None) or (h, w)
        tiles: list[tuple[int, int, int, int]] = []
        plate_frame: Any = None
        big = str(self.params.get("small_objects", "auto")).lower() == "max"
        crowd = str(self.params.get("sam31_tiles", "off")).lower() == "on"
        if crowd:
            _log.warning(CROWD_MODE_WARNING)
            g = self._tile_grid(dh, dw) if big else max(2, self._tile_grid(dh, dw))
            tiles = sam31_bridge.tile_windows(
                dh, dw, g, float(self.params.get("tile_overlap", 0.2))
            )
            # Proxy mode: tiles are cut from the original plate, which shows
            # the small people the proxy has already lost.
            full = getattr(getattr(self, "_reader", None), "read_frame_full_res", None)
            if tiles and (dh, dw) != (h, w):
                if full is None:
                    tiles = []
                else:
                    plate_frame = lambda k: np.asarray(full(first + k)[0], dtype=np.float32)  # noqa: E731
        seeds = self._sam31_seeds(n, seed_local)
        # (concepts, their seed frames) per worker run: one run, or with
        # `sam31_seed_concepts` a list, the others on the primary seed first.
        runs = [(concepts, seeds)]
        pick = self.params.get("sam31_seed_concepts", "all")
        if len(seeds) > 1 and isinstance(pick, list | tuple):
            want = {str(c).lower() for c in pick}
            multi = [c for c in concepts if c.lower() in want]
            single = [c for c in concepts if c.lower() not in want]
            runs = [(cs, sd) for cs, sd in ((single, seeds[:1]), (multi, seeds)) if cs]
            _log.info(
                "SAM 3.1: several seed frames for %s; primary seed only for %s.",
                multi or "no concept",
                single or "no concept",
            )
        # Seed frames actually run (a `sam31_seed_concepts` list that matches
        # no concept leaves the primary seed only).
        n_seeds = max(len(sd) for _, sd in runs)
        self._sam31_vram_preflight(n_seeds * (1 + len(tiles)))
        gp = self.params.get
        info: dict[str, Any] = {}
        crowd_kw: dict[str, Any] = {}
        if tiles:
            crowd_kw = {
                "tile_max_objects": _capped(
                    int(gp("sam31_tile_max_objects", 0) or 0), int(gp("crowd_cap", 0) or 0)
                ),
                "tile_work_size": int(gp("sam31_tile_work_size", 0) or 0),
                "free_between": bool(gp("sam31_free_between", False)),
                "split_dense": str(gp("sam31_tile_split", "off")).lower() == "dense",
            }
        # (concepts, seed frames, tiles) per worker run.
        plan = [(cs, sd, tiles) for cs, sd in runs]
        if tiles and not bool(gp("sam31_tile_scenery", False)):
            is_scenery = _scenery_label_test(gp("scenery_labels", "auto"))
            plan = []
            for cs, sd in runs:
                fg = [c for c in cs if not is_scenery(c)]
                bg = [c for c in cs if is_scenery(c)]
                plan += [(fg, sd, tiles)] if fg else []
                plan += [(bg, sd, [])] if bg else []
            whole = [c for cs, _sd, rt in plan if not rt for c in cs]
            if whole:
                _log.info("SAM 3.1 crowd: scenery %s tracked on the whole frame only.", whole)
        found = []
        for run_concepts, run_seeds, run_tiles in plan:
            run_info: dict[str, Any] = {}
            run_kw: dict[str, Any] = {**crowd_kw, "info": run_info} if tiles else crowd_kw
            got = sam31_bridge.run_sam31_small(
                frames,
                run_concepts,
                run_seeds,
                python,
                max_objects=_capped(
                    int(self.params.get("sam31_max_objects", 64) or 0),
                    int(self.params.get("crowd_cap", 0) or 0),
                ),
                post_batch=int(self.params.get("sam31_post_batch", 0) or 0),
                tiles=run_tiles,
                plate_frame=plate_frame,
                plate_hw=(dh, dw),
                work_size=int(self.params.get("sam31_work_size", 1024) or 0),
                work_above=int(self.params.get("sam31_work_size_above", 1920) or 0),
                timeout_s=float(self.params.get("sam31_timeout_s", 3600)),
                checkpoint=str(self.params.get("sam31_checkpoint", "") or ""),
                device=forced_device(self.device_support) or "",
                no_spill=sam31_no_spill(self.params),
                strict_memory=_yes(self.params.get("sam31_strict_memory", False)),
                **run_kw,
            )
            if tiles:
                _add_run_info(info, run_info, got, tiles)
            found += got
        tiles = list(info.get("tiles", tiles))
        absorbed = 0
        if tiles and float(gp("sam31_tile_absorb", 0) or 0) > 0:
            from live_action_aov.passes.matte.sam31_crowd import absorb_tile_tracks

            found, arep = absorb_tile_tracks(
                found,
                tiles,
                (dh, dw),
                contain=float(gp("sam31_tile_absorb", 0.7)),
                frames=float(gp("sam31_tile_absorb_frames", 0.5)),
                cut_frames=float(gp("sam31_tile_absorb_cut", 0.25)),
                size_ratio=float(gp("sam31_tile_absorb_size", 0.5)),
            )
            absorbed = arep.absorbed
            _log.info(
                "SAM 3.1 crowd: %d of %d tile track(s) absorbed into a whole-frame track "
                "(pieces of a bigger object cut by a tile).",
                arep.absorbed,
                arep.tile_tracks,
            )
        min_frames = int(self.params.get("sam31_min_frames", 3))
        min_cov = float(self.params.get("sam31_small_min_peak_coverage", 0.0003))
        # `min_object_px` is plate px: scaled to these frames (1K proxy of 4K).
        min_px = max(2.0, float(self.params.get("min_object_px", 10)) * h / float(dh))
        # A tile track's coverage is of its tile (the clip SAM 3.1 saw), in frame px.
        sy, sx = h / float(dh), w / float(dw)
        seen = [0.0] + [(y1 - y0) * sy * (x1 - x0) * sx for y0, x0, y1, x1 in tiles]
        n_sessions = len(seeds) * (1 + len(tiles))
        how = str(self.params.get("sam31_merge", "auto")).lower()
        if how == "auto":
            how = "tracks" if n_sessions > 1 else "duplicates"
        if how == "tracks":
            kept = self._sam31_merge_tracks(
                found, min_px, min_cov, min_frames, seen, n_seeds=n_seeds, primary_seed=seeds[0]
            )
        else:
            kept = self._sam31_merge_duplicates(found, min_px, min_cov, min_frames, seen)
        swap = str(gp("sam31_swap_guard", "auto")).lower()
        srep: Any = None
        if swap == "on" or (swap == "auto" and crowd and tiles):
            from live_action_aov.passes.matte.sam31_crowd import swap_guard

            kept, srep = swap_guard(
                kept,
                jump=float(gp("sam31_swap_jump", 1.0)),
                area_ratio=float(gp("sam31_swap_area", 3.0)),
                max_stretch=int(gp("sam31_swap_stretch", 8) or 0),
            )
            kept = [
                t
                for t in kept
                if sam31_bridge.keep_small(t, min_px, min_cov, min_frames, seen[t.src])
            ]
            _log.info(
                "SAM 3.1 swap guard: %d jump(s) flagged on %d track(s): %d stretch(es) dropped "
                "(%d frames), %d split(s), %d piece(s) joined back; %d object(s) after the floor.",
                srep.events,
                srep.tracks,
                srep.dropped_stretches,
                srep.dropped_frames,
                srep.splits,
                srep.rejoined,
                len(kept),
            )
        if tiles:
            self._crowd_mode = _crowd_summary(info, len(tiles), absorbed, srep)
            _log.warning("SAM 3.1 crowd mode: %s", self._crowd_mode["line"])
        used = {i.track_id for i in self._instances}
        next_id = 1
        for t in kept:
            while next_id in used:
                next_id += 1
            used.add(next_id)
            masks = MaskDict((first + k, t.masks[k]) for k in range(n))
            self._instances.append(_DetectedInstance(next_id, t.label, masks))
            self._priority[next_id] = 0
        _log.info(
            "SAM 3.1: %d object(s) kept from %d session(s).",
            len(kept),
            sum(len(sd) * (1 + len(rt)) * len(cs) for cs, sd, rt in plan),
        )

    def _sam31_merge_duplicates(
        self, found: list[Any], min_px: float, min_cov: float, min_frames: int, seen: list[float]
    ) -> list[Any]:
        """Floor, then duplicates merged (`sam31_merge` "duplicates")."""
        from live_action_aov.passes.matte import sam31_bridge

        small = [
            t for t in found if sam31_bridge.keep_small(t, min_px, min_cov, min_frames, seen[t.src])
        ]
        _log.info(
            "SAM 3.1: %d object(s) over the floor (%d frames, %.1f px tall, %.2f%% of frame) of %d.",
            len(small),
            min_frames,
            min_px,
            100 * min_cov,
            len(found),
        )
        kept, merged = sam31_bridge.merge_duplicates(
            small,
            contain=float(self.params.get("sam31_merge_containment", 0.6)),
            frames_frac=float(self.params.get("sam31_merge_frames", 0.6)),
            size_ratio=float(self.params.get("sam31_merge_size_ratio", 0.5)),
        )
        for a, b in merged:
            _log.info(
                "SAM 3.1: '%s' (src %d seed %d obj %d) is the same as src %d seed %d obj %d - merged.",
                small[a].label,
                small[a].src,
                small[a].seed,
                small[a].obj_id,
                small[b].src,
                small[b].seed,
                small[b].obj_id,
            )
        return kept

    def _sam31_merge_tracks(
        self,
        found: list[Any],
        min_px: float,
        min_cov: float,
        min_frames: int,
        seen: list[float],
        n_seeds: int = 1,
        primary_seed: int | None = None,
    ) -> list[Any]:
        """The sessions' tracks merged into one per object (`sam31_merge`
        "tracks"), then the floor on the merged tracks (a stitched track
        counts all its frames)."""
        from live_action_aov.passes.matte import sam31_bridge

        merged, rep, frames = sam31_bridge.merge_sessions(
            found, self._sam31_merge_config(n_seeds, primary_seed)
        )
        _log.info(
            "SAM 3.1: %d raw track(s) -> %d object(s) (%d linked across sessions, "
            "%d fragments stitched, %d duplicates merged, %d glitch frames dropped, "
            "%d merge(s) refused by the over-merge guard, %d frame(s) left out by the "
            "concept guard).",
            rep.raw_tracks,
            rep.objects,
            rep.linked,
            rep.stitched,
            rep.duplicates,
            rep.glitch_frames,
            rep.refused_split,
            rep.concept_frames,
        )
        for why, score, ta, tb in rep.merges:
            if why.startswith("refused-split"):
                _log.info(
                    "SAM 3.1: %s merge refused (score %.2f, seed %d obj %d + seed %d obj %d): "
                    "%s frames showed a second object.",
                    why.split("(")[-1].rstrip(")"),
                    score,
                    *ta,
                    *tb,
                    why.split()[1],
                )
        kept = []
        for t, (saw, bad, held) in zip(merged, frames, strict=True):
            ok = sam31_bridge.keep_small(t, min_px, min_cov, min_frames, seen[t.src])
            _log.info(
                "SAM 3.1: '%s' object (seed %d obj %d): its tracks saw it on %d frame(s), "
                "%d glitch frame(s) dropped, it holds %d%s.",
                t.label,
                t.seed,
                t.obj_id,
                saw,
                bad,
                held,
                "" if ok else " - under the floor, dropped",
            )
            if ok:
                kept.append(t)
        _log.info(
            "SAM 3.1: %d object(s) over the floor (%d frames, %.1f px tall, %.2f%% of frame) of %d.",
            len(kept),
            min_frames,
            min_px,
            100 * min_cov,
            len(merged),
        )
        return kept

    def _track_objects(
        self,
        frames: np.ndarray,
        objs: list[dict[str, Any]],
        first: int,
        area_floor: float | None = None,
    ) -> None:
        """Track `objs` (grouped by seed frame) and append the survivors to
        `self._instances`. Subclasses overriding `_track_instance` (test
        fakes, or joint_tracking=False) keep the old one-session-per-object
        path."""
        n_frames, plate_h, plate_w = (
            int(frames.shape[0]),
            int(frames.shape[1]),
            int(frames.shape[2]),
        )
        legacy = (type(self)._track_instance is not SAM3MattePass._track_instance) or not bool(
            self.params.get("joint_tracking", True)
        )
        groups: dict[int, list[dict[str, Any]]] = {}
        for o in objs:
            groups.setdefault(int(o["seed_local"]), []).append(o)
        for seed_l, group in groups.items():
            if legacy:
                stacks: dict[int, Any] = {}
                for o in group:
                    if o.get("mask") is not None:
                        stacks[o["obj_id"]] = self._track_instance(frames, seed_l, o["mask"])
                    else:
                        stacks[o["obj_id"]] = self._track_instance(
                            frames,
                            seed_l,
                            None,
                            points=o.get("points"),
                            labels=o.get("labels"),
                            box=o.get("box"),
                        )
            else:
                stacks = {}
                for part in _session_chunks(group, int(self.params.get("tracker_max_objects", 32))):
                    stacks.update(self._track_group(frames, part))
            for o in group:
                stack = stacks.get(o["obj_id"])
                if stack is None:
                    continue
                if isinstance(stack, np.ndarray):
                    ok = stack.ndim == 3 and stack.shape[1:] == (plate_h, plate_w)
                    shape = stack.shape
                else:  # list of BoxMasks (joint session)
                    ok = len(stack) == n_frames and all(
                        m.shape == (plate_h, plate_w) for m in stack
                    )
                    shape = (len(stack), *(stack[0].shape if len(stack) else ()))
                if not ok:
                    raise ValueError(
                        f"Track stack for {o['label']!r} ({o['obj_id']}) has shape {shape}, "
                        f"expected ({n_frames}, {plate_h}, {plate_w})"
                    )
                # Stored as box crops (MaskDict): the whole-clip masks of
                # every instance are held at once, so this bounds host RAM.
                masks = MaskDict((first + k, stack[k]) for k in range(len(stack)))
                if area_floor is None:
                    if not any(self._size_ok(m, plate_h, plate_w) for m in masks.values()):
                        continue
                elif all(m.sum() < area_floor for m in masks.values()):
                    continue
                self._instances.append(_DetectedInstance(int(o["obj_id"]), str(o["label"]), masks))
                self._priority[int(o["obj_id"])] = int(o.get("priority", 0))

    def _track_group(self, frames: np.ndarray, group: list[dict[str, Any]]) -> dict[int, list[Any]]:
        """Track every object of `group` (same seed frame) in ONE tracker
        session and give each pixel to one object (highest mask logit; user
        clicks get `click_priority_bias`). Returns obj_id -> N BoxMasks."""
        import torch
        from PIL import Image

        self._load_model()
        assert self._trk_model is not None
        processor, model = self._trk_processor, self._trk_model
        N, H, W = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        seed = int(group[0]["seed_local"])
        frame_pils = [
            Image.fromarray((np.clip(frames[i], 0.0, 1.0) * 255.0).astype(np.uint8), "RGB")
            for i in range(N)
        ]
        chunk = max(1, int(self.params.get("tracker_chunk", 24)))
        session = processor.init_video_session(
            video=frame_pils,
            inference_device=self._device,
            # A crowd's per-object memory bank lives in host RAM.
            inference_state_device=(
                "cpu" if len(group) > int(self.params.get("tracker_state_cpu_above", 8)) else None
            ),
            dtype=self._trk_dtype,
        )
        mask_objs = [o for o in group if o.get("mask") is not None]
        if mask_objs:
            processor.add_inputs_to_inference_session(
                session,
                frame_idx=seed,
                obj_ids=[int(o["obj_id"]) for o in mask_objs],
                input_masks=[(np.asarray(o["mask"]) > 0.5).astype(np.uint8) for o in mask_objs],
                original_size=(H, W),
            )
        for o in group:
            if o.get("mask") is not None:
                continue
            kw: dict[str, Any] = {}
            if o.get("points"):
                kw["input_points"] = [[o["points"]]]
                kw["input_labels"] = [[o.get("labels") or [1] * len(o["points"])]]
            if o.get("box") is not None:
                kw["input_boxes"] = [[o["box"]]]
            processor.add_inputs_to_inference_session(
                session, frame_idx=seed, obj_ids=int(o["obj_id"]), original_size=(H, W), **kw
            )
        # Each add call REPLACES the session's "objects with new inputs"
        # list; without this only the last-added object would be conditioned
        # on the seed frame and the others would track from nothing.
        session.obj_with_new_inputs = [int(o["obj_id"]) for o in group]

        empty = BoxMask((H, W))
        out: dict[int, list[Any]] = {int(o["obj_id"]): [empty] * N for o in group}
        bias_of = {
            int(o["obj_id"]): float(self.params.get("click_priority_bias", 4.0))
            if o.get("priority", 0)
            else 0.0
            for o in group
        }
        exclusive = bool(self.params.get("exclusive_masks", True))
        contain = float(self.params.get("part_containment", 0.7) or 0.0)
        is_part = _part_label_test(self.params.get("part_labels", "auto"))
        parent = _seed_parents(mask_objs, contain, is_part) if contain > 0 else {}
        self._parent.update(parent)

        def _up(pm: Any, sl: slice, n: int) -> Any:
            """Logits of objects `sl` upsampled to the plate: (n, H, W)."""
            post = processor.post_process_masks(
                pm[sl].unsqueeze(0) if pm.ndim == 4 else pm[sl],
                original_sizes=[(H, W)],
                binarize=False,
            )
            lg = post[0] if post else torch.zeros((n, H, W))
            if not hasattr(lg, "reshape"):
                lg = torch.as_tensor(np.asarray(lg))
            return lg.reshape(n, H, W).float()

        def _store(fi: int, oid: int, pres: Any) -> None:
            """One object's (H, W) bool tensor -> its BoxMask, cropped on device."""
            rows = torch.nonzero(pres.any(dim=1)).flatten()
            if rows.numel() == 0:
                return
            cols = torch.nonzero(pres.any(dim=0)).flatten()
            y0, y1 = int(rows[0]), int(rows[-1]) + 1
            x0, x1 = int(cols[0]), int(cols[-1]) + 1
            crop = pres[y0:y1, x0:x1].to(torch.uint8).cpu().numpy()
            out[oid][fi] = BoxMask((H, W), y0, x0, crop)

        def _consume(step_iter: Any) -> None:
            for step in step_iter:
                cancel.stop_point()
                fi = getattr(step, "frame_idx", None)
                if fi is None:
                    fi = getattr(step, "frame_index", None)
                pm = getattr(step, "pred_masks", None)
                ids = list(getattr(step, "object_ids", None) or [])
                if fi is None or pm is None or not ids:
                    continue
                n_obj = len(ids)
                if n_obj > chunk and not parent:
                    # Crowd: never hold every object's plate-size logits at
                    # once. Pass 1 finds each pixel's winner chunk by chunk,
                    # pass 2 re-upsamples and keeps winners only.
                    bias_all = torch.tensor([bias_of.get(int(i), 0.0) for i in ids])
                    win = None
                    if exclusive:
                        best = None
                        for c0 in range(0, n_obj, chunk):
                            c1 = min(n_obj, c0 + chunk)
                            lg = _up(pm, slice(c0, c1), c1 - c0)
                            lg += bias_all[c0:c1].to(lg.device)[:, None, None]
                            v, k = lg.max(dim=0)
                            if best is None:
                                best, win = v, k
                            else:
                                assert win is not None
                                upd = v > best
                                best = torch.where(upd, v, best)
                                win = torch.where(upd, k + c0, win)
                            del lg, v, k
                    for c0 in range(0, n_obj, chunk):
                        c1 = min(n_obj, c0 + chunk)
                        lg = _up(pm, slice(c0, c1), c1 - c0)
                        for j in range(c1 - c0):
                            pres = lg[j] > 0.0
                            if win is not None:
                                pres &= win == (c0 + j)
                            if int(ids[c0 + j]) in out:
                                _store(int(fi), int(ids[c0 + j]), pres)
                        del lg
                    continue
                logits = _up(pm, slice(0, n_obj), n_obj)
                present = logits > 0.0
                if exclusive and len(ids) > 1:
                    bias = torch.tensor(
                        [bias_of.get(int(i), 0.0) for i in ids], device=logits.device
                    )
                    eff = logits + bias[:, None, None]
                    idx = {int(i): k for k, i in enumerate(ids)}
                    kids: dict[int, list[int]] = {}
                    for c, p in parent.items():
                        if c in idx and p in idx:
                            kids.setdefault(idx[p], []).append(idx[c])
                    if not kids:
                        winner = torch.argmax(eff, dim=0)
                        for k in range(len(ids)):
                            present[k] &= winner == k
                    else:
                        # Wholes compete with everything else, each as the
                        # union of itself and its parts; parts then split
                        # their whole's pixels among themselves.
                        child = {c for cs in kids.values() for c in cs}
                        roots = [k for k in range(len(ids)) if k not in child]
                        root_eff = eff.clone()
                        for p, cs in kids.items():
                            root_eff[p] = torch.maximum(eff[p], eff[cs].max(dim=0).values)
                        win = torch.argmax(root_eff[roots], dim=0)
                        for j, r in enumerate(roots):
                            present[r] = (root_eff[r] > 0.0) & (win == j)
                        for p, cs in kids.items():
                            wk = torch.argmax(eff[cs], dim=0)
                            for j, c in enumerate(cs):
                                present[c] = (logits[c] > 0.0) & (wk == j) & present[p]
                for k, oid in enumerate(ids):
                    if int(oid) in out:
                        _store(int(fi), int(oid), present[k])

        _consume(model.propagate_in_video_iterator(session, start_frame_idx=seed))
        _consume(model.propagate_in_video_iterator(session, start_frame_idx=seed, reverse=True))
        return out

    def _redetect(
        self,
        frames: np.ndarray,
        concepts: list[str],
        stride: int,
        seed_local: int,
        first: int,
        area_floor: float | None = None,
    ) -> None:
        """Run the detector every `stride` frames; anything mostly NOT
        covered by an existing track becomes a new track seeded there."""
        n = int(frames.shape[0])
        H, W = int(frames.shape[1]), int(frames.shape[2])
        tiles_on = self._tile_grid(H, W) > 1
        budget = int(
            self.params.get("small_redetect_tracks", 64)
            if tiles_on
            else self.params.get("max_redetect_tracks", 8)
        )
        thr = float(self.params.get("redetect_new_coverage", 0.5))
        next_id = 2001  # own id block: concepts 1.., clicks 1001..
        import cv2

        r = max(1, round(0.015 * max(H, W)))
        touch_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        # A part ("hand") lies inside its whole by design: only a track of
        # its own label covers it (PF0081: the hand detected over the arm
        # was skipped as already covered by the person).
        is_part = (
            _part_label_test(self.params.get("part_labels", "auto"))
            if float(self.params.get("part_containment", 0.7) or 0.0) > 0
            else (lambda _label: False)
        )
        for k in range(0, n, max(1, stride)):
            if budget <= 0:
                break
            if k == seed_local:
                continue
            f = first + k
            covered: dict[str | None, np.ndarray] = {None: np.zeros((H, W), dtype=np.uint8)}

            def cover(
                label: str, mb: BoxMask, covered: dict[str | None, np.ndarray] = covered
            ) -> None:
                paint_max(covered[None], mb)
                paint_max(covered.setdefault(label, np.zeros((H, W), dtype=np.uint8)), mb)

            for inst in self._instances:
                m = inst.masks.get(f)
                if m is not None:
                    cover(inst.label, BoxMask.from_dense(m))
            new: list[dict[str, Any]] = []
            for _tid, label, m in self._detect_frame(frames, k, concepts):
                mb = BoxMask.from_dense(m)
                area = float(mb.sum())
                if area <= 0 or (area_floor is not None and area < area_floor):
                    continue
                by0, bx0, by1, bx1 = mb.box
                cov = covered.get(label if is_part(label) else None)
                if cov is not None and float((mb.crop & cov[by0:by1, bx0:bx1]).sum()) / area >= thr:
                    continue
                # Partly covered by a track of the SAME label = a piece the
                # tracker lost (PF0048: the arm holding the rifle dropped out
                # of the woman's track). Re-attach it to that track instead
                # of starting a second "person".
                # "Touching" = overlap with the track grown by ~1.5% of the
                # long edge: a limb detected alone is adjacent, not inside.
                merge_into = None
                best_cov = float(self.params.get("redetect_merge_coverage", 0.1))
                max_ratio = float(self.params.get("redetect_merge_max_ratio", 0.6))
                for inst in self._instances:
                    im = inst.masks.get(f)
                    if inst.label != label or im is None or not im.any():
                        continue
                    im = BoxMask.from_dense(im)
                    if area > max_ratio * im.sum():
                        continue
                    if not boxes_touch(im, mb, margin=r + 1):
                        continue
                    wy0, wx0, wy1, wx1 = union_box([im, mb], r + 1, (H, W)) or (0, 0, H, W)
                    grown = cv2.dilate(im.window(wy0, wx0, wy1, wx1), touch_kernel) > 0
                    share = float((mb.window(wy0, wx0, wy1, wx1).astype(bool) & grown).sum()) / area
                    if share >= best_cov:
                        best_cov, merge_into = share, inst.track_id
                new.append(
                    {
                        "obj_id": next_id,
                        "label": label,
                        "seed_local": k,
                        "mask": m,
                        "priority": 0,
                        "merge_into": merge_into,
                    }
                )
                next_id += 1
                cover(label, mb)  # one new track per thing on this frame
                if len(new) >= budget:
                    break
            if not new:
                continue
            budget -= len(new)
            before = {i.track_id for i in self._instances}
            self._track_objects(frames, new, first, area_floor)
            by_id = {i.track_id: i for i in self._instances}
            started, extended = [], []
            for o in new:
                got = by_id.get(int(o["obj_id"]))
                if got is None or got.track_id in before:
                    continue
                host = by_id.get(o["merge_into"]) if o["merge_into"] is not None else None
                if host is None:
                    started.append(o["label"])
                    continue
                for fr, mm in got.masks.items():
                    hm = host.masks.get(fr)
                    host.masks[fr] = mm if hm is None else _box_or(hm, mm)
                self._instances.remove(got)
                self._priority.pop(got.track_id, None)
                extended.append(f"{o['label']} (track {host.track_id})")
            if started or extended:
                _log.info(
                    "SAM3 matte: re-detection on frame %d - new: %s; re-attached lost parts to: %s",
                    f,
                    ", ".join(started) or "none",
                    ", ".join(extended) or "none",
                )

    # ------------------------------------------------------------------
    # Per-window lifecycle — SAM 3 is VIDEO_CLIP-native, so `preprocess` /
    # `infer` / `postprocess` are convenience paths that delegate to the
    # shot-level path for a single window.
    # ------------------------------------------------------------------

    def preprocess(self, frames: np.ndarray) -> Any:
        if frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError(f"SAM3MattePass preprocess expects (N, H, W, 3), got {frames.shape}")
        self._load_model()
        return {"video": frames.astype(np.float32, copy=False)}

    def infer(self, tensor: Any) -> Any:
        return tensor

    def postprocess(self, tensor: Any) -> dict[str, np.ndarray]:
        # Single-window call path is rarely used for VIDEO_CLIP; run_shot is
        # the canonical entry. Return an empty dict so per-frame iterators
        # don't crash.
        return {}

    # ------------------------------------------------------------------
    # Shot-level: detect → track → union → stats → rank
    # ------------------------------------------------------------------

    def _depth_nearness(self, frames: np.ndarray, first: int) -> dict[int, float]:
        """Per-track nearness in [0, 1] (1 = nearest), the median of Depth
        Anything V2 Small's per-frame-normalised disparity inside the track's
        eroded mask, over a few frames. Empty dict when there is nothing to
        order or the depth model is unavailable (area order then)."""
        if len(self._instances) < 2:
            return {}
        try:
            import cv2
            import torch

            from live_action_aov.passes.depth.depth_anything_v2 import DepthAnythingV2Pass

            depth = DepthAnythingV2Pass({"variant": "small"})
            depth._load_model()
        except Exception as exc:  # weights missing offline, no GPU, ...
            _log.warning("SAM3 matte: depth order unavailable (%s) - using area order.", exc)
            return {}
        all_f = sorted({f for i in self._instances for f in i.masks})
        n = max(int(self.params.get("depth_order_frames", 5)), 1)
        pick = [all_f[int(k)] for k in np.linspace(0, len(all_f) - 1, min(n, len(all_f)))]
        k3 = np.ones((7, 7), np.uint8)
        vals: dict[int, list[float]] = {}
        for f in dict.fromkeys(pick):
            img = np.clip(frames[f - first], 0.0, 1.0)[None].astype(np.float32)
            # Raw DA V2 output is relative disparity: larger = nearer.
            disp = depth.postprocess(depth.infer(depth.preprocess(img)))[CH_Z_RAW]
            lo, hi = np.percentile(disp, [1, 99])
            disp = np.clip((disp - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
            for inst in self._instances:
                m = inst.masks.get(f)
                if m is None or not m.any():
                    continue
                bm = BoxMask.from_dense(m)
                y0, x0, y1, x1 = bm.box
                core = cv2.erode(np.pad(bm.crop, 3), k3)[3:-3, 3:-3]
                sel = core > 0 if core.any() else bm.crop > 0
                vals.setdefault(inst.track_id, []).append(float(np.median(disp[y0:y1, x0:x1][sel])))
        del depth
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        near = {t: float(np.mean(v)) for t, v in vals.items()}
        ranked = [
            f"{i.label}#{i.track_id}={near[i.track_id]:.2f}"
            for i in sorted(self._instances, key=lambda i: -near.get(i.track_id, 0.0))
            if i.track_id in near
        ]
        more = f" ... (+{len(ranked) - 12} more)" if len(ranked) > 12 else ""
        _log.info("SAM3 matte: depth order (near -> far): %s%s", ", ".join(ranked[:12]), more)
        return near

    def run_shot(
        self,
        reader: Any,
        frame_range: tuple[int, int],
    ) -> dict[int, dict[str, np.ndarray]]:
        first, last = frame_range
        n_frames = last - first + 1
        frames = np.stack([reader.read_frame(f)[0] for f in range(first, last + 1)], axis=0)
        plate_h, plate_w = int(frames.shape[1]), int(frames.shape[2])
        self._plate_shape = (plate_h, plate_w)

        seed_local = _pick_seed_frame(n_frames, self.params["sample_frame"])
        self._n_frames = n_frames
        self._crowd_warning, self._crowd_dropped, self._reseeded = "", [], ""

        concepts = [str(c) for c in self.params["concepts"]]
        # Box crops (test fakes and older overrides return dense masks).
        self._reader, self._first = reader, first
        self._plate_shape = (plate_h, plate_w)
        on_plate = callable(getattr(reader, "read_frame_full_res", None)) and (
            str(self.params.get("small_objects", "auto")).lower() != "off"
        )
        self._det_hw = self._full_hw() if on_plate else (plate_h, plate_w)
        detector, why = self._resolve_detector()
        self.detector_used, self.detector_reason = detector, why
        use31 = detector == "sam3.1"
        if concepts:
            _log.info("SAM3 matte: detector %s (%s).", "SAM 3.1" if use31 else "SAM 3", why)
        seeds = [] if use31 else self._detect_frame(frames, seed_local, concepts)
        cap = int(self.params.get("crowd_cap", 0) or 0)
        if cap > 0 and len(seeds) > cap:
            # Track only the biggest: a crowd costs tracker time per object.
            keep = sorted(seeds, key=lambda s: (-float(s[2].sum()), s[0]))[:cap]
            ids = {s[0] for s in keep}
            self._crowd_dropped = [crypto_name(s[1], s[0]) for s in seeds if s[0] not in ids]
            self._crowd_warning = (
                f"crowd: {len(seeds)} objects on the seed frame, tracked the {cap} biggest "
                f"(crowd_cap); dropped {len(seeds) - cap}"
            )
            _log.warning("SAM3 matte: %s.", self._crowd_warning)
            seeds = [s for s in seeds if s[0] in ids]

        # Pre-flight host-RAM check (fail fast, before the minutes-long track).
        # Peak host RAM is dominated by holding every instance's whole-clip mask
        # stack at once (here in _instances, then again in emit_artifacts) — so
        # ~2x the uint8 footprint. We know the instance count now, right after
        # detection, so abort at second 0 with a clear reason instead of dying
        # on a raw MemoryError after the GPU has churned for minutes.
        n_clicks = sum(
            1
            for s in (self.params.get("prompt_instances") or [])
            if (s.get("points") or s.get("box"))
        )
        n_inst_est = len(seeds) + n_clicks
        # Masks are kept as box crops (uint8): budget each object at 4x its
        # seed box (it moves / turns), clicks at a quarter of the plate.
        plate_px = plate_h * plate_w
        per_frame_bytes = (
            sum(
                min(plate_px, 4 * int(np.prod(np.subtract(m.box[2:], m.box[:2]))))
                for _t, _l, m in seeds
            )
            + n_clicks * plate_px // 4
        )
        peak_bytes = n_frames * per_frame_bytes
        if n_inst_est:
            _log.info(
                "SAM3 matte: %d instance(s), %dx%d, %d frames -> ~%.1f GiB peak host RAM",
                n_inst_est,
                plate_w,
                plate_h,
                n_frames,
                peak_bytes / 2**30,
            )
        avail = _available_ram_bytes()
        if avail is not None and peak_bytes > 0.9 * avail:
            raise MemoryError(_mask_ram_message(n_inst_est, n_frames, plate_h, plate_w, peak_bytes))

        # --- Everything to track: concept seeds + user clicks -------------
        # Size floor: `_size_ok` (box height with tiles on, area fraction off).
        area_floor = None

        def seed_objs(found: list[Any], at: int | None = None) -> list[dict[str, Any]]:
            seed_at = seed_local if at is None else at
            out: list[dict[str, Any]] = []
            for track_id, label, seed_mask in found:
                if seed_mask.shape != (plate_h, plate_w):
                    raise ValueError(
                        f"Seed mask for track {track_id} has shape {seed_mask.shape}, "
                        f"expected plate shape {(plate_h, plate_w)}"
                    )
                out.append(
                    {
                        "obj_id": track_id,
                        "label": label,
                        "seed_local": seed_at,
                        "mask": seed_mask,
                        "priority": 0,
                    }
                )
            return out

        objs: list[dict[str, Any]] = seed_objs(seeds)

        # Interactive click prompts (click-to-mask). Coordinates are rescaled
        # from the resolution they were captured at (`ref_size`) to the frames
        # this pass sees, so proxy mode doesn't shift the clicks. Track ids
        # live in a 1000+ block so they never collide with detector ids.
        next_click_id = 1001
        self._click_slots = {}
        for idx, spec in enumerate(self.params.get("prompt_instances") or []):
            name = str(spec.get("name") or f"click_{idx + 1}")
            seed_plate = int(spec.get("seed_frame", first))
            seed_local_i = min(max(seed_plate - first, 0), n_frames - 1)
            if not first <= seed_plate <= last:
                _log.warning(
                    "SAM3 matte: '%s' was drawn on frame %d, outside this run (%d-%d): seeded on "
                    "frame %d instead, with points made for another image - check its mask",
                    name,
                    seed_plate,
                    first,
                    last,
                    first + seed_local_i,
                )
            ref = spec.get("ref_size") or None
            sx = plate_w / float(ref[0]) if ref and float(ref[0]) > 0 else 1.0
            sy = plate_h / float(ref[1]) if ref and float(ref[1]) > 0 else 1.0
            raw_pts = spec.get("points") or []
            pts = [[float(p[0]) * sx, float(p[1]) * sy] for p in raw_pts]
            lbls = [int(p[2]) for p in raw_pts]
            raw_box = spec.get("box")
            box = (
                [
                    float(raw_box[0]) * sx,
                    float(raw_box[1]) * sy,
                    float(raw_box[2]) * sx,
                    float(raw_box[3]) * sy,
                ]
                if raw_box
                else None
            )
            if not pts and box is None:
                continue
            obj: dict[str, Any] = {
                "obj_id": next_click_id,
                "label": name,
                "seed_local": seed_local_i,
                "points": pts or None,
                "labels": lbls or None,
                "box": box,
                "priority": 1,
            }
            # A click on a small subject: segment it inside a zoomed window
            # around the click and seed the tracker with that mask (on the
            # full frame SAM sees a 40 px person at 4K as 10 px).
            if self._tile_grid(plate_h, plate_w) > 1 or self._tile_grid(*self._full_hw()) > 1:
                zoomed = self._zoom_on_plate(frames, seed_local_i, pts, lbls, box)
                if zoomed is not None:
                    obj.update(mask=zoomed, points=None, labels=None, box=None)
                    _log.info(
                        "SAM3 matte: click '%s' segmented in a zoomed window (%d px tall).",
                        name,
                        zoomed.height,
                    )
            slot = str(spec.get("slot") or "").lower()
            if slot in ("r", "g", "b", "a"):
                self._click_slots[next_click_id] = slot
            objs.append(obj)
            next_click_id += 1

        self._instances = []
        self._priority = {}
        self._parent = {}
        self._track_objects(frames, objs, first, area_floor)
        if use31 and concepts:
            try:
                if str(self.params.get("small_objects", "auto")).lower() == "off":
                    if str(self.params.get("sam31_tiles", "off")).lower() == "on":
                        _log.warning(
                            "Crowd mode (sam31_tiles on) needs small objects Auto or Max; "
                            "small objects is Off for this shot, so crowd mode is ignored."
                        )
                    self._add_sam31(frames, concepts, seed_local, first)
                else:
                    self._add_sam31_small(frames, concepts, seed_local, first)
            except RuntimeError as e:
                if str(self.params.get("detector", "auto")).lower() != "auto":
                    raise
                # "auto" promised a result: redo the concepts with SAM 3.
                _log.warning("SAM 3.1 failed, using SAM 3 for this shot: %s", str(e)[:1500])
                use31 = False
                self.detector_used = "sam3"
                self.detector_reason, self.detector_fallback = sam31_failure(str(e))
                fallback = seed_objs(self._detect_frame(frames, seed_local, concepts))
                if fallback:
                    self._track_objects(frames, fallback, first, area_floor)

        # --- Empty seed frame: look on other frames -----------------------
        found_any = any(self._priority.get(i.track_id, 0) == 0 for i in self._instances)
        if concepts and not found_any and bool(self.params.get("reseed_empty", True)):
            for alt in reseed_frames(n_frames, seed_local):
                if use31:
                    try:
                        if str(self.params.get("small_objects", "auto")).lower() == "off":
                            self._add_sam31(frames, concepts, alt, first)
                        else:
                            self._add_sam31_small(frames, concepts, alt, first)
                    except RuntimeError as e:
                        _log.warning("SAM 3.1 re-seed on frame %d failed: %s", first + alt, e)
                        continue
                else:
                    more = seed_objs(self._detect_frame(frames, alt, concepts), alt)
                    if more:
                        self._track_objects(frames, more, first, area_floor)
                if any(self._priority.get(i.track_id, 0) == 0 for i in self._instances):
                    self._reseeded = (
                        f"seed frame {first + seed_local} showed none of {concepts}: "
                        f"re-seeded on frame {first + alt}"
                    )
                    _log.warning("SAM3 matte: %s.", self._reseeded)
                    seed_local = alt
                    break
            else:
                _log.warning(
                    "SAM3 matte: none of %s found on the seed frame or on frames %s: "
                    "no objects for this range.",
                    concepts,
                    [first + a for a in reseed_frames(n_frames, seed_local)],
                )

        # --- Re-detection: objects that enter later / the tracker lost ---
        stride = self.params.get("redetect_stride")
        if stride and concepts and not use31:
            self._redetect(frames, concepts, int(stride), seed_local, first, area_floor)
        if self._user_concepts:
            _warn_unmatched_concepts(concepts, {i.label for i in self._instances})
        self._apply_crowd_cap(n_frames)

        # --- One owner per pixel -------------------------------------------
        if bool(self.params.get("exclusive_masks", True)) and len(self._instances) > 1:
            contain = float(self.params.get("part_containment", 0.7) or 0.0)
            is_part = _part_label_test(self.params.get("part_labels", "auto"))
            self._instances = _dedupe_instances(
                self._instances,
                self._priority,
                float(self.params.get("duplicate_iou", 0.85)),
                is_part if contain > 0 else None,
            )
            if contain > 0:
                self._parent.update(_clip_parents(self._instances, self._parent, contain, is_part))
            live = {i.track_id for i in self._instances}
            self._parent = {c: p for c, p in self._parent.items() if c in live and p in live}
            for c, p in self._parent.items():
                _log.info("SAM3 matte: track %d is a part of track %d.", c, p)
            self._nearness = (
                self._depth_nearness(frames, first)
                if str(self.params.get("layer_order", "depth")) == "depth"
                else {}
            )
            _make_exclusive(self._instances, self._priority, self._parent, self._nearness)
            gap = self.params.get("seam_close_px", "auto")
            gap_px = (
                max(2, round(0.004 * max(plate_h, plate_w))) if str(gap) == "auto" else int(gap)
            )
            if gap_px > 0:
                # A whole and its parts overlap by design: close seams between
                # wholes/independent objects, then between sibling parts.
                _close_seams([i for i in self._instances if i.track_id not in self._parent], gap_px)
                for p in set(self._parent.values()):
                    sibs = [i for i in self._instances if self._parent.get(i.track_id) == p]
                    if len(sibs) > 1:
                        _close_seams(sibs, gap_px)
            _union_parts(self._instances, self._parent)
            for inst in [i for i in self._instances if not any(m.any() for m in i.masks.values())]:
                _log.info(
                    "SAM3 matte: '%s' (track %d) lies entirely under higher-priority objects - dropped.",
                    inst.label,
                    inst.track_id,
                )
            self._instances = [i for i in self._instances if any(m.any() for m in i.masks.values())]
            live = {i.track_id for i in self._instances}
            self._parent = {c: p for c, p in self._parent.items() if c in live and p in live}
        self._layer = {
            inst.track_id: rank
            for rank, inst in enumerate(
                _layer_order(self._instances, self._priority, self._nearness)
            )
        }
        click_labels = list(
            dict.fromkeys(i.label for i in self._instances if self._priority.get(i.track_id) == 1)
        )

        # Union by label into per-frame channels: text concepts first, then
        # click names (deduped — a click named like a concept unions with it).
        per_frame: dict[int, dict[str, np.ndarray]] = {first + i: {} for i in range(n_frames)}
        concepts_found: set[str] = set()
        for concept in dict.fromkeys([*concepts, *click_labels]):
            # OR across all instances of this concept, per frame.
            any_nonzero = False
            for f in range(first, last + 1):
                union = np.zeros((plate_h, plate_w), dtype=np.float32)
                for inst in self._instances:
                    if inst.label != concept:
                        continue
                    m = inst.masks.get(f)
                    if m is not None:
                        paint_max(union, BoxMask.from_dense(m), 1.0)
                if union.any():
                    any_nonzero = True
                    per_frame[f][mask_channel(concept)] = union
            if any_nonzero:
                concepts_found.add(concept)
        # If a concept produced no mask on any frame, emit nothing for it
        # (we don't want zero-valued `mask.sky` layers when there's no sky).
        self._concepts_found = sorted(concepts_found)

        # Build the light Instance objects and rank them.
        rank_weights = RankWeights(**self.params["ranking"])
        overrides = self._hero_overrides(first, plate_h, plate_w, seed_local)
        # A click object the user gave a slot to (GUI Masks tab).
        live = {i.track_id for i in self._instances}
        taken: set[str] = {str(o.slot) for o in overrides}
        for tid, slot in self._click_slots.items():
            if tid in live and slot not in taken:
                overrides.append(HeroOverride(track_id=tid, slot=slot))  # type: ignore[arg-type]
                taken.add(slot)
        ranked_input = [
            self._to_rank_instance(inst, n_frames, plate_h, plate_w, first)
            for inst in self._instances
        ]
        for_slots = ranked_input
        if not self.params.get("scenery_slots", True):
            subjects = [i for i in ranked_input if not i.scenery]
            for_slots = subjects or ranked_input
        self._heroes = rank_and_assign(
            for_slots,
            rank_weights,
            n_clip_frames=n_frames,
            max_heroes=int(self.params["max_heroes"]),
            overrides=overrides,
            order=str(self.params.get("hero_order", "score") or "score").lower(),
        )
        self._n_frames = n_frames
        for h in self._heroes:
            _log.info(
                "SAM3 matte: slot %s = %s (%s), mean coverage %.2f%% of frame.",
                h.slot,
                crypto_name(h.label, h.track_id),
                crypto_hex(h.label, h.track_id),
                100.0 * mean_coverage(h.instance, n_frames),
            )
        hero_ids = {h.track_id for h in self._heroes}
        held = [i for i in ranked_input if i.scenery and i.track_id not in hero_ids]
        if held and (
            len(self._heroes) == int(self.params["max_heroes"]) or for_slots is not ranked_input
        ):
            _log.info(
                "SAM3 matte: %d scenery track(s) kept out of the hero slots (%s); "
                "they keep their mask.<label> channel and Cryptomatte id.",
                len(held),
                ", ".join(f"{i.label}_{i.track_id}" for i in held),
            )
        return per_frame

    def _apply_crowd_cap(self, n_frames: int) -> None:
        """`crowd_warn_above` / `crowd_cap` on the detected objects (user
        clicks always stay and never count)."""
        det = [i for i in self._instances if self._priority.get(i.track_id, 0) == 0]
        warn_n = int(self.params.get("crowd_warn_above", 0) or 0)
        cap = int(self.params.get("crowd_cap", 0) or 0)

        def cover(inst: _DetectedInstance) -> float:
            tot = sum(_area_fraction(m) for m in inst.masks.values() if m is not None)
            return tot / max(n_frames, 1)

        if cap > 0 and len(det) > cap:
            ranked = sorted(det, key=lambda i: (-cover(i), i.track_id))
            drop = {i.track_id for i in ranked[cap:]}
            self._crowd_dropped += [crypto_name(i.label, i.track_id) for i in ranked[cap:]]
            self._instances = [i for i in self._instances if i.track_id not in drop]
            self._crowd_warning = (
                f"crowd: {len(det)} objects found, kept the {cap} biggest (crowd_cap); "
                f"dropped {len(drop)}"
            )
            _log.warning("SAM3 matte: %s: %s.", self._crowd_warning, ", ".join(self._crowd_dropped))
        elif warn_n > 0 and len(det) > warn_n:
            self._crowd_warning = (
                f"crowd: {len(det)} objects (more than {warn_n}): the matte refiners take "
                f"much longer; set crowd_cap to keep only the biggest"
            )
            _log.warning("SAM3 matte: %s.", self._crowd_warning)

    def _hero_overrides(
        self, first: int, plate_h: int, plate_w: int, seed_local: int
    ) -> list[HeroOverride]:
        """The `heroes` param as slot overrides: by track id, by Cryptomatte
        name, or by a box drawn on a frame. An entry that names nothing in
        this run is logged and skipped."""
        out: list[HeroOverride] = []
        taken: set[str] = set()
        live = {i.track_id: i for i in self._instances}
        by_name = {crypto_name(i.label, i.track_id): i.track_id for i in self._instances}
        for h in self.params.get("heroes") or []:
            slot = str(h.get("slot", "")).lower()
            if slot not in SLOT_ORDER or slot in taken:
                continue
            tid: int | None = None
            if "track_id" in h:
                tid = int(h["track_id"])
            elif h.get("name"):
                tid = by_name.get(str(h["name"]))
            elif h.get("box"):
                f = int(h.get("frame", first + seed_local))
                ref = h.get("ref_size") or None
                sx = plate_w / float(ref[0]) if ref and float(ref[0]) > 0 else 1.0
                sy = plate_h / float(ref[1]) if ref and float(ref[1]) > 0 else 1.0
                b = h["box"]
                box = (float(b[0]) * sx, float(b[1]) * sy, float(b[2]) * sx, float(b[3]) * sy)
                tid = box_owner(list(live.values()), f, box)
            if tid is None or tid not in live:
                _log.warning(
                    "SAM3 matte: hero %s for slot %s matches no object - skipped.", h, slot
                )
                continue
            out.append(HeroOverride(track_id=tid, slot=slot))  # type: ignore[arg-type]
            taken.add(slot)
        return out

    def _to_rank_instance(
        self,
        inst: _DetectedInstance,
        n_frames: int,
        plate_h: int,
        plate_w: int,
        first_frame: int,
    ) -> Instance:
        """Reduce per-frame masks (+ optional flow) into rank-friendly scalars."""
        plate_area = float(plate_h * plate_w)
        plate_diag = math.hypot(plate_h, plate_w)

        # Area fraction: mean over frames present.
        area_fractions: list[float] = []
        centralities: list[float] = []
        motion_energies: list[float] = []
        for f, mask in inst.masks.items():
            bm = BoxMask.from_dense(mask)
            s = float(bm.sum())
            if s <= 0.0:
                continue
            area_fractions.append(s / plate_area)
            # Centroid -> distance from center -> 1 - (d / half_diag) clipped.
            ys, xs = np.nonzero(bm.crop)
            if ys.size:
                cy = float(ys.mean()) + bm.y0
                cx = float(xs.mean()) + bm.x0
                dx = cx - plate_w / 2.0
                dy = cy - plate_h / 2.0
                d = math.hypot(dx, dy)
                centralities.append(max(0.0, 1.0 - d / (plate_diag / 2.0)))
            # Motion energy from forward_flow[f] if available.
            fwd = self._forward_flow.get(f)
            if fwd is not None and fwd.shape[-2:] == (plate_h, plate_w):
                y0, x0, y1, x1 = bm.box
                mag = np.sqrt(fwd[0, y0:y1, x0:x1] ** 2 + fwd[1, y0:y1, x0:x1] ** 2)
                masked = mag[bm.crop > 0]
                if masked.size:
                    motion_energies.append(float(masked.mean()) / max(plate_diag, 1.0))

        return Instance(
            track_id=inst.track_id,
            label=inst.label,
            frames=sorted(f for f, m in inst.masks.items() if m.any()),
            area_fraction=_mean_or_zero(area_fractions),
            centrality=_mean_or_zero(centralities),
            motion_energy=_mean_or_zero(motion_energies),
            user_priority=0.0,
            scenery=(
                self._is_scenery(inst.track_id, inst.label)
                if self.params.get("scenery_slots", True)
                else self._gets_no_slot(inst.track_id, inst.label)
            ),
        )

    def _is_scenery(self, track_id: int, label: str) -> bool:
        """Scenery = a `scenery_labels` label that is NOT a user click."""
        if self._priority.get(track_id) == 1:
            return False
        return _scenery_label_test(self.params.get("scenery_labels", "auto"))(label)

    def _gets_no_slot(self, track_id: int, label: str) -> bool:
        """`scenery_slots` off: scenery by its whole name (a "rock climber" is
        a subject), not a user click, nor a part of something that is no
        scenery (the window of a car)."""
        if self._priority.get(track_id) == 1:
            return False
        spec = self.params.get("scenery_labels", "auto")
        is_scenery = is_only_scenery if spec == "auto" else _scenery_label_test(spec)
        whole = self._parent.get(track_id)
        if whole is not None:
            names = [i.label for i in self._instances if i.track_id == whole]
            if names and not is_scenery(names[0]):
                return False
        return is_scenery(label)

    # ------------------------------------------------------------------
    # Artifact emission
    # ------------------------------------------------------------------

    def report_fields(self) -> dict[str, Any]:
        """Run report: the detector that ran, every object (id, name, frames,
        area per frame), concepts that matched nothing."""
        objects: list[dict[str, Any]] = []
        for inst in self._instances:
            fr = sorted(inst.masks)
            if not fr:
                continue
            area: list[float | None] = []
            for f in range(fr[0], fr[-1] + 1):
                m = inst.masks.get(f)
                area.append(None if m is None else _area_fraction(m))
            objects.append(
                {
                    "id": int(inst.track_id),
                    "name": str(inst.label),
                    "frames": [fr[0], fr[-1]],
                    "frames_present": len(fr),
                    "area": area,
                    "parent": self._parent.get(inst.track_id),
                    "from_click": self._priority.get(inst.track_id) == 1,
                    "front_to_back": self._layer.get(inst.track_id),
                    "scenery": self._is_scenery(inst.track_id, inst.label),
                }
            )
        concepts = [str(c) for c in (self.params.get("concepts") or [])]
        found = {i.label for i in self._instances}
        slots = self.slot_table()
        slot_of = {int(r["id"]): r["slot"] for r in slots}
        for o in objects:
            o["crypto_name"] = crypto_name(o["name"], int(o["id"]))
            o["crypto_id"] = crypto_hex(o["name"], int(o["id"]))
            known = [a for a in o["area"] if a is not None]
            o["mean_area"] = round(sum(known) / max(self._n_frames, 1), 6)
            if int(o["id"]) in slot_of:
                o["slot"] = slot_of[int(o["id"])]
        extra: dict[str, Any] = {"concepts": concepts, "slots": slots}
        if self._crowd_mode:
            extra["crowd_mode"] = dict(self._crowd_mode)
        if self._crowd_dropped:
            extra["crowd_dropped"] = list(self._crowd_dropped)
        out: dict[str, Any] = {
            "engine": self.detector_used,
            "engine_reason": self.detector_reason,
            "objects": objects,
            "metrics": {"matte.objects": len(objects)},
            "extra": extra,
        }
        warnings: list[str] = []
        if self._crowd_mode:
            warnings.append("Crowd mode (SAM 3.1 tiles): " + str(self._crowd_mode["line"]))
        if self._crowd_warning:
            warnings.append(self._crowd_warning)
        if self._reseeded:
            warnings.append(self._reseeded)
        if warnings:
            out["warnings"] = warnings
        if self.detector_fallback:
            out["fallbacks"] = [
                {"wanted": "sam3.1", "used": "sam3", "reason": self.detector_fallback}
            ]
        if self._user_concepts:
            out["needs_human"] = [
                {
                    "source": "",
                    "kind": "concept_not_found",
                    "reason": f"concept {c!r} matched no object: no mask for it",
                }
                for c in concepts
                if c not in found
            ]
        return out

    def slot_table(self) -> list[dict[str, Any]]:
        """Hero slot -> object: Cryptomatte name and id, mean coverage of the
        frame over the shot, frames present (run report `extra.slots`)."""
        return [
            {
                "slot": h.slot,
                "id": int(h.track_id),
                "label": h.label,
                "crypto_name": crypto_name(h.label, h.track_id),
                "crypto_id": crypto_hex(h.label, h.track_id),
                "mean_area": round(mean_coverage(h.instance, self._n_frames), 6),
                "frames_present": len(h.instance.frames),
            }
            for h in self._heroes
        ]

    def emit_artifacts(self) -> dict[str, dict[int, Any]]:
        if not self._instances and not self._heroes:
            return {}
        # sam3_hard_masks — stash as a single dict value under frame key 0
        # (the artifact is shot-level, not per-frame). Value is
        # {track_id: {"label": str, "stack": (T, H, W)}} — the shape
        # CorridorKey will consume (design §21.8).
        plate_h, plate_w = self._plate_shape
        hard_masks: dict[int, dict[str, Any]] = {}
        try:
            for inst in self._instances:
                frames_sorted = sorted(inst.masks)
                if not frames_sorted:
                    continue
                # A LazyStack over the instance's own box crops: no second
                # copy. Consumers get dense (T, H, W) uint8 via np.asarray()
                # one track at a time, or the crops via `stack.box(k)`.
                stack = LazyStack([inst.masks[f] for f in frames_sorted], (plate_h, plate_w))
                hard_masks[inst.track_id] = {
                    "label": inst.label,
                    "frames": frames_sorted,
                    "stack": stack,
                    # Depth rank (0 = front): who owns a shared seam.
                    "layer": self._layer.get(inst.track_id, len(hard_masks)),
                    # Whole this track is a part of (None = independent).
                    "parent": self._parent.get(inst.track_id),
                    # Scenery (sky, building, …): refiners keep SAM's edge
                    # and never grow another object's crop to take it in.
                    "scenery": self._is_scenery(inst.track_id, inst.label),
                    # Drawn by the user: always cut out of the background.
                    "from_click": self._priority.get(inst.track_id) == 1,
                }
        except MemoryError as exc:
            # The pre-flight in run_shot should catch this first, but if the
            # estimate was optimistic, surface the same actionable guidance
            # instead of a raw traceback.
            n = len(self._instances)
            n_frames = max((len(i.masks) for i in self._instances), default=0)
            peak = 2 * n * n_frames * plate_h * plate_w
            raise MemoryError(_mask_ram_message(n, n_frames, plate_h, plate_w, peak)) from exc

        # sam3_instances — the ranked+slotted hero list, as serializable dicts
        # so downstream consumers don't have to import rank.py just to unpack.
        hero_dicts: list[dict[str, Any]] = []
        for h in self._heroes:
            hero_dicts.append(
                {
                    "track_id": h.track_id,
                    "slot": h.slot,
                    "label": h.label,
                    "score": h.score,
                    # Reference the frames where the instance is present so
                    # the refiner can skip empty frames cheaply.
                    "frames": list(h.instance.frames),
                    # Slot -> Cryptomatte table (sidecar header + run report).
                    "crypto_name": crypto_name(h.label, h.track_id),
                    "crypto_id": crypto_hex(h.label, h.track_id),
                    "mean_area": round(mean_coverage(h.instance, self._n_frames), 6),
                }
            )

        # Pick any frame key (artifact is shot-level).
        any_frame = 0
        for inst in self._instances:
            if inst.masks:
                any_frame = next(iter(inst.masks))
                break

        return {
            "sam3_hard_masks": {any_frame: hard_masks},
            "sam3_instances": {any_frame: hero_dicts},
            "matte_concepts": {any_frame: list(self._concepts_found)},
        }


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _clip_iou(a: _DetectedInstance, b: _DetectedInstance, step: int = 4) -> float:
    inter = union = 0.0
    for f in sorted(set(a.masks) | set(b.masks))[::step]:
        ma, mb = a.masks.get(f), b.masks.get(f)
        if ma is None or mb is None:
            only = ma if ma is not None else mb
            union += float(only.sum()) if only is not None else 0.0
            continue
        ba, bb = BoxMask.from_dense(ma), BoxMask.from_dense(mb)
        i = inter_area(ba, bb)
        inter += i
        union += ba.sum() + bb.sum() - i
    return inter / union if union > 0 else 0.0


def _dedupe_instances(
    instances: list[_DetectedInstance],
    priority: dict[int, int],
    iou_thr: float,
    is_part: Callable[[str], bool] | None = None,
) -> list[_DetectedInstance]:
    """Drop tracks that are the same object tracked twice (clip IoU above
    `iou_thr`): the user's click wins over the detector, else the first.
    A part and a non-part ("hand" / "person") are never duplicates: with only
    an arm in frame they are nearly the same pixels, and both were asked for."""

    def same(a: _DetectedInstance, b: _DetectedInstance) -> bool:
        if is_part is not None and is_part(a.label) != is_part(b.label):
            return False
        return _clip_iou(a, b) > iou_thr

    keep: list[_DetectedInstance] = []
    for inst in sorted(instances, key=lambda i: (-priority.get(i.track_id, 0), i.track_id)):
        dup = next((k for k in keep if same(inst, k)), None)
        if dup is not None:
            _log.info(
                "SAM3 matte: '%s' (track %d) duplicates '%s' (track %d) - kept one.",
                inst.label,
                inst.track_id,
                dup.label,
                dup.track_id,
            )
            continue
        keep.append(inst)
    order = {i.track_id: n for n, i in enumerate(instances)}
    return sorted(keep, key=lambda i: order[i.track_id])


#: Nearness (0 = far, 1 = near) is compared in steps this wide: closer
#: than this is "the same depth" and the area rule decides.
_NEARNESS_STEP = 0.08


def _layer_order(
    instances: list[_DetectedInstance],
    priority: dict[int, int],
    nearness: dict[int, float] | None = None,
) -> list[_DetectedInstance]:
    """Front-to-back order: user clicks first, then the NEARER object (when
    `nearness` is known: per-object median monocular depth), then the
    smaller object (clip-mean area: what is held or in front - a rifle over
    the person), then the lower track id. Clip-level values keep the order
    stable over time, so seams don't flicker."""
    near = nearness or {}

    def mean_area(i: _DetectedInstance) -> float:
        areas = [float(m.sum()) for m in i.masks.values() if m.any()]
        return sum(areas) / len(areas) if areas else 0.0

    return sorted(
        instances,
        key=lambda i: (
            -priority.get(i.track_id, 0),
            -round(near.get(i.track_id, 0.0) / _NEARNESS_STEP),
            mean_area(i),
            i.track_id,
        ),
    )


def _close_seams(instances: list[_DetectedInstance], gap_px: int) -> None:
    """Fill the thin unowned line SAM leaves where two objects touch, in
    place. A free pixel within reach of at least two DIFFERENT objects goes
    to the nearest one. Concavities of a single object (the gap between an
    arm and the body) are left alone - only contact lines.

    Each object reaches `gap_px` at most, and 6% of its own box height: in
    a crowd, 16 px of sand between two 80 px people at 4K is real ground,
    not a contact line (it came out as triangular sand shards)."""
    import cv2

    kernels: dict[int, np.ndarray] = {}

    def kernel(g: int) -> np.ndarray:
        if g not in kernels:
            kernels[g] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1))
        return kernels[g]

    frames = sorted({f for i in instances for f in i.masks})
    for f in frames:
        present = [i for i in instances if f in i.masks and i.masks[f].any()]
        if len(present) < 2:
            continue
        # Only objects whose boxes come within the gap can share a seam:
        # work cluster by cluster, inside the cluster's window (a crowd of
        # 200 people is 200 small windows, not 200 full-frame transforms).
        boxes = [BoxMask.from_dense(i.masks[f]) for i in present]
        for cl in _touch_clusters(boxes, 2 * gap_px + 1):
            if len(cl) < 2:
                continue
            shape = boxes[cl[0]].shape
            wy0, wx0, wy1, wx1 = union_box([boxes[j] for j in cl], gap_px + 1, shape) or (
                0,
                0,
                *shape,
            )
            bins = [boxes[j].window(wy0, wx0, wy1, wx1) for j in cl]
            taken = np.zeros(bins[0].shape, dtype=bool)
            near = np.zeros(bins[0].shape, dtype=np.uint8)
            for j, b in zip(cl, bins, strict=True):
                g = min(gap_px, max(1, round(0.06 * boxes[j].height)))
                taken |= b > 0
                near += (cv2.dilate(b, kernel(g)) > 0).astype(np.uint8)
            gap = (near >= 2) & ~taken
            if not gap.any():
                continue
            dist = np.stack([cv2.distanceTransform(1 - b, cv2.DIST_L2, 3) for b in bins], axis=0)
            owner = np.argmin(dist, axis=0)
            ys, xs = np.nonzero(gap)
            for j, b in zip(cl, bins, strict=True):
                sel = owner[ys, xs] == cl.index(j)
                if sel.any():
                    b = b.copy()
                    b[ys[sel], xs[sel]] = 1
                    present[j].masks[f] = BoxMask.from_crop(shape, wy0, wx0, b)


def _make_exclusive(
    instances: list[_DetectedInstance],
    priority: dict[int, int],
    parent: dict[int, int] | None = None,
    nearness: dict[int, float] | None = None,
) -> None:
    """Give every contested pixel to ONE instance, in place, in
    `_layer_order` (the front object owns the overlap). A whole and its own
    parts (`parent`: part -> whole) do not contest each other."""
    parent = parent or {}
    order = _layer_order(instances, priority, nearness)
    frames = sorted({f for i in instances for f in i.masks})
    for f in frames:
        present = [i for i in order if f in i.masks and i.masks[f].any()]
        if len(present) < 2:
            continue
        shape = BoxMask.from_dense(present[0].masks[f]).shape
        if not parent:
            taken = np.zeros(shape, dtype=np.uint8)
            for inst in present:
                bm = BoxMask.from_dense(inst.masks[f])
                y0, x0, y1, x1 = bm.box
                inst.masks[f] = BoxMask.from_crop(
                    shape, y0, x0, bm.crop & (1 - taken[y0:y1, x0:x1])
                )
                np.maximum(taken[y0:y1, x0:x1], bm.crop, out=taken[y0:y1, x0:x1])
            continue
        claimed: list[tuple[int, BoxMask]] = []
        for inst in present:
            bm = BoxMask.from_dense(inst.masks[f])
            y0, x0, y1, x1 = bm.box
            blocked = np.zeros(bm.crop.shape, dtype=np.uint8)
            for tid, om in claimed:
                if parent.get(inst.track_id) == tid or parent.get(tid) == inst.track_id:
                    continue
                if boxes_touch(om, bm):
                    blocked |= om.window(y0, x0, y1, x1)
            inst.masks[f] = BoxMask.from_crop(shape, y0, x0, bm.crop & (1 - blocked))
            claimed.append((inst.track_id, bm))


#: Labels that name a PART of something else. A label is part-like when any
#: of its words is here ("leather jacket", "front wheel").
_PART_WORDS = frozenset(
    [
        "hair",
        "head",
        "face",
        "eye",
        "eyes",
        "mouth",
        "nose",
        "ear",
        "ears",
        "beard",
        "neck",
        "hand",
        "hands",
        "arm",
        "arms",
        "leg",
        "legs",
        "foot",
        "feet",
        "finger",
        "fingers",
        "skin",
        "torso",
        "jacket",
        "coat",
        "shirt",
        "t-shirt",
        "tshirt",
        "top",
        "sweater",
        "hoodie",
        "vest",
        "dress",
        "skirt",
        "trousers",
        "pants",
        "jeans",
        "shorts",
        "shoe",
        "shoes",
        "boot",
        "boots",
        "sneaker",
        "sneakers",
        "sock",
        "socks",
        "glove",
        "gloves",
        "hat",
        "cap",
        "helmet",
        "hood",
        "scarf",
        "tie",
        "belt",
        "bag",
        "backpack",
        "glasses",
        "sunglasses",
        "goggles",
        "headphones",
        "earphones",
        "mask",
        "sleeve",
        "sleeves",
        "collar",
        "pocket",
        "strap",
        "watch",
        "bracelet",
        "necklace",
        "earring",
        "wheel",
        "wheels",
        "tire",
        "tires",
        "tyre",
        "tyres",
        "window",
        "windows",
        "windshield",
        "windscreen",
        "door",
        "doors",
        "headlight",
        "headlights",
        "taillight",
        "bumper",
        "hood",
        "mirror",
        "roof",
        "licence",
        "license",
        "plate",
        "grille",
        "handle",
    ]
)


def _part_label_test(spec: Any) -> Callable[[str], bool]:
    if isinstance(spec, (list, tuple, set)):
        allowed = {str(s).strip().lower() for s in spec}
        return lambda label: label.strip().lower() in allowed
    return lambda label: any(
        w in _PART_WORDS for w in label.lower().replace("-", " ").replace("_", " ").split()
    )


def _scenery_label_test(spec: Any) -> Callable[[str], bool]:
    """`scenery_labels`: "auto" = rank.is_scenery_label, or an explicit list."""
    if isinstance(spec, (list, tuple, set)):
        allowed = {str(x).strip().lower() for x in spec}
        return lambda label: label.strip().lower() in allowed
    return is_scenery_label


def _seed_parents(
    objs: list[dict[str, Any]], contain: float, is_part: Callable[[str], bool]
) -> dict[int, int]:
    """Part -> whole on the seed frame: an object whose detection mask lies at
    least `contain` inside a bigger object of another label is its part
    (the smallest such whole). Parts of parts hang on the outermost whole.
    A non-part whole may be no bigger than its part: a "person" that is only
    an arm in frame and a "hand" are the same pixels (PF0081)."""
    ms = {
        int(o["obj_id"]): (BoxMask.from_dense(o["mask"]), str(o.get("label", "")))
        for o in objs
        if o.get("mask") is not None
    }
    areas = {k: int(m.sum()) for k, (m, _) in ms.items()}
    parent: dict[int, int] = {}
    for p, (mp, lp) in ms.items():
        if areas[p] == 0 or not is_part(lp):
            continue
        best = None
        for w, (mw, lw) in ms.items():
            if w == p or lw == lp or (is_part(lw) and areas[w] <= areas[p] * 1.1):
                continue
            if float(inter_area(mp, mw)) / areas[p] >= contain and (
                best is None or areas[w] < areas[best]
            ):
                best = w
        if best is not None:
            parent[p] = best
    return _flatten_parents(parent)


def _clip_parents(
    instances: list[_DetectedInstance],
    known: dict[int, int],
    contain: float,
    is_part: Callable[[str], bool],
) -> dict[int, int]:
    """Same test over the clip (every 4th frame) for tracks that did not
    share a seed frame (re-detected later, other tracker session)."""
    found = dict(known)
    involved = set(known) | set(known.values())
    by_id = {i.track_id: i for i in instances}

    def family(w: _DetectedInstance, f: int) -> np.ndarray | None:
        # A whole's region includes its known parts: in a joint session the
        # parts OWN their pixels, so a hair track re-detected later sits on
        # the first hair track, not on the person's own mask (field report:
        # PF0100-02 hair split 50/50 with the person).
        m = w.masks.get(f)
        out = None if m is None else m > 0
        for c, pw in known.items():
            cm = by_id[c].masks.get(f) if pw == w.track_id and c in by_id else None
            if cm is not None:
                out = cm > 0 if out is None else out | (cm > 0)
        return out

    for p in instances:
        if p.track_id in involved or not is_part(p.label):
            continue
        fr = sorted(p.masks)[::4]
        ap = sum(int(p.masks[f].sum()) for f in fr)
        if ap == 0:
            continue
        best, best_area = None, 0
        for w in instances:
            if w.track_id == p.track_id or w.label == p.label or w.track_id in known:
                continue
            if not any(
                f in w.masks
                and boxes_touch(BoxMask.from_dense(p.masks[f]), BoxMask.from_dense(w.masks[f]))
                for f in fr
            ) and not any(pw == w.track_id for pw in known.values()):
                continue
            fams = {f: family(w, f) for f in fr}
            aw = sum(int(m.sum()) for m in fams.values() if m is not None)
            if is_part(w.label) and aw <= ap * 1.1:
                continue
            inter = sum(int(((p.masks[f] > 0) & m).sum()) for f, m in fams.items() if m is not None)
            if inter / ap >= contain and (best is None or aw < best_area):
                best, best_area = w.track_id, aw
        if best is not None:
            found[p.track_id] = best
    return _flatten_parents(found)


def _click_window(
    points: list[list[float]], labels: list[int], box: list[float] | None, h: int, w: int
) -> tuple[int, int, int, int] | None:
    """Square window (y0, x0, y1, x1) to segment a click in, zoomed in: 3x
    the click spread (or 1.6x the box), at least 1/8 of the long edge, at
    most half of it. None for a big object (zooming gains nothing)."""
    long_edge = max(h, w)
    if box is not None:
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        size = 1.6 * max(box[2] - box[0], box[3] - box[1])
    else:
        fg = [p for p, lb in zip(points, labels or [1] * len(points), strict=False) if lb == 1]
        fg = fg or points
        if not fg:
            return None
        xs, ys = [p[0] for p in fg], [p[1] for p in fg]
        cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
        size = 3.0 * max(max(xs) - min(xs), max(ys) - min(ys))
    if size > 0.5 * long_edge:
        return None
    s = int(max(size, long_edge / 8.0))
    sh, sw = min(s, h), min(s, w)
    y0 = int(min(max(cy - sh / 2.0, 0), h - sh))
    x0 = int(min(max(cx - sw / 2.0, 0), w - sw))
    return y0, x0, y0 + sh, x0 + sw


def _session_chunks(group: list[dict[str, Any]], max_n: int) -> list[list[dict[str, Any]]]:
    """Split a tracker group into sessions of at most `max_n` objects,
    ordered left to right by seed position so neighbours share a session.
    Clicks (no mask) go with the first chunk."""
    if max_n <= 0 or len(group) <= max_n:
        return [group]

    def cx(o: dict[str, Any]) -> float:
        m = o.get("mask")
        if m is None:
            return -1.0
        y0, x0, y1, x1 = BoxMask.from_dense(m).box
        return (x0 + x1) / 2.0

    ordered = sorted(group, key=cx)
    return [ordered[i : i + max_n] for i in range(0, len(ordered), max_n)]


def _box_or(a: Any, b: Any) -> BoxMask:
    """Union of two masks without going full-frame."""
    ba, bb = BoxMask.from_dense(a), BoxMask.from_dense(b)
    win = union_box([ba, bb], 0, ba.shape)
    if win is None:
        return ba
    y0, x0, y1, x1 = win
    return BoxMask.from_crop(ba.shape, y0, x0, ba.window(*win) | bb.window(*win))


def _touch_clusters(boxes: list[BoxMask], margin: int) -> list[list[int]]:
    """Groups of masks whose boxes come within `margin` px (union-find)."""
    root = list(range(len(boxes)))

    def find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes_touch(boxes[i], boxes[j], margin):
                root[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(boxes)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _merge_detections(
    full: list[tuple[float, BoxMask]], tiled: list[tuple[float, BoxMask]]
) -> list[tuple[float, BoxMask]]:
    """One detection per object from the full frame + its tiles.

    A full-frame mask holding two or more tile detections is a GROUP (SAM 3
    sometimes returns several distant people as one instance): drop it,
    keep the individuals. Then greedy by score: a detection overlapping an
    already kept one (IoU >= 0.5, or 80% of the smaller inside the other)
    is the same object seen twice. Without tiles: the full frame as is."""
    if not tiled:
        return list(full)
    groups = set()
    for k, (_s, fm) in enumerate(full):
        fa = fm.sum()
        inside = [
            t for _ts, t in tiled if t.sum() < 0.6 * fa and inter_area(t, fm) >= 0.8 * t.sum()
        ]
        if len(inside) >= 2:
            groups.add(k)
    cands = [d for k, d in enumerate(full) if k not in groups] + list(tiled)
    kept: list[tuple[float, BoxMask]] = []
    for score, m in sorted(cands, key=lambda d: -d[0]):
        a = m.sum()
        dup = False
        for _ks, km in kept:
            if not boxes_touch(m, km):
                continue
            i = inter_area(m, km)
            ka = km.sum()
            if i / max(a + ka - i, 1) >= 0.5 or i >= 0.8 * min(a, ka):
                dup = True
                break
        if not dup:
            kept.append((score, m))
    return kept


def _flatten_parents(parent: dict[int, int]) -> dict[int, int]:
    """One level only: a part of a part hangs on the outermost whole."""
    out: dict[int, int] = {}
    for c, p in parent.items():
        seen = {c}
        while p in parent and p not in seen:
            seen.add(p)
            p = parent[p]
        out[c] = p
    return out


def _union_parts(instances: list[_DetectedInstance], parent: dict[int, int]) -> None:
    """A whole covers its parts (in place): mask.person is the full body
    even where SAM gave a strand of hair only to the hair track."""
    by_id = {i.track_id: i for i in instances}
    for c, p in parent.items():
        ci, pi = by_id.get(c), by_id.get(p)
        if ci is None or pi is None:
            continue
        for f, m in ci.masks.items():
            if f in pi.masks:
                pi.masks[f] = ((pi.masks[f] > 0) | (m > 0)).astype(np.uint8)
            elif m.any():
                pi.masks[f] = (m > 0).astype(np.uint8)


def _pick_seed_frame(n_frames: int, sample_frame: Any) -> int:
    """Resolve the `sample_frame` param to a local index in [0, n_frames)."""
    if isinstance(sample_frame, int):
        return max(0, min(n_frames - 1, sample_frame))
    s = str(sample_frame).lower()
    if s == "first":
        return 0
    if s == "last":
        return n_frames - 1
    # "middle" and any unknown value default to middle.
    return n_frames // 2


def _yes(value: Any) -> bool:
    """A setting as a yes/no; from the command line it comes as text."""
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def sam31_no_spill(params: dict[str, Any]) -> bool:
    """`sam31_no_spill` as a yes/no: "auto" holds SAM 3.1 to the free GPU
    memory only when the detector is "auto", where SAM 3 takes over a shot
    that does not fit."""
    value = params.get("sam31_no_spill", "auto")
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "auto":
            return str(params.get("detector", "auto")).strip().lower() == "auto"
    return _yes(value)


def sam31_failure(message: str) -> tuple[str, str]:
    """(the run report's engine reason, the fallback reason) for a SAM 3.1
    run that failed and was redone with SAM 3. Out of GPU memory gets a
    plain sentence: torch's own message is long. The driver's bare "CUDA
    error: out of memory" is not torch hitting the card's limit: it could not
    get system memory (RAM + page file on Windows) for the run."""
    low = message.lower()
    if "cuda error: out of memory" in low:
        return (
            "the computer was short of memory for SAM 3.1 on this shot",
            "SAM 3.1 was refused memory by the system, most likely because the computer (not "
            "the graphics card) was running short: on Windows that is RAM + page file. SAM 3 "
            "made the mattes instead. Close programs you don't need, or let Windows manage "
            "the page file size, and run the shot again.",
        )
    if "out of memory" in low or "outofmemoryerror" in low:
        return (
            "SAM 3.1 ran out of GPU memory on this shot",
            "SAM 3.1 needs more GPU memory than the card had free for this shot (longer "
            "shots and more objects need more); SAM 3 made the mattes instead. A shorter "
            "frame range or a free card keeps SAM 3.1.",
        )
    return "SAM 3.1 failed on this shot", message[:300]


def _mean_or_zero(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _add_run_info(
    info: dict[str, Any], run: dict[str, Any], tracks: list[Any], tiles: list[Any]
) -> None:
    """Fold one SAM 3.1 worker run's crowd `run` info into the run-wide
    `info` (several runs with `sam31_seed_concepts`): sessions added up,
    worker time summed, peak kept. Sub-tiles a run split off are appended
    after the earlier runs' sub-tiles, and that run's tracks and sessions
    renumbered to match (src 0 = frames, 1..n_tiles = tiles, then sub-tiles)."""
    n_tiles = len(tiles)
    used = list(run.get("tiles") or tiles)
    base = list(info.get("tiles") or used[:n_tiles])
    off = len(base) - n_tiles  # sub-tiles of the earlier runs
    if off:
        for t in tracks:
            if t.src > n_tiles:
                t.src += off
    sessions = [
        {**s, "src": int(s["src"]) + off} if off and int(s.get("src", 0)) > n_tiles else dict(s)
        for s in run.get("sessions", [])
    ]
    info["tiles"] = base + used[n_tiles:]
    info["sessions"] = list(info.get("sessions", [])) + sessions
    info["seconds"] = float(info.get("seconds") or 0.0) + float(run.get("seconds") or 0.0)
    info["peak_vram_gb"] = max(
        float(info.get("peak_vram_gb") or 0.0), float(run.get("peak_vram_gb") or 0.0)
    )


def _capped(max_objects: int, cap: int) -> int:
    """SAM 3.1's per-session object cap with `crowd_cap` (0 = no cap)."""
    if cap <= 0:
        return max_objects
    return cap if max_objects <= 0 else min(max_objects, cap)


def crypto_name(label: str, track_id: int) -> str:
    """The object's Cryptomatte name (`cryptomatte` pass: `<label>_<id>`)."""
    return f"{label or 'object'}_{int(track_id)}"


def crypto_hex(label: str, track_id: int) -> str:
    """The object's Cryptomatte id as the manifest writes it (8 hex digits)."""
    from live_action_aov.io.cryptomatte import name_to_id

    return name_to_id(crypto_name(label, track_id))[1]


def reseed_frames(n_frames: int, tried: int) -> list[int]:
    """Other seed frames to look on when `tried` showed nothing: the first
    and last frame, then the quarter points, nearest to `tried` first."""
    if n_frames <= 1:
        return []
    cands = [0, n_frames - 1, n_frames // 4, (3 * n_frames) // 4, n_frames // 2]
    out = list(dict.fromkeys(c for c in cands if c != tried))
    return sorted(out, key=lambda c: (abs(c - tried), c))


def box_owner(
    instances: list[Any], frame: int, box: tuple[float, float, float, float]
) -> int | None:
    """Track id of the object covering most of `box` (x1, y1, x2, y2, frame
    px) on `frame`; None when none does. Parts lose to wholes only by area."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    best, best_px = None, 0
    for inst in instances:
        m = inst.masks.get(frame)
        if m is None:
            continue
        bm = BoxMask.from_dense(m)
        y0, x0, yy, xx = bm.box
        iy0, ix0, iy1, ix1 = max(y0, y1), max(x0, x1), min(yy, y2), min(xx, x2)
        if iy1 <= iy0 or ix1 <= ix0:
            continue
        px = int(np.count_nonzero(bm.crop[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0]))
        if px > best_px:
            best, best_px = int(inst.track_id), px
    return best


__all__ = ["SAM3MattePass", "box_owner", "crypto_hex", "crypto_name", "reseed_frames"]
