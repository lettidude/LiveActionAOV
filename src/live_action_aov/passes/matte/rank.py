# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Hero ranking + per-clip slot assignment (spec §13.1 Phase 3).

Pure Python, no model dependencies. Both the detector pass (to build the
canonical slotted list) and user-facing tools (to validate overrides) import
from here. Tests can exercise the ranker in isolation — no torch, no OIIO.

Design decisions (from Phase 3 brainstorm):
- **Per-clip lock**: slots are assigned once over the whole clip, not
  per-frame. `matte.r` refers to the same track for the entire shot. A
  track may exit screen mid-shot — the refiner writes zeros for frames
  where the instance is absent, but the slot stays reserved.
- **Deterministic**: same instances + weights → same slot assignment.
  Ties broken by (highest area, lowest track_id) for stability.
- **Overrides first**: user-forced `(concept, track_id, slot)` entries
  claim their slot before the scored ranking fills the rest.
- **Decoupled from inputs**: the scoring function takes pre-reduced
  scalars (area_fraction, centrality, motion_energy, …). Computing those
  from masks + flow is the caller's job. Keeps rank.py free of numpy.
- **Subjects before scenery**: a scenery track (sky, building, tree, water,
  …) never takes a hero slot while a subject (person, animal, vehicle, a
  user click) is still unslotted. With the default concepts a car plate
  gave the four `matte.rgba` slots to the car, one person, a building and a
  tree, and the second person none (a two-person car plate).
  Scenery keeps its `mask.<label>` channel and Cryptomatte id regardless.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict

# Canonical RGBA channel order. Enumerated here so tests and callers both
# reference a single source of truth.
SLOT_ORDER: tuple[str, ...] = ("r", "g", "b", "a")
SlotName = Literal["r", "g", "b", "a"]

#: Labels that name SCENERY: the set, not a subject. A label is scenery when
#: any of its words is here ("brick building", "sky"). Mirrors the default
#: concept list's non-subject half (tree, building, sky, water) plus the
#: usual set-dressing words a user types. A user click is never scenery
#: (the caller decides that: it knows which tracks are clicks).
SCENERY_WORDS: frozenset[str] = frozenset(
    [
        "sky",
        "skies",
        "cloud",
        "clouds",
        "building",
        "buildings",
        "house",
        "houses",
        "wall",
        "walls",
        "tree",
        "trees",
        "forest",
        "bush",
        "bushes",
        "hedge",
        "grass",
        "lawn",
        "field",
        "water",
        "sea",
        "ocean",
        "lake",
        "river",
        "ground",
        "floor",
        "road",
        "street",
        "pavement",
        "sidewalk",
        "mountain",
        "mountains",
        "hill",
        "hills",
        "rock",
        "rocks",
        "sand",
        "beach",
        "background",
        "backdrop",
        "greenscreen",
        "bluescreen",
        "ceiling",
    ]
)


#: Scenery that is no still part of the set: it moves, or has no depth.
_NOT_STILL = frozenset(
    [
        "sky",
        "skies",
        "cloud",
        "clouds",
        "water",
        "sea",
        "ocean",
        "lake",
        "river",
        "background",
        "backdrop",
        "greenscreen",
        "bluescreen",
    ]
)
_MORE_STILL = [
    "trunk",
    "stump",
    "branch",
    "shrub",
    "plant",
    "foliage",
    "vegetation",
    "ivy",
    "moss",
    "cliff",
    "boulder",
    "stone",
    "dirt",
    "path",
    "fence",
    "door",
    "doorway",
    "window",
    "gate",
    "stair",
    "staircase",
    "roof",
    "column",
    "pillar",
    "bridge",
    "tower",
]
#: Scenery that stands still: it stays in the camera solve and in the 3D
#: background (`keep_labels` "auto" of both passes).
STILL_WORDS: frozenset[str] = (
    (SCENERY_WORDS - _NOT_STILL)
    | frozenset(w + end for w in _MORE_STILL for end in ("", "s", "es"))
    | {"leaf", "leaves"}
)
#: Words that may stand next to one: "old brick wall", "wooden door".
_DESCRIBING = frozenset(
    [
        "old",
        "big",
        "large",
        "small",
        "tall",
        "wooden",
        "wood",
        "brick",
        "concrete",
        "metal",
        "iron",
        "glass",
        "rocky",
        "mossy",
        "bare",
        "dead",
        "white",
        "black",
        "red",
        "green",
        "blue",
        "brown",
        "grey",
        "gray",
        "yellow",
        "dark",
        "front",
        "back",
        "left",
        "right",
        "oak",
        "pine",
        "palm",
        "birch",
        "garden",
        "forest",
    ]
)


def _label_words(label: str) -> list[str]:
    return label.lower().replace("-", " ").replace("_", " ").split()


def _names_only(label: str, known: frozenset[str]) -> bool:
    words = _label_words(label)
    return bool(words) and words[-1] in known and all(w in known or w in _DESCRIBING for w in words)


def is_still_label(label: str) -> bool:
    """Scenery that stands still. Every word has to be known: a "rock climber",
    a "car door" or an "elephant trunk" is not part of the set."""
    return _names_only(label, STILL_WORDS)


def is_only_scenery(label: str) -> bool:
    """`is_still_label`, or sky and water. Stricter than `is_scenery_label`
    (any word): a "beach ball" is a thing."""
    return _names_only(label, STILL_WORDS | SCENERY_WORDS)


def is_scenery_label(label: str) -> bool:
    """True when any word of `label` is a scenery word ("sky", "old building").
    The refiners keep SAM's edge for these."""
    return any(w in SCENERY_WORDS for w in _label_words(label))


def kept_in_background(objects: Mapping[int, Mapping[str, Any]], keep: Any) -> set[int]:
    """Ids of the tracked objects that are NOT cut out of the camera solve and
    the 3D background. `objects`: id -> {"label", "from_click", "parent"}, as
    in `sam3_hard_masks`. `keep` (the passes' `keep_labels`): empty = none,
    "auto" = scenery that stands still, or a list of labels.

    With "auto" an object the user drew is never kept (or one that does
    not say), whatever its name. A part of something that is cut out goes with it:
    the window of a car."""
    if not keep:
        return set()
    if isinstance(keep, str):
        if keep.strip().lower() != "auto":
            raise ValueError(f"keep_labels must be [], 'auto' or a list of labels, got {keep!r}")
        kept = {
            i
            for i, o in objects.items()
            if o.get("from_click") is False and is_still_label(str(o.get("label", "")))
        }
    else:
        names = {str(x).strip().lower() for x in keep}
        kept = {i for i, o in objects.items() if str(o.get("label", "")).strip().lower() in names}
    return {
        i for i in kept if (p := objects[i].get("parent")) is None or p in kept or p not in objects
    }


class RankWeights(BaseModel):
    """Scoring weights for hero-ranking. Each weight is the coefficient on
    a [0, 1]-normalized feature; the sum need not equal 1.

    Defaults reproduce spec §3.3 (Phase 3 YAML).
    """

    model_config = ConfigDict(extra="forbid")

    area: float = 0.4
    centrality: float = 0.2
    motion: float = 0.2
    duration: float = 0.2
    user_priority: float = 0.0


@dataclass
class Instance:
    """One tracked object across the clip.

    All scalar fields are already [0, 1]-normalized (or near to it) so the
    ranker can just dot them with `RankWeights`. See `SAM3MattePass` for the
    canonical reduction: area = mean(mask)/plate_area,
    centrality = 1 - (distance_of_centroid_from_plate_center / plate_diag),
    motion_energy = mean(|flow| over mask) / plate_diag,
    duration = len(frames)/n_clip_frames.
    """

    track_id: int
    label: str
    frames: list[int]
    area_fraction: float
    centrality: float
    motion_energy: float
    user_priority: float = 0.0
    #: Scenery (sky, building, tree, …): ranked AFTER every subject, so it
    #: only gets a hero slot when there are fewer subjects than slots.
    scenery: bool = False


@dataclass(frozen=True)
class HeroOverride:
    """User override declaring which track should live in which slot.

    `track_id` or `(label, nth)` — the detector pass resolves the latter
    form before handing overrides to `rank_and_assign`. Only the explicit
    `track_id` form reaches this module.
    """

    track_id: int
    slot: SlotName


@dataclass
class HeroSlot:
    """A ranked, slot-assigned hero. The refiner consumes a list of these."""

    track_id: int
    slot: SlotName
    label: str
    score: float
    instance: Instance = field(repr=False)


def score_instance(inst: Instance, weights: RankWeights, n_clip_frames: int) -> float:
    """Weighted sum of the pre-normalized features.

    `n_clip_frames` is the total number of frames in the clip so duration
    can be expressed as a fraction. With a zero-length clip we short-circuit
    to 0 rather than dividing by zero (shouldn't happen in real jobs).
    """
    if n_clip_frames <= 0:
        return 0.0
    duration = len(inst.frames) / n_clip_frames
    return (
        weights.area * inst.area_fraction
        + weights.centrality * inst.centrality
        + weights.motion * inst.motion_energy
        + weights.duration * duration
        + weights.user_priority * inst.user_priority
    )


def mean_coverage(inst: Instance, n_clip_frames: int) -> float:
    """Mean fraction of the frame the object covers over the WHOLE clip
    (frames it is absent count as 0): a big person seen on three frames
    ranks below one who is there all shot."""
    if n_clip_frames <= 0:
        return 0.0
    return inst.area_fraction * len(inst.frames) / n_clip_frames


#: Hero slot orders: "score" = the weighted score above (area, centrality,
#: motion, duration); "coverage" = mean coverage over the clip, biggest
#: first (`matte.r` = the biggest subject).
HERO_ORDERS: tuple[str, ...] = ("score", "coverage")


def rank_and_assign(
    instances: Sequence[Instance],
    weights: RankWeights,
    n_clip_frames: int,
    *,
    max_heroes: int = 4,
    overrides: Sequence[HeroOverride] = (),
    slots: Sequence[str] = SLOT_ORDER,
    order: str = "score",
) -> list[HeroSlot]:
    """Assign RGBA slots to the top `max_heroes` instances.

    Order of operations:
    1. Every instance is scored with `score_instance`.
    2. User overrides claim their named slots first. A track_id in
       `overrides` that doesn't appear in `instances` is silently skipped
       (caller should validate earlier; we don't raise so test fixtures
       stay light).
    3. Remaining slots are filled in descending score order, subjects
       first: an instance with `scenery=True` is only considered once every
       subject has a slot. Within each group ties are broken by (larger
       area_fraction first, then smaller track_id).
       `order="coverage"`: by `mean_coverage` instead of the score (the
       reported `score` is then the mean coverage).

    Returns a list sorted by slot order (r, g, b, a) — NOT by score —
    so the refiner can index directly by slot.
    """
    if max_heroes > len(slots):
        raise ValueError(f"max_heroes={max_heroes} exceeds available slots {list(slots)}")

    if order not in HERO_ORDERS:
        raise ValueError(f"hero order {order!r}: expected one of {list(HERO_ORDERS)}")

    def value(inst: Instance) -> float:
        if order == "coverage":
            return mean_coverage(inst, n_clip_frames)
        return score_instance(inst, weights, n_clip_frames)

    by_id: dict[int, Instance] = {inst.track_id: inst for inst in instances}
    scored: list[tuple[float, Instance]] = [(value(inst), inst) for inst in instances]
    # Deterministic sort: descending score, then descending area, then
    # ascending track_id. Python's sort is stable, so compose in reverse
    # order of precedence.
    scored.sort(key=lambda p: p[1].track_id)  # tertiary
    scored.sort(key=lambda p: p[1].area_fraction, reverse=True)  # secondary
    scored.sort(key=lambda p: p[0], reverse=True)  # primary
    scored.sort(key=lambda p: p[1].scenery)  # subjects (False) before scenery

    assigned: dict[SlotName, HeroSlot] = {}
    slot_list: list[SlotName] = [cast("SlotName", s) for s in slots[:max_heroes]]

    # 1) Apply overrides.
    for ov in overrides:
        if ov.slot not in slot_list:
            continue
        inst = by_id.get(ov.track_id)
        if inst is None:
            continue
        score = value(inst)
        assigned[ov.slot] = HeroSlot(
            track_id=inst.track_id,
            slot=ov.slot,
            label=inst.label,
            score=score,
            instance=inst,
        )

    # 2) Fill remaining slots in score order (every subject before any
    # scenery), skipping any track_id already claimed by an override.
    claimed_ids = {h.track_id for h in assigned.values()}
    free_slots = [s for s in slot_list if s not in assigned]
    for score, inst in scored:
        if not free_slots:
            break
        if inst.track_id in claimed_ids:
            continue
        slot = free_slots.pop(0)
        assigned[slot] = HeroSlot(
            track_id=inst.track_id,
            slot=slot,
            label=inst.label,
            score=score,
            instance=inst,
        )
        claimed_ids.add(inst.track_id)

    # Return in canonical slot order, dropping any slots nothing claimed.
    return [assigned[s] for s in slot_list if s in assigned]


__all__ = [
    "HERO_ORDERS",
    "SCENERY_WORDS",
    "SLOT_ORDER",
    "STILL_WORDS",
    "HeroOverride",
    "HeroSlot",
    "Instance",
    "RankWeights",
    "SlotName",
    "is_only_scenery",
    "is_scenery_label",
    "is_still_label",
    "kept_in_background",
    "mean_coverage",
    "rank_and_assign",
    "score_instance",
]
