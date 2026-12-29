# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Head matte inside the person matte.

The head track's mesh is a bald head: drawn alone its matte runs over hair
that falls in front, hands and props. The run's own person matte knows better
where the actor ends, so `head.alpha` becomes the smaller of the two, pixel
by pixel.

Wired by the executor when a run has `head.alpha`; runs after the smoothers
and the matte layering, on the final `mask.<person>`. Without a person matte
in the run the head matte stays as drawn (the run report says so).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from live_action_aov.io.channels import CH_HEAD_ALPHA, MASK_PREFIX

#: Concepts that mean a whole person. Parts ("hand", "hair") are not in it:
#: a head held inside a hand matte would be empty.
PERSON_WORDS = frozenset(
    [
        "person",
        "people",
        "human",
        "man",
        "men",
        "woman",
        "women",
        "boy",
        "girl",
        "child",
        "kid",
        "actor",
        "actress",
        "performer",
        "soldier",
        "player",
        "dancer",
        "guy",
        "lady",
    ]
)
_PARTS = frozenset(
    [
        "hand",
        "hands",
        "arm",
        "arms",
        "leg",
        "legs",
        "hair",
        "face",
        "head",
        "clothes",
        "shirt",
        "helmet",
    ]
)


def is_person_label(label: str) -> bool:
    """`person`, `mask.person`, `old man`, but not `man's hand`."""
    words = label.lower().removeprefix(MASK_PREFIX).replace("_", " ").replace("'", " ").split()
    return bool(words) and bool(PERSON_WORDS & set(words)) and not (_PARTS & set(words))


class HeadMattePost:
    """Post-processor: `head.alpha` = min(head, person) (module doc)."""

    name = "head_matte"
    algorithm = "head_matte_v1"

    DEFAULT_PARAMS: dict[str, Any] = {}

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params: dict[str, Any] = {**self.DEFAULT_PARAMS, **(params or {})}

    def apply(
        self,
        per_frame: dict[int, dict[str, Any]],
        flow_cache: Any,
        shot_id: str,
        *,
        shot: Any = None,
        **_: Any,
    ) -> dict[int, dict[str, Any]]:
        del flow_cache, shot_id, shot
        # Decided on the clip: on a frame where the person matte is absent,
        # the person is not there and neither is the head.
        people = sorted({c for ch in per_frame.values() for c in ch if c.startswith(MASK_PREFIX)})
        people = [c for c in people if is_person_label(c)]
        if not people:
            return per_frame
        out: dict[int, dict[str, Any]] = {}
        for f, chans in per_frame.items():
            if CH_HEAD_ALPHA not in chans:
                out[f] = chans
                continue
            head = np.asarray(chans[CH_HEAD_ALPHA], np.float32)
            person = np.zeros_like(head)
            for c in people:
                if c in chans:
                    person = np.maximum(person, np.asarray(chans[c], np.float32))
            out[f] = {**chans, CH_HEAD_ALPHA: np.minimum(head, np.clip(person, 0.0, 1.0))}
        return out


__all__ = ["PERSON_WORDS", "HeadMattePost", "is_person_label"]
