# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Can this pass run on this machine, before anything is started?

Two different answers when it cannot right away:

- ``missing``   its own environment or library is not installed, or its model
                is not here and offline mode forbids fetching it: running it
                can only fail;
- ``download``  the model files are not here yet and the pass fetches them on
                its first run.

Presence and size only (no hashing), so it is quick enough to ask at every Run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

from live_action_aov.models import manager as mm


@dataclass(frozen=True)
class Readiness:
    state: Literal["ready", "download", "missing"] = "ready"
    reason: str = ""  # for the artist
    mark: str = "not installed"  # the word beside a "missing" pass

    @property
    def ready(self) -> bool:
        return self.state == "ready"


def offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE") == "1"


def _wanted_models(pass_name: str) -> list[mm.ModelSpec]:
    """The models a pass loads with its default settings: the default-set ones
    when it has any (the others are alternatives), else all of them."""
    specs = [s for s in mm.load_manifest().for_pass(pass_name) if s.pinned and s.kind != "external"]
    return [s for s in specs if s.default_set] or specs


def pass_readiness(
    pass_name: str, params: dict[str, Any] | None = None, dirs: mm.CacheDirs | None = None
) -> Readiness:
    """`Readiness` of one plugin. Never raises: when in doubt it says ready
    and the run itself has the last word."""
    from live_action_aov.core.registry import get_registry

    try:
        cls = get_registry().get_pass(pass_name)
        why = cls.missing_setup(params)
        if why:
            small = getattr(cls, "card_too_small", None)
            return Readiness(
                "missing", why, "card too small" if small and small() else "not installed"
            )
        if (params or {}).get("model_id"):
            return Readiness()  # weights picked by hand: not the ones in the manifest
        absent = [
            st.spec
            for st in mm.statuses(_wanted_models(pass_name), dirs)
            # Another revision in the cache is what the run would load.
            if st.state in ("missing", "partial") and not st.other_revision
        ]
    except Exception:
        return Readiness()
    if not absent:
        return Readiness()
    names = ", ".join(s.label for s in absent)
    if offline():
        return Readiness("missing", f"{names}: not downloaded, and offline mode is on.")
    size = mm.human_bytes(sum(s.total_bytes for s in absent))
    login = " Needs a Hugging Face login." if any(s.gated for s in absent) else ""
    return Readiness("download", f"{names}: downloaded on the first run ({size}).{login}")


__all__ = ["Readiness", "offline", "pass_readiness"]
