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

    @property
    def ready(self) -> bool:
        return self.state == "ready"


def offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE") == "1"


def _wanted_models(pass_name: str, chosen: list[str] | None = None) -> list[mm.ModelSpec]:
    """The models a pass loads: the `chosen` ones when its params say, else
    the default-set ones when it has any (the others are alternatives), else
    all of them."""
    if chosen is not None:
        return [mm.load_manifest().get(i) for i in chosen]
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
            return Readiness("missing", why)
        if (params or {}).get("model_id"):
            return Readiness()  # weights picked by hand: not the ones in the manifest
        absent = [
            st.spec
            for st in mm.statuses(_wanted_models(pass_name, cls.wanted_model_ids(params)), dirs)
            # Another revision in the cache is what the run would load.
            if st.state in ("missing", "partial") and not st.detail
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
