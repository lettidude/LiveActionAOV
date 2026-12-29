# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Model licences that allow paid work on conditions: the words the artist
reads, and the licence copies that ship with the app (one folder each, with
LICENSE.txt and NOTICE.txt).

`live_action_aov.licence` is something else: LiveActionAOV's own licence.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path


@dataclass(frozen=True)
class Terms:
    """One conditional licence, in plain words."""

    name: str
    line: str  # one line: under the model, in the run report, on the command line
    url: str  # where to register / read more
    intro: str  # the first-use note: which licence, and why
    points: tuple[str, ...]  # the first-use note: what to do
    attribution: str  # shown where the model is listed
    folder: str  # its folder in this package

    def file(self, name: str) -> Path:
        return Path(str(files(__name__).joinpath(self.folder, name)))


STABILITY = Terms(
    name="Stability AI Community License",
    line=("Paid work: free under US$1M yearly revenue, after free registration with Stability AI"),
    url="https://stability.ai/community-license",
    intro=(
        "NormalCrafter's own page is labelled Apache-2.0. Its base model, Stable Video "
        "Diffusion, follows the Stability AI Community License. In short:"
    ),
    points=(
        "Research, personal work and tests: free, no registration.",
        "Paid work: free up to US$1M of yearly revenue, after a free registration with "
        "Stability AI. The limit counts all your revenue, together with your affiliates "
        "(companies under the same control).",
        "Above US$1M: ask Stability AI for a licence (stability.ai/enterprise).",
        "The licence also has rules on how the model and its results may be used.",
    ),
    attribution="Powered by Stability AI",
    folder="stability_ai_community",
)

__all__ = ["STABILITY", "Terms"]
