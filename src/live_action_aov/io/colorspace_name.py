# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""What a plate's own file and folder name says about its colourspace.

Studios write the colourspace in the name far more often than in the EXR
header. A name is only a hint: a tag in the file always wins, and the answer
is shown to the artist as a guess. `rec709` and `sRGB` are not read at all: on
a float EXR they usually describe where the plate comes from, not its values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: (pattern on the lower-case name, our name, what the artist reads).
_SPACES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"aces[ _.-]?cg"), "acescg", "ACEScg"),
    (re.compile(r"(?<![a-z0-9])ap1(?![a-z0-9])"), "acescg", "AP1"),
    (re.compile(r"aces[ _.-]?2065"), "aces2065_1", "ACES2065-1"),
    (re.compile(r"(?<![a-z0-9])ap0(?![a-z0-9])"), "aces2065_1", "AP0"),
    (re.compile(r"log[ _.-]?c4(?![0-9k])"), "arri_logc4", "LogC4"),
    (re.compile(r"log[ _.-]?c3(?![0-9k])"), "arri_logc3", "LogC3"),
    # "LogC" with no version is what the older cameras' files were called.
    (re.compile(r"(?<![a-z0-9])log[ _.-]?c(?![a-z0-9])"), "arri_logc3", "LogC"),
)
_SLOG3 = re.compile(r"(?<![a-z0-9])s[ _.-]?log[ _.-]?3(?![0-9])")
_CINE = re.compile(r"gamut[ _.-]?3?[ _.-]?cine")
_ACES = re.compile(r"(?<![a-z0-9])aces(?![a-z0-9])")


@dataclass(frozen=True)
class NameHint:
    """`choices` holds one colourspace when the name is clear, several when
    only the artist can tell. `said`: the word(s) found in the name."""

    choices: tuple[str, ...]
    said: str

    @property
    def clear(self) -> bool:
        return len(self.choices) == 1


def colorspace_from_name(*names: str) -> NameHint | None:
    """The hint in a plate's names (file pattern, folder), or None."""
    found: dict[str, str] = {}
    texts = [n.lower() for n in names if n]
    for text in texts:
        for pattern, space, said in _SPACES:
            if pattern.search(text):
                found.setdefault(space, said)
        if _SLOG3.search(text):
            space = "sony_slog3" + ("_venice" if "venice" in text else "")
            found.setdefault(space + ("_cine" if _CINE.search(text) else ""), "S-Log3")
    if found:
        return NameHint(tuple(found), " and ".join(dict.fromkeys(found.values())))
    if any(_ACES.search(t) for t in texts):
        return NameHint(("acescg", "aces2065_1"), "ACES")
    return None


__all__ = ["NameHint", "colorspace_from_name"]
