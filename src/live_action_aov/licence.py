"""Licence status: what this install is licensed as.

Reads an optional ``licence.lic`` from the user config folder
(``%LOCALAPPDATA%\\LiveActionAOV`` on Windows). Without one, the install
runs under the free use terms of the Business Source License (see
``LICENSE`` and ``COMMERCIAL.md``).

This module only *reports*. It never blocks, warns, nags or touches the
network: a missing, broken or unrecognised file simply reads as free use,
with a message saying why.

``licence.lic`` is a small UTF-8 JSON object, for example::

    {
      "kind": "commercial",
      "holder": "Example Studio Ltd",
      "seats": null,
      "expires": null,
      "signature": "..."
    }

``seats`` and ``expires`` are optional (``null`` = whole company / no end
date). Unknown keys are ignored.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

from platformdirs import user_config_dir

LICENCE_FILENAME = "licence.lic"

FREE_USE_TEXT = (
    "Free use (BSL 1.1): individuals, freelancers, companies and studios "
    "under 10 people, and non-commercial use."
)

LicenceKind = Literal["free", "commercial", "unknown"]

# A real licence file is a few hundred bytes; anything far bigger is not one.
_MAX_BYTES = 64 * 1024


@dataclass(frozen=True)
class LicenceStatus:
    kind: LicenceKind
    holder: str = ""
    seats: int | None = None
    expires: str = ""
    source: Path | None = None
    message: str = FREE_USE_TEXT

    @property
    def label(self) -> str:
        """One short line for a status bar or a log."""
        if self.kind == "commercial":
            return f"Commercial licence: {self.holder}" if self.holder else "Commercial licence"
        if self.kind == "unknown":
            return "Licence file not recognised (free use terms apply)"
        return "Free use (BSL 1.1)"


def licence_dir() -> Path:
    """Folder where ``licence.lic`` goes (not created here)."""
    return Path(user_config_dir("LiveActionAOV", appauthor=False))


def licence_path() -> Path:
    return licence_dir() / LICENCE_FILENAME


def _free(source: Path | None = None, note: str = "") -> LicenceStatus:
    message = FREE_USE_TEXT if not note else f"{FREE_USE_TEXT}\n{note}"
    return LicenceStatus(kind="free", source=source, message=message)


def _verify_signature(data: dict[str, Any]) -> bool:
    # TODO(licence): verify data["signature"] (Ed25519) over the other fields
    # here, offline, with the public key shipped in the app. Placeholder:
    # nothing is checked yet and every well-formed file is accepted.
    del data
    return True


def _as_seats(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    return None


def _today() -> date:
    return date.today()


def _parse_date(value: str) -> date | None:
    """ISO date (YYYY-MM-DD) or None when empty / not a date."""
    try:
        return date.fromisoformat(value[:10]) if value else None
    except ValueError:
        return None


def licence_status(path: Path | None = None) -> LicenceStatus:
    """Return what this install is licensed as. Never raises.

    ``path`` overrides the default location (tests, tools).
    """
    try:
        return _read_status(path if path is not None else licence_path())
    except Exception as e:  # never let a licence file break the app
        return _free(path, f"Licence file could not be read ({type(e).__name__}).")


def _read_status(path: Path) -> LicenceStatus:
    if not path.is_file():
        return _free()

    if path.stat().st_size > _MAX_BYTES:
        return _free(path, f"{path.name} is not a licence file (too large).")
    try:
        # utf-8-sig: tolerate the BOM Notepad adds.
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        return _free(path, f"{path.name} could not be read ({type(e).__name__}).")
    if not isinstance(data, dict):
        return _free(path, f"{path.name} could not be read (not a licence file).")

    if not _verify_signature(data):
        return _free(path, f"{path.name} is not valid for this version.")

    kind = str(data.get("kind", "")).strip().lower()
    holder = str(data.get("holder") or "").strip()
    seats = _as_seats(data.get("seats"))
    expires = str(data.get("expires") or "").strip()

    if kind == "commercial" and holder:
        ended = _parse_date(expires)
        if ended is not None and ended < _today():
            return LicenceStatus(
                kind="free",
                holder=holder,
                expires=expires,
                source=path,
                message=f"{FREE_USE_TEXT}\nThe commercial licence for {holder} ended on {expires}.",
            )
        return LicenceStatus(
            kind="commercial",
            holder=holder,
            seats=seats,
            expires=expires,
            source=path,
            message=f"Commercial licence: {holder}.",
        )
    if kind == "free":
        return LicenceStatus(kind="free", holder=holder, source=path, message=FREE_USE_TEXT)
    return LicenceStatus(
        kind="unknown",
        holder=holder,
        seats=seats,
        expires=expires,
        source=path,
        message=f"{FREE_USE_TEXT}\n{path.name} was found but not recognised.",
    )
