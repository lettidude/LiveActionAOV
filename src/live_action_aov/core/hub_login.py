# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""The Hugging Face login (`login.bat`, `liveaov login`), for models that ask for one.

The work is the library's own: same check, same file, so a login made here and
one made with `hf auth login` are the same login. The difference is the
connection: `hf` is a separate program that knows nothing of the certificates
Windows trusts, this one goes through our client (`downloads.prepare_hub`).

The token is typed into a hidden prompt and handed to the library, nothing
else. No message here carries it, and no raw error either: an error can quote
what was typed.

A login alone opens nothing: Meta's terms have to be agreed to as well, with the
same account. So the last line says whether SAM 3 is open for it, asked without
downloading anything. That question failing is not a failed login.
"""

from __future__ import annotations

import getpass
import os
import re
import sys
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from live_action_aov.core import downloads

COMMAND = "uv run liveaov login"
HUB = "https://huggingface.co"
TOKENS_PAGE = f"{HUB}/settings/tokens"
SAM3, SAM31 = "facebook/sam3", "facebook/sam3.1"
_ENV_NAMES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")  # the library reads them in this order


class LoginError(RuntimeError):
    """The login did not work; the message is one plain sentence or two."""


def _env_name() -> str:
    """The environment variable that holds a token, or ""."""
    return next((n for n in _ENV_NAMES if (os.environ.get(n) or "").strip()), "")


def _offline() -> bool:
    from huggingface_hub import constants

    # `--offline` sets the variable after the library may have read it.
    return bool(constants.HF_HUB_OFFLINE) or os.environ.get("HF_HUB_OFFLINE") == "1"


def _is_terminal() -> bool:
    """Whether somebody can type here. Windows also calls NUL a terminal; NUL has no
    console mode, and a prompt on it would wait for ever."""
    if sys.stdin is None or not sys.stdin.isatty():
        return False
    if sys.platform == "win32":
        import ctypes
        import msvcrt

        handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
        return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(ctypes.c_ulong())))
    else:
        return True


def _ask(echo: Callable[[str], None]) -> str:
    """The token from a hidden prompt. Never falls back to a visible one."""
    if not _is_terminal():
        raise LoginError(
            "The login needs a window that can hide what you paste. Double-click login.bat in the "
            f"LiveActionAOV folder (Linux: `{COMMAND}` in a terminal)."
        )
    echo("Being logged in in the browser is not enough: this program needs its own login.")
    echo("Two steps on Hugging Face, both with the same account:")
    echo(f"  1. Agree to the terms of SAM 3:  {HUB}/{SAM3}")
    echo(f"  2. Create a token of the type 'Read' and copy it:  {TOKENS_PAGE}")
    echo("Then paste the token here.")
    if sys.platform == "win32":
        echo("Paste with a right-click, then press Enter. Nothing shows while you paste.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            token = getpass.getpass("Token (stays hidden): ").strip()
    except getpass.GetPassWarning:
        raise LoginError(
            "This terminal cannot hide what you paste, so nothing was asked. Try another one."
        ) from None
    except (EOFError, KeyboardInterrupt):
        raise LoginError("Stopped. Nothing was saved.") from None
    if not token:
        raise LoginError("No token was entered. Nothing was saved.")
    if not re.fullmatch(r"[!-~]+", token):  # Ctrl+V arrives as a sign of its own in old consoles
        raise LoginError(
            "That is not a token: it has signs a token never has. Copy it again and paste it with "
            "a right-click. Nothing was saved."
        )
    if token.startswith("api_org"):
        raise LoginError(
            "That is the token of an organization. Use one of your own account. Nothing was saved."
        )
    return token


def _reason(exc: Exception) -> str:
    """Why Hugging Face gave no answer, or "". Never the text of the error: it can quote
    the token."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    kind = downloads.kind_of(exc)
    if status == 429:
        return "Hugging Face got too many questions from here. Wait a few minutes, then try again."
    if kind == downloads.CERTIFICATE:
        return (
            "Hugging Face could not be reached safely: an antivirus or a company proxy signs the "
            "connection with its own certificate, and this machine does not trust it. See "
            "'Antivirus or company proxy' in docs/install.md."
        )
    if kind == downloads.SERVER:
        return "Hugging Face has a problem at the moment. Try again later."
    if isinstance(status, int):
        return f"Hugging Face, or a proxy on the way, refused the question (error {status})."
    if kind == downloads.NETWORK:
        return "No connection to Hugging Face. Check the internet connection, then try again."
    return ""


def _who(token: str) -> dict[str, Any]:
    import huggingface_hub as hub

    who = dict(hub.whoami(token=token))
    return {**who, "name": str(who["name"])}


def _refused(exc: Exception) -> bool:
    return getattr(getattr(exc, "response", None), "status_code", None) == 401


def _access(repo: str, label: str, who: dict[str, Any], token: str) -> str:
    """One sentence: whether this account may download the model. Downloads nothing."""
    import huggingface_hub as hub
    from huggingface_hub.errors import GatedRepoError

    role = ((who.get("auth") or {}).get("accessToken") or {}).get("role")
    limited = role == "fineGrained"  # such a token can be closed to models the account may use
    try:
        hub.auth_check(repo, token=token)
    except Exception as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if isinstance(e, GatedRepoError) or (limited and status == 403):
            text = (
                f"{label} is not open for this account yet: agree to the terms on {HUB}/{repo}, "
                "then run this again."
            )
            if limited:
                text += (
                    " If you did agree, the token is the reason: create one of the type 'Read' and "
                    f"run `{COMMAND} --force`."
                )
            return text
        why = _reason(e) or f"({type(e).__name__})"
        return f"Whether {label} is open for this account could not be checked. {why}"
    return f"{label} is available."


def _report(who: dict[str, Any], token: str, echo: Callable[[str], None]) -> None:
    from live_action_aov.passes.matte import sam31_bridge

    echo(f"Logged in as {who['name']}. {_access(SAM3, 'SAM 3', who, token)}")
    if sam31_bridge.available()[0]:
        echo(_access(SAM31, "SAM 3.1", who, token))


@contextmanager
def _quiet_library() -> Iterator[None]:
    """The library's own notes name `hf` commands; ours say it instead."""
    from huggingface_hub.utils import logging as hub_logging

    before = hub_logging.get_verbosity()
    hub_logging.set_verbosity_error()
    try:
        yield
    finally:
        hub_logging.set_verbosity(before)


def login(force: bool = False, echo: Callable[[str], None] = print) -> None:
    """Check the login this machine has, or ask for a token and save it.

    Raises `LoginError` when there is no working login at the end."""
    if _offline():
        raise LoginError(
            "Offline mode is on, so Hugging Face was not asked. Run it without --offline, and "
            "without HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE in the environment."
        )
    downloads.prepare_hub()
    import huggingface_hub as hub

    env, saved = _env_name(), hub.get_token()
    with _quiet_library():
        if saved and not force:
            try:
                who = _who(saved)
            except Exception as e:
                if not _refused(e):
                    why = _reason(e) or f"The login could not be checked ({type(e).__name__})."
                    raise LoginError(why) from None
                if env:
                    raise LoginError(
                        f"Hugging Face refused the token in {env}. Correct that variable or "
                        "remove it."
                    ) from None
                echo("Hugging Face refused the saved login. Please log in again.")
            else:
                if env:
                    echo(f"{env} is set in the environment and wins over a saved login.")
                _report(who, saved, echo)
                return

        token = _ask(echo)
        try:
            who = _who(token)
        except Exception as e:
            why = _reason(e) or f"The login did not work ({type(e).__name__})."
            if _refused(e):
                why = "Hugging Face does not know this token. Copy it again, all of it."
            raise LoginError(f"{why} Nothing was saved.") from None
        try:
            hub.login(token=token, add_to_git_credential=False)
        except Exception as e:
            why = (
                _reason(e) or f"The login could not be saved on this machine ({type(e).__name__})."
            )
            raise LoginError(why) from None
        _report(who, token, echo)
    if env:
        echo(f"{env} is set in the environment and wins over this login.")


__all__ = ["COMMAND", "LoginError", "login"]
