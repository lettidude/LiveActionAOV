# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""The Hugging Face login (`liveaov login`), for models that ask for one.

The work is the library's own: same check, same file, so a login made here and
one made with `hf auth login` are the same login. The difference is the
connection: `hf` is a separate program that knows nothing of the certificates
Windows trusts, this one goes through our client (`downloads.prepare_hub`).

The token is typed into a hidden prompt and handed to the library, nothing
else. No message here carries it, and no raw error either: an error can quote
what was typed.
"""

from __future__ import annotations

import getpass
import os
import re
import sys
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from live_action_aov.core import downloads

COMMAND = "uv run liveaov login"
TOKENS_PAGE = "https://huggingface.co/settings/tokens"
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
            "The login needs a terminal window that can hide what you paste. Run "
            f"`{COMMAND}` in PowerShell or in a terminal."
        )
    echo(f"Create a token at {TOKENS_PAGE} ('Read' is enough), copy it and paste it here.")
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


def _plain(exc: Exception, refused: str) -> str:
    """Why the check failed. Never the text of the error: it can quote the token."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    kind = downloads.kind_of(exc)
    if status == 401:
        return refused
    if status == 429:
        return (
            "Hugging Face got too many login checks from here. Wait a few minutes, then try again."
        )
    if kind == downloads.CERTIFICATE:
        return (
            "Hugging Face could not be reached safely: an antivirus or a company proxy signs the "
            "connection with its own certificate, and this machine does not trust it. See "
            "'Antivirus or company proxy' in docs/install.md."
        )
    if kind == downloads.SERVER:
        return "Hugging Face has a problem at the moment. Try again later."
    if isinstance(status, int):
        return f"Hugging Face, or a proxy on the way, refused the check (error {status})."
    if kind == downloads.NETWORK:
        return "No connection to Hugging Face. Check the internet connection, then try again."
    if kind == downloads.DISK:
        return "The login could not be saved: the disk is full."
    if isinstance(exc, OSError):
        return f"The login could not be saved on this machine ({type(exc).__name__})."
    return f"The login did not work ({type(exc).__name__})."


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

    env = _env_name()
    with _quiet_library():
        if not force and hub.get_token():
            if env:
                refused = (
                    f"Hugging Face refused the token in {env}. Correct that variable or remove it."
                )
            else:
                refused = f"Hugging Face refused the saved login. Run `{COMMAND} --force` to log in again."
            try:
                name = hub.whoami()["name"]
            except Exception as e:
                raise LoginError(_plain(e, refused)) from None
            if env:
                echo(f"{env} is set and works (account: {name}). It wins over a saved login.")
            else:
                echo(f"Already logged in to Hugging Face (account: {name}).")
            return

        token = _ask(echo)
        try:
            hub.login(token=token, add_to_git_credential=False)
        except Exception as e:
            why = _plain(e, "Hugging Face does not know this token. Copy it again, all of it.")
            saving = "could not be saved" in why
            raise LoginError(why if saving else f"{why} Nothing was saved.") from None
    echo("Logged in to Hugging Face. This machine remembers it.")
    if env:
        echo(f"{env} is set in the environment and wins over this login.")


__all__ = ["COMMAND", "LoginError", "login"]
