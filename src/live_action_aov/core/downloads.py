# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Model downloads: whose certificates count, and the real reason when one fails.

Certificates. An antivirus or a company proxy can sign secure connections again
with its own certificate. Windows knows that certificate; the Hugging Face
library checks against its own list only and refuses. On Windows we add the
roots Windows trusts to that list. The check itself stays on, and a certificate
neither list knows is refused as before. (torch.hub and `urllib` already ask
Windows.)

Reasons. After a refused connection the Hugging Face library retries with a
client it has just closed, so all it reports is "the client has been closed".
`named_reason` turns that, and the other usual failures, into one sentence.
"""

from __future__ import annotations

import logging
import os
import ssl
import sys
import urllib.error
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_log = logging.getLogger(__name__)

CERTIFICATE, LOGIN, ACCESS, NETWORK = "certificate", "login", "access", "network"
_SERVER_AUTH = "1.3.6.1.5.5.7.3.1"
_HF = "https://huggingface.co"
_CERT_WORDS = ("certificate_verify_failed", "certificate verify failed", "invalid peer certificate")
_CLOSED = "client has been closed"

_client_set = False
_last_failure: BaseException | None = None  # what the Hugging Face client really ran into


class DownloadError(RuntimeError):
    """A download failed for a reason we can name. `kind` is one of the constants."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


# ---------------------------------------------------------------- certificates
def _windows_roots() -> list[bytes]:
    """The root certificates this Windows trusts for web servers ([] elsewhere)."""
    if sys.platform == "win32":
        try:
            return [
                der
                for der, encoding, trust in ssl.enum_certificates("ROOT")
                if encoding == "x509_asn"
                and (_SERVER_AUTH in trust if isinstance(trust, set | frozenset) else trust)
            ]
        except OSError:
            pass
    return []


def _on_windows() -> bool:
    return sys.platform == "win32"


def _ssl_context() -> ssl.SSLContext:
    """The list the library uses anyway, plus the roots of Windows."""
    import certifi

    ctx = ssl.create_default_context(cafile=certifi.where())
    for der in _windows_roots():
        try:
            ctx.load_verify_locations(cadata=der)
        except ssl.SSLError:  # one odd certificate must not stop the others
            continue
    return ctx


def prepare_hub() -> None:
    """Give the Hugging Face library our client. Called before every download; works once.

    Same settings as the library's own client. `SSL_CERT_FILE` / `SSL_CERT_DIR`,
    when set, are the user's choice and win."""
    global _client_set
    if _client_set:
        return
    _client_set = True
    try:
        import httpx
        from huggingface_hub import set_client_factory
        from huggingface_hub.utils._http import hf_request_event_hook
    except ImportError:  # another generation of the library: leave it alone
        _log.debug("huggingface_hub keeps its own client", exc_info=True)
        return

    class _Client(httpx.Client):
        def send(self, request: httpx.Request, **kw: Any) -> httpx.Response:
            global _last_failure
            try:
                response = super().send(request, **kw)
            except httpx.TransportError as e:
                _last_failure = e
                raise
            _last_failure = None
            return response

    def client() -> httpx.Client:
        own = os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR")
        ours = _on_windows() and not own
        return _Client(
            verify=_ssl_context() if ours else True,
            event_hooks={"request": [hf_request_event_hook]},
            follow_redirects=True,
            timeout=None,
        )

    set_client_factory(client)


# --------------------------------------------------------------------- reasons
def _chain(exc: BaseException | None) -> Iterator[BaseException]:
    seen: set[int] = set()
    todo = [exc]
    while todo:
        e = todo.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        yield e
        reason = getattr(e, "reason", None)  # urllib keeps the cause here
        todo += [e.__context__, e.__cause__, reason if isinstance(reason, BaseException) else None]


def _status(e: BaseException) -> int | None:
    """The HTTP answer of a Hugging Face error (other sites use 403 for other things)."""
    if not type(e).__module__.startswith("huggingface_hub"):
        return None
    code = getattr(getattr(e, "response", None), "status_code", None)
    return code if isinstance(code, int) else None


def _is_network(e: BaseException) -> bool:
    if isinstance(e, urllib.error.HTTPError):
        return False  # the server did answer
    if isinstance(e, (urllib.error.URLError, ConnectionError, TimeoutError)):
        return True
    try:
        import httpx
    except ImportError:
        return False
    return isinstance(e, (httpx.NetworkError, httpx.TimeoutException, httpx.ProxyError))


def kind_of(exc: BaseException) -> str | None:
    """Why a download failed, or None when it is something else."""
    errors = list(_chain(exc))
    if any(_CLOSED in str(e) for e in errors):
        errors += list(_chain(_last_failure))
    words = [str(e).lower() for e in errors]
    if any(isinstance(e, ssl.SSLCertVerificationError) for e in errors) or any(
        c in w for w in words for c in _CERT_WORDS
    ):
        return CERTIFICATE
    names = {type(e).__name__ for e in errors}
    if "GatedRepoError" in names or any("gated repo" in w for w in words):
        return ACCESS if 403 in map(_status, errors) else LOGIN
    if any(_is_network(e) for e in errors) or any(_CLOSED in w for w in words):
        return NETWORK
    return None


def explain(exc: BaseException, what: str = "") -> DownloadError | None:
    """The one-sentence error for a failed download of `what`, or None."""
    kind = kind_of(exc)
    page = f"{_HF}/{what}" if what.count("/") == 1 else "its Hugging Face page"
    item = what or "A model"
    text = {
        CERTIFICATE: f"{item} could not be downloaded: an antivirus or a company proxy signs the "
        "connection with its own certificate, and this machine does not trust it. See "
        "'Antivirus or company proxy' in docs/install.md.",
        LOGIN: f"{item} needs a Hugging Face login. Agree to its terms on {page}, run "
        "`uv run hf auth login`, then try again.",
        ACCESS: f"{item}: your Hugging Face account has no access yet. Agree to its terms on "
        f"{page}, then try again.",
        NETWORK: f"{item} could not be downloaded: no connection to the server. Check the "
        "internet connection, then try again.",
    }
    return DownloadError(kind, text[kind]) if kind else None


@contextmanager
def named_reason(what: str = "") -> Iterator[None]:
    """Around a download: a failure we can name comes out as `DownloadError`,
    anything else unchanged."""
    global _last_failure
    _last_failure = None
    try:
        yield
    except DownloadError:
        raise
    except Exception as e:
        named = explain(e, what)
        if named is None:
            raise
        raise named from e


__all__ = ["DownloadError", "explain", "kind_of", "named_reason", "prepare_hub"]
