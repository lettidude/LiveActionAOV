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

Following. `Follow` is a download somebody watches: it reports the bytes and can
be stopped, also while the server says nothing.
"""

from __future__ import annotations

import errno
import logging
import os
import socket
import ssl
import sys
import threading
import time
import urllib.error
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

_log = logging.getLogger(__name__)

CERTIFICATE, LOGIN, ACCESS, NETWORK = "certificate", "login", "access", "network"
DISK, SERVER = "disk", "server"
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


class DownloadCancelledError(RuntimeError):
    """The person stopped the download. What was fetched so far is kept."""


# ------------------------------------------------------------------- following
_here = threading.local()  # .follow = the Follow this thread downloads for


class Follow:
    """One followed download. `watch(done, total)` hears the bytes of the model
    being fetched, at most ten times a second. `cancel()` may come from any thread.

    While followed, the Hugging Face library uses its ordinary transfer: the fast
    one (hf_xet) cannot be stopped and starts a half file from zero."""

    CHUNK = 256 * 1024

    def __init__(self, watch: Callable[[int, int], None] | None = None) -> None:
        self.watch(watch)
        self._stop = threading.Event()
        self._socket: Any = None
        self._done = self._total = 0
        self.resumed_at = 0  # where the bytes stood when a half file was picked up again
        self._last = 0.0

    def watch(self, watch: Callable[[int, int], None] | None) -> None:
        """Who hears the bytes from now on; None = nobody."""
        self._watch = watch or (lambda done, total: None)

    @property
    def cancelled(self) -> bool:
        return self._stop.is_set()

    def cancel(self) -> None:
        self._stop.set()
        sock = self._socket
        if sock is None:
            return
        try:  # wakes a read that waits for a silent server: Linux ...
            socket.socket.shutdown(sock, socket.SHUT_RDWR)
        except (OSError, TypeError, ValueError):
            pass
        try:  # ... and Windows, which only notices a closed socket
            fd = socket.socket.detach(sock)
            if fd >= 0:
                socket.close(fd)
        except (OSError, TypeError, ValueError):
            pass

    def check(self) -> None:
        if self._stop.is_set():
            raise DownloadCancelledError("stopped")

    def use_socket(self, sock: Any) -> None:
        self._socket = sock
        self.check()

    def begin(self, total: int) -> None:
        self._done, self._total, self._last = 0, total, 0.0
        self.resumed_at = 0
        self.add(0)

    def add(self, n: int) -> None:
        self.check()
        self._done += n
        now = time.monotonic()
        if now - self._last >= 0.1 or self._done >= self._total:
            self._last = now
            self._watch(min(self._done, self._total), self._total)

    def set_done(self, n: int, resumed: bool = False) -> None:
        self._done = n
        if resumed:
            self.resumed_at = n
        self._last = 0.0
        self.add(0)

    @property
    def done(self) -> int:
        return self._done

    @contextmanager
    def active(self) -> Iterator[None]:
        """This thread's downloads are followed inside the block."""
        from huggingface_hub import constants

        before = constants.HF_HUB_DISABLE_XET, constants.DOWNLOAD_CHUNK_SIZE
        _here.follow = self
        constants.HF_HUB_DISABLE_XET, constants.DOWNLOAD_CHUNK_SIZE = True, self.CHUNK
        try:
            yield
        except Exception as e:
            if self.cancelled and not isinstance(e, DownloadCancelledError):
                raise DownloadCancelledError("stopped") from e
            raise
        finally:
            constants.HF_HUB_DISABLE_XET, constants.DOWNLOAD_CHUNK_SIZE = before
            _here.follow = None
            self._socket = None

    def bar(self) -> type:
        """The "progress bar" class the Hugging Face library calls."""
        follow, start = self, self._done

        class Bar:
            def __init__(self, *a: Any, initial: int = 0, **kw: Any) -> None:
                follow.set_done(start + int(initial or 0), resumed=bool(initial))

            def update(self, n: float | None = 1) -> None:
                follow.add(int(n or 0))

            def close(self) -> None:
                pass

            def __enter__(self) -> Bar:
                return self

            def __exit__(self, *exc: object) -> None:
                pass

        return Bar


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
            follow: Follow | None = getattr(_here, "follow", None)
            if follow is not None:
                follow.check()
            try:
                response = super().send(request, **kw)
            except httpx.TransportError as e:
                _last_failure = e
                raise
            _last_failure = None
            if follow is not None:
                stream = response.extensions.get("network_stream")
                follow.use_socket(stream.get_extra_info("socket") if stream else None)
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
    """The HTTP answer of a Hugging Face error (other sites use 403 for other things),
    or of any server that has a problem itself."""
    if isinstance(e, urllib.error.HTTPError) and e.code >= 500:
        return e.code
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
    if any(isinstance(e, OSError) and e.errno == errno.ENOSPC for e in errors):
        return DISK
    names = {type(e).__name__ for e in errors}
    if "GatedRepoError" in names or any("gated repo" in w for w in words):
        return ACCESS if 403 in map(_status, errors) else LOGIN
    if any((_status(e) or 0) >= 500 for e in errors):
        return SERVER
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
        LOGIN: f"{item} needs a Hugging Face login. Agree to its terms on {page}, "
        "double-click login.bat in the LiveActionAOV folder (Linux: `uv run liveaov login`), then "
        "try again. Being logged in in the browser is not enough.",
        ACCESS: f"{item}: your Hugging Face account has no access yet. Agree to its terms on "
        f"{page}, then try again.",
        NETWORK: f"{item} could not be downloaded: no connection to the server. Check the "
        "internet connection, then try again.",
        SERVER: f"{item} could not be downloaded: the server has a problem at the moment. Try "
        "again later.",
        DISK: f"{item} could not be downloaded: the disk is full.",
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
    except (DownloadError, DownloadCancelledError):
        raise
    except Exception as e:
        named = explain(e, what)
        if named is None:
            raise
        raise named from e


def reason_text(exc: Exception) -> str:
    """What to show for a failure: our own sentence, or the raw error with its type."""
    return str(exc) if isinstance(exc, DownloadError) else f"{type(exc).__name__}: {exc}"


__all__ = [
    "DownloadCancelledError",
    "DownloadError",
    "Follow",
    "explain",
    "kind_of",
    "named_reason",
    "prepare_hub",
    "reason_text",
]
