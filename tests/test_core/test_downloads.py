"""Model downloads: which certificates count, and the reason a failed one gives.

The secure server runs on this machine with a certificate signed by a root made for the test.
"""

from __future__ import annotations

import http.server
import ssl
import subprocess
import threading
import urllib.error
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import _http as hub_http

from live_action_aov.core import downloads as dl
from live_action_aov.core.runtime_env import load_local_first


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A fresh start for our client, and the library's own back at the end."""
    before = hub_http._GLOBAL_CLIENT_FACTORY
    for name in ("SSL_CERT_FILE", "SSL_CERT_DIR", "HF_HUB_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(dl, "_client_set", False)
    monkeypatch.setattr(dl, "_last_failure", None)
    monkeypatch.setattr(hub_http.time, "sleep", lambda s: None)  # no waiting between retries
    yield
    hub_http.set_client_factory(before)


class _Server:
    def __init__(self, url: str, root: Path) -> None:
        self.url, self.root, self.hits = url, root, 0


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Server]:
    d = tmp_path_factory.mktemp("certs")

    def openssl(args: str) -> None:
        subprocess.run(["openssl", *args.split()], cwd=d, check=True, capture_output=True)

    (d / "ext.txt").write_text("subjectAltName=DNS:localhost,IP:127.0.0.1\n")
    (d / "ca.cnf").write_text(
        "[req]\ndistinguished_name=dn\nx509_extensions=ca\nprompt=no\n[dn]\nCN=LAOV test root\n"
        "[ca]\nbasicConstraints=critical,CA:TRUE\nkeyUsage=critical,keyCertSign,cRLSign\n"
        "subjectKeyIdentifier=hash\n"
    )
    new = "-newkey rsa:2048 -nodes -config ca.cnf"
    try:
        openssl(f"req -x509 {new} -keyout ca.key -out ca.pem -days 2")
        openssl(f"req {new} -keyout srv.key -out srv.csr -subj /CN=localhost")
        openssl(
            "x509 -req -in srv.csr -CA ca.pem -CAkey ca.key -CAcreateserial -out srv.pem "
            "-days 2 -extfile ext.txt"
        )
    except (OSError, subprocess.CalledProcessError) as e:
        pytest.skip(f"no usable openssl here: {e}")

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            info.hits += 1
            self.send_response(404)
            self.end_headers()

        do_HEAD = do_GET  # noqa: N815

        def log_message(self, *a: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(d / "srv.pem", d / "srv.key")
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    srv.handle_error = lambda *a: None  # type: ignore[method-assign, assignment]
    info = _Server(f"https://localhost:{srv.server_port}", d / "ca.pem")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield info
    srv.shutdown()


def _fetch(endpoint: str, cache: Path) -> str:
    return str(
        load_local_first(hf_hub_download, "a/b", "f.bin", endpoint=endpoint, cache_dir=str(cache))
    )


def test_an_unknown_root_is_refused_and_named(hub: None, server: _Server, tmp_path: Path) -> None:
    with pytest.raises(dl.DownloadError) as e:
        _fetch(server.url, tmp_path)
    assert e.value.kind == dl.CERTIFICATE
    assert "a/b" in str(e.value) and "docs/install.md" in str(e.value)
    assert "client has been closed" not in str(e.value)
    assert server.hits == 0  # nothing got past the check


def test_a_root_windows_trusts_passes(
    hub: None, server: _Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = ssl.PEM_cert_to_DER_cert(server.root.read_text())
    monkeypatch.setattr(dl, "_on_windows", lambda: True)
    monkeypatch.setattr(dl, "_windows_roots", lambda: [b"not a certificate", root])
    before = server.hits
    with pytest.raises(Exception) as e:  # the server has no such file: that is its answer
        _fetch(server.url, tmp_path)
    assert server.hits > before
    assert not isinstance(e.value, dl.DownloadError)


def test_the_users_own_certificate_file_wins(
    hub: None, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never() -> list[bytes]:
        raise AssertionError("asked Windows although SSL_CERT_FILE is set")

    monkeypatch.setattr(dl, "_on_windows", lambda: True)
    monkeypatch.setattr(dl, "_windows_roots", never)
    monkeypatch.setenv("SSL_CERT_FILE", str(server.root))
    dl.prepare_hub()
    assert hub_http.get_session().get(server.url).status_code == 404


def test_the_client_is_the_librarys_own_otherwise(hub: None) -> None:
    theirs = hub_http.default_client_factory()
    dl.prepare_hub()
    ours = hub_http.get_session()
    assert type(ours) is not type(theirs)
    assert ours.event_hooks == theirs.event_hooks
    assert ours.follow_redirects == theirs.follow_redirects
    assert ours.timeout == theirs.timeout
    assert ours.trust_env == theirs.trust_env
    pool = ours._transport._pool._ssl_context  # type: ignore[attr-defined]
    assert pool.verify_mode == ssl.CERT_REQUIRED and pool.check_hostname


def test_no_network_is_named(hub: None, tmp_path: Path) -> None:
    with pytest.raises(dl.DownloadError) as e:
        _fetch("http://127.0.0.1:9", tmp_path)
    assert e.value.kind == dl.NETWORK
    assert "client has been closed" not in str(e.value)


def test_transformers_way_in(hub: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """from_pretrained wraps the error; the reason still comes through."""
    from transformers import AutoConfig

    class Refused(httpx.Client):
        def send(self, request: httpx.Request, **kw: Any) -> httpx.Response:
            raise httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")

    dl.prepare_hub()
    hub_http.set_client_factory(Refused)
    with pytest.raises(dl.DownloadError) as e:
        load_local_first(AutoConfig.from_pretrained, "a/b", cache_dir=str(tmp_path))
    assert e.value.kind == dl.CERTIFICATE


def _gated(status: int) -> Exception:
    from huggingface_hub.errors import GatedRepoError

    request = httpx.Request("HEAD", "https://huggingface.co/facebook/sam3")
    return GatedRepoError("Access is restricted", response=httpx.Response(status, request=request))


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (_gated(401), dl.LOGIN),
        (_gated(403), dl.ACCESS),
        (OSError("You are trying to access a gated repo."), dl.LOGIN),
        (urllib.error.URLError(ssl.SSLCertVerificationError(1, "x")), dl.CERTIFICATE),
        (urllib.error.URLError(OSError("getaddrinfo failed")), dl.NETWORK),
        (urllib.error.HTTPError("https://github.com", 403, "rate limit", None, None), None),  # type: ignore[arg-type]
        (urllib.error.HTTPError("https://x.org", 503, "busy", None, None), dl.SERVER),  # type: ignore[arg-type]
        (OSError(28, "No space left on device"), dl.DISK),
        (ValueError("a bug"), None),
        (RuntimeError("CUDA out of memory"), None),
    ],
)
def test_reasons(error: Exception, kind: str | None) -> None:
    assert dl.kind_of(error) == kind
    with pytest.raises(type(error) if kind is None else dl.DownloadError), dl.named_reason("a/b"):
        raise error


def test_sam3_keeps_its_steps_for_a_missing_login() -> None:
    from live_action_aov.passes.matte.sam3 import _wrap_if_gated_repo

    named = dl.explain(_gated(401), "facebook/sam3")
    assert named is not None
    wrapped = _wrap_if_gated_repo("facebook/sam3", named)
    assert wrapped is not None and "hf auth login" in str(wrapped)
