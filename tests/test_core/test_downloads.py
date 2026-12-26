"""Model downloads and the login: which certificates count, and the reason a failure gives.

The secure server runs on this machine with a certificate signed by a root made for the test.
"""

from __future__ import annotations

import getpass
import http.server
import json
import os
import ssl
import subprocess
import sys
import threading
import urllib.error
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import huggingface_hub
import pytest
from huggingface_hub import constants, hf_api, hf_hub_download
from huggingface_hub.utils import _http as hub_http
from typer.testing import CliRunner

from live_action_aov.cli.app import app
from live_action_aov.core import downloads as dl
from live_action_aov.core import hub_login
from live_action_aov.core.runtime_env import load_local_first
from live_action_aov.passes.matte import sam31_bridge

GOOD, BAD = "hf_GoodMadeUpToken", "hf_WrongMadeUpToken"  # neither is a real one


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
        self.url, self.root, self.hits, self.other = url, root, 0, 404
        self.open, self.closed, self.role = {"facebook/sam3"}, 403, "read"  # for `liveaov login`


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
            known = self.headers.get("Authorization") == f"Bearer {GOOD}"
            if self.path.endswith("/auth-check") and known:
                repo = self.path.removeprefix("/api/models/").removesuffix("/auth-check")
                self.send_response(200 if repo in info.open else info.closed)
                if repo not in info.open and info.closed == 403:
                    self.send_header("X-Error-Code", "GatedRepo")
                self.end_headers()
                return
            if self.path != "/api/whoami-v2" or not known:
                self.send_response(401 if self.path == "/api/whoami-v2" else info.other)
                self.end_headers()
                return
            kind = {"role": info.role, "displayName": "t"}
            who = {"name": "tester", "auth": {"accessToken": kind}}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(who).encode())

        do_HEAD = do_GET  # noqa: N815

        def log_message(self, *a: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(d / "srv.pem", d / "srv.key")
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    srv.handle_error = lambda *a: None  # type: ignore[method-assign, assignment]
    info = _Server(f"https://127.0.0.1:{srv.server_port}", d / "ca.pem")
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
    assert wrapped is not None and "browser is not enough" in str(wrapped)
    for text in (str(named), str(wrapped)):  # the double-click first, the command for Linux
        assert 0 < text.index("login.bat") < text.index("uv run liveaov login")


# ---------------------------------------------------------------- liveaov login
class _Login:
    """`liveaov login` against the server above, with a token folder of its own."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, folder: Path, server: _Server) -> None:
        self.mp, self.folder, self.server, self.asked = monkeypatch, folder, server, 0
        monkeypatch.setattr(constants, "HF_TOKEN_PATH", str(folder / "token"))
        monkeypatch.setattr(constants, "HF_STORED_TOKENS_PATH", str(folder / "stored_tokens"))
        monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
        monkeypatch.setattr(hf_api.api, "endpoint", server.url)
        for name, value in (("open", {"facebook/sam3"}), ("closed", 403), ("role", "read")):
            monkeypatch.setattr(server, name, value)
        monkeypatch.setattr(sam31_bridge, "available", lambda: (False, "not installed"))
        for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "TRANSFORMERS_OFFLINE"):
            monkeypatch.delenv(name, raising=False)

    def trust(self) -> None:
        root = ssl.PEM_cert_to_DER_cert(self.server.root.read_text())
        self.mp.setattr(dl, "_on_windows", lambda: True)
        self.mp.setattr(dl, "_windows_roots", lambda: [root])

    def types(self, text: str) -> None:
        def ask(prompt: str) -> str:
            self.asked += 1
            return text

        self.mp.setattr(hub_login.getpass, "getpass", ask)
        self.mp.setattr(hub_login, "_is_terminal", lambda: True)

    def run(self, *args: str) -> tuple[int, str]:
        done = CliRunner().invoke(
            app, [*args, "login"] if args == ("--offline",) else ["login", *args]
        )
        for token in (GOOD, BAD):
            assert token not in done.output
        assert "Traceback" not in done.output
        assert done.exception is None or isinstance(done.exception, SystemExit)
        return done.exit_code, done.output

    def saved(self) -> list[str]:
        return sorted(p.name for p in self.folder.iterdir())


@pytest.fixture
def login(hub: None, server: _Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Login:
    return _Login(monkeypatch, tmp_path, server)


def test_login_saves_where_the_library_looks(
    login: _Login, caplog: pytest.LogCaptureFixture
) -> None:
    """The server's certificate is only known to Windows, so this also proves our client is in use."""
    login.trust()
    login.types(f" {GOOD}\n")
    code, out = login.run()
    assert code == 0 and out.endswith("Logged in as tester. SAM 3 is available.\n")
    assert "browser is not enough" in out and hub_login.TOKENS_PAGE in out
    assert "https://huggingface.co/facebook/sam3\n" in out
    assert (login.folder / "token").read_text() == GOOD == huggingface_hub.get_token()
    assert GOOD not in caplog.text


def test_login_prepares_our_client_first(login: _Login, monkeypatch: pytest.MonkeyPatch) -> None:
    order: list[str] = []

    def said(what: str, answer: Any = None) -> Any:
        return lambda *a, **kw: order.append(what if a or not kw else f"{what} {kw}") or answer

    login.types(GOOD)
    monkeypatch.setattr(dl, "prepare_hub", said("client"))
    monkeypatch.setattr(huggingface_hub, "whoami", said("who", {"name": "tester"}))
    monkeypatch.setattr(huggingface_hub, "login", said("login"))
    monkeypatch.setattr(huggingface_hub, "auth_check", said("access"))
    assert login.run()[0] == 0
    saving = {"token": GOOD, "add_to_git_credential": False}
    assert order == ["client", f"who {{'token': '{GOOD}'}}", f"login {saving}", "access"]


def test_login_refused_certificate(login: _Login) -> None:
    login.types(GOOD)
    before = login.server.hits
    code, out = login.run()
    assert code == 1 and "docs/install.md" in out and "Nothing was saved" in out
    assert login.server.hits == before and login.saved() == []


def test_login_wrong_token(login: _Login) -> None:
    login.trust()
    login.types(BAD)
    code, out = login.run()
    assert code == 1 and "does not know this token" in out
    assert login.saved() == []


def test_login_no_connection(login: _Login, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hf_api.api, "endpoint", "http://127.0.0.1:9")
    login.types(GOOD)
    code, out = login.run()
    assert code == 1 and "No connection to Hugging Face" in out
    assert login.saved() == []


@pytest.mark.parametrize("how", ["flag", "variable", "library"])
def test_login_offline(login: _Login, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1" if how == "variable" else "")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "")  # --offline sets both: put back afterwards
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", how == "library")
    login.types(GOOD)
    code, out = login.run(*(["--offline"] if how == "flag" else []))
    assert code == 1 and "Offline mode is on" in out
    assert login.asked == 0 and login.saved() == []


def test_already_logged_in_is_checked_not_asked(login: _Login) -> None:
    login.trust()
    login.types(GOOD)
    (login.folder / "token").write_text(GOOD)
    before = login.server.hits
    code, out = login.run()
    assert code == 0 and out == "Logged in as tester. SAM 3 is available.\n"
    assert login.server.hits == before + 2 and login.asked == 0


def test_an_account_that_has_not_agreed_yet(login: _Login, monkeypatch: pytest.MonkeyPatch) -> None:
    login.trust()
    login.types(GOOD)
    monkeypatch.setattr(login.server, "open", set())
    code, out = login.run()
    assert code == 0 and (login.folder / "token").read_text() == GOOD  # the login itself is fine
    last = out.splitlines()[-1]
    assert last.startswith("Logged in as tester. SAM 3 is not open for this account yet: agree")
    assert "https://huggingface.co/facebook/sam3," in last and last.endswith("run this again.")
    # A token with limits of its own can be the reason, also for an account that did agree.
    monkeypatch.setattr(login.server, "role", "fineGrained")
    code, out = login.run()
    assert code == 0 and "type 'Read'" in out and "--force" in out


@pytest.mark.parametrize("how", ["gone", "busy", "refused"])
def test_an_access_check_that_fails_keeps_the_login(
    login: _Login, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    def gone(*a: Any, **kw: Any) -> None:
        raise httpx.ConnectError(f"no route for {kw['token']}")

    login.trust()
    login.types(GOOD)
    monkeypatch.setattr(login.server, "open", set())
    monkeypatch.setattr(login.server, "closed", {"gone": 403, "busy": 503, "refused": 407}[how])
    if how == "gone":
        monkeypatch.setattr(huggingface_hub, "auth_check", gone)
    code, out = login.run()
    assert code == 0 and "Logged in as tester. Whether SAM 3 is open" in out
    reason = {"gone": "No connection", "busy": "has a problem", "refused": "error 407"}[how]
    assert "could not be checked" in out and reason in out and "agree to" not in out
    assert (login.folder / "token").read_text() == GOOD


def test_sam31_has_a_line_when_it_is_set_up(login: _Login, monkeypatch: pytest.MonkeyPatch) -> None:
    login.trust()
    login.types(GOOD)
    monkeypatch.setattr(sam31_bridge, "available", lambda: (True, "python"))
    code, out = login.run()
    assert code == 0 and "SAM 3 is available.\nSAM 3.1 is not open for this account yet" in out
    assert "huggingface.co/facebook/sam3.1," in out
    monkeypatch.setattr(login.server, "open", {"facebook/sam3", "facebook/sam3.1"})
    assert login.run()[1].endswith("SAM 3 is available.\nSAM 3.1 is available.\n")


def test_a_saved_login_that_fails(login: _Login) -> None:
    (login.folder / "token").write_text(BAD)
    login.types(BAD)
    code, out = login.run()  # the certificate is not trusted yet: no reason to ask again
    assert code == 1 and "docs/install.md" in out and login.asked == 0
    login.trust()
    dl._client_set = False
    code, out = login.run()  # refused: asks at once, a double-click has no --force
    assert code == 1 and "refused the saved login" in out and login.asked == 1
    assert (login.folder / "token").read_text() == BAD
    login.types(GOOD)
    assert login.run()[0] == 0
    assert (login.folder / "token").read_text() == GOOD
    assert login.run("--force")[0] == 0 and login.asked == 3


def test_a_token_in_the_environment_wins(login: _Login, monkeypatch: pytest.MonkeyPatch) -> None:
    login.trust()
    login.types(GOOD)
    monkeypatch.setenv("HF_TOKEN", GOOD)
    code, out = login.run()
    assert code == 0 and "HF_TOKEN is set in the environment and wins" in out
    assert "Logged in as tester. SAM 3 is available." in out
    assert login.asked == 0 and login.saved() == []
    monkeypatch.setenv("HF_TOKEN", BAD)
    code, out = login.run()
    assert code == 1 and "refused the token in HF_TOKEN" in out
    code, out = login.run("--force")
    assert code == 0 and "HF_TOKEN is set in the environment and wins" in out
    assert (login.folder / "token").read_text() == GOOD


@pytest.mark.parametrize("typed", ["", "\x16", f"{GOOD}\x16", f"{GOOD} {BAD}", "api_org_made_up"])
def test_what_is_not_a_token_never_leaves(login: _Login, typed: str) -> None:
    login.trust()
    login.types(typed)
    before = login.server.hits
    code, out = login.run()
    assert code == 1 and "Nothing was saved" in out and "api_org_made_up" not in out
    assert login.server.hits == before and login.saved() == []


def test_errors_that_quote_the_token_are_not_shown(
    login: _Login, monkeypatch: pytest.MonkeyPatch
) -> None:
    def quoting(**kw: Any) -> None:
        raise ValueError(f"Illegal header value 'Bearer {kw['token']}'")

    login.types(GOOD)
    for name in ("login", "whoami"):  # run() looks for the token
        monkeypatch.setattr(huggingface_hub, name, quoting)
        monkeypatch.setattr(dl, "_client_set", False)
        login.trust()
        code, out = login.run()
        assert code == 1 and "ValueError" in out


def test_a_prompt_that_would_show_the_token_is_not_used(
    login: _Login, monkeypatch: pytest.MonkeyPatch
) -> None:
    def visible(prompt: str) -> str:
        warnings.warn("Can not control echo", getpass.GetPassWarning, stacklevel=2)
        raise AssertionError("asked in the open")

    monkeypatch.setattr(hub_login, "_is_terminal", lambda: True)
    monkeypatch.setattr(hub_login.getpass, "getpass", visible)
    code, out = login.run()
    assert code == 1 and "cannot hide" in out


def test_login_without_a_terminal_ends_at_once(
    login: _Login, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also with the empty device as input, which Windows calls a terminal."""
    code, out = login.run()  # the runner's input is no terminal
    assert code == 1 and "needs a window" in out
    with open(os.devnull) as nothing:
        monkeypatch.setattr(sys, "stdin", nothing)
        assert not hub_login._is_terminal()


def test_login_has_no_way_to_take_the_token_as_an_argument(login: _Login) -> None:
    for args in (["login", "x"], ["login", "--token", "x"]):
        assert CliRunner().invoke(app, args).exit_code == 2
