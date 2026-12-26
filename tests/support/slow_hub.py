"""A small, slow model server on this machine: Hugging Face addresses and plain files."""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import threading
import time
from collections.abc import Iterator
from typing import Any

from live_action_aov.models import manager as mm

COMMIT = "c" * 40
LICENCE = mm.Licence("MIT", "MIT", "https://example.invalid", True, False)
CHUNK = 64 * 1024


class SlowHub:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}  # model id -> content
        self.pause = 0.0  # seconds per 64 KB
        self.silent_after: int | None = None  # bytes, then nothing more comes
        self.refuse: set[str] = set()
        self.ranges: list[str] = []
        self.url = ""
        self._quit = threading.Event()

    def spec(self, mid: str, size: int, plain: bool = False) -> mm.ModelSpec:
        data = (hashlib.sha256(mid.encode()).digest() * (size // 32 + 1))[:size]
        self.files[mid] = data
        source: dict[str, Any] = (
            {"url": f"{self.url}/plain/{mid}"}
            if plain
            else {"repo": f"t/{mid}", "revision": COMMIT}
        )
        return mm.ModelSpec(
            id=mid,
            label=f"{mid.title()} - test model",
            passes=("test",),
            licence=LICENCE,
            default_set=False,
            gated=False,
            pinned=True,
            note="",
            kind="torch_checkpoint" if plain else "hf",
            source=source,
            files=(mm.ModelFile(f"{mid}.bin", size, hashlib.sha256(data).hexdigest()),),
        )


@contextlib.contextmanager
def slow_hub(monkeypatch: Any) -> Iterator[SlowHub]:
    from huggingface_hub import constants

    hub = SlowHub()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:
            self._answer(body=False)

        def do_GET(self) -> None:
            self._answer(body=True)

        def _answer(self, body: bool) -> None:
            mid = next((p for p in self.path.split("/") if p in hub.files), "")
            if not mid or mid in hub.refuse:
                self.send_response(500 if mid else 404)
                self.end_headers()
                return
            data, start = hub.files[mid], 0
            wanted = self.headers.get("Range") if body else None
            if wanted:
                hub.ranges.append(wanted)
                start = int(wanted.split("=")[1].split("-")[0])
            self.send_response(206 if wanted else 200)
            if wanted:
                self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            self.send_header("ETag", f'"{hashlib.sha256(data).hexdigest()}"')
            self.send_header("X-Repo-Commit", COMMIT)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            if not body:
                return
            for at in range(start, len(data), CHUNK):
                if hub.silent_after is not None and at >= hub.silent_after:
                    hub._quit.wait(60)
                    return
                time.sleep(hub.pause)
                try:
                    self.wfile.write(data[at : at + CHUNK])
                except OSError:
                    return

        def log_message(self, *a: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    srv.handle_error = lambda *a: None  # type: ignore[method-assign, assignment]
    hub.url = f"http://127.0.0.1:{srv.server_port}"
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(constants, "ENDPOINT", hub.url)
    monkeypatch.setattr(
        constants,
        "HUGGINGFACE_CO_URL_TEMPLATE",
        hub.url + "/{repo_id}/resolve/{revision}/{filename}",
    )
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield hub
    finally:
        hub._quit.set()
        srv.shutdown()
        srv.server_close()
