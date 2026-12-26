"""A followed download: the bytes arrive, Cancel stops it, the next try goes on, one failure is one."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from huggingface_hub import constants

from live_action_aov.core.downloads import DownloadCancelledError, Follow
from live_action_aov.models import manager as mm
from tests.support.slow_hub import SlowHub, slow_hub

MB = 1024 * 1024


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> Iterator[SlowHub]:
    with slow_hub(monkeypatch) as h:
        yield h


@pytest.fixture
def dirs(tmp_path: Path) -> mm.CacheDirs:
    return mm.CacheDirs.from_root(tmp_path)


@pytest.mark.parametrize("plain", [False, True])
def test_the_bytes_are_reported(hub: SlowHub, dirs: mm.CacheDirs, plain: bool) -> None:
    hub.pause = 0.01
    seen: list[tuple[int, int]] = []
    before = constants.HF_HUB_DISABLE_XET, constants.DOWNLOAD_CHUNK_SIZE
    spec = hub.spec("model", 4 * MB, plain)
    st = mm.download(spec, dirs, follow=Follow(lambda d, t: seen.append((d, t))))
    assert st.state == "verified"
    assert seen[0] == (0, 4 * MB) and seen[-1] == (4 * MB, 4 * MB)
    assert [d for d, _ in seen] == sorted(d for d, _ in seen) and len(seen) >= 4
    assert before == (constants.HF_HUB_DISABLE_XET, constants.DOWNLOAD_CHUNK_SIZE)


@pytest.mark.parametrize("plain", [False, True])
def test_cancel_keeps_the_half_and_the_next_try_goes_on(
    hub: SlowHub, dirs: mm.CacheDirs, plain: bool
) -> None:
    hub.pause = 0.01
    spec = hub.spec("model", 4 * MB, plain)
    follow = Follow(lambda done, total: follow.cancel() if done > MB else None)
    with pytest.raises(DownloadCancelledError):
        mm.download(spec, dirs, follow=follow)
    assert mm.model_status(spec, dirs).state == "missing"
    seen: list[int] = []
    assert mm.download(spec, dirs, follow=Follow(lambda d, t: seen.append(d))).state == "verified"
    assert len(hub.ranges) == 1 and int(hub.ranges[0][6:-1]) >= MB  # not from zero
    assert any(MB <= d < 4 * MB for d in seen) and seen[-1] == 4 * MB


@pytest.mark.parametrize("plain", [False, True])
def test_cancel_works_while_the_server_is_silent(
    hub: SlowHub, dirs: mm.CacheDirs, plain: bool
) -> None:
    hub.silent_after = MB
    follow = Follow()
    timer = threading.Timer(1.0, follow.cancel)
    timer.start()
    t = time.monotonic()
    with pytest.raises(DownloadCancelledError):
        mm.download(hub.spec("model", 4 * MB, plain), dirs, follow=follow)
    assert time.monotonic() - t < 10


@pytest.mark.parametrize("plain", [False, True])
def test_a_bad_half_file_starts_over(hub: SlowHub, dirs: mm.CacheDirs, plain: bool) -> None:
    spec = hub.spec("model", 2 * MB, plain)
    if plain:
        half = mm.local_path(spec, spec.files[0], dirs)
        half = half.with_name(half.name + ".part")
    else:
        half = dirs.hf_hub / "models--t--model" / "blobs" / f"{spec.files[0].sha256}.incomplete"
    half.parent.mkdir(parents=True)
    half.write_bytes(b"\0" * MB)
    assert mm.download(spec, dirs, follow=Follow()).state == "verified"
    assert hub.ranges  # it did try to go on first


def test_one_failure_does_not_stop_the_others(hub: SlowHub, dirs: mm.CacheDirs) -> None:
    specs = [hub.spec("one", MB), hub.spec("two", MB, plain=True), hub.spec("three", MB)]
    hub.refuse = {"two"}
    started: list[str] = []
    got = mm.download_all(specs, dirs, starting=lambda s: started.append(s.id), follow=Follow())
    assert started == ["one", "two", "three"]
    assert [r.ok for r in got] == [True, False, True]
    assert got[1].error


def test_a_connection_that_ends_early_keeps_the_half(hub: SlowHub, dirs: mm.CacheDirs) -> None:
    from live_action_aov.core.downloads import DownloadError

    spec = hub.spec("model", 2 * MB, plain=True)
    whole = hub.files["model"]
    hub.silent_after = MB
    hub._quit.set()  # "silent" now means: closes the connection
    with pytest.raises(DownloadError, match="no connection"):
        mm.download(spec, dirs)
    hub.silent_after = None
    assert mm.download(spec, dirs).state == "verified"
    assert hub.ranges == [f"bytes={MB}-"]
    assert mm.local_path(spec, spec.files[0], dirs).read_bytes() == whole
