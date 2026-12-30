# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Model files: what each pass needs, whether it is here, and how to get it.

One reader of `models_manifest.json` (shipped in this package) and one set of
actions, shared by the CLI (`liveaov models ...`) and the GUI Models window:

    list / status   is each file in the cache (size only, fast)
    verify          sha256 of every file against the manifest
    download        fetch a model at its pinned revision; the licence is shown
                    first and non-commercial / GPL models need an explicit yes
    export          copy models into a pack folder (MANIFEST.json + LICENSES/),
                    the same layout the Nuke suite's offline pack uses, so a
                    studio keeps ONE models folder for both
    import          copy a pack into a cache, checking every hash

The cache is the one the passes already read (Hugging Face cache + torch hub
folder, from HF_HOME / HF_HUB_CACHE / TORCH_HOME), so nothing about a run
changes. `CacheDirs.from_root(folder)` points every action at another folder.

Nothing here runs at import time and nothing touches the network unless
`download` is called.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from live_action_aov.core.downloads import (
    DownloadCancelledError,
    Follow,
    named_reason,
    prepare_hub,
    reason_text,
)

MANIFEST_NAME = "models_manifest.json"
PACK_MANIFEST = "MANIFEST.json"
PACK_FORMAT = "laov.models_pack/1"
PACK_PREFIX = "laov"  # app files live under <pack>/laov/; the suite's folders sit beside it
LICENCES_DIR = "LICENSES"
_LICENCE_TEXTS = "live_action_aov.licences"

Progress = Callable[[str], None]


def _noop(_msg: str) -> None:
    return None


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Licence:
    id: str
    name: str
    url: str
    commercial: bool
    copyleft: bool
    note: str = ""
    conditions: str = ""  # paid work is fine once these are met (one line)
    terms_url: str = ""  # where to register for them
    attribution: str = ""  # shown where the model is listed
    folder: str = ""  # its LICENSE + NOTICE, in live_action_aov/licences/

    @property
    def restricted(self) -> bool:
        """Research-only or copyleft: needs an explicit yes before it is fetched."""
        return (not self.commercial) or self.copyleft

    @property
    def short(self) -> str:
        if not self.commercial:
            return "research only"
        if self.copyleft:
            return "GPL (outputs OK)"
        if self.conditions:
            return "commercial OK, terms"
        return "commercial OK"


@dataclass(frozen=True)
class ModelFile:
    path: str
    bytes: int | None
    sha256: str | None


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    passes: tuple[str, ...]
    licence: Licence
    default_set: bool
    gated: bool
    pinned: bool
    note: str
    kind: str  # hf | torch_checkpoint | torch_hub_repo | external
    source: dict[str, Any]
    files: tuple[ModelFile, ...]

    @property
    def repo(self) -> str:
        return str(self.source.get("repo") or "")

    @property
    def revision(self) -> str:
        return str(self.source.get("revision") or "")

    @property
    def page(self) -> str:
        if self.kind == "hf" and self.repo:
            return f"https://huggingface.co/{self.repo}"
        if self.source.get("hub_repo"):
            return f"https://github.com/{self.source['hub_repo']}"
        return str(self.source.get("url") or "")

    @property
    def total_bytes(self) -> int:
        return sum(f.bytes or 0 for f in self.files)

    @property
    def downloadable(self) -> bool:
        return self.pinned and self.kind in ("hf", "torch_checkpoint") and bool(self.files)


@dataclass(frozen=True)
class Manifest:
    models: tuple[ModelSpec, ...]
    licences: dict[str, Licence]
    no_weights: dict[str, str]
    generated: str

    def get(self, model_id: str) -> ModelSpec:
        for m in self.models:
            if m.id == model_id:
                return m
        raise KeyError(f"Unknown model {model_id!r}. Known: {', '.join(self.ids())}")

    def ids(self) -> list[str]:
        return [m.id for m in self.models]

    def default_set(self) -> list[ModelSpec]:
        return [m for m in self.models if m.default_set]

    def for_pass(self, pass_name: str) -> list[ModelSpec]:
        return [m for m in self.models if pass_name in m.passes]

    def covered_passes(self) -> set[str]:
        out: set[str] = set(self.no_weights)
        for m in self.models:
            out.update(m.passes)
        return out


def parse_manifest(data: dict[str, Any]) -> Manifest:
    lic = {
        k: Licence(
            id=k,
            name=str(v.get("name", k)),
            url=str(v.get("url", "")),
            commercial=bool(v.get("commercial")),
            copyleft=bool(v.get("copyleft")),
            note=str(v.get("note", "")),
            conditions=str(v.get("conditions", "")),
            terms_url=str(v.get("terms_url", "")),
            attribution=str(v.get("attribution", "")),
            folder=str(v.get("folder", "")),
        )
        for k, v in (data.get("licences") or {}).items()
    }
    models = []
    for m in data.get("models") or []:
        lid = str(m["licence"])
        if lid not in lic:
            raise ValueError(f"model {m.get('id')}: licence {lid!r} is not in the licence table")
        models.append(
            ModelSpec(
                id=str(m["id"]),
                label=str(m.get("label", m["id"])),
                passes=tuple(m.get("passes") or ()),
                licence=lic[lid],
                default_set=bool(m.get("default_set")),
                gated=bool(m.get("gated")),
                pinned=bool(m.get("pinned", True)),
                note=str(m.get("note", "")),
                kind=str(m["source"]["kind"]),
                source=dict(m["source"]),
                files=tuple(
                    ModelFile(str(f["path"]), f.get("bytes"), f.get("sha256"))
                    for f in m.get("files") or ()
                ),
            )
        )
    return Manifest(
        models=tuple(models),
        licences=lic,
        no_weights=dict(data.get("no_weights") or {}),
        generated=str(data.get("generated", "")),
    )


_CACHED: Manifest | None = None


def load_manifest() -> Manifest:
    """The manifest shipped with this package (read once)."""
    global _CACHED
    if _CACHED is None:
        text = resources.files("live_action_aov.models").joinpath(MANIFEST_NAME).read_text("utf-8")
        _CACHED = parse_manifest(json.loads(text))
    return _CACHED


def select(manifest: Manifest, ids: Iterable[str] | None, default: bool = False) -> list[ModelSpec]:
    """Models by id (keeps manifest order); `default=True` adds the default set."""
    wanted = [i.strip() for i in (ids or []) if i and i.strip()]
    out: list[ModelSpec] = []
    if default:
        out.extend(manifest.default_set())
    for i in wanted:
        m = manifest.get(i)
        if m not in out:
            out.append(m)
    return out


# ---------------------------------------------------------------------------
# Where files live
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CacheDirs:
    hf_hub: Path
    torch_hub: Path

    @classmethod
    def default(cls) -> CacheDirs:
        """The folders the passes read today (env first, then the libraries' defaults)."""
        if os.environ.get("HF_HUB_CACHE"):
            hf = Path(os.environ["HF_HUB_CACHE"])
        else:
            home = os.environ.get("HF_HOME") or str(
                Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "huggingface"
            )
            hf = Path(home) / "hub"
        torch_home = os.environ.get("TORCH_HOME") or str(
            Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "torch"
        )
        return cls(hf_hub=hf, torch_hub=Path(torch_home) / "hub")

    @classmethod
    def from_root(cls, root: Path | str) -> CacheDirs:
        """One folder holding both caches: <root>/huggingface/hub and <root>/torch/hub.
        A run uses it with HF_HOME=<root>/huggingface and TORCH_HOME=<root>/torch."""
        r = Path(root)
        return cls(hf_hub=r / "huggingface" / "hub", torch_hub=r / "torch" / "hub")

    def env_lines(self) -> list[str]:
        return [
            f"HF_HOME={self.hf_hub.parent}",
            f"TORCH_HOME={self.torch_hub.parent}",
        ]


def _hf_repo_dir(hub: Path, repo: str) -> Path:
    return hub / ("models--" + repo.replace("/", "--"))


def _hub_code_dir_name(spec: ModelSpec) -> str | None:
    repo = spec.source.get("hub_repo")
    if not repo:
        return None
    owner, name = str(repo).split("/", 1)
    return f"{owner}_{name}_{spec.source.get('hub_ref') or 'main'}"


def file_rel(spec: ModelSpec, f: ModelFile) -> str:
    """Path of a file relative to the cache pair, the same inside a pack under `laov/`:
    huggingface/hub/models--a--b/snapshots/<rev>/<path> or torch/hub/checkpoints/<name>."""
    if spec.kind == "hf":
        return (
            f"huggingface/hub/models--{spec.repo.replace('/', '--')}/snapshots/"
            f"{spec.revision}/{f.path}"
        )
    return f"torch/hub/checkpoints/{f.path}"


def local_path(spec: ModelSpec, f: ModelFile, dirs: CacheDirs) -> Path:
    if spec.kind == "hf":
        return _hf_repo_dir(dirs.hf_hub, spec.repo) / "snapshots" / spec.revision / f.path
    return dirs.torch_hub / "checkpoints" / f.path


def sha256_file(path: Path, progress: Callable[[int], None] | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            if progress:
                progress(len(chunk))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Status / verify
# ---------------------------------------------------------------------------

# file states
OK = "ok"  # hashed and matches
PRESENT = "present"  # right size, not hashed (fast status)
MISSING = "missing"
WRONG_SIZE = "wrong size"
BAD_HASH = "bad hash"
NO_HASH = "no hash in manifest"


@dataclass
class FileStatus:
    file: ModelFile
    path: Path
    state: str
    bytes: int | None = None


@dataclass
class ModelStatus:
    spec: ModelSpec
    state: str  # installed | verified | missing | partial | broken | external | not pinned
    files: list[FileStatus] = field(default_factory=list)
    detail: str = ""
    other_revision: str = ""  # runs load this complete copy, not the pinned one

    @property
    def bad(self) -> bool:
        return self.state == "broken"


def _file_status(spec: ModelSpec, f: ModelFile, dirs: CacheDirs, deep: bool) -> FileStatus:
    p = local_path(spec, f, dirs)
    if not p.is_file():
        return FileStatus(f, p, MISSING)
    size = p.stat().st_size
    if f.bytes is not None and size != f.bytes:
        return FileStatus(f, p, WRONG_SIZE, size)
    if not deep:
        return FileStatus(f, p, PRESENT, size)
    if not f.sha256:
        return FileStatus(f, p, NO_HASH, size)
    return FileStatus(f, p, OK if sha256_file(p) == f.sha256 else BAD_HASH, size)


def _other_revision(spec: ModelSpec, dirs: CacheDirs) -> str:
    """When the cache's `main` points to another revision than the pinned one."""
    if spec.kind != "hf":
        return ""
    ref = _hf_repo_dir(dirs.hf_hub, spec.repo) / "refs" / "main"
    try:
        rev = ref.read_text().strip()
    except OSError:
        return ""
    return rev if rev and rev != spec.revision else ""


def _has_files(spec: ModelSpec, dirs: CacheDirs, revision: str) -> bool:
    """Every file of the model is in the cache at that revision."""
    snap = _hf_repo_dir(dirs.hf_hub, spec.repo) / "snapshots" / revision
    return all((snap / f.path).is_file() for f in spec.files)


def _external_status(spec: ModelSpec) -> ModelStatus:
    """A model that lives in its own environment: missing / installed when its
    pass can tell, "external" when only a server could (ComfyUI)."""
    from live_action_aov.core.pass_base import UtilityPass
    from live_action_aov.core.registry import get_registry

    where = str(spec.source.get("where", ""))
    for name in spec.passes:
        try:
            cls = get_registry().get_pass(name)
            if cls.missing_setup.__func__ is UtilityPass.missing_setup.__func__:  # type: ignore[attr-defined]
                continue
            why = cls.missing_setup()
        except Exception:
            continue
        return ModelStatus(spec, "missing" if why else "installed", detail=why or where)
    return ModelStatus(spec, "external", detail=where)


def model_status(spec: ModelSpec, dirs: CacheDirs, deep: bool = False) -> ModelStatus:
    """`deep=False`: presence + size (fast). `deep=True`: sha256 of every file."""
    if spec.kind == "external":
        return _external_status(spec)
    if not spec.pinned or not spec.files:
        return ModelStatus(spec, "not pinned", detail=spec.note)
    files = [_file_status(spec, f, dirs, deep) for f in spec.files]
    states = {fs.state for fs in files}
    if states <= {OK, PRESENT, NO_HASH}:
        state = "verified" if deep and states <= {OK, NO_HASH} else "installed"
    elif states == {MISSING}:
        state = "missing"
    elif states & {WRONG_SIZE, BAD_HASH}:
        state = "broken"
    else:
        state = "partial"
    detail = ""
    other = _other_revision(spec, dirs)
    if other and _has_files(spec, dirs, other):
        # Runs load a copy this app has not checked.
        if state == "verified":
            state = "installed"
        detail = (
            f"the cache's main revision is {other[:10]}, not the pinned "
            f"{spec.revision[:10]}: runs load {other[:10]}"
        )
        return ModelStatus(spec, state, files, detail, other)
    if other:
        # A run asked for a revision whose files are gone (or were never here).
        if state in ("verified", "installed"):
            state = "partial"
        detail = (
            f"the cache's main revision is {other[:10]}, which is not here: runs cannot "
            "find the files. Download it to repair this."
        )
    return ModelStatus(spec, state, files, detail)


def statuses(
    specs: Iterable[ModelSpec],
    dirs: CacheDirs | None = None,
    deep: bool = False,
    progress: Progress = _noop,
) -> list[ModelStatus]:
    dirs = dirs or CacheDirs.default()
    out = []
    for s in specs:
        if deep and s.files:
            progress(f"Checking {s.id} ({human_bytes(s.total_bytes)}) ...")
        out.append(model_status(s, dirs, deep=deep))
    return out


def verify_summary(sts: Iterable[ModelStatus]) -> str:
    """One line after a check: how many are here, missing, damaged."""
    groups = (
        ("here and OK", ("verified", "installed"), False),
        ("incomplete", ("partial",), True),
        ("missing", ("missing",), True),
        ("damaged", ("broken",), True),
        ("not checked from here", ("external", "not pinned"), True),
    )
    sts = list(sts)
    parts = []
    for word, states, names in groups:
        ids = [s.spec.id for s in sts if s.state in states]
        if ids or word == "here and OK":
            parts.append(f"{len(ids)} {word}" + (f" ({', '.join(ids)})" if names else ""))
    return f"Verify: {', '.join(parts)}."


def human_bytes(n: int | None) -> str:
    if not n:
        return "-"
    for unit, size in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= size:
            return f"{n / size:.2f} {unit}"
    return f"{n} B"


# ---------------------------------------------------------------------------
# Licence gate
# ---------------------------------------------------------------------------


class LicenceNotAcceptedError(RuntimeError):
    """A research-only or GPL model was asked for without an explicit yes."""


def licence_lines(spec: ModelSpec) -> list[str]:
    """What the artist reads before a model is fetched."""
    lic = spec.licence
    lines = [
        f"{spec.label} [{spec.id}]  {human_bytes(spec.total_bytes)}",
        f"  Licence: {lic.name} ({lic.id}) - {lic.short}",
        f"  Licence text: {lic.url}",
    ]
    if lic.note:
        lines.append(f"  {lic.note}")
    if lic.conditions:
        lines.append(f"  {lic.conditions} ({lic.terms_url})")
    if lic.attribution:
        lines.append(f"  {lic.attribution}")
    if not lic.commercial:
        lines.append("  For research only, not for paid work.")
    if spec.gated:
        lines.append(
            f"  The page asks for a login: log in and agree on {spec.page} yourself, "
            "then double-click login.bat in the LiveActionAOV folder (Linux: `uv run liveaov "
            "login`). Being logged in in the browser is not enough."
        )
    if spec.note:
        lines.append(f"  Note: {spec.note}")
    return lines


def is_accepted(spec: ModelSpec, accepted: Iterable[str]) -> bool:
    """A restricted model needs its model id, its licence id or `all` in `accepted`."""
    if not spec.licence.restricted:
        return True
    acc = {a.strip().lower() for a in accepted if a}
    return bool(acc & {"all", spec.id.lower(), spec.licence.id.lower()})


def check_accepted(specs: Iterable[ModelSpec], accepted: Iterable[str]) -> None:
    acc = list(accepted)
    refused = [s for s in specs if not is_accepted(s, acc)]
    if refused:
        names = ", ".join(f"{s.id} ({s.licence.id})" for s in refused)
        raise LicenceNotAcceptedError(
            f"Please read and accept the licence of these models first: {names}. They are "
            "for research only, or GPL. Then add --accept-licence <model or "
            "licence id>."
        )


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def _write_ref_main(dirs: CacheDirs, spec: ModelSpec) -> None:
    """Point `refs/main` at the pinned revision, so the passes (which load `main`,
    cache first) find the files without the network. A `main` whose own files are
    here is never changed; one that leads to files that are not here is repaired
    (a run that asked for a model its makers had moved leaves that behind)."""
    if not _has_files(spec, dirs, spec.revision):
        return
    other = _other_revision(spec, dirs)
    if other and _has_files(spec, dirs, other):
        return
    ref = _hf_repo_dir(dirs.hf_hub, spec.repo) / "refs" / "main"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(spec.revision, encoding="utf-8")


def _download_url(
    url: str,
    dest: Path,
    expect_sha: str | None,
    progress: Progress,
    follow: Follow | None = None,
    fresh: bool = False,
) -> None:
    """Stream a URL to a temp name beside `dest`, check the hash, then rename.
    A half file of an earlier try is continued (`fresh`: not)."""
    import urllib.error
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    have = tmp.stat().st_size if expect_sha and not fresh and tmp.is_file() else 0
    headers = {"User-Agent": "LiveActionAOV"} | ({"Range": f"bytes={have}-"} if have else {})
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)
    except urllib.error.HTTPError as e:
        if have and e.code == 416:  # the half file is no use to this server
            _download_url(url, dest, expect_sha, progress, follow, fresh=True)
            return
        raise
    with r:
        if have and r.status != 206:  # it sends the whole file again
            have = 0
        h = hashlib.sha256()
        if have:
            with open(tmp, "rb") as part:
                while chunk := part.read(8 * 1024 * 1024):
                    h.update(chunk)
        total = have + int(r.headers.get("Content-Length") or 0)
        start = follow.done if follow else 0
        if follow:
            raw = getattr(getattr(r, "fp", None), "raw", None)
            follow.use_socket(getattr(raw, "_sock", None))
            follow.set_done(start + have, resumed=have > 0)
        done = last = have
        with open(tmp, "ab" if have else "wb") as out:
            while chunk := r.read1(256 * 1024):
                out.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if follow:
                    follow.add(len(chunk))
                elif total and done - last > total // 10:
                    last = done
                    progress(f"  {dest.name}: {100 * done // total}%")
    if follow:
        follow.check()
    if done < total:  # keep what is there: the next try goes on
        raise ConnectionError(f"{dest.name}: the connection ended early")
    if expect_sha and h.hexdigest() != expect_sha:
        tmp.unlink(missing_ok=True)
        if have:  # the old half was bad
            if follow:
                follow.set_done(start)
            _download_url(url, dest, expect_sha, progress, follow, fresh=True)
            return
        raise RuntimeError(f"{dest.name}: downloaded file does not match its sha256")
    os.replace(tmp, dest)


def _ensure_hub_code(spec: ModelSpec, dirs: CacheDirs, progress: Progress) -> None:
    """torch.hub models also need their repository code (fetched by torch.hub)."""
    name = _hub_code_dir_name(spec)
    if not name or (dirs.torch_hub / name).is_dir():
        return
    import torch

    progress(f"  fetching the code of {spec.source['hub_repo']} (torch.hub)")
    old = torch.hub.get_dir()
    try:
        torch.hub.set_dir(str(dirs.torch_hub))
        torch.hub._get_cache_or_reload(
            f"{spec.source['hub_repo']}:{spec.source.get('hub_ref') or 'main'}",
            force_reload=False,
            trust_repo=True,
            verbose=False,
            skip_validation=True,
        )
    finally:
        torch.hub.set_dir(old)


def download(
    spec: ModelSpec,
    dirs: CacheDirs | None = None,
    accepted: Iterable[str] = (),
    progress: Progress = _noop,
    show_licence: bool = True,
    follow: Follow | None = None,
) -> ModelStatus:
    """Fetch one model at its pinned revision into the cache, then check every hash.

    Refuses (LicenceNotAcceptedError) a research-only / GPL model without an explicit
    yes, and refuses in offline mode. Files already there with the right hash are
    not fetched again. `follow` hears the bytes and can stop it
    (DownloadCancelledError); the next try goes on from there."""
    dirs = dirs or CacheDirs.default()
    if not spec.downloadable:
        raise RuntimeError(f"{spec.id}: cannot be downloaded from here ({spec.note or spec.kind})")
    check_accepted([spec], accepted)
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise RuntimeError("Offline mode is on: turn it off to download.")
    if show_licence:
        for line in licence_lines(spec):
            progress(line)
    if follow is not None:
        with follow.active():
            return _fetch(spec, dirs, progress, follow)
    return _fetch(spec, dirs, progress, None)


def _fetch(
    spec: ModelSpec, dirs: CacheDirs, progress: Progress, follow: Follow | None
) -> ModelStatus:
    current = model_status(spec, dirs, deep=True)
    need = [fs.file for fs in current.files if fs.state != OK]
    if follow:
        follow.begin(sum(f.bytes or 0 for f in need))
    if spec.kind == "hf":
        from huggingface_hub import hf_hub_download

        def fetch(f: ModelFile, again: bool = False) -> None:
            with named_reason(spec.repo):
                hf_hub_download(
                    spec.repo,
                    f.path,
                    revision=spec.revision,
                    cache_dir=str(dirs.hf_hub),
                    force_download=again,
                    tqdm_class=follow.bar() if follow else None,
                )

        prepare_hub()
        for f in need:
            progress(f"  downloading {spec.repo}/{f.path} ({human_bytes(f.bytes)})")
            fetch(f)
        st = model_status(spec, dirs, deep=True)
        bad = [fs.file for fs in st.files if fs.state in (WRONG_SIZE, BAD_HASH)]
        if follow and bad:  # an old half file was bad: once more, from zero
            follow.begin(sum(f.bytes or 0 for f in bad))
            for f in bad:
                fetch(f, again=True)
            st = model_status(spec, dirs, deep=True)
        if st.state != "broken":
            _write_ref_main(dirs, spec)
            if st.detail:  # what it said about `main` may be repaired now
                st = model_status(spec, dirs, deep=True)
    else:
        url = str(spec.source["url"])
        for f in need:
            progress(f"  downloading {f.path} ({human_bytes(f.bytes)})")
            with named_reason(spec.id):
                _download_url(url, local_path(spec, f, dirs), f.sha256, progress, follow)
        with named_reason(spec.id):
            _ensure_hub_code(spec, dirs, progress)
        st = model_status(spec, dirs, deep=True)
    progress(f"  {spec.id}: {st.state}")
    return st


@dataclass
class DownloadResult:
    spec: ModelSpec
    status: ModelStatus | None = None
    error: str = ""  # "" = it is here

    @property
    def ok(self) -> bool:
        return not self.error


def download_all(
    specs: Iterable[ModelSpec],
    dirs: CacheDirs | None = None,
    accepted: Iterable[str] = (),
    follow: Follow | None = None,
    progress: Progress = _noop,
    starting: Callable[[ModelSpec], None] = lambda spec: None,
    finished: Callable[[DownloadResult], None] = lambda result: None,
) -> list[DownloadResult]:
    """`download` for several models: one that fails does not stop the others.
    After a cancel the list ends with the last finished one."""
    out: list[DownloadResult] = []
    accepted = list(accepted)
    for spec in specs:
        if follow and follow.cancelled:
            break
        starting(spec)
        try:
            st = download(spec, dirs, accepted, progress, show_licence=False, follow=follow)
            bad = st.state not in ("verified", "installed")
            result = DownloadResult(
                spec, st, f"{spec.id}: the files on disk are {st.state}. Try again." if bad else ""
            )
        except DownloadCancelledError:
            break
        except Exception as e:
            result = DownloadResult(spec, None, reason_text(e))
        out.append(result)
        finished(result)
    return out


# ---------------------------------------------------------------------------
# Pack (export / import): the suite's level-3 layout
# ---------------------------------------------------------------------------


def _read_pack_manifest(pack: Path) -> dict[str, Any]:
    p = pack / PACK_MANIFEST
    if not p.is_file():
        return {"format": PACK_FORMAT, "files": []}
    data = json.loads(p.read_text(encoding="utf-8"))
    data.setdefault("files", [])
    return data


def _copy_checked(src: Path, dest: Path, expect_sha: str | None) -> str:
    """Copy to a temp name beside `dest`, hashing on the way; rename only when
    the hash matches (never a half file under the real name)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        while True:
            chunk = fi.read(8 * 1024 * 1024)
            if not chunk:
                break
            fo.write(chunk)
            h.update(chunk)
    digest = h.hexdigest()
    if expect_sha and digest != expect_sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{src}: sha256 does not match the manifest")
    os.replace(tmp, dest)
    shutil.copystat(src, dest)
    return digest


def _paid_work(lic: Licence) -> str:
    if not lic.commercial:
        return "no, research only"
    return f"yes, with conditions. {lic.conditions} ({lic.terms_url})" if lic.conditions else "yes"


def _licence_file_text(lic: Licence, specs: list[ModelSpec]) -> str:
    lines = [
        lic.name,
        f"Id: {lic.id}",
        f"Full text: {lic.url}",
        f"Use in paid work: {_paid_work(lic)}",
    ]
    if lic.copyleft:
        lines.append("Copyleft: yes (GPL terms apply to the code and weights)")
    if lic.note:
        lines.append(lic.note)
    lines.append("")
    lines.append("Covers these LiveActionAOV models in this pack:")
    lines.extend(f"  - {s.id}: {s.label} ({s.page})" for s in specs)
    return "\n".join(lines) + "\n"


@dataclass
class PackReport:
    copied: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # already there, same hash
    refused: list[str] = field(default_factory=list)  # with the reason
    bytes_copied: int = 0


def export_pack(
    specs: list[ModelSpec],
    dest: Path | str,
    dirs: CacheDirs | None = None,
    accepted: Iterable[str] = (),
    progress: Progress = _noop,
    app_version: str = "",
) -> PackReport:
    """Copy the given models from the cache into a pack folder.

    Layout (the Nuke suite's offline pack, level 3): `<pack>/MANIFEST.json`
    (every file: path, name, bytes, sha256, licence), `<pack>/LICENSES/`, and the
    app's files under `<pack>/laov/` as a ready Hugging Face + torch hub cache
    (`laov/huggingface/hub`, `laov/torch/hub`). The suite's own folders
    (`diffusion_models/`, `loras/` ...) and their MANIFEST entries are kept."""
    dirs = dirs or CacheDirs.default()
    pack = Path(dest)
    check_accepted(specs, accepted)
    pack.mkdir(parents=True, exist_ok=True)
    data = _read_pack_manifest(pack)
    by_path = {e["path"]: e for e in data["files"]}
    report = PackReport()
    for spec in specs:
        if not spec.downloadable:
            report.refused.append(f"{spec.id}: {spec.kind}, not in the cache")
            continue
        st = model_status(spec, dirs, deep=False)
        if st.state not in ("installed",):
            report.refused.append(f"{spec.id}: {st.state} here; download or import it first")
            continue
        progress(f"Exporting {spec.id} ({human_bytes(spec.total_bytes)}) ...")
        for f in spec.files:
            rel = f"{PACK_PREFIX}/{file_rel(spec, f)}"
            out = pack / rel
            old = by_path.get(rel)
            if (
                out.is_file()
                and old
                and old.get("sha256") == f.sha256
                and out.stat().st_size == f.bytes
            ):
                report.skipped.append(rel)
                continue
            digest = _copy_checked(local_path(spec, f, dirs), out, f.sha256)
            by_path[rel] = {
                "path": rel,
                "name": Path(f.path).name,
                "bytes": out.stat().st_size,
                "sha256": digest,
                "licence": spec.licence.id,
                "model": spec.id,
                "app": "laov",
            }
            report.copied.append(rel)
            report.bytes_copied += out.stat().st_size
        if spec.kind == "hf":
            ref = (
                pack
                / PACK_PREFIX
                / "huggingface"
                / "hub"
                / ("models--" + spec.repo.replace("/", "--"))
                / "refs"
                / "main"
            )
            ref.parent.mkdir(parents=True, exist_ok=True)
            if not ref.exists():
                ref.write_text(spec.revision, encoding="utf-8")
        code = _hub_code_dir_name(spec)
        if code and (dirs.torch_hub / code).is_dir():
            src_dir = dirs.torch_hub / code
            for p in sorted(src_dir.rglob("*")):
                if not p.is_file() or "__pycache__" in p.parts or ".git" in p.parts:
                    continue
                rel = f"{PACK_PREFIX}/torch/hub/{code}/{p.relative_to(src_dir).as_posix()}"
                out = pack / rel
                if out.is_file() and rel in by_path and out.stat().st_size == p.stat().st_size:
                    report.skipped.append(rel)
                    continue
                digest = _copy_checked(p, out, None)
                by_path[rel] = {
                    "path": rel,
                    "name": p.name,
                    "bytes": out.stat().st_size,
                    "sha256": digest,
                    "licence": spec.licence.id,
                    "model": spec.id,
                    "app": "laov",
                    "kind": "code",
                }
                report.copied.append(rel)
                report.bytes_copied += out.stat().st_size
    # Licence files: one per licence, listing every app model of the pack under it.
    in_pack = {e.get("model") for e in by_path.values() if e.get("app") == "laov"}
    manifest = load_manifest()
    lic_dir = pack / LICENCES_DIR
    lic_dir.mkdir(exist_ok=True)
    licences: dict[str, Any] = dict(data.get("licences") or {})
    for lid, lic in manifest.licences.items():
        members = [m for m in manifest.models if m.licence.id == lid and m.id in in_pack]
        if not members:
            continue
        (lic_dir / f"laov_{lid}.txt").write_text(_licence_file_text(lic, members), encoding="utf-8")
        licences[lid] = {
            "name": lic.name,
            "url": lic.url,
            "commercial": lic.commercial,
            "copyleft": lic.copyleft,
            "file": f"{LICENCES_DIR}/laov_{lid}.txt",
        }
        if lic.conditions:
            licences[lid]["conditions"] = f"{lic.conditions} ({lic.terms_url})"
        if lic.folder:  # the pack hands the model on: its licence and notice go along
            for name in ("LICENSE.txt", "NOTICE.txt"):
                text = resources.files(_LICENCE_TEXTS).joinpath(lic.folder, name)
                (lic_dir / f"laov_{lid}_{name}").write_bytes(text.read_bytes())
    data["format"] = PACK_FORMAT
    data["updated"] = _dt.datetime.now().isoformat(timespec="seconds")
    data["licences"] = licences
    data["laov"] = {
        "app_version": app_version,
        "manifest_generated": manifest.generated,
        "models": sorted(m for m in in_pack if m),
        "use_directly": "HF_HUB_CACHE=<pack>/laov/huggingface/hub, TORCH_HOME=<pack>/laov/torch",
    }
    data["files"] = sorted(by_path.values(), key=lambda e: e["path"])
    tmp = pack / (PACK_MANIFEST + ".part")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, pack / PACK_MANIFEST)
    return report


def pack_models(pack: Path | str) -> list[str]:
    """The app model ids a pack folder holds (from its MANIFEST.json)."""
    data = _read_pack_manifest(Path(pack))
    return sorted({e["model"] for e in data["files"] if e.get("app") == "laov" and e.get("model")})


def _inside(root: Path, rel: str) -> Path | None:
    """`root / rel` when it stays inside `root` (no `..`, no absolute or drive
    path), else None. Pack paths are data from another machine."""
    parts = Path(rel.replace("\\", "/")).parts
    if not rel or Path(rel).is_absolute() or Path(rel).drive or ".." in parts:
        return None
    out = (root / rel).resolve()
    base = root.resolve()
    return out if out == base or base in out.parents else None


def import_pack(
    pack: Path | str,
    dirs: CacheDirs | None = None,
    ids: Iterable[str] | None = None,
    accepted: Iterable[str] = (),
    progress: Progress = _noop,
) -> PackReport:
    """Copy the app's models from a pack folder into a cache, checking every hash.

    Only files this version knows (same path and sha256 as its manifest) are
    taken, plus the torch.hub code those models need. A file already in the cache
    with the right hash is skipped; one with another content is left alone and
    reported, never overwritten."""
    dirs = dirs or CacheDirs.default()
    src = Path(pack)
    data = _read_pack_manifest(src)
    if not data["files"]:
        raise RuntimeError(f"{src}: no {PACK_MANIFEST}, or it lists no files")
    manifest = load_manifest()
    wanted = set(ids or []) or set(pack_models(src))
    specs = [manifest.get(i) for i in sorted(wanted) if i in manifest.ids()]
    unknown = sorted(wanted - set(manifest.ids()))
    check_accepted(specs, accepted)
    report = PackReport()
    report.refused.extend(f"{u}: not a model this version knows" for u in unknown)
    entries = [e for e in data["files"] if e.get("app") == "laov" and e.get("model") in wanted]
    for spec in specs:
        progress(f"Importing {spec.id} ({human_bytes(spec.total_bytes)}) ...")
        expected = {f"{PACK_PREFIX}/{file_rel(spec, f)}": f for f in spec.files}
        for rel, f in expected.items():
            e = next((x for x in entries if x["path"] == rel), None)
            if e is None or not (src / rel).is_file():
                report.refused.append(f"{rel}: not in the pack")
                continue
            if f.sha256 and e.get("sha256") != f.sha256:
                report.refused.append(f"{rel}: another version of the file than this app expects")
                continue
            dest = local_path(spec, f, dirs)
            if dest.is_file():
                if f.sha256 and sha256_file(dest) == f.sha256:
                    report.skipped.append(rel)
                else:
                    report.refused.append(f"{dest}: already there with other content, left as is")
                continue
            _copy_checked(src / rel, dest, f.sha256 or e.get("sha256"))
            report.copied.append(rel)
            report.bytes_copied += dest.stat().st_size
        if spec.kind == "hf":
            _write_ref_main(dirs, spec)
        code = _hub_code_dir_name(spec)
        if code:
            prefix = f"{PACK_PREFIX}/torch/hub/{code}/"
            code_root = dirs.torch_hub / code
            for e in entries:
                if not (e["path"].startswith(prefix) and e.get("model") == spec.id):
                    continue
                source = _inside(src, e["path"])
                code_dest = _inside(code_root, e["path"][len(prefix) :])
                if source is None or code_dest is None:
                    report.refused.append(f"{e['path']}: path leaves the pack or the cache")
                    continue
                if not e.get("sha256") or not source.is_file():
                    report.refused.append(f"{e['path']}: not in the pack, or no sha256")
                    continue
                if code_dest.is_file():
                    if sha256_file(code_dest) == e["sha256"]:
                        report.skipped.append(e["path"])
                    else:
                        report.refused.append(
                            f"{code_dest}: already there with other content, left as is"
                        )
                    continue
                _copy_checked(source, code_dest, e["sha256"])
                report.copied.append(e["path"])
                report.bytes_copied += code_dest.stat().st_size
    return report


__all__ = [
    "PACK_FORMAT",
    "PACK_MANIFEST",
    "CacheDirs",
    "Licence",
    "LicenceNotAcceptedError",
    "Manifest",
    "ModelFile",
    "ModelSpec",
    "ModelStatus",
    "PackReport",
    "check_accepted",
    "download",
    "export_pack",
    "file_rel",
    "human_bytes",
    "import_pack",
    "is_accepted",
    "licence_lines",
    "load_manifest",
    "local_path",
    "model_status",
    "pack_models",
    "parse_manifest",
    "select",
    "sha256_file",
    "statuses",
]
