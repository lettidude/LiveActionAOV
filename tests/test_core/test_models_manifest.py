"""models_manifest.json + the model manager (list / verify / licence gate / pack).

No network: the pack round trip runs on a fake manifest over tiny files in a
temp cache. The real manifest is only read.
"""

from __future__ import annotations

import hashlib
import json
import re
from importlib.metadata import entry_points
from pathlib import Path

import pytest
from typer.testing import CliRunner

from live_action_aov.core.pass_base import UtilityPass
from live_action_aov.core.registry import get_registry
from live_action_aov.models import manager as mm

runner = CliRunner()


def _real_passes() -> list[str]:
    return sorted(ep.name for ep in entry_points(group="live_action_aov.passes"))


def _loads_weights(cls: type) -> bool:
    return any(
        ("_load_model" in c.__dict__ or "prefetch_weights" in c.__dict__)
        for c in cls.__mro__
        if c is not UtilityPass
    )


# ---------------------------------------------------------------- real manifest


def test_manifest_loads_and_is_well_formed() -> None:
    m = mm.load_manifest()
    assert m.models, "empty manifest"
    assert len(set(m.ids())) == len(m.ids()), "duplicate model ids"
    for s in m.models:
        assert s.passes, s.id
        if s.kind == "hf" and s.pinned:
            assert re.fullmatch(r"[0-9a-f]{40}", s.revision), f"{s.id}: revision not pinned"
        if s.pinned and s.kind in ("hf", "torch_checkpoint"):
            assert s.files, s.id
            for f in s.files:
                assert f.bytes and f.bytes > 0, (s.id, f.path)
                assert f.sha256 and re.fullmatch(r"[0-9a-f]{64}", f.sha256), (s.id, f.path)
        if s.kind == "torch_checkpoint":
            assert str(s.source.get("url", "")).startswith("https://"), s.id


def test_every_weight_loading_pass_has_a_manifest_entry() -> None:
    """A pass that loads weights must be listed (or declared weight-free), so
    `models verify / export` never miss what an offline run needs."""
    m = mm.load_manifest()
    covered = m.covered_passes()
    registry = get_registry()
    missing = [
        n for n in _real_passes() if _loads_weights(registry.get_pass(n)) and n not in covered
    ]
    assert not missing, (
        f"Passes that load weights but have no entry in models_manifest.json: {missing}. "
        "Add them to scripts/build_models_manifest.py and rebuild."
    )


def test_manifest_names_only_registered_passes() -> None:
    real = set(_real_passes())
    m = mm.load_manifest()
    for s in m.models:
        assert set(s.passes) <= real, (s.id, set(s.passes) - real)
    assert set(m.no_weights) <= real


def test_licences_agree_with_the_passes() -> None:
    """A pass is as strict as the strictest model it loads: a non-commercial pass has
    a non-commercial model, and a pass without one is not held back by its models."""
    registry = get_registry()
    models = mm.load_manifest().models
    for s in models:
        for p in s.passes:
            lic = registry.get_pass(p).declared_license()
            if not lic.commercial_use:
                assert any(not m.licence.commercial for m in models if p in m.passes), p
            if lic.spdx.upper().startswith("GPL"):
                assert s.licence.copyleft, (s.id, p)


def test_default_set_is_commercial_safe_and_covers_prefetch_default() -> None:
    from live_action_aov.cli.app import _DEFAULT_PREFETCH

    m = mm.load_manifest()
    for s in m.default_set():
        assert not s.licence.restricted, s.id
        assert s.downloadable, s.id
    default_passes = {p for s in m.default_set() for p in s.passes}
    assert set(_DEFAULT_PREFETCH) <= default_passes, set(_DEFAULT_PREFETCH) - default_passes


def test_megaflow_is_not_in_the_default_set_but_stays_available() -> None:
    from live_action_aov.cli.app import _DEFAULT_PREFETCH
    from live_action_aov.models.readiness import _wanted_models

    m = mm.load_manifest()
    default = {s.id for s in m.default_set()}
    assert "raft_large" in default, "motion still works out of the box"
    assert not {"megaflow", "resnet34_imagenet"} & default
    assert "flow_megaflow" not in _DEFAULT_PREFETCH and "flow" in _DEFAULT_PREFETCH
    # Nothing in the default set is left without its backbone.
    assert m.get("resnet34_imagenet").passes == ("flow_megaflow",)
    # Picked by hand, both files are known and can be fetched.
    assert {s.id for s in _wanted_models("flow_megaflow")} == {"megaflow", "resnet34_imagenet"}
    assert all(s.downloadable and not s.licence.restricted for s in _wanted_models("flow_megaflow"))


def test_megaflow_has_the_same_terms_everywhere() -> None:
    from live_action_aov.licences import MEGAFLOW

    spec = mm.load_manifest().get("megaflow")
    declared = get_registry().get_pass("flow_megaflow").declared_license()
    assert declared.level == "conditions" and declared.spdx == "Apache-2.0"
    assert spec.licence.conditions == declared.conditions == MEGAFLOW.line
    assert spec.licence.terms_url == declared.terms_url == MEGAFLOW.url
    assert (spec.licence.attribution, spec.licence.folder) == (
        MEGAFLOW.attribution,
        MEGAFLOW.folder,
    )
    text = "\n".join(mm.licence_lines(spec))
    assert "Apache-2.0" in text and "Check with them before paid work" in text
    assert "commercial OK" not in text
    for name in ("LICENSE.txt", "NOTICE.txt"):
        assert "Apache License" in MEGAFLOW.file(name).read_text(encoding="utf-8")


def test_restricted_models_are_counted() -> None:
    m = mm.load_manifest()
    restricted = {s.id for s in m.models if s.licence.restricted}
    assert {
        "dsine",
        "rvm_mobilenetv3",
        "depthcrafter",
        "svd_xt",
        "depthpro",
        "moge3_vitl",
    } <= restricted
    free = {"sam3", "da3metric_large", "litecalib_vitl", "raft_large", "normalcrafter"}
    assert not (free & restricted)
    assert not [s.id for s in m.models if s.default_set and s.licence.restricted]


def test_depthcrafter_weights_have_the_licence_the_pass_declares() -> None:
    lic = mm.load_manifest().get("depthcrafter").licence
    assert lic.id == get_registry().get_pass("depthcrafter").declared_license().spdx
    assert lic.restricted and not lic.commercial


def test_normalcrafter_has_the_same_terms_everywhere() -> None:
    from live_action_aov.licences import STABILITY

    lic = mm.load_manifest().get("normalcrafter").licence
    declared = get_registry().get_pass("normalcrafter").declared_license()
    assert lic.conditions == declared.conditions == STABILITY.line
    assert lic.terms_url == declared.terms_url == STABILITY.url
    assert (lic.attribution, lic.folder) == (STABILITY.attribution, STABILITY.folder)
    text = "\n".join(mm.licence_lines(mm.load_manifest().get("normalcrafter")))
    assert STABILITY.line in text and STABILITY.url in text and "Apache-2.0" in text


def test_the_stability_licence_and_notice_ship_with_the_app() -> None:
    from live_action_aov.licences import STABILITY

    licence = STABILITY.file("LICENSE.txt").read_text(encoding="utf-8")
    notice = STABILITY.file("NOTICE.txt").read_text(encoding="utf-8")
    assert "STABILITY AI COMMUNITY LICENSE AGREEMENT" in licence
    # The sentence the licence asks for, word for word, and its attribution.
    assert notice.splitlines()[0] in licence
    assert notice.startswith("This Stability AI Model is licensed under")
    assert STABILITY.attribution in licence and STABILITY.attribution in notice


# ---------------------------------------------------------------- licence gate


def test_restricted_model_needs_explicit_yes() -> None:
    m = mm.load_manifest()
    dsine = m.get("dsine")
    rvm = m.get("rvm_mobilenetv3")
    assert not mm.is_accepted(dsine, [])
    assert not mm.is_accepted(rvm, ["dsine"])
    assert mm.is_accepted(dsine, ["dsine"])
    assert mm.is_accepted(dsine, [dsine.licence.id])
    assert mm.is_accepted(rvm, ["ALL"])
    assert mm.is_accepted(m.get("sam3"), [])
    with pytest.raises(mm.LicenceNotAcceptedError):
        mm.check_accepted([dsine, m.get("sam3")], [])


def test_download_refuses_restricted_before_any_network(tmp_path: Path) -> None:
    dsine = mm.load_manifest().get("dsine")
    with pytest.raises(mm.LicenceNotAcceptedError):
        mm.download(dsine, mm.CacheDirs.from_root(tmp_path), accepted=[])
    assert not any(tmp_path.rglob("*")), "nothing may be written before the licence yes"


def test_cli_download_refuses_without_flag(tmp_path: Path) -> None:
    from live_action_aov.cli.app import app

    r = runner.invoke(app, ["models", "download", "dsine", "--root", str(tmp_path)])
    assert r.exit_code == 2, r.stdout
    assert "Licence" in r.stdout and "--accept-licence" in r.stdout
    assert not any(tmp_path.rglob("*"))


def test_cli_download_with_flag_still_refuses_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from live_action_aov.cli.app import app

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    r = runner.invoke(
        app,
        ["models", "download", "dsine", "--accept-licence", "dsine", "--root", str(tmp_path)],
    )
    assert r.exit_code == 1
    assert "Offline mode" in r.stdout


def test_prefetch_all_skips_noncommercial_and_gpl() -> None:
    from live_action_aov.cli.app import _restricted_licence

    registry = get_registry()
    restricted = {n for n in _real_passes() if _restricted_licence(registry.get_pass(n))}
    assert {"dsine", "rvm_refiner", "depthcrafter", "depthpro", "moge3"} <= restricted
    assert "normalcrafter" not in restricted
    assert not ({"sam3_matte", "da3_metric", "video_depth_steady", "flow"} & restricted)


def test_cli_models_list_runs(tmp_path: Path) -> None:
    from live_action_aov.cli.app import app

    r = runner.invoke(app, ["models", "list", "--root", str(tmp_path)])
    assert r.exit_code == 0, r.stdout
    assert "missing" in r.stdout and "research-only" in r.stdout
    assert "Powered by Stability AI" in " ".join(r.stdout.split())


# ---------------------------------------------------------------- pack round trip


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


REV = "a" * 40
HF_BYTES = b"fake safetensors"
CKPT_BYTES = b"fake checkpoint"
NC_BYTES = b"fake nc weights"


def _fake_manifest() -> mm.Manifest:
    return mm.parse_manifest(
        {
            "generated": "2026-11-30",
            "licences": {
                "MIT": {"name": "MIT", "url": "u", "commercial": True, "copyleft": False},
                "NC": {"name": "NC", "url": "u", "commercial": False, "copyleft": False},
            },
            "models": [
                {
                    "id": "hfm",
                    "passes": ["p1"],
                    "licence": "MIT",
                    "default_set": True,
                    "source": {"kind": "hf", "repo": "org/model", "revision": REV},
                    "files": [
                        {
                            "path": "sub/w.safetensors",
                            "bytes": len(HF_BYTES),
                            "sha256": _sha(HF_BYTES),
                        }
                    ],
                },
                {
                    "id": "ckpt",
                    "passes": ["p2"],
                    "licence": "MIT",
                    "default_set": True,
                    "source": {"kind": "torch_checkpoint", "url": "https://example.invalid/c.pth"},
                    "files": [
                        {"path": "c.pth", "bytes": len(CKPT_BYTES), "sha256": _sha(CKPT_BYTES)}
                    ],
                },
                {
                    "id": "ncm",
                    "passes": ["p3"],
                    "licence": "NC",
                    "default_set": False,
                    "source": {"kind": "torch_checkpoint", "url": "https://example.invalid/n.pth"},
                    "files": [{"path": "n.pth", "bytes": len(NC_BYTES), "sha256": _sha(NC_BYTES)}],
                },
            ],
        }
    )


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[mm.Manifest, mm.CacheDirs]:
    man = _fake_manifest()
    monkeypatch.setattr(mm, "load_manifest", lambda: man)
    dirs = mm.CacheDirs.from_root(tmp_path / "cache")
    snap = dirs.hf_hub / "models--org--model" / "snapshots" / REV / "sub"
    snap.mkdir(parents=True)
    (snap / "w.safetensors").write_bytes(HF_BYTES)
    (dirs.hf_hub / "models--org--model" / "refs").mkdir()
    (dirs.hf_hub / "models--org--model" / "refs" / "main").write_text(REV)
    ck = dirs.torch_hub / "checkpoints"
    ck.mkdir(parents=True)
    (ck / "c.pth").write_bytes(CKPT_BYTES)
    (ck / "n.pth").write_bytes(NC_BYTES)
    return man, dirs


def test_status_and_verify(fake: tuple[mm.Manifest, mm.CacheDirs]) -> None:
    man, dirs = fake
    sts = {s.spec.id: s for s in mm.statuses(man.models, dirs, deep=True)}
    assert sts["hfm"].state == "verified"
    assert sts["ckpt"].state == "verified"
    (dirs.torch_hub / "checkpoints" / "c.pth").write_bytes(b"X" * len(CKPT_BYTES))
    assert mm.model_status(man.get("ckpt"), dirs, deep=True).state == "broken"
    assert mm.model_status(man.get("ckpt"), dirs, deep=False).state == "installed"


def _hub_with(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Hugging Face without a network: the pinned revision has the file, `main` lost it."""
    import huggingface_hub

    asked: list[str] = []

    def get(repo: str, name: str, *, revision: str, cache_dir: str, **_: object) -> str:
        asked.append(revision)
        assert revision == REV, "only the pinned revision has the file"
        out = Path(cache_dir) / "models--org--model" / "snapshots" / revision / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(HF_BYTES)
        return str(out)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", get)
    monkeypatch.setattr(mm, "prepare_hub", lambda: None)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    return asked


GONE = "b" * 40


@pytest.mark.parametrize("run_first", [False, True])
def test_download_works_before_and_after_a_failed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_first: bool
) -> None:
    """A run that got a 404 leaves `refs/main` on a revision without files. The
    download has to repair that, or every next run fails again."""
    asked = _hub_with(monkeypatch)
    spec = _fake_manifest().get("hfm")
    dirs = mm.CacheDirs.from_root(tmp_path / "cache")
    ref = dirs.hf_hub / "models--org--model" / "refs" / "main"
    if run_first:
        ref.parent.mkdir(parents=True)
        ref.write_text(GONE)
        assert mm.model_status(spec, dirs).state == "missing"
    st = mm.download(spec, dirs)
    assert ref.read_text() == REV
    assert (st.state, st.detail) == ("verified", "")
    assert asked == [REV]


def test_a_lost_main_is_not_shown_as_fine_and_the_download_repairs_it(
    fake: tuple[mm.Manifest, mm.CacheDirs], monkeypatch: pytest.MonkeyPatch
) -> None:
    man, dirs = fake
    asked = _hub_with(monkeypatch)
    ref = dirs.hf_hub / "models--org--model" / "refs" / "main"
    ref.write_text(GONE)
    for deep in (False, True):
        st = mm.model_status(man.get("hfm"), dirs, deep=deep)
        assert st.state == "partial" and "Download it to repair" in st.detail
    assert mm.download(man.get("hfm"), dirs).state == "verified"
    assert ref.read_text() == REV and asked == [], "repaired without fetching it again"


def test_a_complete_other_revision_is_left_alone_and_never_verified(
    fake: tuple[mm.Manifest, mm.CacheDirs], monkeypatch: pytest.MonkeyPatch
) -> None:
    man, dirs = fake
    _hub_with(monkeypatch)
    repo = dirs.hf_hub / "models--org--model"
    other = repo / "snapshots" / GONE / "sub" / "w.safetensors"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"the makers' newer file")
    (repo / "refs" / "main").write_text(GONE)
    st = mm.download(man.get("hfm"), dirs)
    assert st.state == "installed" and st.other_revision == GONE and "runs load" in st.detail
    assert (repo / "refs" / "main").read_text() == GONE


def test_export_import_round_trip(fake: tuple[mm.Manifest, mm.CacheDirs], tmp_path: Path) -> None:
    man, dirs = fake
    pack = tmp_path / "pack"
    # A suite file already in the pack (level-3 layout) must survive.
    pack.mkdir()
    (pack / "loras").mkdir()
    (pack / "loras" / "x.safetensors").write_bytes(b"suite")
    (pack / "MANIFEST.json").write_text(
        json.dumps(
            {
                "files": [
                    {
                        "path": "loras/x.safetensors",
                        "name": "x.safetensors",
                        "bytes": 5,
                        "sha256": _sha(b"suite"),
                    }
                ]
            }
        )
    )
    with pytest.raises(mm.LicenceNotAcceptedError):
        mm.export_pack(list(man.models), pack, dirs, accepted=[])
    rep = mm.export_pack(list(man.models), pack, dirs, accepted=["ncm"])
    assert not rep.refused, rep.refused
    data = json.loads((pack / "MANIFEST.json").read_text())
    paths = {e["path"]: e for e in data["files"]}
    assert "loras/x.safetensors" in paths
    hf_rel = f"laov/huggingface/hub/models--org--model/snapshots/{REV}/sub/w.safetensors"
    assert paths[hf_rel]["sha256"] == _sha(HF_BYTES)
    assert paths[hf_rel]["licence"] == "MIT" and paths[hf_rel]["name"] == "w.safetensors"
    assert (pack / "laov/huggingface/hub/models--org--model/refs/main").read_text() == REV
    assert (pack / "LICENSES" / "laov_NC.txt").is_file()
    assert "research only" in (pack / "LICENSES" / "laov_NC.txt").read_text()

    # Import into an empty folder: same files, same hashes.
    empty = mm.CacheDirs.from_root(tmp_path / "empty")
    with pytest.raises(mm.LicenceNotAcceptedError):
        mm.import_pack(pack, empty, accepted=[])
    rep = mm.import_pack(pack, empty, ids=["hfm", "ckpt"], accepted=[])
    assert not rep.refused, rep.refused
    assert len(rep.copied) == 2
    for s in ("hfm", "ckpt"):
        assert mm.model_status(man.get(s), empty, deep=True).state == "verified"
    assert (empty.hf_hub / "models--org--model" / "refs" / "main").read_text() == REV
    assert not (empty.torch_hub / "checkpoints" / "n.pth").exists()

    # Again: nothing copied; a file with other content is left alone.
    (empty.torch_hub / "checkpoints" / "c.pth").write_bytes(b"other content!!")
    rep = mm.import_pack(pack, empty, ids=["hfm", "ckpt"], accepted=[])
    assert rep.skipped and not rep.copied
    assert any("left as is" in r for r in rep.refused)
    assert (empty.torch_hub / "checkpoints" / "c.pth").read_bytes() == b"other content!!"


def test_import_refuses_files_of_another_version(
    fake: tuple[mm.Manifest, mm.CacheDirs], tmp_path: Path
) -> None:
    man, dirs = fake
    pack = tmp_path / "pack"
    mm.export_pack([man.get("ckpt")], pack, dirs)
    data = json.loads((pack / "MANIFEST.json").read_text())
    for e in data["files"]:
        e["sha256"] = "0" * 64
    (pack / "MANIFEST.json").write_text(json.dumps(data))
    rep = mm.import_pack(pack, mm.CacheDirs.from_root(tmp_path / "e"), ids=["ckpt"])
    assert rep.refused and not rep.copied


def test_export_refuses_missing_models(
    fake: tuple[mm.Manifest, mm.CacheDirs], tmp_path: Path
) -> None:
    man, _dirs = fake
    rep = mm.export_pack(
        [man.get("hfm")], tmp_path / "p", mm.CacheDirs.from_root(tmp_path / "nothing")
    )
    assert rep.refused and not rep.copied


# ---------------------------------------------------------------- hub code in packs


def _hub_manifest() -> mm.Manifest:
    return mm.parse_manifest(
        {
            "licences": {"MIT": {"name": "MIT", "url": "u", "commercial": True}},
            "models": [
                {
                    "id": "hubm",
                    "passes": ["p"],
                    "licence": "MIT",
                    "source": {
                        "kind": "torch_checkpoint",
                        "url": "https://example.invalid/h.pth",
                        "hub_repo": "own/repo",
                        "hub_ref": "main",
                    },
                    "files": [
                        {"path": "h.pth", "bytes": len(CKPT_BYTES), "sha256": _sha(CKPT_BYTES)}
                    ],
                }
            ],
        }
    )


@pytest.fixture
def hub_pack(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[mm.Manifest, Path]:
    man = _hub_manifest()
    monkeypatch.setattr(mm, "load_manifest", lambda: man)
    dirs = mm.CacheDirs.from_root(tmp_path / "cache")
    (dirs.torch_hub / "checkpoints").mkdir(parents=True)
    (dirs.torch_hub / "checkpoints" / "h.pth").write_bytes(CKPT_BYTES)
    (dirs.torch_hub / "own_repo_main").mkdir()
    (dirs.torch_hub / "own_repo_main" / "hubconf.py").write_text("PACK = 1\n")
    pack = tmp_path / "pack"
    rep = mm.export_pack([man.get("hubm")], pack, dirs)
    assert not rep.refused and "laov/torch/hub/own_repo_main/hubconf.py" in rep.copied
    return man, pack


def test_import_rejects_hub_code_paths_that_leave_the_cache(
    hub_pack: tuple[mm.Manifest, Path], tmp_path: Path
) -> None:
    _man, pack = hub_pack
    evil_rel = "laov/torch/hub/own_repo_main/../../../../../evil.txt"
    payload = pack / "evil.txt"
    payload.write_text("x")
    data = json.loads((pack / "MANIFEST.json").read_text())
    data["files"].append(
        {"path": evil_rel, "bytes": 1, "sha256": _sha(b"x"), "model": "hubm", "app": "laov"}
    )
    (pack / "MANIFEST.json").write_text(json.dumps(data))
    root = tmp_path / "deep" / "import"
    rep = mm.import_pack(pack, mm.CacheDirs.from_root(root), ids=["hubm"])
    assert any("leaves" in r for r in rep.refused)
    assert not list(tmp_path.glob("deep/**/evil.txt")) and not (tmp_path / "evil.txt").exists()
    assert (root / "torch" / "hub" / "own_repo_main" / "hubconf.py").read_text() == "PACK = 1\n"


def test_import_reports_stale_hub_code(hub_pack: tuple[mm.Manifest, Path], tmp_path: Path) -> None:
    _man, pack = hub_pack
    empty = mm.CacheDirs.from_root(tmp_path / "e")
    (empty.torch_hub / "own_repo_main").mkdir(parents=True)
    (empty.torch_hub / "own_repo_main" / "hubconf.py").write_text("OLD = 1\n")
    rep = mm.import_pack(pack, empty, ids=["hubm"])
    assert any("other content" in r for r in rep.refused)
    assert "laov/torch/hub/own_repo_main/hubconf.py" not in rep.skipped
    assert (empty.torch_hub / "own_repo_main" / "hubconf.py").read_text() == "OLD = 1\n"


def test_a_pack_carries_the_licence_copy_of_a_model_with_terms(
    fake: tuple[mm.Manifest, mm.CacheDirs], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The pack hands the model on: agreement and notice go along, no tick asked."""
    import dataclasses

    from live_action_aov.licences import STABILITY

    man, dirs = fake
    terms = mm.Licence("T", "Terms", "u", True, False, "", "Do this", "t", "By T", STABILITY.folder)
    spec = dataclasses.replace(man.get("hfm"), licence=terms)
    with_terms = dataclasses.replace(man, models=(spec,), licences={"T": terms})
    monkeypatch.setattr(mm, "load_manifest", lambda: with_terms)
    pack = tmp_path / "pack"
    mm.export_pack([spec], pack, dirs)
    for name in ("LICENSE.txt", "NOTICE.txt"):
        assert (pack / "LICENSES" / f"laov_T_{name}").read_bytes() == (
            STABILITY.file(name).read_bytes()
        )
    assert "on conditions. Do this (t)" in (pack / "LICENSES" / "laov_T.txt").read_text()
    assert json.loads((pack / "MANIFEST.json").read_text())["licences"]["T"]["commercial"] is True
