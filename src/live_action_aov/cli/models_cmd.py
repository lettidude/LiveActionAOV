# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""`liveaov models list | verify | download | export | import`.

A thin front door over `live_action_aov.models.manager` (the GUI Models
window uses the same functions).
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from live_action_aov.models import manager as mm

models_app = typer.Typer(
    help="Model files: list them, check them, download them, move them to an offline machine.",
    no_args_is_help=True,
)
console = Console()

_ROOT_HELP = (
    "Use another models folder instead of the usual cache: <root>/huggingface/hub and "
    "<root>/torch/hub. Run with HF_HOME=<root>/huggingface and TORCH_HOME=<root>/torch."
)
_ACCEPT_HELP = (
    "Say yes to a research-only or GPL licence: a model id, a licence id, or `all`. "
    "Comma-separated or repeated. Read the licence first: it is printed."
)


def _say(msg: str) -> None:
    """Plain text: model ids in [brackets] must not read as rich markup."""
    console.print(msg, markup=False, highlight=False)


def _dirs(root: Path | None) -> mm.CacheDirs:
    return mm.CacheDirs.from_root(root) if root else mm.CacheDirs.default()


def _split(values: list[str] | None) -> list[str]:
    out: list[str] = []
    for v in values or []:
        out.extend(p.strip() for p in v.split(",") if p.strip())
    return out


def _pick(ids: list[str] | None, default: bool) -> list[mm.ModelSpec]:
    manifest = mm.load_manifest()
    wanted = _split(ids)
    try:
        return mm.select(manifest, wanted, default=default or not wanted)
    except KeyError as e:
        console.print(f"[red]{e.args[0]}[/red]")
        raise typer.Exit(code=2) from e


_STATE_STYLE = {
    "verified": "green",
    "installed": "green",
    "missing": "yellow",
    "partial": "yellow",
    "broken": "red",
    "external": "dim",
    "not pinned": "dim",
}


@models_app.command("list")
def models_list(
    root: Annotated[Path | None, typer.Option("--root", help=_ROOT_HELP)] = None,
) -> None:
    """Every model file the passes use: size, licence, default set, and whether it is here."""
    dirs = _dirs(root)
    manifest = mm.load_manifest()
    table = Table(title=f"Models (cache: {dirs.hf_hub} + {dirs.torch_hub})")
    for col in ("id", "size", "use", "default", "gated", "here", "licence"):
        table.add_column(col, no_wrap=col in ("id", "size", "here"))
    for st in mm.statuses(manifest.models, dirs):
        s = st.spec
        style = _STATE_STYLE.get(st.state, "")
        table.add_row(
            s.id,
            mm.human_bytes(s.total_bytes),
            s.licence.short,
            "yes" if s.default_set else "",
            "login" if s.gated else "",
            f"[{style}]{st.state}[/{style}]" if style else st.state,
            s.licence.id,
        )
    console.print(table)
    n_restricted = sum(1 for m in manifest.models if m.licence.restricted)
    console.print(
        f"{len(manifest.models)} models, {sum(len(m.files) for m in manifest.models)} files; "
        f"{n_restricted} research-only or GPL (to download them, add --accept-licence)."
    )
    for m in manifest.models:
        if m.licence.conditions:
            lic = m.licence
            _say(f"{m.id} - {lic.conditions} ({lic.terms_url}). {lic.attribution}.")


@models_app.command("verify")
def models_verify(
    ids: Annotated[list[str] | None, typer.Argument(help="Model ids (default: all).")] = None,
    root: Annotated[Path | None, typer.Option("--root", help=_ROOT_HELP)] = None,
) -> None:
    """Check the sha256 of every file that is here. Exit 1 when a file is damaged
    or a default-set model is missing."""
    dirs = _dirs(root)
    manifest = mm.load_manifest()
    specs = mm.select(manifest, _split(ids)) if ids else list(manifest.models)
    bad = 0
    for st in mm.statuses(specs, dirs, deep=True, progress=_say):
        s = st.spec
        style = _STATE_STYLE.get(st.state, "")
        console.print(
            f"  [{style}]{st.state:<10}[/{style}] {s.id}"
            + (f"  ({st.detail})" if st.detail else "")
        )
        for fs in st.files:
            if fs.state not in (mm.OK, mm.PRESENT, mm.NO_HASH):
                console.print(f"      {fs.state}: {fs.path}")
        if st.bad or (s.default_set and st.state in ("missing", "partial")):
            bad += 1
    if bad:
        console.print(f"[red]{bad} model(s) damaged, or missing from the default set.[/red]")
        raise typer.Exit(code=1)
    console.print(
        "[green]All checked files match the manifest; the default set is complete.[/green]"
    )


@models_app.command("download")
def models_download(
    ids: Annotated[
        list[str] | None, typer.Argument(help="Model ids (see `liveaov models list`).")
    ] = None,
    default: Annotated[
        bool, typer.Option("--default", help="The default (commercial-safe) set.")
    ] = False,
    accept: Annotated[list[str] | None, typer.Option("--accept-licence", help=_ACCEPT_HELP)] = None,
    root: Annotated[Path | None, typer.Option("--root", help=_ROOT_HELP)] = None,
) -> None:
    """Download models at their pinned revision. The licence is printed first;
    research-only and GPL models need --accept-licence."""
    if not ids and not default:
        console.print("Name the models to download, or use --default. See `liveaov models list`.")
        raise typer.Exit(code=2)
    specs = _pick(ids, default)
    accepted = _split(accept)
    for s in specs:
        for line in mm.licence_lines(s):
            _say(line)
    try:
        mm.check_accepted(specs, accepted)
    except mm.LicenceNotAcceptedError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=2) from e
    failed = 0
    for s in specs:
        if not s.downloadable:
            console.print(
                f"[yellow]{s.id}: not downloadable from here[/yellow] ({s.note or s.kind})"
            )
            continue
        try:
            st = mm.download(s, _dirs(root), accepted, progress=_say, show_licence=False)
            if st.other_revision:
                console.print(f"[yellow]{s.id}: {st.detail}[/yellow]")
            elif st.state != "verified":
                failed += 1
        except Exception as e:
            failed += 1
            console.print(f"[red]{s.id}: {e}[/red]")
    if failed:
        raise typer.Exit(code=1)


@models_app.command("export")
def models_export(
    dest: Annotated[
        Path, typer.Argument(help="Pack folder (created; an existing pack is added to).")
    ],
    ids: Annotated[
        list[str] | None, typer.Argument(help="Model ids (default: the default set).")
    ] = None,
    default: Annotated[bool, typer.Option("--default", help="Add the default set.")] = False,
    accept: Annotated[list[str] | None, typer.Option("--accept-licence", help=_ACCEPT_HELP)] = None,
    root: Annotated[Path | None, typer.Option("--root", help=_ROOT_HELP)] = None,
) -> None:
    """Copy models from the cache into a pack folder for an offline machine
    (MANIFEST.json + LICENSES/, the Nuke suite's pack layout; app files under laov/)."""
    from live_action_aov import __version__

    specs = _pick(ids, default)
    try:
        rep = mm.export_pack(
            specs,
            dest,
            _dirs(root),
            _split(accept),
            progress=_say,
            app_version=__version__,
        )
    except mm.LicenceNotAcceptedError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=2) from e
    _print_report(rep, "copied to the pack")
    if rep.refused:
        raise typer.Exit(code=1)


@models_app.command("import")
def models_import(
    src: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="Pack folder.")],
    ids: Annotated[
        list[str] | None, typer.Argument(help="Model ids (default: all in the pack).")
    ] = None,
    accept: Annotated[list[str] | None, typer.Option("--accept-licence", help=_ACCEPT_HELP)] = None,
    root: Annotated[Path | None, typer.Option("--root", help=_ROOT_HELP)] = None,
) -> None:
    """Copy models from a pack folder into the cache (or --root), checking every hash."""
    dirs = _dirs(root)
    try:
        rep = mm.import_pack(src, dirs, _split(ids), _split(accept), progress=_say)
    except mm.LicenceNotAcceptedError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=2) from e
    except RuntimeError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=2) from e
    _print_report(rep, "imported")
    if root:
        console.print("Run with: " + "  ".join(dirs.env_lines()) + "  HF_HUB_OFFLINE=1")
    if rep.refused:
        raise typer.Exit(code=1)


def _print_report(rep: mm.PackReport, verb: str) -> None:
    console.print(
        f"{len(rep.copied)} file(s) {verb} ({mm.human_bytes(rep.bytes_copied)}), "
        f"{len(rep.skipped)} already there."
    )
    for r in rep.refused:
        console.print(f"[yellow]  not done: {r}[/yellow]")


__all__ = ["models_app"]
