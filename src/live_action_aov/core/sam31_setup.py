# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Build the SAM 3.1 environment (`liveaov setup-sam31`).

SAM 3.1 ships as Meta's `sam3` package for Python 3.12, with imports it does
not declare, so it lives in its own environment and LiveActionAOV runs it as
a subprocess (`passes.matte.sam31_bridge`). This module is the list of
commands that builds that environment, so nobody has to type them:

    <folder>/env        a Python 3.12 venv (uv) with torch for the card
    <folder>/sam3_repo  Meta's repository at the commit we tested

Every step is skipped when its result is already there, so running the
command again after a failure (or on an existing install) is cheap. The
checkpoint itself is gated on Hugging Face and downloads at the first run;
this never touches tokens.

On Windows, a step stopped by a certificate (an antivirus or a company proxy
signs the connection again) is tried once more with the certificates Windows
trusts, as `install.bat` does. The check stays on.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from live_action_aov.passes.matte.sam31_bridge import ENV_PYTHON, default_dir, env_python

SAM3_REPO = "https://github.com/facebookresearch/sam3"
#: The commit LiveActionAOV's worker was written against.
SAM3_COMMIT = "f1647e8"
#: Imported by Meta's package at load time but not declared by it.
UNDECLARED = (
    "pycocotools",
    "psutil",
    "opencv-python",
    "scipy",
    "hydra-core",
    "omegaconf",
    "matplotlib",
    "pandas",
    "python-rapidjson",
)

Runner = Callable[[list[str]], int]


@dataclass(frozen=True)
class Step:
    title: str
    cmd: list[str]
    done: Callable[[], bool] = lambda: False  # True = skip


def steps(root: Path, torch_backend: str = "cu128") -> list[Step]:
    """The commands, in order, for an environment under `root`."""
    py = env_python(root)
    repo = root / "sam3_repo"
    pip = ["uv", "pip", "install", "--python", str(py)]
    extras = list(UNDECLARED) + (["triton-windows"] if os.name == "nt" else [])
    return [
        Step(
            "Python 3.12 environment",
            ["uv", "venv", str(root / "env"), "--python", "3.12"],
            done=py.is_file,
        ),
        Step("PyTorch", [*pip, "torch", "torchvision", f"--torch-backend={torch_backend}"]),
        Step(
            "Meta's sam3 repository",
            ["git", "clone", SAM3_REPO, str(repo)],
            done=lambda: (repo / ".git").exists(),
        ),
        Step("Tested commit", ["git", "-C", str(repo), "checkout", "--quiet", SAM3_COMMIT]),
        Step("sam3 package", [*pip, "-e", str(repo), "huggingface_hub", "einops"]),
        Step("Imports sam3 needs but does not declare", [*pip, *extras]),
        Step("Import check", [str(py), "-I", "-c", "import sam3"]),
    ]


def _run(cmd: list[str]) -> int:
    return subprocess.run(cmd, check=False).returncode


def missing_tools() -> list[str]:
    return [t for t in ("uv", "git") if shutil.which(t) is None]


def windows_certificates(env: Mapping[str, str]) -> dict[str, str]:
    """What to add to `env` so that git and uv ask Windows about certificates.
    Settings the user already hands to git stay."""
    n = int(env.get("GIT_CONFIG_COUNT") or 0)
    return {
        "UV_SYSTEM_CERTS": "1",
        "UV_NATIVE_TLS": "1",  # the same for older uv
        f"GIT_CONFIG_KEY_{n}": "http.sslBackend",
        f"GIT_CONFIG_VALUE_{n}": "schannel",
        "GIT_CONFIG_COUNT": str(n + 1),
    }


def certificate_refused(tool: str) -> bool:
    """Ask once with git or uv, installing nothing: does a certificate stop it?"""
    with tempfile.TemporaryDirectory() as tmp:
        cmd = {
            "git": ["git", "-C", tmp, "ls-remote", SAM3_REPO, "HEAD"],
            "uv": [
                *["uv", "pip", "install", "--dry-run", "--no-deps", "--no-cache", "--target"],
                str(Path(tmp) / "t"),
                "pip",
            ],
        }.get(tool)
        if cmd is None:
            return False
        try:
            r = subprocess.run(
                cmd, capture_output=True, text=True, errors="replace", timeout=120, check=False
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
    said = r.stderr.lower()
    return r.returncode != 0 and ("certificate" in said or "schannel:" in said)


def _on_windows() -> bool:
    return os.name == "nt"


def setup(
    root: Path | None = None,
    *,
    torch_backend: str = "cu128",
    echo: Callable[[str], None] = print,
    runner: Runner = _run,
) -> Path:
    """Build (or complete) the environment and return its interpreter.
    Raises RuntimeError naming the step that failed."""
    root = Path(root) if root is not None else default_dir()
    lacking = missing_tools()
    if lacking:
        raise RuntimeError(
            f"{' and '.join(lacking)} not found on PATH. LiveActionAOV's installer puts "
            "uv there; git comes from https://git-scm.com."
        )
    root.mkdir(parents=True, exist_ok=True)
    run_steps(steps(root, torch_backend), "setup-sam31", echo=echo, runner=runner)
    return env_python(root)


def run_steps(
    plan: list[Step], command: str, *, echo: Callable[[str], None] = print, runner: Runner = _run
) -> None:
    """Run what is not done yet. `command` is the `liveaov` command to name when
    a step fails (`setup-head` builds its environment here too)."""
    before = dict(os.environ)
    try:
        _run_steps(plan, command, echo, runner)
    finally:  # the certificate settings are for this build only
        for name in windows_certificates(before):
            if name in before:
                os.environ[name] = before[name]
            else:
                os.environ.pop(name, None)


def _run_steps(plan: list[Step], command: str, echo: Callable[[str], None], runner: Runner) -> None:
    switched = False
    for i, step in enumerate(plan, 1):
        if step.done():
            echo(f"[{i}/{len(plan)}] {step.title}: already there")
            continue
        echo(f"[{i}/{len(plan)}] {step.title}...")
        rc = runner(step.cmd)
        refused = rc != 0 and _on_windows() and certificate_refused(step.cmd[0])
        if refused and not switched:
            echo(
                "This connection is not trusted. Trying once more with the certificates of Windows..."
            )
            os.environ.update(windows_certificates(os.environ))
            switched = True
            rc = runner(step.cmd)
            refused = rc != 0 and certificate_refused(step.cmd[0])
        if refused:
            raise RuntimeError(
                f"'{step.title}' failed: an antivirus or a company proxy signs the connection "
                "with its own certificate, and this machine does not trust it. See 'Antivirus "
                "or company proxy' in docs/install.md."
            )
        if rc != 0:
            raise RuntimeError(
                f"'{step.title}' failed (exit {rc}): {' '.join(step.cmd)}\n"
                f"Fix the cause and run `liveaov {command}` again: finished steps are skipped."
            )


def remember(
    python: Path,
    *,
    echo: Callable[[str], None] = print,
    runner: Runner = _run,
    default: Path | None = None,
    var: str = ENV_PYTHON,
) -> None:
    """A custom folder is not found by itself: store its interpreter in the
    user's environment (Windows), or say what to export. `default` / `var`:
    another tool's own folder and variable (`setup-head`)."""
    if env_python(default or default_dir()) == python:
        return
    if os.name == "nt":
        if runner(["setx", var, str(python)]) == 0:
            echo(f"{var} set for new terminals and for the GUI's next start.")
            return
    echo(f"Set {var}={python} in your environment.")


__all__ = [
    "SAM3_COMMIT",
    "SAM3_REPO",
    "Step",
    "missing_tools",
    "remember",
    "run_steps",
    "setup",
    "steps",
]
