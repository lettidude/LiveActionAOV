# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Build the head-track environment (`liveaov setup-head`).

Google's GNM needs Python 3.12 with JAX and LiteRT, so it lives in its own
environment and LiveActionAOV runs it as a subprocess
(`passes.head.gnm_bridge`):

    <folder>/env        a Python 3.12 venv (uv), CPU packages only
    <folder>/gnm_repo   Google's repository at the commit we tested

GNM is installed without its declared dependencies (it lists notebook and
training packages the fit never imports); `PACKAGES` is what it does import,
at the versions tested. Finished steps are skipped, so running the command
again is cheap. The model files are not part of this: they are in the
Models window.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from live_action_aov.core.sam31_setup import Runner, Step, _run, missing_tools
from live_action_aov.passes.head.gnm_bridge import default_dir, env_python

GNM_REPO = "https://github.com/google/GNM"
#: The commit LiveActionAOV's worker was written against.
GNM_COMMIT = "90ba15b0d4ab97c32414a363463f66e8e9215b18"
PACKAGES = (
    "absl-py==2.5.1",
    "ai-edge-litert==2.5.0",
    "chex==0.1.92",
    "etils[epath]==1.15.0",
    "immutabledict==4.3.1",
    "importlib-resources==7.1.0",
    "jax==0.12.1",
    "jaxlib==0.12.1",
    "jaxtyping==0.3.11",
    "numpy==2.5.5",
    "opencv-python-headless==5.1.0.95",
    "opt-einsum==3.4.0",
    "optax==0.2.9",
    "pillow==13.0.0",
    "scipy==1.18.1",
    "tqdm==4.70.2",
    "typeguard==2.13.3",
    "typing-extensions==4.16.0",
    "usd-core==26.11",
)
_CHECK = (
    "from pxr import Usd; "
    "from gnm.prediction.fitter import first_order_fitter; "
    "from gnm.prediction.fitter.scenarios import collection_builder, presets; "
    "from gnm.prediction.predictors import gmr, landmarks"
)


def steps(root: Path) -> list[Step]:
    """The commands, in order, for an environment under `root`."""
    py = env_python(root)
    repo = root / "gnm_repo"
    pip = ["uv", "pip", "install", "--python", str(py)]
    return [
        Step(
            "Python 3.12 environment",
            ["uv", "venv", str(root / "env"), "--python", "3.12"],
            done=py.is_file,
        ),
        Step("JAX, LiteRT and USD (CPU)", [*pip, *PACKAGES]),
        Step(
            "Google's GNM repository",
            ["git", "clone", GNM_REPO, str(repo)],
            done=lambda: (repo / ".git").exists(),
        ),
        Step("Tested commit", ["git", "-C", str(repo), "checkout", "--quiet", GNM_COMMIT]),
        Step("GNM package", [*pip, "--no-deps", "-e", str(repo)]),
        Step("Import check", [str(py), "-I", "-c", _CHECK]),
    ]


def setup(
    root: Path | None = None,
    *,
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
    plan = steps(root)
    for i, step in enumerate(plan, 1):
        if step.done():
            echo(f"[{i}/{len(plan)}] {step.title}: already there")
            continue
        echo(f"[{i}/{len(plan)}] {step.title}...")
        rc = runner(step.cmd)
        if rc != 0:
            raise RuntimeError(
                f"'{step.title}' failed (exit {rc}): {' '.join(step.cmd)}\n"
                "Fix the cause and run `liveaov setup-head` again: finished steps are skipped."
            )
    return env_python(root)


__all__ = ["GNM_COMMIT", "GNM_REPO", "PACKAGES", "setup", "steps"]
