"""What the app tells people to run when a package is missing has to work in a cloned copy."""

from __future__ import annotations

import ast
import re
import sys
import types
from pathlib import Path

import pytest

import live_action_aov
from live_action_aov.gui import cuda_check

# Not on PyPI, no pip in the .venv, and a `uv sync` without `--extra all` removes packages.
_CANNOT_WORK = re.compile(r"pip(\.exe)? install\b|bin/pip|uv sync(?! --extra all)")


def test_no_message_names_a_command_that_cannot_work() -> None:
    root = Path(live_action_aov.__file__).parent
    found = [
        f"{path.relative_to(root)}:{node.lineno}"
        for path in root.rglob("*.py")
        if "vendored" not in path.parts
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and _CANNOT_WORK.search(node.value)
    ]
    assert found == []


def test_cpu_torch_points_to_the_updater(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = types.ModuleType("torch")
    torch.__version__ = "2.11.0+cpu"  # type: ignore[attr-defined]
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)
    advisory = cuda_check.cuda_state().advisory
    assert "update.bat" in advisory and "update.sh" in advisory
    assert "uv sync --extra all --reinstall-package torch" in advisory
