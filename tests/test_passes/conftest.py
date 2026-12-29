"""No pass test may reach for the SAM 3.1 weights: a machine without them would try to download."""

from __future__ import annotations

import pytest

from live_action_aov.passes.matte import sam31_bridge


@pytest.fixture(autouse=True)
def _no_sam31_download(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sam31_bridge, "checkpoint_file", lambda given="": given)
