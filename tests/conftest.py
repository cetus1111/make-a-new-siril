import sys

import pytest


@pytest.fixture(autouse=True)
def no_prewarm(monkeypatch):
    """GUI tests must not start real spare worker processes; request this fixture to see the calls made."""
    calls = []
    panel = sys.modules.get("astrokit.gui.pipeline_panel")
    if panel is not None:
        monkeypatch.setattr(panel, "prepare_worker", lambda: calls.append("prepare"))
        monkeypatch.setattr(panel, "shutdown_workers", lambda: calls.append("shutdown"))
    return calls
