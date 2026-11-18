import os
import sys
import tempfile

import pytest

# The image library is remembered in a file; tests must never touch the real one.
os.environ["ASTROKIT_DATA_DIR"] = tempfile.mkdtemp(prefix="astrokit_test_data_")


@pytest.fixture(autouse=True)
def private_data_dir(monkeypatch):
    """Every test gets its own settings/library folder, so what one test saves never shows up in another."""
    monkeypatch.setenv("ASTROKIT_DATA_DIR", tempfile.mkdtemp(prefix="astrokit_test_data_"))


_PANEL_MODULES = ("astrokit.gui.pipeline_panel", "astrokit.gui.background_panel", "astrokit.gui.denoise_panel", "astrokit.gui.colour_panel", "astrokit.gui.solar_panel", "astrokit.gui.sharpen_panel")


@pytest.fixture(autouse=True)
def no_prewarm(monkeypatch):
    """GUI tests must not start real spare worker processes; request this fixture to see the calls made."""
    calls = []
    for name in _PANEL_MODULES:
        panel = sys.modules.get(name)
        if panel is not None:
            monkeypatch.setattr(panel, "prepare_worker", lambda: calls.append("prepare"))
            monkeypatch.setattr(panel, "shutdown_workers", lambda: calls.append("shutdown"), raising=False)
    return calls
