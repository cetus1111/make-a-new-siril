"""Entry point of the viewer: `astrokit-viewer [file.fits]` or `python -m astrokit.gui [file.fits]`."""

from __future__ import annotations

import multiprocessing
import sys

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication


def apply_dark_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: (40, 40, 40),
        QPalette.ColorRole.WindowText: (225, 225, 225),
        QPalette.ColorRole.Base: (28, 28, 28),
        QPalette.ColorRole.AlternateBase: (36, 36, 36),
        QPalette.ColorRole.Text: (225, 225, 225),
        QPalette.ColorRole.Button: (52, 52, 52),
        QPalette.ColorRole.ButtonText: (225, 225, 225),
        QPalette.ColorRole.ToolTipBase: (52, 52, 52),
        QPalette.ColorRole.ToolTipText: (225, 225, 225),
        QPalette.ColorRole.Highlight: (60, 120, 200),
        QPalette.ColorRole.HighlightedText: (255, 255, 255),
    }
    for role, rgb in roles.items():
        palette.setColor(role, QColor(*rgb))
    # Without these the Highlight color also paints disabled sliders, so a switched-off control looks live.
    disabled = {
        QPalette.ColorRole.WindowText: (110, 110, 110),
        QPalette.ColorRole.Text: (110, 110, 110),
        QPalette.ColorRole.ButtonText: (110, 110, 110),
        QPalette.ColorRole.Highlight: (78, 78, 78),
        QPalette.ColorRole.HighlightedText: (140, 140, 140),
    }
    for role, rgb in disabled.items():
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(*rgb))
    app.setPalette(palette)


def main(argv: list[str] | None = None) -> int:
    from astrokit.gui.viewer import ViewerWindow

    multiprocessing.freeze_support()  # needed once the app is frozen into an .exe
    argv = sys.argv if argv is None else argv
    app = QApplication.instance() or QApplication(argv)
    apply_dark_theme(app)
    window = ViewerWindow()
    window.show()
    if len(argv) > 1:
        window.open_path(argv[1])
    return app.exec()
