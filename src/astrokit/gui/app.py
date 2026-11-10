"""Entry point of the viewer: `astrokit-viewer [file.fits]` or `python -m astrokit.gui [file.fits]`."""

from __future__ import annotations

import multiprocessing
import sys
from pathlib import Path

from PySide6.QtGui import QColor, QIcon, QPalette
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


ICON_PATH = Path(__file__).parent / "assets" / "astrokit.png"
APP_ID = "astrokit.viewer"


def app_icon() -> QIcon:
    return QIcon(str(ICON_PATH))


def _set_taskbar_identity() -> None:
    """Windows groups the taskbar button by process; naming the app gives it its own icon instead of python's."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except (AttributeError, OSError):
            pass


def main(argv: list[str] | None = None) -> int:
    from astrokit.gui.viewer import ViewerWindow

    multiprocessing.freeze_support()  # needed once the app is frozen into an .exe
    argv = sys.argv if argv is None else argv
    _set_taskbar_identity()
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("astrokit")
    app.setWindowIcon(app_icon())
    apply_dark_theme(app)
    window = ViewerWindow()
    window.show()
    if len(argv) > 1:
        window.open_path(argv[1])
    return app.exec()
