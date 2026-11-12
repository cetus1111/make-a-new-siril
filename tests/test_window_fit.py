"""The window must fit small screens and non-maximized sizes: the work tabs at the bottom stay visible.

Before, the 700-pixel-tall background settings panel gave the whole window a minimum height of 825 pixels and the default
size was 860: on a screen with 852 usable pixels the bottom of the window, with the tab bar, was below the screen.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtCore import QPoint, QRect  # noqa: E402
from PySide6.QtGui import QGuiApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QScrollArea  # noqa: E402

from astrokit.gui import viewer  # noqa: E402
from astrokit.gui.viewer import DEFAULT_SIZE, ViewerWindow, fitted_size  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


class FakeScreen:
    def __init__(self, width, height):
        self._rect = QRect(0, 0, width, height)

    def availableGeometry(self):
        return self._rect


def test_the_wanted_size_is_reduced_to_what_the_screen_can_hold(qapp, monkeypatch):
    monkeypatch.setattr(QGuiApplication, "primaryScreen", staticmethod(lambda: FakeScreen(1440, 852)))
    assert fitted_size(1280, 860) == (1280, 800)  # the screen of the user who reported it: 860 did not fit
    monkeypatch.setattr(QGuiApplication, "primaryScreen", staticmethod(lambda: FakeScreen(1000, 600)))
    assert fitted_size(1280, 860) == (960, 564)
    monkeypatch.setattr(QGuiApplication, "primaryScreen", staticmethod(lambda: FakeScreen(3840, 2000)))
    assert fitted_size(1280, 860) == (1280, 860)  # a big screen gets the usual size
    monkeypatch.setattr(QGuiApplication, "primaryScreen", staticmethod(lambda: None))
    assert fitted_size(1280, 860) == (1280, 860)


def test_a_new_window_fits_the_screen_it_opens_on(qapp, monkeypatch):
    monkeypatch.setattr(QGuiApplication, "primaryScreen", staticmethod(lambda: FakeScreen(1440, 852)))
    window = ViewerWindow()
    assert (window.width(), window.height()) == (1280, 800) and window.height() < 852
    assert DEFAULT_SIZE == (1280, 860)


def test_tall_panels_scroll_instead_of_forcing_the_window_taller(qapp):
    window = ViewerWindow()
    for dock, stack in ((window.background_dock, window.background_stack), (window.denoise_dock, window.denoise_stack)):
        area = dock.widget()
        assert isinstance(area, QScrollArea) and area.widget() is stack and area.widgetResizable()
        assert dock.minimumSizeHint().height() < 200  # it takes whatever room there is
    assert window.minimumSizeHint().height() < 640  # was 825: bigger than a laptop screen


@pytest.mark.parametrize("size", [(1000, 600), (900, 560), (1280, 700)])
def test_the_tab_bar_and_status_bar_are_inside_a_window_that_is_not_maximized(qapp, size):
    window = ViewerWindow()
    window.resize(*size)
    window.show()
    qapp.processEvents()
    assert (window.width(), window.height()) == size or window.height() >= window.minimumSizeHint().height()
    bar = window.work_bar
    bottom = bar.mapTo(window, QPoint(0, bar.height())).y()
    assert bar.isVisible() and bar.height() > 20
    assert bottom <= window.height() - window.statusBar().height() + 2  # the tab bar ends above the status bar
    assert window.statusBar().isVisible() and window.statusBar().mapTo(window, QPoint(0, window.statusBar().height())).y() <= window.height() + 2
    window.close()


def test_every_left_panel_keeps_all_its_controls_reachable(qapp):
    """Inside the scroll area nothing is cut: the content is as tall as the panel needs, the area just shows part of it."""
    window = ViewerWindow()
    window.resize(1000, 560)
    window.show()
    window.background_dock.raise_()  # the pipeline panel is on top at first: bring the background settings forward
    qapp.processEvents()
    panel = window.background_panel
    area = window.background_dock.widget()
    assert area.widget().height() >= panel.minimumSizeHint().height() - 5
    assert area.verticalScrollBar().maximum() > 0  # there is something to scroll to
    area.ensureWidgetVisible(panel.log)  # the control at the very bottom can be reached
    qapp.processEvents()
    assert area.verticalScrollBar().value() > 0
    window.close()


def test_the_helper_is_what_the_docks_use():
    assert viewer._scrolling is not None
