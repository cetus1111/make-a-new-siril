import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from astrokit.gui.pipeline_panel import PipelinePanel  # noqa: E402
from astrokit.gui.viewer import ViewerWindow  # noqa: E402
from astrokit.gui.wheel import block_wheel  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def spin(widget, delta=-120):
    event = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, delta), Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    widget.show()
    QApplication.sendEvent(widget, event)
    return event


def test_the_wheel_does_not_change_the_panel_settings(qapp):
    panel = PipelinePanel()
    panel.show()
    boxes = panel.findChildren(QComboBox) + panel.findChildren(QSpinBox) + panel.findChildren(QDoubleSpinBox)
    assert len(boxes) >= 6
    for box in boxes:
        before = box.currentIndex() if isinstance(box, QComboBox) else box.value()
        for delta in (-120, 120):
            spin(box, delta)
        after = box.currentIndex() if isinstance(box, QComboBox) else box.value()
        assert after == before, box


def test_the_viewer_mode_box_ignores_the_wheel_too(qapp):
    window = ViewerWindow()
    before = window.mode_box.currentIndex()
    spin(window.mode_box, -120)
    spin(window.mode_box, 120)
    assert window.mode_box.currentIndex() == before


def test_the_wheel_still_scrolls_the_page_the_box_sits_in(qapp):
    page = QWidget()
    layout = QVBoxLayout(page)
    box = QComboBox()
    box.addItems(["a", "b", "c"])
    layout.addWidget(box)
    layout.addWidget(QWidget(minimumHeight=2000))
    scroll = QScrollArea()
    scroll.setWidget(page)
    scroll.setWidgetResizable(True)
    scroll.resize(200, 200)
    block_wheel(page)
    scroll.show()
    event = spin(box, -120)
    assert box.currentIndex() == 0
    assert scroll.verticalScrollBar().value() > 0 or not event.isAccepted()
