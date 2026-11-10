"""Keep the mouse wheel from changing drop-downs and number boxes.

Scrolling a settings page with the wheel must never alter a value by accident when the pointer happens
to rest on a box. The wheel event is passed on to the parent instead, so the page still scrolls.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QAbstractSpinBox, QComboBox, QWidget


class _WheelGuard(QObject):
    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.Wheel:
            event.ignore()  # handled here (not by the box) but still offered to the parent widget
            return True
        return False


def block_wheel(*widgets: QWidget) -> None:
    """Make each widget (and the child boxes of each) ignore the mouse wheel."""
    for widget in widgets:
        boxes = [widget] if isinstance(widget, (QComboBox, QAbstractSpinBox)) else []
        boxes += widget.findChildren(QComboBox) + widget.findChildren(QAbstractSpinBox)
        for box in boxes:
            if box.property("_wheel_guard") is None:
                guard = _WheelGuard(box)
                box.installEventFilter(guard)
                box.setProperty("_wheel_guard", True)
