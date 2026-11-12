"""Image canvas: wheel zoom around the cursor, drag to pan, and fast painting of huge images.

The canvas shows an 8-bit pyramid (see `display.build_pyramid`). Each paint picks the pyramid level
whose pixels are at least one screen pixel, crops only the visible part and draws that, so cost
follows the window size, not the image size.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

MIN_SCALE = 1 / 64
MAX_SCALE = 64.0
ZOOM_STEP = 1.25


class ImageCanvas(QWidget):
    hovered = Signal(float, float)  # image coordinates under the cursor (nan, nan when it leaves)
    viewChanged = Signal()
    # editing of the overlay points (image coordinates as displayed); the owner changes the data and sets the overlay again
    pointAdded = Signal(float, float)
    pointMoved = Signal(int, float, float)
    pointRemoved = Signal(int)
    pointToggled = Signal(int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(320, 240)
        self._levels: list[np.ndarray] = []
        self._size = (0, 0)  # (width, height) of the full-resolution image
        self._scale = 1.0
        self._center = QPointF(0.0, 0.0)
        self._fit = True
        self._drag_from: QPointF | None = None
        self._background = QColor(24, 24, 24)
        self._placeholder = ""
        self._overlay_xy = np.empty((0, 2))
        self._overlay_on = np.empty(0, bool)
        self._overlay_box = 0.0
        self._edit_mode = False
        self._drag_point = -1  # the overlay point being dragged
        self._hover_point = -1  # the overlay point under the mouse (its measuring square is drawn)
        self._drag_pos = QPointF()  # ... and where it is now (image coordinates)
        self._press_pos: QPointF | None = None  # where a click on empty space started
        self._press_moved = False

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def center(self) -> QPointF:
        return QPointF(self._center)

    @property
    def has_image(self) -> bool:
        return bool(self._levels)

    @property
    def image_size(self) -> tuple[int, int]:
        return self._size

    def set_levels(self, levels: list[np.ndarray]) -> None:
        """Show a new pyramid; the view is kept when the image size is unchanged, else it is fitted."""
        height, width = levels[0].shape[:2]
        same_size = self._size == (width, height)
        self._levels, self._size = levels, (width, height)
        if not same_size:
            self.fit_to_window()
        else:
            self.update()

    def set_overlay(self, xy: np.ndarray, enabled: np.ndarray, box: float) -> None:
        """Points drawn over the image (image coordinates as displayed): a marker and the square `box` pixels wide
        that is measured around it; switched-off points are drawn in red."""
        self._overlay_xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        self._overlay_on = np.asarray(enabled, dtype=bool)
        self._overlay_box = float(box)
        self._hover_point = -1
        self.update()

    def clear_overlay(self) -> None:
        self._overlay_xy, self._overlay_on, self._drag_point, self._hover_point = np.empty((0, 2)), np.empty(0, bool), -1, -1
        self.update()

    @property
    def has_overlay(self) -> bool:
        return len(self._overlay_xy) > 0

    def set_edit_mode(self, enabled: bool) -> None:
        """While on: click empty space adds a point, drag a point moves it, right-click removes it, double-click
        switches it on or off. (Dragging empty space still pans.)"""
        self._edit_mode = bool(enabled)
        self._drag_point, self._press_pos = -1, None
        self.setCursor(Qt.CursorShape.CrossCursor) if self._edit_mode else self.unsetCursor()
        self.update()

    def _point_at(self, position: QPointF, radius: float = 12.0) -> int:
        """The overlay point within `radius` screen pixels of a widget position (the closest), or -1."""
        if not len(self._overlay_xy):
            return -1
        wx = (self._overlay_xy[:, 0] - self._center.x()) * self._scale + self.width() / 2
        wy = (self._overlay_xy[:, 1] - self._center.y()) * self._scale + self.height() / 2
        distance = np.hypot(wx - position.x(), wy - position.y())
        index = int(np.argmin(distance))
        return index if distance[index] <= radius else -1

    def set_placeholder(self, text: str) -> None:
        """The text shown in the middle while there is no image."""
        self._placeholder = text
        self.update()

    def view_state(self) -> dict:
        """Zoom and position, so a tab can show its image the way the user left it."""
        return {"scale": self._scale, "center": (self._center.x(), self._center.y()), "fit": self._fit}

    def set_view_state(self, state: dict) -> None:
        if not self._levels or not state:
            return
        if state.get("fit", True):
            self.fit_to_window()
            return
        self._fit = False
        self._scale = float(state["scale"])
        self._center = QPointF(*state["center"])
        self._clamp_center()
        self._changed()

    def clear(self) -> None:
        self._levels, self._size = [], (0, 0)
        self.update()

    def fit_scale(self) -> float:
        width, height = self._size
        if not width or not height:
            return 1.0
        return max(MIN_SCALE, min(self.width() / width, self.height() / height))

    def fit_to_window(self) -> None:
        width, height = self._size
        self._fit = True
        self._scale = self.fit_scale()
        self._center = QPointF(width / 2, height / 2)
        self._changed()

    def actual_size(self) -> None:
        self._fit = False
        self.zoom_to(1.0, QPointF(self.width() / 2, self.height() / 2))

    def image_to_widget(self, x: float, y: float) -> QPointF:
        return QPointF((x - self._center.x()) * self._scale + self.width() / 2,
                       (y - self._center.y()) * self._scale + self.height() / 2)

    def widget_to_image(self, x: float, y: float) -> QPointF:
        return QPointF((x - self.width() / 2) / self._scale + self._center.x(),
                       (y - self.height() / 2) / self._scale + self._center.y())

    def zoom_to(self, scale: float, anchor: QPointF) -> None:
        """Set the zoom, keeping the image point under the widget point `anchor` fixed."""
        if not self.has_image:
            return
        anchor_image = self.widget_to_image(anchor.x(), anchor.y())
        self._scale = min(MAX_SCALE, max(MIN_SCALE, scale))
        self._fit = False
        self._center = QPointF(anchor_image.x() - (anchor.x() - self.width() / 2) / self._scale,
                               anchor_image.y() - (anchor.y() - self.height() / 2) / self._scale)
        self._clamp_center()
        self._changed()

    def zoom_by(self, factor: float, anchor: QPointF | None = None) -> None:
        anchor = anchor if anchor is not None else QPointF(self.width() / 2, self.height() / 2)
        self.zoom_to(self._scale * factor, anchor)

    def _clamp_center(self) -> None:
        width, height = self._size
        self._center = QPointF(min(max(self._center.x(), 0.0), width), min(max(self._center.y(), 0.0), height))

    def _changed(self) -> None:
        self.update()
        self.viewChanged.emit()

    def _physical_scale(self) -> float:
        """Device pixels per image pixel: the zoom times the screen scaling (e.g. 2.0 at 200%)."""
        return self._scale * self.devicePixelRatioF()

    def _level_index(self) -> int:
        physical = self._physical_scale()
        if physical >= 1.0:
            return 0
        return min(len(self._levels) - 1, int(math.floor(math.log2(1.0 / physical))))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), self._background)
        if not self._levels:
            if self._placeholder:
                painter.setPen(QColor(130, 130, 130))
                font = painter.font()
                font.setPointSize(font.pointSize() + 4)
                painter.setFont(font)
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._placeholder)
            return
        width, height = self._size
        level = self._levels[self._level_index()]
        lh, lw = level.shape[:2]
        rx, ry = lw / width, lh / height
        top_left = self.widget_to_image(0, 0)
        bottom_right = self.widget_to_image(self.width(), self.height())
        x0 = max(0, int(math.floor(top_left.x() * rx)))
        y0 = max(0, int(math.floor(top_left.y() * ry)))
        x1 = min(lw, int(math.ceil(bottom_right.x() * rx)))
        y1 = min(lh, int(math.ceil(bottom_right.y() * ry)))
        if x1 <= x0 or y1 <= y0:
            return
        crop = np.ascontiguousarray(level[y0:y1, x0:x1])
        fmt = QImage.Format.Format_Grayscale8 if crop.ndim == 2 else QImage.Format.Format_RGB888
        image = QImage(crop.data, crop.shape[1], crop.shape[0], crop.strides[0], fmt)
        origin = self.image_to_widget(x0 / rx, y0 / ry)
        target = QRectF(origin.x(), origin.y(), (x1 - x0) / rx * self._scale, (y1 - y0) / ry * self._scale)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._physical_scale() < 1.0)
        painter.drawImage(target, image)
        self._paint_overlay(painter)

    def _paint_overlay(self, painter: QPainter) -> None:
        if not len(self._overlay_xy):
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        half = self._overlay_box * self._scale / 2
        for index, (x, y) in enumerate(self._overlay_xy):
            if index == self._drag_point:
                x, y = self._drag_pos.x(), self._drag_pos.y()
            centre = self.image_to_widget(x, y)
            if not (-50 <= centre.x() <= self.width() + 50 and -50 <= centre.y() <= self.height() + 50):
                continue
            colour = QColor(90, 230, 130) if self._overlay_on[index] else QColor(240, 90, 90)
            painter.setPen(QPen(colour, 1.5))
            if half >= 4 and index in (self._hover_point, self._drag_point):  # the squares of all points would hide the image
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(QRectF(centre.x() - half, centre.y() - half, 2 * half, 2 * half))
            if self._overlay_on[index]:
                painter.setBrush(QColor(colour.red(), colour.green(), colour.blue(), 90))
            else:
                painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(centre, 4.5, 4.5)
            if not self._overlay_on[index]:
                painter.drawLine(QPointF(centre.x() - 3.2, centre.y() - 3.2), QPointF(centre.x() + 3.2, centre.y() + 3.2))
                painter.drawLine(QPointF(centre.x() - 3.2, centre.y() + 3.2), QPointF(centre.x() + 3.2, centre.y() - 3.2))

    def resizeEvent(self, event) -> None:
        if self._fit and self.has_image:
            self._scale = self.fit_scale()
            self._center = QPointF(self._size[0] / 2, self._size[1] / 2)
            self.viewChanged.emit()
        super().resizeEvent(event)

    def wheelEvent(self, event) -> None:
        steps = event.angleDelta().y() / 120.0
        if steps and self.has_image:
            self.zoom_by(ZOOM_STEP**steps, event.position())
        event.accept()

    def mousePressEvent(self, event) -> None:
        if self._edit_mode and self.has_image:
            if event.button() == Qt.MouseButton.RightButton:
                hit = self._point_at(event.position())
                if hit >= 0:
                    self.pointRemoved.emit(hit)
                return
            if event.button() == Qt.MouseButton.LeftButton:
                hit = self._point_at(event.position())
                if hit >= 0:  # grab the point
                    self._drag_point = hit
                    self._drag_pos = self.widget_to_image(event.position().x(), event.position().y())
                    self.update()
                    return
                self._press_pos, self._press_moved = event.position(), False
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_from = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:
        position = event.position()
        if self._drag_point >= 0:
            self._drag_pos = self.widget_to_image(position.x(), position.y())
            self.update()
            self.hovered.emit(self._drag_pos.x(), self._drag_pos.y())
            return
        if len(self._overlay_xy):
            hit = self._point_at(position)
            if hit != self._hover_point:
                self._hover_point = hit
                self.update()
        if self._press_pos is not None and (position - self._press_pos).manhattanLength() > 4:
            self._press_moved = True
        if self._drag_from is not None and self.has_image:
            delta = position - self._drag_from
            self._drag_from = position
            self._fit = False
            self._center = QPointF(self._center.x() - delta.x() / self._scale, self._center.y() - delta.y() / self._scale)
            self._clamp_center()
            self._changed()
        if self.has_image:
            point = self.widget_to_image(position.x(), position.y())
            self.hovered.emit(point.x(), point.y())

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if self._drag_point >= 0:
                index, target = self._drag_point, self._drag_pos
                self._drag_point = -1
                start = self._overlay_xy[index]
                if (target.x() - start[0]) ** 2 + (target.y() - start[1]) ** 2 >= 1.0:  # a click without a move changes nothing
                    self.pointMoved.emit(index, target.x(), target.y())
                self.update()
            elif self._edit_mode and self._press_pos is not None and not self._press_moved and self.has_image:
                point = self.widget_to_image(self._press_pos.x(), self._press_pos.y())
                self.pointAdded.emit(point.x(), point.y())
            self._press_pos = None
            self._drag_from = None
            if self._edit_mode:
                self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self.unsetCursor()

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._point_at(event.position()) if self._edit_mode else -1
            if hit >= 0:
                self.pointToggled.emit(hit)
            else:
                self.fit_to_window()

    def leaveEvent(self, event) -> None:
        self.hovered.emit(math.nan, math.nan)
        if self._hover_point >= 0:
            self._hover_point = -1
            self.update()

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key.Key_F:
            self.fit_to_window()
        elif key == Qt.Key.Key_1:
            self.actual_size()
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_by(ZOOM_STEP)
        elif key == Qt.Key.Key_Minus:
            self.zoom_by(1 / ZOOM_STEP)
        else:
            super().keyPressEvent(event)
