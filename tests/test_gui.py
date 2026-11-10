import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from astrokit.gui import display  # noqa: E402
from astrokit.gui.canvas import ImageCanvas  # noqa: E402
from astrokit.gui.viewer import ViewerWindow  # noqa: E402
from astrokit.io import write_fits  # noqa: E402

RNG = np.random.default_rng(5)


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


def canvas_with(qapp, image, size=(400, 300)):
    canvas = ImageCanvas()
    canvas.setMinimumSize(0, 0)  # the real minimum (320x240) would override the small sizes used here
    canvas.resize(*size)
    canvas.show()  # hidden widgets only get their resize events when shown
    canvas.set_levels(display.build_pyramid(image))
    return canvas


def gradient(width=200, height=100):
    return np.tile((np.arange(width) % 256).astype(np.uint8), (height, 1))


def pixel(canvas, x, y):
    color = canvas.grab().toImage().pixelColor(x, y)
    return color.red(), color.green(), color.blue()


def test_fit_scale_and_coordinate_mapping_round_trip(qapp):
    canvas = canvas_with(qapp, gradient(200, 100), (400, 300))
    assert canvas.scale == pytest.approx(2.0)
    origin = canvas.image_to_widget(0, 0)
    assert (origin.x(), origin.y()) == pytest.approx((0.0, 50.0))
    back = canvas.widget_to_image(*canvas.image_to_widget(37.5, 21.25).toTuple())
    assert (back.x(), back.y()) == pytest.approx((37.5, 21.25))


def test_zoom_keeps_the_point_under_the_cursor_fixed(qapp):
    canvas = canvas_with(qapp, gradient(2000, 1000), (800, 600))
    anchor = QPointF(333.0, 271.0)
    before = canvas.widget_to_image(anchor.x(), anchor.y())
    for factor in (1.25, 1.25, 1.25, 0.5, 4.0):
        canvas.zoom_by(factor, anchor)
        after = canvas.image_to_widget(before.x(), before.y())
        assert (after.x(), after.y()) == pytest.approx((anchor.x(), anchor.y()), abs=1e-6)


def test_zoom_is_limited_and_a_wheel_event_zooms(qapp):
    canvas = canvas_with(qapp, gradient(), (400, 300))
    for _ in range(40):
        canvas.zoom_by(2.0)
    assert canvas.scale == 64.0
    canvas.fit_to_window()
    start = canvas.scale
    wheel = QWheelEvent(QPointF(200, 150), QPointF(200, 150), QPoint(0, 0), QPoint(0, 120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(canvas, wheel)
    assert canvas.scale == pytest.approx(start * 1.25)


def test_dragging_pans_and_double_click_fits(qapp):
    canvas = canvas_with(qapp, gradient(2000, 1000), (400, 300))
    canvas.actual_size()
    center = canvas.center
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(200, 150))
    QTest.mouseMove(canvas, QPoint(170, 130))
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(170, 130))
    assert (canvas.center.x(), canvas.center.y()) == pytest.approx((center.x() + 30, center.y() + 20))
    QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(200, 150))
    assert canvas.scale == pytest.approx(canvas.fit_scale())


def test_keyboard_shortcuts(qapp):
    canvas = canvas_with(qapp, gradient(2000, 1000), (400, 300))
    QTest.keyClick(canvas, Qt.Key.Key_1)
    assert canvas.scale == 1.0
    QTest.keyClick(canvas, Qt.Key.Key_Plus)
    assert canvas.scale == pytest.approx(1.25)
    QTest.keyClick(canvas, Qt.Key.Key_F)
    assert canvas.scale == pytest.approx(canvas.fit_scale())


def test_resize_keeps_the_fit_but_not_a_manual_zoom(qapp):
    canvas = canvas_with(qapp, gradient(200, 100), (400, 300))
    canvas.resize(800, 300)
    assert canvas.scale == pytest.approx(3.0)
    canvas.actual_size()
    canvas.resize(400, 300)
    assert canvas.scale == 1.0


def test_zoomed_in_painting_shows_exact_pixels(qapp):
    image = np.array([[0, 64, 128, 255], [255, 128, 64, 0]], np.uint8)
    canvas = canvas_with(qapp, image, (200, 100))
    assert canvas.scale == pytest.approx(50.0)
    for column, value in enumerate((0, 64, 128, 255)):
        assert pixel(canvas, column * 50 + 25, 25) == (value,) * 3
    assert pixel(canvas, 25, 75) == (255,) * 3 and pixel(canvas, 175, 75) == (0,) * 3


def test_rgb_painting_and_panned_view(qapp):
    image = np.zeros((2, 2, 3), np.uint8)
    image[0, 0], image[0, 1], image[1, 0], image[1, 1] = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)
    canvas = canvas_with(qapp, image, (200, 200))
    assert [pixel(canvas, x, y) for x, y in ((50, 50), (150, 50), (50, 150), (150, 150))] == [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    canvas.actual_size()
    assert pixel(canvas, 100, 100) in {(0, 0, 255), (255, 255, 0), (255, 0, 0), (0, 255, 0)}
    assert canvas.scale == 1.0


def test_pyramid_level_follows_the_zoom_and_big_images_paint_quickly(qapp):
    big = RNG.integers(0, 256, (3000, 4500), dtype=np.uint8)
    canvas = canvas_with(qapp, big, (900, 600))
    assert canvas.scale == pytest.approx(0.2) and canvas._level_index() == 2
    canvas.actual_size()
    assert canvas._level_index() == 0
    import time
    start = time.perf_counter()
    for _ in range(5):
        canvas.grab()
    assert (time.perf_counter() - start) / 5 < 0.25


def test_pyramid_level_uses_device_pixels_on_scaled_screens(qapp, monkeypatch):
    canvas = canvas_with(qapp, RNG.integers(0, 256, (3000, 4500), dtype=np.uint8), (900, 600))
    assert canvas.scale == pytest.approx(0.2) and canvas._level_index() == 2
    monkeypatch.setattr(canvas, "devicePixelRatioF", lambda: 2.0)  # 200% screen: 0.4 device px per image px
    assert canvas._level_index() == 1
    monkeypatch.setattr(canvas, "devicePixelRatioF", lambda: 5.0)
    assert canvas._level_index() == 0


def test_hover_reports_image_coordinates_and_leaving_reports_nan(qapp):
    canvas = canvas_with(qapp, gradient(200, 100), (400, 300))
    seen = []
    canvas.hovered.connect(lambda x, y: seen.append((x, y)))
    QTest.mouseMove(canvas, QPoint(100, 100))
    assert seen[-1] == pytest.approx((50.0, 25.0))
    QApplication.sendEvent(canvas, __import__("PySide6.QtCore", fromlist=["QEvent"]).QEvent(
        __import__("PySide6.QtCore", fromlist=["QEvent"]).QEvent.Type.Leave))
    assert np.isnan(seen[-1][0])


def write(tmp_path, data, name="a.fits", header=None):
    path = tmp_path / name
    write_fits(path, data, header)
    return path


def sky(shape=(80, 120), mean=1000.0, sigma=40.0):
    return RNG.normal(mean, sigma, shape).astype(np.float32)


def test_open_file_fills_the_window(qapp, tmp_path):
    window = ViewerWindow()
    path = write(tmp_path, sky(), header={"EXPTIME": 30.0, "OBJECT": "M31"})
    assert window.open_path(path)
    assert window.canvas.has_image and window.canvas.image_size == (120, 80)
    assert "a.fits" in window.windowTitle() and "120 × 80" in window._info.text() and "모노" in window._info.text()
    keywords = [window.header_panel.table.item(r, 0).text() for r in range(window.header_panel.table.rowCount())]
    assert "EXPTIME" in keywords and "OBJECT" in keywords
    assert window.histogram._curves and window.histogram.region()[0] < window.histogram.region()[1]


def test_header_filter_hides_rows(qapp, tmp_path):
    window = ViewerWindow()
    window.open_path(write(tmp_path, sky(), header={"EXPTIME": 30.0, "OBJECT": "M31"}))
    window.header_panel.filter.setText("exptime")
    table = window.header_panel.table
    visible = [table.item(r, 0).text() for r in range(table.rowCount()) if not table.isRowHidden(r)]
    assert visible == ["EXPTIME"]
    window.header_panel.filter.setText("")
    assert not any(table.isRowHidden(r) for r in range(table.rowCount()))


def test_row_order_decides_the_vertical_flip_and_the_readout_follows(qapp, tmp_path):
    data = np.full((40, 60), 100.0, np.float32)
    data[0, 3] = 5000.0
    bottom_up = ViewerWindow()
    bottom_up.open_path(write(tmp_path, data, "bu.fits"))
    assert bottom_up._flip and bottom_up.flip_box.isChecked()
    assert bottom_up.canvas._levels[0][-1, 3] > bottom_up.canvas._levels[0][0, 3]
    bottom_up.canvas.hovered.emit(3.4, 39.2)
    assert "X 4" in bottom_up._hover.text() and "Y 1 " in bottom_up._hover.text() and "5000" in bottom_up._hover.text()

    top_down = ViewerWindow()
    top_down.open_path(write(tmp_path, data, "td.fits", {"ROWORDER": "TOP-DOWN"}))
    assert not top_down._flip and not top_down.flip_box.isChecked()
    assert top_down.canvas._levels[0][0, 3] > top_down.canvas._levels[0][-1, 3]
    top_down.canvas.hovered.emit(3.4, 0.2)
    assert "Y 1 " in top_down._hover.text() and "5000" in top_down._hover.text()
    top_down.flip_box.setChecked(True)
    top_down._render()
    assert top_down.canvas._levels[0][-1, 3] > top_down.canvas._levels[0][0, 3]


def test_hover_outside_the_image_or_without_an_image_is_blank(qapp, tmp_path):
    window = ViewerWindow()
    window.canvas.hovered.emit(5.0, 5.0)
    assert window._hover.text() == ""
    window.open_path(write(tmp_path, sky()))
    window.canvas.hovered.emit(500.0, 5.0)
    assert window._hover.text() == ""
    window.canvas.hovered.emit(float("nan"), float("nan"))
    assert window._hover.text() == ""


def test_modes_change_the_rendering(qapp, tmp_path):
    window = ViewerWindow()
    window.open_path(write(tmp_path, sky()))
    auto = window.canvas._levels[0].copy()
    window.mode_box.setCurrentIndex(window.mode_box.findData("linear"))
    window._render()
    linear = window.canvas._levels[0].copy()
    window.mode_box.setCurrentIndex(window.mode_box.findData("asinh"))
    window._render()
    asinh = window.canvas._levels[0].copy()
    assert not np.array_equal(auto, linear) and not np.array_equal(linear, asinh)
    window.strength_slider.setValue(140)
    window._render()
    assert not np.array_equal(asinh, window.canvas._levels[0]) and window._beta == pytest.approx(10 ** 2.8)


def median_brightness(window):
    return float(np.median(window.canvas._levels[0]))


def test_strength_slider_sets_the_background_brightness_in_auto_mode(qapp, tmp_path):
    window = ViewerWindow()
    window.open_path(write(tmp_path, sky()))
    slider = window.strength_slider
    assert window._mode == "auto" and slider.isEnabled() and slider.value() == 25
    assert abs(median_brightness(window) - 0.25 * 255) < 4 and "배경 25%" in window.strength_label.text()
    slider.setValue(40)
    window._render()
    assert abs(median_brightness(window) - 0.40 * 255) < 5 and "배경 40%" in window.strength_label.text()
    slider.setValue(10)
    window._render()
    assert abs(median_brightness(window) - 0.10 * 255) < 4


def test_slider_follows_the_mode_and_remembers_each_setting(qapp, tmp_path):
    window = ViewerWindow()
    window.open_path(write(tmp_path, sky()))
    window.strength_slider.setValue(40)
    window.mode_box.setCurrentIndex(window.mode_box.findData("asinh"))
    assert window.strength_slider.isEnabled() and window.strength_slider.maximum() == 150
    assert window.strength_slider.value() == round(50 * np.log10(50)) and "강도 50" in window.strength_label.text()
    window.strength_slider.setValue(100)
    assert window._target == pytest.approx(0.40) and window._beta == pytest.approx(100.0)
    window.mode_box.setCurrentIndex(window.mode_box.findData("linear"))
    assert not window.strength_slider.isEnabled() and "—" in window.strength_label.text()
    window.strength_slider.setValue(5)  # ignored while disabled in linear mode
    assert window._target == pytest.approx(0.40) and window._beta == pytest.approx(100.0)
    window.mode_box.setCurrentIndex(window.mode_box.findData("auto"))
    assert window.strength_slider.isEnabled() and window.strength_slider.value() == 40
    window.histogram._region.setRegion((900.0, 1200.0))  # dragging the histogram leaves auto mode
    assert window._mode == "linear" and not window.strength_slider.isEnabled()


def test_disabled_controls_are_drawn_gray_in_the_dark_theme(qapp):
    from PySide6.QtGui import QPalette

    from astrokit.gui.app import apply_dark_theme

    apply_dark_theme(qapp)
    palette = qapp.palette()
    live = palette.color(QPalette.ColorGroup.Active, QPalette.ColorRole.Highlight)
    off = palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight)
    assert (off.red(), off.green(), off.blue()) != (live.red(), live.green(), live.blue())
    assert abs(off.red() - off.blue()) < 10  # gray, not blue


def test_dragging_the_histogram_range_switches_auto_to_manual_linear(qapp, tmp_path):
    window = ViewerWindow()
    window.open_path(write(tmp_path, sky()))
    assert window._mode == "auto"
    window.histogram._region.setRegion((900.0, 1200.0))
    assert window._mode == "linear" and window._manual == pytest.approx((900.0, 1200.0))
    assert window.mode_box.currentData() == "linear"
    window._render()
    assert window.histogram.region() == pytest.approx((900.0, 1200.0))
    window.mode_box.setCurrentIndex(window.mode_box.findData("auto"))
    assert window._manual is None


def test_rgb_image_and_channel_link(qapp, tmp_path):
    rgb = np.stack([sky((40, 60), m) for m in (500, 1000, 2000)])
    window = ViewerWindow()
    window.open_path(write(tmp_path, rgb))
    assert window.canvas._levels[0].shape == (40, 60, 3) and "RGB" in window._info.text()
    linked = window.canvas._levels[0].copy()
    window.linked_box.setChecked(False)
    window._render()
    assert not np.array_equal(linked, window.canvas._levels[0])
    window.canvas.hovered.emit(3.0, 3.0)
    assert window._hover.text().count(",") == 2


def test_unreadable_files_show_an_error_and_keep_the_previous_image(qapp, tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(QMessageBox, "critical", lambda parent, title, text: messages.append(text))
    window = ViewerWindow()
    window.open_path(write(tmp_path, sky(), "good.fits"))
    bad = tmp_path / "bad.fits"
    bad.write_bytes(b"not a fits file")
    cube = write(tmp_path, np.zeros((5, 10, 10), np.float32), "cube.fits")
    assert not window.open_path(bad) and not window.open_path(cube) and not window.open_path(tmp_path / "missing.fits")
    assert len(messages) == 3 and "bad.fits" in messages[0]
    assert window._path.name == "good.fits" and window.canvas.has_image


def test_dropping_a_file_opens_it(qapp, tmp_path):
    # The handlers are called directly: offscreen Qt does not route synthetic drops through its drag system.
    window = ViewerWindow()
    assert window.acceptDrops()
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(write(tmp_path, sky(), "dropped.fits")))])
    enter = QDragEnterEvent(QPoint(10, 10), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
                            Qt.KeyboardModifier.NoModifier)
    enter.ignore()
    window.dragEnterEvent(enter)
    assert enter.isAccepted()
    window.dropEvent(QDropEvent(QPointF(10, 10), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
                                Qt.KeyboardModifier.NoModifier))
    assert window._path is not None and window._path.name == "dropped.fits"
    no_urls = QMimeData()  # events do not own their mime data: keep it alive
    empty = QDragEnterEvent(QPoint(10, 10), Qt.DropAction.CopyAction, no_urls, Qt.MouseButton.LeftButton,
                            Qt.KeyboardModifier.NoModifier)
    empty.ignore()
    window.dragEnterEvent(empty)
    assert not empty.isAccepted()


def test_stretch_changes_are_debounced_into_one_render(qapp, tmp_path):
    window = ViewerWindow()
    window.open_path(write(tmp_path, sky()))
    calls = []
    original = window._render
    window._render = lambda: (calls.append(1), original())
    window._timer.timeout.disconnect()
    window._timer.timeout.connect(window._render)
    for value in range(10, 20):
        window.strength_slider.setValue(value)
    QTest.qWait(120)
    assert len(calls) == 1


def test_the_application_icon_ships_with_the_package(qapp):
    from astrokit.gui.app import ICON_PATH, app_icon

    assert ICON_PATH.is_file() and ICON_PATH.with_suffix(".ico").is_file()
    assert not app_icon().isNull() and not app_icon().pixmap(64, 64).isNull()
