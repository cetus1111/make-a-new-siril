"""Editing the background grid on the image: the canvas overlay, the viewer's coordinates, and the two panel steps."""

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
from test_background_panel import FakeTask, make_panel  # noqa: E402
from test_pipeline_panel import silence, touch  # noqa: E402

import astrokit.gui.background_panel as panel_module  # noqa: E402
from astrokit.background import BackgroundGrid, BackgroundSettings  # noqa: E402
from astrokit.gui.canvas import ImageCanvas  # noqa: E402
from astrokit.gui.viewer import ViewerWindow  # noqa: E402
from astrokit.io import read_fits, write_fits  # noqa: E402
from astrokit.pipeline import StepResult, task_background, task_background_grid  # noqa: E402

LEFT, RIGHT = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def fake_tasks(monkeypatch):
    FakeTask.instances = []
    monkeypatch.setattr(panel_module, "TaskJob", FakeTask)
    return FakeTask


def make_canvas(qapp):
    canvas = ImageCanvas()
    canvas.resize(400, 300)
    canvas.show()
    canvas.set_levels([np.zeros((300, 400, 3), np.uint8)])  # an image the size of the widget: 1 image pixel = 1 pixel
    canvas.fit_to_window()
    events = {"add": [], "move": [], "remove": [], "toggle": []}
    canvas.pointAdded.connect(lambda x, y: events["add"].append((round(x), round(y))))
    canvas.pointMoved.connect(lambda i, x, y: events["move"].append((i, round(x), round(y))))
    canvas.pointRemoved.connect(events["remove"].append)
    canvas.pointToggled.connect(events["toggle"].append)
    return canvas, events


def at(canvas, x, y):
    p = canvas.image_to_widget(x, y)
    return QPoint(round(p.x()), round(p.y()))


# -- the canvas -------------------------------------------------------------------------------------------------


def test_nothing_is_edited_while_editing_is_off(qapp):
    canvas, events = make_canvas(qapp)
    canvas.set_overlay(np.array([[100.0, 100.0]]), np.array([True]), 40)
    QTest.mouseClick(canvas, LEFT, pos=at(canvas, 200, 150))
    QTest.mouseClick(canvas, RIGHT, pos=at(canvas, 100, 100))
    assert not any(events.values())
    canvas.close()


def test_clicking_empty_space_adds_a_point(qapp):
    canvas, events = make_canvas(qapp)
    canvas.set_overlay(np.array([[100.0, 100.0]]), np.array([True]), 40)
    canvas.set_edit_mode(True)
    QTest.mouseClick(canvas, LEFT, pos=at(canvas, 250, 180))
    assert events["add"] == [(250, 180)] and not events["move"]
    canvas.close()


def test_dragging_a_point_moves_it_and_a_plain_click_on_it_changes_nothing(qapp):
    canvas, events = make_canvas(qapp)
    canvas.set_overlay(np.array([[100.0, 100.0], [300.0, 200.0]]), np.array([True, True]), 40)
    canvas.set_edit_mode(True)
    QTest.mousePress(canvas, LEFT, pos=at(canvas, 300, 200))
    QTest.mouseMove(canvas, at(canvas, 320, 210))
    QTest.mouseMove(canvas, at(canvas, 340, 230))
    QTest.mouseRelease(canvas, LEFT, pos=at(canvas, 340, 230))
    assert events["move"] == [(1, 340, 230)] and not events["add"]
    QTest.mouseClick(canvas, LEFT, pos=at(canvas, 100, 100))  # on a point, no movement
    assert events["move"] == [(1, 340, 230)] and not events["add"]
    canvas.close()


def test_right_click_removes_the_point_under_the_mouse_only(qapp):
    canvas, events = make_canvas(qapp)
    canvas.set_overlay(np.array([[100.0, 100.0], [300.0, 200.0]]), np.array([True, True]), 40)
    canvas.set_edit_mode(True)
    QTest.mouseClick(canvas, RIGHT, pos=at(canvas, 301, 199))
    assert events["remove"] == [1]
    QTest.mouseClick(canvas, RIGHT, pos=at(canvas, 200, 150))  # nothing there
    assert events["remove"] == [1]
    canvas.close()


def test_double_click_switches_a_point_and_still_fits_the_view_elsewhere(qapp):
    canvas, events = make_canvas(qapp)
    canvas.set_overlay(np.array([[100.0, 100.0]]), np.array([True]), 40)
    canvas.set_edit_mode(True)
    QTest.mouseDClick(canvas, LEFT, pos=at(canvas, 100, 100))
    assert events["toggle"] == [0]
    canvas.zoom_to(3.0, canvas.image_to_widget(200, 150))
    QTest.mouseDClick(canvas, LEFT, pos=at(canvas, 250, 180))  # empty: the old behaviour, fit to window
    assert canvas.scale == pytest.approx(canvas.fit_scale())
    canvas.close()


def test_dragging_empty_space_still_pans_and_adds_no_point(qapp):
    canvas, events = make_canvas(qapp)
    canvas.set_overlay(np.array([[10.0, 10.0]]), np.array([True]), 20)
    canvas.set_edit_mode(True)
    canvas.zoom_to(2.0, canvas.image_to_widget(200, 150))
    before = canvas.center
    QTest.mousePress(canvas, LEFT, pos=QPoint(200, 150))
    QTest.mouseMove(canvas, QPoint(240, 170))
    QTest.mouseRelease(canvas, LEFT, pos=QPoint(240, 170))
    assert not events["add"] and (canvas.center.x() != before.x() or canvas.center.y() != before.y())
    canvas.close()


def test_the_overlay_can_be_cleared_and_points_far_away_are_not_grabbed(qapp):
    canvas, events = make_canvas(qapp)
    canvas.set_overlay(np.array([[100.0, 100.0]]), np.array([False]), 30)
    assert canvas.has_overlay
    canvas.set_edit_mode(True)
    QTest.mouseClick(canvas, RIGHT, pos=at(canvas, 140, 100))  # 40 px away: not the point
    assert not events["remove"]
    canvas.clear_overlay()
    assert not canvas.has_overlay
    canvas.grab()  # painting without points or with disabled ones must not fail
    canvas.set_overlay(np.array([[100.0, 100.0]]), np.array([False]), 30)
    canvas.grab()
    canvas.close()


# -- the viewer: coordinates, and which image the grid belongs to ------------------------------------------------

SHAPE = (60, 80)  # (height, width) of the test image


def open_with_grid(window, tmp_path, flip=True):
    image = tmp_path / "stack.fits"
    write_fits(image, np.full(SHAPE, 1000.0, np.float32))
    window.library_panel.add_image(image)
    window.open_path(image)
    window.flip_box.setChecked(flip)
    panel = window.background_panel
    grid = BackgroundGrid(np.array([10.0, 70.0]), np.array([5.0, 50.0]), np.array([True, False]), 16, (SHAPE[1], SHAPE[0]))
    panel._set_grid(grid, image)
    panel.edit_box.setChecked(True)
    return image, panel


def test_points_are_drawn_where_the_displayed_pixels_are(qapp, tmp_path):
    window = ViewerWindow()
    window.resize(1000, 700)
    window.show()
    _, panel = open_with_grid(window, tmp_path, flip=True)
    assert window.canvas.has_overlay and window.canvas._edit_mode
    expected = np.array([[10.0, SHAPE[0] - 5.0], [70.0, SHAPE[0] - 50.0]])  # FITS is shown bottom-up: y is mirrored
    assert np.allclose(window.canvas._overlay_xy, expected) and list(window.canvas._overlay_on) == [True, False]
    window.flip_box.setChecked(False)
    assert np.allclose(window.canvas._overlay_xy, [[10.0, 5.0], [70.0, 50.0]])
    window.close()


def test_edits_on_the_image_change_the_grid_in_array_coordinates(qapp, tmp_path):
    window = ViewerWindow()
    window.resize(1000, 700)
    window.show()
    _, panel = open_with_grid(window, tmp_path, flip=True)
    canvas = window.canvas
    canvas.zoom_to(6.0, canvas.image_to_widget(40, 30))
    QTest.mouseClick(canvas, LEFT, pos=at(canvas, 40, 25))  # display (40, 25) is array row 60 - 25 = 35
    assert len(panel.grid) == 3 and (panel.grid.x[2], panel.grid.y[2]) == (pytest.approx(40, abs=0.6), pytest.approx(35, abs=0.6))
    assert "점 3개 중 2개" in panel.grid_label.text() and len(canvas._overlay_xy) == 3
    QTest.mouseDClick(canvas, LEFT, pos=at(canvas, 70, SHAPE[0] - 50))  # the switched-off point
    assert panel.grid.enabled.tolist() == [True, True, True]
    QTest.mouseClick(canvas, RIGHT, pos=at(canvas, 10, SHAPE[0] - 5))
    assert len(panel.grid) == 2 and panel.grid.x.tolist()[0] == 70.0
    window.close()


def test_the_grid_shows_only_over_its_own_image_and_only_in_its_own_tab(qapp, tmp_path):
    window = ViewerWindow()
    image, panel = open_with_grid(window, tmp_path)
    assert window.canvas.has_overlay
    other = tmp_path / "other.fits"
    write_fits(other, np.zeros(SHAPE, np.float32))
    window.open_path(other)
    assert not window.canvas.has_overlay and not window.canvas._edit_mode  # another image: no points over it
    window.open_path(image)
    assert window.canvas.has_overlay
    window.new_tab()
    assert not window.canvas.has_overlay and window.background_panel.grid is None  # the new tab has no grid
    window.work_bar.set_current(0)
    assert window.canvas.has_overlay and window.background_panel.grid is panel.grid
    panel.clear_grid()
    assert not window.canvas.has_overlay and not panel.edit_box.isChecked()
    window.close()


def test_selecting_another_library_image_drops_the_grid(qapp, tmp_path):
    window = ViewerWindow()
    image, panel = open_with_grid(window, tmp_path)
    other = tmp_path / "other.fits"
    write_fits(other, np.zeros(SHAPE, np.float32))
    window.library_panel.add_image(other)  # selects it
    assert panel.grid is None and not window.canvas.has_overlay
    window.close()


# -- the panel: the two steps ------------------------------------------------------------------------------------


def lib_panel(tmp_path):
    panel = make_panel(tmp_path)
    image = touch(tmp_path / "out", "stack.fits")[0]
    panel.library.add_image(image)
    return panel, image


def test_step_buttons_follow_the_state(qapp, tmp_path):
    panel, image = lib_panel(tmp_path)
    assert panel.grid_button.isEnabled() and not panel.apply_button.isEnabled() and not panel.clear_grid_button.isEnabled()
    assert not panel.edit_box.isEnabled() and "격자 없음" in panel.grid_label.text()
    panel._set_grid(BackgroundGrid(np.array([1.0]), np.array([1.0]), np.array([True]), 8, (10, 10)), image)
    assert panel.apply_button.isEnabled() and panel.clear_grid_button.isEnabled() and panel.edit_box.isEnabled()
    panel.model_box.setCurrentIndex(panel.model_box.findData("ai"))
    assert not panel.grid_button.isEnabled() and panel.apply_button.isEnabled()  # the AI model needs no grid
    panel.model_box.setCurrentIndex(panel.model_box.findData("rbf"))
    assert panel.grid_button.isEnabled()


def test_step_one_runs_a_grid_task_and_keeps_the_result_for_editing(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel, image = lib_panel(tmp_path)
    panel.grid_spin.setValue(9)
    opened, changed, edit_states = [], [], []
    panel.resultReady.connect(opened.append)
    panel.gridChanged.connect(lambda: changed.append(True))
    panel.editModeChanged.connect(edit_states.append)
    panel.run_grid()
    job = fake_tasks.instances[0]
    assert job.task == "background_grid" and job.args[0] == image and job.args[1].grid == 9 and panel.running
    grid = BackgroundGrid(np.array([5.0, 9.0]), np.array([4.0, 8.0]), np.array([True, True]), 12, (50, 40))
    job.script = [("done", StepResult("background_grid", [], image, ["✔ 격자 계산: 점 2개 중 2개가 배경으로 켜졌습니다"], data=grid))]
    panel._poll()
    assert panel.grid is grid and panel.grid_image == image and panel.edit_box.isChecked() and edit_states == [True]
    assert opened == [str(image)] and changed and panel.library.images() == [image]  # the library is untouched
    assert panel.apply_button.isEnabled() and "점 2개 중 2개" in panel.grid_label.text()


def test_step_two_sends_a_copy_of_the_edited_grid(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel, image = lib_panel(tmp_path)
    grid = BackgroundGrid(np.array([5.0, 9.0, 20.0]), np.array([4.0, 8.0, 30.0]), np.array([True, True, True]), 12, (50, 40))
    panel._set_grid(grid, image)
    panel.grid_toggle(1)
    panel.grid_add(25, 20)
    panel.model_box.setCurrentIndex(panel.model_box.findData("rbf"))
    panel.run_apply()
    job = fake_tasks.instances[0]
    sent = job.args[4]
    assert job.task == "background" and job.args[0] == image and job.args[1].model == "rbf"
    assert len(sent) == 4 and sent.enabled.tolist() == [True, False, True, True] and sent is not panel.grid
    panel.grid_remove(0)
    assert len(sent) == 4  # later edits do not change the job that already started


def test_step_two_needs_a_grid_for_this_image(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel, image = lib_panel(tmp_path)
    panel.run_apply()
    assert not fake_tasks.instances and "격자 계산" in calls["warning"][-1]


def test_editing_a_grid_that_does_not_exist_is_harmless(qapp, tmp_path):
    panel, _ = lib_panel(tmp_path)
    panel.grid_add(1, 1)
    panel.grid_move(0, 1, 1)
    panel.grid_remove(0)
    panel.grid_toggle(0)
    assert panel.grid is None


# -- the tasks, in a real worker process ------------------------------------------------------------------------


def test_the_grid_task_returns_the_grid_and_the_correction_task_uses_an_edited_one(tmp_path):
    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[0:240, 0:320].astype(np.float32)
    image = (1000 + 50 * (xx / 320 - 0.5) + rng.normal(0, 3, (240, 320))).astype(np.float32)
    source = tmp_path / "한글 스택.fits"
    write_fits(source, image)
    settings = BackgroundSettings(model="rbf", grid=10)
    step = task_background_grid(source, settings)
    assert step.kind == "background_grid" and step.outputs == [] and step.open_path == source
    grid = step.data
    assert isinstance(grid, BackgroundGrid) and grid.active > 30 and any("격자 계산" in line for line in step.lines)
    grid.add(160, 120)
    grid.toggle(0)
    out = tmp_path / "한글 스택_bkg.fits"
    done = task_background(source, settings, out, False, grid)
    saved = read_fits(out)
    assert saved.data.shape == image.shape and "background grid" in " ".join(map(str, saved.header["HISTORY"]))
    assert any("편집한 격자 점" in line for line in done.lines)
    assert saved.data[:, :40].mean() == pytest.approx(saved.data[:, -40:].mean(), abs=6)  # the tilt is gone


def test_the_grid_survives_the_trip_to_a_worker_process(tmp_path):
    from astrokit.jobs import TaskJob

    image = np.random.default_rng(5).normal(1000, 3, (160, 220)).astype(np.float32)
    source = tmp_path / "x.fits"
    write_fits(source, image)
    job = TaskJob("background_grid", (source, BackgroundSettings(grid=8)))
    job.start()
    events, deadline = [], time.monotonic() + 120
    while not job.finished and time.monotonic() < deadline:
        events += job.poll()
        time.sleep(0.05)
    assert events[-1][0] == "done", events[-1]
    grid = events[-1][1].data
    assert isinstance(grid, BackgroundGrid) and len(grid) > 20 and grid.size == (220, 160)
    out = tmp_path / "x_bkg.fits"
    job = TaskJob("background", (source, BackgroundSettings(model="polynomial", order=1), out, False, grid))
    job.start()
    events, deadline = [], time.monotonic() + 120
    while not job.finished and time.monotonic() < deadline:
        events += job.poll()
        time.sleep(0.05)
    assert events[-1][0] == "done" and out.exists()
