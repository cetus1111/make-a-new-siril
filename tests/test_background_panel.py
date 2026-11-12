import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
from test_pipeline_panel import silence, touch  # noqa: E402

import astrokit.gui.background_panel as panel_module  # noqa: E402
from astrokit.background import BackgroundSettings  # noqa: E402
from astrokit.colour import ColourSettings  # noqa: E402
from astrokit.gui.background_panel import BackgroundPanel, colour_output_for, output_for  # noqa: E402
from astrokit.gui.library_panel import LibraryPanel  # noqa: E402
from astrokit.gui.viewer import ViewerWindow  # noqa: E402
from astrokit.io import write_fits  # noqa: E402
from astrokit.pipeline import StepResult  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


class FakeTask:
    instances: list = []

    def __init__(self, task, args):
        self.task, self.args = task, args
        self.script: list = []
        self.started = self.cancelled = self.terminated = False
        FakeTask.instances.append(self)

    def start(self):
        self.started = True

    def poll(self):
        events, self.script = self.script, []
        return events

    def cancel(self):
        self.cancelled = True

    def terminate(self):
        self.terminated = True


@pytest.fixture
def fake_tasks(monkeypatch):
    FakeTask.instances = []
    monkeypatch.setattr(panel_module, "TaskJob", FakeTask)
    return FakeTask


def make_panel(tmp_path):
    return BackgroundPanel(LibraryPanel(store=tmp_path / "library.json"))


def test_the_target_follows_the_library_selection(qapp, tmp_path):
    panel = make_panel(tmp_path)
    assert "고르세요" in panel.target_label.text() and not panel.run_button.isEnabled()
    first, second = touch(tmp_path / "out", "stack.fits", "other.fits")
    panel.library.add_image(first)
    assert panel.target_label.text() == "대상: stack.fits" and panel.run_button.isEnabled()
    panel.library.add_image(second)
    assert panel.target_label.text() == "대상: other.fits"
    panel.library.remove_selected()  # the list then selects the neighbour
    assert panel.target_label.text() == "대상: stack.fits"
    panel.library.remove_selected()
    assert not panel.run_button.isEnabled() and "고르세요" in panel.target_label.text()


def test_running_cleans_the_selected_image_with_the_panel_settings(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel = make_panel(tmp_path)
    image = touch(tmp_path / "out", "stack.fits")[0]
    panel.library.add_image(image)
    panel.model_box.setCurrentIndex(panel.model_box.findData("rbf"))
    assert not panel.order_spin.isEnabled()  # the order only means something for polynomials
    panel.model_box.setCurrentIndex(panel.model_box.findData("polynomial"))
    panel.order_spin.setValue(2)
    panel.grid_spin.setValue(9)
    panel.tolerance_spin.setValue(2.0)
    panel.correction_box.setCurrentIndex(panel.correction_box.findData("divide"))
    panel.save_model_box.setChecked(True)
    opened, states = [], []
    panel.resultReady.connect(opened.append)
    panel.runningChanged.connect(states.append)
    panel.run()
    job = fake_tasks.instances[0]
    output = tmp_path / "out" / "stack_bkg.fits"
    settings = BackgroundSettings(model="polynomial", order=2, grid=9, tolerance=2.0, correction="divide")
    assert job.task == "background" and job.args == (image, settings, output, True) and job.started
    assert panel.running and states == [True] and not panel.run_button.isEnabled() and panel.cancel_button.isEnabled()
    assert not panel.library.list.isEnabled() and "시작: 배경 추출 — stack.fits" in panel.log.toPlainText()

    job.script = [("progress", "fit", 1, 2, "배경 곡면 계산")]
    panel._poll()
    assert "배경 곡면 계산" in panel.status.text() and panel.progress.value() == round(1000 * (35 + 5) / 100)
    job.script = [("done", StepResult("background", [output], output, ["✔ 배경 추출: 다항식 차수 2, 나누기"]))]
    touch(tmp_path / "out", "stack_bkg.fits")
    panel._poll()
    assert not panel.running and states == [True, False] and opened == [str(output)]
    assert panel.library.images() == [image, output] and panel.library.selected_path() == output  # ready to be cleaned again
    assert "✔ 배경 추출" in panel.log.toPlainText() and panel.progress.value() == 1000 and not calls["critical"]
    assert panel.run_button.isEnabled() and panel.library.list.isEnabled()


def test_a_result_can_be_cleaned_again_and_names_do_not_collide_with_the_source(qapp, tmp_path):
    assert output_for(tmp_path / "m31.fits") == tmp_path / "m31_bkg.fits"
    assert output_for(tmp_path / "m31_bkg.fits") == tmp_path / "m31_bkg_bkg.fits"
    assert output_for(tmp_path / "m31.fit") == tmp_path / "m31_bkg.fits"


def test_running_without_a_selection_or_with_a_vanished_file_explains_itself(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel = make_panel(tmp_path)
    panel.run()
    assert "이미지를 고르세요" in calls["warning"][-1] and not fake_tasks.instances
    image = touch(tmp_path / "out", "stack.fits")[0]
    panel.library.add_image(image)
    image.unlink()
    panel.run()
    assert "찾을 수 없습니다" in calls["warning"][-1] and panel.library.images() == [] and not fake_tasks.instances


def test_existing_output_is_only_overwritten_after_asking(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel = make_panel(tmp_path)
    image = touch(tmp_path / "out", "stack.fits", "stack_bkg.fits")[0]
    panel.library.add_image(image)
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        lambda parent, title, text, *a: (asked.append(text), QMessageBox.StandardButton.No)[1])
    panel.run()
    assert "stack_bkg.fits이(가) 이미 있습니다" in asked[-1] and not fake_tasks.instances and not panel.running
    monkeypatch.setattr(QMessageBox, "question", lambda parent, title, text, *a: QMessageBox.StandardButton.Yes)
    panel.run()
    assert len(fake_tasks.instances) == 1


def test_cancel_errors_and_blocking(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel = make_panel(tmp_path)
    panel.library.add_image(touch(tmp_path / "out", "stack.fits")[0])
    panel.set_blocked(True)
    assert not panel.run_button.isEnabled()
    panel.run()
    assert not fake_tasks.instances  # another panel is running a job
    panel.set_blocked(False)
    panel.run()
    panel.cancel()
    job = fake_tasks.instances[0]
    assert job.cancelled and "취소하는 중" in panel.status.text()
    job.script = [("cancelled",)]
    panel._poll()
    assert not panel.running and panel.status.text() == "취소됨" and len(panel.library.images()) == 1
    panel.run()
    fake_tasks.instances[-1].script = [("error", "ValueError: x", "trace")]
    panel._poll()
    assert calls["critical"] == ["ValueError: x"] and not panel.running and "trace" in panel.log.toPlainText()
    panel.run()
    panel.shutdown()
    assert fake_tasks.instances[-1].terminated and not panel.running


def test_a_worker_is_prepared_when_an_image_is_selected_not_while_running(qapp, tmp_path, monkeypatch, fake_tasks, no_prewarm):
    silence(monkeypatch)
    panel = make_panel(tmp_path)
    assert no_prewarm == []
    panel.library.add_image(touch(tmp_path / "out", "stack.fits")[0])
    assert no_prewarm == ["prepare"]
    no_prewarm.clear()
    panel.run()
    panel.library.add_image(touch(tmp_path / "out", "other.fits")[0])
    assert no_prewarm == []
    fake_tasks.instances[0].script = [("cancelled",)]
    panel._poll()
    assert no_prewarm == ["prepare"]


def test_the_library_and_background_menus_follow_the_calibration_menu(qapp):
    window = ViewerWindow()
    assert [a.text() for a in window.menuBar().actions()] == ["파일", "보기", "보정", "라이브러리", "배경 추출", "노이즈 제거", "컬러 보정"]
    library, background = (window.menuBar().actions()[i].menu() for i in (3, 4))
    assert [a.text() for a in library.actions()] == ["라이브러리에 저장", "라이브러리 보기"]
    assert [a.text() for a in background.actions() if not a.isSeparator()] == ["① 격자 계산", "② 격자로 배경 보정", "선택한 이미지 배경 추출", "작업 취소"]
    colour = window.menuBar().actions()[6].menu()  # colour balance has a menu of its own
    assert [a.text() for a in colour.actions() if not a.isSeparator()] == ["선택한 이미지 컬러 보정", "작업 취소"]
    assert window.colour_run_action.statusTip() and colour.actions()[-1] is window.bg_cancel_action
    assert all(a.statusTip() for m in (library, background) for a in m.actions() if not a.isSeparator() and a.text() != "작업 취소")
    # the library and the background settings are separate panels, each with its own dock and View-menu toggle
    # each dock holds one panel per work tab; the current tab's is on top
    assert window.library_dock.widget() is window.library_stack and window.library_stack.currentWidget() is window.library_panel
    assert window.background_dock.widget().widget() is window.background_stack  # inside a scroll area (see test_window_fit)
    assert window.background_stack.currentWidget() is window.background_panel
    assert window.library_dock is not window.background_dock and window.background_panel.library is window.library_panel
    for dock in (window.library_dock, window.background_dock):
        assert dock.toggleViewAction() in window.view_menu.actions()
    window.library_dock.hide()
    window.bg_show_action.trigger()  # 라이브러리 보기 brings up the library, not the settings
    assert not window.library_dock.isHidden()
    # the library sits on the right, the settings on the left beside the 보정 panel
    from PySide6.QtCore import Qt

    assert window.dockWidgetArea(window.library_dock) == Qt.DockWidgetArea.RightDockWidgetArea
    assert window.dockWidgetArea(window.background_dock) == Qt.DockWidgetArea.LeftDockWidgetArea
    assert not hasattr(window.background_panel, "add_button") and not hasattr(window.pipeline_panel, "bg_model_box")


def test_finished_stacks_arrive_in_the_library_and_the_open_image_can_be_added(qapp, tmp_path, monkeypatch):
    silence(monkeypatch)
    window = ViewerWindow()
    library = window.library_panel
    stack = tmp_path / "stack.fits"
    write_fits(stack, np.zeros((8, 8), np.float32))
    window.pipeline_panel.imageSaved.emit(str(stack))
    assert library.images() == [stack] and library.selected_path() == stack
    assert window.background_panel.target_label.text() == "대상: stack.fits"

    window.pipeline_panel._on_step_done(StepResult("master:dark", [tmp_path / "m.fits"], tmp_path / "m.fits", []))
    window.pipeline_panel._on_step_done(StepResult("register", [tmp_path / "r.fits"], tmp_path / "r.fits", []))
    assert library.images() == [stack]  # only finished images, not masters or aligned frames
    window.pipeline_panel._on_step_done(StepResult("stack", [stack], stack, ["✔ 합성"]))
    assert library.images() == [stack]  # the same file is not listed twice

    other = tmp_path / "other.fits"
    write_fits(other, np.zeros((8, 8), np.float32))
    window.bg_add_action.trigger()  # nothing open yet
    assert library.images() == [stack]
    assert window.open_path(other)
    window.library_dock.hide()
    window.bg_add_action.trigger()
    assert library.images() == [stack, other] and library.selected_path() == other and not window.library_dock.isHidden()
    library.list.itemDoubleClicked.emit(library.list.item(0))
    assert window._path == stack  # double-clicking a library entry shows it


def test_only_one_job_runs_at_a_time(qapp, tmp_path, monkeypatch):
    silence(monkeypatch)
    window = ViewerWindow()
    bg, pipeline = window.background_panel, window.pipeline_panel
    window.library_panel.add_image(touch(tmp_path / "out", "stack.fits")[0])
    monkeypatch.setattr(panel_module, "TaskJob", FakeTask)
    FakeTask.instances = []
    bg.run()
    assert not window.bg_run_action.isEnabled() and window.bg_cancel_action.isEnabled()
    assert not window.all_action.isEnabled() and not any(a.isEnabled() for a in window.step_actions.values())
    assert not pipeline.start_button.isEnabled()
    pipeline.start()
    assert not pipeline.running  # blocked while the background panel works
    FakeTask.instances[0].script = [("cancelled",)]
    bg._poll()
    assert window.bg_run_action.isEnabled() and not window.bg_cancel_action.isEnabled()
    assert window.all_action.isEnabled() and pipeline.start_button.isEnabled()
    window.background_panel.shutdown()


def test_the_real_task_cleans_an_image_from_the_library_end_to_end(qapp, tmp_path, monkeypatch):
    import time

    silence(monkeypatch)
    yy, xx = np.mgrid[0:300, 0:400].astype(np.float32)
    image = 1000 + 0.5 * xx + np.random.default_rng(0).normal(0, 3, (300, 400)).astype(np.float32)
    source = tmp_path / "stack.fits"
    write_fits(source, image)
    panel = make_panel(tmp_path)
    opened = []
    panel.resultReady.connect(opened.append)
    panel.library.add_image(source)
    panel.run()
    deadline = time.monotonic() + 120
    while panel.running and time.monotonic() < deadline:
        panel._poll()
        QApplication.processEvents()
        time.sleep(0.05)
    output = tmp_path / "stack_bkg.fits"
    assert not panel.running and output.exists() and opened == [str(output)]
    assert panel.library.images() == [source, output]
    panel.shutdown()


def test_colour_balance_runs_on_the_selected_image_with_its_own_settings(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel = make_panel(tmp_path)
    image = touch(tmp_path / "out", "stack.fits")[0]
    panel.library.add_image(image)
    assert colour_output_for(image) == tmp_path / "out" / "stack_color.fits"
    panel.white_box.setChecked(False)
    opened = []
    panel.resultReady.connect(opened.append)
    panel.run_colour()
    job = fake_tasks.instances[0]
    output = tmp_path / "out" / "stack_color.fits"
    assert job.task == "colour" and job.args == (image, ColourSettings(neutralize=True, white_balance=False), output) and job.started
    assert panel.running and "시작: 컬러 보정 — stack.fits" in panel.log.toPlainText()
    job.script = [("progress", "stars", 0, 1, "별 색 측정")]
    panel._poll()
    assert "별 색 측정" in panel.status.text() and panel.progress.value() == round(1000 * 25 / 100)
    job.script = [("done", StepResult("colour", [output], output, ["✔ 컬러 보정"]))]
    touch(tmp_path / "out", "stack_color.fits")
    panel._poll()
    assert not panel.running and opened == [str(output)] and panel.library.images() == [image, output]


def test_colour_balance_needs_at_least_one_step(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel = make_panel(tmp_path)
    panel.library.add_image(touch(tmp_path / "out", "stack.fits")[0])
    panel.neutralize_box.setChecked(False)
    panel.white_box.setChecked(False)
    panel.run_colour()
    assert not fake_tasks.instances and calls["warning"]
