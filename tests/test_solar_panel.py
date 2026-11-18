"""The solar-stacking panel and its place in the window: its own dock and menu, per-tab files and settings."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
from test_background_panel import FakeTask  # noqa: E402
from test_pipeline_panel import silence  # noqa: E402

import astrokit.gui.solar_panel as panel_module  # noqa: E402
from astrokit.gui.solar_panel import SolarPanel  # noqa: E402
from astrokit.gui.viewer import ViewerWindow  # noqa: E402
from astrokit.io import write_fits, write_ser  # noqa: E402
from astrokit.pipeline import StepResult  # noqa: E402
from astrokit.solar import SolarSettings  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def fake_tasks(monkeypatch):
    FakeTask.instances = []
    monkeypatch.setattr(panel_module, "TaskJob", FakeTask)
    return FakeTask


def video(folder, name="13_27_42.ser", frames=12):
    folder.mkdir(parents=True, exist_ok=True)
    write_ser(folder / name, [np.full((6, 8), i, np.uint8) for i in range(frames)])
    return folder / name


# -- the panel ------------------------------------------------------------------------------------------------


def test_a_video_goes_into_the_list_with_its_frame_count(qapp, tmp_path):
    panel = SolarPanel()
    assert not panel.run_button.isEnabled() and panel.count_label.text() == ""
    (tmp_path / "sun").mkdir()
    (tmp_path / "sun" / "notes.txt").write_text("x")
    assert panel.files.add_paths([video(tmp_path / "sun"), tmp_path / "sun" / "notes.txt"]) == 1
    assert panel.files.list.item(0).text() == "13_27_42.ser  (12프레임)"
    assert "1개 · 12프레임" in panel.files.title() and panel.count_label.text() == "합성에 쓸 프레임: 12장"
    assert panel.run_button.isEnabled()
    assert panel.folder_edit.text()  # a result folder is suggested from the first file


def test_the_choice_of_frames_changes_the_count_and_the_settings(qapp, tmp_path):
    panel = SolarPanel()
    panel.files.add_paths([video(tmp_path)])
    panel.first_spin.setValue(3)
    panel.last_spin.setValue(10)
    panel.every_spin.setValue(2)
    assert [p.name for p in panel.frames()] == [f"13_27_42.ser|{i}" for i in (2, 4, 6, 8)]
    assert panel.count_label.text() == "합성에 쓸 프레임: 4장"
    panel.mode_box.setCurrentIndex(panel.mode_box.findData("surface"))
    panel.canvas_box.setCurrentIndex(panel.canvas_box.findData("all"))
    settings = panel.settings()
    assert settings == SolarSettings(mode="surface", canvas="all", interpolation="lanczos", first=2, last=10, every=2, bayer="auto",
                                     local=True, ap_size=64, search=12, keep=50, iterations=1)
    panel.local_box.setChecked(False)
    assert not panel.settings().local and not panel.ap_box.isEnabled() and not panel.keep_spin.isEnabled()
    panel.local_box.setChecked(True)
    panel.ap_box.setCurrentIndex(panel.ap_box.findData(96))
    panel.keep_spin.setValue(30)
    panel.rounds_spin.setValue(2)
    panel.search_spin.setValue(20)
    assert panel.settings().ap_size == 96 and panel.settings().keep == 30 and panel.settings().iterations == 2 and panel.settings().search == 20
    panel.last_spin.setValue(0)
    assert panel.settings().last is None  # "끝까지"


def test_fits_files_work_in_the_same_list(qapp, tmp_path):
    panel = SolarPanel()
    for i in range(3):
        write_fits(tmp_path / f"f{i}.fits", np.zeros((6, 8), np.float32))
    panel.files.add_paths([tmp_path])
    assert panel.files.list.count() == 3 and panel.count_label.text() == "합성에 쓸 프레임: 3장"


def test_a_run_sends_the_files_and_the_settings_and_follows_the_progress(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel = SolarPanel()
    path = video(tmp_path / "sun")
    panel.files.add_paths([path])
    panel.folder_edit.setText(str(tmp_path / "out"))
    panel.name_edit.setText("태양")
    panel.local_box.setChecked(False)
    shown, saved, states = [], [], []
    panel.resultReady.connect(shown.append)
    panel.imageSaved.connect(saved.append)
    panel.runningChanged.connect(states.append)
    panel.run()
    job = fake_tasks.instances[0]
    output = tmp_path / "out" / "태양.fits"
    assert job.task == "solar" and job.started and job.args == ([path], panel.settings(), output)
    assert panel.running and states == [True] and "시작: 프레임 12장 (SER 1개, FITS 0개)" in panel.log.toPlainText()
    assert not panel.run_button.isEnabled() and panel.cancel_button.isEnabled() and not panel.files.isEnabled()
    job.script = [("progress", "align", 600, 1000, "프레임 정렬")]
    panel._poll()
    assert "프레임 정렬" in panel.status.text() and panel.progress.value() == round(1000 * 30 / 100)
    job.script = [("progress", "stack", 500, 1000, "합성")]
    panel._poll()
    assert panel.progress.value() == round(1000 * (50 + 22.5) / 100)
    job.script = [("done", StepResult("solar", [output], output, ["✔ 태양 합성: 12/12장"]))]
    panel._poll()
    assert not panel.running and states == [True, False] and shown == saved == [str(output)]
    assert "✔ 태양 합성: 12/12장" in panel.log.toPlainText() and panel.files.isEnabled()


def test_the_progress_bar_counts_the_local_stage_when_multi_point_alignment_is_on(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel = SolarPanel()
    panel.files.add_paths([video(tmp_path / "sun")])
    panel.folder_edit.setText(str(tmp_path / "out"))
    panel.run()
    assert fake_tasks.instances[0].args[1].local and "다중 지점 정렬" in panel.log.toPlainText()
    job = fake_tasks.instances[0]
    job.script = [("progress", "align", 1000, 1000, "프레임 정렬"), ("progress", "local", 500, 1000, "구역별 흔들림 측정·보정")]
    panel._poll()
    assert panel.progress.value() == round(1000 * (30 + 32.5) / 100)


def test_cancel_errors_and_the_checks_before_a_start(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel = SolarPanel()
    panel.run()
    assert "추가하세요" in calls["warning"][-1] and not fake_tasks.instances
    panel.files.add_paths([video(tmp_path, frames=1)])
    panel.run()
    assert "2장 이상" in calls["warning"][-1]
    panel.files.add_paths([video(tmp_path, "b.ser", frames=5)])
    panel.folder_edit.setText("")
    panel.run()
    assert "폴더" in calls["warning"][-1] and not fake_tasks.instances
    panel.folder_edit.setText(str(tmp_path / "o"))
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "solar_stack.fits").write_bytes(b"x")
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)
    panel.run()
    assert not fake_tasks.instances  # not overwritten
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    panel.run()
    job = fake_tasks.instances[0]
    panel.cancel()
    assert job.cancelled and "취소하는 중" in panel.status.text()
    job.script = [("cancelled",)]
    panel._poll()
    assert not panel.running and panel.status.text() == "취소됨"
    panel.run()
    fake_tasks.instances[1].script = [("error", "ValueError: x", "trace")]
    panel._poll()
    assert calls["critical"] == ["ValueError: x"] and panel.status.text() == "오류"


def test_a_blocked_panel_does_not_start(qapp, tmp_path, fake_tasks):
    panel = SolarPanel()
    panel.files.add_paths([video(tmp_path)])
    panel.set_blocked(True)
    assert not panel.run_button.isEnabled()
    panel.run()
    assert not fake_tasks.instances
    panel.set_blocked(False)
    assert panel.run_button.isEnabled()


def test_the_files_and_the_output_are_remembered(qapp, tmp_path):
    first = SolarPanel()
    path = video(tmp_path)
    first.files.add_paths([path])
    first.folder_edit.setText(str(tmp_path / "저장"))
    first.name_edit.setText("a.fits")
    state = first.state()
    second = SolarPanel()
    gone = tmp_path / "gone.ser"
    second.restore_state({**state, "files": state["files"] + [str(gone)]})
    assert second.files.paths() == [path] and second.folder_edit.text() == str(tmp_path / "저장") and second.name_edit.text() == "a.fits"
    assert second.output_path() == tmp_path / "저장" / "a.fits"
    second.name_edit.setText("b")
    assert second.output_path().name == "b.fits"


# -- the window -----------------------------------------------------------------------------------------------


def test_the_solar_panel_has_its_own_dock_and_menu_after_the_stars_work(qapp):
    window = ViewerWindow()
    titles = [a.text() for a in window.menuBar().actions()]
    assert titles.index("태양 합성") == titles.index("보정") + 1
    assert window.solar_dock.widget().widget() is window.solar_stack and window.solar_stack.currentWidget() is window.solar_panel
    menu = window.menuBar().actions()[titles.index("태양 합성")].menu()
    assert [a.text() for a in menu.actions() if not a.isSeparator()] == ["태양 프레임 합성", "작업 취소"]
    assert window.solar_run_action.statusTip() and not window.solar_cancel_action.isEnabled()


def test_every_tab_has_its_own_solar_panel_and_is_named_after_its_video(qapp, tmp_path):
    window = ViewerWindow()
    window.new_tab()
    a, b = window._tabs
    assert a.solar is not b.solar and window.solar_stack.count() == 2
    path = video(tmp_path / "2026-07-08 태양")
    b.solar.files.add_paths([path])
    assert not a.solar.files.paths() and window.tab_names()[1] == "2026-07-08 태양"
    window.work_bar.set_current(1)
    assert window.solar_panel is b.solar and window.solar_stack.currentWidget() is b.solar
    window.close_tab(0)
    assert window.solar_stack.count() == 1


def test_the_menu_item_opens_the_dock_and_runs_it(qapp, monkeypatch):
    window = ViewerWindow()
    ran = []
    monkeypatch.setattr(window.solar_panel, "run", lambda: ran.append(True))
    window.solar_dock.hide()
    window.solar_run_action.trigger()
    assert ran == [True] and not window.solar_dock.isHidden()


def test_one_job_at_a_time_includes_the_solar_panel(qapp, tmp_path, monkeypatch):
    class Busy:
        finished = False

        def poll(self):
            return []

        def cancel(self):
            pass

        def terminate(self):
            pass

    window = ViewerWindow()
    window.new_tab()
    a, b = window._tabs
    b.solar._job = Busy()
    b.solar.runningChanged.emit(True)
    every = [a.panel, a.background, a.denoise, a.colour, a.solar, b.panel, b.background, b.denoise, b.colour]
    assert all(panel._blocked for panel in every)
    assert not window.solar_run_action.isEnabled() and not window.colour_run_action.isEnabled() and not window.bg_run_action.isEnabled()
    assert window.solar_cancel_action.isEnabled() and not window.colour_cancel_action.isEnabled()
    cancelled = []
    b.solar.cancel = lambda: cancelled.append(True)
    window.solar_cancel_action.trigger()
    assert cancelled == [True]
    silence(monkeypatch)
    window.close_tab(1)  # a tab with a running job cannot be closed
    assert len(window._tabs) == 2
    b.solar._job = None
    b.solar.runningChanged.emit(False)
    assert not any(panel._blocked for panel in every) and window.solar_run_action.isEnabled()


def test_a_finished_stack_is_shown_in_its_tab_and_put_into_its_library(qapp, tmp_path):
    window = ViewerWindow()
    result = tmp_path / "solar_stack.fits"
    write_fits(result, np.zeros((20, 30), np.float32))
    first = window._tabs[0]
    first.solar.resultReady.emit(str(result))
    first.solar.imageSaved.emit(str(result))
    assert window._path == result and first.library.images() == [result]


def test_the_solar_files_come_back_in_the_next_session(qapp, tmp_path):
    first = ViewerWindow()
    path = video(tmp_path / "태양")
    first.solar_panel.files.add_paths([path])
    first.solar_panel.folder_edit.setText(str(tmp_path / "결과"))
    first.close()
    second = ViewerWindow()
    assert second.solar_panel.files.paths() == [path] and second.solar_panel.folder_edit.text() == str(tmp_path / "결과")
