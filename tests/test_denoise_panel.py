"""The noise-reduction panel, its menu, its place in the work tabs, and the task that does the work."""

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402
from test_background_panel import FakeTask  # noqa: E402
from test_pipeline_panel import silence, touch  # noqa: E402

import astrokit.gui.denoise_panel as panel_module  # noqa: E402
from astrokit import ai_denoise, settings  # noqa: E402
from astrokit.denoise import DenoiseSettings  # noqa: E402
from astrokit.gui.denoise_panel import DenoisePanel, estimate_seconds, format_duration, output_for  # noqa: E402
from astrokit.gui.library_panel import LibraryPanel  # noqa: E402
from astrokit.gui.viewer import ViewerWindow  # noqa: E402
from astrokit.io import read_fits, write_fits  # noqa: E402
from astrokit.pipeline import Cancelled, StepResult, task_denoise  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def fake_tasks(monkeypatch):
    FakeTask.instances = []
    monkeypatch.setattr(panel_module, "TaskJob", FakeTask)
    return FakeTask


def make_panel(tmp_path):
    return DenoisePanel(LibraryPanel(store=tmp_path / "library.json"))


def noisy_image(path, shape=(120, 160), sigma=40.0, seed=0):
    rng = np.random.default_rng(seed)
    data = (2000 + rng.normal(0, sigma, shape)).astype(np.float32)
    write_fits(path, data, {"EXPTIME": 600.0})
    return data


# -- the panel --------------------------------------------------------------------------------------------------


def test_the_target_follows_the_library_selection_and_the_name_of_the_result(qapp, tmp_path):
    panel = make_panel(tmp_path)
    assert "고르세요" in panel.target_label.text() and not panel.run_button.isEnabled()
    image = touch(tmp_path / "out", "stack_bkg.fits")[0]
    panel.library.add_image(image)
    assert panel.target_label.text() == "대상: stack_bkg.fits" and panel.run_button.isEnabled()
    assert output_for(image) == tmp_path / "out" / "stack_bkg_dn.fits"


def test_methods_and_the_controls_that_belong_to_them(qapp, tmp_path):
    panel = make_panel(tmp_path)
    assert [panel.method_box.itemData(i) for i in range(panel.method_box.count())] == ["ai", "wavelet"]
    assert not panel.ai_row.isHidden() and not panel.overlap_box.isHidden()
    panel.method_box.setCurrentIndex(panel.method_box.findData("wavelet"))
    assert panel.ai_row.isHidden() and panel.overlap_box.isHidden() and panel.estimate_label.isHidden()
    assert panel.strength_slider.isEnabled()  # the strength belongs to both methods
    panel.strength_slider.setValue(60)
    assert panel.strength_label.text() == "60%" and panel.denoise_settings().strength == pytest.approx(0.6)


def test_the_status_says_which_model_will_be_used_or_what_is_missing(qapp, tmp_path, monkeypatch):
    model = tmp_path / "dn" / "3.0.2" / "model.onnx"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"x")
    monkeypatch.setattr(ai_denoise, "runtime_available", lambda: True)
    monkeypatch.setattr(ai_denoise, "find_model", lambda configured=None: model if not configured or configured == str(model) else None)
    panel = make_panel(tmp_path)
    assert "3.0.2" in panel.ai_status.text() and panel.ai_status.toolTip() == str(model)
    panel.ai_model_edit.setText(str(tmp_path / "nothing.onnx"))
    panel._refresh_ai_status()
    assert "지정한 파일이 없습니다" in panel.ai_status.text()
    monkeypatch.setattr(ai_denoise, "find_model", lambda configured=None: None)
    panel.ai_model_edit.setText("")
    panel._refresh_ai_status()
    assert "찾지 못했습니다" in panel.ai_status.text()
    monkeypatch.setattr(ai_denoise, "runtime_available", lambda: False)
    panel._refresh_ai_status()
    assert "onnxruntime" in panel.ai_status.text()


def test_the_time_estimate_follows_the_image_size(qapp, tmp_path):
    small, large = tmp_path / "small.fits", tmp_path / "large.fits"
    write_fits(small, np.zeros((256, 256), np.float32))
    write_fits(large, np.zeros((3, 1024, 1536), np.float32))
    assert estimate_seconds(small) == pytest.approx(1.1) and estimate_seconds(large) > 20 * estimate_seconds(small)
    assert estimate_seconds(tmp_path / "missing.fits") is None
    assert format_duration(5) == "약 5초" and format_duration(0.2) == "약 1초" and format_duration(150) == "약 2분"
    panel = make_panel(tmp_path)
    panel.library.add_image(large)
    assert "예상 시간" in panel.estimate_label.text() and "약 38초" in panel.estimate_label.text()


def test_a_run_sends_the_settings_and_follows_the_progress(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"x")
    monkeypatch.setattr(ai_denoise, "runtime_available", lambda: True)
    panel = make_panel(tmp_path)
    image = touch(tmp_path / "out", "stack_bkg.fits")[0]
    panel.library.add_image(image)
    panel.ai_model_edit.setText(str(model))
    panel.strength_slider.setValue(80)
    panel.overlap_box.setCurrentIndex(panel.overlap_box.findData(64))
    opened, states = [], []
    panel.resultReady.connect(opened.append)
    panel.runningChanged.connect(states.append)
    panel.run()
    job = fake_tasks.instances[0]
    output = tmp_path / "out" / "stack_bkg_dn.fits"
    assert job.task == "denoise" and job.args == (
        image, DenoiseSettings(method="ai", strength=0.8, ai_model=str(model), overlap=64), output) and job.started
    assert panel.running and states == [True] and not panel.run_button.isEnabled() and panel.cancel_button.isEnabled()
    assert not panel.library.list.isEnabled() and "시작: 노이즈 제거 — stack_bkg.fits" in panel.log.toPlainText()
    time.sleep(0.01)
    panel._started -= 30  # pretend 30 s have passed: the remaining time can be estimated now
    job.script = [("progress", "denoise", 10, 40, "노이즈 제거")]
    panel._poll()
    assert "10/40" in panel.status.text() and "남은 시간" in panel.status.text()
    assert panel.progress.value() == round(1000 * 92 * 0.25 / 100)
    job.script = [("done", StepResult("denoise", [output], output, ["✔ 노이즈 제거: AI 모델 (GraXpert), 적용 강도 80%"]))]
    touch(tmp_path / "out", "stack_bkg_dn.fits")
    panel._poll()
    assert not panel.running and states == [True, False] and opened == [str(output)]
    assert panel.library.images() == [image, output] and panel.library.selected_path() == output  # the next step starts from it
    assert panel.progress.value() == 1000 and panel.run_button.isEnabled()


def test_without_onnxruntime_or_a_model_the_ai_run_does_not_start_but_the_wavelet_run_does(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel = make_panel(tmp_path)
    panel.library.add_image(touch(tmp_path / "out", "stack.fits")[0])
    monkeypatch.setattr(ai_denoise, "runtime_available", lambda: False)
    panel.run()
    assert not fake_tasks.instances and "pip install onnxruntime" in calls["warning"][-1]
    monkeypatch.setattr(ai_denoise, "runtime_available", lambda: True)
    monkeypatch.setattr(ai_denoise, "find_model", lambda configured=None: None)
    panel.run()
    assert not fake_tasks.instances and "model.onnx" in calls["warning"][-1]
    panel.method_box.setCurrentIndex(panel.method_box.findData("wavelet"))
    panel.run()  # the wavelet filter needs neither
    assert len(fake_tasks.instances) == 1 and fake_tasks.instances[0].args[1].method == "wavelet"


def test_running_asks_before_overwriting_and_needs_a_target(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel = make_panel(tmp_path)
    panel.method_box.setCurrentIndex(panel.method_box.findData("wavelet"))
    panel.run()
    assert not fake_tasks.instances and calls["warning"]
    image = touch(tmp_path / "out", "a.fits", "a_dn.fits")[0]
    panel.library.add_image(image)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)
    panel.run()
    assert not fake_tasks.instances
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    panel.run()
    assert len(fake_tasks.instances) == 1


def test_the_model_chosen_by_hand_is_remembered_and_is_not_the_background_model(qapp, tmp_path, monkeypatch):
    model = tmp_path / "내 모델" / "model.onnx"
    model.parent.mkdir()
    model.write_bytes(b"x")
    panel = make_panel(tmp_path)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(model), ""))
    panel.ai_browse.click()
    assert settings.load()["ai_denoise_model"] == str(model) and "ai_background_model" not in settings.load()
    assert make_panel(tmp_path).ai_model_edit.text() == str(model)
    panel.ai_model_edit.setText("")
    panel._ai_model_changed()
    assert "ai_denoise_model" not in settings.load()


# -- the menu and the tabs -----------------------------------------------------------------------------------------


def test_noise_reduction_sits_between_the_background_and_the_colour_balance(qapp):
    window = ViewerWindow()
    names = [a.text() for a in window.menuBar().actions()]
    assert names[-4:] == ["배경 추출", "노이즈 제거", "선명화", "컬러 보정"]
    menu = window.menuBar().actions()[names.index("노이즈 제거")].menu()
    assert [a.text() for a in menu.actions() if not a.isSeparator()] == ["선택한 이미지 노이즈 제거", "작업 취소"]
    assert window.denoise_run_action.statusTip() and window.denoise_dock.windowTitle() == "노이즈 제거"
    assert window.denoise_dock.widget().widget() is window.denoise_stack and window.denoise_stack.currentWidget() is window.denoise_panel
    docks = [d.windowTitle() for d in window.tabifiedDockWidgets(window.pipeline_dock)]
    assert "배경 추출" in docks and "노이즈 제거" in docks


def test_every_tab_has_its_own_noise_settings_and_one_job_runs_at_a_time(qapp):
    window = ViewerWindow()
    window.new_tab()
    a, b = window._tabs
    assert a.denoise is not b.denoise and a.denoise.library is a.library and b.denoise.library is b.library
    a.denoise.strength_slider.setValue(30)
    assert b.denoise.strength_slider.value() == 100
    window.work_bar.set_current(0)
    assert window.denoise_panel is a.denoise and window.denoise_stack.currentWidget() is a.denoise

    class Busy:
        finished = False

        def poll(self):
            return []

        def cancel(self):
            pass

        def terminate(self):
            pass

    b.denoise._job = Busy()
    b.denoise.runningChanged.emit(True)
    assert not a.panel.start_button.isEnabled() and not a.background.run_button.isEnabled() and not a.denoise.run_button.isEnabled()
    assert not window.denoise_run_action.isEnabled() and window.denoise_cancel_action.isEnabled()
    assert not window.bg_run_action.isEnabled() and not window.colour_run_action.isEnabled()
    cancelled = []
    b.denoise.cancel = lambda: cancelled.append(True)
    window.denoise_cancel_action.trigger()
    assert cancelled == [True]
    b.denoise._job = None
    b.denoise.runningChanged.emit(False)
    assert a.denoise.run_button.isEnabled() is False  # no image selected in this tab's library
    assert a.panel.start_button.isEnabled() and window.denoise_run_action.isEnabled()


def test_a_result_of_a_hidden_tab_waits_for_that_tab_and_the_workflow_order_is_kept(qapp, tmp_path):
    window = ViewerWindow()
    first = window._tabs[0]
    window.new_tab()
    result = tmp_path / "stack_dn.fits"
    write_fits(result, np.zeros((6, 8), np.float32))
    first.denoise.resultReady.emit(str(result))
    assert window._path is None
    window.work_bar.set_current(0)
    assert window._path == result


def test_a_tab_with_a_running_noise_job_cannot_be_closed(qapp, monkeypatch):
    window = ViewerWindow()
    window.new_tab()

    class Busy:
        finished = False

        def poll(self):
            return []

        def cancel(self):
            pass

        def terminate(self):
            pass

    window._tabs[1].denoise._job = Busy()
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text, *a: warned.append(text))
    window.close_tab(1)
    assert len(window._tabs) == 2 and warned
    window._tabs[1].denoise._job = None


# -- the task ----------------------------------------------------------------------------------------------------


def test_the_task_writes_the_denoised_image_with_its_history(tmp_path):
    source = tmp_path / "한글 스택.fits"
    original = noisy_image(source)
    out = tmp_path / "한글 스택_dn.fits"
    seen = []
    step = task_denoise(source, DenoiseSettings(method="wavelet"), out, progress=lambda *e: seen.append(e[0]))
    saved = read_fits(out)
    assert saved.data.shape == original.shape and saved.data.std() < 0.5 * original.std()
    assert saved.header["EXPTIME"] == 600.0 and saved.header["ASKDN"].startswith("wavelet")
    assert "noise reduction" in " ".join(map(str, saved.header["HISTORY"])) and {"denoise", "save"} <= set(seen)
    assert step.kind == "denoise" and step.outputs == [out] and step.open_path == out
    assert any("웨이블릿" in line for line in step.lines) and any("→" in line for line in step.lines)
    with pytest.raises(ValueError, match="같은 파일"):
        task_denoise(source, DenoiseSettings(method="wavelet"), source)


def test_the_task_can_be_cancelled(tmp_path):
    source = tmp_path / "a.fits"
    noisy_image(source)
    with pytest.raises(Cancelled):
        task_denoise(source, DenoiseSettings(method="wavelet"), tmp_path / "b.fits", should_cancel=lambda: True)
    assert not (tmp_path / "b.fits").exists()


def test_the_task_runs_in_a_worker_process_with_a_korean_path(tmp_path):
    from astrokit.jobs import TaskJob

    source = tmp_path / "노이즈 테스트" / "스택.fits"
    source.parent.mkdir()
    noisy_image(source, shape=(200, 260))
    out = source.with_name("스택_dn.fits")
    job = TaskJob("denoise", (source, DenoiseSettings(method="wavelet", strength=0.7), out))
    job.start()
    events, deadline = [], time.monotonic() + 120
    while not job.finished and time.monotonic() < deadline:
        events += job.poll()
        time.sleep(0.05)
    assert events[-1][0] == "done", events[-1]
    assert out.exists() and any(e[0] == "progress" and e[1] == "denoise" for e in events)
