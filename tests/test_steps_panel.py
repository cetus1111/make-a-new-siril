import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
from synthetic import make_dataset  # noqa: E402
from test_pipeline_panel import FakeJob, silence, touch  # noqa: E402

import astrokit.gui.pipeline_panel as panel_module  # noqa: E402
from astrokit.background import BackgroundSettings  # noqa: E402
from astrokit.gui.pipeline_panel import PipelinePanel, expand  # noqa: E402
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


@pytest.fixture
def fake_jobs(monkeypatch):
    FakeJob.instances = []
    monkeypatch.setattr(panel_module, "PipelineJob", FakeJob)
    return FakeJob


def panel_with(tmp_path, **lists):
    panel = PipelinePanel()
    for kind, count in lists.items():
        panel.add_files(kind, touch(tmp_path / "raw", *[f"{kind.capitalize()}_{i}.fits" for i in range(1, count + 1)]))
    panel.folder_edit.setText(str(tmp_path / "out"))
    return panel


def test_every_step_explains_what_is_missing(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel = PipelinePanel()
    panel.run_step("bias")
    assert calls["warning"][-1].startswith("저장할 폴더")
    panel.folder_edit.setText(str(tmp_path / "out"))
    for step, kind in (("bias", "바이어스"), ("dark", "다크"), ("flat", "플랫")):
        panel.run_step(step)
        assert calls["warning"][-1] == f"{kind} 프레임을 추가하세요."
    panel.run_step("calibrate")
    assert calls["warning"][-1] == "라이트 프레임을 추가하세요."
    panel.add_files("light", touch(tmp_path / "raw", "Light_1.fits"))
    panel.run_step("calibrate")
    assert "마스터 프레임" in calls["warning"][-1]
    panel.run_step("register")
    assert "2장 이상" in calls["warning"][-1]
    panel.run_step("stack")
    assert "작업 프레임이 비어 있습니다" in calls["warning"][-1]
    with pytest.raises(ValueError):
        panel.run_step("polish")
    assert not fake_tasks.instances and not panel.running


def test_master_step_runs_a_task_and_fills_the_master_field(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel = panel_with(tmp_path, dark=3)
    results = []
    panel.resultReady.connect(results.append)
    panel.run_step("dark")
    job = fake_tasks.instances[0]
    frames = panel.lists["dark"].paths()
    assert job.started and job.task == "master" and panel.running and not panel.start_button.isEnabled()
    assert job.args == ("dark", frames, panel.settings(), tmp_path / "out", None)
    assert "시작: 마스터 다크 만들기: 3장" in panel.log.toPlainText()
    job.script = [("progress", "dark", 1, 2, "마스터 다크 합성 중")]
    panel._poll()
    assert panel.progress.value() == 500 and "마스터 다크  1/2" in panel.status.text()
    output = tmp_path / "out" / "master_dark.fits"
    lines = ["✔ 마스터 다크: 3/3장 합성 (시그마 클리핑)", f"  저장: {output}"]
    job.script = [("done", StepResult("master:dark", [output], output, lines))]
    panel._poll()
    assert not panel.running and panel.master_path("dark") == output and panel.master_path("bias") is None
    assert results == [str(output)] and "✔ 마스터 다크: 3/3장" in panel.log.toPlainText() and panel.progress.value() == 1000


def test_flat_step_passes_the_master_bias_when_one_is_set(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel = panel_with(tmp_path, flat=2)
    panel.run_step("flat")
    assert fake_tasks.instances[0].args[4] is None
    panel.shutdown()
    panel.set_master("bias", tmp_path / "master_bias.fits")
    panel.run_step("flat")
    assert fake_tasks.instances[1].args[4] == tmp_path / "master_bias.fits"
    assert "바이어스 제거" not in panel.log.toPlainText() or "master_bias.fits" in panel.log.toPlainText()
    assert "master_bias.fits" in panel.log.toPlainText()


def test_calibrate_step_uses_the_chosen_masters_and_hands_over_the_frames(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel = panel_with(tmp_path, light=3)
    panel.set_master("dark", tmp_path / "master_dark.fits")
    panel.set_master("flat", tmp_path / "master_flat.fits")
    panel.run_step("calibrate")
    job = fake_tasks.instances[0]
    lights = panel.lists["light"].paths()
    masters = {"bias": None, "dark": tmp_path / "master_dark.fits", "flat": tmp_path / "master_flat.fits"}
    assert job.task == "calibrate" and job.args == (lights, masters, panel.settings(), tmp_path / "out")
    outputs = [tmp_path / "out" / "calibrated" / f"cal_Light_{i}.fits" for i in range(1, 4)]
    job.script = [("progress", "calibrate", 2, 3, "라이트 보정"),
                  ("done", StepResult("calibrate", outputs, outputs[0], ["✔ 라이트 보정: 3장 저장"]))]
    panel._poll()
    assert panel.lists["sequence"].paths() == outputs and panel.lists["sequence"].title() == "작업 프레임 (3)"
    assert "작업 프레임 3장으로 교체했습니다" in panel.log.toPlainText() and panel.lists["light"].paths() == lights


def test_register_reads_the_work_frames_or_else_the_lights_and_hands_over(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel = panel_with(tmp_path, light=2)
    panel.run_step("register")
    job = fake_tasks.instances[0]
    assert job.task == "register" and job.args[0] == panel.lists["light"].paths()
    assert "작업 프레임이 비어 있어 라이트를 사용합니다" in panel.log.toPlainText()
    aligned = [tmp_path / "out" / "registered" / f"r_Light_{i}.fits" for i in (1, 2)]
    job.script = [("done", StepResult("register", aligned, aligned[0], ["✔ 정렬: 2/2장 저장"]))]
    panel._poll()
    assert panel.lists["sequence"].paths() == aligned
    panel.run_step("register")
    assert fake_tasks.instances[1].args[0] == aligned
    assert "라이트를 사용" not in panel.log.toPlainText()


def test_stack_step_reads_the_work_frames_and_writes_the_named_output(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel = panel_with(tmp_path, light=1)
    frames = touch(tmp_path / "aligned", "r_a.fits", "r_b.fits")
    panel.add_files("sequence", frames)
    panel.name_edit.setText("m31")
    results = []
    panel.resultReady.connect(results.append)
    panel.run_step("stack")
    job = fake_tasks.instances[0]
    output = tmp_path / "out" / "m31.fits"
    assert job.task == "stack" and job.args == (frames, panel.settings(), output)
    job.script = [("done", StepResult("stack", [output], output, ["✔ 합성: 2/2장"]))]
    panel._poll()
    assert results == [str(output)] and panel.lists["sequence"].paths() == frames


def test_background_step_cleans_the_given_image_with_the_panel_settings(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel = panel_with(tmp_path)
    image = touch(tmp_path / "in", "m31.fits")[0]
    panel.bg_model_box.setCurrentIndex(panel.bg_model_box.findData("rbf"))
    assert not panel.bg_order_spin.isEnabled()  # the order only means something for polynomials
    panel.bg_model_box.setCurrentIndex(panel.bg_model_box.findData("polynomial"))
    panel.bg_order_spin.setValue(2)
    panel.bg_grid_spin.setValue(9)
    panel.bg_tolerance_spin.setValue(2.0)
    panel.bg_correction_box.setCurrentIndex(panel.bg_correction_box.findData("divide"))
    panel.bg_save_model_box.setChecked(True)
    results = []
    panel.resultReady.connect(results.append)
    panel.run_step("background", source=image)
    job = fake_tasks.instances[0]
    output = tmp_path / "out" / "m31_bkg.fits"
    settings = BackgroundSettings(model="polynomial", order=2, grid=9, tolerance=2.0, correction="divide")
    assert job.task == "background" and job.args == (image, settings, output, True)
    assert "시작: 배경 추출 — m31.fits" in panel.log.toPlainText() and panel.running
    job.script = [("progress", "fit", 1, 2, "배경 곡면 계산")]
    panel._poll()
    assert "배경 곡면 계산" in panel.status.text() and 0 < panel.progress.value() < 1000
    job.script = [("done", StepResult("background", [output], output, ["✔ 배경 추출: 다항식 차수 2, 나누기"]))]
    panel._poll()
    assert results == [str(output)] and not panel.running and not calls["warning"]
    assert "✔ 배경 추출" in panel.log.toPlainText()


def test_background_step_defaults_to_the_stack_result_and_needs_an_image(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel = panel_with(tmp_path)
    panel.run_step("background")
    assert "배경을 제거할 이미지가 없습니다" in calls["warning"][-1] and not fake_tasks.instances
    stack = touch(tmp_path / "out", "stack.fits")[0]
    panel.run_step("background")
    assert fake_tasks.instances[0].args[0] == stack
    panel.shutdown()
    panel.name_edit.setText("stack.fits")
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        lambda parent, title, text, *a: (asked.append(text), QMessageBox.StandardButton.No)[1])
    touch(tmp_path / "out", "stack_bkg.fits")
    second = panel_with(tmp_path)
    second.run_step("background")
    assert "stack_bkg.fits이(가) 이미 있습니다" in asked[-1] and len(fake_tasks.instances) == 1


def test_steps_ask_before_overwriting_and_before_processing_color_lights(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel = panel_with(tmp_path, bias=2)
    master = tmp_path / "out" / "master_bias.fits"
    master.parent.mkdir(parents=True)
    master.write_bytes(b"old")
    monkeypatch.setattr(QMessageBox, "question",
                        lambda parent, title, text, *a: (calls["question"].append(text), QMessageBox.StandardButton.No)[1])
    panel.run_step("bias")
    assert "master_bias.fits이(가) 이미 있습니다" in calls["question"][-1] and not fake_tasks.instances
    monkeypatch.setattr(QMessageBox, "question", lambda parent, title, text, *a: QMessageBox.StandardButton.Yes)
    panel.run_step("bias")
    assert len(fake_tasks.instances) == 1
    panel.shutdown()

    bayer = tmp_path / "raw" / "Light_bayer.fits"
    write_fits(bayer, np.zeros((8, 8), np.uint16), {"BAYERPAT": "GRBG"})
    color = panel_with(tmp_path / "color")
    color.add_files("light", [bayer])
    color.add_files("light", touch(tmp_path / "raw", "Light_second.fits"))
    color.set_master("dark", tmp_path / "master_dark.fits")
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        lambda parent, title, text, *a: (asked.append(text), QMessageBox.StandardButton.No)[1])
    color.run_step("calibrate")
    color.run_step("register")
    assert len(asked) == 2 and all("BAYERPAT=GRBG" in text for text in asked) and len(fake_tasks.instances) == 1


def test_one_pass_run_loads_masters_for_kinds_without_frames(qapp, tmp_path, monkeypatch, fake_jobs):
    silence(monkeypatch)
    panel = panel_with(tmp_path, light=2)
    panel.set_master("dark", tmp_path / "master_dark.fits")
    panel.set_master("flat", tmp_path / "master_flat.fits")
    panel.add_files("flat", touch(tmp_path / "raw2", "Flat_1.fits"))
    panel.start()
    inputs = fake_jobs.instances[0].inputs
    assert inputs.master_dark == tmp_path / "master_dark.fits" and inputs.master_flat == tmp_path / "master_flat.fits"
    assert inputs.master_bias is None and len(inputs.flats) == 1
    assert "(파일에서 불러옴: 마스터 다크)" in panel.log.toPlainText()


def test_a_worker_is_prepared_when_frames_are_chosen_and_after_every_job(qapp, tmp_path, monkeypatch, fake_tasks, no_prewarm):
    silence(monkeypatch)
    panel = PipelinePanel()
    assert no_prewarm == []  # opening the panel starts nothing
    panel.add_files("bias", touch(tmp_path / "raw", "Bias_1.fits", "Bias_2.fits"))
    assert no_prewarm == ["prepare"]
    panel.lists["bias"].clear_all()
    assert no_prewarm == ["prepare"]  # empty lists: nothing to prepare for
    panel.add_files("bias", touch(tmp_path / "raw", "Bias_3.fits"))
    panel.folder_edit.setText(str(tmp_path / "out"))
    no_prewarm.clear()

    panel.run_step("bias")
    panel.add_files("dark", touch(tmp_path / "raw", "Dark_1.fits"))
    assert no_prewarm == []  # a running job is not slowed down by a warm-up
    output = tmp_path / "out" / "master_bias.fits"
    fake_tasks.instances[0].script = [("done", StepResult("master:bias", [output], output, ["✔ ok"]))]
    panel._poll()
    assert "prepare" in no_prewarm and not panel.running

    for outcome in ([("cancelled",)], [("error", "ValueError: x", "")]):
        no_prewarm.clear()
        panel.run_step("bias")
        fake_tasks.instances[-1].script = outcome
        panel._poll()
        assert no_prewarm == ["prepare"] and not panel.running


def test_closing_the_window_stops_the_spare_worker(qapp, no_prewarm):
    window = ViewerWindow()
    no_prewarm.clear()
    assert window.close()
    assert no_prewarm == ["shutdown"]


def test_the_work_frames_list_is_the_first_one_on_the_files_tab(qapp):
    from PySide6.QtWidgets import QGroupBox

    panel = PipelinePanel()
    page = panel.tabs.widget(0).widget()
    boxes = [w.title().split(" (")[0] for w in page.findChildren(QGroupBox) if w.parent() is page]
    assert boxes == ["작업 프레임", "라이트", "다크", "플랫", "바이어스"]


def test_output_folder_is_suggested_from_any_frame_list(qapp, tmp_path):
    panel = PipelinePanel()
    panel.add_files("dark", touch(tmp_path / "darks", "Dark_1.fits"))
    assert Path(panel.folder_edit.text()) == tmp_path / "darks" / "astrokit_output"
    panel.add_files("light", touch(tmp_path / "lights", "Light_1.fits"))
    assert Path(panel.folder_edit.text()) == tmp_path / "lights" / "astrokit_output"
    panel.add_files("sequence", touch(tmp_path / "seq", "r_1.fits"))
    assert Path(panel.folder_edit.text()) == tmp_path / "lights" / "astrokit_output"


def test_calibration_menu_comes_after_file_and_view_and_runs_the_steps(qapp, monkeypatch):
    window = ViewerWindow()
    assert [action.text() for action in window.menuBar().actions()] == ["파일", "보기", "보정"]
    menu = window.menuBar().actions()[2].menu()
    texts = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert texts == ["마스터 바이어스 만들기", "마스터 다크 만들기", "마스터 플랫 만들기", "라이트 보정", "정렬", "합성",
                     "배경 추출", "한 번에 실행…", "작업 취소"]
    assert all(a.statusTip() for a in menu.actions() if not a.isSeparator() and a.text() != "작업 취소")
    separators = [a.isSeparator() for a in menu.actions()]
    assert separators == [False, False, False, True, False, False, False, True, False, True, False, True, False]
    ran = []
    monkeypatch.setattr(window.pipeline_panel, "run_step", lambda step, source=None: ran.append((step, source)))
    monkeypatch.setattr(window.pipeline_panel, "start", lambda: ran.append(("all", None)))
    for step in ("bias", "dark", "flat", "calibrate", "register", "stack"):
        window.pipeline_dock.hide()
        window.step_actions[step].trigger()
        assert ran[-1] == (step, None) and not window.pipeline_dock.isHidden()
    window._path = Path("opened.fits")
    window.step_actions["background"].trigger()
    assert ran[-1] == ("background", Path("opened.fits"))  # the image on screen is the one that gets cleaned
    window.pipeline_dock.hide()
    window.all_action.trigger()
    assert ran[-1] == ("all", None) and not window.pipeline_dock.isHidden() and len(ran) == 8


def test_menu_is_locked_while_a_job_runs_and_offers_cancel(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    window = ViewerWindow()
    panel = window.pipeline_panel
    panel.add_files("bias", touch(tmp_path / "raw", "Bias_1.fits"))
    panel.folder_edit.setText(str(tmp_path / "out"))
    assert window.step_actions["bias"].isEnabled() and not window.cancel_action.isEnabled()
    window.step_actions["bias"].trigger()
    assert panel.running
    assert not any(a.isEnabled() for a in window.step_actions.values()) and not window.all_action.isEnabled()
    assert window.cancel_action.isEnabled()
    window.cancel_action.trigger()
    assert fake_tasks.instances[0].cancelled
    fake_tasks.instances[0].script = [("cancelled",)]
    panel._poll()
    assert all(a.isEnabled() for a in window.step_actions.values()) and window.all_action.isEnabled()
    assert not window.cancel_action.isEnabled()


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("steps_panel_raw"), n_lights=8)


def wait_idle(panel, limit=240):
    for _ in range(limit * 5):
        if not panel.running:
            return
        QTest.qWait(200)
    raise AssertionError(f"still running after {limit} s:\n{panel.log.toPlainText()}")


def test_step_by_step_through_the_menu_with_real_worker_processes(qapp, dataset, tmp_path):
    window = ViewerWindow()
    panel = window.pipeline_panel
    panel.classify_paths(expand([dataset["lights"][0].parent]))
    panel.folder_edit.setText(str(tmp_path / "out"))
    panel.reference_spin.setValue(4)
    out = tmp_path / "out"

    window.step_actions["bias"].trigger()
    wait_idle(panel)
    assert panel.master_path("bias") == out / "master_bias.fits" and (out / "master_bias.fits").exists()
    assert window._path == out / "master_bias.fits"
    window.step_actions["dark"].trigger()
    wait_idle(panel)
    window.step_actions["flat"].trigger()
    wait_idle(panel)
    assert "바이어스 제거: master_bias.fits" in panel.log.toPlainText()
    assert {k: panel.master_path(k) for k in ("bias", "dark", "flat")} == {k: out / f"master_{k}.fits" for k in ("bias", "dark", "flat")}

    window.step_actions["calibrate"].trigger()
    wait_idle(panel)
    calibrated = panel.lists["sequence"].paths()
    assert [p.name for p in calibrated] == [f"cal_Light_{i:02d}.fits" for i in range(8)] and all(p.exists() for p in calibrated)
    window.step_actions["register"].trigger()
    wait_idle(panel)
    aligned = panel.lists["sequence"].paths()
    assert [p.name for p in aligned] == [f"r_cal_Light_{i:02d}.fits" for i in range(8)]
    assert "기준 프레임 #4" in panel.log.toPlainText()
    window.step_actions["stack"].trigger()
    wait_idle(panel)
    result = out / "stack.fits"
    assert result.exists() and window._path == result and window.canvas.image_size == (800, 500)
    assert "✔ 합성: 8/8장" in panel.log.toPlainText() and panel.progress.value() == 1000
    assert abs(float(np.median(window._image[150:350, 250:550])) - 200) < 3
