"""The AI option of the background panel: the controls, the checks before a run, and what is remembered."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog  # noqa: E402
from test_background_panel import FakeTask, make_panel  # noqa: E402
from test_pipeline_panel import silence, touch  # noqa: E402

import astrokit.gui.background_panel as panel_module  # noqa: E402
from astrokit import ai_background, settings  # noqa: E402
from astrokit.background import BackgroundSettings  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def fake_tasks(monkeypatch):
    FakeTask.instances = []
    monkeypatch.setattr(panel_module, "TaskJob", FakeTask)
    return FakeTask


def choose_ai(panel):
    panel.model_box.setCurrentIndex(panel.model_box.findData("ai"))


def test_ai_is_one_of_the_surface_models_and_switches_the_unused_settings_off(qapp, tmp_path):
    panel = make_panel(tmp_path)
    assert [panel.model_box.itemData(i) for i in range(panel.model_box.count())] == ["polynomial", "rbf", "ai"]
    assert panel.ai_row.isHidden() and panel.order_spin.isEnabled() and panel.grid_spin.isEnabled()
    choose_ai(panel)
    assert not panel.ai_row.isHidden() and not panel.ai_status.isHidden()
    assert not panel.order_spin.isEnabled() and not panel.grid_spin.isEnabled() and not panel.tolerance_spin.isEnabled()
    assert panel.correction_box.isEnabled() and panel.save_model_box.isEnabled()  # these still apply
    panel.model_box.setCurrentIndex(panel.model_box.findData("rbf"))
    assert panel.ai_row.isHidden() and panel.grid_spin.isEnabled() and not panel.order_spin.isEnabled()


def test_the_status_says_which_model_will_be_used_or_what_is_missing(qapp, tmp_path, monkeypatch):
    model = tmp_path / "bge" / "1.0.1" / "model.onnx"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"x")
    monkeypatch.setattr(ai_background, "runtime_available", lambda: True)
    monkeypatch.setattr(ai_background, "find_model", lambda configured=None: model if not configured or configured == str(model) else None)
    panel = make_panel(tmp_path)
    choose_ai(panel)
    assert "1.0.1" in panel.ai_status.text() and panel.ai_status.toolTip() == str(model)
    panel.ai_model_edit.setText(str(tmp_path / "nothing.onnx"))
    panel._refresh_ai_status()
    assert "지정한 파일이 없습니다" in panel.ai_status.text()
    monkeypatch.setattr(ai_background, "find_model", lambda configured=None: None)
    panel.ai_model_edit.setText("")
    panel._refresh_ai_status()
    assert "찾지 못했습니다" in panel.ai_status.text()
    monkeypatch.setattr(ai_background, "runtime_available", lambda: False)
    panel._refresh_ai_status()
    assert "onnxruntime" in panel.ai_status.text()


def test_a_run_passes_the_ai_settings_and_uses_its_own_progress_stages(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"x")
    monkeypatch.setattr(ai_background, "runtime_available", lambda: True)
    panel = make_panel(tmp_path)
    image = touch(tmp_path / "out", "stack.fits")[0]
    panel.library.add_image(image)
    choose_ai(panel)
    panel.ai_model_edit.setText(str(model))
    panel.correction_box.setCurrentIndex(panel.correction_box.findData("divide"))
    panel.run()
    job = fake_tasks.instances[0]
    settings_sent = job.args[1]
    assert job.task == "background" and settings_sent == BackgroundSettings(
        model="ai", order=3, grid=12, tolerance=2.5, correction="divide", ai_model=str(model))
    job.script = [("progress", "infer", 1, 2, "AI 배경 추정")]
    panel._poll()
    assert "AI 배경 추정" in panel.status.text() and panel.progress.value() == round(1000 * 30 / 100)  # half of the 60 % stage


def test_without_onnxruntime_or_a_model_nothing_starts_and_the_user_is_told(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel = make_panel(tmp_path)
    panel.library.add_image(touch(tmp_path / "out", "stack.fits")[0])
    choose_ai(panel)
    monkeypatch.setattr(ai_background, "runtime_available", lambda: False)
    panel.run()
    assert not fake_tasks.instances and "pip install onnxruntime" in calls["warning"][-1]
    monkeypatch.setattr(ai_background, "runtime_available", lambda: True)
    monkeypatch.setattr(ai_background, "find_model", lambda configured=None: None)
    panel.run()
    assert not fake_tasks.instances and "model.onnx" in calls["warning"][-1]


def test_the_model_chosen_by_hand_is_remembered(qapp, tmp_path, monkeypatch):
    model = tmp_path / "내 모델" / "model.onnx"
    model.parent.mkdir()
    model.write_bytes(b"x")
    panel = make_panel(tmp_path)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(model), ""))
    panel.ai_browse.click()
    assert panel.ai_model_edit.text() == str(model) and settings.load()["ai_background_model"] == str(model)
    assert make_panel(tmp_path).ai_model_edit.text() == str(model)  # a new panel (a new tab, a new session) starts with it
    panel.ai_model_edit.setText("")
    panel._ai_model_changed()
    assert "ai_background_model" not in settings.load()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))  # cancelled: nothing changes
    panel.ai_browse.click()
    assert panel.ai_model_edit.text() == ""
