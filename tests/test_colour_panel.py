"""The colour-balance panel: its own dock and menu after the background and the noise, its own settings per tab."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
from test_background_panel import FakeTask  # noqa: E402
from test_pipeline_panel import silence  # noqa: E402

import astrokit.gui.colour_panel as panel_module  # noqa: E402
from astrokit.colour import ColourSettings  # noqa: E402
from astrokit.gui.colour_panel import ColourPanel, is_colour, output_for  # noqa: E402
from astrokit.gui.library_panel import LibraryPanel  # noqa: E402
from astrokit.gui.viewer import ViewerWindow  # noqa: E402
from astrokit.io import write_fits  # noqa: E402
from astrokit.pipeline import StepResult  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def fake_tasks(monkeypatch):
    FakeTask.instances = []
    monkeypatch.setattr(panel_module, "TaskJob", FakeTask)
    return FakeTask


def rgb(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    write_fits(folder / name, np.zeros((3, 12, 16), np.float32))
    return folder / name


def mono(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    write_fits(folder / name, np.zeros((12, 16), np.float32))
    return folder / name


def make_panel(tmp_path):
    return ColourPanel(LibraryPanel(store=tmp_path / "library.json"))


# -- the panel ------------------------------------------------------------------------------------------------


def test_the_result_is_named_after_its_source_and_only_rgb_files_count(tmp_path):
    assert output_for(tmp_path / "m51_bkg_dn.fits") == tmp_path / "m51_bkg_dn_color.fits"
    assert is_colour(rgb(tmp_path, "c.fits")) and not is_colour(mono(tmp_path, "m.fits"))
    assert not is_colour(tmp_path / "missing.fits")
    broken = tmp_path / "x.fits"
    broken.write_bytes(b"not a fits file")
    assert not is_colour(broken)


def test_the_target_follows_the_library_selection(qapp, tmp_path):
    panel = make_panel(tmp_path)
    assert "고르세요" in panel.target_label.text() and not panel.run_button.isEnabled()
    panel.library.add_image(rgb(tmp_path / "out", "stack_dn.fits"))
    assert panel.target_label.text() == "대상: stack_dn.fits" and panel.run_button.isEnabled()


def test_a_run_sends_the_settings_and_follows_the_progress(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel = make_panel(tmp_path)
    image = rgb(tmp_path / "out", "stack.fits")
    panel.library.add_image(image)
    panel.white_box.setChecked(False)
    opened, states = [], []
    panel.resultReady.connect(opened.append)
    panel.runningChanged.connect(states.append)
    panel.run()
    job = fake_tasks.instances[0]
    output = tmp_path / "out" / "stack_color.fits"
    assert job.task == "colour" and job.args == (image, ColourSettings(neutralize=True, white_balance=False), output) and job.started
    assert panel.running and states == [True] and "시작: 컬러 보정 — stack.fits" in panel.log.toPlainText()
    job.script = [("progress", "stars", 0, 1, "별 색 측정")]
    panel._poll()
    assert "별 색 측정" in panel.status.text() and panel.progress.value() == round(1000 * 25 / 100)
    job.script = [("done", StepResult("colour", [output], output, ["✔ 컬러 보정"]))]
    rgb(tmp_path / "out", "stack_color.fits")
    panel._poll()
    assert not panel.running and states == [True, False] and opened == [str(output)]
    assert panel.library.images() == [image, output] and panel.library.selected_path() == output


def test_at_least_one_step_must_be_chosen(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel = make_panel(tmp_path)
    panel.library.add_image(rgb(tmp_path / "out", "stack.fits"))
    panel.neutralize_box.setChecked(False)
    panel.white_box.setChecked(False)
    panel.run()
    assert not fake_tasks.instances and calls["warning"]


def test_a_mono_image_is_refused_with_its_name_before_anything_starts(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel = make_panel(tmp_path)
    panel.library.add_image(mono(tmp_path / "out", "gray.fits"))
    panel.run()
    assert not fake_tasks.instances and "gray.fits" in calls["warning"][-1] and "RGB" in calls["warning"][-1]


def test_several_images_are_done_one_after_another(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel = make_panel(tmp_path)
    paths = [rgb(tmp_path / "out", n) for n in ("a.fits", "b.fits", "c.fits")]
    for p in paths:
        panel.library.add_image(p)
    panel.library.list.selectAll()
    assert "이미지 3개" in panel.target_label.text()
    states = []
    panel.runningChanged.connect(states.append)
    panel.run()
    for k, path in enumerate(paths):
        job = fake_tasks.instances[k]
        assert job.args[0] == path and f"[{k + 1}/3]" in panel.status.text()
        out = output_for(path)
        rgb(tmp_path / "out", out.name)
        job.script = [("done", StepResult("colour", [out], out, ["✔"]))]
        panel._poll()
    assert states == [True, False] and len(fake_tasks.instances) == 3 and "이미지 3개를 모두 처리했습니다" in panel.log.toPlainText()


def test_one_mono_file_among_several_stops_the_whole_batch_before_it_starts(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel = make_panel(tmp_path)
    for p in (rgb(tmp_path / "out", "a.fits"), mono(tmp_path / "out", "b.fits")):
        panel.library.add_image(p)
    panel.library.list.selectAll()
    panel.run()
    assert not fake_tasks.instances and "b.fits" in calls["warning"][-1] and "a.fits" not in calls["warning"][-1]


def test_overwriting_is_asked_once(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel = make_panel(tmp_path)
    source = rgb(tmp_path / "out", "stack.fits")
    panel.library.add_image(source)
    rgb(tmp_path / "out", "stack_color.fits")
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)
    panel.run()
    assert not fake_tasks.instances
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    panel.run()
    assert len(fake_tasks.instances) == 1


# -- the window: the order of the work ----------------------------------------------------------------------------


def test_the_panels_and_menus_follow_the_order_of_the_work(qapp):
    window = ViewerWindow()
    titles = [a.text() for a in window.menuBar().actions()]
    assert titles[-4:] == ["배경 추출", "노이즈 제거", "선명화", "컬러 보정"]
    docks = [window.pipeline_dock.windowTitle()] + [d.windowTitle() for d in window.tabifiedDockWidgets(window.pipeline_dock)]
    assert sorted(docks) == sorted(["보정·정렬·합성", "태양 합성", "배경 추출", "노이즈 제거", "선명화", "컬러 보정"])
    assert window.colour_dock.widget().widget() is window.colour_stack and window.colour_stack.currentWidget() is window.colour_panel
    menu = window.menuBar().actions()[titles.index("컬러 보정")].menu()
    assert [a.text() for a in menu.actions() if not a.isSeparator()] == ["선택한 이미지 컬러 보정", "작업 취소"]
    assert menu.actions()[-1] is window.colour_cancel_action and window.colour_cancel_action is not window.bg_cancel_action


def test_the_background_panel_no_longer_holds_the_colour_controls(qapp):
    panel = ViewerWindow().background_panel
    for name in ("neutralize_box", "white_box", "colour_button", "run_colour", "colour_settings"):
        assert not hasattr(panel, name)


def test_every_tab_has_its_own_colour_panel(qapp):
    window = ViewerWindow()
    window.new_tab()
    a, b = window._tabs
    assert a.colour is not b.colour and a.colour.library is a.library and b.colour.library is b.library
    a.colour.white_box.setChecked(False)
    assert b.colour.white_box.isChecked()
    window.work_bar.set_current(0)
    assert window.colour_panel is a.colour and window.colour_stack.currentWidget() is a.colour
    assert window.colour_stack.count() == 2
    window.close_tab(1)
    assert window.colour_stack.count() == 1


def test_one_job_at_a_time_includes_the_colour_panel(qapp):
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
    b.colour._job = Busy()
    b.colour.runningChanged.emit(True)
    every = [a.panel, a.background, a.denoise, a.colour, b.panel, b.background, b.denoise]
    assert all(panel._blocked for panel in every)
    assert not window.colour_run_action.isEnabled() and not window.bg_run_action.isEnabled() and not window.denoise_run_action.isEnabled()
    assert window.colour_cancel_action.isEnabled() and not window.bg_cancel_action.isEnabled()
    cancelled = []
    b.colour.cancel = lambda: cancelled.append(True)
    window.colour_cancel_action.trigger()
    assert cancelled == [True]
    b.colour._job = None
    b.colour.runningChanged.emit(False)
    assert not any(panel._blocked for panel in every) and window.colour_run_action.isEnabled()


def test_the_menu_item_opens_the_colour_dock_and_runs_it(qapp, monkeypatch):
    window = ViewerWindow()
    ran = []
    monkeypatch.setattr(window.colour_panel, "run", lambda: ran.append(True))
    window.colour_dock.hide()
    window.colour_run_action.trigger()
    assert ran == [True] and not window.colour_dock.isHidden()


def test_a_result_of_a_hidden_tab_waits_for_that_tab(qapp, tmp_path):
    window = ViewerWindow()
    first = window._tabs[0]
    window.new_tab()
    result = rgb(tmp_path, "stack_color.fits")
    first.colour.resultReady.emit(str(result))
    assert window._path is None
    window.work_bar.set_current(0)
    assert window._path == result


def test_a_tab_with_a_running_colour_job_cannot_be_closed(qapp, monkeypatch):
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
    window._tabs[1].colour._job = Busy()
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text, *a: warned.append(text))
    window.close_tab(1)
    assert len(window._tabs) == 2 and warned
    window._tabs[1].colour._job = None
