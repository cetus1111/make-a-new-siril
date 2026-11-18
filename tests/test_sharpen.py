"""Richardson-Lucy sharpening: the engine, the task and the panel."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
from test_background_panel import FakeTask  # noqa: E402
from test_pipeline_panel import silence  # noqa: E402

import astrokit.gui.sharpen_panel as panel_module  # noqa: E402
from astrokit.gui.library_panel import LibraryPanel  # noqa: E402
from astrokit.gui.sharpen_panel import SharpenPanel, output_for  # noqa: E402
from astrokit.gui.viewer import ViewerWindow  # noqa: E402
from astrokit.io import read_fits, write_fits  # noqa: E402
from astrokit.pipeline import Cancelled, StepResult, task_sharpen  # noqa: E402
from astrokit.sharpen import SharpenSettings, richardson_lucy, sharpen_image  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


def scene(seed=0, size=(120, 160)):
    """A few sharp spots and edges on a smooth background."""
    image = np.full(size, 100.0, np.float32)
    for x, y, r, v in ((40, 40, 4, 40), (110, 60, 3, 70), (80, 90, 6, 30)):
        cv2.circle(image, (x, y), r, v, -1)
    cv2.rectangle(image, (20, 80), (60, 100), 160, -1)
    return image


def error(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


# -- the engine -----------------------------------------------------------------------------------------------------


def test_deconvolution_brings_a_blurred_picture_closer_to_the_sharp_one():
    sharp = scene()
    blurred = cv2.GaussianBlur(sharp, (0, 0), 2.0)
    result = sharpen_image(blurred, SharpenSettings(sigma=2.0, iterations=40, damping=0.0))
    assert result.corrected.shape == blurred.shape and result.corrected.dtype == np.float32
    assert error(result.corrected, sharp) < 0.8 * error(blurred, sharp)  # Richardson-Lucy converges slowly: 40 rounds undo a good part
    edge = lambda a: float(np.abs(np.diff(a[90, 10:70])).max())  # noqa: E731
    assert edge(result.corrected) > 1.5 * edge(blurred)  # the rectangle's edge is steeper again


def test_more_iterations_sharpen_more_and_a_wrong_width_does_less_good():
    sharp = scene()
    blurred = cv2.GaussianBlur(sharp, (0, 0), 2.0)
    few = sharpen_image(blurred, SharpenSettings(2.0, 5, 0.0)).corrected
    many = sharpen_image(blurred, SharpenSettings(2.0, 40, 0.0)).corrected
    assert error(many, sharp) < error(few, sharp) < error(blurred, sharp)
    too_wide = sharpen_image(blurred, SharpenSettings(5.0, 40, 0.0)).corrected
    assert error(many, sharp) < error(too_wide, sharp)


def test_damping_keeps_the_noise_from_becoming_texture():
    rng = np.random.default_rng(1)
    blurred = cv2.GaussianBlur(scene(), (0, 0), 2.0)
    noisy = blurred + rng.normal(0, 1.5, blurred.shape).astype(np.float32)
    free = sharpen_image(noisy, SharpenSettings(2.0, 40, 0.0)).corrected
    damped = sharpen_image(noisy, SharpenSettings(2.0, 40, 3.0)).corrected
    flat = (slice(5, 30), slice(100, 150))  # an empty part of the picture
    assert damped[flat].std() < 0.8 * free[flat].std()
    assert error(damped, scene()) < error(noisy, scene())  # still better than the blurred, noisy picture


def test_strength_mixes_the_result_with_the_original():
    blurred = cv2.GaussianBlur(scene(), (0, 0), 2.0)
    full = sharpen_image(blurred, SharpenSettings(2.0, 20, 0.0, 1.0)).corrected
    half = sharpen_image(blurred, SharpenSettings(2.0, 20, 0.0, 0.5)).corrected
    none = sharpen_image(blurred, SharpenSettings(2.0, 20, 0.0, 0.0)).corrected
    assert np.allclose(half, (full + blurred) / 2, atol=1e-3) and np.allclose(none, blurred, atol=1e-4)


def test_colour_planes_and_missing_data_are_handled():
    blurred = cv2.GaussianBlur(scene(), (0, 0), 2.0)
    cube = np.stack([blurred, blurred * 0.5, blurred * 2])
    cube[:, :5, :] = np.nan  # no data at the top
    result = sharpen_image(cube, SharpenSettings(2.0, 10, 1.0))
    assert result.corrected.shape == cube.shape and len(result.noise) == 3
    assert np.isnan(result.corrected[:, :5]).all() and np.isfinite(result.corrected[:, 5:]).all()
    assert result.corrected[2, 60, 80] > result.corrected[1, 60, 80]  # the planes stay what they were
    flat = sharpen_image(np.full((40, 50), 7.0, np.float32), SharpenSettings()).corrected
    assert np.allclose(flat, 7.0, atol=1e-3)  # nothing to sharpen
    nothing = sharpen_image(np.full((10, 10), np.nan, np.float32), SharpenSettings()).corrected
    assert np.isnan(nothing).all()


def test_the_mean_brightness_is_kept():
    blurred = cv2.GaussianBlur(scene(), (0, 0), 2.0)
    result = sharpen_image(blurred, SharpenSettings(2.0, 40, 1.0)).corrected
    assert abs(float(result.mean()) - float(blurred.mean())) < 0.01 * float(blurred.mean())


def test_wrong_settings_and_cancelling():
    with pytest.raises(ValueError):
        sharpen_image(scene(), SharpenSettings(sigma=0))
    with pytest.raises(ValueError):
        sharpen_image(scene(), SharpenSettings(iterations=0))

    class Stop(Exception):
        pass

    def stop(plane, done, total):
        if done >= 3:
            raise Stop

    with pytest.raises(Stop):
        sharpen_image(scene(), SharpenSettings(iterations=10), progress=stop)
    assert richardson_lucy(scene(), 1.5, 3).shape == scene().shape


# -- the task --------------------------------------------------------------------------------------------------


def test_the_task_saves_a_sharpened_copy_and_describes_it(tmp_path):
    source = tmp_path / "stack.fits"
    write_fits(source, cv2.GaussianBlur(scene(), (0, 0), 2.0), {"BZERO": 0.0})
    events = []
    output = tmp_path / "out" / "stack_sharp.fits"
    result = task_sharpen(source, SharpenSettings(2.0, 15), output, progress=lambda *a: events.append(a))
    assert result.kind == "sharpen" and result.outputs == [output] and result.open_path == output
    saved = read_fits(output)
    assert saved.data.shape == (120, 160) and "ASKSHARP" in saved.header and "Richardson-Lucy" in " ".join(map(str, saved.header["HISTORY"]))
    assert "선명화" in result.lines[0] and "2픽셀" in result.lines[0] and {e[0] for e in events} == {"sharpen", "save"}
    assert events[-2][1] == events[-2][2] or any(e[1] == e[2] for e in events if e[0] == "sharpen")
    with pytest.raises(ValueError, match="같은 파일"):
        task_sharpen(source, SharpenSettings(), source)
    with pytest.raises(Cancelled):
        task_sharpen(source, SharpenSettings(), tmp_path / "x.fits", should_cancel=lambda: True)
    assert not (tmp_path / "x.fits").exists()


# -- the panel -------------------------------------------------------------------------------------------------


@pytest.fixture
def fake_tasks(monkeypatch):
    FakeTask.instances = []
    monkeypatch.setattr(panel_module, "TaskJob", FakeTask)
    return FakeTask


def image(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    write_fits(folder / name, np.zeros((12, 16), np.float32))
    return folder / name


def make_panel(tmp_path):
    return SharpenPanel(LibraryPanel(store=tmp_path / "library.json"))


def test_the_result_is_named_after_its_source():
    from pathlib import Path

    assert output_for(Path("C:/o/stack_dn.fits")) == Path("C:/o/stack_dn_sharp.fits")


def test_a_run_sends_the_settings_and_the_result_goes_into_the_library(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel = make_panel(tmp_path)
    assert "고르세요" in panel.target_label.text() and not panel.run_button.isEnabled()
    source = image(tmp_path / "out", "stack.fits")
    panel.library.add_image(source)
    assert panel.run_button.isEnabled() and panel.target_label.text() == "대상: stack.fits"
    panel.sigma_spin.setValue(3.5)
    panel.iterations_spin.setValue(50)
    panel.damping_spin.setValue(0.5)
    panel.strength_slider.setValue(80)
    assert panel.strength_label.text() == "80%"
    opened, states = [], []
    panel.resultReady.connect(opened.append)
    panel.runningChanged.connect(states.append)
    panel.run()
    job = fake_tasks.instances[0]
    output = tmp_path / "out" / "stack_sharp.fits"
    assert job.task == "sharpen" and job.args == (source, SharpenSettings(3.5, 50, 0.5, 0.8), output) and job.started
    assert panel.running and states == [True]
    job.script = [("progress", "sharpen", 5, 10, "선명화")]
    panel._poll()
    assert "선명화" in panel.status.text() and panel.progress.value() == round(1000 * 45 / 100)
    image(tmp_path / "out", "stack_sharp.fits")
    job.script = [("done", StepResult("sharpen", [output], output, ["✔ 선명화"]))]
    panel._poll()
    assert not panel.running and states == [True, False] and opened == [str(output)]
    assert panel.library.images() == [source, output] and panel.library.selected_path() == output


def test_several_images_are_sharpened_one_after_another_and_overwriting_is_asked(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel = make_panel(tmp_path)
    paths = [image(tmp_path / "out", n) for n in ("a.fits", "b.fits")]
    for p in paths:
        panel.library.add_image(p)
    panel.library.list.selectAll()
    assert "이미지 2개" in panel.target_label.text()
    image(tmp_path / "out", "a_sharp.fits")
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)
    panel.run()
    assert not fake_tasks.instances
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    panel.run()
    first = fake_tasks.instances[0]
    first.script = [("done", StepResult("sharpen", [tmp_path / "out" / "a_sharp.fits"], tmp_path / "out" / "a_sharp.fits", ["✔"]))]
    panel._poll()
    assert fake_tasks.instances[1].args[0] == paths[1] and "[2/2]" in panel.status.text()


# -- the window -----------------------------------------------------------------------------------------------


def test_sharpening_comes_after_the_noise_reduction_and_before_the_colour_balance(qapp):
    window = ViewerWindow()
    titles = [a.text() for a in window.menuBar().actions()]
    assert titles[-4:] == ["배경 추출", "노이즈 제거", "선명화", "컬러 보정"]
    assert window.sharpen_dock.widget().widget() is window.sharpen_stack and window.sharpen_stack.currentWidget() is window.sharpen_panel
    menu = window.menuBar().actions()[titles.index("선명화")].menu()
    assert [a.text() for a in menu.actions() if not a.isSeparator()] == ["선택한 이미지 선명화", "작업 취소"]
    window.new_tab()
    a, b = window._tabs
    assert a.sharpen is not b.sharpen and a.sharpen.library is a.library and window.sharpen_stack.count() == 2
    a.sharpen.sigma_spin.setValue(4.0)
    assert b.sharpen.sigma_spin.value() == 2.5


def test_one_job_at_a_time_includes_the_sharpening_panel(qapp):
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
    b.sharpen._job = Busy()
    b.sharpen.runningChanged.emit(True)
    every = [a.panel, a.background, a.denoise, a.colour, a.solar, a.sharpen, b.colour, b.solar]
    assert all(panel._blocked for panel in every)
    assert not window.sharpen_run_action.isEnabled() and not window.solar_run_action.isEnabled() and window.sharpen_cancel_action.isEnabled()
    cancelled = []
    b.sharpen.cancel = lambda: cancelled.append(True)
    window.sharpen_cancel_action.trigger()
    assert cancelled == [True]
    b.sharpen._job = None
    b.sharpen.runningChanged.emit(False)
    assert not any(panel._blocked for panel in every) and window.sharpen_run_action.isEnabled()


def test_the_menu_item_opens_the_dock_and_runs_it(qapp, monkeypatch):
    window = ViewerWindow()
    ran = []
    monkeypatch.setattr(window.sharpen_panel, "run", lambda: ran.append(True))
    window.sharpen_dock.hide()
    window.sharpen_run_action.trigger()
    assert ran == [True] and not window.sharpen_dock.isHidden()
