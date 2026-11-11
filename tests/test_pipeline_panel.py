import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QDropEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
from synthetic import make_dataset  # noqa: E402

import astrokit.gui.pipeline_panel as panel_module  # noqa: E402
from astrokit.gui.pipeline_panel import FileList, PipelinePanel, classify, expand  # noqa: E402
from astrokit.gui.viewer import ViewerWindow  # noqa: E402
from astrokit.io import write_fits  # noqa: E402
from astrokit.pipeline import PipelineResult  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


def touch(folder, *names):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in names:
        path = folder / name
        path.write_bytes(b"x")
        paths.append(path)
    return paths


def test_classify_uses_the_file_name_and_skips_masters_and_stacks():
    kinds = {
        "Light_M 31_180s_0001.fit": "light", "Dark_180s_0003.fit": "dark", "flat_2s.FITS": "flat",
        "Bias_1ms_0001.fit": "bias", "Offset_0002.fit": "bias", "DARKFLAT_1.fit": "dark",
        "Bias_stacked.fit": None, "pp_Dark_stacked.fit": None, "r_pp_Light_stacked.fit": None,
        "master_flat.fits": None, "notes.fit": None,
    }
    assert {name: classify(Path(name)) for name in kinds} == kinds


def test_expand_takes_fits_files_and_the_fits_files_inside_folders_sorted(tmp_path):
    touch(tmp_path / "frames", "b.fit", "A.fits", "c.txt", "d.fz")
    touch(tmp_path / "frames" / "sub", "deep.fits")
    single = touch(tmp_path, "z.fts")[0]
    names = [p.name for p in expand([tmp_path / "frames", single, tmp_path / "other.png"])]
    assert names == ["A.fits", "b.fit", "d.fz", "z.fts"]


def test_file_list_adds_without_duplicates_removes_and_clears(qapp, tmp_path):
    files = touch(tmp_path, "Light_1.fits", "Light_2.fits", "Light_3.fits")
    listing = FileList("light")
    changes = []
    listing.changed.connect(lambda: changes.append(1))
    assert listing.add_paths(files[:2]) == 2 and listing.add_paths(files[1:]) == 1
    assert listing.add_paths(files) == 0 and len(changes) == 2
    assert [p.name for p in listing.paths()] == ["Light_1.fits", "Light_2.fits", "Light_3.fits"]
    assert listing.title() == "라이트 (3)"
    listing.list.item(1).setSelected(True)
    listing.remove_selected()
    assert [p.name for p in listing.paths()] == ["Light_1.fits", "Light_3.fits"] and listing.title() == "라이트 (2)"
    listing.clear_all()
    assert listing.paths() == [] and listing.title() == "라이트 (0)"
    assert listing.add_paths([tmp_path / "ignored.png"]) == 0


def test_dropping_files_and_folders_on_a_list_adds_them(qapp, tmp_path):
    touch(tmp_path / "darks", "Dark_1.fits", "Dark_2.fits")
    listing = FileList("dark")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(tmp_path / "darks"))])
    listing.list.dropEvent(QDropEvent(QPointF(5, 5), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
                                      Qt.KeyboardModifier.NoModifier))
    assert [p.name for p in listing.paths()] == ["Dark_1.fits", "Dark_2.fits"]


def test_auto_classification_fills_the_four_lists(qapp, tmp_path):
    files = touch(tmp_path, "Light_1.fit", "Light_2.fit", "Dark_1.fit", "Flat_1.fit", "Flat_2.fit", "Bias_1.fit",
                  "Bias_stacked.fit", "pp_Dark_stacked.fit", "readme.fit")
    panel = PipelinePanel()
    counts = panel.classify_paths(files)
    assert counts == {"light": 2, "dark": 1, "flat": 2, "bias": 1}
    inputs = panel.inputs()
    assert [len(inputs.lights), len(inputs.darks), len(inputs.flats), len(inputs.biases)] == [2, 1, 2, 1]


def test_settings_reflect_the_widgets(qapp):
    panel = PipelinePanel()
    defaults = panel.settings()
    assert (defaults.method, defaults.sigma_low, defaults.sigma_high, defaults.auto_winsorize) == ("sigma", 3.0, 3.0, True)
    assert (defaults.model, defaults.interpolation, defaults.normalize) == ("similarity", "lanczos", True)
    assert defaults.reference is None and defaults.save_masters
    panel.method_box.setCurrentIndex(panel.method_box.findData("winsorized"))
    panel.low_spin.setValue(2.5)
    panel.high_spin.setValue(4.0)
    panel.auto_box.setChecked(False)
    panel.model_box.setCurrentIndex(panel.model_box.findData("affine"))
    panel.interp_box.setCurrentIndex(panel.interp_box.findData("cubic"))
    panel.normalize_box.setChecked(False)
    panel.masters_box.setChecked(False)
    panel.reference_spin.setValue(5)
    changed = panel.settings()
    assert (changed.method, changed.sigma_low, changed.sigma_high, changed.auto_winsorize) == ("winsorized", 2.5, 4.0, False)
    assert (changed.model, changed.interpolation, changed.normalize) == ("affine", "cubic", False)
    assert changed.reference == 4 and not changed.save_masters
    assert panel.reference_spin.specialValueText() == "자동 (가운데)"


def test_output_folder_follows_the_lights_until_the_user_chooses_one(qapp, tmp_path):
    panel = PipelinePanel()
    first = touch(tmp_path / "night1", "Light_1.fits")
    panel.add_files("light", first)
    assert Path(panel.folder_edit.text()) == tmp_path / "night1" / "astrokit_output"
    panel.lists["light"].clear_all()
    panel.add_files("light", touch(tmp_path / "night2", "Light_1.fits"))
    assert Path(panel.folder_edit.text()) == tmp_path / "night2" / "astrokit_output"
    panel.folder_edit.setText(str(tmp_path / "mine"))
    panel.add_files("light", touch(tmp_path / "night3", "Light_1.fits"))
    assert Path(panel.folder_edit.text()) == tmp_path / "mine"
    panel.name_edit.setText("m31")
    assert panel.output_path() == tmp_path / "mine" / "m31.fits"
    panel.name_edit.setText("")
    assert panel.output_path().name == "stack.fits"


class FakeJob:
    instances: list = []

    def __init__(self, inputs, settings, output):
        self.inputs, self.settings, self.output = inputs, settings, output
        self.script: list = []
        self.started = self.cancelled = self.terminated = False
        FakeJob.instances.append(self)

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
def fake_jobs(monkeypatch):
    FakeJob.instances = []
    monkeypatch.setattr(panel_module, "PipelineJob", FakeJob)
    return FakeJob


def ready_panel(tmp_path, kinds=("light", "dark", "flat")):
    panel = PipelinePanel()
    for kind in kinds:
        panel.add_files(kind, touch(tmp_path / "raw", f"{kind.capitalize()}_1.fits", f"{kind.capitalize()}_2.fits"))
    panel.folder_edit.setText(str(tmp_path / "out"))
    return panel


def silence(monkeypatch):
    calls = {"warning": [], "critical": [], "question": []}
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text, *a: calls["warning"].append(text))
    monkeypatch.setattr(QMessageBox, "critical", lambda parent, title, text, *a: calls["critical"].append(text))
    monkeypatch.setattr(QMessageBox, "question",
                        lambda parent, title, text, *a: (calls["question"].append(text), QMessageBox.StandardButton.Yes)[1])
    return calls


def test_start_needs_lights_and_an_output_folder(qapp, tmp_path, monkeypatch, fake_jobs):
    calls = silence(monkeypatch)
    panel = PipelinePanel()
    panel.start()
    assert calls["warning"] == ["라이트 프레임을 추가하세요."] and not fake_jobs.instances
    panel.lists["light"].add_paths(touch(tmp_path / "raw", "Light_1.fits"))
    panel.folder_edit.setText("")
    panel.start()
    assert calls["warning"][-1] == "저장할 폴더를 정하세요." and not fake_jobs.instances and not panel.running


def test_color_frames_are_processed_as_color_unless_that_is_turned_off(qapp, tmp_path, monkeypatch, fake_jobs):
    calls = silence(monkeypatch)
    panel = ready_panel(tmp_path, ("light",))
    bayer = tmp_path / "raw" / "Light_bayer.fits"
    write_fits(bayer, np.zeros((8, 8), np.uint16), {"BAYERPAT": "RGGB"})
    panel.lists["light"].clear_all()
    panel.add_files("light", [bayer])
    assert panel.settings().bayer == "auto"
    monkeypatch.setattr(QMessageBox, "question", lambda parent, title, text, *a: (calls["question"].append(text), QMessageBox.StandardButton.Yes)[1])
    panel.start()  # default: debayered, no question
    assert not calls["question"] and len(fake_jobs.instances) == 1 and panel.running
    panel.shutdown()

    other = ready_panel(tmp_path / "off", ("light",))
    other.lists["light"].clear_all()
    other.add_files("light", [bayer])
    other.bayer_box.setCurrentIndex(other.bayer_box.findData("off"))
    assert other.settings().bayer == "off"
    answers = iter([QMessageBox.StandardButton.No])
    monkeypatch.setattr(QMessageBox, "question", lambda parent, title, text, *a: (calls["question"].append(text), next(answers))[1])
    other.start()  # colour processing is off: warn that the mosaic would be stacked as mono
    assert "BAYERPAT=RGGB" in calls["question"][0] and len(fake_jobs.instances) == 1
    other.bayer_box.setCurrentIndex(other.bayer_box.findData("GBRG"))
    assert other.settings().bayer == "GBRG"
    monkeypatch.setattr(QMessageBox, "question", lambda parent, title, text, *a: (calls["question"].append(text), QMessageBox.StandardButton.Yes)[1])
    other.start()
    assert len(fake_jobs.instances) == 2
    other.shutdown()


def test_start_asks_before_overwriting(qapp, tmp_path, monkeypatch, fake_jobs):
    silence(monkeypatch)

    existing = tmp_path / "out" / "stack.fits"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_bytes(b"old")
    other = ready_panel(tmp_path / "second", ("light",))
    other.folder_edit.setText(str(existing.parent))
    monkeypatch.setattr(QMessageBox, "question", lambda parent, title, text, *a: QMessageBox.StandardButton.No)
    other.start()
    assert len(fake_jobs.instances) == 0
    monkeypatch.setattr(QMessageBox, "question", lambda parent, title, text, *a: QMessageBox.StandardButton.Yes)
    other.start()
    assert len(fake_jobs.instances) == 1
    other.shutdown()


def make_result(output, **kwargs):
    base = dict(output=output, masters={}, frames_used=7, frames_total=8, failed=[("Light_3.fits", "no matching star pattern")],
                rejected={"flat": ["Flat_2.fits"]}, method="winsorized", reference=3,
                seconds={"dark": 1.0, "analyze": 2.0, "stack": 3.0, "save": 0.5, "total": 6.5}, shape=(500, 800))
    base.update(kwargs)
    return PipelineResult(**base)


def test_progress_bar_status_log_and_buttons_follow_the_job(qapp, tmp_path, monkeypatch, fake_jobs):
    silence(monkeypatch)
    panel = ready_panel(tmp_path)
    results = []
    states = []
    panel.resultReady.connect(results.append)
    panel.runningChanged.connect(states.append)
    panel.start()
    job = fake_jobs.instances[0]
    assert job.started and panel.running and states == [True]
    assert not panel.start_button.isEnabled() and panel.cancel_button.isEnabled()
    assert not panel.lists["light"].isEnabled() and not panel.classify_button.isEnabled()
    assert "라이트 2장, 다크 2, 플랫 2, 바이어스 0" in panel.log.toPlainText()

    job.script = [("progress", "dark", 1, 2, "마스터 다크 합성 중")]
    panel._poll()
    assert panel.progress.value() == pytest.approx(1000 * 5 / 95, abs=1)  # dark is 10 of 95 weight points, half done
    assert "마스터 다크" in panel.status.text() and "1/2" in panel.status.text()
    values = [panel.progress.value()]
    labels = {"dark": "마스터 다크 합성 중", "flat": "마스터 플랫 합성 중", "analyze": "별 검출 중", "stack": "합성 중"}
    for stage, done, total in (("dark", 2, 2), ("flat", 1, 2), ("analyze", 5, 10), ("stack", 100, 500)):
        job.script = [("progress", stage, done, total, labels[stage])]
        panel._poll()
        values.append(panel.progress.value())
    assert values == sorted(values)
    assert values[3] == pytest.approx(1000 * (20 + 17.5) / 95, abs=1)
    log = panel.log.toPlainText()
    positions = [log.index(f"▶ {text}") for text in labels.values()]
    assert log.count("▶") == 4 and positions == sorted(positions)

    output = tmp_path / "out" / "stack.fits"
    job.script = [("done", make_result(output))]
    panel._poll()
    assert panel.progress.value() == 1000 and not panel.running and panel.start_button.isEnabled()
    assert panel.lists["light"].isEnabled() and not panel.cancel_button.isEnabled() and states == [True, False]
    assert results == [str(output)] and panel.status.text().startswith("완료")
    log = panel.log.toPlainText()
    assert "✔ 완료: 7/8장 합성 (윈저라이즈드 시그마, 기준 프레임 #4)" in log and "크기 800×500" in log
    assert "제외: Light_3.fits — no matching star pattern" in log and "마스터 플랫에서 밝기 이상으로 제외: Flat_2.fits" in log
    assert str(output) in log


def test_cancel_and_error_paths(qapp, tmp_path, monkeypatch, fake_jobs):
    calls = silence(monkeypatch)
    panel = ready_panel(tmp_path)
    panel.start()
    job = fake_jobs.instances[0]
    panel.cancel()
    assert job.cancelled and not panel.cancel_button.isEnabled() and panel.running and "취소하는 중" in panel.status.text()
    job.script = [("cancelled",)]
    panel._poll()
    assert not panel.running and panel.status.text() == "취소됨" and "취소되었습니다" in panel.log.toPlainText()

    panel.start()
    job = fake_jobs.instances[1]
    job.script = [("error", "ValueError: bad frame", "Traceback (most recent call last): ...")]
    panel._poll()
    assert not panel.running and panel.status.text() == "오류" and calls["critical"] == ["ValueError: bad frame"]
    assert "오류: ValueError: bad frame" in panel.log.toPlainText() and "Traceback" in panel.log.toPlainText()
    assert panel.start_button.isEnabled()


def test_a_second_start_is_ignored_and_shutdown_kills_the_job(qapp, tmp_path, monkeypatch, fake_jobs):
    silence(monkeypatch)
    panel = ready_panel(tmp_path)
    panel.start()
    panel.start()
    assert len(fake_jobs.instances) == 1
    panel.shutdown()
    assert fake_jobs.instances[0].terminated and not panel.running


def test_closing_the_window_while_running_asks_first(qapp, tmp_path, monkeypatch, fake_jobs):
    calls = silence(monkeypatch)
    window = ViewerWindow()
    panel = window.pipeline_panel
    for kind in ("light",):
        panel.add_files(kind, touch(tmp_path / "raw", "Light_1.fits"))
    panel.folder_edit.setText(str(tmp_path / "out"))
    panel.start()
    monkeypatch.setattr(QMessageBox, "question", lambda parent, title, text, *a: QMessageBox.StandardButton.No)
    assert not window.close() and panel.running
    monkeypatch.setattr(QMessageBox, "question", lambda parent, title, text, *a: QMessageBox.StandardButton.Yes)
    assert window.close() and fake_jobs.instances[0].terminated


def test_files_and_settings_are_on_separate_tabs_without_horizontal_scrolling(qapp):
    from PySide6.QtWidgets import QScrollArea

    panel = PipelinePanel()
    assert [panel.tabs.tabText(i) for i in range(panel.tabs.count())] == ["파일", "설정 · 출력"]
    files, settings = (panel.tabs.widget(i) for i in range(2))
    assert files.isAncestorOf(panel.lists["light"]) and settings.isAncestorOf(panel.method_box)
    assert settings.isAncestorOf(panel.folder_edit) and not files.isAncestorOf(panel.method_box)
    for page in (files, settings):
        assert isinstance(page, QScrollArea) and page.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff


def test_the_panel_lives_in_a_left_dock_and_results_open_in_the_viewer(qapp, tmp_path):
    window = ViewerWindow()
    assert window.pipeline_dock.windowTitle() == "보정·정렬·합성"
    assert window.dockWidgetArea(window.pipeline_dock) == Qt.DockWidgetArea.LeftDockWidgetArea
    path = tmp_path / "result.fits"
    write_fits(path, np.random.default_rng(0).normal(1000, 30, (40, 60)).astype(np.float32))
    window.pipeline_panel.resultReady.emit(str(path))
    assert window._path == path and window.canvas.image_size == (60, 40)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("panel_raw"), n_lights=8)


def test_end_to_end_through_the_panel_with_a_real_worker_process(qapp, dataset, tmp_path):
    window = ViewerWindow()
    panel = window.pipeline_panel
    folder = dataset["lights"][0].parent
    counts = panel.classify_paths(expand([folder]))
    assert counts == {"light": 8, "dark": 4, "flat": 4, "bias": 4}
    panel.folder_edit.setText(str(tmp_path / "out"))
    panel.reference_spin.setValue(4)
    panel.start()
    assert panel.running
    for _ in range(900):
        if not panel.running:
            break
        QTest.qWait(200)
    assert not panel.running, panel.log.toPlainText()
    output = tmp_path / "out" / "stack.fits"
    assert output.exists() and window._path == output and window.canvas.image_size == (800, 500)
    log = panel.log.toPlainText()
    assert "✔ 완료: 8/8장 합성" in log and "기준 프레임 #4" in log and panel.progress.value() == 1000
    assert (tmp_path / "out" / "master_flat.fits").exists()
    assert panel.lists["light"].isEnabled() and panel.start_button.isEnabled()
