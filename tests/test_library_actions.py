"""The library as a place to work from: several images at once, drag to a new tab, a right-click menu, save from the list,
and batch runs of the background, noise and colour steps."""

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from astropy.io import fits  # noqa: E402
from PIL import Image  # noqa: E402
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDropEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox  # noqa: E402
from test_background_panel import FakeTask  # noqa: E402
from test_pipeline_panel import silence  # noqa: E402

import astrokit.gui.background_panel as bg_module  # noqa: E402
import astrokit.gui.denoise_panel as dn_module  # noqa: E402
import astrokit.gui.library_panel as library_module  # noqa: E402
from astrokit import ai_background, ai_denoise  # noqa: E402
from astrokit.export import ExportSettings  # noqa: E402
from astrokit.gui.background_panel import BackgroundPanel  # noqa: E402
from astrokit.gui.denoise_panel import DenoisePanel  # noqa: E402
from astrokit.gui.dragdrop import IMAGES_MIME, pack_paths, unpack_paths  # noqa: E402
from astrokit.gui.library_panel import LibraryPanel  # noqa: E402
from astrokit.gui.viewer import ViewerWindow  # noqa: E402
from astrokit.io import write_fits  # noqa: E402
from astrokit.pipeline import StepResult  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


def image(folder, name, value=1000.0, shape=(40, 60)):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(abs(hash(name)) % 1000)
    write_fits(folder / name, (value + rng.normal(0, 20, shape)).astype(np.float32), {"EXPTIME": 60.0})
    return folder / name


def library_with(tmp_path, *names):
    library = LibraryPanel(store=tmp_path / "lib.json")
    paths = [image(tmp_path / "images", n) for n in names]
    for p in paths:
        library.add_image(p)
    return library, paths


def select(library, *rows):
    library.list.clearSelection()
    for row in rows:
        library.list.item(row).setSelected(True)
    library.list.setCurrentRow(rows[-1], __import__("PySide6.QtCore", fromlist=["QItemSelectionModel"]).QItemSelectionModel.SelectionFlag.NoUpdate)


# -- several images selected ------------------------------------------------------------------------------------


def test_several_images_can_be_selected_and_come_back_in_list_order(qapp, tmp_path):
    library, paths = library_with(tmp_path, "a.fits", "b.fits", "c.fits", "d.fits")
    assert library.list.selectionMode().name == "ExtendedSelection"
    select(library, 3, 0, 2)  # clicked in this order ...
    assert library.selected_paths() == [paths[0], paths[2], paths[3]]  # ... listed in the library's order
    assert library.selected_path() in paths  # a single "current" image is still defined


def test_shift_and_ctrl_click_select_ranges_and_single_images(qapp, tmp_path):
    library, paths = library_with(tmp_path, "a.fits", "b.fits", "c.fits", "d.fits", "e.fits")
    library.resize(300, 400)
    library.show()
    view = library.list.viewport()

    def rect(row):
        return library.list.visualItemRect(library.list.item(row)).center()

    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=rect(1))
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier, pos=rect(3))
    assert library.selected_paths() == paths[1:4]  # Shift: a range
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier, pos=rect(0))
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier, pos=rect(2))  # Ctrl on a selected one: off
    assert library.selected_paths() == [paths[0], paths[1], paths[3]]
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=rect(4))
    assert library.selected_paths() == [paths[4]]
    library.close()


def test_removing_several_images_and_the_delete_key(qapp, tmp_path):
    library, paths = library_with(tmp_path, "a.fits", "b.fits", "c.fits", "d.fits")
    select(library, 1, 2)
    library.remove_selected()
    assert library.images() == [paths[0], paths[3]] and library.selected_paths() == [paths[3]]  # the neighbour is selected
    library.resize(300, 300)
    library.show()
    library.list.setFocus()
    QTest.keyClick(library.list, Qt.Key.Key_Delete)
    assert library.images() == [paths[0]]
    library.close()


# -- what a drag carries ----------------------------------------------------------------------------------------


def test_dragging_images_out_carries_their_files_in_two_forms(qapp, tmp_path):
    library, paths = library_with(tmp_path, "한글 은하.fits", "b.fits")
    select(library, 0, 1)
    mime = library.list.mimeData(library.list.selectedItems())
    assert mime.hasFormat(IMAGES_MIME) and mime.hasUrls()
    assert unpack_paths(mime) == [str(p) for p in paths]
    assert [u.toLocalFile() for u in mime.urls()] == [str(p).replace("\\", "/") for p in paths] or len(mime.urls()) == 2
    assert library.list.dragEnabled() and library.list.dragDropMode().name == "DragOnly"
    other = QMimeData()
    other.setText("x")
    assert unpack_paths(other) == [] and unpack_paths(None) == []
    broken = QMimeData()
    broken.setData(IMAGES_MIME, b"\xff not json")
    assert unpack_paths(broken) == []
    assert unpack_paths(pack_paths([])) == []


# -- the tab bar takes drops ------------------------------------------------------------------------------------


def send_drop(widget, mime, position=None):
    position = position or QPoint(10, 5)
    actions = Qt.DropAction.CopyAction
    enter = QDragEnterEvent(position, actions, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, enter)
    drop = QDropEvent(QPointF(position), actions, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, drop)
    return enter, drop


def test_the_tab_bar_accepts_a_library_drag_and_reports_the_paths(qapp, tmp_path):
    window = ViewerWindow()
    window.resize(900, 600)
    window.show()
    got = []
    window.work_bar.pathsDropped.connect(got.append)
    mime = pack_paths(["C:/a/한글.fits", "C:/a/b.fits"])
    enter, drop = send_drop(window.work_bar.bar, mime)
    assert enter.isAccepted() and drop.isAccepted() and got == [["C:/a/한글.fits", "C:/a/b.fits"]]
    got.clear()
    enter, drop = send_drop(window.work_bar, mime)  # the empty space beside the tabs
    assert got and window.work_bar.styleSheet() == ""  # the tint is gone after the drop
    plain = QMimeData()
    plain.setText("not ours")
    enter, drop = send_drop(window.work_bar.bar, plain)
    assert not enter.isAccepted() and len(got) == 1
    window.close()


def test_the_bar_is_tinted_while_a_library_drag_is_over_it(qapp):
    window = ViewerWindow()
    window.show()
    bar = window.work_bar
    mime = pack_paths(["x.fits"])  # the event does not own it: it must stay alive while the event is used
    enter = QDragEnterEvent(QPoint(5, 5), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(bar.bar, enter)
    assert "rgba" in bar.styleSheet()
    QApplication.sendEvent(bar.bar, QDragLeaveEvent())
    assert bar.styleSheet() == ""
    window.close()


# -- opening in new tabs -------------------------------------------------------------------------------------------


def test_each_image_opens_in_a_tab_of_its_own(qapp, tmp_path):
    window = ViewerWindow()
    paths = [image(tmp_path / f"out{i}", n, shape=(30 + i, 40)) for i, n in enumerate(("m51_dn.fits", "한글 은하.fits", "m51_dn.fits"))]  # two files named alike
    tabs = window.open_in_new_tabs([str(p) for p in paths])
    assert len(tabs) == 3 and len(window._tabs) == 4  # the blank first tab stays
    assert window.tab_names() == ["새탭1", "m51_dn", "한글 은하", "m51_dn (2)"]  # named after the file; names stay unique
    assert [t.library.images() for t in tabs] == [[p] for p in paths]  # each tab can work on its image
    assert window.work_bar.current() == 3 and window._path == paths[2]  # the last one is showing
    window.work_bar.set_current(1)
    assert window._path == paths[0] and window._image.shape == (30, 40)
    window.work_bar.set_current(2)
    assert window._path == paths[1] and window._image.shape == (31, 40)
    assert window._tabs[0].image is None  # the first tab was not touched


def test_missing_files_are_skipped_and_named(qapp, tmp_path):
    window = ViewerWindow()
    good = image(tmp_path, "good.fits")
    tabs = window.open_in_new_tabs([str(good), str(tmp_path / "gone.fits")])
    assert len(tabs) == 1 and "gone.fits" in window._info.text()
    assert window.open_in_new_tabs([]) == []


def test_dropping_on_the_tab_bar_opens_new_tabs_through_the_window(qapp, tmp_path):
    window = ViewerWindow()
    window.resize(900, 600)
    window.show()
    a, b = image(tmp_path, "a.fits"), image(tmp_path, "b.fits")
    mime = pack_paths([a, b])
    send_drop(window.work_bar.bar, mime)
    assert window.tab_names() == ["새탭1", "a", "b"] and window._path == b
    window.close()


def test_the_menu_of_a_library_image_opens_it_in_new_tabs_and_saves_it(qapp, tmp_path, monkeypatch):
    window = ViewerWindow()
    library = window.library_panel
    paths = [image(tmp_path / "images", n) for n in ("x.fits", "y.fits", "z.fits")]
    for p in paths:
        library.add_image(p)
    library.resize(300, 300)
    library.show()
    saved = []
    monkeypatch.setattr(window, "export_library_images", lambda p: saved.append(p))
    library.exportRequested.disconnect()
    library.exportRequested.connect(window.export_library_images)

    def choose(text):
        def fake_exec(menu, position):
            return next(a for a in menu.actions() if a.text().startswith(text))
        monkeypatch.setattr(library_module, "_exec_menu", fake_exec)

    def right_click(row):
        library._context_menu(library.list.visualItemRect(library.list.item(row)).center())

    select(library, 0, 2)
    choose("새 탭에서 열기")
    right_click(0)
    assert window.tab_names()[1:] == ["x", "z"] and window._path == paths[2]  # two selected: two tabs
    select(library, 1)
    choose("다른 형식으로 저장")
    right_click(1)
    assert saved == [[str(paths[1])]]
    select(library, 0, 1)
    choose("다른 형식으로 저장")
    right_click(1)
    assert saved[-1] == [str(paths[0]), str(paths[1])]
    # a right click on an image outside the selection works on that image alone
    select(library, 0, 1)
    choose("새 탭에서 열기")
    right_click(2)
    assert library.selected_paths() == [paths[2]] and window.tab_names()[-1] == "z (2)"
    choose("목록에서 제거")
    right_click(2)
    assert paths[2] not in library.images()
    choose("열기")
    opened = []
    library.openRequested.connect(opened.append)
    right_click(0)
    assert opened == [str(paths[0])]
    window.close()


def test_the_menu_wording_and_state(qapp, tmp_path, monkeypatch):
    library, paths = library_with(tmp_path, "a.fits", "b.fits", "c.fits")
    library.resize(300, 300)
    library.show()
    seen = {}

    def capture(menu, position):
        seen["texts"] = [a.text() for a in menu.actions() if not a.isSeparator()]
        seen["enabled"] = {a.text(): a.isEnabled() for a in menu.actions() if not a.isSeparator()}
        return None

    monkeypatch.setattr(library_module, "_exec_menu", capture)
    select(library, 1)
    library._context_menu(library.list.visualItemRect(library.list.item(1)).center())
    assert seen["texts"] == ["열기 (지금 탭)", "새 탭에서 열기", "다른 형식으로 저장…", "파일이 있는 폴더 열기", "목록에서 제거"]
    select(library, 0, 1, 2)
    library._context_menu(library.list.visualItemRect(library.list.item(1)).center())
    assert any("3개, 각각 다른 탭" in t for t in seen["texts"]) and seen["enabled"]["파일이 있는 폴더 열기"] is False
    library.set_locked(True)  # while a job works the opening and saving are off
    library.list.setEnabled(True)
    library._context_menu(library.list.visualItemRect(library.list.item(1)).center())
    assert not any(seen["enabled"][t] for t in seen["enabled"] if t.startswith(("열기", "새 탭", "다른")))
    library._context_menu(QPoint(5, 290))  # empty space: no menu
    library.close()


# -- saving from the library -----------------------------------------------------------------------------------------


class FakeExportDialog:
    def __init__(self, answers, record):
        self.answers = answers
        self.record = record

    def __call__(self, parent, data, name, folder, flip=True, names=None):
        self.record.update(data=data, name=name, folder=folder, flip=flip, names=names)
        return self

    def exec(self):
        return self.answers.get("result", QDialog.DialogCode.Accepted)

    def settings(self):
        return self.answers["settings"]

    def path(self):
        return self.answers["path"]

    def stems(self):
        return self.answers.get("stems") or list(self.record["names"])


def patch_export(monkeypatch, answers):
    import astrokit.gui.viewer as viewer

    record = {}
    monkeypatch.setattr(viewer, "ExportDialog", FakeExportDialog(answers, record))
    return record


def test_one_library_image_is_saved_without_opening_it(qapp, tmp_path, monkeypatch):
    window = ViewerWindow()
    source = image(tmp_path, "stack_dn.fits")
    target = tmp_path / "저장" / "stack.png"
    record = patch_export(monkeypatch, {"settings": ExportSettings(format="png", depth="uint8", source="stretched"), "path": target})
    assert window.export_library_images([str(source)]) == 1
    assert record["names"] == ["stack_dn"] or record["names"] is None or len(record["names"]) == 1
    assert target.exists() and np.array(Image.open(target)).shape == (40, 60) and window._path is None
    assert str(target) in window._info.text()


def test_several_library_images_are_saved_into_one_folder(qapp, tmp_path, monkeypatch):
    window = ViewerWindow()
    sources = [image(tmp_path, n) for n in ("a.fits", "b.fits", "한글.fits")]
    folder = tmp_path / "여러 장"
    record = patch_export(monkeypatch, {"settings": ExportSettings(format="tiff", depth="uint16", source="linear"), "path": folder})
    assert window.export_library_images([str(p) for p in sources]) == 3
    assert record["names"] == ["a", "b", "한글"]
    assert sorted(p.name for p in folder.iterdir()) == ["a.tif", "b.tif", "한글.tif"]
    assert "3개를 저장했습니다" in window._info.text()


def test_the_image_on_screen_keeps_the_users_stretch_when_saved_from_the_library(qapp, tmp_path, monkeypatch):
    window = ViewerWindow()
    shown = image(tmp_path, "shown.fits", shape=(40, 60))
    other = image(tmp_path, "other.fits", shape=(40, 60))
    window.open_path(shown)
    window.mode_box.setCurrentIndex(window.mode_box.findData("linear"))
    folder = tmp_path / "both"
    patch_export(monkeypatch, {"settings": ExportSettings(format="png", depth="uint8", source="stretched"), "path": folder})
    window.export_library_images([str(shown), str(other)])
    from astrokit.gui import display

    black, white, mode, param = window._params()
    expected = display.render(window._image, black, white, mode, param, flip=window._flip)
    assert np.array_equal(np.array(Image.open(folder / "shown.png")), expected)  # the user's stretch
    auto = np.array(Image.open(folder / "other.png"))
    assert auto.shape == (40, 60) and auto.mean() > 40  # the other image got the automatic stretch (sky near 25 % brightness)


def test_row_order_of_each_file_decides_its_orientation(qapp, tmp_path, monkeypatch):
    window = ViewerWindow()
    ramp = np.tile(np.arange(40, dtype=np.float32)[:, None] * 100, (1, 60))
    bottom = tmp_path / "bottom_up.fits"
    top = tmp_path / "top_down.fits"
    write_fits(bottom, ramp)
    write_fits(top, ramp, {"ROWORDER": "TOP-DOWN"})
    folder = tmp_path / "o"
    patch_export(monkeypatch, {"settings": ExportSettings(format="png", depth="uint16", source="linear"), "path": folder})
    window.export_library_images([str(bottom), str(top)])
    import cv2

    decode = lambda n: cv2.imdecode(np.fromfile(folder / n, np.uint8), cv2.IMREAD_UNCHANGED)  # noqa: E731
    assert decode("bottom_up.png")[0, 0] == 3900 and decode("top_down.png")[0, 0] == 0  # as the viewer would show each of them


def test_one_unreadable_file_does_not_stop_the_others_and_is_reported(qapp, tmp_path, monkeypatch):
    window = ViewerWindow()
    good = image(tmp_path, "good.fits")
    bad = tmp_path / "bad.fits"
    bad.write_bytes(b"this is not a fits file at all")
    folder = tmp_path / "res"
    patch_export(monkeypatch, {"settings": ExportSettings(format="png", depth="uint8", source="linear"), "path": folder})
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text, *a: shown.append(text))
    # the first file is read for the dialog, so put the readable one first
    assert window.export_library_images([str(good), str(bad)]) == 1
    assert (folder / "good.png").exists() and shown and "bad.fits" in shown[0] and "1개 실패" in shown[0]


def test_cancelling_and_missing_files(qapp, tmp_path, monkeypatch):
    window = ViewerWindow()
    source = image(tmp_path, "a.fits")
    patch_export(monkeypatch, {"result": QDialog.DialogCode.Rejected, "settings": ExportSettings(), "path": tmp_path / "x.png"})
    assert window.export_library_images([str(source)]) == 0 and not (tmp_path / "x.png").exists()
    assert window.export_library_images([str(tmp_path / "gone.fits")]) == 0 and "찾을 수 없습니다" in window._info.text()


def test_the_dialog_saves_several_images_into_a_folder(qapp, tmp_path, monkeypatch):
    from astrokit.gui.export_dialog import ExportDialog

    data = np.zeros((10, 10), np.float32)
    d = ExportDialog(None, data, "a", str(tmp_path), names=["a", "b", "c"])
    assert "3개" in d.info.text() and d.path_edit.text() == str(tmp_path) and d.path() == tmp_path
    d.format_box.setCurrentIndex(d.format_box.findData("tiff"))
    assert d.path_edit.text() == str(tmp_path)  # a folder gets no extension
    d._accept()
    assert d.result() == QDialog.DialogCode.Accepted
    (tmp_path / "b.tif").write_bytes(b"old")
    again = ExportDialog(None, data, "a", str(tmp_path), names=["a", "b", "c"])
    again.format_box.setCurrentIndex(again.format_box.findData("tiff"))
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda parent, title, text, *a: (asked.append(text), QMessageBox.StandardButton.No)[1])
    again._accept()
    assert asked and "b.tif" in asked[0] and again.result() != QDialog.DialogCode.Accepted
    single = ExportDialog(None, data, "solo", str(tmp_path), names=["solo"])
    assert single.name_edit.text() == "solo" and single.path_edit.text() == str(tmp_path)  # one name: the ordinary dialog


def test_several_images_can_get_a_text_added_to_their_names(qapp, tmp_path, monkeypatch):
    from astrokit.gui.export_dialog import ExportDialog

    d = ExportDialog(None, np.zeros((10, 10), np.float32), "a", str(tmp_path), names=["a", "b"])
    assert d.name_edit.text() == "" and d.stems() == ["a", "b"] and d.path() == tmp_path  # nothing typed: the names stay
    d.name_edit.setText("_8bit")
    assert d.stems() == ["a_8bit", "b_8bit"] and d.path() == tmp_path
    (tmp_path / "b_8bit.png").write_bytes(b"old")  # the overwrite question uses the new names
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda parent, title, text, *a: (asked.append(text), QMessageBox.StandardButton.No)[1])
    d._accept()
    assert asked and "b_8bit.png" in asked[0] and d.result() != QDialog.DialogCode.Accepted
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text, *a: warned.append(text))
    d.name_edit.setText("a/b")
    d._accept()
    assert warned
    twin = ExportDialog(None, np.zeros((10, 10), np.float32), "a", str(tmp_path), names=["a", "a"])  # the same name twice
    twin._accept()
    assert len(warned) == 2 and twin.result() != QDialog.DialogCode.Accepted


def test_the_added_text_names_the_saved_files(qapp, tmp_path, monkeypatch):
    window = ViewerWindow()
    sources = [image(tmp_path, n) for n in ("a.fits", "b.fits")]
    folder = tmp_path / "이름 바꿈"
    patch_export(monkeypatch, {"settings": ExportSettings(format="png", depth="uint8", source="stretched"), "path": folder,
                               "stems": ["a_작게", "b_작게"]})
    assert window.export_library_images([str(p) for p in sources]) == 2
    assert sorted(p.name for p in folder.iterdir()) == ["a_작게.png", "b_작게.png"]


# -- batch runs of the panels -----------------------------------------------------------------------------------------


@pytest.fixture
def fake_tasks(monkeypatch):
    FakeTask.instances = []
    monkeypatch.setattr(bg_module, "TaskJob", FakeTask)
    monkeypatch.setattr(dn_module, "TaskJob", FakeTask)
    return FakeTask


def done_event(task, output):
    return [("done", StepResult(task, [output], output, [f"✔ {task}"]))]


def make_bg(tmp_path, *names):
    library = LibraryPanel(store=tmp_path / "lib.json")
    paths = [image(tmp_path / "images", n) for n in names]
    for p in paths:
        library.add_image(p)
    return BackgroundPanel(library), library, paths


def test_a_batch_runs_the_selected_images_one_after_another(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel, library, paths = make_bg(tmp_path, "a.fits", "b.fits", "c.fits")
    select(library, 0, 1, 2)
    assert "이미지 3개" in panel.target_label.text() and "일괄" in panel.target_label.text()
    states, results = [], []
    panel.runningChanged.connect(states.append)
    panel.resultReady.connect(results.append)
    panel.run()
    assert len(fake_tasks.instances) == 1 and fake_tasks.instances[0].args[0] == paths[0] and states == [True]
    assert "[1/3]" in panel.status.text() and "[1/3] 시작: 배경 추출 — a.fits" in panel.log.toPlainText()
    for k, path in enumerate(paths):
        job = fake_tasks.instances[k]
        job.script = [("progress", "fit", 1, 2, "배경 곡면 계산")]
        panel._poll()
        assert f"[{k + 1}/3]" in panel.status.text()
        assert panel.progress.value() == round(1000 * (k + 0.4) / 3)  # (the 35 + 5 of 100 of this job) counted among three jobs
        out = path.with_name(path.stem + "_bkg.fits")
        out.write_bytes(b"x")
        job.script = done_event("background", out)
        panel._poll()
        if k < 2:
            assert panel.running and states == [True]  # still one run as far as the window knows
            assert len(fake_tasks.instances) == k + 2 and fake_tasks.instances[k + 1].args[0] == paths[k + 1]
    assert not panel.running and states == [True, False]
    assert len(results) == 3 and "이미지 3개를 모두 처리했습니다" in panel.log.toPlainText()
    assert panel.library.images()[-3:] == [p.with_name(p.stem + "_bkg.fits") for p in paths]
    assert panel.progress.value() == 1000 and panel.run_button.isEnabled()


def test_a_failed_or_cancelled_job_ends_the_batch(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel, library, paths = make_bg(tmp_path, "a.fits", "b.fits", "c.fits")
    select(library, 0, 1, 2)
    states = []
    panel.runningChanged.connect(states.append)
    monkeypatch.setattr(QMessageBox, "critical", lambda parent, title, text, *a: calls["critical"].append(text))
    panel.run()
    first = fake_tasks.instances[0]
    first.script = done_event("background", paths[0].with_name("a_bkg.fits"))
    panel._poll()
    second = fake_tasks.instances[1]
    second.script = [("error", "ValueError: kaput", "trace")]
    panel._poll()
    assert not panel.running and states == [True, False] and len(fake_tasks.instances) == 2  # the third never starts
    assert calls["critical"] and "kaput" in panel.log.toPlainText()
    select(library, 0, 1, 2)
    panel.run()
    panel.cancel()
    assert fake_tasks.instances[-1].cancelled and panel._queue == []
    fake_tasks.instances[-1].script = [("cancelled",)]
    panel._poll()
    assert not panel.running and "취소되었습니다" in panel.log.toPlainText()


def test_the_overwrite_question_is_asked_once_for_the_whole_batch(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    panel, library, paths = make_bg(tmp_path, "a.fits", "b.fits", "c.fits")
    for p in paths[:2]:
        p.with_name(p.stem + "_bkg.fits").write_bytes(b"old")
    select(library, 0, 1, 2)
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda parent, title, text, *a: (asked.append(text), QMessageBox.StandardButton.No)[1])
    panel.run()
    assert len(asked) == 1 and "a_bkg.fits 외 1개 파일" in asked[0] and not fake_tasks.instances and not panel.running
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    panel.run()
    assert len(fake_tasks.instances) == 1 and panel.running


def test_the_grid_steps_need_exactly_one_image(qapp, tmp_path, monkeypatch, fake_tasks):
    calls = silence(monkeypatch)
    panel, library, paths = make_bg(tmp_path, "a.fits", "b.fits")
    select(library, 0, 1)
    assert not panel.grid_button.isEnabled() and not panel.apply_button.isEnabled() and panel.run_button.isEnabled()
    panel.run_grid()
    assert not fake_tasks.instances and "하나만" in calls["warning"][-1]
    select(library, 0)
    assert panel.grid_button.isEnabled()
    panel.model_box.setCurrentIndex(panel.model_box.findData("ai"))
    select(library, 0, 1)
    assert panel.apply_button.isEnabled()  # the AI model needs no grid: its second button is a batch run too


def test_a_grid_belongs_to_one_selection(qapp, tmp_path):
    from astrokit.background import BackgroundGrid

    panel, library, paths = make_bg(tmp_path, "a.fits", "b.fits")
    select(library, 0)
    panel._set_grid(BackgroundGrid(np.array([1.0]), np.array([1.0]), np.array([True]), 8, (60, 40)), paths[0])
    assert panel.grid is not None
    select(library, 0, 1)  # a second image joins: the points no longer describe the selection
    assert panel.grid is None


def test_colour_balance_runs_on_every_selected_image(qapp, tmp_path, monkeypatch, fake_tasks):
    from astrokit.gui import colour_panel as colour_module
    from astrokit.gui.colour_panel import ColourPanel

    monkeypatch.setattr(colour_module, "TaskJob", FakeTask)
    silence(monkeypatch)
    library = LibraryPanel(store=tmp_path / "lib.json")
    paths = []
    for name in ("a.fits", "b.fits"):
        path = tmp_path / "images" / name
        path.parent.mkdir(exist_ok=True)
        write_fits(path, np.zeros((3, 12, 16), np.float32))
        library.add_image(path)
        paths.append(path)
    panel = ColourPanel(library)
    select(library, 0, 1)
    panel.run()
    fake_tasks.instances[0].script = done_event("colour", paths[0].with_name("a_color.fits"))
    panel._poll()
    assert fake_tasks.instances[1].task == "colour" and fake_tasks.instances[1].args[0] == paths[1]


def test_noise_reduction_batch_and_its_time_estimate(qapp, tmp_path, monkeypatch, fake_tasks):
    silence(monkeypatch)
    library = LibraryPanel(store=tmp_path / "lib.json")
    paths = [image(tmp_path / "images", n, shape=(300, 300)) for n in ("a.fits", "b.fits", "c.fits")]
    for p in paths:
        library.add_image(p)
    monkeypatch.setattr(ai_denoise, "runtime_available", lambda: True)
    monkeypatch.setattr(ai_denoise, "find_model", lambda configured=None: tmp_path)
    panel = DenoisePanel(library)
    select(library, 0)
    one = panel.estimate_label.text()
    select(library, 0, 1, 2)
    assert "이미지 3개 합계" in panel.estimate_label.text() and one != panel.estimate_label.text()
    assert "이미지 3개" in panel.target_label.text()
    states = []
    panel.runningChanged.connect(states.append)
    panel.run()
    for k, path in enumerate(paths):
        job = fake_tasks.instances[k]
        assert job.task == "denoise" and job.args[0] == path and job.args[2].name == path.stem + "_dn.fits"
        job.script = [("progress", "denoise", 5, 10, "노이즈 제거")]
        panel._poll()
        assert f"[{k + 1}/3]" in panel.status.text()
        out = job.args[2]
        out.write_bytes(b"x")
        job.script = done_event("denoise", out)
        panel._poll()
    assert states == [True, False] and not panel.running and len(fake_tasks.instances) == 3
    assert "이미지 3개를 모두 처리했습니다" in panel.log.toPlainText()


def test_cancel_from_the_window_stops_the_queue_in_every_tab(qapp, tmp_path, monkeypatch):
    window = ViewerWindow()
    panel = window.background_panel
    paths = [image(tmp_path / "images", n) for n in ("a.fits", "b.fits")]
    for p in paths:
        window.library_panel.add_image(p)
    select(window.library_panel, 0, 1)
    FakeTask.instances = []
    monkeypatch.setattr(bg_module, "TaskJob", FakeTask)
    silence(monkeypatch)
    panel.run()
    assert panel.running and window.bg_cancel_action.isEnabled()
    window.bg_cancel_action.trigger()
    assert panel._queue == [] and FakeTask.instances[0].cancelled
    FakeTask.instances[0].script = [("cancelled",)]
    panel._poll()
    assert not panel.running and not window.bg_cancel_action.isEnabled()
    window.close()
