"""The save dialog and the viewer's 'save in another format' command; and the settings a packaged .exe needs."""

import importlib
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from astropy.io import fits  # noqa: E402
from PIL import Image  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox  # noqa: E402

from astrokit import settings  # noqa: E402
from astrokit.gui.export_dialog import SETTINGS_KEY, ExportDialog  # noqa: E402
from astrokit.gui.viewer import ViewerWindow  # noqa: E402
from astrokit.io import write_fits  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


def sample(shape=(40, 60), low=1000.0, high=9000.0):
    return np.linspace(low, high, shape[0] * shape[1], dtype=np.float32).reshape(shape)


def dialog(qapp, data=None, name="m51", folder="C:/out"):
    return ExportDialog(None, sample() if data is None else data, name, folder)


# -- the dialog ----------------------------------------------------------------------------------------------


def test_the_depths_offered_depend_on_the_format(qapp):
    d = dialog(qapp)
    options = {}
    for i in range(d.format_box.count()):
        d.format_box.setCurrentIndex(i)
        options[d.format_box.currentData()] = [d.depth_box.itemData(k) for k in range(d.depth_box.count())]
    assert options == {"fits": ["uint8", "uint16", "float32"], "png": ["uint8", "uint16"],
                       "tiff": ["uint8", "uint16", "float32"], "jpeg": ["uint8"]}


def test_the_chosen_depth_survives_a_change_of_format_when_possible(qapp):
    d = dialog(qapp)
    d.format_box.setCurrentIndex(d.format_box.findData("tiff"))
    d.depth_box.setCurrentIndex(d.depth_box.findData("uint16"))
    d.format_box.setCurrentIndex(d.format_box.findData("png"))
    assert d.depth_box.currentData() == "uint16"  # PNG can hold it too
    d.format_box.setCurrentIndex(d.format_box.findData("jpeg"))
    assert d.depth_box.currentData() == "uint8"  # JPEG cannot


def test_the_name_starts_as_the_images_name_and_the_extension_follows_the_format(qapp):
    d = dialog(qapp, name="내 은하", folder="C:/사진")
    assert d.name_edit.text() == "내 은하" and d.extension_label.text() == ".png" and d.path_edit.text() == "C:/사진"
    assert d.path() == Path("C:/사진/내 은하.png")
    d.format_box.setCurrentIndex(d.format_box.findData("fits"))
    assert d.extension_label.text() == ".fits" and d.path().name == "내 은하.fits"
    d.format_box.setCurrentIndex(d.format_box.findData("jpeg"))
    assert d.extension_label.text() == ".jpg"
    d.name_edit.setText("다른이름")
    assert d.path() == Path("C:/사진/다른이름.jpg")  # the name can be changed; the folder stays
    d.path_edit.setText("D:/내보내기")
    assert d.path() == Path("D:/내보내기/다른이름.jpg")


def test_an_extension_typed_by_hand_is_not_doubled_and_dots_in_a_name_stay(qapp):
    d = dialog(qapp, name="x", folder="C:/o")
    d.name_edit.setText("m51.PNG")
    assert d.path().name == "m51.png"  # the typed extension is not doubled
    d.format_box.setCurrentIndex(d.format_box.findData("tiff"))
    assert d.path().name == "m51.tif"  # the format wins over the typed extension
    d.name_edit.setText("M51 v2.1 최종")
    assert d.path().name == "M51 v2.1 최종.tif"


def test_the_range_choice_only_matters_for_linear_data_and_is_worded_for_the_number_type(qapp):
    d = dialog(qapp)
    assert d.source_box.currentData() == "stretched" and d.scaling_box.isHidden()
    d.source_box.setCurrentIndex(d.source_box.findData("linear"))
    assert not d.scaling_box.isHidden() and "잘림" in d.scaling_box.itemText(0)
    d.format_box.setCurrentIndex(d.format_box.findData("tiff"))
    d.depth_box.setCurrentIndex(d.depth_box.findData("float32"))
    assert "잘림" not in d.scaling_box.itemText(0) and "0~1" in d.scaling_box.itemText(1)
    d.scaling_box.setCurrentIndex(1)
    d.depth_box.setCurrentIndex(d.depth_box.findData("uint16"))
    assert d.scaling_box.currentData() == "normalize"  # the choice is kept, only its wording changes


def test_a_warning_appears_when_values_would_be_clipped(qapp):
    d = dialog(qapp, data=sample(low=0.0, high=90000.0))
    d.source_box.setCurrentIndex(d.source_box.findData("linear"))
    d.format_box.setCurrentIndex(d.format_box.findData("png"))
    d.depth_box.setCurrentIndex(d.depth_box.findData("uint16"))
    assert "잘립니다" in d.warning.text() and "%" in d.warning.text()
    d.scaling_box.setCurrentIndex(d.scaling_box.findData("normalize"))
    assert "잘립니다" not in d.warning.text()
    d.scaling_box.setCurrentIndex(d.scaling_box.findData("keep"))
    d.depth_box.setCurrentIndex(d.depth_box.findData("uint8"))
    assert "잘립니다" in d.warning.text()
    d.source_box.setCurrentIndex(d.source_box.findData("stretched"))
    assert "잘립니다" not in d.warning.text()
    d.format_box.setCurrentIndex(d.format_box.findData("tiff"))
    d.depth_box.setCurrentIndex(d.depth_box.findData("float32"))
    assert "선형 데이터가 아닙니다" in d.warning.text()


def test_the_dialog_describes_the_image_and_the_size(qapp):
    rgb = np.stack([sample((20, 30))] * 3)
    d = dialog(qapp, data=rgb)
    assert "30 × 20" in d.info.text() and "RGB" in d.info.text() and "float32" in d.info.text()
    d.format_box.setCurrentIndex(d.format_box.findData("tiff"))
    d.depth_box.setCurrentIndex(d.depth_box.findData("float32"))
    assert "7.0 KB" in d.size_label.text()  # 3 x 20 x 30 x 4 bytes, uncompressed


def test_an_empty_name_or_a_folder_is_refused_and_overwriting_is_asked(qapp, tmp_path, monkeypatch):
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text, *a: warned.append(text))
    d = ExportDialog(None, sample(), "x", str(tmp_path))
    d.name_edit.setText("")
    d._accept()
    assert warned and d.result() != QDialog.DialogCode.Accepted
    (tmp_path / "x.png").mkdir()  # a folder already has the name of the file
    d.name_edit.setText("x")
    d._accept()
    assert len(warned) == 2
    d.name_edit.setText("a/b")
    d._accept()
    assert len(warned) == 3 and "/" in warned[-1]
    d.name_edit.setText("x:y")
    d._accept()
    assert len(warned) == 4
    (tmp_path / "x.png").rmdir()
    d.path_edit.setText("")
    d.name_edit.setText("x")
    d._accept()
    assert len(warned) == 5 and "폴더" in warned[-1]
    d.path_edit.setText(str(tmp_path))
    existing = tmp_path / "x.png"
    existing.write_bytes(b"old")
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)
    d._accept()
    assert d.result() != QDialog.DialogCode.Accepted
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    d._accept()
    assert d.result() == QDialog.DialogCode.Accepted


def test_the_choices_are_remembered_for_the_next_time(qapp, tmp_path, monkeypatch):
    d = ExportDialog(None, sample(), "x", str(tmp_path))
    d.format_box.setCurrentIndex(d.format_box.findData("tiff"))
    d.depth_box.setCurrentIndex(d.depth_box.findData("float32"))
    d.source_box.setCurrentIndex(d.source_box.findData("linear"))
    d.scaling_box.setCurrentIndex(d.scaling_box.findData("normalize"))
    d._accept()
    assert settings.load()[SETTINGS_KEY]["format"] == "tiff" and settings.load()[SETTINGS_KEY]["depth"] == "float32"
    again = ExportDialog(None, sample(), "x", str(tmp_path))
    assert again.format_box.currentData() == "tiff" and again.depth_box.currentData() == "float32"
    assert again.source_box.currentData() == "linear" and again.scaling_box.currentData() == "normalize"


def test_browse_chooses_the_folder_and_keeps_the_name(qapp, monkeypatch, tmp_path):
    d = ExportDialog(None, sample(), "x", str(tmp_path))
    d.name_edit.setText("내 이름")
    other = tmp_path / "다른 폴더"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(other))
    d.browse_button.click()
    assert d.path_edit.text() == str(other) and d.path() == other / "내 이름.png"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: "")  # cancelled
    d.browse_button.click()
    assert d.path_edit.text() == str(other)


# -- the viewer --------------------------------------------------------------------------------------------------


class FakeDialog:
    """Stands in for the dialog: accepts with fixed answers."""

    def __init__(self, parent, data, name, folder, flip=True, *, answers):
        self.args = (data, name, folder, flip)
        self._answers = answers

    def exec(self):
        return QDialog.DialogCode.Accepted

    def settings(self):
        return self._answers["settings"]

    def path(self):
        return self._answers["path"]


def open_image(window, tmp_path, name="stack.fits", data=None, header=None):
    path = tmp_path / name
    write_fits(path, sample() if data is None else data, header or {"EXPTIME": 600.0, "OBJECT": "M51"})
    window.open_path(path)
    return path


def patch_dialog(monkeypatch, settings_, path):
    import astrokit.gui.viewer as viewer

    holder = {}

    def factory(parent, data, name, folder, flip=True):
        holder["dialog"] = FakeDialog(parent, data, name, folder, flip, answers={"settings": settings_, "path": path})
        return holder["dialog"]

    monkeypatch.setattr(viewer, "ExportDialog", factory)
    return holder


def test_the_command_is_in_the_file_menu_and_needs_an_image(qapp, tmp_path):
    window = ViewerWindow()
    assert window.export_action.text() == "다른 형식으로 저장…" and window.export_action.shortcut().toString() == "Ctrl+Shift+S"
    assert window.export_action in window.menuBar().actions()[0].menu().actions()
    assert not window.export_action.isEnabled() and window.export_current() is False
    assert "저장할 이미지가 없습니다" in window._info.text()
    open_image(window, tmp_path)
    assert window.export_action.isEnabled()
    window.new_tab()
    assert not window.export_action.isEnabled()  # an empty tab has nothing to save
    window.work_bar.set_current(0)
    assert window.export_action.isEnabled()


def test_a_stretched_png_is_what_the_viewer_shows(qapp, tmp_path, monkeypatch):
    from astrokit.export import ExportSettings

    window = ViewerWindow()
    window.resize(900, 600)
    open_image(window, tmp_path)
    target = tmp_path / "저장 결과" / "은하.png"
    holder = patch_dialog(monkeypatch, ExportSettings(format="png", depth="uint8", source="stretched", flip=window._flip), target)
    assert window.export_current() is True
    assert holder["dialog"].args[1] == "stack" and holder["dialog"].args[2] == str(tmp_path) and holder["dialog"].args[3] is True
    black, white, mode, param = window._params()
    from astrokit.gui import display

    shown = display.render(window._image, black, white, mode, param, flip=window._flip)
    assert np.array_equal(np.array(Image.open(target)), shown)  # the file is the picture on screen
    assert str(target) in window._info.text()


def test_changing_the_stretch_changes_the_file(qapp, tmp_path, monkeypatch):
    from astrokit.export import ExportSettings

    window = ViewerWindow()
    open_image(window, tmp_path)
    first, second = tmp_path / "a.png", tmp_path / "b.png"
    patch_dialog(monkeypatch, ExportSettings(format="png", depth="uint8", source="stretched"), first)
    window.export_current()
    window.mode_box.setCurrentIndex(window.mode_box.findData("linear"))
    patch_dialog(monkeypatch, ExportSettings(format="png", depth="uint8", source="stretched"), second)
    window.export_current()
    assert not np.array_equal(np.array(Image.open(first)), np.array(Image.open(second)))


def test_a_linear_fits_keeps_the_data_and_the_header_whatever_the_stretch(qapp, tmp_path, monkeypatch):
    from astrokit.export import ExportSettings

    window = ViewerWindow()
    data = sample()
    open_image(window, tmp_path, data=data)
    window.mode_box.setCurrentIndex(window.mode_box.findData("asinh"))
    target = tmp_path / "out.fits"
    patch_dialog(monkeypatch, ExportSettings(format="fits", depth="uint16", source="linear"), target)
    assert window.export_current() is True
    assert np.array_equal(fits.getdata(target), np.rint(data).astype(np.uint16))
    header = fits.getheader(target)
    assert header["EXPTIME"] == 600.0 and header["OBJECT"] == "M51" and header["BITPIX"] == 16


def test_the_orientation_follows_the_viewers_flip_setting(qapp, tmp_path, monkeypatch):
    from astrokit.export import ExportSettings

    window = ViewerWindow()
    ramp = np.tile(np.arange(40, dtype=np.float32)[:, None] * 100, (1, 60))
    open_image(window, tmp_path, data=ramp)
    for flip in (True, False):
        window.flip_box.setChecked(flip)
        target = tmp_path / f"flip_{flip}.png"
        holder = patch_dialog(monkeypatch, ExportSettings(format="png", depth="uint16", source="linear", flip=window._flip), target)
        window.export_current()
        assert holder["dialog"].args[3] is flip
        decoded = cv2.imdecode(np.fromfile(target, np.uint8), cv2.IMREAD_UNCHANGED)
        assert bool(decoded[0, 0] == 3900) is flip and bool(decoded[0, 0] == 0) is (not flip)


def test_a_colour_image_is_saved_with_its_colours(qapp, tmp_path, monkeypatch):
    from astrokit.export import ExportSettings

    window = ViewerWindow()
    red = np.stack([np.full((30, 40), 200.0), np.zeros((30, 40)), np.zeros((30, 40))]).astype(np.float32)
    open_image(window, tmp_path, data=red)
    target = tmp_path / "red.png"
    patch_dialog(monkeypatch, ExportSettings(format="png", depth="uint8", source="linear"), target)
    window.export_current()
    assert np.array(Image.open(target))[5, 5].tolist() == [200, 0, 0]


def test_notes_are_shown_and_failures_are_reported(qapp, tmp_path, monkeypatch):
    from astrokit.export import ExportSettings

    window = ViewerWindow()
    open_image(window, tmp_path, data=sample(low=0, high=90000))
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda parent, title, text, *a: shown.append(text))
    patch_dialog(monkeypatch, ExportSettings(format="png", depth="uint8", source="linear"), tmp_path / "clipped.png")
    assert window.export_current() is True
    assert shown and "잘라냈습니다" in shown[0]
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda parent, title, text, *a: errors.append(text))
    blocker = tmp_path / "file"
    blocker.write_text("x")  # a file where the folder should be
    patch_dialog(monkeypatch, ExportSettings(format="png", depth="uint8", source="linear"), blocker / "sub" / "x.png")
    assert window.export_current() is False and errors


def test_cancelling_the_dialog_saves_nothing(qapp, tmp_path, monkeypatch):
    import astrokit.gui.viewer as viewer

    class Cancelled(FakeDialog):
        def exec(self):
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(viewer, "ExportDialog", lambda parent, data, name, folder, flip=True: Cancelled(parent, data, name, folder, flip, answers={}))
    window = ViewerWindow()
    open_image(window, tmp_path)
    assert window.export_current() is False


# -- a packaged .exe -------------------------------------------------------------------------------------------------


def test_a_packaged_program_keeps_numbas_cache_in_the_users_data_folder(tmp_path, monkeypatch):
    import astrokit

    monkeypatch.setenv("ASTROKIT_DATA_DIR", str(tmp_path / "데이터"))
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    importlib.reload(astrokit)
    assert os.environ["NUMBA_CACHE_DIR"] == str(tmp_path / "데이터" / "numba_cache")
    monkeypatch.setenv("NUMBA_CACHE_DIR", "C:/mine")  # a choice made by hand is respected
    importlib.reload(astrokit)
    assert os.environ["NUMBA_CACHE_DIR"] == "C:/mine"
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    importlib.reload(astrokit)
    assert "NUMBA_CACHE_DIR" not in os.environ  # a normal run leaves it alone
