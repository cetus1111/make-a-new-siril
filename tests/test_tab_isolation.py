"""Every work tab is a world of its own: frames, settings, library, background/colour panel, how the image is shown,
and (between sessions) all of that is put back."""

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from astrokit import settings  # noqa: E402
from astrokit.gui.viewer import EMPTY_HINT, ViewerWindow  # noqa: E402
from astrokit.io import write_fits  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


def fits_file(folder: Path, name: str, value=1.0, shape=(8, 10)) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    write_fits(folder / name, np.full(shape, value, np.float32))
    return folder / name


def test_every_tab_has_its_own_panels(qapp):
    window = ViewerWindow()
    window.new_tab()
    a, b = window._tabs
    for part in ("panel", "library", "background"):
        assert getattr(a, part) is not getattr(b, part)
    assert a.background.library is a.library and b.background.library is b.library  # a tab's panel works on its own library
    window.work_bar.set_current(0)
    assert window.library_panel is a.library and window.library_stack.currentWidget() is a.library
    assert window.background_stack.currentWidget() is a.background
    window.work_bar.set_current(1)
    assert window.library_panel is b.library and window.background_panel is b.background


def test_libraries_are_separate_and_results_go_to_their_own_tab(qapp, tmp_path):
    window = ViewerWindow()
    window.new_tab()
    a, b = window._tabs
    one, two = fits_file(tmp_path, "one.fits"), fits_file(tmp_path, "two.fits")
    a.panel.imageSaved.emit(str(one))  # a stack finished in tab 1 ...
    b.panel.imageSaved.emit(str(two))  # ... and another in tab 2
    assert a.library.images() == [one] and b.library.images() == [two]
    window.work_bar.set_current(0)
    window.library_panel.add_image(two)
    assert a.library.images() == [one, two] and b.library.images() == [two]
    assert a.background.target_label.text() == "대상: two.fits" and b.background.target_label.text() == "대상: two.fits"
    a.library.remove_selected()
    assert a.library.images() == [one] and b.library.images() == [two]  # removing in one tab leaves the other alone


def test_panel_settings_are_separate_per_tab(qapp):
    window = ViewerWindow()
    window.new_tab()
    a, b = window._tabs
    a.background.order_spin.setValue(5)
    a.colour.neutralize_box.setChecked(False)
    a.panel.low_spin.setValue(2.0)
    a.panel.interp_box.setCurrentIndex(2)
    assert b.background.order_spin.value() == 3 and b.colour.neutralize_box.isChecked()
    assert b.panel.low_spin.value() != 2.0 and b.panel.interp_box.currentIndex() != 2


def test_each_tab_keeps_its_own_stretch_and_zoom(qapp, tmp_path):
    window = ViewerWindow()
    image = fits_file(tmp_path, "a.fits", shape=(40, 60))
    window.open_path(image)
    window.mode_box.setCurrentIndex(window.mode_box.findData("asinh"))
    window.linked_box.setChecked(False)
    window.new_tab()  # a new tab starts with the default stretch, not the other tab's
    assert window._mode == "auto" and window._linked and window.mode_box.currentData() == "auto" and window.linked_box.isChecked()
    window.open_path(fits_file(tmp_path, "b.fits", shape=(40, 60)))
    window.mode_box.setCurrentIndex(window.mode_box.findData("linear"))
    window.work_bar.set_current(0)
    assert window._mode == "asinh" and not window._linked and window.mode_box.currentData() == "asinh"
    assert not window.linked_box.isChecked()
    window.work_bar.set_current(1)
    assert window._mode == "linear" and window._linked


def test_an_empty_tab_shows_the_hint_in_the_image_area(qapp, tmp_path):
    window = ViewerWindow()
    assert window.canvas._placeholder == EMPTY_HINT == "파일을 열거나 여기로 끌어다 놓으세요"
    assert window._info.text() == ""  # no longer in the status bar
    assert window._tab_label.text().strip() == "탭: 새탭1"
    window.open_path(fits_file(tmp_path, "a.fits"))
    assert window.canvas.has_image and "a.fits" in window._info.text()
    window.new_tab()
    assert not window.canvas.has_image and window._info.text() == "" and window._tab_label.text().strip() == "탭: 새탭2"
    window.work_bar.set_current(0)
    assert window.canvas.has_image and window._tab_label.text().strip() == "탭: 새탭1"


# -- the session ---------------------------------------------------------------------------------------------


def test_the_tabs_come_back_in_the_next_session(qapp, tmp_path):
    first = ViewerWindow()
    light = fits_file(tmp_path / "M51 은하", "Light_1.fits")
    first.pipeline_panel.lists["light"].add_paths([light])
    first.pipeline_panel.folder_edit.setText(str(tmp_path / "결과"))
    result = fits_file(tmp_path / "결과", "stack.fits", shape=(30, 40))
    first.library_panel.add_image(result)
    first.open_path(result)
    first.mode_box.setCurrentIndex(first.mode_box.findData("linear"))
    first.new_tab()
    first.pipeline_panel.lists["dark"].add_paths([fits_file(tmp_path / "오리온", "d.fits")])
    first.work_bar.set_current(0)
    first.close()

    second = ViewerWindow()
    assert second.tab_names() == ["M51 은하", "오리온"] and second.work_bar.current() == 0
    one, two = second._tabs
    assert one.panel.lists["light"].paths() == [light] and one.panel.folder_edit.text() == str(tmp_path / "결과")
    assert one.library.images() == [result] and second._path == result and second._mode == "linear"
    assert two.panel.lists["dark"].paths() == [tmp_path / "오리온" / "d.fits"] and two.library.images() == []
    assert one.auto_named and one.named_from_data and not two.panel.lists["light"].paths()
    second.work_bar.set_current(1)
    assert second._mode == "auto" and not second.canvas.has_image  # the second tab has its own (default) view and no image


def test_a_renamed_tab_keeps_its_name_after_a_restart(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QInputDialog

    first = ViewerWindow()
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("내 은하", True))
    first.rename_tab(0)
    first.close()
    second = ViewerWindow()
    assert second.tab_names() == ["내 은하"]
    second.pipeline_panel.lists["light"].add_paths([fits_file(tmp_path / "다른", "L.fits")])
    assert second.tab_names() == ["내 은하"]  # still the user's name


def test_missing_files_are_dropped_when_restoring(qapp, tmp_path):
    first = ViewerWindow()
    keep, gone = fits_file(tmp_path / "keep", "k.fits"), fits_file(tmp_path / "gone", "g.fits")
    first.pipeline_panel.lists["light"].add_paths([keep, gone])
    first.library_panel.add_image(gone)
    first.open_path(gone)
    first.close()
    gone.unlink()
    second = ViewerWindow()
    assert second.pipeline_panel.lists["light"].paths() == [keep]
    assert second.library_panel.images() == [] and second._path is None


def test_a_broken_session_file_starts_a_blank_tab(qapp, tmp_path):
    settings.session_path().parent.mkdir(parents=True, exist_ok=True)
    settings.session_path().write_text("{ nope", encoding="utf-8")
    assert ViewerWindow().tab_names() == ["새탭1"]
    settings.session_path().write_text('{"tabs": [1, "x", null]}', encoding="utf-8")
    assert ViewerWindow().tab_names() == ["새탭1"]


def test_the_old_shared_library_moves_into_the_first_tab(qapp, tmp_path):
    from astrokit.gui.library_panel import LibraryPanel

    old = fits_file(tmp_path, "old_stack.fits")
    LibraryPanel().add_image(old)  # what earlier versions saved in the single image_library.json
    window = ViewerWindow()
    assert window.library_panel.images() == [old]
    window.new_tab()
    assert window.library_panel.images() == []  # other tabs start with an empty library


def test_closing_a_tab_with_a_library_asks(qapp, tmp_path, monkeypatch):
    window = ViewerWindow()
    window.new_tab()
    window.library_panel.add_image(fits_file(tmp_path, "r.fits"))
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda parent, title, text, *a: (asked.append(text), QMessageBox.StandardButton.No)[1])
    window.close_tab(1)
    assert asked and "라이브러리" in asked[0] and len(window._tabs) == 2


def test_a_job_in_any_tab_blocks_every_other_tab_and_both_panel_kinds(qapp, monkeypatch):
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
    b.background._job = Busy()  # tab 2 is running a background extraction
    b.background.runningChanged.emit(True)
    assert not a.panel.start_button.isEnabled() and not b.panel.start_button.isEnabled()
    assert not a.colour.run_button.isEnabled() and not a.denoise.run_button.isEnabled() and window.bg_cancel_action.isEnabled()
    cancelled = []
    b.background.cancel = lambda: cancelled.append(True)
    window.bg_cancel_action.trigger()
    assert cancelled == [True]
    b.background._job = None
    b.background.runningChanged.emit(False)
    assert a.panel.start_button.isEnabled() and not window.bg_cancel_action.isEnabled()
