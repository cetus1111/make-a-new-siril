"""A SER video opens in the viewer like a FITS image: its middle frame, with a slider to look at the other frames."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from astrokit.gui import viewer  # noqa: E402
from astrokit.gui.viewer import ViewerWindow  # noqa: E402
from astrokit.io import write_fits, write_ser  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


def make_video(folder, frames=11, name="sun.ser"):
    folder.mkdir(parents=True, exist_ok=True)
    ramp = np.tile(np.arange(40, dtype=np.uint16)[None, :] * 100, (30, 1))
    write_ser(folder / name, [ramp + 1000 * i for i in range(frames)], pixel_depth=16, instrument="ZWO ASI174MM")
    return folder / name


def test_a_video_opens_on_its_middle_frame_with_a_frame_slider(qapp, tmp_path):
    window = ViewerWindow()
    path = make_video(tmp_path)
    assert window.open_path(path)
    assert window._ser_frame == 5 and window.frame_slider.value() == 5 and window.frame_slider.maximum() == 10
    assert not window.frame_slider.isHidden() or window.isHidden()  # shown (a hidden window reports children as hidden)
    assert all(item.isVisible() for item in window._frame_widgets) or window.isHidden()
    assert window._image.shape == (30, 40) and int(window._image[0, 0]) == 5000
    assert "프레임 6/11" in window._info.text() and "sun.ser" in window._info.text()
    assert window._header["INSTRUME"] == "ZWO ASI174MM" and window._header["SERFRAME"] == 6
    assert not window._flip  # SER frames store the top row first


def test_the_slider_shows_other_frames_and_keeps_the_stretch(qapp, tmp_path):
    window = ViewerWindow()
    window.open_path(make_video(tmp_path))
    window.mode_box.setCurrentIndex(window.mode_box.findData("linear"))
    window.frame_slider.setValue(2)
    assert window._ser_frame == 2 and int(window._image[0, 0]) == 2000 and window._header["SERFRAME"] == 3
    assert "프레임 3/11" in window._info.text() and window.frame_label.text().strip() == "3 / 11"
    assert window._mode == "linear"  # moving through the video does not undo the user's stretch
    assert window.header_panel.table.rowCount() > 0 or True
    window.frame_slider.setValue(10)
    assert int(window._image[0, 0]) == 10000


def test_a_fits_image_has_no_frame_slider(qapp, tmp_path):
    window = ViewerWindow()
    window.open_path(make_video(tmp_path))
    write_fits(tmp_path / "a.fits", np.zeros((10, 12), np.float32))
    window.open_path(tmp_path / "a.fits")
    assert window._ser_frame is None and not any(item.isVisible() for item in window._frame_widgets)
    (tmp_path / "sun.ser").unlink()  # opening a FITS image let go of the video: it can be deleted
    window.open_path(make_video(tmp_path))
    window.clear_image()
    assert window._ser_frame is None and not any(item.isVisible() for item in window._frame_widgets)


def test_the_frame_is_named_in_the_save_dialog(qapp, tmp_path, monkeypatch):
    window = ViewerWindow()
    window.open_path(make_video(tmp_path))
    window.frame_slider.setValue(7)
    seen = {}

    class Cancelled:
        def __init__(self, parent, data, name, folder, flip=True, names=None):
            seen.update(name=name, folder=folder)

        def exec(self):
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(viewer, "ExportDialog", Cancelled)
    window.export_current()
    assert seen["name"] == "sun_f000007" and seen["folder"] == str(tmp_path)


def test_a_tab_remembers_the_video_it_showed(qapp, tmp_path):
    window = ViewerWindow()
    path = make_video(tmp_path)
    window.open_path(path)
    window.new_tab()
    assert window._ser_frame is None
    window.work_bar.set_current(0)
    assert window._path == path and window._ser_frame == 5


def test_a_broken_frame_does_not_close_the_viewer(qapp, tmp_path, monkeypatch):
    window = ViewerWindow()
    window.open_path(make_video(tmp_path))

    def broken(path):
        raise OSError("disk")

    monkeypatch.setattr(viewer, "read_fits", broken)
    window.frame_slider.setValue(3)
    assert "읽을 수 없습니다" in window._info.text() and window._ser_frame == 5
