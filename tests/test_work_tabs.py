"""Work tabs: several images processed side by side, each in a tab under the image."""

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox  # noqa: E402

import astrokit.gui.pipeline_panel as panel_module  # noqa: E402
from astrokit.gui.viewer import ViewerWindow  # noqa: E402
from astrokit.gui.work_tabs import blank_name, suggest_tab_name, unique_name  # noqa: E402
from astrokit.io import write_fits  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


def touch(folder: Path, *names):
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for n in names:
        write_fits(folder / n, np.zeros((6, 8), np.float32))
        out.append(folder / n)
    return out


# -- naming rules (no window needed) ---------------------------------------------------------------------------


def test_blank_names_count_up_and_reuse_the_smallest_free_number():
    assert blank_name([]) == "새탭1"
    assert blank_name(["새탭1"]) == "새탭2"
    assert blank_name(["새탭1", "M51", "새탭2"]) == "새탭3"
    assert blank_name(["새탭2"]) == "새탭1"


def test_duplicate_names_get_a_number():
    assert unique_name("M51", []) == "M51" and unique_name("M51", ["M31"]) == "M51"
    assert unique_name("M51", ["M51"]) == "M51 (2)"
    assert unique_name("M51", ["M51", "M51 (2)"]) == "M51 (3)"
    assert unique_name("M51 (2)", ["M51 (2)"]) == "M51 (3)"


def test_a_tab_is_named_after_the_folder_the_frames_came_from(tmp_path):
    assert suggest_tab_name([]) is None
    assert suggest_tab_name([tmp_path / "M51 은하" / "Light_001.fits"]) == "M51 은하"
    # a folder that only says which kind of frames it holds stands for the folder above it
    assert suggest_tab_name([tmp_path / "M51 은하" / "Light" / "a.fits"]) == "M51 은하"
    assert suggest_tab_name([tmp_path / "오리온" / "Lights" / "a.fits"]) == "오리온"
    assert suggest_tab_name([tmp_path / "오리온" / "라이트" / "a.fits"]) == "오리온"


# -- the window ------------------------------------------------------------------------------------------------


def test_the_window_starts_with_one_blank_tab_under_the_image(qapp):
    window = ViewerWindow()
    assert window.tab_names() == ["새탭1"] and window.work_bar.names() == ["새탭1"]
    layout = window.centralWidget().layout()
    assert layout.itemAt(0).widget() is window.canvas and layout.itemAt(1).widget() is window.work_bar  # under the image
    assert window.pipeline_panel is window._tabs[0].panel and not window.work_bar.bar.tabsClosable()


def test_new_tabs_are_numbered_and_each_has_its_own_panel(qapp):
    window = ViewerWindow()
    window.new_tab_action.trigger()
    window.work_bar.add_button.click()
    assert window.tab_names() == ["새탭1", "새탭2", "새탭3"] and window.work_bar.current() == 2
    panels = [t.panel for t in window._tabs]
    assert len({id(p) for p in panels}) == 3 and window.pipeline_stack.count() == 3
    assert window.pipeline_stack.currentWidget() is panels[2] is window.pipeline_panel
    window.work_bar.set_current(0)
    assert window.pipeline_stack.currentWidget() is panels[0] and window.pipeline_panel is panels[0]
    assert window.work_bar.bar.tabsClosable()


def test_frames_name_the_tab_after_their_folder_but_only_once(qapp, tmp_path):
    window = ViewerWindow()
    first = touch(tmp_path / "M51 은하" / "Light", "Light_1.fits", "Light_2.fits")
    window.pipeline_panel.lists["light"].add_paths(first)
    assert window.tab_names() == ["M51 은하"] and window.work_bar.names() == ["M51 은하"]
    window.pipeline_panel.lists["dark"].add_paths(touch(tmp_path / "다른 폴더", "dark_1.fits"))
    assert window.tab_names() == ["M51 은하"]  # the first data named it; later frames do not rename it
    window.new_tab()
    window.pipeline_panel.lists["light"].add_paths(touch(tmp_path / "M51 은하" / "Light 2", "L.fits"))
    assert window.tab_names() == ["M51 은하", "Light 2"]
    window.new_tab()
    window.pipeline_panel.lists["light"].add_paths(touch(tmp_path / "x" / "M51 은하", "L.fits"))
    assert window.tab_names() == ["M51 은하", "Light 2", "M51 은하 (2)"]  # two tabs never share a name


def test_a_tab_without_frames_stays_blank_and_dark_frames_alone_can_name_it(qapp, tmp_path):
    window = ViewerWindow()
    window.new_tab()
    assert window.tab_names() == ["새탭1", "새탭2"]
    window.pipeline_panel.lists["sequence"].add_paths(touch(tmp_path / "작업 결과", "r_1.fits"))
    assert window.tab_names() == ["새탭1", "새탭2"]  # the work-frame list is not data imported from a folder
    window.pipeline_panel.lists["dark"].add_paths(touch(tmp_path / "다크 촬영", "d1.fits"))
    assert window.tab_names() == ["새탭1", "다크 촬영"]


def test_renaming_keeps_the_typed_name(qapp, tmp_path, monkeypatch):
    window = ViewerWindow()
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("나의 은하", True))
    window.rename_tab_action.trigger()
    assert window.tab_names() == ["나의 은하"] and window.work_bar.names() == ["나의 은하"]
    window.pipeline_panel.lists["light"].add_paths(touch(tmp_path / "M51", "Light_1.fits"))
    assert window.tab_names() == ["나의 은하"]  # frames no longer rename a tab the user named
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("   ", True))  # blank: ignored
    window.rename_tab(0)
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("다른 이름", False))  # cancelled: ignored
    window.rename_tab(0)
    assert window.tab_names() == ["나의 은하"]
    window.new_tab()
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("나의 은하", True))
    window.rename_tab(1)
    assert window.tab_names() == ["나의 은하", "나의 은하 (2)"]


def test_double_clicking_a_tab_asks_for_a_new_name(qapp, monkeypatch):
    window = ViewerWindow()
    window.show()
    asked = []
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: (asked.append(k.get("text")), ("두번째", True))[1])
    bar = window.work_bar.bar
    QTest.mouseDClick(bar, Qt.MouseButton.LeftButton, pos=bar.tabRect(0).center())
    assert asked == ["새탭1"] and window.tab_names() == ["두번째"]
    window.close()


def test_each_tab_keeps_its_own_image_and_settings(qapp, tmp_path):
    window = ViewerWindow()
    a, b = tmp_path / "a.fits", tmp_path / "b.fits"
    write_fits(a, np.full((6, 8), 1.0, np.float32))
    write_fits(b, np.full((10, 12), 2.0, np.float32))
    window.open_path(a)
    window.pipeline_panel.low_spin.setValue(2.2)
    window.new_tab()
    assert window._path is None and window.pipeline_panel.low_spin.value() != 2.2  # a new tab starts clean and empty
    window.open_path(b)
    window.work_bar.set_current(0)
    assert window._path == a and window._image.shape == (6, 8) and window.pipeline_panel.low_spin.value() == 2.2
    window.work_bar.set_current(1)
    assert window._path == b and window._image.shape == (10, 12)
    b.unlink()  # a vanished file is shown as an empty tab, not an error dialog
    window.work_bar.set_current(0)
    window.work_bar.set_current(1)
    assert window._path is None


def test_a_result_of_a_hidden_tab_waits_until_that_tab_is_shown(qapp, tmp_path):
    window = ViewerWindow()
    first = window.pipeline_panel
    window.new_tab()
    result = tmp_path / "stack.fits"
    write_fits(result, np.zeros((6, 8), np.float32))
    first.resultReady.emit(str(result))  # tab 1 finishes while tab 2 is showing
    assert window._path is None
    window.work_bar.set_current(0)
    assert window._path == result
    window.work_bar.set_current(1)
    assert window._path is None


def test_closing_tabs(qapp, tmp_path, monkeypatch):
    window = ViewerWindow()
    window.close_tab(0)  # the last tab cannot be closed
    assert window.tab_names() == ["새탭1"]
    window.new_tab()
    window.new_tab()
    window.pipeline_panel.lists["light"].add_paths(touch(tmp_path / "M31", "L.fits"))
    assert window.tab_names() == ["새탭1", "새탭2", "M31"]
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda parent, title, text, *a: (asked.append(text), QMessageBox.StandardButton.No)[1])
    window.close_tab(2)  # it holds frames: asks first
    assert len(asked) == 1 and "M31" in asked[0] and window.tab_names() == ["새탭1", "새탭2", "M31"]
    monkeypatch.setattr(QMessageBox, "question", lambda parent, title, text, *a: QMessageBox.StandardButton.Yes)
    window.close_tab(2)
    assert window.tab_names() == ["새탭1", "새탭2"] and window.pipeline_stack.count() == 2
    assert window.work_bar.current() == 1 and window.pipeline_panel is window._tabs[1].panel  # the neighbour took over
    window.work_bar.set_current(0)
    window.close_tab_action.trigger()  # empty tab: closes without asking
    assert window.tab_names() == ["새탭2"] and window.pipeline_panel is window._tabs[0].panel
    assert blank_name(window.tab_names()) == "새탭1"


def test_closing_a_tab_before_the_current_one_keeps_the_current_tab(qapp):
    window = ViewerWindow()
    window.new_tab()
    window.new_tab()
    current = window._tabs[2]
    window.close_tab(0)
    assert window._tabs[window.work_bar.current()] is current and window.pipeline_panel is current.panel


def test_moving_a_tab_keeps_names_and_panels_together(qapp):
    window = ViewerWindow()
    window.new_tab()
    window.new_tab()
    second_panel = window._tabs[1].panel
    window.work_bar.bar.moveTab(1, 0)  # drag the second tab to the front
    assert window.tab_names() == ["새탭2", "새탭1", "새탭3"] == window.work_bar.names()
    assert window._tabs[0].panel is second_panel


class FakeTask:
    def __init__(self, *args, **kwargs):
        self.finished = False

    def start(self):
        pass

    def poll(self):
        return []

    def cancel(self):
        self.finished = True

    def terminate(self):
        pass


def test_only_one_job_runs_at_a_time_across_tabs(qapp, monkeypatch):
    window = ViewerWindow()
    window.new_tab()
    first, second = window._tabs[0].panel, window._tabs[1].panel
    first._job = FakeTask()
    first.runningChanged.emit(True)
    assert first.running and not second.start_button.isEnabled()  # the other tab is blocked
    assert all(not a.isEnabled() for a in window.step_actions.values()) and window.cancel_action.isEnabled()
    assert not window.bg_run_action.isEnabled() and not window.background_panel.run_button.isEnabled()
    cancelled = []
    first.cancel = lambda: cancelled.append(True)
    window.cancel_action.trigger()
    assert cancelled == [True]
    first._job = None
    first.runningChanged.emit(False)
    assert second.start_button.isEnabled() and all(a.isEnabled() for a in window.step_actions.values())


def test_a_running_tab_cannot_be_closed_and_closing_the_window_asks(qapp, monkeypatch):
    window = ViewerWindow()
    window.new_tab()
    busy = window._tabs[1].panel
    busy._job = FakeTask()
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text, *a: warned.append(text))
    window.close_tab(1)
    assert len(window._tabs) == 2 and warned and "진행 중" in warned[0]
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)
    event = type("E", (), {"ignored": False, "ignore": lambda self: setattr(self, "ignored", True)})()
    window.closeEvent(event)
    assert event.ignored
    busy._job = None


def test_the_workspace_output_folder_follows_in_every_tab(qapp, tmp_path):
    from astrokit import settings

    window = ViewerWindow()
    window.new_tab()
    for tab, name in zip(window._tabs, ("M51", "M31")):
        tab.panel.lists["light"].add_paths(touch(tmp_path / name, "L.fits"))
    space = tmp_path / "작업장"
    space.mkdir()
    window.set_workspace(space)
    assert settings.workspace() == space.resolve()
    folders = [Path(t.panel.folder_edit.text()) for t in window._tabs]
    assert folders == [space.resolve() / "astrokit_output" / "M51", space.resolve() / "astrokit_output" / "M31"]
