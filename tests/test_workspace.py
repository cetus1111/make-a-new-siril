"""The workspace: the folder where work starts (file dialogs open there, results are collected under it)."""

import json
import os
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QFileDialog  # noqa: E402

from astrokit import settings  # noqa: E402
from astrokit.gui.library_panel import LibraryPanel  # noqa: E402
from astrokit.gui.pipeline_panel import PipelinePanel  # noqa: E402
from astrokit.gui.viewer import ViewerWindow  # noqa: E402
from astrokit.io import write_fits  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def clean_settings(tmp_path, monkeypatch):
    """Every test gets its own settings folder (named in Korean, like a real user's might be)."""
    monkeypatch.setenv("ASTROKIT_DATA_DIR", str(tmp_path / "앱 데이터"))
    yield


def test_no_workspace_by_default_and_dialogs_use_the_system_default(tmp_path):
    assert settings.workspace() is None
    assert settings.start_folder() == "" and settings.start_folder(tmp_path / "missing" / "x.fits") == ""
    assert settings.default_output_folder(tmp_path / "M51") == tmp_path / "M51" / "astrokit_output"


def test_the_workspace_is_remembered_across_sessions_with_a_korean_name(tmp_path):
    folder = tmp_path / "천체 사진 작업장"
    folder.mkdir()
    settings.set_workspace(folder)
    assert settings.workspace() == folder.resolve()
    saved = json.loads((tmp_path / "앱 데이터" / "settings.json").read_text(encoding="utf-8"))
    assert saved["workspace"] == str(folder.resolve()) and "천체" in (tmp_path / "앱 데이터" / "settings.json").read_text(encoding="utf-8")
    settings.set_workspace(None)
    assert settings.workspace() is None


def test_a_missing_folder_is_refused_and_a_vanished_workspace_is_forgotten(tmp_path):
    with pytest.raises(ValueError, match="존재하지"):
        settings.set_workspace(tmp_path / "없는 폴더")
    folder = tmp_path / "temp work"
    folder.mkdir()
    settings.set_workspace(folder)
    folder.rmdir()
    assert settings.workspace() is None and settings.start_folder() == ""


def test_a_broken_settings_file_is_ignored(tmp_path):
    (tmp_path / "앱 데이터").mkdir()
    (tmp_path / "앱 데이터" / "settings.json").write_text("{ not json", encoding="utf-8")
    assert settings.load() == {} and settings.workspace() is None
    (tmp_path / "앱 데이터" / "settings.json").write_text("[1, 2]", encoding="utf-8")
    assert settings.load() == {}


def test_start_folder_prefers_a_real_location_over_the_workspace(tmp_path):
    space, other = tmp_path / "작업장", tmp_path / "다른 곳"
    space.mkdir(), other.mkdir()
    settings.set_workspace(space)
    assert settings.start_folder() == str(space.resolve())
    assert settings.start_folder(other) == str(other)  # a folder
    image = other / "a.fits"
    image.write_bytes(b"")
    assert settings.start_folder(image) == str(other)  # a file: its folder
    assert settings.start_folder(tmp_path / "missing" / "a.fits") == str(space.resolve())


def test_results_are_collected_per_target_under_the_workspace(tmp_path):
    space = tmp_path / "작업장"
    space.mkdir()
    settings.set_workspace(space)
    assert settings.default_output_folder(tmp_path / "M51 은하") == space.resolve() / "astrokit_output" / "M51 은하"
    assert settings.default_output_folder(tmp_path / "M31") != settings.default_output_folder(tmp_path / "M51 은하")


def touch(folder: Path, *names):
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for n in names:
        write_fits(folder / n, [[0, 0], [0, 0]])
        out.append(folder / n)
    return out


def test_the_pipeline_panel_suggests_the_output_folder_in_the_workspace(qapp, tmp_path):
    space = tmp_path / "작업장"
    space.mkdir()
    lights = touch(tmp_path / "촬영" / "M51", "Light_1.fits", "Light_2.fits")
    panel = PipelinePanel()
    panel.lists["light"].add_paths(lights)
    assert Path(panel.folder_edit.text()) == tmp_path / "촬영" / "M51" / "astrokit_output"  # no workspace yet
    panel.lists["light"].clear_all()
    panel.folder_edit.setText("")
    settings.set_workspace(space)
    panel.lists["light"].add_paths(lights)
    assert Path(panel.folder_edit.text()) == space.resolve() / "astrokit_output" / "M51"


def test_file_dialogs_open_in_the_workspace(qapp, tmp_path, monkeypatch):
    space = tmp_path / "작업장"
    space.mkdir()
    settings.set_workspace(space)
    starts = []
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: (starts.append(a[2]), ([], ""))[1])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (starts.append(a[2]), ("", ""))[1])
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: (starts.append(a[2]), "")[1])
    panel = PipelinePanel()
    panel.lists["light"]._choose_files()
    panel.lists["dark"]._choose_folder()
    panel._choose_output_folder()
    panel._choose_master("dark")
    panel._classify_folder()
    window = ViewerWindow()
    window.choose_file()
    LibraryPanel(store=tmp_path / "lib.json")._choose_files()
    assert starts == [str(space.resolve())] * 7


def test_the_next_dialog_opens_where_the_last_files_came_from(qapp, tmp_path, monkeypatch):
    space = tmp_path / "작업장"
    space.mkdir()
    settings.set_workspace(space)
    frames = touch(tmp_path / "밤 1", "Light_1.fits")
    starts = []
    answers = iter([([str(frames[0])], ""), ([], "")])
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: (starts.append(a[2]), next(answers))[1])
    panel = PipelinePanel()
    panel.lists["light"]._choose_files()
    panel.lists["light"]._choose_files()
    assert starts == [str(space.resolve()), str(tmp_path / "밤 1")]


def test_the_file_menu_sets_shows_and_clears_the_workspace(qapp, tmp_path, monkeypatch):
    window = ViewerWindow()
    assert window.menuBar().actions()[0].menu().actions()[0] is window.open_action
    texts = [a.text() for a in window.menuBar().actions()[0].menu().actions() if not a.isSeparator()]
    assert texts == ["열기…", "다른 형식으로 저장…", "새 작업 탭", "탭 이름 바꾸기…", "탭 닫기", "작업 폴더 설정…", "작업 폴더 열기", "작업 폴더 해제", "종료"]
    assert "설정 안 됨" in window._workspace_label.text() and not window.workspace_open_action.isEnabled()
    space = tmp_path / "내 작업 공간"
    space.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(space))
    window.workspace_action.trigger()
    assert settings.workspace() == space.resolve() and str(space.resolve()) in window._workspace_label.text()
    assert window.workspace_open_action.isEnabled() and window.workspace_clear_action.isEnabled()
    window.workspace_clear_action.trigger()
    assert settings.workspace() is None and "설정 안 됨" in window._workspace_label.text()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: "")  # cancelled dialog: nothing changes
    window.workspace_action.trigger()
    assert settings.workspace() is None
    window2 = ViewerWindow()  # a new session shows the saved folder
    settings.set_workspace(space)
    window3 = ViewerWindow()
    assert str(space.resolve()) in window3._workspace_label.text() and window2 is not window3
