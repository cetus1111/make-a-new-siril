import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from test_pipeline_panel import touch  # noqa: E402

from astrokit.gui.library_panel import LibraryPanel, default_store  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


def test_images_go_into_the_library_once_and_the_new_one_is_selected(qapp, tmp_path):
    library = LibraryPanel(store=tmp_path / "library.json")
    first, second = touch(tmp_path / "out", "stack.fits", "other.fits")
    changes = []
    library.selectionChanged.connect(lambda: changes.append(library.selected_path()))
    assert library.add_image(first) and library.add_image(second) and library.add_image(first)
    assert library.images() == [first, second] and library.selected_path() == first
    assert "(2)" in library.title.text() and changes
    assert not library.add_image(tmp_path / "notes.txt") and len(library.images()) == 2


def test_the_library_is_remembered_between_sessions_and_forgets_missing_files(qapp, tmp_path):
    store = tmp_path / "library.json"
    kept, gone = touch(tmp_path / "out", "a.fits", "b.fits")
    library = LibraryPanel(store=store)
    library.add_image(kept)
    library.add_image(gone)
    assert json.loads(store.read_text(encoding="utf-8"))["images"] == [str(kept), str(gone)]
    gone.unlink()
    again = LibraryPanel(store=store)
    assert again.images() == [kept] and again.selected_path() is None
    store.write_text("not json", encoding="utf-8")
    assert LibraryPanel(store=store).images() == []  # a damaged file never stops the panel from opening
    again.remove_selected()  # nothing selected: nothing happens
    assert again.images() == [kept]


def test_removing_an_entry_only_forgets_it(qapp, tmp_path):
    library = LibraryPanel(store=tmp_path / "library.json")
    image = touch(tmp_path / "out", "stack.fits")[0]
    library.add_image(image)
    library.remove_selected()
    assert library.images() == [] and image.exists() and library.selected_path() is None
    assert json.loads((tmp_path / "library.json").read_text(encoding="utf-8"))["images"] == []


def test_double_clicking_asks_to_open_and_a_running_job_locks_the_list(qapp, tmp_path):
    library = LibraryPanel(store=tmp_path / "library.json")
    image = touch(tmp_path / "out", "stack.fits")[0]
    library.add_image(image)
    asked = []
    library.openRequested.connect(asked.append)
    library.list.itemDoubleClicked.emit(library.list.item(0))
    assert asked == [str(image)]
    library.set_locked(True)
    assert not library.list.isEnabled() and not library.add_button.isEnabled() and not library.remove_button.isEnabled()
    library.set_locked(False)
    assert library.list.isEnabled() and library.add_button.isEnabled()


def test_the_default_store_is_a_per_user_file_that_tests_redirect(qapp):
    assert default_store().name == "image_library.json" and "astrokit_test_data_" in str(default_store())
