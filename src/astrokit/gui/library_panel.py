"""The image library: finished images (stack results, background-extraction results, files added by hand).

It is remembered between sessions. Panels that process images (background extraction) work on the image
selected here; double-clicking an entry asks the viewer to show it.
"""

from __future__ import annotations

import json
from pathlib import Path

from astrokit import settings as app_settings
from astrokit.gui.dragdrop import pack_paths

from PySide6.QtCore import QItemSelectionModel, QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

FITS_SUFFIXES = {".fits", ".fit", ".fts", ".fz"}
FITS_FILTER = "FITS 이미지 (*.fits *.fit *.fts *.fz);;모든 파일 (*)"


def default_store() -> Path:
    """Where the library is remembered (see `astrokit.settings.data_dir`)."""
    return app_settings.data_dir() / "image_library.json"


def _exec_menu(menu: QMenu, position):
    """Show a menu and return the chosen action (a function of its own so tests can answer the menu without a mouse)."""
    return menu.exec(position)


class _ImageList(QListWidget):
    """The list of images: several can be selected, dragging them out carries their files (see `dragdrop`), and the
    Delete key asks for the selected ones to be removed from the list."""

    deletePressed = Signal()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Delete and self.selectedItems():
            self.deletePressed.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def mimeData(self, items):
        return pack_paths(item.data(Qt.ItemDataRole.UserRole) for item in items)


class LibraryPanel(QWidget):
    openRequested = Signal(str)  # an entry was double-clicked (or "open" chosen in the menu)
    openInNewTabRequested = Signal(list)  # paths to open, each in a tab of its own
    exportRequested = Signal(list)  # paths to save in another format
    selectionChanged = Signal()  # the selected images (or whether there are any) changed
    libraryChanged = Signal()  # entries were added or removed

    def __init__(self, parent: QWidget | None = None, store: Path | None = None, remember: bool = True):
        """remember=False keeps the list in memory only: a work tab's library is saved with the tab's session."""
        super().__init__(parent)
        self._store = (default_store() if store is None else Path(store)) if remember else None
        self._locked = False
        self.title = QLabel()
        self.list = _ImageList()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)  # click, Shift+click, Ctrl+click, drag a box
        self.list.setDragEnabled(True)
        self.list.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._context_menu)
        self.list.deletePressed.connect(self.remove_selected)
        self.list.setMinimumHeight(120)
        self.list.itemDoubleClicked.connect(lambda item: self.openRequested.emit(item.data(Qt.ItemDataRole.UserRole)))
        self.list.itemSelectionChanged.connect(self.selectionChanged)
        self.add_button = QPushButton("추가…")
        self.add_button.setToolTip("이미지 파일을 라이브러리에 직접 넣습니다. 합성 결과와 배경 추출 결과는 자동으로 들어옵니다")
        self.add_button.clicked.connect(self._choose_files)
        self.remove_button = QPushButton("목록에서 제거")
        self.remove_button.setToolTip("라이브러리 목록에서만 뺍니다. 파일은 지우지 않습니다")
        self.remove_button.clicked.connect(self.remove_selected)
        buttons = QHBoxLayout()
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.remove_button)
        hint = QLabel("선택한 이미지가 배경 추출 등의 대상입니다 (Shift·Ctrl 클릭으로 여러 개 선택하면 일괄 처리). "
                      "더블클릭하면 뷰어에 열리고, 오른쪽 클릭하거나 아래 탭 줄로 끌어다 놓으면 새 탭에서 열립니다.")
        hint.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.title)
        layout.addWidget(self.list, 1)
        layout.addLayout(buttons)
        layout.addWidget(hint)
        self._load()
        self._refresh_title()

    def images(self) -> list[Path]:
        return [Path(self.list.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(self.list.count())]

    def selected_paths(self) -> list[Path]:
        """The selected images in list order (not in the order they were clicked)."""
        rows = sorted(self.list.row(item) for item in self.list.selectedItems())
        return [Path(self.list.item(row).data(Qt.ItemDataRole.UserRole)) for row in rows]

    def selected_path(self) -> Path | None:
        """The one image to work on: the clicked one if it is selected, else the first selected; None without selection."""
        current = self.list.currentItem()
        if current is not None and current.isSelected():
            return Path(current.data(Qt.ItemDataRole.UserRole))
        paths = self.selected_paths()
        return paths[0] if paths else None

    def add_image(self, path, select: bool = True) -> bool:
        """Put an image into the library (once) and select it; returns False for files that are not FITS images."""
        path = Path(path)
        if path.suffix.lower() not in FITS_SUFFIXES:
            return False
        if path not in self.images():
            self.list.addItem(path.name)
            item = self.list.item(self.list.count() - 1)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setToolTip(str(path))
            self._changed()
        if select:
            self.list.setCurrentRow(self.images().index(path), QItemSelectionModel.SelectionFlag.ClearAndSelect)
        return True

    def remove_selected(self) -> None:
        rows = sorted(self.list.row(item) for item in self.list.selectedItems())
        for item in self.list.selectedItems():
            self.list.takeItem(self.list.row(item))
        if rows and self.list.count():  # the neighbour of what was removed takes over the selection
            self.list.setCurrentRow(min(rows[0], self.list.count() - 1), QItemSelectionModel.SelectionFlag.ClearAndSelect)
        self._changed()

    def _context_menu(self, position) -> None:
        item = self.list.itemAt(position)
        if item is None:
            return
        if not item.isSelected():  # a right click on an image that is not selected works on that image alone
            self.list.clearSelection()
            item.setSelected(True)
            self.list.setCurrentItem(item)
        paths = [str(p) for p in self.selected_paths()]
        many = len(paths) > 1
        menu = QMenu(self)
        actions = {
            "open": menu.addAction("열기 (지금 탭)" if not many else "열기 (지금 탭, 첫 번째 이미지)"),
            "tab": menu.addAction("새 탭에서 열기" if not many else f"새 탭에서 열기 ({len(paths)}개, 각각 다른 탭)"),
            "save": menu.addAction("다른 형식으로 저장…" if not many else f"다른 형식으로 저장… ({len(paths)}개)"),
        }
        menu.addSeparator()
        actions["folder"] = menu.addAction("파일이 있는 폴더 열기")
        actions["remove"] = menu.addAction("목록에서 제거" if not many else f"목록에서 제거 ({len(paths)}개)")
        actions["folder"].setEnabled(not many)
        for key in ("open", "tab", "save"):
            actions[key].setEnabled(not self._locked)
        chosen = _exec_menu(menu, self.list.viewport().mapToGlobal(position))
        if chosen is actions["open"]:
            self.openRequested.emit(paths[0])
        elif chosen is actions["tab"]:
            self.openInNewTabRequested.emit(paths)
        elif chosen is actions["save"]:
            self.exportRequested.emit(paths)
        elif chosen is actions["folder"]:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(paths[0]).parent)))
        elif chosen is actions["remove"]:
            self.remove_selected()

    def set_locked(self, locked: bool) -> None:
        """No selecting or editing while a job works on the selected image."""
        self._locked = locked
        for widget in (self.list, self.add_button, self.remove_button):
            widget.setEnabled(not locked)

    def _choose_files(self) -> None:
        start = app_settings.start_folder(self.selected_path())
        names, _ = QFileDialog.getOpenFileNames(self, "라이브러리에 넣을 이미지", start, FITS_FILTER)
        for name in names:
            self.add_image(name)

    def _changed(self) -> None:
        self._refresh_title()
        self._save()
        self.libraryChanged.emit()
        self.selectionChanged.emit()

    def _refresh_title(self) -> None:
        self.title.setText(f"이미지 라이브러리 ({self.list.count()})")

    def set_images(self, paths) -> None:
        """Replace the list (files that no longer exist are left out)."""
        self.list.clear()
        for path in paths:
            if Path(path).is_file():
                self.add_image(path, select=False)
        self._changed()

    def _load(self) -> None:
        if self._store is None:
            return
        try:
            names = json.loads(self._store.read_text(encoding="utf-8")).get("images", [])
        except (OSError, ValueError, AttributeError):
            return
        for name in names:
            if isinstance(name, str) and Path(name).is_file():
                self.add_image(name, select=False)

    def _save(self) -> None:
        if self._store is None:
            return
        try:
            self._store.parent.mkdir(parents=True, exist_ok=True)
            self._store.write_text(json.dumps({"images": [str(p) for p in self.images()]}, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
        except OSError:
            pass  # remembering the list is a convenience
