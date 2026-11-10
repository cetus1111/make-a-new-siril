"""The image library: finished images (stack results, background-extraction results, files added by hand).

It is remembered between sessions. Panels that process images (background extraction) work on the image
selected here; double-clicking an entry asks the viewer to show it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

FITS_SUFFIXES = {".fits", ".fit", ".fts", ".fz"}
FITS_FILTER = "FITS 이미지 (*.fits *.fit *.fts *.fz);;모든 파일 (*)"


def default_store() -> Path:
    """Where the library is remembered (ASTROKIT_DATA_DIR overrides the per-user application data folder)."""
    base = os.environ.get("ASTROKIT_DATA_DIR") or (Path(os.environ.get("APPDATA") or Path.home()) / "Astrokit")
    return Path(base) / "image_library.json"


class LibraryPanel(QWidget):
    openRequested = Signal(str)  # an entry was double-clicked
    selectionChanged = Signal()  # the selected image (or whether there is one) changed
    libraryChanged = Signal()  # entries were added or removed

    def __init__(self, parent: QWidget | None = None, store: Path | None = None):
        super().__init__(parent)
        self._store = default_store() if store is None else Path(store)
        self.title = QLabel()
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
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
        hint = QLabel("선택한 이미지가 배경 추출 등의 대상입니다. 더블클릭하면 뷰어에 열립니다.")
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

    def selected_path(self) -> Path | None:
        items = self.list.selectedItems()
        return Path(items[0].data(Qt.ItemDataRole.UserRole)) if items else None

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
            self.list.setCurrentRow(self.images().index(path))
        return True

    def remove_selected(self) -> None:
        for item in self.list.selectedItems():
            self.list.takeItem(self.list.row(item))
        self._changed()

    def set_locked(self, locked: bool) -> None:
        """No selecting or editing while a job works on the selected image."""
        for widget in (self.list, self.add_button, self.remove_button):
            widget.setEnabled(not locked)

    def _choose_files(self) -> None:
        start = str(self.selected_path().parent) if self.selected_path() else ""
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

    def _load(self) -> None:
        try:
            names = json.loads(self._store.read_text(encoding="utf-8")).get("images", [])
        except (OSError, ValueError, AttributeError):
            return
        for name in names:
            if isinstance(name, str) and Path(name).is_file():
                self.add_image(name, select=False)

    def _save(self) -> None:
        try:
            self._store.parent.mkdir(parents=True, exist_ok=True)
            self._store.write_text(json.dumps({"images": [str(p) for p in self.images()]}, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
        except OSError:
            pass  # remembering the list is a convenience
