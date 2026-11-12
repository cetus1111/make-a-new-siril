"""Work tabs: several images can be processed side by side, each in a tab of its own.

A tab holds one complete working context (its frame lists, settings, output folder and log, in a
`PipelinePanel`) and the image it last showed. The tab bar sits under the image; this module has the bar
and the naming rules, `ViewerWindow` owns the tabs.

A tab is named after the folder its data came from, as soon as frames are added to it; a tab without data
is called 새탭1, 새탭2, ... The user can rename any tab, after which the name stays as typed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QMenu, QTabBar, QToolButton, QWidget

BLANK_NAME = "새탭"
TAB_MAX_WIDTH = 230  # a lone tab is long ...
TAB_MIN_WIDTH = 64  # ... and tabs shrink as more are added, down to this
CLOSE_BUTTON_STYLE = (
    "QToolButton { border: none; background: transparent; color: #9a9a9a; font-size: 16px; padding: 0 3px; }"
    "QToolButton:hover, QToolButton:pressed { border: none; background: transparent; color: #9a9a9a; }"
)
# folder names that only say what kind of frames are inside; the target's name is the folder above them
GENERIC_FOLDERS = {
    "light", "lights", "dark", "darks", "flat", "flats", "bias", "biases", "offset", "offsets", "darkflat", "darkflats",
    "raw", "fits", "data", "images", "frames", "calibrated", "registered",
    "라이트", "다크", "플랫", "바이어스", "원본", "사진",
}


@dataclass
class WorkTab:
    panel: object  # the tab's PipelinePanel (frame lists, settings, output, log)
    name: str
    auto_named: bool = True  # False once the user has typed a name
    named_from_data: bool = False  # True once the name was taken from the folder the frames came from
    image: Path | None = None  # the image this tab was showing in the viewer
    library: object = None  # the tab's own image library
    background: object = None  # the tab's own background / colour panel
    denoise: object = None  # the tab's own noise-reduction panel
    view: dict | None = None  # how the tab shows its image: stretch, linked channels, zoom ... (None: the defaults)


def blank_name(taken: Iterable[str]) -> str:
    """새탭1, 새탭2, ...: the smallest number not used by a tab yet."""
    used = set(taken)
    number = 1
    while f"{BLANK_NAME}{number}" in used:
        number += 1
    return f"{BLANK_NAME}{number}"


def unique_name(name: str, taken: Iterable[str]) -> str:
    """`name`, or `name (2)`, `name (3)`, ... when another tab already has it."""
    used = set(taken)
    if name not in used:
        return name
    base = re.sub(r" \(\d+\)$", "", name)
    number = 2
    while f"{base} ({number})" in used:
        number += 1
    return f"{base} ({number})"


def suggest_tab_name(paths: Iterable[str | Path]) -> str | None:
    """The name of the folder the frames were taken from, or None without frames.

    A folder that only names a kind of frame (Light, Dark, ...) stands for the folder above it:
    `M51/Light/*.fits` gives "M51".
    """
    first = next(iter(paths), None)
    if first is None:
        return None
    folder = Path(first).parent
    while folder.name.lower() in GENERIC_FOLDERS and folder.parent != folder:
        folder = folder.parent
    return folder.name or folder.drive or str(folder)


class _TabBar(QTabBar):
    renameRequested = Signal(int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.available_width = 0  # the room the tabs share (set by the owner); 0 until it is known
        self.setElideMode(Qt.TextElideMode.ElideRight)  # a long name is cut with "..." when its tab is narrow

    def tab_width(self) -> int:
        """Every tab gets the same share of the room: long with one tab, shorter with each tab added."""
        if self.available_width <= 0 or self.count() == 0:
            return TAB_MAX_WIDTH
        return max(TAB_MIN_WIDTH, min(TAB_MAX_WIDTH, self.available_width // self.count()))

    def tabSizeHint(self, index: int) -> QSize:
        return QSize(self.tab_width(), super().tabSizeHint(index).height())

    def minimumTabSizeHint(self, index: int) -> QSize:
        return QSize(TAB_MIN_WIDTH, super().minimumTabSizeHint(index).height())

    def relayout(self) -> None:
        """Qt measures the tabs again only when something about them changes; nudge it after a width change."""
        self.updateGeometry()
        self.setExpanding(True)  # changing this makes Qt discard its cached tab layout; the end state is the original
        self.setExpanding(False)

    def mouseDoubleClickEvent(self, event) -> None:
        index = self.tabAt(event.position().toPoint())
        if index >= 0:
            self.renameRequested.emit(index)
        else:
            super().mouseDoubleClickEvent(event)


class WorkTabBar(QWidget):
    """The tab bar under the image: tabs that can be renamed (double-click or right-click), moved and closed,
    and a button for a new tab."""

    currentChanged = Signal(int)
    newRequested = Signal()
    renameRequested = Signal(int)
    closeRequested = Signal(int)
    tabMoved = Signal(int, int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.bar = _TabBar()
        self.bar.setShape(QTabBar.Shape.RoundedSouth)
        self.bar.setMovable(True)
        self.bar.setExpanding(False)
        self.bar.setDrawBase(False)
        self.bar.setUsesScrollButtons(True)
        self.bar.setTabsClosable(False)  # the close buttons are our own: plain grey, with no hover or selection colour
        self.bar.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.add_button = QToolButton()
        self.add_button.setText("＋")
        self.add_button.setToolTip("새 작업 탭 (Ctrl+T)")
        self.add_button.setAutoRaise(True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(2)
        layout.addWidget(self.bar)
        layout.addWidget(self.add_button)
        layout.addStretch(1)
        self.bar.currentChanged.connect(self.currentChanged)
        self.bar.tabMoved.connect(self.tabMoved)
        self.bar.renameRequested.connect(self.renameRequested)
        self.bar.customContextMenuRequested.connect(self._context_menu)
        self.add_button.clicked.connect(self.newRequested)

    # -- the tabs ---------------------------------------------------------------------------------------

    def add_tab(self, name: str) -> int:
        index = self.bar.addTab(name)
        self.bar.setTabToolTip(index, "더블클릭하거나 오른쪽 클릭해 이름을 바꿉니다")
        button = QToolButton()
        button.setText("×")
        button.setToolTip("탭 닫기 (Ctrl+W)")
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setStyleSheet(CLOSE_BUTTON_STYLE)
        button.clicked.connect(lambda _checked=False, b=button: self._close_clicked(b))
        self.bar.setTabButton(index, QTabBar.ButtonPosition.RightSide, button)
        self._sync_closable()
        return index

    def remove_tab(self, index: int) -> None:
        self.bar.removeTab(index)
        self._sync_closable()

    def set_name(self, index: int, name: str) -> None:
        self.bar.setTabText(index, name)

    def names(self) -> list[str]:
        return [self.bar.tabText(i) for i in range(self.bar.count())]

    def count(self) -> int:
        return self.bar.count()

    def current(self) -> int:
        return self.bar.currentIndex()

    def set_current(self, index: int) -> None:
        self.bar.setCurrentIndex(index)

    def closable(self) -> bool:
        return self.bar.count() > 1

    def _sync_closable(self) -> None:
        """The last tab stays (there is always a place to work), so a lone tab shows no close button."""
        for i in range(self.bar.count()):
            button = self.bar.tabButton(i, QTabBar.ButtonPosition.RightSide)
            if button is not None:
                button.setVisible(self.closable())
        self._fit_tabs()

    def _close_clicked(self, button) -> None:
        for i in range(self.bar.count()):
            if self.bar.tabButton(i, QTabBar.ButtonPosition.RightSide) is button:
                self.closeRequested.emit(i)
                return

    def _fit_tabs(self) -> None:
        room = self.width() - self.add_button.sizeHint().width() - 24
        self.bar.available_width = max(0, room)
        # the bar is exactly as wide as its tabs (so the "+" button sits right after them) and, being given that
        # much room, Qt uses the tab sizes asked for instead of squeezing the tabs to their minimum
        self.bar.setFixedWidth(self.bar.tab_width() * self.bar.count() + 4)
        self.bar.relayout()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit_tabs()

    def _context_menu(self, position: QPoint) -> None:
        index = self.bar.tabAt(position)
        menu = QMenu(self)
        new = menu.addAction("새 탭")
        rename = menu.addAction("이름 바꾸기…")
        close = menu.addAction("탭 닫기")
        rename.setEnabled(index >= 0)
        close.setEnabled(index >= 0 and self.bar.count() > 1)
        chosen = menu.exec(self.bar.mapToGlobal(position))
        if chosen is new:
            self.newRequested.emit()
        elif chosen is rename:
            self.renameRequested.emit(index)
        elif chosen is close:
            self.closeRequested.emit(index)
