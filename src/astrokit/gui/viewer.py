"""FITS viewer window: stretch controls, histogram, header table, pixel readout."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from astropy.io import fits
from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDockWidget,
    QFileDialog,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSlider,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from astrokit import export
from astrokit import settings as app_settings
from astrokit.gui import display
from astrokit.gui.canvas import ImageCanvas
from astrokit.gui.colour_panel import ColourPanel
from astrokit.gui.sharpen_panel import SharpenPanel
from astrokit.gui.solar_panel import SolarPanel
from astrokit.gui.denoise_panel import DenoisePanel
from astrokit.gui.export_dialog import ExportDialog
from astrokit.gui.background_panel import BackgroundPanel
from astrokit.gui.library_panel import LibraryPanel
from astrokit.gui.pipeline_panel import PipelinePanel
from astrokit.gui.work_tabs import WorkTab, WorkTabBar, blank_name, suggest_tab_name, unique_name
from astrokit.gui.wheel import block_wheel
from astrokit.io import frame_count, frame_name, frame_ref, is_ser, read_fits
from astrokit.io.sources import close_readers

FITS_FILTER = "FITS·SER (*.fits *.fit *.fts *.fz *.ser);;FITS 이미지 (*.fits *.fit *.fts *.fz);;SER 동영상 (*.ser);;모든 파일 (*)"
MODE_LABELS = {"auto": "자동 (STF)", "linear": "선형", "asinh": "asinh"}
_CHANNEL_COLORS = [(220, 220, 220)]
_RGB_COLORS = [(230, 80, 80), (80, 200, 80), (90, 130, 240)]
ASINH_DEFAULT = 50.0


class HistogramPanel(pg.PlotWidget):
    """Log-scaled histogram with a draggable black/white range."""

    rangeChanged = Signal(float, float)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, background=(24, 24, 24))
        self.setMinimumHeight(150)
        self.hideAxis("left")
        self.setMenuEnabled(False)
        self.setMouseEnabled(False, False)
        self.getPlotItem().hideButtons()
        self._region = pg.LinearRegionItem(values=(0.0, 1.0), orientation="vertical", brush=(255, 255, 255, 35))
        self._region.setZValue(10)
        self.addItem(self._region)
        self._region.sigRegionChanged.connect(self._moved)
        self._curves: list = []
        self._silent = False

    def set_data(self, edges: np.ndarray, counts: list[np.ndarray]) -> None:
        for curve in self._curves:
            self.removeItem(curve)
        colors = _RGB_COLORS if len(counts) == 3 else _CHANNEL_COLORS
        self._curves = [
            self.plot(edges, np.log10(c + 1.0), stepMode="center", pen=pg.mkPen(color, width=1.5))
            for c, color in zip(counts, colors)
        ]
        self.setXRange(float(edges[0]), float(edges[-1]), padding=0.0)

    def clear(self) -> None:
        for curve in self._curves:
            self.removeItem(curve)
        self._curves = []

    def set_range(self, black: float, white: float) -> None:
        self._silent = True
        self._region.setRegion((black, white))
        self._silent = False

    def region(self) -> tuple[float, float]:
        low, high = self._region.getRegion()
        return float(low), float(high)

    def _moved(self) -> None:
        if not self._silent:
            self.rangeChanged.emit(*self.region())


class HeaderPanel(QWidget):
    """FITS header cards with a text filter."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("키워드·값 검색")
        self.filter.setClearButtonEnabled(True)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["키워드", "값", "설명"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(1, 150)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.filter)
        layout.addWidget(self.table)
        self.filter.textChanged.connect(self._apply_filter)

    def set_header(self, header) -> None:
        cards = list(header.cards)
        self.table.setRowCount(len(cards))
        for row, card in enumerate(cards):
            for column, text in enumerate((card.keyword, str(card.value), card.comment)):
                self.table.setItem(row, column, QTableWidgetItem(text))
        self._apply_filter(self.filter.text())

    def _apply_filter(self, text: str) -> None:
        needle = text.strip().lower()
        for row in range(self.table.rowCount()):
            cells = (self.table.item(row, c) for c in range(3))
            self.table.setRowHidden(row, bool(needle) and not any(needle in item.text().lower() for item in cells if item))


def _format_value(value) -> str:
    return str(int(value)) if np.issubdtype(type(value), np.integer) else f"{float(value):.6g}"


EMPTY_HINT = "파일을 열거나 여기로 끌어다 놓으세요"
DEFAULT_SIZE = (1280, 860)


def _scrolling(widget: QWidget) -> QScrollArea:
    """`widget` in a scroll area. A tall panel (the background settings are 700 pixels tall) would otherwise set the minimum
    height of the whole window, so that on a small screen or a window that is not maximized the bottom of the window,
    with the work tabs and the status bar, ends up below the screen. Scrolled, the panel adapts to the room it gets."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    area.setWidget(widget)
    return area


def fitted_size(width: int, height: int) -> tuple[int, int]:
    """The wanted window size, made smaller if the screen's usable area (the screen minus the taskbar) cannot hold it."""
    screen = QGuiApplication.primaryScreen()
    if screen is None:
        return width, height
    area = screen.availableGeometry()
    return min(width, int(area.width() * 0.96)), min(height, int(area.height() * 0.94))


class ViewerWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Astrokit 뷰어")
        self.resize(*fitted_size(*DEFAULT_SIZE))
        self.setAcceptDrops(True)
        self.canvas = ImageCanvas()
        self.canvas.set_placeholder(EMPTY_HINT)  # an empty tab shows this in the middle of the image area
        self.work_bar = WorkTabBar()  # the work tabs sit under the image
        centre = QWidget()
        centre_layout = QVBoxLayout(centre)
        centre_layout.setContentsMargins(0, 0, 0, 0)
        centre_layout.setSpacing(0)
        centre_layout.addWidget(self.canvas, 1)
        centre_layout.addWidget(self.work_bar)
        self.setCentralWidget(centre)
        self._tabs: list[WorkTab] = []
        self._shown_tab: WorkTab | None = None  # the tab whose panel and image are on screen
        self._restoring = False  # True while the last session's tabs are being put back (nothing is saved then)

        self._image: np.ndarray | None = None
        self._header = None
        self._stats: display.Stats | None = None
        self._path: Path | None = None
        self._mode = "auto"
        self._manual: tuple[float, float] | None = None
        self._beta = ASINH_DEFAULT
        self._target = display.TARGET_BACKGROUND
        self._linked = True
        self._flip = True
        self._ser_frame: int | None = None  # the frame of the open SER video that is on screen

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self._render)

        self._build_actions()
        self._build_toolbar()
        self._build_docks()
        self._build_status()
        self.canvas.hovered.connect(self._show_hover)
        self.canvas.pointAdded.connect(self._on_point_added)
        self.canvas.pointMoved.connect(self._on_point_moved)
        self.canvas.pointRemoved.connect(lambda i: self.background_panel.grid_remove(i))
        self.canvas.pointToggled.connect(lambda i: self.background_panel.grid_toggle(i))
        self.canvas.viewChanged.connect(self._show_zoom)
        self._sync_strength()
        self._refresh_workspace()
        self._connect_work_bar()
        self._restore_session()

    def _build_actions(self) -> None:
        self.open_action = QAction("열기…", self)
        self.open_action.setShortcut(QKeySequence.StandardKey.Open)
        self.open_action.triggered.connect(self.choose_file)
        self.export_action = QAction("다른 형식으로 저장…", self)
        self.export_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.export_action.setStatusTip("지금 보고 있는 이미지를 PNG·TIFF·JPEG·FITS로 저장합니다 (8·16비트 정수, 32비트 실수)")
        self.export_action.setEnabled(False)
        self.export_action.triggered.connect(self.export_current)
        self.fit_action = QAction("창에 맞춤", self)
        self.fit_action.triggered.connect(self.canvas.fit_to_window)
        self.actual_action = QAction("100%", self)
        self.actual_action.triggered.connect(self.canvas.actual_size)
        self.quit_action = QAction("종료", self)
        self.quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        self.quit_action.triggered.connect(self.close)

    def _build_toolbar(self) -> None:
        file_menu = self.menuBar().addMenu("파일")
        file_menu.addAction(self.open_action)
        file_menu.addAction(self.export_action)
        file_menu.addSeparator()
        self.new_tab_action = QAction("새 작업 탭", self)
        self.new_tab_action.setShortcut(QKeySequence("Ctrl+T"))
        self.new_tab_action.setStatusTip("다른 이미지를 따로 보정할 수 있도록 작업 탭을 하나 더 만듭니다")
        self.new_tab_action.triggered.connect(lambda: self.new_tab())
        self.rename_tab_action = QAction("탭 이름 바꾸기…", self)
        self.rename_tab_action.setShortcut(QKeySequence("F2"))
        self.rename_tab_action.setStatusTip("지금 탭의 이름을 바꿉니다 (탭을 더블클릭해도 됩니다)")
        self.rename_tab_action.triggered.connect(lambda: self.rename_tab(self.work_bar.current()))
        self.close_tab_action = QAction("탭 닫기", self)
        self.close_tab_action.setShortcut(QKeySequence("Ctrl+W"))
        self.close_tab_action.setStatusTip("지금 작업 탭을 닫습니다 (마지막 탭은 닫을 수 없습니다)")
        self.close_tab_action.triggered.connect(lambda: self.close_tab(self.work_bar.current()))
        for action in (self.new_tab_action, self.rename_tab_action, self.close_tab_action):
            file_menu.addAction(action)
        file_menu.addSeparator()
        self.workspace_action = QAction("작업 폴더 설정…", self)
        self.workspace_action.setStatusTip("파일 선택 창이 처음 열리는 폴더이자, 결과가 저장되는 기본 위치를 정합니다")
        self.workspace_action.triggered.connect(self.choose_workspace)
        self.workspace_open_action = QAction("작업 폴더 열기", self)
        self.workspace_open_action.setStatusTip("작업 폴더를 파일 탐색기로 엽니다")
        self.workspace_open_action.triggered.connect(self.open_workspace)
        self.workspace_clear_action = QAction("작업 폴더 해제", self)
        self.workspace_clear_action.setStatusTip("작업 폴더 설정을 없앱니다 (파일은 그대로입니다)")
        self.workspace_clear_action.triggered.connect(self.clear_workspace)
        for action in (self.workspace_action, self.workspace_open_action, self.workspace_clear_action):
            file_menu.addAction(action)
        file_menu.addSeparator()
        file_menu.addAction(self.quit_action)
        self.view_menu = self.menuBar().addMenu("보기")
        self.view_menu.addAction(self.fit_action)
        self.view_menu.addAction(self.actual_action)

        bar = self.addToolBar("도구")
        bar.setMovable(False)
        bar.addAction(self.open_action)
        bar.addSeparator()
        bar.addWidget(QLabel(" 스트레치 "))
        self.mode_box = QComboBox()
        for mode, label in MODE_LABELS.items():
            self.mode_box.addItem(label, mode)
        self.mode_box.currentIndexChanged.connect(self._on_mode)
        block_wheel(self.mode_box)
        bar.addWidget(self.mode_box)
        self.strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.strength_slider.setFixedWidth(130)
        self.strength_slider.valueChanged.connect(self._on_strength)
        bar.addWidget(self.strength_slider)
        self.strength_label = QLabel()
        self.strength_label.setMinimumWidth(90)
        bar.addWidget(self.strength_label)
        bar.addSeparator()
        self.linked_box = QCheckBox("채널 연동")
        self.linked_box.setChecked(True)
        self.linked_box.toggled.connect(self._on_linked)
        bar.addWidget(self.linked_box)
        self.flip_box = QCheckBox("세로 뒤집기")
        self.flip_box.setChecked(True)
        self.flip_box.setToolTip("FITS 규격은 첫 줄이 이미지 아래쪽입니다 (ROWORDER=TOP-DOWN 파일은 자동으로 해제)")
        self.flip_box.toggled.connect(self._on_flip)
        bar.addWidget(self.flip_box)
        bar.addSeparator()
        bar.addAction(self.fit_action)
        bar.addAction(self.actual_action)
        # a SER video is shown one frame at a time: this slider is only there while one is open
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setFixedWidth(170)
        self.frame_slider.setToolTip("SER 동영상의 프레임을 넘겨 봅니다")
        self.frame_slider.valueChanged.connect(self._on_frame)
        self.frame_label = QLabel()
        self.frame_label.setMinimumWidth(110)
        self._frame_widgets = [bar.addSeparator(), bar.addWidget(QLabel(" 프레임 ")), bar.addWidget(self.frame_slider),
                               bar.addWidget(self.frame_label)]
        for item in self._frame_widgets:
            item.setVisible(False)

    def _build_docks(self) -> None:
        self.histogram = HistogramPanel()
        self.histogram.rangeChanged.connect(self._on_range)
        self.histogram_dock = QDockWidget("히스토그램", self)
        self.histogram_dock.setWidget(self.histogram)
        self.header_panel = HeaderPanel()
        self.header_dock = QDockWidget("FITS 헤더", self)
        self.header_dock.setWidget(self.header_panel)
        for dock in (self.histogram_dock, self.header_dock):
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
            self.view_menu.addAction(dock.toggleViewAction())
        self.resizeDocks([self.histogram_dock], [330], Qt.Orientation.Horizontal)
        self.splitDockWidget(self.histogram_dock, self.header_dock, Qt.Orientation.Vertical)

        self.pipeline_stack = QStackedWidget()  # one PipelinePanel per work tab, the current tab's on top
        self.pipeline_dock = QDockWidget("보정·정렬·합성", self)
        self.pipeline_dock.setWidget(self.pipeline_stack)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.pipeline_dock)
        self.view_menu.addAction(self.pipeline_dock.toggleViewAction())
        self.resizeDocks([self.pipeline_dock], [390], Qt.Orientation.Horizontal)
        self._build_calibration_menu()
        self._build_solar_menu()
        self._build_background_menu()

    def _build_calibration_menu(self) -> None:
        """The 보정 menu runs the steps one at a time, like Siril, with the all-at-once run at the end."""
        menu = self.menuBar().addMenu("보정")
        entries = [
            ("bias", "마스터 바이어스 만들기", "바이어스 목록의 프레임을 합성해 master_bias.fits로 저장합니다"),
            ("dark", "마스터 다크 만들기", "다크 목록의 프레임을 합성해 master_dark.fits로 저장합니다"),
            ("flat", "마스터 플랫 만들기", "플랫 목록의 프레임을 합성해 master_flat.fits로 저장합니다 (마스터 바이어스가 지정돼 있으면 뺍니다)"),
            None,
            ("calibrate", "라이트 보정", "라이트에서 마스터 다크(또는 바이어스)를 빼고 마스터 플랫으로 나눠 calibrated 폴더에 저장하고 작업 프레임으로 넘깁니다"),
            ("register", "정렬", "작업 프레임(비어 있으면 라이트)을 별 기준으로 정렬해 registered 폴더에 저장하고 작업 프레임으로 넘깁니다"),
            ("stack", "합성", "작업 프레임(정렬된 프레임)을 합성해 결과 파일로 저장합니다"),
        ]
        self.step_actions: dict[str, QAction] = {}
        for entry in entries:
            if entry is None:
                menu.addSeparator()
                continue
            step, text, tip = entry
            action = QAction(text, self)
            action.setStatusTip(tip)
            action.setToolTip(tip)
            action.triggered.connect(lambda _checked=False, s=step: self._run_step(s))
            menu.addAction(action)
            self.step_actions[step] = action
        menu.addSeparator()
        self.all_action = QAction("한 번에 실행…", self)
        self.all_action.setStatusTip("마스터 만들기 → 보정·정렬·합성 → 저장을 중간 파일 없이 한 번에 실행합니다")
        self.all_action.triggered.connect(self._run_all)
        self.cancel_action = QAction("작업 취소", self)
        self.cancel_action.setEnabled(False)
        self.cancel_action.triggered.connect(self._cancel_pipeline)
        menu.addAction(self.all_action)
        menu.addSeparator()
        menu.addAction(self.cancel_action)

    def _build_solar_menu(self) -> None:
        """Solar videos are aligned by the Sun and averaged: a panel and a menu of their own right after the stars' work."""
        self.solar_stack = QStackedWidget()  # every work tab has its own solar frames and settings
        self.solar_dock = QDockWidget("태양 합성", self)
        self.solar_dock.setWidget(_scrolling(self.solar_stack))
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.solar_dock)
        self.tabifyDockWidget(self.pipeline_dock, self.solar_dock)
        self.pipeline_dock.raise_()
        self.view_menu.addAction(self.solar_dock.toggleViewAction())
        self.solar_menu = self.menuBar().addMenu("태양 합성")
        self.solar_run_action = QAction("태양 프레임 합성", self)
        self.solar_run_action.setStatusTip("SER 동영상(또는 FITS)의 프레임을 태양을 기준으로 정렬하고 평균 내어 저장합니다 (전체 원반 또는 부분 원반)")
        self.solar_run_action.triggered.connect(self._run_solar)
        self.solar_cancel_action = QAction("작업 취소", self)
        self.solar_cancel_action.setEnabled(False)
        self.solar_cancel_action.triggered.connect(self._cancel_solar)
        self.solar_menu.addAction(self.solar_run_action)
        self.solar_menu.addSeparator()
        self.solar_menu.addAction(self.solar_cancel_action)

    def _run_solar(self) -> None:
        self.solar_dock.show()
        self.solar_dock.raise_()
        self.solar_panel.run()

    def _cancel_solar(self) -> None:
        for tab in self._tabs:
            if tab.solar.running:
                tab.solar.cancel()

    def _build_background_menu(self) -> None:
        """The 배경 추출 menu works on the image library: results pile up there and any of them can be cleaned."""
        # the image library is its own panel, on the right beside the FITS header; the settings stay on the left
        self.library_stack = QStackedWidget()  # every work tab has its own library, the current tab's on top
        self.library_dock = QDockWidget("라이브러리", self)
        self.library_dock.setWidget(self.library_stack)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.library_dock)
        self.tabifyDockWidget(self.header_dock, self.library_dock)
        self.header_dock.raise_()
        self.view_menu.addAction(self.library_dock.toggleViewAction())

        self.background_stack = QStackedWidget()  # ... and its own background-extraction settings
        self.background_dock = QDockWidget("배경 추출", self)
        self.background_dock.setWidget(_scrolling(self.background_stack))
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.background_dock)
        self.tabifyDockWidget(self.solar_dock, self.background_dock)
        self.pipeline_dock.raise_()
        self.view_menu.addAction(self.background_dock.toggleViewAction())

        # the library has its own menu, placed before 배경 추출 because that works on what the library holds
        self.library_menu = self.menuBar().addMenu("라이브러리")
        self.bg_add_action = QAction("라이브러리에 저장", self)
        self.bg_add_action.setStatusTip("지금 뷰어에 열려 있는 이미지를 이미지 라이브러리에 넣습니다 (합성·배경 추출 결과는 자동으로 들어옵니다)")
        self.bg_add_action.triggered.connect(self._add_open_image)
        self.bg_show_action = QAction("라이브러리 보기", self)
        self.bg_show_action.setStatusTip("이미지 라이브러리 패널을 앞으로 가져옵니다")
        self.bg_show_action.triggered.connect(self._show_library_panel)
        self.library_menu.addAction(self.bg_add_action)
        self.library_menu.addAction(self.bg_show_action)

        menu = self.menuBar().addMenu("배경 추출")
        self.bg_grid_action = QAction("① 격자 계산", self)
        self.bg_grid_action.setStatusTip("배경으로 쓸 샘플 점을 찾아 이미지 위에 표시합니다. 점을 추가·이동·삭제한 뒤 ②로 보정하세요 (다항식·RBF)")
        self.bg_grid_action.triggered.connect(self._run_grid)
        self.bg_apply_action = QAction("② 격자로 배경 보정", self)
        self.bg_apply_action.setStatusTip("켜져 있는 격자 점으로 배경을 맞춰 제거하고 *_bkg.fits로 저장합니다")
        self.bg_apply_action.triggered.connect(self._run_grid_apply)
        self.bg_run_action = QAction("선택한 이미지 배경 추출", self)
        self.bg_run_action.setStatusTip("라이브러리에서 고른 이미지의 하늘 그라디언트를 제거해 *_bkg.fits로 저장하고 라이브러리에 추가합니다")
        self.bg_run_action.triggered.connect(self._run_background)
        self.bg_cancel_action = QAction("작업 취소", self)
        self.bg_cancel_action.setEnabled(False)
        self.bg_cancel_action.triggered.connect(self._cancel_background)
        menu.addAction(self.bg_grid_action)
        menu.addAction(self.bg_apply_action)
        menu.addSeparator()
        menu.addAction(self.bg_run_action)
        menu.addSeparator()
        menu.addAction(self.bg_cancel_action)

        # noise reduction comes after the background and before the colour balance, like the work itself
        self.denoise_stack = QStackedWidget()  # every work tab has its own noise-reduction settings
        self.denoise_dock = QDockWidget("노이즈 제거", self)
        self.denoise_dock.setWidget(_scrolling(self.denoise_stack))
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.denoise_dock)
        self.tabifyDockWidget(self.background_dock, self.denoise_dock)
        self.pipeline_dock.raise_()
        self.view_menu.addAction(self.denoise_dock.toggleViewAction())
        self.denoise_menu = self.menuBar().addMenu("노이즈 제거")
        self.denoise_run_action = QAction("선택한 이미지 노이즈 제거", self)
        self.denoise_run_action.setStatusTip("라이브러리에서 고른 이미지의 노이즈를 줄여 *_dn.fits로 저장하고 라이브러리에 추가합니다 (AI 모델 또는 웨이블릿)")
        self.denoise_run_action.triggered.connect(self._run_denoise)
        self.denoise_cancel_action = QAction("작업 취소", self)
        self.denoise_cancel_action.setEnabled(False)
        self.denoise_cancel_action.triggered.connect(self._cancel_denoise)
        self.denoise_menu.addAction(self.denoise_run_action)
        self.denoise_menu.addSeparator()
        self.denoise_menu.addAction(self.denoise_cancel_action)

        # sharpening comes after the noise reduction and before the colour balance
        self.sharpen_stack = QStackedWidget()  # every work tab has its own sharpening settings
        self.sharpen_dock = QDockWidget("선명화", self)
        self.sharpen_dock.setWidget(_scrolling(self.sharpen_stack))
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.sharpen_dock)
        self.tabifyDockWidget(self.denoise_dock, self.sharpen_dock)
        self.pipeline_dock.raise_()
        self.view_menu.addAction(self.sharpen_dock.toggleViewAction())
        self.sharpen_menu = self.menuBar().addMenu("선명화")
        self.sharpen_run_action = QAction("선택한 이미지 선명화", self)
        self.sharpen_run_action.setStatusTip("라이브러리에서 고른 이미지의 번짐을 되돌려 *_sharp.fits로 저장하고 라이브러리에 추가합니다 (리처드슨-루시 디컨볼루션)")
        self.sharpen_run_action.triggered.connect(self._run_sharpen)
        self.sharpen_cancel_action = QAction("작업 취소", self)
        self.sharpen_cancel_action.setEnabled(False)
        self.sharpen_cancel_action.triggered.connect(self._cancel_sharpen)
        self.sharpen_menu.addAction(self.sharpen_run_action)
        self.sharpen_menu.addSeparator()
        self.sharpen_menu.addAction(self.sharpen_cancel_action)

        # colour balance is the last step: its own dock after the sharpening, and its own menu
        self.colour_stack = QStackedWidget()  # every work tab has its own colour-balance settings
        self.colour_dock = QDockWidget("컬러 보정", self)
        self.colour_dock.setWidget(_scrolling(self.colour_stack))
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.colour_dock)
        self.tabifyDockWidget(self.sharpen_dock, self.colour_dock)
        self.pipeline_dock.raise_()
        self.view_menu.addAction(self.colour_dock.toggleViewAction())
        self.colour_menu = self.menuBar().addMenu("컬러 보정")
        self.colour_run_action = QAction("선택한 이미지 컬러 보정", self)
        self.colour_run_action.setStatusTip("컬러(RGB) 이미지의 초록 치우침을 없앱니다: 하늘을 회색으로, 평균적인 별을 흰색으로 맞춰 *_color.fits로 저장합니다")
        self.colour_run_action.triggered.connect(self._run_colour)
        self.colour_cancel_action = QAction("작업 취소", self)
        self.colour_cancel_action.setEnabled(False)
        self.colour_cancel_action.triggered.connect(self._cancel_colour)
        self.colour_menu.addAction(self.colour_run_action)
        self.colour_menu.addSeparator()
        self.colour_menu.addAction(self.colour_cancel_action)

    def _show_library_panel(self) -> None:
        self.library_dock.show()
        self.library_dock.raise_()

    def _show_background_panel(self) -> None:
        self.background_dock.show()
        self.background_dock.raise_()

    def _run_background(self) -> None:
        self._show_background_panel()
        self.background_panel.run()

    def _run_grid(self) -> None:
        self._show_background_panel()
        self.background_panel.run_grid()

    def _run_grid_apply(self) -> None:
        self._show_background_panel()
        self.background_panel.run_apply()

    def _run_denoise(self) -> None:
        self.denoise_dock.show()
        self.denoise_dock.raise_()
        self.denoise_panel.run()

    def _cancel_denoise(self) -> None:
        for tab in self._tabs:
            if tab.denoise.running:
                tab.denoise.cancel()

    def _run_sharpen(self) -> None:
        self.sharpen_dock.show()
        self.sharpen_dock.raise_()
        self.sharpen_panel.run()

    def _cancel_sharpen(self) -> None:
        for tab in self._tabs:
            if tab.sharpen.running:
                tab.sharpen.cancel()

    def _run_colour(self) -> None:
        self.colour_dock.show()
        self.colour_dock.raise_()
        self.colour_panel.run()

    def _cancel_colour(self) -> None:
        for tab in self._tabs:
            if tab.colour.running:
                tab.colour.cancel()

    def _add_open_image(self) -> None:
        if self._path is None:
            self._info.setText("열려 있는 파일이 없습니다")
            return
        self._show_library_panel()
        self.library_panel.add_image(self._path)

    # -- the background grid on the image -----------------------------------------------------------------

    def _grid_shown(self) -> bool:
        """The grid is drawn only over the image it was computed for."""
        panel = self.background_panel
        return (panel.grid is not None and panel.grid_image is not None and self._path is not None
                and self._image is not None and Path(panel.grid_image) == Path(self._path))

    def _to_display(self, x, y, height: float):
        """Array coordinates (y down the array's rows) -> the coordinates the canvas shows (FITS is drawn bottom-up)."""
        return x, (height - y if self._flip else y)

    def _refresh_grid_overlay(self) -> None:
        if not self._tabs or self._shown_tab is None:
            return
        if not self._grid_shown():
            self.canvas.clear_overlay()
            self.canvas.set_edit_mode(False)
            return
        panel = self.background_panel
        grid = panel.grid
        dx, dy = self._to_display(grid.x, grid.y, grid.size[1])
        self.canvas.set_overlay(np.column_stack([dx, dy]), grid.enabled, grid.box)
        self.canvas.set_edit_mode(panel.edit_mode)

    def _from_display(self, x: float, y: float) -> tuple[float, float]:
        height = self.background_panel.grid.size[1]
        return x, (height - y if self._flip else y)

    def _on_point_added(self, x: float, y: float) -> None:
        if self._grid_shown():
            self.background_panel.grid_add(*self._from_display(x, y))

    def _on_point_moved(self, index: int, x: float, y: float) -> None:
        if self._grid_shown():
            self.background_panel.grid_move(index, *self._from_display(x, y))

    # -- work tabs ----------------------------------------------------------------------------------------
    # Everything a tab works with is its own: frame lists and settings (PipelinePanel), image library,
    # background / colour panel, and the way it shows its image. The panels of the tab that is showing are
    # the `pipeline_panel`, `library_panel` and `background_panel` properties.

    @property
    def pipeline_panel(self) -> PipelinePanel:
        return self._tabs[self.work_bar.current()].panel

    @property
    def library_panel(self) -> LibraryPanel:
        return self._tabs[self.work_bar.current()].library

    @property
    def background_panel(self) -> BackgroundPanel:
        return self._tabs[self.work_bar.current()].background

    @property
    def denoise_panel(self) -> DenoisePanel:
        return self._tabs[self.work_bar.current()].denoise

    @property
    def colour_panel(self) -> ColourPanel:
        return self._tabs[self.work_bar.current()].colour

    @property
    def sharpen_panel(self) -> SharpenPanel:
        return self._tabs[self.work_bar.current()].sharpen

    @property
    def solar_panel(self) -> SolarPanel:
        return self._tabs[self.work_bar.current()].solar

    def _connect_work_bar(self) -> None:
        self.work_bar.currentChanged.connect(self._on_tab_changed)
        self.work_bar.newRequested.connect(lambda: self.new_tab())
        self.work_bar.renameRequested.connect(self.rename_tab)
        self.work_bar.closeRequested.connect(self.close_tab)
        self.work_bar.pathsDropped.connect(self.open_in_new_tabs)
        self.work_bar.tabMoved.connect(self._on_tab_moved)

    def tab_names(self) -> list[str]:
        return [tab.name for tab in self._tabs]

    def new_tab(self, name: str | None = None, select: bool = True, saved: dict | None = None) -> WorkTab:
        """Add a work tab. Without a name it is 새탭1, 새탭2, ... until frames are added to it.

        `saved` (one entry of `session_state`) puts a tab of the last session back.
        """
        panel = PipelinePanel()
        library = LibraryPanel(remember=False)
        background = BackgroundPanel(library)
        denoise = DenoisePanel(library)
        colour = ColourPanel(library)
        solar = SolarPanel()
        sharpen = SharpenPanel(library)
        if saved:
            tab = WorkTab(panel, str(saved.get("name") or blank_name(self.tab_names())),
                          auto_named=bool(saved.get("auto_named", True)), named_from_data=bool(saved.get("named_from_data")))
            tab.image = Path(saved["image"]) if saved.get("image") else None
            tab.view = saved.get("view") if isinstance(saved.get("view"), dict) else None
            tab.name = unique_name(tab.name, self.tab_names())
        else:
            tab = WorkTab(panel, unique_name(name, self.tab_names()) if name else blank_name(self.tab_names()),
                          auto_named=name is None, named_from_data=name is not None)
        tab.library, tab.background, tab.denoise, tab.colour, tab.solar, tab.sharpen = library, background, denoise, colour, solar, sharpen
        panel.resultReady.connect(lambda path, t=tab: self._on_tab_result(t, path))
        background.resultReady.connect(lambda path, t=tab: self._on_tab_result(t, path))
        panel.imageSaved.connect(library.add_image)  # a finished stack goes into this tab's library
        library.openRequested.connect(self.open_path)
        library.openInNewTabRequested.connect(self.open_in_new_tabs)
        library.exportRequested.connect(self.export_library_images)
        panel.runningChanged.connect(self._on_job_running)
        background.runningChanged.connect(self._on_job_running)
        denoise.resultReady.connect(lambda path, t=tab: self._on_tab_result(t, path))
        denoise.runningChanged.connect(self._on_job_running)
        colour.resultReady.connect(lambda path, t=tab: self._on_tab_result(t, path))
        colour.runningChanged.connect(self._on_job_running)
        sharpen.resultReady.connect(lambda path, t=tab: self._on_tab_result(t, path))
        sharpen.runningChanged.connect(self._on_job_running)
        solar.resultReady.connect(lambda path, t=tab: self._on_tab_result(t, path))
        solar.imageSaved.connect(library.add_image)  # the stack goes into this tab's library
        solar.runningChanged.connect(self._on_job_running)
        solar.files.changed.connect(lambda t=tab: self._on_tab_data_changed(t))
        background.gridChanged.connect(lambda t=tab: self._refresh_grid_overlay() if t is self._shown_tab else None)
        background.editModeChanged.connect(lambda _on, t=tab: self._refresh_grid_overlay() if t is self._shown_tab else None)
        library.libraryChanged.connect(self._save_session)
        for kind, file_list in panel.lists.items():
            file_list.changed.connect(lambda t=tab: self._on_tab_data_changed(t))
        self._tabs.append(tab)
        self.pipeline_stack.addWidget(panel)
        self.library_stack.addWidget(library)
        self.background_stack.addWidget(background)
        self.denoise_stack.addWidget(denoise)
        self.colour_stack.addWidget(colour)
        self.solar_stack.addWidget(solar)
        self.sharpen_stack.addWidget(sharpen)
        if saved:
            was, self._restoring = self._restoring, True
            try:
                library.set_images(saved.get("library") or [])
                panel.restore_state(saved.get("pipeline") or {})
                solar.restore_state(saved.get("solar") or {})
            finally:
                self._restoring = was
        index = self.work_bar.add_tab(tab.name)
        if select:
            self.work_bar.set_current(index)
        if self._shown_tab is None:
            self._on_tab_changed(self.work_bar.current())
        self._on_job_running()
        return tab

    # how a tab shows its image: restored when the tab is selected
    _VIEW_DEFAULTS = {"mode": "auto", "beta": ASINH_DEFAULT, "target": display.TARGET_BACKGROUND, "linked": True, "manual": None}

    def view_state(self) -> dict:
        return {"mode": self._mode, "beta": self._beta, "target": self._target, "linked": self._linked,
                "flip": self._flip, "manual": list(self._manual) if self._manual else None,
                "canvas": self.canvas.view_state() if self.canvas.has_image else None}

    def apply_view_state(self, view: dict | None) -> None:
        """Show the image the way a tab had it (None: the defaults, with the stretch of a fresh tab)."""
        state = {**self._VIEW_DEFAULTS, **(view or {})}
        self._mode = state["mode"] if state["mode"] in MODE_LABELS else "auto"
        self._beta, self._target, self._linked = float(state["beta"]), float(state["target"]), bool(state["linked"])
        self._manual = tuple(state["manual"]) if state["manual"] else None
        if view and "flip" in view:
            self._flip = bool(view["flip"])
        for widget, setter in ((self.mode_box, lambda: self.mode_box.setCurrentIndex(self.mode_box.findData(self._mode))),
                               (self.linked_box, lambda: self.linked_box.setChecked(self._linked)),
                               (self.flip_box, lambda: self.flip_box.setChecked(self._flip))):
            widget.blockSignals(True)
            setter()
            widget.blockSignals(False)
        self._sync_strength()
        if self._image is not None:
            self._render()
            if view and view.get("canvas"):
                self.canvas.set_view_state(view["canvas"])

    def open_in_new_tabs(self, paths) -> list[WorkTab]:
        """Open every image in a tab of its own (named after the file), each tab's library holding its image."""
        opened = []
        missing = []
        for name in paths:
            path = Path(name)
            if not path.is_file():
                missing.append(path.name)
                continue
            tab = self.new_tab(name=path.stem)
            tab.library.add_image(path)
            if self.open_path(path):
                opened.append(tab)
        if missing:
            self._info.setText("찾을 수 없어 열지 못한 파일: " + ", ".join(missing))
        elif opened:
            self._info.setText(f"새 탭 {len(opened)}개에서 열었습니다" if len(opened) > 1 else self._info.text())
        return opened

    def export_library_images(self, paths) -> int:
        """Save library images in another format, without opening them: one file, or several with the same settings."""
        files = [Path(p) for p in paths if Path(p).is_file()]
        if not files:
            self._info.setText("저장할 파일을 찾을 수 없습니다")
            return 0
        first = read_fits(files[0])
        dialog = ExportDialog(self, first.data, files[0].stem, str(files[0].parent), flip=True, names=[f.stem for f in files])
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return 0
        settings, target = dialog.settings(), dialog.path()
        stems = dialog.stems() if len(files) > 1 else []  # the name each file is saved under
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        saved, notes, failed = [], [], []
        try:
            for index, source in enumerate(files):
                try:
                    image = first if index == 0 else read_fits(source)
                    flip = str(image.header.get("ROWORDER", "BOTTOM-UP")).strip().upper() != "TOP-DOWN"
                    visible = None
                    if settings.source == "stretched":
                        if self._path is not None and source == Path(self._path) and self._image is not None:
                            black, white, mode, param = self._params()  # the image on screen keeps the stretch the user chose
                            flip = self._flip
                            visible = display.stretch_unit(image.data, black, white, mode, param)
                        else:
                            stats = display.image_stats(image.data)
                            black, white, mid = display.auto_stretch_params(stats, True, display.TARGET_BACKGROUND)
                            visible = display.stretch_unit(image.data, black, white, "mtf", mid)
                    one = dataclasses.replace(settings, flip=flip)
                    destination = target if len(files) == 1 else target / stems[index]
                    report = export.export_image(destination, image.data, image.header, one, visible)
                    saved.append(report)
                    notes += [f"{source.name}: {note}" for note in report.notes]
                except Exception as error:  # one bad file must not stop the others
                    failed.append(f"{source.name}: {error}")
        finally:
            QApplication.restoreOverrideCursor()
        if saved:
            self._info.setText(f"저장했습니다: {saved[0].path}" if len(saved) == 1 else f"{len(saved)}개를 저장했습니다: {saved[0].path.parent}")
        if notes or failed:
            QMessageBox.warning(self, "저장 결과", f"{len(saved)}개 저장" + (f", {len(failed)}개 실패" if failed else "")
                                + "\n\n" + "\n".join(notes + failed))
        return len(saved)

    def _on_tab_changed(self, index: int) -> None:
        if not 0 <= index < len(self._tabs):
            return
        tab = self._tabs[index]
        if tab is self._shown_tab:
            return
        if self._shown_tab in self._tabs:
            self._shown_tab.view = self.view_state()  # the tab we leave keeps its stretch and zoom
        self._shown_tab = tab
        self.pipeline_stack.setCurrentWidget(tab.panel)
        self.library_stack.setCurrentWidget(tab.library)
        self.background_stack.setCurrentWidget(tab.background)
        self.denoise_stack.setCurrentWidget(tab.denoise)
        self.colour_stack.setCurrentWidget(tab.colour)
        self.solar_stack.setCurrentWidget(tab.solar)
        self.sharpen_stack.setCurrentWidget(tab.sharpen)
        if tab.image is not None and tab.image.is_file():
            self.open_path(tab.image)
        else:
            self.clear_image()
        self.apply_view_state(tab.view)
        self._refresh_tab_label()
        self._on_job_running()

    def _on_tab_moved(self, source: int, target: int) -> None:
        self._tabs.insert(target, self._tabs.pop(source))
        self._save_session()

    def _on_tab_result(self, tab: WorkTab, path) -> None:
        """A result is shown at once in the tab that is showing; another tab shows it when it is selected."""
        tab.image = Path(path)
        if tab is self._shown_tab:
            self.open_path(path)
        self._save_session()

    def _on_tab_data_changed(self, tab: WorkTab) -> None:
        self._name_tab_from_data(tab)
        self._save_session()

    def _name_tab_from_data(self, tab: WorkTab) -> None:
        """The first frames added to a tab name it after their folder (unless the user named it already)."""
        if not tab.auto_named or tab.named_from_data:
            return
        for paths in (*(tab.panel.lists[kind].paths() for kind in ("light", "dark", "flat", "bias")), tab.solar.files.paths()):
            name = suggest_tab_name(paths)
            if name:
                tab.named_from_data = True
                self._set_tab_name(tab, name)
                return

    def _set_tab_name(self, tab: WorkTab, name: str) -> None:
        others = [t.name for t in self._tabs if t is not tab]
        tab.name = unique_name(name, others)
        self.work_bar.set_name(self._tabs.index(tab), tab.name)
        self._refresh_tab_label()
        self._save_session()

    def _refresh_tab_label(self) -> None:
        tab = self._shown_tab
        self._tab_label.setText(f"탭: {tab.name}    " if tab else "")

    def rename_tab(self, index: int) -> None:
        if not 0 <= index < len(self._tabs):
            return
        tab = self._tabs[index]
        text, accepted = QInputDialog.getText(self, "탭 이름 바꾸기", "새 이름:", text=tab.name)
        text = text.strip()
        if accepted and text and text != tab.name:
            tab.auto_named = False  # the user's name stays as typed
            self._set_tab_name(tab, text)

    def close_tab(self, index: int) -> None:
        if len(self._tabs) <= 1 or not 0 <= index < len(self._tabs):
            return
        tab = self._tabs[index]
        if tab.panel.running or tab.background.running or tab.denoise.running or tab.colour.running or tab.solar.running or tab.sharpen.running:
            QMessageBox.warning(self, "탭을 닫을 수 없음", f"'{tab.name}' 탭에서 작업이 진행 중입니다. 먼저 취소하세요.")
            return
        has_data = (any(tab.panel.lists[kind].list.count() for kind in tab.panel.lists) or tab.library.list.count()
                    or tab.solar.files.list.count())
        if has_data and QMessageBox.question(
            self, "탭 닫기", f"'{tab.name}' 탭을 닫으면 이 탭의 프레임 목록, 라이브러리와 설정이 사라집니다 (파일은 지워지지 않습니다). 닫을까요?",
        ) != QMessageBox.StandardButton.Yes:
            return
        was_shown = tab is self._shown_tab
        self._tabs.pop(index)
        if was_shown:
            self._shown_tab = None  # the tab bar picks a neighbour; _on_tab_changed then shows it
        for stack, widget in ((self.pipeline_stack, tab.panel), (self.library_stack, tab.library),
                              (self.background_stack, tab.background), (self.denoise_stack, tab.denoise),
                              (self.colour_stack, tab.colour), (self.solar_stack, tab.solar),
                              (self.sharpen_stack, tab.sharpen)):
            stack.removeWidget(widget)
            widget.deleteLater()
        self.work_bar.remove_tab(index)
        if was_shown and self._shown_tab is None:
            self._on_tab_changed(self.work_bar.current())
        self._on_job_running()

    # -- the session: tabs are put back the next time the program starts ------------------------------------

    def session_state(self) -> dict:
        if self._shown_tab in self._tabs:
            self._shown_tab.view = self.view_state()
        return {
            "current": self.work_bar.current(),
            "tabs": [
                {"name": t.name, "auto_named": t.auto_named, "named_from_data": t.named_from_data,
                 "image": str(t.image) if t.image else "", "library": [str(p) for p in t.library.images()],
                 "pipeline": t.panel.state(), "solar": t.solar.state(), "view": t.view}
                for t in self._tabs
            ],
        }

    def _save_session(self) -> None:
        if self._restoring or not self._tabs or self._shown_tab is None:
            return
        app_settings.save_session(self.session_state())

    def _restore_session(self) -> None:
        """Put the last session's tabs back; without one, start with a blank tab (and the old shared library)."""
        saved = app_settings.load_session()
        self._restoring = True
        try:
            if saved:
                for entry in saved["tabs"]:
                    if isinstance(entry, dict):
                        self.new_tab(saved=entry, select=False)
            if not self._tabs:
                tab = self.new_tab(select=False)
                legacy = LibraryPanel()  # the single library of earlier versions becomes the first tab's library
                tab.library.set_images(legacy.images())
        finally:
            self._restoring = False
        current = saved.get("current", 0) if saved else 0
        if isinstance(current, int) and 0 <= current < len(self._tabs):
            self.work_bar.set_current(current)
        self._on_job_running()

    def _show_pipeline_panel(self) -> None:
        self.pipeline_dock.show()
        self.pipeline_dock.raise_()

    def _run_step(self, step: str) -> None:
        self._show_pipeline_panel()
        self.pipeline_panel.run_step(step)

    def _run_all(self) -> None:
        self._show_pipeline_panel()
        self.pipeline_panel.start()

    def _on_job_running(self, _running: bool = False) -> None:
        """One job at a time in the whole window: while any panel of any tab runs, no other one can start."""
        panels = [tab.panel for tab in self._tabs]
        backgrounds = [tab.background for tab in self._tabs]
        denoisers = [tab.denoise for tab in self._tabs]
        colours = [tab.colour for tab in self._tabs]
        solars = [tab.solar for tab in self._tabs]
        sharpeners = [tab.sharpen for tab in self._tabs]
        every = [*panels, *backgrounds, *denoisers, *colours, *solars, *sharpeners]
        pipeline, background = any(p.running for p in panels), any(b.running for b in backgrounds)
        denoising, colouring = any(d.running for d in denoisers), any(c.running for c in colours)
        stacking, sharpening = any(x.running for x in solars), any(x.running for x in sharpeners)
        busy = pipeline or background or denoising or colouring or stacking or sharpening
        for action in (*self.step_actions.values(), self.all_action, self.bg_run_action, self.bg_grid_action,
                       self.bg_apply_action, self.denoise_run_action, self.colour_run_action, self.solar_run_action, self.sharpen_run_action):
            action.setEnabled(not busy)
        self.cancel_action.setEnabled(pipeline)
        self.bg_cancel_action.setEnabled(background)
        self.denoise_cancel_action.setEnabled(denoising)
        self.colour_cancel_action.setEnabled(colouring)
        self.solar_cancel_action.setEnabled(stacking)
        self.sharpen_cancel_action.setEnabled(sharpening)
        for panel in every:
            panel.set_blocked(any(other.running for other in every if other is not panel))
        self._save_session()

    def _cancel_pipeline(self) -> None:
        for tab in self._tabs:
            if tab.panel.running:
                tab.panel.cancel()

    def _cancel_background(self) -> None:
        for tab in self._tabs:
            if tab.background.running:
                tab.background.cancel()

    def _build_status(self) -> None:
        self._info = QLabel("")
        self._hover = QLabel("")
        self._hover.setMinimumWidth(380)  # a fixed width keeps the status bar from reflowing while the mouse moves
        self._zoom = QLabel("")
        self._zoom.setMinimumWidth(50)
        self._workspace_label = QLabel()
        self._tab_label = QLabel()
        self.statusBar().addWidget(self._info, 1)
        self.statusBar().addPermanentWidget(self._tab_label)
        self.statusBar().addPermanentWidget(self._workspace_label)
        self.statusBar().addPermanentWidget(self._hover)
        self.statusBar().addPermanentWidget(self._zoom)

    def choose_workspace(self) -> None:
        """Pick the workspace: the folder where file dialogs open and results are collected."""
        folder = QFileDialog.getExistingDirectory(self, "작업 폴더 선택", app_settings.start_folder())
        if folder:
            self.set_workspace(folder)

    def set_workspace(self, folder) -> None:
        try:
            app_settings.set_workspace(folder)
        except ValueError as error:
            self._info.setText(str(error))
            return
        self._refresh_workspace()
        for tab in self._tabs:  # an empty or automatic output folder follows the new workspace
            tab.panel._suggest_output_folder()

    def clear_workspace(self) -> None:
        app_settings.set_workspace(None)
        self._refresh_workspace()

    def open_workspace(self) -> None:
        folder = app_settings.workspace()
        if folder is None:
            self._info.setText("작업 폴더가 설정되어 있지 않습니다 (파일 > 작업 폴더 설정…)")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _refresh_workspace(self) -> None:
        folder = app_settings.workspace()
        self._workspace_label.setText(f"작업 폴더: {folder}" if folder else "작업 폴더: 설정 안 됨")
        self._workspace_label.setToolTip("파일 > 작업 폴더 설정…에서 바꿉니다")
        self.workspace_open_action.setEnabled(folder is not None)
        self.workspace_clear_action.setEnabled(folder is not None)

    def choose_file(self) -> None:
        name, _ = QFileDialog.getOpenFileName(self, "FITS·SER 열기", app_settings.start_folder(self._path), FITS_FILTER)
        if name:
            self.open_path(name)

    def open_path(self, path) -> bool:
        path = Path(path)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            fits_image = read_fits(path)
            stats = display.image_stats(fits_image.data)
        except Exception as error:  # a viewer must survive any unreadable file
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "열 수 없음", f"{path.name}\n\n{error}")
            return False
        QApplication.restoreOverrideCursor()

        self._image, self._header, self._stats, self._path = fits_image.data, fits_image.header, stats, path
        self._manual = None
        self._flip = str(self._header.get("ROWORDER", "BOTTOM-UP")).strip().upper() != "TOP-DOWN"
        self.flip_box.blockSignals(True)
        self.flip_box.setChecked(self._flip)
        self.flip_box.blockSignals(False)
        self.header_panel.set_header(self._header)
        self.histogram.set_data(*display.histogram(stats))
        self._setup_frames(path)
        if not is_ser(path):
            close_readers()  # a SER file that is not shown any more is free again (it can be moved or deleted)
        self._show_info(path)
        self.setWindowTitle(f"{path.name} — Astrokit 뷰어")
        if self._shown_tab is not None:
            self._shown_tab.image = path  # each tab remembers its own image
        self._render()
        self._refresh_grid_overlay()
        self.export_action.setEnabled(True)
        self.canvas.setFocus()
        return True

    def _show_info(self, path: Path) -> None:
        planes = display.planes_of(self._image)
        kind = "RGB" if planes.shape[0] == 3 else "모노"
        frame = f"    프레임 {self._ser_frame + 1}/{self.frame_slider.maximum() + 1}" if self._ser_frame is not None else ""
        self._info.setText(f"{path.name}{frame}    {planes.shape[2]} × {planes.shape[1]}    {self._image.dtype}    {kind}")

    def _setup_frames(self, path: Path) -> None:
        """Show the frame slider for a SER video (it opens on its middle frame), hide it for anything else."""
        self._ser_frame = None
        count = 0
        if is_ser(path):
            try:
                count = frame_count(path)
            except (OSError, ValueError):
                count = 0
        self.frame_slider.blockSignals(True)
        if count:
            self.frame_slider.setRange(0, count - 1)
            self._ser_frame = count // 2
            self.frame_slider.setValue(self._ser_frame)
            self.frame_label.setText(f" {self._ser_frame + 1} / {count}")
        self.frame_slider.blockSignals(False)
        for item in self._frame_widgets:
            item.setVisible(bool(count))

    def _on_frame(self, index: int) -> None:
        """Another frame of the open SER video: the stretch the user chose stays, the picture and its statistics change."""
        if self._path is None or self._ser_frame is None:
            return
        try:
            frame = read_fits(frame_ref(self._path, index))
            stats = display.image_stats(frame.data)
        except Exception as error:  # a damaged frame must not close the viewer
            self._info.setText(f"프레임 {index + 1}을(를) 읽을 수 없습니다: {error}")
            return
        self._image, self._header, self._stats, self._ser_frame = frame.data, frame.header, stats, index
        self.frame_label.setText(f" {index + 1} / {self.frame_slider.maximum() + 1}")
        self.header_panel.set_header(self._header)
        self.histogram.set_data(*display.histogram(stats))
        self._show_info(self._path)
        self._render()

    def export_current(self) -> bool:
        """Save the image on screen in another format (a dialog asks which, and where)."""
        if self._image is None:
            self._info.setText("저장할 이미지가 없습니다. 먼저 이미지를 여세요")
            return False
        folder = str(self._path.parent) if self._path else app_settings.start_folder()
        name = "image"
        if self._path is not None:
            name = frame_name(frame_ref(self._path, self._ser_frame)) if self._ser_frame is not None else self._path.stem
        dialog = ExportDialog(self, self._image, name, folder, flip=self._flip)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        settings, target = dialog.settings(), dialog.path()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            visible = None
            if settings.source == "stretched":  # the picture exactly as the viewer shows it now
                black, white, mode, param = self._params()
                visible = display.stretch_unit(self._image, black, white, mode, param)
            report = export.export_image(target, self._image, self._header, settings, visible)
        except Exception as error:  # a full disk, a folder that cannot be written, ...
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "저장하지 못했습니다", f"{target}\n\n{error}")
            return False
        QApplication.restoreOverrideCursor()
        self._info.setText(f"저장했습니다: {report.path}")
        if report.notes:
            QMessageBox.information(self, "저장했습니다", f"{report.path}\n\n" + "\n".join(report.notes))
        return True

    def clear_image(self) -> None:
        """Show nothing (a tab without an image)."""
        self._image = self._header = self._stats = self._path = None
        self._ser_frame = None
        for item in self._frame_widgets:
            item.setVisible(False)
        self.canvas.clear()
        self.histogram.clear()
        self.header_panel.set_header(fits.Header())
        self._info.setText("")
        self._hover.setText("")
        self.setWindowTitle("Astrokit 뷰어")
        self.export_action.setEnabled(False)
        self._refresh_grid_overlay()

    def _params(self):
        stats = self._stats
        if self._mode == "auto":
            black, white, midtone = display.auto_stretch_params(stats, self._linked, self._target)
            return black, white, "mtf", midtone
        black, white = display.default_range(stats, self._linked, 99.9 if self._mode == "linear" else 99.99)
        if self._manual is not None:
            black, white = np.full_like(black, self._manual[0]), np.full_like(white, self._manual[1])
        return black, white, self._mode, np.full(len(black), self._beta)

    def _render(self) -> None:
        if self._image is None:
            return
        black, white, mode, param = self._params()
        image = display.render(self._image, black, white, mode, param, flip=self._flip)
        self.canvas.set_levels(display.build_pyramid(image))
        self.histogram.set_range(float(black[0]), float(white[0]))

    def _schedule_render(self) -> None:
        self._timer.start()

    def _on_mode(self, index: int) -> None:
        self._mode = self.mode_box.itemData(index)
        if self._mode == "auto":
            self._manual = None
        self._sync_strength()
        self._schedule_render()

    def _sync_strength(self) -> None:
        """The slider means something different per mode: background brightness (auto), asinh factor,
        or nothing (linear: the histogram sets the black and white points)."""
        slider = self.strength_slider
        slider.blockSignals(True)
        if self._mode == "auto":
            slider.setRange(5, 60)
            slider.setValue(round(self._target * 100))
            slider.setToolTip("배경 밝기: 이미지의 배경(중앙값)을 이 밝기로 맞춥니다. 클수록 어두운 부분이 더 밝아집니다")
        elif self._mode == "asinh":
            slider.setRange(0, 150)
            slider.setValue(round(50 * math.log10(self._beta)))
            slider.setToolTip("asinh 강도: 클수록 어두운 부분이 더 밝아집니다")
        else:
            slider.setToolTip("선형 모드는 히스토그램의 검정점·흰점으로 조절합니다")
        slider.setEnabled(self._mode != "linear")
        slider.blockSignals(False)
        self._update_strength_label()

    def _update_strength_label(self) -> None:
        text = {"auto": f"배경 {round(self._target * 100)}%", "asinh": f"강도 {self._beta:.0f}", "linear": "—"}[self._mode]
        self.strength_label.setText(f" {text} ")

    def _on_strength(self, value: int) -> None:
        if self._mode == "auto":
            self._target = value / 100
        elif self._mode == "asinh":
            self._beta = 10 ** (value / 50)
        else:
            return
        self._update_strength_label()
        self._schedule_render()

    def _on_linked(self, checked: bool) -> None:
        self._linked = checked
        self._schedule_render()

    def _on_flip(self, checked: bool) -> None:
        self._flip = checked
        self._schedule_render()
        self._refresh_grid_overlay()

    def _on_range(self, black: float, white: float) -> None:
        if self._image is None:
            return
        self._manual = (black, white)
        if self._mode == "auto":
            self.mode_box.blockSignals(True)
            self.mode_box.setCurrentIndex(self.mode_box.findData("linear"))
            self.mode_box.blockSignals(False)
            self._mode = "linear"
            self._sync_strength()
        self._schedule_render()

    def _show_hover(self, x: float, y: float) -> None:
        if self._image is None or math.isnan(x):
            self._hover.setText("")
            return
        planes = display.planes_of(self._image)
        ix, iy = int(math.floor(x)), int(math.floor(y))
        if not (0 <= ix < planes.shape[2] and 0 <= iy < planes.shape[1]):
            self._hover.setText("")
            return
        row = planes.shape[1] - 1 - iy if self._flip else iy
        values = ", ".join(_format_value(planes[c, row, ix]) for c in range(planes.shape[0]))
        self._hover.setText(f"X {ix + 1}   Y {row + 1}   값 {values}    ")

    def _show_zoom(self) -> None:
        self._zoom.setText(f"{self.canvas.scale * 100:.0f}%")

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            self.open_path(paths[0])

    def closeEvent(self, event) -> None:
        if any(tab.panel.running or tab.background.running or tab.denoise.running or tab.colour.running or tab.solar.running
               or tab.sharpen.running for tab in self._tabs) and QMessageBox.question(
            self, "작업 중", "보정·정렬·합성 또는 배경 추출이 진행 중입니다. 취소하고 닫을까요?",
        ) != QMessageBox.StandardButton.Yes:
            event.ignore()
            return
        self._save_session()
        for tab in self._tabs:
            tab.background.shutdown()
            tab.denoise.shutdown()
            tab.colour.shutdown()
            tab.solar.shutdown()
            tab.sharpen.shutdown()
            tab.panel.shutdown()
        super().closeEvent(event)
