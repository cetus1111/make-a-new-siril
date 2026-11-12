"""FITS viewer window: stretch controls, histogram, header table, pixel readout."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from astrokit import settings as app_settings
from astrokit.gui import display
from astrokit.gui.canvas import ImageCanvas
from astrokit.gui.background_panel import BackgroundPanel
from astrokit.gui.library_panel import LibraryPanel
from astrokit.gui.pipeline_panel import PipelinePanel
from astrokit.gui.wheel import block_wheel
from astrokit.io import read_fits

FITS_FILTER = "FITS 이미지 (*.fits *.fit *.fts *.fz);;모든 파일 (*)"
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


class ViewerWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Astrokit 뷰어")
        self.resize(1280, 860)
        self.setAcceptDrops(True)
        self.canvas = ImageCanvas()
        self.setCentralWidget(self.canvas)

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

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self._render)

        self._build_actions()
        self._build_toolbar()
        self._build_docks()
        self._build_status()
        self.canvas.hovered.connect(self._show_hover)
        self.canvas.viewChanged.connect(self._show_zoom)
        self._sync_strength()
        self._refresh_workspace()

    def _build_actions(self) -> None:
        self.open_action = QAction("열기…", self)
        self.open_action.setShortcut(QKeySequence.StandardKey.Open)
        self.open_action.triggered.connect(self.choose_file)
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

        self.pipeline_panel = PipelinePanel()
        self.pipeline_panel.resultReady.connect(self.open_path)
        self.pipeline_dock = QDockWidget("보정·정렬·합성", self)
        self.pipeline_dock.setWidget(self.pipeline_panel)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.pipeline_dock)
        self.view_menu.addAction(self.pipeline_dock.toggleViewAction())
        self.resizeDocks([self.pipeline_dock], [390], Qt.Orientation.Horizontal)
        self._build_calibration_menu()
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
        self.cancel_action.triggered.connect(self.pipeline_panel.cancel)
        menu.addAction(self.all_action)
        menu.addSeparator()
        menu.addAction(self.cancel_action)
        self.pipeline_panel.runningChanged.connect(self._on_job_running)

    def _build_background_menu(self) -> None:
        """The 배경 추출 menu works on the image library: results pile up there and any of them can be cleaned."""
        # the image library is its own panel, on the right beside the FITS header; the settings stay on the left
        self.library_panel = LibraryPanel()
        self.library_panel.openRequested.connect(self.open_path)
        self.pipeline_panel.imageSaved.connect(self.library_panel.add_image)
        self.library_dock = QDockWidget("라이브러리", self)
        self.library_dock.setWidget(self.library_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.library_dock)
        self.tabifyDockWidget(self.header_dock, self.library_dock)
        self.header_dock.raise_()
        self.view_menu.addAction(self.library_dock.toggleViewAction())

        self.background_panel = BackgroundPanel(self.library_panel)
        self.background_panel.resultReady.connect(self.open_path)
        self.background_panel.runningChanged.connect(self._on_job_running)
        self.background_dock = QDockWidget("배경 추출", self)
        self.background_dock.setWidget(self.background_panel)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.background_dock)
        self.tabifyDockWidget(self.pipeline_dock, self.background_dock)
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
        self.bg_run_action = QAction("선택한 이미지 배경 추출", self)
        self.bg_run_action.setStatusTip("라이브러리에서 고른 이미지의 하늘 그라디언트를 제거해 *_bkg.fits로 저장하고 라이브러리에 추가합니다")
        self.bg_run_action.triggered.connect(self._run_background)
        self.colour_run_action = QAction("선택한 이미지 컬러 보정", self)
        self.colour_run_action.setStatusTip("컬러(RGB) 이미지의 초록 치우침을 없앱니다: 하늘을 회색으로, 평균적인 별을 흰색으로 맞춰 *_color.fits로 저장합니다")
        self.colour_run_action.triggered.connect(self._run_colour)
        self.bg_cancel_action = QAction("작업 취소", self)
        self.bg_cancel_action.setEnabled(False)
        self.bg_cancel_action.triggered.connect(self.background_panel.cancel)
        menu.addAction(self.bg_run_action)
        menu.addSeparator()
        menu.addAction(self.bg_cancel_action)

        # colour balance has its own menu; it runs from the same panel and library, so it shares the cancel action
        self.colour_menu = self.menuBar().addMenu("컬러 보정")
        self.colour_menu.addAction(self.colour_run_action)
        self.colour_menu.addSeparator()
        self.colour_menu.addAction(self.bg_cancel_action)

    def _show_library_panel(self) -> None:
        self.library_dock.show()
        self.library_dock.raise_()

    def _show_background_panel(self) -> None:
        self.background_dock.show()
        self.background_dock.raise_()

    def _run_background(self) -> None:
        self._show_background_panel()
        self.background_panel.run()

    def _run_colour(self) -> None:
        self._show_background_panel()
        self.background_panel.run_colour()

    def _add_open_image(self) -> None:
        if self._path is None:
            self._info.setText("열려 있는 파일이 없습니다")
            return
        self._show_library_panel()
        self.library_panel.add_image(self._path)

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
        """One job at a time: while either panel runs, the other one cannot start."""
        pipeline, background = self.pipeline_panel.running, self.background_panel.running
        for action in (*self.step_actions.values(), self.all_action):
            action.setEnabled(not pipeline and not background)
        self.cancel_action.setEnabled(pipeline)
        self.bg_run_action.setEnabled(not pipeline and not background)
        self.colour_run_action.setEnabled(not pipeline and not background)
        self.bg_cancel_action.setEnabled(background)
        self.pipeline_panel.set_blocked(background)
        self.background_panel.set_blocked(pipeline)

    def _build_status(self) -> None:
        self._info = QLabel("파일을 열거나 여기로 끌어다 놓으세요")
        self._hover = QLabel("")
        self._hover.setMinimumWidth(380)  # a fixed width keeps the status bar from reflowing while the mouse moves
        self._zoom = QLabel("")
        self._zoom.setMinimumWidth(50)
        self._workspace_label = QLabel()
        self.statusBar().addWidget(self._info, 1)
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
        self.pipeline_panel._suggest_output_folder()  # an empty or automatic output folder follows the new workspace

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
        name, _ = QFileDialog.getOpenFileName(self, "FITS 열기", app_settings.start_folder(self._path), FITS_FILTER)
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
        planes = display.planes_of(self._image)
        kind = "RGB" if planes.shape[0] == 3 else "모노"
        self._info.setText(f"{path.name}    {planes.shape[2]} × {planes.shape[1]}    {self._image.dtype}    {kind}")
        self.setWindowTitle(f"{path.name} — Astrokit 뷰어")
        self._render()
        self.canvas.setFocus()
        return True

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
        if (self.pipeline_panel.running or self.background_panel.running) and QMessageBox.question(
            self, "작업 중", "보정·정렬·합성 또는 배경 추출이 진행 중입니다. 취소하고 닫을까요?",
        ) != QMessageBox.StandardButton.Yes:
            event.ignore()
            return
        self.background_panel.shutdown()
        self.pipeline_panel.shutdown()
        super().closeEvent(event)
