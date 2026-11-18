"""The solar-stacking panel: the frames of a solar video are aligned by the Sun and averaged, nothing more.

Frames come from SER videos (or FITS files) put into the panel's own list; no dark or flat is applied and no frames are
chosen by quality. How the frames are aligned depends on the picture (see `astrokit.solar`): by the disc when the whole
Sun is in the frame, by the surface when only a part of it is. The result is saved as a FITS file and goes into the
library. Every work tab has its own panel.
"""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QTimer, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from astrokit import settings as app_settings
from astrokit.gui.pipeline_panel import BAYER_CHOICES, FITS_SUFFIXES, FileList
from astrokit.gui.wheel import block_wheel
from astrokit.io import expand_frames, frame_count, is_ser
from astrokit.jobs import TaskJob, prepare_worker
from astrokit.pipeline import StepResult
from astrokit.solar import SolarSettings

STAGE_LABELS = {"align": "프레임 정렬", "stack": "합성", "save": "저장"}
STAGE_WEIGHTS = {"align": 50, "stack": 45, "save": 5}
MODES = [("자동 판별", "auto"), ("전체 원반 (원반 중심 맞춤)", "disc"), ("부분 원반·확대 (표면 무늬 맞춤)", "surface")]
CANVASES = [("프레임과 같은 크기", "frame"), ("모든 프레임이 겹치는 부분만", "common"), ("움직인 범위 전체", "all")]
INTERPOLATIONS = [("란초스 (고품질)", "lanczos"), ("3차", "cubic"), ("선형", "linear")]
DEFAULT_NAME = "solar_stack.fits"


class SolarPanel(QWidget):
    resultReady = Signal(str)  # the stack, to be shown in the viewer
    imageSaved = Signal(str)  # ... and put into the library
    runningChanged = Signal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._job = None
        self._blocked = False
        self._auto_folder = ""
        self._stage = ""
        self._started = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._poll)

        self.files = FileList("solar", "태양 프레임 (SER 동영상 또는 FITS)")
        self.files.changed.connect(self._on_files_changed)
        hint = QLabel("프레임을 별 없이 태양 자체로 정렬해 평균 냅니다 (다크·플랫·품질 선별 없음).\n"
                      "태양 전체가 화면에 들어오면 '전체 원반', 일부만 찍혔으면 '부분 원반·확대'를 고르세요.")
        hint.setWordWrap(True)
        self.count_label = QLabel()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(hint)
        layout.addWidget(self.files)
        layout.addWidget(self._build_settings())
        layout.addWidget(self._build_output())
        layout.addWidget(self.count_label)

        self.run_button = QPushButton("태양 프레임 합성")
        self.run_button.setToolTip("SER 동영상의 프레임을 태양을 기준으로 정렬하고 평균 내어 FITS로 저장합니다")
        self.run_button.clicked.connect(self.run)
        self.cancel_button = QPushButton("취소")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        buttons = QHBoxLayout()
        buttons.addWidget(self.run_button, 2)
        buttons.addWidget(self.cancel_button, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.status = QLabel("대기 중")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(300)
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.log.setMinimumHeight(110)
        layout.addLayout(buttons)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addWidget(self.log, 1)
        block_wheel(self)
        self._refresh_count()
        self._sync_buttons()

    # -- settings ------------------------------------------------------------------------------------------

    @staticmethod
    def _combo(items, default: str | None = None) -> QComboBox:
        box = QComboBox()
        for label, value in items:
            box.addItem(label, value)
        if default is not None:
            box.setCurrentIndex(box.findData(default))
        return box

    def _build_settings(self) -> QGroupBox:
        box = QGroupBox("설정")
        form = QFormLayout(box)
        self.mode_box = self._combo(MODES, "auto")
        self.mode_box.setToolTip(
            "자동 판별: 몇몇 프레임을 보고 태양 전체가 하늘로 둘러싸여 보이면 '전체 원반', 아니면 '부분 원반·확대'로 처리합니다.\n"
            "전체 원반: 가장자리(림)에서 원의 중심을 찾아 중심끼리 맞춥니다. 표면에 무엇이 있든 소수점 아래 픽셀까지 정확합니다.\n"
            "부분 원반·확대: 원반이 잘려 있거나 표면만 보일 때, 프레임에 보이는 무늬(림, 흑점, 필라멘트 등)를 서로 맞춥니다.\n"
            "센서의 먼지·줄무늬처럼 움직이지 않는 무늬는 자동으로 걸러냅니다. 화면이 크게 흘러가도 따라갑니다.")
        self.canvas_box = self._combo(CANVASES, "frame")
        self.canvas_box.setToolTip("프레임과 같은 크기: 가장자리 일부는 적은 수의 프레임으로 평균됩니다.\n"
                                   "겹치는 부분만: 모든 프레임이 있는 영역만 잘라 냅니다.\n"
                                   "움직인 범위 전체: 프레임이 지나간 모든 영역을 담습니다 (흘러가는 영상, 부분 원반용).")
        self.first_spin = QSpinBox()
        self.first_spin.setRange(1, 999999)
        self.last_spin = QSpinBox()
        self.last_spin.setRange(0, 999999)
        self.last_spin.setSpecialValueText("끝까지")
        self.every_spin = QSpinBox()
        self.every_spin.setRange(1, 9999)
        self.every_spin.setSuffix("장마다")
        for spin in (self.first_spin, self.last_spin, self.every_spin):
            spin.valueChanged.connect(self._refresh_count)
        self.first_spin.setToolTip("SER 동영상에서 쓸 첫 프레임 번호 (1부터)")
        self.last_spin.setToolTip("SER 동영상에서 쓸 마지막 프레임 번호")
        self.every_spin.setToolTip("프레임이 아주 많을 때 몇 장마다 하나씩만 쓸지 (1이면 전부)")
        range_row = QHBoxLayout()
        range_row.addWidget(self.first_spin)
        range_row.addWidget(QLabel("~"))
        range_row.addWidget(self.last_spin)
        range_row.addWidget(self.every_spin)
        self.interp_box = self._combo(INTERPOLATIONS, "lanczos")
        self.bayer_box = self._combo(BAYER_CHOICES, "auto")
        self.bayer_box.setToolTip("컬러 카메라 SER(Bayer)는 디베이어해서 R·G·B로 합성합니다. 흑백 카메라는 영향이 없습니다.")
        form.addRow("정렬 방식", self.mode_box)
        form.addRow("결과 크기", self.canvas_box)
        form.addRow("쓸 프레임", range_row)
        form.addRow("보간", self.interp_box)
        form.addRow("컬러 (Bayer)", self.bayer_box)
        return box

    def _build_output(self) -> QGroupBox:
        box = QGroupBox("출력")
        layout = QVBoxLayout(box)
        row = QHBoxLayout()
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText("저장할 폴더")
        browse = QPushButton("…")
        browse.setFixedWidth(32)
        browse.clicked.connect(self._choose_folder)
        row.addWidget(self.folder_edit, 1)
        row.addWidget(browse)
        self.name_edit = QLineEdit(DEFAULT_NAME)
        layout.addLayout(row)
        layout.addWidget(self.name_edit)
        return box

    def settings(self) -> SolarSettings:
        return SolarSettings(
            mode=self.mode_box.currentData(), canvas=self.canvas_box.currentData(), interpolation=self.interp_box.currentData(),
            first=self.first_spin.value() - 1, last=self.last_spin.value() or None, every=self.every_spin.value(),
            bayer=self.bayer_box.currentData())

    def output_path(self) -> Path:
        name = self.name_edit.text().strip() or DEFAULT_NAME
        if Path(name).suffix.lower() not in FITS_SUFFIXES:
            name += ".fits"
        return Path(self.folder_edit.text().strip()) / name

    def state(self) -> dict:
        return {"files": [str(p) for p in self.files.paths()], "output_folder": self.folder_edit.text(),
                "output_name": self.name_edit.text()}

    def restore_state(self, state: dict) -> None:
        self.files.add_paths([Path(n) for n in state.get("files") or [] if Path(n).is_file()])
        if state.get("output_folder"):
            self.folder_edit.setText(state["output_folder"])
        if state.get("output_name"):
            self.name_edit.setText(state["output_name"])

    # -- files ---------------------------------------------------------------------------------------------

    def frames(self) -> list[Path]:
        """The single frames that will be used (the choice of frames applied to every SER file)."""
        settings = self.settings()
        return expand_frames(self.files.paths(), start=settings.first, stop=settings.last, step=settings.every)

    def _refresh_count(self) -> None:
        try:
            count = len(self.frames())
        except (OSError, ValueError):
            count = 0
        self.count_label.setText(f"합성에 쓸 프레임: {count:,}장" if self.files.list.count() else "")

    def _on_files_changed(self) -> None:
        self._refresh_count()
        self._suggest_output_folder()
        self._sync_buttons()
        if self.files.list.count() and not self.running and not self._blocked:
            prepare_worker()

    def _suggest_output_folder(self) -> None:
        if self.folder_edit.text().strip() not in ("", self._auto_folder):
            return
        paths = self.files.paths()
        if paths:
            self._auto_folder = str(app_settings.default_output_folder(paths[0].parent))
            self.folder_edit.setText(self._auto_folder)

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "저장할 폴더", app_settings.start_folder(self.folder_edit.text()))
        if folder:
            self.folder_edit.setText(folder)

    # -- running -------------------------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._job is not None

    def set_blocked(self, blocked: bool) -> None:
        """Refuse to start while another panel is running a job."""
        self._blocked = blocked
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        self.run_button.setEnabled(not self.running and not self._blocked and self.files.list.count() > 0)
        self.cancel_button.setEnabled(self.running)
        self.files.setEnabled(not self.running)

    def _warn(self, text: str) -> None:
        QMessageBox.warning(self, "시작할 수 없음", text)

    def _log(self, text: str) -> None:
        self.log.appendPlainText(text)

    def run(self) -> None:
        if self.running or self._blocked:
            return
        if not self.files.paths():
            self._warn("태양 프레임(SER 동영상 또는 FITS)을 추가하세요.")
            return
        missing = [p for p in self.files.paths() if not p.is_file()]
        if missing:
            self._warn(f"{', '.join(p.name for p in missing)} 파일을 찾을 수 없습니다.")
            return
        try:
            frames = self.frames()
        except (OSError, ValueError) as error:
            self._warn(f"프레임을 읽을 수 없습니다: {error}")
            return
        if len(frames) < 2:
            self._warn("합성하려면 프레임이 2장 이상 필요합니다. 'SER 프레임 범위'를 확인하세요.")
            return
        if not self.folder_edit.text().strip():
            self._warn("저장할 폴더를 정하세요.")
            return
        output = self.output_path()
        if output.exists() and QMessageBox.question(self, "덮어쓰기", f"{output.name}이(가) 이미 있습니다. 덮어쓸까요?") != QMessageBox.StandardButton.Yes:
            return
        settings = self.settings()
        self._stage = ""
        self._started = time.monotonic()
        self.log.clear()
        sources = self.files.paths()
        videos = sum(is_ser(p) for p in sources)
        self._log(f"시작: 프레임 {len(frames):,}장 (SER {videos}개, FITS {len(sources) - videos}개), 정렬 방식 {self.mode_box.currentText()}")
        self._job = self._make_job(sources, settings, output)
        self._job.start()
        self.progress.setValue(0)
        self.status.setText("작업 프로세스를 준비하는 중…")
        self._set_running(True)
        self._timer.start()

    def _make_job(self, frames, settings, output):
        return TaskJob("solar", (frames, settings, output))

    def cancel(self) -> None:
        if self._job is not None:
            self._job.cancel()
            self.cancel_button.setEnabled(False)
            self.status.setText("취소하는 중…")

    def shutdown(self) -> None:
        """Stop a running job at once (the window is closing)."""
        self._timer.stop()
        if self._job is not None:
            self._job.terminate()
            self._job = None

    def _set_running(self, running: bool) -> None:
        self._sync_buttons()
        self.runningChanged.emit(running)

    def _poll(self) -> None:
        if self._job is None:
            return
        for event in self._job.poll():
            kind = event[0]
            if kind == "progress":
                self._on_progress(*event[1:])
            elif kind == "done":
                self._finish(f"완료 ({time.monotonic() - self._started:.0f}초)")
                self._on_done(event[1])
            elif kind == "cancelled":
                self._finish("취소됨")
                self._log("취소되었습니다.")
            elif kind == "error":
                self._finish("오류")
                self._log(f"오류: {event[1]}")
                if event[2]:
                    self._log(event[2])
                QMessageBox.critical(self, "작업 실패", event[1])

    def _finish(self, status: str) -> None:
        self._timer.stop()
        self._job = None
        self.status.setText(status)
        self._set_running(False)
        prepare_worker()

    def _on_progress(self, stage: str, done: int, total: int, message: str) -> None:
        if stage != self._stage:
            self._stage = stage
            self._log(f"▶ {message or STAGE_LABELS.get(stage, stage)}")
        order = list(STAGE_WEIGHTS)
        total_weight = sum(STAGE_WEIGHTS.values())
        before = sum(STAGE_WEIGHTS[s] for s in order[: order.index(stage)]) if stage in order else 0
        fraction = min(1.0, done / total) if total else 0.0
        self.progress.setValue(round(1000 * (before + STAGE_WEIGHTS.get(stage, 0) * fraction) / total_weight))
        self.status.setText(f"{STAGE_LABELS.get(stage, stage)}  {done:,}/{total:,}   경과 {time.monotonic() - self._started:.0f}초")

    def _on_done(self, result: StepResult) -> None:
        self.progress.setValue(1000)
        for line in result.lines:
            self._log(line)
        self.resultReady.emit(str(result.open_path))
        self.imageSaved.emit(str(result.open_path))
