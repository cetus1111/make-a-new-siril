"""The background-extraction panel: the settings and the run button for the image selected in the library.

The result is saved next to the source as `<name>_bkg.fits`, added to the library (see `library_panel`) and
shown in the viewer, so it can be cleaned again or compared with its source.
"""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from astrokit.background import BackgroundSettings
from astrokit.colour import ColourSettings
from astrokit.gui.library_panel import LibraryPanel
from astrokit.gui.wheel import block_wheel
from astrokit.jobs import TaskJob, prepare_worker
from astrokit.pipeline import StepResult

MODELS = [("다항식", "polynomial"), ("RBF (국소 변화 추종)", "rbf")]
CORRECTIONS = [("빼기 (빛 공해·달빛)", "subtract"), ("나누기 (비네팅)", "divide")]
STAGE_LABELS = {"sample": "배경 샘플 측정", "fit": "배경 곡면 계산", "apply": "배경 제거", "save": "저장",
                "sky": "하늘 밝기 측정", "stars": "별 색 측정"}
STAGE_WEIGHTS = {"sample": 35, "fit": 10, "apply": 35, "save": 20}
COLOUR_WEIGHTS = {"sky": 25, "stars": 25, "apply": 30, "save": 20}


def output_for(source: Path) -> Path:
    return source.with_name(f"{source.stem}_bkg.fits")


def colour_output_for(source: Path) -> Path:
    return source.with_name(f"{source.stem}_color.fits")


class BackgroundPanel(QWidget):
    resultReady = Signal(str)  # the cleaned image, to be shown in the viewer
    runningChanged = Signal(bool)

    def __init__(self, library: LibraryPanel, parent: QWidget | None = None):
        super().__init__(parent)
        self.library = library
        self._job = None
        self._blocked = False
        self._weights = dict(STAGE_WEIGHTS)
        self._stage = ""
        self._started = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._poll)

        self.target_label = QLabel()
        self.target_label.setWordWrap(True)
        self.run_button = QPushButton("선택한 이미지 배경 추출")
        self.run_button.clicked.connect(self.run)
        self.colour_button = QPushButton("선택한 이미지 컬러 보정")
        self.colour_button.setToolTip("컬러(RGB) 합성 결과의 초록 치우침을 없앱니다: 하늘을 회색으로, 별을 흰색으로 맞춥니다")
        self.colour_button.clicked.connect(self.run_colour)
        self.cancel_button = QPushButton("취소")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        run_row = QHBoxLayout()
        run_row.addWidget(self.run_button, 2)
        run_row.addWidget(self.cancel_button, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.status = QLabel("대기 중")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(300)
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.log.setMinimumHeight(90)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.target_label)
        layout.addWidget(self._build_settings())
        layout.addLayout(run_row)
        layout.addWidget(self._build_colour_settings())
        layout.addWidget(self.colour_button)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addWidget(self.log, 1)
        block_wheel(self)
        self.library.selectionChanged.connect(self._on_selection)
        self._sync_buttons()

    # -- settings -----------------------------------------------------------------------------------------

    @staticmethod
    def _combo(items) -> QComboBox:
        box = QComboBox()
        for label, value in items:
            box.addItem(label, value)
        return box

    def _build_settings(self) -> QGroupBox:
        box = QGroupBox("설정")
        form = QFormLayout(box)
        self.model_box = self._combo(MODELS)
        self.model_box.setToolTip("다항식: 부드러운 전체 기울기·휘어짐에 강합니다 (기본).\nRBF: 모서리의 국소적인 빛 번짐처럼 다항식으로 안 맞는 배경도 따라갑니다")
        self.order_spin = QSpinBox()
        self.order_spin.setRange(1, 6)
        self.order_spin.setValue(3)
        self.order_spin.setToolTip("다항식 차수. 1은 기울어진 평면, 높을수록 복잡한 배경을 따라가지만 대상까지 깎을 수 있습니다")
        self.grid_spin = QSpinBox()
        self.grid_spin.setRange(4, 40)
        self.grid_spin.setValue(12)
        self.grid_spin.setToolTip("이미지 긴 변을 몇 칸으로 나눠 배경 밝기를 잴지")
        self.tolerance_spin = QDoubleSpinBox()
        self.tolerance_spin.setRange(1.0, 6.0)
        self.tolerance_spin.setSingleStep(0.1)
        self.tolerance_spin.setDecimals(1)
        self.tolerance_spin.setValue(2.5)
        self.tolerance_spin.setToolTip("곡면보다 이만큼(σ) 넘게 밝은 칸은 성운·은하로 보고 배경에서 뺍니다. 작을수록 엄격합니다.\n"
                                       "모서리의 빛 번짐이 남으면 값을 올리고, 대상이 깎이면 내리세요")
        self.correction_box = self._combo(CORRECTIONS)
        self.correction_box.setToolTip("빼기: 빛 공해·달빛 같은 더해진 그라디언트\n나누기: 비네팅 같은 곱해진 밝기 불균일")
        self.model_box.currentIndexChanged.connect(lambda: self.order_spin.setEnabled(self.model_box.currentData() == "polynomial"))
        self.save_model_box = QCheckBox("제거한 배경 곡면도 파일로 저장")
        form.addRow("곡면 모델", self.model_box)
        form.addRow("다항식 차수", self.order_spin)
        form.addRow("격자 칸 수", self.grid_spin)
        form.addRow("제외 강도 (σ)", self.tolerance_spin)
        form.addRow("보정 방식", self.correction_box)
        form.addRow("", self.save_model_box)
        return box

    def _build_colour_settings(self) -> QGroupBox:
        box = QGroupBox("컬러 보정 (RGB 이미지)")
        layout = QVBoxLayout(box)
        self.neutralize_box = QCheckBox("하늘 중립화 (빈 하늘을 회색으로)")
        self.neutralize_box.setChecked(True)
        self.neutralize_box.setToolTip("채널마다 하늘 밝기를 초록 채널 수준으로 맞춥니다. 빛 공해의 색 치우침이 사라집니다")
        self.white_box = QCheckBox("화이트밸런스 (평균적인 별을 흰색으로)")
        self.white_box.setChecked(True)
        self.white_box.setToolTip("빨강·파랑에 배율을 곱해 별들의 중간 색이 흰색이 되게 합니다.\n"
                                  "별 목록과의 정밀한 비교(측광 색 보정)는 아니므로 색 취향에 맞게 이후에 조절하세요")
        layout.addWidget(self.neutralize_box)
        layout.addWidget(self.white_box)
        return box

    def colour_settings(self) -> ColourSettings:
        return ColourSettings(neutralize=self.neutralize_box.isChecked(), white_balance=self.white_box.isChecked())

    def background_settings(self) -> BackgroundSettings:
        return BackgroundSettings(
            model=self.model_box.currentData(),
            order=self.order_spin.value(),
            grid=self.grid_spin.value(),
            tolerance=self.tolerance_spin.value(),
            correction=self.correction_box.currentData(),
        )

    # -- the library target -------------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._job is not None

    def _on_selection(self) -> None:
        self._sync_buttons()
        if self.library.selected_path() is not None and not self.running and not self._blocked:
            prepare_worker()  # a run is likely next: have the worker process loaded and waiting

    # -- running ------------------------------------------------------------------------------------------

    def set_blocked(self, blocked: bool) -> None:
        """Refuse to start while another panel is running a job."""
        self._blocked = blocked
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        target = self.library.selected_path()
        self.target_label.setText(f"대상: {target.name}" if target else "대상: 라이브러리에서 이미지를 고르세요")
        self.target_label.setToolTip(str(target) if target else "")
        idle = not self.running and not self._blocked and target is not None
        self.run_button.setEnabled(idle)
        self.colour_button.setEnabled(idle)
        self.cancel_button.setEnabled(self.running)
        self.library.set_locked(self.running)

    def _warn(self, text: str) -> None:
        QMessageBox.warning(self, "시작할 수 없음", text)

    def _source(self, what: str) -> Path | None:
        """The selected library image if a job can start on it, else None (after telling the user why)."""
        if self.running or self._blocked:
            return None
        source = self.library.selected_path()
        if source is None:
            self._warn(f"라이브러리에서 {what}할 이미지를 고르세요.\n합성 결과는 자동으로 들어오고, 다른 파일은 '추가…'로 넣을 수 있습니다.")
            return None
        if not source.is_file():
            self._warn(f"{source.name} 파일을 찾을 수 없습니다. 목록에서 제거합니다.")
            self.library.remove_selected()
            return None
        return source

    def run(self) -> None:
        """Clean the selected library image."""
        source = self._source("배경을 제거")
        if source is None:
            return
        output = output_for(source)
        save_model = self.save_model_box.isChecked()
        targets = [output] + ([output.with_name(f"{output.stem}_background.fits")] if save_model else [])
        self._launch("배경 추출", source, targets, "background",
                     (source, self.background_settings(), output, save_model), STAGE_WEIGHTS)

    def run_colour(self) -> None:
        """Colour-balance the selected library image (it must be RGB)."""
        source = self._source("컬러 보정")
        if source is None:
            return
        settings = self.colour_settings()
        if not (settings.neutralize or settings.white_balance):
            self._warn("하늘 중립화나 화이트밸런스 중 하나는 선택하세요.")
            return
        output = colour_output_for(source)
        self._launch("컬러 보정", source, [output], "colour", (source, settings, output), COLOUR_WEIGHTS)

    def _launch(self, title: str, source: Path, targets: list[Path], task: str, args: tuple, weights: dict) -> None:
        existing = [p for p in targets if p.exists()]
        if existing and QMessageBox.question(self, "덮어쓰기", f"{existing[0].name}이(가) 이미 있습니다. 덮어쓸까요?") != QMessageBox.StandardButton.Yes:
            return
        self.log.clear()
        self._log(f"시작: {title} — {source.name}")
        self._weights = dict(weights)
        self._stage = ""
        self._started = time.monotonic()
        self._job = TaskJob(task, args)
        self._job.start()
        self.progress.setValue(0)
        self.status.setText("작업 프로세스를 준비하는 중…")
        self._sync_buttons()
        self._timer.start()
        self.runningChanged.emit(True)

    def cancel(self) -> None:
        if self._job is not None:
            self._job.cancel()
            self.cancel_button.setEnabled(False)
            self.status.setText("취소하는 중…")

    def shutdown(self) -> None:
        """Stop a running job at once (the window is closing; the spare worker is stopped by the pipeline panel)."""
        self._timer.stop()
        if self._job is not None:
            self._job.terminate()
            self._job = None

    def _log(self, text: str) -> None:
        self.log.appendPlainText(text)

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
        self._sync_buttons()
        self.runningChanged.emit(False)
        prepare_worker()

    def _on_progress(self, stage: str, done: int, total: int, message: str) -> None:
        if stage != self._stage:
            self._stage = stage
            self._log(f"▶ {message or STAGE_LABELS.get(stage, stage)}")
        order = list(self._weights)
        total_weight = sum(self._weights.values())
        before = sum(self._weights[s] for s in order[: order.index(stage)]) if stage in order else 0
        fraction = min(1.0, done / total) if total else 0.0
        self.progress.setValue(round(1000 * (before + self._weights.get(stage, 0) * fraction) / total_weight))
        self.status.setText(f"{STAGE_LABELS.get(stage, stage)}   경과 {time.monotonic() - self._started:.0f}초")

    def _on_done(self, result: StepResult) -> None:
        self.progress.setValue(1000)
        for line in result.lines:
            self._log(line)
        self.library.add_image(result.outputs[0])  # the library keeps the result, ready to be cleaned again
        self._log("  → 라이브러리에 추가했습니다")
        if result.open_path is not None:
            self.resultReady.emit(str(result.open_path))
