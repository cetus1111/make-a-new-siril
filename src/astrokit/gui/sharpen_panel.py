"""The sharpening panel: Richardson-Lucy deconvolution of the images selected in the library.

A finished stack is blurred by the telescope and the atmosphere; deconvolution undoes the blur of a given width (see
`astrokit.sharpen`). It works on the images selected in the library (several at once are done one after another) and
saves each as `<name>_sharp.fits`, which goes into the library. Every work tab has its own panel.
"""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from astrokit.gui.batch import BatchJob, BatchMixin
from astrokit.gui.library_panel import LibraryPanel
from astrokit.gui.wheel import block_wheel
from astrokit.jobs import TaskJob, prepare_worker
from astrokit.pipeline import StepResult
from astrokit.sharpen import SharpenSettings

STAGE_LABELS = {"sharpen": "선명화", "save": "저장"}
STAGE_WEIGHTS = {"sharpen": 90, "save": 10}


def output_for(source: Path) -> Path:
    return source.with_name(f"{source.stem}_sharp.fits")


class SharpenPanel(BatchMixin, QWidget):
    resultReady = Signal(str)  # the sharpened image, to be shown in the viewer
    runningChanged = Signal(bool)

    def __init__(self, library: LibraryPanel, parent: QWidget | None = None):
        super().__init__(parent)
        self.library = library
        self._init_batch()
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
        self.run_button = QPushButton("선택한 이미지 선명화")
        self.run_button.setToolTip("합성 결과의 번짐을 되돌립니다 (리처드슨-루시 디컨볼루션)")
        self.run_button.clicked.connect(self.run)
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
        hint = QLabel("합성한 뒤(잡음이 줄어든 상태)에 쓰세요. 결과를 보면서 번짐 폭을 조금씩 바꿔 가며 여러 번 시험해 보세요. "
                      "너무 크게 하면 테두리에 링이 생기고 잡음이 거칠어집니다.")
        hint.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.target_label)
        layout.addWidget(self._build_settings())
        layout.addWidget(hint)
        layout.addLayout(run_row)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addWidget(self.log, 1)
        block_wheel(self)
        self.library.selectionChanged.connect(self._on_selection)
        self._sync_buttons()

    # -- settings -----------------------------------------------------------------------------------------

    def _build_settings(self) -> QGroupBox:
        box = QGroupBox("설정")
        form = QFormLayout(box)
        self.sigma_spin = QDoubleSpinBox()
        self.sigma_spin.setRange(0.3, 12.0)
        self.sigma_spin.setSingleStep(0.1)
        self.sigma_spin.setDecimals(1)
        self.sigma_spin.setValue(2.5)
        self.sigma_spin.setSuffix(" 픽셀")
        self.sigma_spin.setToolTip("되돌릴 번짐의 폭(가우시안 σ). 점 모양의 별이나 흑점 가장자리가 얼마나 퍼져 보이는지에 맞춥니다.\n"
                                   "크게 번진 영상일수록 큰 값을 쓰세요 (보통 1.5~5).")
        self.iterations_spin = QSpinBox()
        self.iterations_spin.setRange(1, 300)
        self.iterations_spin.setValue(50)
        self.iterations_spin.setSuffix(" 회")
        self.iterations_spin.setToolTip("반복할수록 더 선명해지지만 잡음도 늘어납니다")
        self.damping_spin = QDoubleSpinBox()
        self.damping_spin.setRange(0.0, 5.0)
        self.damping_spin.setSingleStep(0.1)
        self.damping_spin.setDecimals(1)
        self.damping_spin.setValue(1.0)
        self.damping_spin.setToolTip("잡음 수준 근처의 작은 차이는 보정하지 않도록 누르는 정도 (0이면 끔).\n잡음이 거칠어지면 올리세요.")
        self.strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.strength_slider.setRange(0, 100)
        self.strength_slider.setValue(100)
        self.strength_label = QLabel("100%")
        self.strength_label.setMinimumWidth(40)
        self.strength_slider.valueChanged.connect(lambda v: self.strength_label.setText(f"{v}%"))
        self.strength_slider.setToolTip("선명화한 결과를 원본에 섞는 비율")
        row = QHBoxLayout()
        row.addWidget(self.strength_slider, 1)
        row.addWidget(self.strength_label)
        form.addRow("번짐 폭 (σ)", self.sigma_spin)
        form.addRow("반복", self.iterations_spin)
        form.addRow("잡음 억제", self.damping_spin)
        form.addRow("적용 강도", row)
        return box

    def sharpen_settings(self) -> SharpenSettings:
        return SharpenSettings(sigma=self.sigma_spin.value(), iterations=self.iterations_spin.value(),
                               damping=self.damping_spin.value(), strength=self.strength_slider.value() / 100)

    # -- the library target -------------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._job is not None

    def _on_selection(self) -> None:
        self._sync_buttons()
        if self.library.selected_path() is not None and not self.running and not self._blocked:
            prepare_worker()

    def set_blocked(self, blocked: bool) -> None:
        """Refuse to start while another panel is running a job."""
        self._blocked = blocked
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        target = self.library.selected_path()
        chosen = self.library.selected_paths()
        if len(chosen) > 1:
            self.target_label.setText(f"대상: 이미지 {len(chosen)}개 (일괄 처리)")
            self.target_label.setToolTip("\n".join(p.name for p in chosen))
        else:
            self.target_label.setText(f"대상: {target.name}" if target else "대상: 라이브러리에서 이미지를 고르세요")
            self.target_label.setToolTip(str(target) if target else "")
        self.run_button.setEnabled(not self.running and not self._blocked and target is not None)
        self.cancel_button.setEnabled(self.running)
        self.library.set_locked(self.running)

    def _warn(self, text: str) -> None:
        QMessageBox.warning(self, "시작할 수 없음", text)

    # -- running ------------------------------------------------------------------------------------------

    def run(self) -> None:
        """Sharpen the selected library images (one after another when several are selected)."""
        if self.running or self._blocked:
            return
        sources = self.library.selected_paths()
        if not sources:
            self._warn("라이브러리에서 선명화할 이미지를 고르세요.\n합성·배경 추출·노이즈 제거 결과는 자동으로 들어오고, 다른 파일은 '추가…'로 넣을 수 있습니다.")
            return
        missing = [p for p in sources if not p.is_file()]
        if missing:
            self._warn(f"{', '.join(p.name for p in missing)} 파일을 찾을 수 없습니다. 목록에서 제거합니다.")
            self.library.remove_selected()
            return
        settings = self.sharpen_settings()
        self._start_batch([BatchJob("선명화", source, [output_for(source)], "sharpen", (source, settings, output_for(source)),
                                    STAGE_WEIGHTS) for source in sources])

    def _make_job(self, task: str, args: tuple):
        return TaskJob(task, args)

    def _prepare_worker(self) -> None:
        prepare_worker()

    def _log(self, text: str) -> None:
        self.log.appendPlainText(text)

    def _on_progress(self, stage: str, done: int, total: int, message: str) -> None:
        if stage != self._stage:
            self._stage = stage
            self._log(f"▶ {message or STAGE_LABELS.get(stage, stage)}")
        order = list(STAGE_WEIGHTS)
        total_weight = sum(STAGE_WEIGHTS.values())
        before = sum(STAGE_WEIGHTS[s] for s in order[: order.index(stage)]) if stage in order else 0
        fraction = min(1.0, done / total) if total else 0.0
        self._set_progress((before + STAGE_WEIGHTS.get(stage, 0) * fraction) / total_weight)
        self.status.setText(f"{self._batch_prefix()}{STAGE_LABELS.get(stage, stage)}   경과 {time.monotonic() - self._started:.0f}초")

    def _on_done(self, result: StepResult) -> None:
        self._set_progress(1.0)
        for line in result.lines:
            self._log(line)
        self.library.add_image(result.outputs[0])  # the finished image stays in the library
        self._log("  → 라이브러리에 추가했습니다")
        if result.open_path is not None:
            self.resultReady.emit(str(result.open_path))
