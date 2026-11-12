"""The colour-balance panel: the last step of the work, after the background and the noise.

A colour-camera stack looks green (the sensor sees most in green and the sky glow has its own colour). This step lowers
every channel's sky to green's level and scales red and blue until the typical star is white (see `astrokit.colour`).
It works on the images selected in the library (several at once are done one after another) and saves each as
`<name>_color.fits`, which goes into the library. Every work tab has its own panel.
"""

from __future__ import annotations

import time
from pathlib import Path

from astropy.io import fits
from PySide6.QtCore import QTimer, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from astrokit.colour import ColourSettings
from astrokit.gui.batch import BatchJob, BatchMixin
from astrokit.gui.library_panel import LibraryPanel
from astrokit.gui.wheel import block_wheel
from astrokit.jobs import TaskJob, prepare_worker
from astrokit.pipeline import StepResult

STAGE_LABELS = {"sky": "하늘 밝기 측정", "stars": "별 색 측정", "apply": "색 보정", "save": "저장"}
STAGE_WEIGHTS = {"sky": 25, "stars": 25, "apply": 30, "save": 20}


def output_for(source: Path) -> Path:
    return source.with_name(f"{source.stem}_color.fits")


def is_colour(path: Path) -> bool:
    """True if the FITS file holds a three-channel (RGB) image; False for mono images and unreadable files."""
    try:
        header = fits.getheader(path)
        return int(header.get("NAXIS", 2)) >= 3 and int(header.get("NAXIS3", 1)) == 3
    except Exception:
        return False


class ColourPanel(BatchMixin, QWidget):
    resultReady = Signal(str)  # the balanced image, to be shown in the viewer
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
        self.run_button = QPushButton("선택한 이미지 컬러 보정")
        self.run_button.setToolTip("컬러(RGB) 합성 결과의 초록 치우침을 없앱니다: 하늘을 회색으로, 별을 흰색으로 맞춥니다")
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
        hint = QLabel("컬러 카메라 이미지(RGB)에만 쓸 수 있습니다. 배경 제거와 노이즈 제거를 마친 뒤 마지막 단계로 하세요.")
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
        """Colour-balance the selected library images (one after another when several are selected)."""
        if self.running or self._blocked:
            return
        sources = self.library.selected_paths()
        if not sources:
            self._warn("라이브러리에서 컬러 보정할 이미지를 고르세요.\n합성·배경 추출·노이즈 제거 결과는 자동으로 들어오고, 다른 파일은 '추가…'로 넣을 수 있습니다.")
            return
        missing = [p for p in sources if not p.is_file()]
        if missing:
            self._warn(f"{', '.join(p.name for p in missing)} 파일을 찾을 수 없습니다. 목록에서 제거합니다.")
            self.library.remove_selected()
            return
        settings = self.colour_settings()
        if not (settings.neutralize or settings.white_balance):
            self._warn("하늘 중립화나 화이트밸런스 중 하나는 선택하세요.")
            return
        mono = [p for p in sources if not is_colour(p)]
        if mono:
            self._warn("컬러(RGB 3채널) 이미지가 아닌 파일이 있습니다:\n" + "\n".join(p.name for p in mono)
                       + "\n\n컬러 카메라 원본을 합성한 결과에만 쓸 수 있습니다. 해당 파일을 선택에서 빼고 다시 실행하세요.")
            return
        self._start_batch([BatchJob("컬러 보정", source, [output_for(source)], "colour", (source, settings, output_for(source)),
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
