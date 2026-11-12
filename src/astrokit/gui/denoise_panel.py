"""The noise-reduction panel: settings and the run button for the image selected in the library.

The result is saved next to the source as `<name>_dn.fits`, added to the library (see `library_panel`) and shown in the
viewer, so the next step (colour balance) can take it from there. Every work tab has its own panel.
"""

from __future__ import annotations

import time
from pathlib import Path

from astropy.io import fits
from PySide6.QtCore import Qt, QTimer, Signal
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
    QSlider,
    QVBoxLayout,
    QWidget,
)

from astrokit import ai_denoise
from astrokit import settings as app_settings
from astrokit.denoise import DenoiseSettings
from astrokit.gui.library_panel import LibraryPanel
from astrokit.gui.wheel import block_wheel
from astrokit.jobs import TaskJob, prepare_worker
from astrokit.pipeline import StepResult

METHODS = [("AI (GraXpert 모델)", "ai"), ("웨이블릿 (빠름, 모델 불필요)", "wavelet")]
OVERLAPS = [("빠름 (겹침 16)", 16), ("보통 (겹침 32)", 32), ("정밀 (겹침 64)", 64)]
STAGE_LABELS = {"denoise": "노이즈 제거", "save": "저장"}
STAGE_WEIGHTS = {"denoise": 92, "save": 8}
AI_MODEL_KEY = "ai_denoise_model"  # the model file chosen by hand, remembered in settings.json
SECONDS_PER_TILE = 1.1  # measured on a laptop CPU (Core Ultra 7); only used for the estimate shown to the user


def output_for(source: Path) -> Path:
    return source.with_name(f"{source.stem}_dn.fits")


def estimate_seconds(path: Path) -> float | None:
    """Rough time of an AI run on this image, from its FITS header (None if it cannot be read)."""
    try:
        header = fits.getheader(path)
        width, height = int(header["NAXIS1"]), int(header["NAXIS2"])
        planes = int(header.get("NAXIS3", 1)) if header.get("NAXIS", 2) >= 3 else 1
    except Exception:
        return None
    groups = 1 if planes == 3 else planes
    return groups * ai_denoise.tile_count(height, width) * SECONDS_PER_TILE


def format_duration(seconds: float) -> str:
    if seconds < 90:
        return f"약 {max(1, round(seconds))}초"
    return f"약 {round(seconds / 60)}분"


class DenoisePanel(QWidget):
    resultReady = Signal(str)  # the cleaned image, to be shown in the viewer
    runningChanged = Signal(bool)

    def __init__(self, library: LibraryPanel, parent: QWidget | None = None):
        super().__init__(parent)
        self.library = library
        self._job = None
        self._blocked = False
        self._stage = ""
        self._started = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._poll)

        self.target_label = QLabel()
        self.target_label.setWordWrap(True)
        self.run_button = QPushButton("선택한 이미지 노이즈 제거")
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

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.target_label)
        layout.addWidget(self._build_settings())
        layout.addLayout(run_row)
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
        self.method_box = self._combo(METHODS)
        self.method_box.setToolTip("AI: GraXpert의 노이즈 제거 모델. 별과 희미한 구조를 잘 지키지만 CPU에서는 느립니다 (컬러 6MP 약 2~3분).\n"
                                   "웨이블릿: 별도 파일 없이 1~2초에 끝나는 고전적인 방식입니다")
        self.strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.strength_slider.setRange(0, 100)
        self.strength_slider.setValue(100)
        self.strength_slider.setToolTip("결과를 얼마나 쓸지: 100%는 노이즈 제거 결과 그대로, 50%는 결과와 원본을 절반씩 섞습니다")
        self.strength_label = QLabel("100%")
        self.strength_slider.valueChanged.connect(lambda v: self.strength_label.setText(f"{v}%"))
        strength_row = QHBoxLayout()
        strength_row.addWidget(self.strength_slider, 1)
        strength_row.addWidget(self.strength_label)
        self.overlap_box = self._combo(OVERLAPS)
        self.overlap_box.setCurrentIndex(1)
        self.overlap_box.setToolTip("AI는 이미지를 256×256 조각으로 나눠 처리합니다. 겹침이 작을수록 조각 수가 줄어 빨라집니다 (이음매는 16에서도 보이지 않았습니다)")
        self.ai_model_edit = QLineEdit(str(app_settings.load().get(AI_MODEL_KEY) or ""))
        self.ai_model_edit.setPlaceholderText("자동 (GraXpert 폴더에서 찾기)")
        self.ai_model_edit.setToolTip("GraXpert에서 받은 노이즈 제거 모델(model.onnx)의 위치. 비워 두면 GraXpert의 모델 폴더에서 찾습니다.\n"
                                      "모델 파일은 프로그램에 들어 있지 않으며 GraXpert 팀의 라이선스(CC BY-NC-SA 4.0: 비영리)를 따릅니다")
        self.ai_model_edit.editingFinished.connect(self._ai_model_changed)
        self.ai_browse = QPushButton("…")
        self.ai_browse.setFixedWidth(32)
        self.ai_browse.clicked.connect(self._choose_ai_model)
        self.ai_row = QWidget()
        ai_layout = QHBoxLayout(self.ai_row)
        ai_layout.setContentsMargins(0, 0, 0, 0)
        ai_layout.addWidget(self.ai_model_edit, 1)
        ai_layout.addWidget(self.ai_browse)
        self.ai_status = QLabel()
        self.ai_status.setWordWrap(True)
        self.estimate_label = QLabel()
        self.estimate_label.setWordWrap(True)
        self.method_box.currentIndexChanged.connect(self._sync_method_controls)
        form.addRow("방식", self.method_box)
        form.addRow("적용 강도", strength_row)
        form.addRow("AI 모델 파일", self.ai_row)
        form.addRow("", self.ai_status)
        form.addRow("처리 방식", self.overlap_box)
        form.addRow("", self.estimate_label)
        self._form = form
        self._sync_method_controls()
        return box

    def _sync_method_controls(self) -> None:
        ai = self.method_box.currentData() == "ai"
        for widget in (self.ai_row, self.ai_status, self.overlap_box, self.estimate_label):
            widget.setVisible(ai)
            label = self._form.labelForField(widget)
            if label is not None:
                label.setVisible(ai)
        self._refresh_ai_status()
        self._refresh_estimate()

    def _refresh_ai_status(self) -> None:
        if not ai_denoise.runtime_available():
            self.ai_status.setText("⚠ onnxruntime이 설치되어 있지 않습니다 (pip install onnxruntime)")
            return
        found = ai_denoise.find_model(self.ai_model_edit.text().strip() or None)
        if found is None:
            manual = bool(self.ai_model_edit.text().strip())
            self.ai_status.setText("⚠ 지정한 파일이 없습니다" if manual else "⚠ GraXpert의 노이즈 제거 모델을 찾지 못했습니다. '…'로 model.onnx를 지정하세요")
        else:
            self.ai_status.setText(f"모델: {found.parent.name}\\{found.name}")
            self.ai_status.setToolTip(str(found))

    def _refresh_estimate(self) -> None:
        target = self.library.selected_path()
        seconds = estimate_seconds(target) if target is not None and target.is_file() else None
        self.estimate_label.setText(f"예상 시간: {format_duration(seconds)} (이 PC 기준 대략)" if seconds else "")

    def _ai_model_changed(self) -> None:
        values = app_settings.load()
        text = self.ai_model_edit.text().strip()
        if text:
            values[AI_MODEL_KEY] = text
        else:
            values.pop(AI_MODEL_KEY, None)
        app_settings.save(values)
        self._refresh_ai_status()

    def _choose_ai_model(self) -> None:
        folders = [p for p in ai_denoise.graxpert_model_folders() if p.is_dir()]
        start = app_settings.start_folder(self.ai_model_edit.text().strip() or (folders[0] if folders else None))
        name, _ = QFileDialog.getOpenFileName(self, "노이즈 제거 AI 모델 선택", start, "ONNX 모델 (*.onnx);;모든 파일 (*)")
        if name:
            self.ai_model_edit.setText(name)
            self._ai_model_changed()

    def denoise_settings(self) -> DenoiseSettings:
        return DenoiseSettings(
            method=self.method_box.currentData(),
            strength=self.strength_slider.value() / 100.0,
            ai_model=self.ai_model_edit.text().strip(),
            overlap=self.overlap_box.currentData(),
        )

    # -- the library target -------------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._job is not None

    def _on_selection(self) -> None:
        self._sync_buttons()
        self._refresh_estimate()
        if self.library.selected_path() is not None and not self.running and not self._blocked:
            prepare_worker()

    # -- running ------------------------------------------------------------------------------------------

    def set_blocked(self, blocked: bool) -> None:
        """Refuse to start while another panel is running a job."""
        self._blocked = blocked
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        target = self.library.selected_path()
        self.target_label.setText(f"대상: {target.name}" if target else "대상: 라이브러리에서 이미지를 고르세요")
        self.target_label.setToolTip(str(target) if target else "")
        self.run_button.setEnabled(not self.running and not self._blocked and target is not None)
        self.cancel_button.setEnabled(self.running)
        self.library.set_locked(self.running)

    def _warn(self, text: str) -> None:
        QMessageBox.warning(self, "시작할 수 없음", text)

    def run(self) -> None:
        """Reduce the noise of the selected library image."""
        if self.running or self._blocked:
            return
        source = self.library.selected_path()
        if source is None:
            self._warn("라이브러리에서 노이즈를 제거할 이미지를 고르세요.\n합성·배경 추출 결과는 자동으로 들어오고, 다른 파일은 '추가…'로 넣을 수 있습니다.")
            return
        if not source.is_file():
            self._warn(f"{source.name} 파일을 찾을 수 없습니다. 목록에서 제거합니다.")
            self.library.remove_selected()
            return
        settings = self.denoise_settings()
        if settings.method == "ai":
            if not ai_denoise.runtime_available():
                self._warn("AI 노이즈 제거에는 onnxruntime이 필요합니다.\n\n명령 프롬프트에서  pip install onnxruntime  으로 설치한 뒤 다시 실행하세요.")
                return
            if ai_denoise.find_model(settings.ai_model or None) is None:
                self._warn("노이즈 제거 AI 모델 파일을 찾지 못했습니다.\nGraXpert에서 받은 model.onnx의 위치를 'AI 모델 파일'에 지정하세요.")
                return
        output = output_for(source)
        if output.exists() and QMessageBox.question(self, "덮어쓰기", f"{output.name}이(가) 이미 있습니다. 덮어쓸까요?") != QMessageBox.StandardButton.Yes:
            return
        self.log.clear()
        self._log(f"시작: 노이즈 제거 — {source.name}")
        self._stage = ""
        self._started = time.monotonic()
        self._job = TaskJob("denoise", (source, settings, output))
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
        """Stop a running job at once (the window is closing)."""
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
        order = list(STAGE_WEIGHTS)
        total_weight = sum(STAGE_WEIGHTS.values())
        before = sum(STAGE_WEIGHTS[s] for s in order[: order.index(stage)]) if stage in order else 0
        fraction = min(1.0, done / total) if total else 0.0
        self.progress.setValue(round(1000 * (before + STAGE_WEIGHTS.get(stage, 0) * fraction) / total_weight))
        elapsed = time.monotonic() - self._started
        detail = f"   {done}/{total}" if stage == "denoise" and total > 1 else ""
        remaining = ""
        if stage == "denoise" and 0 < done < total and elapsed > 5:
            remaining = f"   남은 시간 {format_duration(elapsed / done * (total - done))}"
        self.status.setText(f"{STAGE_LABELS.get(stage, stage)}{detail}   경과 {elapsed:.0f}초{remaining}")

    def _on_done(self, result: StepResult) -> None:
        self.progress.setValue(1000)
        for line in result.lines:
            self._log(line)
        self.library.add_image(result.outputs[0])  # the library keeps the result: colour balance takes it from there
        self._log("  → 라이브러리에 추가했습니다")
        if result.open_path is not None:
            self.resultReady.emit(str(result.open_path))
