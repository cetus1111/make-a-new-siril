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

from astrokit import ai_background
from astrokit import settings as app_settings
from astrokit.background import BackgroundGrid, BackgroundSettings
from astrokit.colour import ColourSettings
from astrokit.gui.library_panel import LibraryPanel
from astrokit.gui.wheel import block_wheel
from astrokit.jobs import TaskJob, prepare_worker
from astrokit.pipeline import StepResult

MODELS = [("다항식", "polynomial"), ("RBF (국소 변화 추종)", "rbf"), ("AI (GraXpert 모델)", "ai")]
CORRECTIONS = [("빼기 (빛 공해·달빛)", "subtract"), ("나누기 (비네팅)", "divide")]
STAGE_LABELS = {"sample": "배경 샘플 측정", "fit": "배경 곡면 계산", "apply": "배경 제거", "save": "저장",
                "sky": "하늘 밝기 측정", "stars": "별 색 측정", "infer": "AI 배경 추정"}
STAGE_WEIGHTS = {"sample": 35, "fit": 10, "apply": 35, "save": 20}
COLOUR_WEIGHTS = {"sky": 25, "stars": 25, "apply": 30, "save": 20}
GRID_WEIGHTS = {"sample": 75, "fit": 25}
AI_WEIGHTS = {"infer": 60, "apply": 20, "save": 20}
AI_MODEL_KEY = "ai_background_model"  # the model file chosen by hand, remembered in settings.json


def output_for(source: Path) -> Path:
    return source.with_name(f"{source.stem}_bkg.fits")


def colour_output_for(source: Path) -> Path:
    return source.with_name(f"{source.stem}_color.fits")


class BackgroundPanel(QWidget):
    resultReady = Signal(str)  # the cleaned image, to be shown in the viewer
    runningChanged = Signal(bool)
    gridChanged = Signal()  # the sample grid was computed, edited or cleared
    editModeChanged = Signal(bool)  # the user switched grid editing on or off

    def __init__(self, library: LibraryPanel, parent: QWidget | None = None):
        super().__init__(parent)
        self.library = library
        self._job = None
        self._blocked = False
        self._weights = dict(STAGE_WEIGHTS)
        self._stage = ""
        self._started = 0.0
        self.grid: BackgroundGrid | None = None  # the sample points of step 1 (edited in the viewer)
        self.grid_image: Path | None = None  # the image they were computed for
        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._poll)

        self.target_label = QLabel()
        self.target_label.setWordWrap(True)
        self.run_button = QPushButton("한 번에 실행 (자동 격자)")
        self.run_button.setToolTip("격자 계산과 보정을 이어서 실행합니다. 격자를 직접 손보려면 아래 ① → ② 순서로 하세요")
        self.run_button.clicked.connect(self.run)
        self.grid_button = QPushButton("① 격자 계산")
        self.grid_button.setToolTip("배경으로 쓸 샘플 점을 자동으로 찾아 이미지 위에 표시합니다 (다항식·RBF). 아직 이미지는 바뀌지 않습니다")
        self.grid_button.clicked.connect(self.run_grid)
        self.apply_button = QPushButton("② 격자로 배경 보정")
        self.apply_button.setToolTip("켜져 있는 격자 점으로 배경 곡면을 맞춰 이미지에서 빼고 *_bkg.fits로 저장합니다 (AI 모델은 격자 없이 바로 실행)")
        self.apply_button.clicked.connect(self.run_apply)
        self.clear_grid_button = QPushButton("격자 지우기")
        self.clear_grid_button.clicked.connect(self.clear_grid)
        self.edit_box = QCheckBox("격자 편집")
        self.edit_box.setToolTip("이미지에서: 빈 곳 클릭=점 추가 · 점 끌기=이동 · 오른쪽 클릭=삭제 · 점 더블클릭=켜기/끄기 (빈 곳 끌기는 화면 이동)")
        self.edit_box.toggled.connect(self.editModeChanged)
        self.grid_label = QLabel()
        self.grid_label.setWordWrap(True)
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
        layout.addWidget(self._build_grid_group())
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
        self.model_box.setToolTip("다항식: 부드러운 전체 기울기·휘어짐에 강합니다 (기본).\nRBF: 모서리의 국소적인 빛 번짐처럼 다항식으로 안 맞는 배경도 따라갑니다\n"
                                  "AI: GraXpert의 배경 추출 모델이 이미지 전체를 보고 배경을 추정합니다 (격자·차수 설정은 쓰지 않습니다)")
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
        self.ai_model_edit = QLineEdit(str(app_settings.load().get(AI_MODEL_KEY) or ""))
        self.ai_model_edit.setPlaceholderText("자동 (GraXpert 폴더에서 찾기)")
        self.ai_model_edit.setToolTip("GraXpert에서 받은 배경 추출 모델(model.onnx)의 위치. 비워 두면 GraXpert의 모델 폴더에서 찾습니다.\n"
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
        self.model_box.currentIndexChanged.connect(self._sync_model_controls)
        self.save_model_box = QCheckBox("제거한 배경 곡면도 파일로 저장")
        form.addRow("곡면 모델", self.model_box)
        form.addRow("AI 모델 파일", self.ai_row)
        form.addRow("", self.ai_status)
        form.addRow("다항식 차수", self.order_spin)
        form.addRow("격자 칸 수", self.grid_spin)
        form.addRow("제외 강도 (σ)", self.tolerance_spin)
        form.addRow("보정 방식", self.correction_box)
        form.addRow("", self.save_model_box)
        self._form = form
        self._sync_model_controls()
        return box

    def _sync_model_controls(self) -> None:
        """Only the settings the chosen surface model uses are active."""
        model = self.model_box.currentData()
        ai = model == "ai"
        self.order_spin.setEnabled(model == "polynomial")
        self.grid_spin.setEnabled(not ai)
        if hasattr(self, "grid_button"):
            self._sync_buttons()
        self.tolerance_spin.setEnabled(not ai)
        for widget in (self.ai_row, self.ai_status):
            widget.setVisible(ai)
            label = self._form.labelForField(widget)
            if label is not None:
                label.setVisible(ai)
        self._refresh_ai_status()

    def _refresh_ai_status(self) -> None:
        if not ai_background.runtime_available():
            self.ai_status.setText("⚠ onnxruntime이 설치되어 있지 않습니다 (pip install onnxruntime)")
            return
        found = ai_background.find_model(self.ai_model_edit.text().strip() or None)
        if found is None:
            manual = bool(self.ai_model_edit.text().strip())
            self.ai_status.setText("⚠ 지정한 파일이 없습니다" if manual else "⚠ GraXpert의 배경 모델을 찾지 못했습니다. '…'로 model.onnx를 지정하세요")
        else:
            self.ai_status.setText(f"모델: {found.parent.name}\\{found.name}")
            self.ai_status.setToolTip(str(found))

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
        folders = [p for p in ai_background.graxpert_model_folders() if p.is_dir()]
        start = app_settings.start_folder(self.ai_model_edit.text().strip() or (folders[0] if folders else None))
        name, _ = QFileDialog.getOpenFileName(self, "배경 추출 AI 모델 선택", start, "ONNX 모델 (*.onnx);;모든 파일 (*)")
        if name:
            self.ai_model_edit.setText(name)
            self._ai_model_changed()

    def _build_grid_group(self) -> QGroupBox:
        box = QGroupBox("격자 방식 (다항식 · RBF)")
        layout = QVBoxLayout(box)
        top = QHBoxLayout()
        top.addWidget(self.grid_button, 1)
        top.addWidget(self.clear_grid_button)
        layout.addLayout(top)
        layout.addWidget(self.edit_box)
        layout.addWidget(self.grid_label)
        layout.addWidget(self.apply_button)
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
            ai_model=self.ai_model_edit.text().strip(),
        )

    # -- the library target -------------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._job is not None

    def _on_selection(self) -> None:
        if self.grid is not None and self.library.selected_path() != self.grid_image:
            self._set_grid(None, None)  # points belong to one image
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
        ai = self.model_box.currentData() == "ai"
        self.run_button.setEnabled(idle)
        self.colour_button.setEnabled(idle)
        self.grid_button.setEnabled(idle and not ai)
        self.apply_button.setEnabled(idle and (ai or (self.grid is not None and self.grid_image == target)))
        self.clear_grid_button.setEnabled(self.grid is not None and not self.running)
        self.edit_box.setEnabled(self.grid is not None)
        self._refresh_grid_label()
        self.cancel_button.setEnabled(self.running)
        self.library.set_locked(self.running)

    def _warn(self, text: str) -> None:
        QMessageBox.warning(self, "시작할 수 없음", text)

    # -- the sample grid ----------------------------------------------------------------------------------

    @property
    def edit_mode(self) -> bool:
        return self.edit_box.isChecked() and self.grid is not None

    def _set_grid(self, grid: BackgroundGrid | None, image: Path | None) -> None:
        self.grid, self.grid_image = grid, image
        if grid is None and self.edit_box.isChecked():
            self.edit_box.setChecked(False)
        self.gridChanged.emit()
        self._sync_buttons()

    def _refresh_grid_label(self) -> None:
        if self.grid is None:
            self.grid_label.setText("격자 없음: ① 격자 계산을 누르세요")
        else:
            self.grid_label.setText(f"점 {len(self.grid)}개 중 {self.grid.active}개 켜짐 (측정 상자 {self.grid.box}픽셀)")

    def clear_grid(self) -> None:
        self._set_grid(None, None)

    # edits made in the viewer (image coordinates)
    def grid_add(self, x: float, y: float) -> None:
        if self.grid is not None:
            self.grid.add(x, y)
            self._grid_edited()

    def grid_move(self, index: int, x: float, y: float) -> None:
        if self.grid is not None and 0 <= index < len(self.grid):
            self.grid.move(index, x, y)
            self._grid_edited()

    def grid_remove(self, index: int) -> None:
        if self.grid is not None and 0 <= index < len(self.grid):
            self.grid.remove(index)
            self._grid_edited()

    def grid_toggle(self, index: int) -> None:
        if self.grid is not None and 0 <= index < len(self.grid):
            self.grid.toggle(index)
            self._grid_edited()

    def _grid_edited(self) -> None:
        self._refresh_grid_label()
        self.gridChanged.emit()
        self._sync_buttons()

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
        settings = self.background_settings()
        if settings.model == "ai":
            if not ai_background.runtime_available():
                self._warn("AI 배경 추출에는 onnxruntime이 필요합니다.\n\n명령 프롬프트에서  pip install onnxruntime  으로 설치한 뒤 다시 실행하세요.")
                return
            if ai_background.find_model(settings.ai_model or None) is None:
                self._warn("배경 추출 AI 모델 파일을 찾지 못했습니다.\nGraXpert에서 받은 model.onnx의 위치를 'AI 모델 파일'에 지정하세요.")
                return
        output = output_for(source)
        save_model = self.save_model_box.isChecked()
        targets = [output] + ([output.with_name(f"{output.stem}_background.fits")] if save_model else [])
        self._launch("배경 추출", source, targets, "background", (source, settings, output, save_model),
                     AI_WEIGHTS if settings.model == "ai" else STAGE_WEIGHTS)

    def run_grid(self) -> None:
        """Step 1: compute the sample grid of the selected image and show it for editing."""
        source = self._source("격자를 계산")
        if source is None:
            return
        settings = self.background_settings()
        if settings.model == "ai":
            self._warn("AI 모델은 격자를 쓰지 않습니다. 곡면 모델을 다항식이나 RBF로 바꾸거나 '한 번에 실행'을 누르세요.")
            return
        self._launch("격자 계산", source, [], "background_grid", (source, settings), GRID_WEIGHTS)

    def run_apply(self) -> None:
        """Step 2: fit the surface through the (edited) grid and correct the image."""
        if self.model_box.currentData() == "ai":
            self.run()  # the AI model needs no grid
            return
        source = self._source("배경을 보정")
        if source is None:
            return
        if self.grid is None or self.grid_image != source:
            self._warn("먼저 '① 격자 계산'으로 이 이미지의 격자를 만드세요.")
            return
        settings = self.background_settings()
        output = output_for(source)
        save_model = self.save_model_box.isChecked()
        targets = [output] + ([output.with_name(f"{output.stem}_background.fits")] if save_model else [])
        self._launch("배경 보정", source, targets, "background", (source, settings, output, save_model, self.grid.copy()),
                     STAGE_WEIGHTS)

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
        if result.kind == "background_grid":  # step 1 writes no file: the grid is kept for editing and step 2
            self._set_grid(result.data, Path(result.open_path))
            self.edit_box.setChecked(True)
            self._log("  → 이미지 위의 점을 고친 뒤 '② 격자로 배경 보정'을 누르세요")
            self.resultReady.emit(str(result.open_path))
            return
        self.library.add_image(result.outputs[0])  # the library keeps the result, ready to be cleaned again
        self._log("  → 라이브러리에 추가했습니다")
        if result.open_path is not None:
            self.resultReady.emit(str(result.open_path))
