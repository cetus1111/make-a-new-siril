"""The background-extraction panel: a library of finished images and the settings to clean one of them.

Every finished image (stack results, earlier background extractions, files added by hand) goes into the
library, which is remembered between sessions. The image selected there is the one that gets cleaned; the
result is saved next to it as `<name>_bkg.fits`, added to the library and shown in the viewer, so it can be
cleaned again or compared with its source.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from astrokit.background import BackgroundSettings
from astrokit.gui.wheel import block_wheel
from astrokit.jobs import TaskJob, prepare_worker
from astrokit.pipeline import StepResult

FITS_SUFFIXES = {".fits", ".fit", ".fts", ".fz"}
FITS_FILTER = "FITS 이미지 (*.fits *.fit *.fts *.fz);;모든 파일 (*)"
MODELS = [("다항식", "polynomial"), ("RBF (국소 변화 추종)", "rbf")]
CORRECTIONS = [("빼기 (빛 공해·달빛)", "subtract"), ("나누기 (비네팅)", "divide")]
STAGE_LABELS = {"sample": "배경 샘플 측정", "fit": "배경 곡면 계산", "apply": "배경 제거", "save": "저장"}
STAGE_WEIGHTS = {"sample": 35, "fit": 10, "apply": 35, "save": 20}


def default_store() -> Path:
    """Where the library is remembered (ASTROKIT_DATA_DIR overrides the per-user application data folder)."""
    base = os.environ.get("ASTROKIT_DATA_DIR") or (Path(os.environ.get("APPDATA") or Path.home()) / "Astrokit")
    return Path(base) / "image_library.json"


def output_for(source: Path) -> Path:
    return source.with_name(f"{source.stem}_bkg.fits")


class BackgroundPanel(QWidget):
    resultReady = Signal(str)  # the cleaned image, to be shown in the viewer
    openRequested = Signal(str)  # a library entry was double-clicked
    runningChanged = Signal(bool)
    libraryChanged = Signal()

    def __init__(self, parent: QWidget | None = None, store: Path | None = None):
        super().__init__(parent)
        self._store = default_store() if store is None else Path(store)
        self._job = None
        self._blocked = False
        self._weights = dict(STAGE_WEIGHTS)
        self._stage = ""
        self._started = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._poll)

        self.library = QListWidget()
        self.library.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.library.setMinimumHeight(90)
        self.library.itemDoubleClicked.connect(lambda item: self.openRequested.emit(item.data(Qt.ItemDataRole.UserRole)))
        self.library.itemSelectionChanged.connect(self._on_selection)
        self.add_button = QPushButton("추가…")
        self.add_button.setToolTip("라이브러리에 이미지 파일을 직접 추가합니다. 합성 결과와 배경 추출 결과는 자동으로 들어옵니다")
        self.add_button.clicked.connect(self._choose_files)
        self.remove_button = QPushButton("목록에서 제거")
        self.remove_button.setToolTip("라이브러리 목록에서만 뺍니다. 파일은 지우지 않습니다")
        self.remove_button.clicked.connect(self.remove_selected)
        buttons = QHBoxLayout()
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.remove_button)
        self.library_box = QGroupBox()
        box_layout = QVBoxLayout(self.library_box)
        box_layout.addWidget(self.library)
        box_layout.addLayout(buttons)
        hint = QLabel("선택한 이미지가 배경 추출 대상입니다. 더블클릭하면 뷰어에 열립니다.")
        hint.setWordWrap(True)
        box_layout.addWidget(hint)

        self.run_button = QPushButton("선택한 이미지 배경 추출")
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
        layout.addWidget(self.library_box, 2)
        layout.addWidget(self._build_settings())
        layout.addLayout(run_row)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addWidget(self.log, 1)
        block_wheel(self)
        self._load()
        self._refresh_title()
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

    def background_settings(self) -> BackgroundSettings:
        return BackgroundSettings(
            model=self.model_box.currentData(),
            order=self.order_spin.value(),
            grid=self.grid_spin.value(),
            tolerance=self.tolerance_spin.value(),
            correction=self.correction_box.currentData(),
        )

    # -- the library --------------------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._job is not None

    def images(self) -> list[Path]:
        return [Path(self.library.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(self.library.count())]

    def selected_path(self) -> Path | None:
        items = self.library.selectedItems()
        return Path(items[0].data(Qt.ItemDataRole.UserRole)) if items else None

    def add_image(self, path, select: bool = True) -> bool:
        """Put an image into the library (once) and select it; returns False for files that are not FITS images."""
        path = Path(path)
        if path.suffix.lower() not in FITS_SUFFIXES:
            return False
        if path not in self.images():
            self.library.addItem(path.name)
            item = self.library.item(self.library.count() - 1)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setToolTip(str(path))
            self._library_changed()
        if select:
            self.library.setCurrentRow(self.images().index(path))
        return True

    def remove_selected(self) -> None:
        for item in self.library.selectedItems():
            self.library.takeItem(self.library.row(item))
        self._library_changed()

    def _choose_files(self) -> None:
        start = str(self.selected_path().parent) if self.selected_path() else ""
        names, _ = QFileDialog.getOpenFileNames(self, "배경을 제거할 이미지", start, FITS_FILTER)
        for name in names:
            self.add_image(name)

    def _library_changed(self) -> None:
        self._refresh_title()
        self._save()
        self._sync_buttons()
        self.libraryChanged.emit()

    def _refresh_title(self) -> None:
        self.library_box.setTitle(f"이미지 라이브러리 ({self.library.count()})")

    def _on_selection(self) -> None:
        self._sync_buttons()
        if self.selected_path() is not None and not self.running and not self._blocked:
            prepare_worker()  # a run is likely next: have the worker process loaded and waiting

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

    # -- running ------------------------------------------------------------------------------------------

    def set_blocked(self, blocked: bool) -> None:
        """Refuse to start while another panel is running a job."""
        self._blocked = blocked
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        self.run_button.setEnabled(not self.running and not self._blocked and self.selected_path() is not None)
        self.cancel_button.setEnabled(self.running)
        for widget in (self.library, self.add_button, self.remove_button):
            widget.setEnabled(not self.running)

    def _warn(self, text: str) -> None:
        QMessageBox.warning(self, "시작할 수 없음", text)

    def run(self) -> None:
        """Clean the selected library image."""
        if self.running or self._blocked:
            return
        source = self.selected_path()
        if source is None:
            self._warn("라이브러리에서 배경을 제거할 이미지를 고르세요.\n합성 결과는 자동으로 들어오고, 다른 파일은 '추가…'로 넣을 수 있습니다.")
            return
        if not source.is_file():
            self._warn(f"{source.name} 파일을 찾을 수 없습니다. 목록에서 제거합니다.")
            self.remove_selected()
            return
        output = output_for(source)
        save_model = self.save_model_box.isChecked()
        targets = [output] + ([output.with_name(f"{output.stem}_background.fits")] if save_model else [])
        existing = [p for p in targets if p.exists()]
        if existing and QMessageBox.question(self, "덮어쓰기", f"{existing[0].name}이(가) 이미 있습니다. 덮어쓸까요?") != QMessageBox.StandardButton.Yes:
            return
        self.log.clear()
        self._log(f"시작: 배경 추출 — {source.name}")
        self._stage = ""
        self._started = time.monotonic()
        self._job = TaskJob("background", (source, self.background_settings(), output, save_model))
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
        self.add_image(result.outputs[0])  # the library keeps the result, ready to be cleaned again
        self._log("  → 라이브러리에 추가했습니다")
        if result.open_path is not None:
            self.resultReady.emit(str(result.open_path))
