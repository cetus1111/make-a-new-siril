"""Panel for calibration, registration and stacking: file lists, settings, progress and log."""

from __future__ import annotations

import time
from pathlib import Path

from astropy.io import fits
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
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from astrokit.jobs import PipelineJob
from astrokit.pipeline import PipelineInputs, PipelineResult, PipelineSettings, planned_stages

FITS_SUFFIXES = {".fits", ".fit", ".fts", ".fz"}
FITS_FILTER = "FITS 이미지 (*.fits *.fit *.fts *.fz);;모든 파일 (*)"
KIND_TITLES = {"light": "라이트", "dark": "다크", "flat": "플랫", "bias": "바이어스"}
METHODS = [("시그마 클리핑", "sigma"), ("윈저라이즈드 시그마", "winsorized"), ("평균", "mean"), ("중앙값", "median")]
MODELS = [("이동만", "shift"), ("이동 + 회전 + 배율 (닮음)", "similarity"), ("어파인", "affine"), ("호모그래피", "homography")]
INTERPOLATIONS = [("란초스 (고품질)", "lanczos"), ("3차", "cubic"), ("선형", "linear")]
STAGE_LABELS = {"bias": "마스터 바이어스", "dark": "마스터 다크", "flat": "마스터 플랫",
                "analyze": "별 검출·정렬 계산", "stack": "합성", "save": "저장"}
STAGE_WEIGHTS = {"bias": 5, "dark": 10, "flat": 10, "analyze": 35, "stack": 35, "save": 5}
_NOT_FRAMES = ("master", "pp_", "r_")


def is_fits(path: Path) -> bool:
    return path.suffix.lower() in FITS_SUFFIXES


def expand(paths) -> list[Path]:
    """Files as given; folders are replaced by the FITS files directly inside them, sorted by name."""
    found: list[Path] = []
    for entry in map(Path, paths):
        if entry.is_dir():
            found += sorted((p for p in entry.iterdir() if p.is_file() and is_fits(p)), key=lambda p: p.name.lower())
        elif is_fits(entry):
            found.append(entry)
    return found


def classify(path: Path) -> str | None:
    """Frame type from the file name (light/dark/flat/bias); masters and stacks are skipped."""
    name = path.name.lower()
    if name.startswith(_NOT_FRAMES) or "stack" in name:
        return None
    for kind, words in (("bias", ("bias", "offset")), ("dark", ("dark",)), ("flat", ("flat",)), ("light", ("light",))):
        if any(word in name for word in words):
            return kind
    return None


class _DropList(QListWidget):
    filesDropped = Signal(list)

    def __init__(self):
        super().__init__()
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DropOnly)
        self.setMinimumHeight(60)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            self.filesDropped.emit(paths)
            event.acceptProposedAction()


class FileList(QGroupBox):
    changed = Signal()

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self._title = KIND_TITLES[kind]
        self.list = _DropList()
        self.list.filesDropped.connect(self.add_paths)
        self.add_button = QPushButton("추가…")
        self.folder_button = QPushButton("폴더…")
        self.remove_button = QPushButton("제거")
        self.clear_button = QPushButton("비우기")
        row = QHBoxLayout()
        for button in (self.add_button, self.folder_button, self.remove_button, self.clear_button):
            row.addWidget(button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.list)
        layout.addLayout(row)
        self.add_button.clicked.connect(self._choose_files)
        self.folder_button.clicked.connect(self._choose_folder)
        self.remove_button.clicked.connect(self.remove_selected)
        self.clear_button.clicked.connect(self.clear_all)
        self._refresh_title()

    def paths(self) -> list[Path]:
        return [Path(self.list.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(self.list.count())]

    def add_paths(self, paths) -> int:
        known = set(self.paths())
        added = 0
        for path in expand(paths):
            if path not in known:
                self.list.addItem(path.name)
                item = self.list.item(self.list.count() - 1)
                item.setData(Qt.ItemDataRole.UserRole, str(path))
                item.setToolTip(str(path))
                known.add(path)
                added += 1
        if added:
            self._refresh_title()
            self.changed.emit()
        return added

    def remove_selected(self) -> None:
        for item in self.list.selectedItems():
            self.list.takeItem(self.list.row(item))
        self._refresh_title()
        self.changed.emit()

    def clear_all(self) -> None:
        self.list.clear()
        self._refresh_title()
        self.changed.emit()

    def _refresh_title(self) -> None:
        self.setTitle(f"{self._title} ({self.list.count()})")

    def _choose_files(self) -> None:
        names, _ = QFileDialog.getOpenFileNames(self, f"{self._title} 프레임 선택", "", FITS_FILTER)
        self.add_paths(names)

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, f"{self._title} 프레임이 있는 폴더")
        if folder:
            self.add_paths([folder])


class PipelinePanel(QWidget):
    resultReady = Signal(str)
    runningChanged = Signal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._job: PipelineJob | None = None
        self._output: Path | None = None
        self._auto_folder = ""
        self._stages: list[str] = []
        self._stage = ""
        self._started = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._poll)

        self.lists = {kind: FileList(kind) for kind in KIND_TITLES}
        self.lists["light"].changed.connect(self._suggest_output_folder)
        self.classify_button = QPushButton("폴더에서 자동 분류…")
        self.classify_button.setToolTip("파일 이름의 Light / Dark / Flat / Bias로 나눠 각 목록에 넣습니다 (master·stack 파일은 제외)")
        self.classify_button.clicked.connect(self._classify_folder)

        files_page = QWidget()
        files_layout = QVBoxLayout(files_page)
        files_layout.addWidget(self.classify_button)
        for kind in KIND_TITLES:
            files_layout.addWidget(self.lists[kind])
        settings_page = QWidget()
        settings_layout = QVBoxLayout(settings_page)
        settings_layout.addWidget(self._build_settings())
        settings_layout.addWidget(self._build_output())
        settings_layout.addStretch(1)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._scrolling(files_page), "파일")
        self.tabs.addTab(self._scrolling(settings_page), "설정 · 출력")

        self.start_button = QPushButton("시작")
        self.start_button.clicked.connect(self.start)
        self.cancel_button = QPushButton("취소")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        buttons = QHBoxLayout()
        buttons.addWidget(self.start_button, 2)
        buttons.addWidget(self.cancel_button, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.status = QLabel("대기 중")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.log.setMinimumHeight(110)
        self.log.setMaximumHeight(190)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.tabs, 1)
        layout.addLayout(buttons)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addWidget(self.log)

    def _build_settings(self) -> QGroupBox:
        box = QGroupBox("설정")
        form = QFormLayout(box)
        self.method_box = self._combo(METHODS)
        self.low_spin = self._sigma_spin()
        self.high_spin = self._sigma_spin()
        sigma_row = QHBoxLayout()
        sigma_row.addWidget(QLabel("하한"))
        sigma_row.addWidget(self.low_spin)
        sigma_row.addWidget(QLabel("상한"))
        sigma_row.addWidget(self.high_spin)
        self.auto_box = QCheckBox("10장 미만이면 윈저라이즈드로 자동 전환")
        self.auto_box.setChecked(True)
        self.auto_box.setToolTip("시그마 클리핑은 10장 미만에서 한 프레임에만 튀는 큰 값을 걸러내지 못합니다")
        self.model_box = self._combo(MODELS, default="similarity")
        self.interp_box = self._combo(INTERPOLATIONS)
        self.normalize_box = QCheckBox("밝기 정규화 (밤새 하늘 밝기 변화 보정)")
        self.normalize_box.setChecked(True)
        self.reference_spin = QSpinBox()
        self.reference_spin.setRange(0, 9999)
        self.reference_spin.setSpecialValueText("자동 (가운데)")
        self.reference_spin.setToolTip("정렬의 기준이 될 라이트 프레임 번호 (목록 순서, 1부터)")
        form.addRow("합성 방법", self.method_box)
        form.addRow("시그마", sigma_row)
        form.addRow("", self.auto_box)
        form.addRow("정렬 방식", self.model_box)
        form.addRow("보간", self.interp_box)
        form.addRow("", self.normalize_box)
        form.addRow("기준 프레임", self.reference_spin)
        return box

    def _build_output(self) -> QGroupBox:
        box = QGroupBox("출력")
        layout = QVBoxLayout(box)
        row = QHBoxLayout()
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText("저장할 폴더")
        browse = QPushButton("…")
        browse.setFixedWidth(32)
        browse.clicked.connect(self._choose_output_folder)
        row.addWidget(self.folder_edit, 1)
        row.addWidget(browse)
        self.name_edit = QLineEdit("stack.fits")
        self.masters_box = QCheckBox("마스터 프레임도 저장")
        self.masters_box.setChecked(True)
        layout.addLayout(row)
        layout.addWidget(self.name_edit)
        layout.addWidget(self.masters_box)
        return box

    @staticmethod
    def _scrolling(page: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        return scroll

    @staticmethod
    def _combo(items, default: str | None = None) -> QComboBox:
        box = QComboBox()
        for label, value in items:
            box.addItem(label, value)
        if default is not None:
            box.setCurrentIndex(box.findData(default))
        return box

    @staticmethod
    def _sigma_spin() -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(1.0, 10.0)
        spin.setSingleStep(0.1)
        spin.setDecimals(1)
        spin.setValue(3.0)
        return spin

    @property
    def running(self) -> bool:
        return self._job is not None

    def add_files(self, kind: str, paths) -> int:
        return self.lists[kind].add_paths(paths)

    def inputs(self) -> PipelineInputs:
        return PipelineInputs(lights=self.lists["light"].paths(), darks=self.lists["dark"].paths(),
                              flats=self.lists["flat"].paths(), biases=self.lists["bias"].paths())

    def settings(self) -> PipelineSettings:
        return PipelineSettings(
            method=self.method_box.currentData(),
            sigma_low=self.low_spin.value(),
            sigma_high=self.high_spin.value(),
            auto_winsorize=self.auto_box.isChecked(),
            model=self.model_box.currentData(),
            interpolation=self.interp_box.currentData(),
            normalize=self.normalize_box.isChecked(),
            reference=self.reference_spin.value() - 1 if self.reference_spin.value() else None,
            save_masters=self.masters_box.isChecked(),
        )

    def output_path(self) -> Path:
        name = self.name_edit.text().strip() or "stack.fits"
        if Path(name).suffix.lower() not in FITS_SUFFIXES:
            name += ".fits"
        return Path(self.folder_edit.text().strip()) / name

    def _suggest_output_folder(self) -> None:
        lights = self.lists["light"].paths()
        if lights and self.folder_edit.text().strip() in ("", self._auto_folder):
            self._auto_folder = str(lights[0].parent / "astrokit_output")
            self.folder_edit.setText(self._auto_folder)

    def _choose_output_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "저장할 폴더", self.folder_edit.text())
        if folder:
            self.folder_edit.setText(folder)

    def _classify_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Light/Dark/Flat/Bias 파일이 있는 폴더")
        if folder:
            counts = self.classify_paths(expand([folder]))
            self._log("자동 분류: " + ", ".join(f"{KIND_TITLES[k]} {n}" for k, n in counts.items()))

    def classify_paths(self, paths) -> dict[str, int]:
        """Sort frames into the four lists by file name; returns how many went into each."""
        counts = {kind: 0 for kind in KIND_TITLES}
        for kind in KIND_TITLES:
            counts[kind] = self.lists[kind].add_paths([p for p in paths if classify(p) == kind])
        return counts

    def _log(self, text: str) -> None:
        self.log.appendPlainText(text)

    def start(self) -> None:
        if self.running:
            return
        inputs = self.inputs()
        if not inputs.lights:
            QMessageBox.warning(self, "시작할 수 없음", "라이트 프레임을 추가하세요.")
            return
        if not self.folder_edit.text().strip():
            QMessageBox.warning(self, "시작할 수 없음", "저장할 폴더를 정하세요.")
            return
        output = self.output_path()
        try:
            bayer = fits.getheader(inputs.lights[0]).get("BAYERPAT")
        except Exception:
            bayer = None
        if bayer and QMessageBox.question(
            self, "컬러(Bayer) 프레임",
            f"첫 라이트에 BAYERPAT={bayer} 헤더가 있어 컬러 카메라 원본으로 보입니다.\n"
            "이 버전은 모노 전용이라 모자이크 패턴이 있는 채로 처리되어 결과가 흐려질 수 있습니다.\n\n계속할까요?",
        ) != QMessageBox.StandardButton.Yes:
            return
        if output.exists() and QMessageBox.question(
            self, "덮어쓰기", f"{output.name} 파일이 이미 있습니다. 덮어쓸까요?",
        ) != QMessageBox.StandardButton.Yes:
            return

        self._output = output
        self._stages = planned_stages(inputs)
        self._stage = ""
        self._started = time.monotonic()
        self.log.clear()
        self._log(f"시작: 라이트 {len(inputs.lights)}장, 다크 {len(inputs.darks)}, 플랫 {len(inputs.flats)}, 바이어스 {len(inputs.biases)}")
        self._job = PipelineJob(inputs, self.settings(), output)
        self._job.start()
        self.progress.setValue(0)
        self.status.setText("작업 프로세스를 준비하는 중…")
        self._set_running(True)
        self._timer.start()

    def cancel(self) -> None:
        if self._job is not None:
            self._job.cancel()
            self.cancel_button.setEnabled(False)
            self.status.setText("취소하는 중…")

    def shutdown(self) -> None:
        """Stop the worker at once (the window is closing)."""
        self._timer.stop()
        if self._job is not None:
            self._job.terminate()
            self._job = None

    def _set_running(self, running: bool) -> None:
        self.start_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        for widget in (self.classify_button, *self.lists.values()):
            widget.setEnabled(not running)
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

    def _on_progress(self, stage: str, done: int, total: int, message: str) -> None:
        if stage != self._stage:
            self._stage = stage
            self._log(f"▶ {message or STAGE_LABELS.get(stage, stage)}")
        total_weight = sum(STAGE_WEIGHTS[s] for s in self._stages) or 1
        before = sum(STAGE_WEIGHTS[s] for s in self._stages[: self._stages.index(stage)]) if stage in self._stages else 0
        fraction = min(1.0, done / total) if total else 0.0
        self.progress.setValue(round(1000 * (before + STAGE_WEIGHTS.get(stage, 0) * fraction) / total_weight))
        self.status.setText(f"{STAGE_LABELS.get(stage, stage)}  {done}/{total}   경과 {time.monotonic() - self._started:.0f}초")

    def _on_done(self, result: PipelineResult) -> None:
        self.progress.setValue(1000)
        method = {value: label for label, value in METHODS}.get(result.method, result.method)
        stages = " / ".join(f"{STAGE_LABELS.get(k, k)} {v:.1f}" for k, v in result.seconds.items() if k != "total")
        self._log(f"✔ 완료: {result.frames_used}/{result.frames_total}장 합성 ({method}, 기준 프레임 #{result.reference + 1})")
        self._log(f"  크기 {result.shape[1]}×{result.shape[0]}, 소요 {result.seconds['total']:.1f}초 ({stages})")
        for name, reason in result.failed:
            self._log(f"  제외: {name} — {reason}")
        for stage, names in result.rejected.items():
            self._log(f"  {STAGE_LABELS[stage]}에서 밝기 이상으로 제외: {', '.join(names)}")
        self._log(f"  저장: {result.output}")
        self.resultReady.emit(str(result.output))
