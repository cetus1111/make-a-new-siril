"""Panel for calibration, registration and stacking: file lists, settings, progress and log.

The "보정" menu of the window runs the steps one at a time (`run_step`) or the whole chain (`start`).
Steps hand their results on like Siril's sequences: a created master fills its master-frame field, and
calibrated or registered frames replace the contents of the work-frames list that the next step reads.
"""

from __future__ import annotations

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

from astrokit import settings as app_settings
from astrokit.io import count_frames, expand_frames, frame_count, frame_name, is_ser, read_header
from astrokit.gui.wheel import block_wheel
from astrokit.jobs import PipelineJob, TaskJob, prepare_worker, shutdown_workers
from astrokit.pipeline import (
    KIND_LABELS,
    METHOD_LABELS,
    PipelineInputs,
    PipelineResult,
    PipelineSettings,
    StepResult,
    planned_stages,
)

FITS_SUFFIXES = {".fits", ".fit", ".fts", ".fz"}
FITS_FILTER = "FITS 이미지 (*.fits *.fit *.fts *.fz);;모든 파일 (*)"
FRAME_FILTER = "FITS·SER 프레임 (*.fits *.fit *.fts *.fz *.ser);;FITS 이미지 (*.fits *.fit *.fts *.fz);;SER 동영상 (*.ser);;모든 파일 (*)"
KIND_TITLES = {"light": "라이트", "dark": "다크", "flat": "플랫", "bias": "바이어스"}
LIST_TITLES = {**KIND_TITLES, "sequence": "작업 프레임"}
METHODS = [("시그마 클리핑", "sigma"), ("윈저라이즈드 시그마", "winsorized"), ("평균", "mean"), ("중앙값", "median")]
MODELS = [("이동만", "shift"), ("이동 + 회전 + 배율 (닮음)", "similarity"), ("어파인", "affine"), ("호모그래피", "homography")]
INTERPOLATIONS = [("란초스 (고품질)", "lanczos"), ("3차", "cubic"), ("선형", "linear")]
BAYER_CHOICES = [("자동 (헤더의 BAYERPAT)", "auto"), ("끄기 (모노로 처리)", "off"),
                 ("RGGB", "RGGB"), ("GRBG", "GRBG"), ("GBRG", "GBRG"), ("BGGR", "BGGR")]
STAGE_LABELS = {"bias": "마스터 바이어스", "dark": "마스터 다크", "flat": "마스터 플랫", "calibrate": "라이트 보정",
                "analyze": "별 검출·정렬 계산", "register": "정렬된 프레임 저장", "stack": "합성", "save": "저장"}
STAGE_WEIGHTS = {"bias": 5, "dark": 10, "flat": 10, "analyze": 35, "stack": 35, "save": 5}
STEP_WEIGHTS = {
    "bias": {"bias": 100}, "dark": {"dark": 100}, "flat": {"flat": 100}, "calibrate": {"calibrate": 100},
    "register": {"analyze": 35, "register": 65}, "stack": {"analyze": 10, "stack": 85, "save": 5},
}
_NOT_FRAMES = ("master", "pp_", "r_")


def is_fits(path: Path) -> bool:
    return path.suffix.lower() in FITS_SUFFIXES


def is_frame_file(path: Path) -> bool:
    """A FITS image or a SER video (whose frames are used one by one)."""
    return is_fits(path) or path.suffix.lower() == ".ser"


def expand(paths) -> list[Path]:
    """Files as given; folders are replaced by the FITS and SER files directly inside them, sorted by name."""
    found: list[Path] = []
    for entry in map(Path, paths):
        if entry.is_dir():
            found += sorted((p for p in entry.iterdir() if p.is_file() and is_frame_file(p)), key=lambda p: p.name.lower())
        elif is_frame_file(entry):
            found.append(entry)
    return found


def frame_label(path: Path) -> str:
    """The name shown in a frame list; a SER video also says how many frames it holds."""
    if is_ser(path):
        try:
            return f"{path.name}  ({frame_count(path):,}프레임)"
        except (OSError, ValueError):
            return f"{path.name}  (읽을 수 없음)"
    return path.name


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

    def __init__(self, kind: str, title: str | None = None):
        super().__init__()
        self.kind = kind
        self._title = title or LIST_TITLES[kind]
        self._last_folder = ""  # the folder of the last files chosen here: the next dialog opens in it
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
                self.list.addItem(frame_label(path))
                item = self.list.item(self.list.count() - 1)
                item.setData(Qt.ItemDataRole.UserRole, str(path))
                item.setToolTip(str(path))
                known.add(path)
                added += 1
        if added:
            self._refresh_title()
            self.changed.emit()
        return added

    def replace_paths(self, paths) -> None:
        self.list.clear()
        self.add_paths(paths)
        self._refresh_title()
        self.changed.emit()

    def remove_selected(self) -> None:
        for item in self.list.selectedItems():
            self.list.takeItem(self.list.row(item))
        self._refresh_title()
        self.changed.emit()

    def clear_all(self) -> None:
        self.list.clear()
        self._refresh_title()
        self.changed.emit()

    def frame_total(self) -> int:
        """How many single frames the list stands for (a SER video counts all its frames)."""
        try:
            return count_frames(self.paths())
        except (OSError, ValueError):
            return self.list.count()

    def _refresh_title(self) -> None:
        count = self.list.count()
        if any(is_ser(p) for p in self.paths()):
            self.setTitle(f"{self._title} ({count}개 · {self.frame_total():,}프레임)")
        else:
            self.setTitle(f"{self._title} ({count})")

    def _choose_files(self) -> None:
        names, _ = QFileDialog.getOpenFileNames(self, f"{self._title} 프레임 선택", app_settings.start_folder(self._last_folder), FRAME_FILTER)
        if names:
            self._last_folder = str(Path(names[0]).parent)
        self.add_paths(names)

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, f"{self._title} 프레임이 있는 폴더", app_settings.start_folder(self._last_folder))
        if folder:
            self._last_folder = folder
            self.add_paths([folder])


class PipelinePanel(QWidget):
    resultReady = Signal(str)  # a file worth showing in the viewer
    imageSaved = Signal(str)  # a finished image (stack result): it goes into the background-extraction library
    runningChanged = Signal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._job = None
        self._blocked = False
        self._output: Path | None = None
        self._auto_folder = ""
        self._stages: list[str] = []
        self._weights: dict[str, float] = {}
        self._stage = ""
        self._started = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._poll)

        self.lists = {kind: FileList(kind) for kind in LIST_TITLES}
        for kind in KIND_TITLES:
            self.lists[kind].changed.connect(self._suggest_output_folder)
        for file_list in self.lists.values():
            file_list.changed.connect(self._prewarm_worker)
        self.lists["sequence"].setToolTip(
            "정렬·합성 단계가 읽는 목록입니다. 라이트 보정과 정렬이 끝나면 결과 파일로 자동 교체되고, 직접 추가해도 됩니다.")
        self.classify_button = QPushButton("폴더에서 자동 분류…")
        self.classify_button.setToolTip("파일 이름의 Light / Dark / Flat / Bias로 나눠 각 목록에 넣습니다 (master·stack 파일은 제외)")
        self.classify_button.clicked.connect(self._classify_folder)

        files_page = QWidget()
        files_layout = QVBoxLayout(files_page)
        files_layout.addWidget(self.classify_button)
        for kind in ("sequence", *KIND_TITLES):  # the work frames come first: every step hands its result to them
            files_layout.addWidget(self.lists[kind])
        settings_page = QWidget()
        settings_layout = QVBoxLayout(settings_page)
        settings_layout.addWidget(self._build_masters())
        settings_layout.addWidget(self._build_settings())
        settings_layout.addWidget(self._build_output())
        settings_layout.addStretch(1)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._scrolling(files_page), "파일")
        self.tabs.addTab(self._scrolling(settings_page), "설정 · 출력")

        self.start_button = QPushButton("한 번에 실행")
        self.start_button.setToolTip("마스터 만들기 → 보정·정렬·합성 → 저장을 중간 파일 없이 한 번에 실행합니다")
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
        block_wheel(self)

    def _build_masters(self) -> QGroupBox:
        box = QGroupBox("마스터 프레임")
        box.setToolTip("마스터 만들기 단계가 끝나면 자동으로 채워집니다. 라이트 보정에 쓰이고, "
                       "한 번에 실행에서는 해당 프레임 목록이 비어 있을 때 이 파일을 불러옵니다. 비워 두면 사용하지 않습니다.")
        form = QFormLayout(box)
        self.master_edits: dict[str, QLineEdit] = {}
        for kind, label in KIND_LABELS.items():
            edit = QLineEdit()
            edit.setPlaceholderText("없음")
            browse = QPushButton("…")
            browse.setFixedWidth(32)
            browse.clicked.connect(lambda _checked=False, k=kind: self._choose_master(k))
            row = QHBoxLayout()
            row.addWidget(edit, 1)
            row.addWidget(browse)
            form.addRow(label.replace("마스터 ", ""), row)
            self.master_edits[kind] = edit
        return box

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
        self.bayer_box = self._combo(BAYER_CHOICES, default="auto")
        self.bayer_box.setToolTip(
            "컬러 카메라(OSC) 원본은 보정 후 디베이어해서 R·G·B로 정렬·합성합니다.\n"
            "자동: 파일 헤더의 BAYERPAT을 읽습니다. 끄기: 모노로 처리합니다(모자이크 패턴이 남음).\n"
            "색이 이상하게 나오면(빨강·파랑이 뒤바뀜) 다른 배열을 직접 고르세요.")
        self.reference_spin = QSpinBox()
        self.reference_spin.setRange(0, 9999)
        self.reference_spin.setSpecialValueText("자동 (가운데)")
        self.reference_spin.setToolTip("정렬의 기준이 될 프레임 번호 (목록 순서, 1부터)")
        form.addRow("합성 방법", self.method_box)
        form.addRow("시그마", sigma_row)
        form.addRow("", self.auto_box)
        form.addRow("정렬 방식", self.model_box)
        form.addRow("보간", self.interp_box)
        form.addRow("", self.normalize_box)
        form.addRow("컬러 (Bayer)", self.bayer_box)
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
        self.masters_box = QCheckBox("한 번에 실행할 때 마스터 프레임도 저장")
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

    def master_path(self, kind: str) -> Path | None:
        text = self.master_edits[kind].text().strip()
        return Path(text) if text else None

    def set_master(self, kind: str, path) -> None:
        self.master_edits[kind].setText(str(path))

    def inputs(self) -> PipelineInputs:
        return PipelineInputs(
            lights=self.lists["light"].paths(), darks=self.lists["dark"].paths(),
            flats=self.lists["flat"].paths(), biases=self.lists["bias"].paths(),
            master_bias=self.master_path("bias"), master_dark=self.master_path("dark"),
            master_flat=self.master_path("flat"),
        )

    def settings(self) -> PipelineSettings:
        return PipelineSettings(
            method=self.method_box.currentData(),
            sigma_low=self.low_spin.value(),
            sigma_high=self.high_spin.value(),
            auto_winsorize=self.auto_box.isChecked(),
            model=self.model_box.currentData(),
            interpolation=self.interp_box.currentData(),
            normalize=self.normalize_box.isChecked(),
            bayer=self.bayer_box.currentData(),
            reference=self.reference_spin.value() - 1 if self.reference_spin.value() else None,
            save_masters=self.masters_box.isChecked(),
        )

    def state(self) -> dict:
        """The frame lists, master files and output location (what a work tab keeps between sessions)."""
        return {
            "lists": {kind: [str(p) for p in file_list.paths()] for kind, file_list in self.lists.items()},
            "masters": {kind: edit.text() for kind, edit in self.master_edits.items()},
            "output_folder": self.folder_edit.text(),
            "output_name": self.name_edit.text(),
        }

    def restore_state(self, state: dict) -> None:
        """Put back what `state()` returned; files that no longer exist are skipped."""
        for kind, names in (state.get("lists") or {}).items():
            if kind in self.lists:
                self.lists[kind].add_paths([Path(n) for n in names if Path(n).is_file()])
        for kind, name in (state.get("masters") or {}).items():
            if kind in self.master_edits and name and Path(name).is_file():
                self.set_master(kind, name)
        if state.get("output_folder"):
            self.folder_edit.setText(state["output_folder"])
        if state.get("output_name"):
            self.name_edit.setText(state["output_name"])

    def output_folder(self) -> Path | None:
        text = self.folder_edit.text().strip()
        return Path(text) if text else None

    def output_path(self) -> Path:
        name = self.name_edit.text().strip() or "stack.fits"
        if Path(name).suffix.lower() not in FITS_SUFFIXES:
            name += ".fits"
        return Path(self.folder_edit.text().strip()) / name

    def _prewarm_worker(self) -> None:
        """Once frames are being chosen a run is likely: have a worker process loaded and waiting.

        Not while a job runs: the warm-up would compete with it for the CPU (and `_finish` prepares one anyway).
        """
        if not self.running and any(file_list.list.count() for file_list in self.lists.values()):
            prepare_worker()

    def _suggest_output_folder(self) -> None:
        if self.folder_edit.text().strip() not in ("", self._auto_folder):
            return
        for kind in ("light", "dark", "flat", "bias"):
            paths = self.lists[kind].paths()
            if paths:
                self._auto_folder = str(app_settings.default_output_folder(paths[0].parent))
                self.folder_edit.setText(self._auto_folder)
                return

    def _choose_output_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "저장할 폴더", app_settings.start_folder(self.folder_edit.text()))
        if folder:
            self.folder_edit.setText(folder)

    def _choose_master(self, kind: str) -> None:
        name, _ = QFileDialog.getOpenFileName(self, f"{KIND_LABELS[kind]} 파일 선택",
                                              app_settings.start_folder(self.master_edits[kind].text() or self.folder_edit.text()), FITS_FILTER)
        if name:
            self.set_master(kind, name)

    def _classify_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Light/Dark/Flat/Bias 파일이 있는 폴더", app_settings.start_folder())
        if folder:
            counts = self.classify_paths(expand([folder]))
            self._log("자동 분류: " + ", ".join(f"{KIND_TITLES[k]} {n}" for k, n in counts.items()))

    def classify_paths(self, paths) -> dict[str, int]:
        """Sort frames into the four lists by file name; returns how many went into each."""
        return {kind: self.lists[kind].add_paths([p for p in paths if classify(p) == kind]) for kind in KIND_TITLES}

    def _log(self, text: str) -> None:
        self.log.appendPlainText(text)

    def _warn(self, text: str) -> None:
        QMessageBox.warning(self, "시작할 수 없음", text)

    def _confirm_mono(self, frame: Path) -> bool:
        """Colour-camera frames are debayered unless the user turned that off; ask only in that case."""
        if self.bayer_box.currentData() != "off":
            return True
        try:
            bayer = read_header(frame).get("BAYERPAT")
        except Exception:
            bayer = None
        if not bayer:
            return True
        return QMessageBox.question(
            self, "컬러(Bayer) 프레임",
            f"{frame.name}에 BAYERPAT={bayer} 헤더가 있어 컬러 카메라 원본으로 보이지만 컬러 처리가 꺼져 있습니다.\n"
            "모노로 처리하면 모자이크 패턴이 남고 색 정보가 사라집니다.\n\n계속할까요?",
        ) == QMessageBox.StandardButton.Yes

    def _confirm_overwrite(self, targets: list[Path]) -> bool:
        existing = [p for p in targets if p.exists()]
        if not existing:
            return True
        what = existing[0].name if len(existing) == 1 else f"{existing[0].name} 외 {len(existing) - 1}개 파일"
        return QMessageBox.question(self, "덮어쓰기", f"{what}이(가) 이미 있습니다. 덮어쓸까요?") == QMessageBox.StandardButton.Yes

    def start(self) -> None:
        """Run the whole chain at once."""
        if self.running or self._blocked:
            return
        inputs = self.inputs()
        if not inputs.lights:
            self._warn("라이트 프레임을 추가하세요.")
            return
        if self.output_folder() is None:
            self._warn("저장할 폴더를 정하세요.")
            return
        output = self.output_path()
        if not self._confirm_mono(inputs.lights[0]) or not self._confirm_overwrite([output]):
            return
        self._output = output
        frames_of = {"bias": inputs.biases, "dark": inputs.darks, "flat": inputs.flats}
        loaded = [KIND_LABELS[k] for k, frames in frames_of.items() if not frames and getattr(inputs, f"master_{k}")]
        self._launch(
            PipelineJob(inputs, self.settings(), output),
            {s: STAGE_WEIGHTS[s] for s in planned_stages(inputs)},
            f"시작: 라이트 {count_frames(inputs.lights)}장, 다크 {count_frames(inputs.darks)}, 플랫 {count_frames(inputs.flats)}, 바이어스 {count_frames(inputs.biases)}"
            + (f" (파일에서 불러옴: {', '.join(loaded)})" if loaded else ""),
        )

    def run_step(self, step: str) -> None:
        """Run one step: bias | dark | flat (make a master), calibrate, register or stack."""
        if self.running or self._blocked:
            return
        folder = self.output_folder()
        if folder is None:
            self._warn("저장할 폴더를 정하세요. (설정 · 출력 탭)")
            return
        settings = self.settings()
        if step in KIND_LABELS:
            frames = self.lists[step].paths()
            if not frames:
                self._warn(f"{KIND_TITLES[step]} 프레임을 추가하세요.")
                return
            if not self._confirm_overwrite([folder / f"master_{step}.fits"]):
                return
            bias = self.master_path("bias") if step == "flat" else None
            job = TaskJob("master", (step, frames, settings, folder, bias))
            header = f"{KIND_LABELS[step]} 만들기: {count_frames(frames)}장" + (f" (바이어스 {bias.name} 제거)" if bias else "")
        elif step == "calibrate":
            lights = self.lists["light"].paths()
            masters = {k: self.master_path(k) for k in KIND_LABELS}
            if not lights:
                self._warn("라이트 프레임을 추가하세요.")
                return
            if not any(masters.values()):
                self._warn("마스터 프레임(바이어스·다크·플랫)을 하나 이상 지정하세요.\n먼저 마스터를 만들거나 설정 · 출력 탭에서 파일을 고르세요.")
                return
            if not self._confirm_mono(lights[0]) or not self._confirm_overwrite(
                    [folder / "calibrated" / f"cal_{frame_name(p)}.fits" for p in expand_frames(lights)]):
                return
            job = TaskJob("calibrate", (lights, masters, settings, folder))
            header = f"라이트 보정: {count_frames(lights)}장"
        elif step == "register":
            from_sequence = bool(self.lists["sequence"].paths())
            frames = self.lists["sequence"].paths() or self.lists["light"].paths()
            if count_frames(frames) < 2:
                self._warn("정렬하려면 프레임이 2장 이상 필요합니다. 작업 프레임이나 라이트 목록을 채우세요.")
                return
            if not from_sequence and not self._confirm_mono(frames[0]):
                return
            if not self._confirm_overwrite([folder / "registered" / f"r_{frame_name(p)}.fits" for p in expand_frames(frames)]):
                return
            job = TaskJob("register", (frames, settings, folder))
            header = f"정렬: {count_frames(frames)}장" + ("" if from_sequence else " (작업 프레임이 비어 있어 라이트를 사용합니다)")
        elif step == "stack":
            frames = self.lists["sequence"].paths()
            if not frames:
                self._warn("작업 프레임이 비어 있습니다.\n라이트 보정과 정렬을 먼저 실행하거나, 정렬된 프레임을 작업 프레임 목록에 직접 추가하세요.")
                return
            output = self.output_path()
            if not self._confirm_overwrite([output]):
                return
            job = TaskJob("stack", (frames, settings, output))
            header = f"합성: {count_frames(frames)}장 (정렬된 프레임으로 가정)"
        else:
            raise ValueError(f"unknown step {step!r}")
        self._launch(job, dict(STEP_WEIGHTS[step]), "시작: " + header)

    def _launch(self, job, weights: dict[str, float], header: str) -> None:
        self._stages = list(weights)
        self._weights = weights
        self._stage = ""
        self._started = time.monotonic()
        self.log.clear()
        self._log(header)
        self._job = job
        job.start()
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
        shutdown_workers()

    def set_blocked(self, blocked: bool) -> None:
        """Refuse to start anything while another panel is running a job."""
        self._blocked = blocked
        self.start_button.setEnabled(not self.running and not blocked)

    def _set_running(self, running: bool) -> None:
        self.start_button.setEnabled(not running and not self._blocked)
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
                result = event[1]
                if isinstance(result, PipelineResult):
                    self._on_done(result)
                else:
                    self._on_step_done(result)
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
        prepare_worker()  # the next step starts at once

    def _on_progress(self, stage: str, done: int, total: int, message: str) -> None:
        if stage != self._stage:
            self._stage = stage
            self._log(f"▶ {message or STAGE_LABELS.get(stage, stage)}")
        total_weight = sum(self._weights.values()) or 1
        before = sum(self._weights[s] for s in self._stages[: self._stages.index(stage)]) if stage in self._stages else 0
        fraction = min(1.0, done / total) if total else 0.0
        self.progress.setValue(round(1000 * (before + self._weights.get(stage, 0) * fraction) / total_weight))
        self.status.setText(f"{STAGE_LABELS.get(stage, stage)}  {done}/{total}   경과 {time.monotonic() - self._started:.0f}초")

    def _on_done(self, result: PipelineResult) -> None:
        self.progress.setValue(1000)
        method = METHOD_LABELS.get(result.method, result.method)
        stages = " / ".join(f"{STAGE_LABELS.get(k, k)} {v:.1f}" for k, v in result.seconds.items() if k != "total")
        self._log(f"✔ 완료: {result.frames_used}/{result.frames_total}장 합성 ({method}, 기준 프레임 #{result.reference + 1})")
        self._log(f"  크기 {result.shape[-1]}×{result.shape[-2]}{' (컬러 RGB)' if len(result.shape) == 3 else ''}, 소요 {result.seconds['total']:.1f}초 ({stages})")
        for name, reason in result.failed:
            self._log(f"  제외: {name} — {reason}")
        for stage, names in result.rejected.items():
            self._log(f"  {STAGE_LABELS[stage]}에서 밝기 이상으로 제외: {', '.join(names)}")
        self._log(f"  저장: {result.output}")
        self.resultReady.emit(str(result.output))
        self.imageSaved.emit(str(result.output))

    def _on_step_done(self, result: StepResult) -> None:
        """Log a finished step and hand its output to the next one."""
        self.progress.setValue(1000)
        for line in result.lines:
            self._log(line)
        if result.kind.startswith("master:"):
            self.set_master(result.kind.split(":", 1)[1], result.outputs[0])
        elif result.kind in ("calibrate", "register"):
            self.lists["sequence"].replace_paths(result.outputs)
            self._log(f"  → 작업 프레임 {len(result.outputs)}장으로 교체했습니다")
        if result.open_path is not None:
            self.resultReady.emit(str(result.open_path))
        if result.kind == "stack":
            self.imageSaved.emit(str(result.open_path))
